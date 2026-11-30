"""Vision corruption dataset builder returning PipelineBundle instances."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import os
from typing import TYPE_CHECKING, Any, Self, overload

from justdata.core.protocols import MixingScope, PipelineMode
from justdata.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    TopologySpec,
    _SerializableConfig,
)
from justdata.vision.host.corruptions.registry import (
    _MINIC_VERSIONS as _LEGACY_MINIC_VERSIONS,
)

if TYPE_CHECKING:
    from justdata.core.cache import CachePolicy
    from justdata.core.filters import MetadataFilter
    from justdata.core.metadata import MetadataSidecar
    from justdata.core.protocols import RecordSource
    from justdata.jax.loader import PipelineBundle


def _resolve_pipeline_spec_class(qualified_type: str) -> type[PipelineSpec]:
    """Resolve a concrete ``PipelineSpec`` subclass by module-qualified name."""
    if not isinstance(qualified_type, str) or "." not in qualified_type:
        raise ValueError(
            f"base_spec_type must be a module-qualified PipelineSpec name; got {qualified_type!r}."
        )

    def _walk_subclasses(base: type[PipelineSpec]) -> dict[str, type[PipelineSpec]]:
        found: dict[str, type[PipelineSpec]] = {}
        for sub in base.__subclasses__():
            found[f"{sub.__module__}.{sub.__qualname__}"] = sub
            found.update(_walk_subclasses(sub))
        return found

    loaded = _walk_subclasses(PipelineSpec)
    if qualified_type in loaded:
        return loaded[qualified_type]

    if not qualified_type.startswith("justdata."):
        raise ValueError(
            f"Unknown or disallowed PipelineSpec class {qualified_type!r}."
        )

    module_name, attr_name = qualified_type.rsplit(".", 1)
    if "." in attr_name or not module_name or not attr_name:
        raise ValueError(f"Invalid PipelineSpec class name {qualified_type!r}.")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Could not import module {module_name!r} for base_spec_type {qualified_type!r}."
        ) from exc
    candidate = getattr(module, attr_name, None)
    if (
        not isinstance(candidate, type)
        or not issubclass(candidate, PipelineSpec)
        or candidate is PipelineSpec
    ):
        raise TypeError(
            f"base_spec_type {qualified_type!r} does not resolve to a PipelineSpec subclass."
        )
    return candidate


@dataclass(frozen=True)
class CorruptedVisionSpec(PipelineSpec):
    """Frozen, serializable ``PipelineSpec`` wrapping a vision spec with one corruption."""

    base_spec: PipelineSpec
    corruption_name: str
    corruption_version: str
    corruption_identity: str
    severity: int
    corruption_domain: str = "image"

    def validate(self) -> Self:
        if not isinstance(self.base_spec, PipelineSpec):
            raise TypeError(
                f"base_spec must be a PipelineSpec; got {type(self.base_spec).__name__}."
            )
        if not isinstance(self.corruption_name, str) or not self.corruption_name:
            raise ValueError("corruption_name must be a non-empty string.")
        if not isinstance(self.corruption_version, str) or not self.corruption_version:
            raise ValueError("corruption_version must be a non-empty string.")
        if (
            not isinstance(self.corruption_identity, str)
            or not self.corruption_identity
        ):
            raise ValueError("corruption_identity must be a non-empty string.")
        if isinstance(self.severity, bool) or not isinstance(self.severity, int):
            raise TypeError("severity must be an integer.")
        if not isinstance(self.corruption_domain, str) or not self.corruption_domain:
            raise ValueError("corruption_domain must be a non-empty string.")
        return self

    def to_dict(self) -> dict[str, Any]:
        base_cls = type(self.base_spec)
        data = super().to_dict()
        data["base_spec_type"] = f"{base_cls.__module__}.{base_cls.__qualname__}"
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | _SerializableConfig) -> Self:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"{cls.__name__} requires a mapping or {cls.__name__}.")
        payload = dict(data)
        base_type_name = payload.pop("base_spec_type", None)
        raw_base = payload.get("base_spec")
        if isinstance(raw_base, PipelineSpec):
            if base_type_name is not None:
                expected_cls = _resolve_pipeline_spec_class(base_type_name)
                if not isinstance(raw_base, expected_cls):
                    raise TypeError(
                        f"base_spec has type {type(raw_base).__name__}, "
                        f"expected {expected_cls.__name__}."
                    )
        elif isinstance(raw_base, Mapping):
            if base_type_name is None:
                raise ValueError(
                    f"{cls.__name__}.from_dict requires 'base_spec_type' when "
                    "'base_spec' is serialized as a mapping."
                )
            spec_cls = _resolve_pipeline_spec_class(base_type_name)
            payload["base_spec"] = spec_cls.from_dict(raw_base)
        else:
            raise TypeError(
                f"base_spec must be a PipelineSpec or mapping; got {type(raw_base).__name__}."
            )
        return cls(**payload)

    def backend_versions(self) -> dict[str, str]:
        return self.base_spec.backend_versions()

    def compile(
        self,
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        import justdata.vision.host.corruptions as host_corruptions

        descriptor = host_corruptions.get_corruption_descriptor(
            self.corruption_name, self.corruption_version
        )
        transform = host_corruptions.VisionCorruptionTransform(
            name=self.corruption_name,
            version=self.corruption_version,
            severity=self.severity,
            domain=self.corruption_domain,
        )
        base_plan = self.base_spec.compile(
            mode,
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )
        view_desc = host_corruptions.corruption_view_descriptor(
            descriptor,
            severity=self.severity,
            domain=self.corruption_domain,
        )
        if base_plan.view_descriptors:
            view_descriptors: tuple[Mapping[str, Any], ...] = tuple(
                dict(existing) | view_desc for existing in base_plan.view_descriptors
            )
        else:
            view_descriptors = (view_desc,)

        if start_cutpoint == "host_ready":
            host = base_plan.host
        else:
            host = HostStage(
                preprocess=base_plan.host.preprocess,
                augment=(transform, *base_plan.host.augment),
            )
        return PipelinePlan(
            host=host,
            device=base_plan.device,
            host_schema=base_plan.host_schema,
            device_schema=base_plan.device_schema,
            num_repeats=base_plan.num_repeats,
            supported_cutpoints=base_plan.supported_cutpoints,
            view_descriptors=view_descriptors,
            layout=base_plan.layout,
        )


def _resolve_corruption_version(
    name: str,
    requested: Mapping[str, str] | None,
) -> str:
    import justdata.vision.host.corruptions as host_corruptions

    if requested is not None and name in requested:
        version = requested[name]
        host_corruptions.get_corruption_descriptor(name, version)
        return version
    if name in _LEGACY_MINIC_VERSIONS:
        return _LEGACY_MINIC_VERSIONS[name]

    versions = host_corruptions.list_corruption_versions(name)
    if len(versions) == 1:
        return versions[0]
    if not versions:
        raise ValueError(f"Unknown corruption '{name}'.")
    raise ValueError(
        f"Corruption '{name}' has multiple versions {versions}; "
        "select one with corruption_versions."
    )


@overload
def create_minic_datasets(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    corruption_types: str,
    severity: int = 3,
    loader_options: LoaderOptions,
    corruption_versions: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle: ...


@overload
def create_minic_datasets(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    corruption_types: Sequence[str],
    severity: int = 3,
    loader_options: LoaderOptions,
    corruption_versions: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> list[PipelineBundle]: ...


def create_minic_datasets(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    corruption_types: str | Sequence[str],
    severity: int = 3,
    loader_options: LoaderOptions,
    corruption_versions: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle | list[PipelineBundle]:
    """Create corrupted vision ``PipelineBundle``(s) for one or more corruption names.

    Returns a single ``PipelineBundle`` when ``corruption_types`` is a ``str`` or a
    ``list[PipelineBundle]`` for a sequence. Default Mini-C families resolve to
    version ``"2.0.0"``.
    """
    from justdata.core.cache import _corruption_base_cache
    from justdata.jax.loader import load
    import justdata.vision.host.corruptions as host_corruptions

    if not isinstance(spec, PipelineSpec):
        raise TypeError(f"`spec` must be a PipelineSpec, got {type(spec).__name__}.")
    if not isinstance(loader_options, LoaderOptions):
        raise TypeError(
            f"`loader_options` must be a LoaderOptions, got {type(loader_options).__name__}."
        )
    if isinstance(severity, bool) or not isinstance(severity, int):
        raise TypeError(
            f"`severity` must be an integer, got {type(severity).__name__}."
        )

    if isinstance(corruption_types, str):
        return_single = True
        c_list = [corruption_types]
    elif isinstance(corruption_types, bytes) or not isinstance(
        corruption_types, Sequence
    ):
        raise TypeError(
            "`corruption_types` must be a corruption name string or sequence of strings."
        )
    else:
        return_single = False
        c_list = list(corruption_types)
        for item in c_list:
            if not isinstance(item, str) or not item:
                raise ValueError(
                    f"Each corruption type must be a non-empty string; got {item!r}."
                )

    descriptors = [
        host_corruptions.get_corruption_descriptor(
            name,
            _resolve_corruption_version(name, corruption_versions),
        )
        for name in c_list
    ]
    for descriptor in descriptors:
        if severity not in descriptor.severity_values:
            raise ValueError(
                f"Corruption '{descriptor.name}@{descriptor.version}' severity "
                f"must be one of {descriptor.severity_values}."
            )

    base_cache = _corruption_base_cache(cache)
    bundles: list[PipelineBundle] = []
    for descriptor in descriptors:
        wrapped_spec = CorruptedVisionSpec(
            base_spec=spec,
            corruption_name=descriptor.name,
            corruption_version=descriptor.version,
            corruption_identity=descriptor.identity,
            severity=severity,
            corruption_domain="image",
        )
        bundles.append(
            load(
                source,
                split,
                wrapped_spec,
                loader_options=loader_options,
                data_dir=data_dir,
                topology=topology,
                cache=base_cache,
                sidecar=sidecar,
                pre_filter=pre_filter,
            )
        )

    if return_single:
        return bundles[0]
    return bundles


__all__ = [
    "CorruptedVisionSpec",
    "_LEGACY_MINIC_VERSIONS",
    "create_minic_datasets",
]
