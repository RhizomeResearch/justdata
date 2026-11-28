"""Vision corruption dataset builder supporting v2 PipelineBundle and transitional v1 TF."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import os
from typing import TYPE_CHECKING, Any, Literal, Self, overload

from justdata.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    TopologySpec,
    _SerializableConfig,
)

if TYPE_CHECKING:
    from justdata.core._cache_v2 import CachePolicy
    from justdata.core.filters import MetadataFilter
    from justdata.core.metadata import MetadataSidecar
    from justdata.core.protocols import RecordSource
    from justdata.jax.loader import PipelineBundle

_MAX_SEED = 2**31 - 1
_LEGACY_MINIC_VERSIONS: dict[str, str] = {
    "blur": "2.0.0",
    "digital": "2.0.0",
    "noise": "2.0.0",
    "weather": "2.0.0",
}
_LEGACY_MINIC_VERSIONS_V1: dict[str, str] = {
    "blur": "1.0.0",
    "digital": "1.0.0",
    "noise": "1.0.0",
    "weather": "1.0.0",
}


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
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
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


def _resolve_corruption_version_v2(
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


def _create_minic_datasets_v2(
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
    import justdata.vision.host.corruptions as host_corruptions
    from justdata.jax.loader import load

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
            _resolve_corruption_version_v2(name, corruption_versions),
        )
        for name in c_list
    ]
    for descriptor in descriptors:
        if severity not in descriptor.severity_values:
            raise ValueError(
                f"Corruption '{descriptor.name}@{descriptor.version}' severity "
                f"must be one of {descriptor.severity_values}."
            )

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
                cache=cache,
                sidecar=sidecar,
                pre_filter=pre_filter,
            )
        )

    if return_single:
        return bundles[0]
    return bundles


def _resolve_corruption_version(
    name: str,
    requested: Mapping[str, str] | None,
) -> str:
    """Resolve corruption version for the transitional v1 TensorFlow path."""
    from justdata.vision.corruptions.registry import (
        get_corruption_descriptor,
        list_corruption_versions,
    )

    if requested is not None and name in requested:
        version = requested[name]
        get_corruption_descriptor(name, version)
        return version
    if name in _LEGACY_MINIC_VERSIONS_V1:
        return _LEGACY_MINIC_VERSIONS_V1[name]

    versions = list_corruption_versions(name)
    if len(versions) == 1:
        return versions[0]
    if not versions:
        raise ValueError(f"Unknown corruption '{name}'.")
    raise ValueError(
        f"Corruption '{name}' has multiple versions {versions}; "
        "select one with corruption_versions."
    )


def _seed_from_index(seed: Any, index: Any, salt: int = 0) -> Any:
    import tensorflow as tf

    base = tf.cast(seed, tf.int64)
    idx = tf.cast(index, tf.int64)
    salted = tf.math.floormod(base * 1_103_515_245 + idx + salt, _MAX_SEED)
    return tf.cast(tf.stack([tf.math.floormod(base, _MAX_SEED), salted]), tf.int32)


def _create_minic_datasets_v1(
    corruption_types: str | list[str],
    severity: int = 3,
    *,
    corruption_versions: Mapping[str, str] | None = None,
    **load_ds_kwargs: Any,
) -> Any:
    """Transitional v1 TensorFlow implementation retained until final v1 cutover."""
    import tensorflow as tf

    from justdata.core.loader import load_ds
    import justdata.vision.corruptions  # noqa: F401
    from justdata.vision.corruptions.registry import (
        _metadata_with_corruption,
        apply_corruption,
        get_corruption_descriptor,
    )

    return_list = isinstance(corruption_types, list)
    c_list = corruption_types if return_list else [corruption_types]
    resolved_corruptions = [
        (name, _resolve_corruption_version(name, corruption_versions))
        for name in c_list
    ]
    descriptors = [
        get_corruption_descriptor(name, version)
        for name, version in resolved_corruptions
    ]
    for descriptor in descriptors:
        if int(severity) not in descriptor.severity_values:
            raise ValueError(
                f"Corruption '{descriptor.name}@{descriptor.version}' severity "
                f"must be one of {descriptor.severity_values}."
            )

    load_ds_kwargs["return_raw_ds"] = True
    ds, tools = load_ds(**load_ds_kwargs)
    finalize_fn = tools["finalize_fn"]
    seed = load_ds_kwargs.get("seed", 0)

    datasets_out = []
    n_batches = 0
    for c_index, descriptor in enumerate(descriptors):

        def corrupt_fn(
            index: Any,
            sample: Any,
            descriptor: Any = descriptor,
            c_index: int = c_index,
        ) -> Any:
            s_seed = _seed_from_index(seed, index, salt=c_index * 1_000_003)
            img = sample["image"]
            img_corrupted = apply_corruption(
                img,
                name=descriptor.name,
                version=descriptor.version,
                severity=severity,
                seed=s_seed,
            )
            return _metadata_with_corruption(
                sample | {"image": img_corrupted},
                descriptor=descriptor,
                severity=severity,
                domain="image",
            )

        ds_c = ds.enumerate().map(
            corrupt_fn,
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
        ds_c, n_batches = finalize_fn(ds_c)
        datasets_out.append(ds_c)

    if return_list:
        return datasets_out, n_batches
    return datasets_out[0], n_batches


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


@overload
def create_minic_datasets(
    *args: Any,
    **kwargs: Any,
) -> Any: ...


def create_minic_datasets(*args: Any, **kwargs: Any) -> Any:
    """Create corrupted vision ``PipelineBundle``(s) (v2) or transitional v1 TF datasets.

    In v2, pass ``(source, split, spec: PipelineSpec, *, corruption_types,
    severity=3, loader_options, ...)`` to receive a single ``PipelineBundle``
    when ``corruption_types`` is a ``str`` or a ``list[PipelineBundle]`` for a
    sequence. Default Mini-C families resolve to version ``"2.0.0"``.
    """
    has_v2_spec = (len(args) >= 3 and isinstance(args[2], PipelineSpec)) or isinstance(
        kwargs.get("spec"), PipelineSpec
    )
    has_v2_options = kwargs.get("loader_options") is not None

    if has_v2_spec or has_v2_options:
        remaining = dict(kwargs)
        if len(args) >= 3:
            source, split, spec = args[0], args[1], args[2]
            if len(args) > 3:
                raise TypeError(
                    f"create_minic_datasets takes at most 3 positional arguments; got {len(args)}."
                )
        elif len(args) == 2:
            source, split = args[0], args[1]
            spec = remaining.pop("spec", None)
        elif len(args) == 1:
            source = args[0]
            split = remaining.pop("split", None)
            spec = remaining.pop("spec", None)
        else:
            if "source" not in remaining:
                raise TypeError(
                    "create_minic_datasets missing required argument 'source'."
                )
            source = remaining.pop("source")
            split = remaining.pop("split", None)
            spec = remaining.pop("spec", None)

        if "corruption_types" not in remaining:
            raise TypeError(
                "create_minic_datasets missing required keyword-only argument 'corruption_types'."
            )
        if "loader_options" not in remaining or remaining["loader_options"] is None:
            raise TypeError(
                "create_minic_datasets missing required keyword-only argument 'loader_options'."
            )

        return _create_minic_datasets_v2(
            source,
            split,
            spec,
            **remaining,
        )

    return _create_minic_datasets_v1(*args, **kwargs)


__all__ = [
    "CorruptedVisionSpec",
    "_LEGACY_MINIC_VERSIONS",
    "create_minic_datasets",
]
