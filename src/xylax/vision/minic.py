"""Vision corruption dataset builder returning PipelineBundle instances."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import os
from typing import TYPE_CHECKING, Any, Self, overload

from xylax.core.protocols import MixingScope, PipelineMode
from xylax.core.specs import (
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    ResolvedArtifacts,
    TopologySpec,
    _WrappedPipelineSpecMixin,
)
from xylax.vision.host.corruptions.registry import (
    _MINIC_VERSIONS as _LEGACY_MINIC_VERSIONS,
)

if TYPE_CHECKING:
    from xylax.core.cache import CachePolicy
    from xylax.core.filters import MetadataFilter
    from xylax.core.metadata import MetadataSidecar
    from xylax.core.protocols import RecordSource
    from xylax.jax.loader import PipelineBundle


@dataclass(frozen=True)
class CorruptedVisionSpec(_WrappedPipelineSpecMixin):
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

    def compile_with_artifacts(
        self,
        mode: PipelineMode,
        *,
        artifacts: ResolvedArtifacts,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        import xylax.vision.host.corruptions as host_corruptions

        descriptor = host_corruptions.get_corruption_descriptor(
            self.corruption_name, self.corruption_version
        )
        transform = host_corruptions.VisionCorruptionTransform(
            name=self.corruption_name,
            version=self.corruption_version,
            severity=self.severity,
            domain=self.corruption_domain,
        )
        base_plan = self.base_spec.compile_with_artifacts(
            mode,
            artifacts=artifacts,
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
            host = replace(base_plan.host, augment=(transform, *base_plan.host.augment))
        return PipelinePlan(
            host=host,
            device=base_plan.device,
            host_schema=base_plan.host_schema,
            device_schema=base_plan.device_schema,
            num_repeats=base_plan.num_repeats,
            supported_cutpoints=base_plan.supported_cutpoints,
            view_descriptors=view_descriptors,
            layout=base_plan.layout,
            resolved_artifacts=base_plan.resolved_artifacts,
        )

    def compile(
        self,
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        return self.compile_with_artifacts(
            mode,
            artifacts=self.resolve_artifacts(),
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )


def _resolve_corruption_version(
    name: str,
    requested: Mapping[str, str] | None,
) -> str:
    import xylax.vision.host.corruptions as host_corruptions

    if requested is not None and name in requested:
        return requested[name]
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
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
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
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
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
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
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
    from xylax.core.cache import _corruption_base_cache
    from xylax.jax.loader import _load_bundles_for_specs
    import xylax.vision.host.corruptions as host_corruptions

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

    wrapped_specs = [
        CorruptedVisionSpec(
            base_spec=spec,
            corruption_name=descriptor.name,
            corruption_version=descriptor.version,
            corruption_identity=descriptor.identity,
            severity=severity,
            corruption_domain="image",
        )
        for descriptor in descriptors
    ]
    bundles = _load_bundles_for_specs(
        source,
        wrapped_specs,
        split=split,
        loader_options=loader_options,
        data_dir=data_dir,
        topology=topology,
        cache=_corruption_base_cache(cache),
        sidecar=sidecar,
        pre_filter=pre_filter,
    )

    if return_single:
        return bundles[0]
    return bundles


__all__ = [
    "CorruptedVisionSpec",
    "create_minic_datasets",
]
