"""Audio corruption registry re-exports and PipelineBundle dataset builder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, get_args, overload

from xylax.acoustic.configs import (
    AudioDomain,
    AudioPreset,
    default_output_key,
    frontend_output_kind,
)
from xylax.acoustic.host.corruptions import (
    DEFAULT_AUDIO_CORRUPTION_VERSION,
    AudioCorruptionTransform,
    apply_audio_corruption,
    corruption_max_input_rank,
    get_audio_corruption,
    has_audio_corruption,
    list_audio_corruption_versions,
    list_audio_corruptions,
    register_audio_corruption,
    resolve_audio_corruption_version,
)
from xylax.acoustic.host.corruptions.registry import _validate_severity
from xylax.core.protocols import (
    ArraySpec,
    BatchSchema,
    MixingScope,
    PipelineMode,
    RecordSource,
)
from xylax.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    ResolvedArtifacts,
    TopologySpec,
    _WrappedPipelineSpecMixin,
)

if TYPE_CHECKING:
    from xylax.core.cache import CachePolicy
    from xylax.core.filters import MetadataFilter
    from xylax.core.metadata import MetadataSidecar
    from xylax.jax.loader import PipelineBundle, _SourceSetup

_DEFAULT_SPEC_CACHE_MAX_BYTES = 32 * 1024**3
_DEFAULT_SPEC_CACHE_MAX_EXAMPLES = 1_000_000


def _freeze_config_mapping(
    config: Mapping[str, Any] | None,
) -> tuple[tuple[str, Any], ...] | None:
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise TypeError("corruption_config must be a mapping or None.")
    return tuple(sorted((str(k), v) for k, v in config.items()))


def _thaw_config_mapping(
    frozen: Sequence[tuple[str, Any]] | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if frozen is None:
        return None
    if isinstance(frozen, Mapping):
        return {str(k): v for k, v in frozen.items()}
    return {str(k): v for k, v in frozen}


def _merge_view_descriptors(
    base_plan: PipelinePlan,
    view_desc: Mapping[str, Any],
) -> tuple[Mapping[str, Any], ...]:
    if base_plan.view_descriptors:
        return tuple(
            dict(existing) | dict(view_desc) for existing in base_plan.view_descriptors
        )
    return (view_desc,)


class _CorruptedAudioSpecBase(_WrappedPipelineSpecMixin):
    """Zero-field shared validation and serialization for audio corruption spec wrappers."""

    if TYPE_CHECKING:

        @property
        def corruption_name(self) -> str: ...
        @property
        def severity(self) -> int: ...
        @property
        def corruption_config(self) -> tuple[tuple[str, Any], ...] | None: ...
        @property
        def corruption_version(self) -> str: ...

    def __post_init__(self) -> None:
        if isinstance(self.corruption_config, Mapping):
            object.__setattr__(
                self,
                "corruption_config",
                _freeze_config_mapping(self.corruption_config),
            )
        elif isinstance(self.corruption_config, list):
            object.__setattr__(
                self,
                "corruption_config",
                tuple((str(k), v) for k, v in self.corruption_config),
            )
        self.validate()

    def _validate_common(self) -> None:
        if not isinstance(self.base_spec, PipelineSpec):
            raise TypeError(
                f"base_spec must be a PipelineSpec; got {type(self.base_spec).__name__}."
            )
        if not isinstance(self.corruption_name, str) or not self.corruption_name:
            raise ValueError("corruption_name must be a non-empty string.")
        if not isinstance(self.corruption_version, str) or not self.corruption_version:
            raise ValueError("corruption_version must be a non-empty string.")
        get_audio_corruption(self.corruption_name, version=self.corruption_version)
        validated = _validate_severity(self.severity)
        object.__setattr__(self, "severity", validated)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["corruption_config"] = _thaw_config_mapping(self.corruption_config)
        return data


@dataclass(frozen=True)
class CorruptedAudioSpec(_CorruptedAudioSpecBase, PipelineSpec):
    """Frozen, serializable ``PipelineSpec`` wrapping an audio spec with one waveform corruption."""

    base_spec: PipelineSpec
    corruption_name: str
    severity: int
    corruption_domain: AudioDomain = "waveform"
    corruption_config: tuple[tuple[str, Any], ...] | None = None
    corruption_version: str = DEFAULT_AUDIO_CORRUPTION_VERSION

    def validate(self) -> Self:
        self._validate_common()
        if self.corruption_domain not in get_args(AudioDomain):
            raise ValueError("corruption_domain must be 'waveform' or 'spectrogram'.")
        if self.corruption_domain == "spectrogram":
            # This wrapper corrupts in HostStage.augment, before any frontend has produced features.
            raise ValueError(
                "CorruptedAudioSpec only applies waveform corruptions; use "
                "create_audio_corruption_datasets(..., corruption_domain='spectrogram'), "
                "which corrupts the materialized frontend output via CorruptedSpectrogramSpec."
            )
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
        transform = AudioCorruptionTransform(
            name=self.corruption_name,
            severity=self.severity,
            domain=self.corruption_domain,
            config=_thaw_config_mapping(self.corruption_config),
            version=self.corruption_version,
        )
        base_plan = self.base_spec.compile_with_artifacts(
            mode,
            artifacts=artifacts,
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )
        view_descriptors = _merge_view_descriptors(
            base_plan, transform.view_descriptor()
        )

        if start_cutpoint in ("host_ready", "device_frontend"):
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


@dataclass(frozen=True)
class CorruptedSpectrogramSpec(_CorruptedAudioSpecBase, PipelineSpec):
    """Frozen ``PipelineSpec`` reading materialized spectrograms and corrupting them on host."""

    base_spec: PipelineSpec
    corruption_name: str
    severity: int
    input_key: str = "features"
    corruption_config: tuple[tuple[str, Any], ...] | None = None
    corruption_version: str = DEFAULT_AUDIO_CORRUPTION_VERSION

    def validate(self) -> Self:
        self._validate_common()
        if not isinstance(self.input_key, str) or not self.input_key:
            raise ValueError("input_key must be a non-empty string.")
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
        from xylax.jax.stages import DeviceStage

        if mode != "eval":
            raise ValueError(
                "corruption_domain='spectrogram' only supports mode='eval'."
            )
        if start_cutpoint is not None and start_cutpoint != "host_ready":
            raise ValueError(
                "corruption_domain='spectrogram' only supports start_cutpoint="
                f"'host_ready' or None; got {start_cutpoint!r}."
            )
        base_plan = self.base_spec.compile_with_artifacts(
            "eval",
            artifacts=artifacts,
            start_cutpoint=None,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )
        _require_spectrogram_input_rank(
            base_plan,
            self.input_key,
            ((self.corruption_name, self.corruption_version),),
        )
        transform = AudioCorruptionTransform(
            name=self.corruption_name,
            severity=self.severity,
            domain="spectrogram",
            input_key=self.input_key,
            config=_thaw_config_mapping(self.corruption_config),
            version=self.corruption_version,
        )
        view_descriptors = _merge_view_descriptors(
            base_plan, transform.view_descriptor()
        )

        # Build float32 schema matching materialized spectrogram + coordinate leaves.
        schema_leaves: list[tuple[tuple[str, ...], ArraySpec]] = []
        for path, leaf_spec in base_plan.device_schema.to_leaves():
            if path == (self.input_key,):
                schema_leaves.append((path, ArraySpec(leaf_spec.shape, "float32")))
            else:
                schema_leaves.append((path, leaf_spec))
        schema = BatchSchema.from_leaves(schema_leaves)

        host = (
            HostStage(preprocess=(), augment=())
            if start_cutpoint == "host_ready"
            else HostStage(preprocess=(), augment=(transform,))
        )
        return PipelinePlan(
            host=host,
            device=DeviceStage(()),
            host_schema=schema,
            device_schema=schema,
            num_repeats=base_plan.num_repeats,
            supported_cutpoints=("host_ready",),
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


def _require_spectrogram_input_rank(
    base_plan: PipelinePlan,
    input_key: str,
    corruptions: Sequence[tuple[str, str]],
) -> None:
    """Reject corruptions that cannot accept the base plan's per-example features."""
    leaf = base_plan.device_schema.fields.get(input_key)
    if not isinstance(leaf, ArraySpec):
        raise ValueError(
            "corruption_domain='spectrogram' requires the base spec's eval device "
            f"schema to define array field '{input_key}'; got fields "
            f"{sorted(base_plan.device_schema.fields)}."
        )
    # The leading axis is the batch; an eval multi-crop view axis stays per-example.
    example_rank = len(leaf.shape) - 1
    for name, version in corruptions:
        max_rank = corruption_max_input_rank(name, version=version)
        if max_rank is not None and example_rank > max_rank:
            raise ValueError(
                f"Audio corruption '{name}@{version}' accepts per-example inputs of "
                f"rank <= {max_rank}, but spectrogram field '{input_key}' has "
                f"per-example rank {example_rank} (batch shape {leaf.shape})."
            )


def _materialize_spectrogram_base(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    policy: CachePolicy,
    data_dir: str | os.PathLike[str] | None,
    pre_filter: MetadataFilter | None,
) -> tuple[Any, _SourceSetup]:
    """Return the cached base store and the setup of the raw source it was built from."""
    from xylax.core.protocols import release_source_handles
    from xylax.jax.loader import _prepare_source

    base_plan = spec.compile(
        "eval",
        start_cutpoint=None,
        mixing_scope=loader_options.mixing_scope,
        data_shards=topology.effective_data_shards,
    )
    if base_plan.host.is_stochastic or base_plan.device.is_stochastic:
        raise ValueError(
            "corruption_domain='spectrogram' requires a deterministic eval pipeline."
        )
    setup = _prepare_source(
        source,
        (base_plan,),
        split=split,
        data_dir=data_dir,
        pre_filter=pre_filter,
        cache=policy,
    )
    try:
        store = _open_or_build_spectrogram_base(
            setup,
            spec,
            base_plan,
            loader_options=loader_options,
            topology=topology,
            policy=policy,
        )
    finally:
        release_source_handles(setup.raw_source)
    return store, setup


def _open_or_build_spectrogram_base(
    setup: _SourceSetup,
    spec: PipelineSpec,
    base_plan: PipelinePlan,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    policy: CachePolicy,
) -> Any:
    from xylax.core.cache import (
        compute_cache_fingerprint,
        describe_upstream_host_plan,
    )
    from xylax.jax.etl import materialize_device_cache
    from xylax.jax.loader import _merge_backend_versions

    source_digest = setup.provenance.digest
    assert source_digest is not None  # _prepare_source rejects unverified caching
    device_ops = getattr(base_plan.device, "ops", ())
    plan_desc = describe_upstream_host_plan(
        base_plan, "spectrogram_eval_full", device_ops=device_ops
    )
    backend_versions = _merge_backend_versions(spec, setup.source_backend_versions)
    fingerprint = compute_cache_fingerprint(
        source_digest=source_digest,
        pre_filter_digest=setup.pre_filter_digest,
        upstream_stage_plan_json=plan_desc,
        upstream_backend_versions=backend_versions,
        cutpoint="spectrogram_eval_full",
        froze_stochastic=False,
    )

    # materialize_device_cache reuses a matching store first and otherwise applies
    # the shared cache contract, including CacheError("invalid_path") for a missing
    # parent directory, so this entry point must not create directories itself.
    return materialize_device_cache(
        setup.active_source,
        base_plan,
        policy,
        resolved_cutpoint=None,
        fingerprint=fingerprint,
        loader_options=loader_options,
        topology=topology,
        froze_stochastic=False,
        run_key=None,
        source_name=setup.source_name,
        split_name=setup.split_name,
    )


@overload
def create_audio_corruption_datasets(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
    corruption_types: str,
    severity: int = 3,
    loader_options: LoaderOptions,
    corruption_domain: AudioDomain = "waveform",
    corruption_configs: Mapping[str, Mapping[str, Any]] | None = None,
    corruption_versions: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle: ...


@overload
def create_audio_corruption_datasets(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
    corruption_types: Sequence[str],
    severity: int = 3,
    loader_options: LoaderOptions,
    corruption_domain: AudioDomain = "waveform",
    corruption_configs: Mapping[str, Mapping[str, Any]] | None = None,
    corruption_versions: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> list[PipelineBundle]: ...


def create_audio_corruption_datasets(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
    corruption_types: str | Sequence[str],
    severity: int = 3,
    loader_options: LoaderOptions,
    corruption_domain: AudioDomain = "waveform",
    corruption_configs: Mapping[str, Mapping[str, Any]] | None = None,
    corruption_versions: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle | list[PipelineBundle]:
    """Create corrupted acoustic ``PipelineBundle``(s) for waveform or spectrogram domains.

    With ``corruption_domain="waveform"``, injects the corruption operator into
    ``HostStage.augment``. With ``corruption_domain="spectrogram"``, requires
    ``loader_options.mode == "eval"``, single-host topology (``process_count == 1``), and
    exactly one of ``cache`` or ``cache_dir``; materializes the full deterministic eval
    ``DeviceStage`` once via ``xylax.jax.etl`` and attaches ``DeviceStage(())`` to each
    returned ``PipelineBundle``. Built-in acoustic corruptions resolve to version
    ``"2.0.0"`` by default unless overridden via ``corruption_versions``.
    """
    from xylax.core.cache import CachePolicy, _corruption_base_cache
    from xylax.jax.loader import _load_bundles_for_specs
    from xylax.jax.topology import topology_from_jax

    if not isinstance(spec, PipelineSpec):
        raise TypeError(f"`spec` must be a PipelineSpec, got {type(spec).__name__}.")
    if not isinstance(loader_options, LoaderOptions):
        raise TypeError(
            f"`loader_options` must be a LoaderOptions, got {type(loader_options).__name__}."
        )
    validated_severity = _validate_severity(severity)
    if corruption_domain not in get_args(AudioDomain):
        raise ValueError("corruption_domain must be 'waveform' or 'spectrogram'.")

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

    if corruption_configs is not None and not isinstance(corruption_configs, Mapping):
        raise TypeError("corruption_configs must be a mapping or None.")
    if corruption_versions is not None and not isinstance(corruption_versions, Mapping):
        raise TypeError("corruption_versions must be a mapping or None.")

    resolved_corruptions = [
        (name, resolve_audio_corruption_version(name, corruption_versions))
        for name in c_list
    ]

    if corruption_domain == "waveform":
        if cache_dir is not None:
            raise ValueError(
                "`cache_dir` is only supported when `corruption_domain='spectrogram'`; "
                "pass `cache: CachePolicy` for waveform corruptions."
            )
        wrapped_specs = [
            CorruptedAudioSpec(
                base_spec=spec,
                corruption_name=name,
                severity=validated_severity,
                corruption_domain="waveform",
                corruption_config=_freeze_config_mapping(
                    corruption_configs.get(name)
                    if corruption_configs is not None
                    else None
                ),
                corruption_version=version,
            )
            for name, version in resolved_corruptions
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
        return bundles[0] if return_single else bundles

    # Spectrogram domain: deterministic single-host eval materialization once.
    if loader_options.mode != "eval":
        raise ValueError(
            "corruption_domain='spectrogram' requires `loader_options.mode == 'eval'`."
        )
    resolved_topology = topology_from_jax() if topology is None else topology
    if not isinstance(resolved_topology, TopologySpec):
        raise TypeError(
            f"`topology` must be a TopologySpec or None, got {type(resolved_topology).__name__}."
        )
    if resolved_topology.process_count != 1:
        raise ValueError(
            "corruption_domain='spectrogram' requires single-host execution "
            f"(`topology.process_count == 1`), got process_count={resolved_topology.process_count}."
        )
    if (cache is None) == (cache_dir is None):
        raise ValueError(
            "Specify exactly one of `cache` or `cache_dir` when "
            "`corruption_domain='spectrogram'`."
        )
    if cache is not None:
        if not isinstance(cache, CachePolicy):
            raise TypeError(
                f"`cache` must be a CachePolicy, got {type(cache).__name__}."
            )
        if cache.cutpoint != "auto":
            raise ValueError(
                "corruption_domain='spectrogram' caches the full deterministic eval "
                "output as its base, so `cache` accepts only cutpoint='auto'; "
                f"got cutpoint={cache.cutpoint!r}."
            )
        base_policy = cache
    else:
        assert cache_dir is not None
        base_policy = CachePolicy(
            Path(cache_dir) / "spectrogram_base",
            max_bytes=_DEFAULT_SPEC_CACHE_MAX_BYTES,
            max_examples=_DEFAULT_SPEC_CACHE_MAX_EXAMPLES,
        )

    if isinstance(spec, AudioPreset):
        if frontend_output_kind(spec.frontend) == "waveform":
            raise ValueError(
                "corruption_domain='spectrogram' requires a spectrogram frontend, "
                "not 'raw_waveform'."
            )
        output_key = spec.output_key or default_output_key(spec.frontend)
    else:
        output_key = "features"

    _require_spectrogram_input_rank(
        spec.compile(
            "eval",
            start_cutpoint=None,
            mixing_scope=loader_options.mixing_scope,
            data_shards=resolved_topology.effective_data_shards,
        ),
        output_key,
        resolved_corruptions,
    )
    cached_store, raw_setup = _materialize_spectrogram_base(
        source,
        spec,
        split=split,
        loader_options=loader_options,
        topology=resolved_topology,
        policy=base_policy,
        data_dir=data_dir,
        pre_filter=pre_filter,
    )

    spectrogram_specs = [
        CorruptedSpectrogramSpec(
            base_spec=spec,
            corruption_name=name,
            severity=validated_severity,
            input_key=output_key,
            corruption_config=_freeze_config_mapping(
                corruption_configs.get(name) if corruption_configs is not None else None
            ),
            corruption_version=version,
        )
        for name, version in resolved_corruptions
    ]
    spec_bundles = _load_bundles_for_specs(
        cached_store,
        spectrogram_specs,
        loader_options=loader_options,
        topology=resolved_topology,
        sidecar=sidecar,
        lineage=raw_setup,
    )
    return spec_bundles[0] if return_single else spec_bundles


__all__ = [
    "CorruptedAudioSpec",
    "CorruptedSpectrogramSpec",
    "apply_audio_corruption",
    "create_audio_corruption_datasets",
    "get_audio_corruption",
    "has_audio_corruption",
    "list_audio_corruption_versions",
    "list_audio_corruptions",
    "register_audio_corruption",
]
