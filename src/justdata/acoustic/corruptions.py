"""Audio corruption registry re-exports and PipelineBundle dataset builder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, get_args, overload

from justdata.acoustic.configs import (
    AudioDomain,
    AudioPreset,
    default_output_key,
    frontend_output_kind,
)
from justdata.acoustic.host.corruptions import (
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
from justdata.acoustic.host.corruptions.registry import _validate_severity
from justdata.core.protocols import (
    ArraySpec,
    BatchSchema,
    MixingScope,
    PipelineMode,
    RecordSource,
)
from justdata.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    TopologySpec,
    _SerializableConfig,
)

if TYPE_CHECKING:
    from justdata.core.cache import CachePolicy
    from justdata.core.filters import MetadataFilter
    from justdata.core.metadata import MetadataSidecar
    from justdata.jax.loader import PipelineBundle

_DEFAULT_SPEC_CACHE_MAX_BYTES = 32 * 1024**3
_DEFAULT_SPEC_CACHE_MAX_EXAMPLES = 1_000_000


def _resolve_pipeline_spec_class(qualified_type: str) -> type[PipelineSpec]:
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


@dataclass(frozen=True)
class CorruptedAudioSpec(PipelineSpec):
    """Frozen, serializable ``PipelineSpec`` wrapping an audio spec with one waveform corruption."""

    base_spec: PipelineSpec
    corruption_name: str
    severity: int
    corruption_domain: AudioDomain = "waveform"
    corruption_config: tuple[tuple[str, Any], ...] | None = None
    corruption_version: str = DEFAULT_AUDIO_CORRUPTION_VERSION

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

    def validate(self) -> Self:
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

    def to_dict(self) -> dict[str, Any]:
        base_cls = type(self.base_spec)
        data = super().to_dict()
        data["base_spec_type"] = f"{base_cls.__module__}.{base_cls.__qualname__}"
        data["corruption_config"] = _thaw_config_mapping(self.corruption_config)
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
        transform = AudioCorruptionTransform(
            name=self.corruption_name,
            severity=self.severity,
            domain=self.corruption_domain,
            config=_thaw_config_mapping(self.corruption_config),
            version=self.corruption_version,
        )
        base_plan = self.base_spec.compile(
            mode,
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )
        view_desc = transform.view_descriptor()
        if base_plan.view_descriptors:
            view_descriptors: tuple[Mapping[str, Any], ...] = tuple(
                dict(existing) | view_desc for existing in base_plan.view_descriptors
            )
        else:
            view_descriptors = (view_desc,)

        if start_cutpoint in ("host_ready", "device_frontend"):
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


@dataclass(frozen=True)
class CorruptedSpectrogramSpec(PipelineSpec):
    """Frozen ``PipelineSpec`` reading materialized spectrograms and corrupting them on host."""

    base_spec: PipelineSpec
    corruption_name: str
    severity: int
    input_key: str = "features"
    corruption_config: tuple[tuple[str, Any], ...] | None = None
    corruption_version: str = DEFAULT_AUDIO_CORRUPTION_VERSION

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

    def validate(self) -> Self:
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
        if not isinstance(self.input_key, str) or not self.input_key:
            raise ValueError("input_key must be a non-empty string.")
        return self

    def to_dict(self) -> dict[str, Any]:
        base_cls = type(self.base_spec)
        data = super().to_dict()
        data["base_spec_type"] = f"{base_cls.__module__}.{base_cls.__qualname__}"
        data["corruption_config"] = _thaw_config_mapping(self.corruption_config)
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
        from justdata.jax.stages import DeviceStage

        if mode != "eval":
            raise ValueError(
                "corruption_domain='spectrogram' only supports mode='eval'."
            )
        if start_cutpoint is not None and start_cutpoint != "host_ready":
            raise ValueError(
                "corruption_domain='spectrogram' only supports start_cutpoint="
                f"'host_ready' or None; got {start_cutpoint!r}."
            )
        base_plan = self.base_spec.compile(
            "eval",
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
        view_desc = transform.view_descriptor()
        if base_plan.view_descriptors:
            view_descriptors: tuple[Mapping[str, Any], ...] = tuple(
                dict(existing) | view_desc for existing in base_plan.view_descriptors
            )
        else:
            view_descriptors = (view_desc,)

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
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    policy: CachePolicy,
    data_dir: str | os.PathLike[str] | None,
    pre_filter: MetadataFilter | None,
) -> Any:
    from justdata.core.cache import (
        _describe_transform,
        compute_cache_fingerprint,
        open_cached_store,
    )
    from justdata.core.engine import IndexedRecordSource
    from justdata.core.filters import validate_metadata_filter
    from justdata.core.replay import collect_backend_versions
    from justdata.jax.etl import materialize_device_cache
    from justdata.jax.loader import _resolve_sources

    validated_filter = validate_metadata_filter(pre_filter)
    raw_source, has_admitted, _source_desc, source_name, split_name = _resolve_sources(
        source, split, data_dir=data_dir
    )
    if has_admitted and validated_filter is not None:
        raise ValueError(
            "`pre_filter` is not allowed when loading an AdmittedInventory; "
            "apply selection filters during `admit_inventory()`."
        )

    raw_source_digest = raw_source.source_digest()
    pre_filter_digest: str | None = None
    active_source: RecordSource = raw_source
    if validated_filter is not None:
        selected_indices, pre_filter_digest = validated_filter.select_with_digest(
            raw_source
        )
        active_source = IndexedRecordSource(
            raw_source,
            selected_indices,
            pre_filter_digest=pre_filter_digest,
        )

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

    device_ops = getattr(base_plan.device, "ops", ())
    plan_desc = {
        "cutpoint": "spectrogram_eval_full",
        "host_ops": [
            _describe_transform(op)
            for op in (*base_plan.host.preprocess, *base_plan.host.augment)
        ],
        "device_ops": [_describe_transform(op) for op in device_ops],
    }
    backend_versions = collect_backend_versions(spec.backend_versions())
    fingerprint = compute_cache_fingerprint(
        source_digest=raw_source_digest,
        pre_filter_digest=pre_filter_digest,
        upstream_stage_plan_json=plan_desc,
        upstream_backend_versions=backend_versions,
        cutpoint="spectrogram_eval_full",
        froze_stochastic=False,
    )

    existing = open_cached_store(policy, expected_fingerprint=fingerprint)
    if existing is not None:
        return existing

    Path(policy.path).absolute().parent.mkdir(parents=True, exist_ok=True)
    return materialize_device_cache(
        active_source,
        base_plan,
        policy,
        resolved_cutpoint=None,
        fingerprint=fingerprint,
        loader_options=loader_options,
        topology=topology,
        froze_stochastic=False,
        run_key=None,
        source_name=source_name,
        split_name=split_name,
    )


@overload
def create_audio_corruption_datasets(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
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
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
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
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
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
    ``DeviceStage`` once via ``justdata.jax.etl`` and attaches ``DeviceStage(())`` to each
    returned ``PipelineBundle``. Built-in acoustic corruptions resolve to version
    ``"2.0.0"`` by default unless overridden via ``corruption_versions``.
    """
    from justdata.core.cache import CachePolicy, _corruption_base_cache
    from justdata.jax.loader import load
    from justdata.jax.topology import topology_from_jax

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
        base_cache = _corruption_base_cache(cache)
        bundles: list[PipelineBundle] = []
        for name, version in resolved_corruptions:
            cfg = (
                corruption_configs.get(name) if corruption_configs is not None else None
            )
            wrapped = CorruptedAudioSpec(
                base_spec=spec,
                corruption_name=name,
                severity=validated_severity,
                corruption_domain="waveform",
                corruption_config=_freeze_config_mapping(cfg),
                corruption_version=version,
            )
            bundles.append(
                load(
                    source,
                    split,
                    wrapped,
                    loader_options=loader_options,
                    data_dir=data_dir,
                    topology=topology,
                    cache=base_cache,
                    sidecar=sidecar,
                    pre_filter=pre_filter,
                )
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
    cached_store = _materialize_spectrogram_base(
        source,
        split,
        spec,
        loader_options=loader_options,
        topology=resolved_topology,
        policy=base_policy,
        data_dir=data_dir,
        pre_filter=pre_filter,
    )

    spec_bundles: list[PipelineBundle] = []
    for name, version in resolved_corruptions:
        cfg = corruption_configs.get(name) if corruption_configs is not None else None
        wrapped_spec = CorruptedSpectrogramSpec(
            base_spec=spec,
            corruption_name=name,
            severity=validated_severity,
            input_key=output_key,
            corruption_config=_freeze_config_mapping(cfg),
            corruption_version=version,
        )
        spec_bundles.append(
            load(
                cached_store,
                None,
                wrapped_spec,
                loader_options=loader_options,
                topology=resolved_topology,
                cache=None,
                sidecar=sidecar,
                pre_filter=None,
            )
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
