"""Pure-JAX pipeline loading, bundle descriptors, and committed-batch replay entrypoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import os
from typing import TYPE_CHECKING, Any, get_args

import jax
from jax.sharding import Sharding
from loguru import logger

from justdata.core.executed_config import ExecutedConfig
from justdata.core.filters import MetadataFilter, validate_metadata_filter
from justdata.core.metadata import (
    MetadataMode,
    MetadataSidecar,
    combined_view_metadata,
    validate_sidecar_usage,
)
from justdata.core.protocols import (
    HOST_CUTPOINTS,
    ArraySpec,
    BatchSchema,
    DeviceTransform,
    PipelineMode,
    RecordSource,
    get_source_provenance,
)
from justdata.core.replay import (
    REPLAY_SCHEMA_V2,
    ReplayError,
    ReplayState,
    canonical_source_digest,
    collect_backend_versions,
)
from justdata.core.sources import get_source_loader
from justdata.core.specs import LoaderOptions, PipelinePlan, PipelineSpec, TopologySpec
from justdata.jax.etl import materialize_device_cache
from justdata.jax.prefetch import (
    DeviceBatchIterator,
    DevicePrefetcher,
    ReadyBatchIterator,
    resolve_device_sharding,
)
from justdata.jax.prng import make_run_key
from justdata.jax.stages import DeviceStage
from justdata.jax.topology import topology_from_jax

if TYPE_CHECKING:
    from justdata.core.cache import CachePolicy
    from justdata.core.engine import HostBatchIterator
    from justdata.core.inventory import AdmittedInventory


def _specialize_schema(schema: BatchSchema, batch_size: int) -> BatchSchema:
    """Bind leading ``None`` batch dims on rank >= 1 leaves while keeping rank-0 scalars."""
    specialized: list[tuple[tuple[str, ...], ArraySpec]] = []
    for path, spec in schema.to_leaves():
        if len(spec.shape) >= 1 and spec.shape[0] is None:
            new_spec = ArraySpec(shape=(batch_size, *spec.shape[1:]), dtype=spec.dtype)
        else:
            new_spec = spec
        specialized.append((path, new_spec))
    return BatchSchema.from_leaves(specialized) if specialized else schema


def _is_admitted_inventory(obj: Any) -> bool:
    from justdata.core.engine import ConcatRecordSource, IndexedRecordSource
    from justdata.core.inventory import AdmittedInventory

    if isinstance(obj, AdmittedInventory):
        return True
    if isinstance(obj, ConcatRecordSource):
        return any(_is_admitted_inventory(child) for child in obj.sources)
    if isinstance(obj, IndexedRecordSource):
        return _is_admitted_inventory(obj.source)
    return False


def _normalize_splits(
    split: str | Sequence[str] | None,
) -> list[str]:
    if split is None:
        return []
    if isinstance(split, str):
        if not split:
            raise ValueError("`split` must be a non-empty string.")
        return [split]
    if isinstance(split, bytes) or not isinstance(split, Sequence):
        raise TypeError("`split` must be a string, sequence of strings, or None.")
    splits = list(split)
    if not splits or any(not isinstance(s, str) or not s for s in splits):
        raise ValueError("`split` must contain non-empty strings.")
    return splits


def _resolve_sources(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> tuple[RecordSource, bool, dict[str, Any], str, str]:
    """Resolve URI string(s) or ``RecordSource``(s) into a single ``RecordSource``."""
    from justdata.core.engine import ConcatRecordSource

    items: list[str | RecordSource]
    if isinstance(source, str) or isinstance(source, RecordSource):
        items = [source]
    elif isinstance(source, Sequence) and not isinstance(source, bytes):
        items = list(source)
        if not items:
            raise ValueError("`source` sequence must not be empty.")
    else:
        raise TypeError(
            "`source` must be a URI string, a RecordSource, or a sequence of them; "
            f"got {type(source).__name__}."
        )

    splits = _normalize_splits(split)
    has_admitted = False
    resolved: list[RecordSource] = []
    split_names: list[str] = []
    source_labels: list[str] = []

    for item in items:
        if isinstance(item, str):
            if not splits:
                raise ValueError(
                    f"`split` is required when loading URI source {item!r}."
                )
            loader = get_source_loader(item)
            loaded = loader(item, splits, data_dir=data_dir)
            if not loaded:
                raise ValueError(
                    f"Source loader for {item!r} returned no RecordSource splits."
                )
            resolved.extend(loaded)
            if len(loaded) == len(splits):
                split_names.extend(splits)
            else:
                split_names.extend(f"{item}[{i}]" for i in range(len(loaded)))
            source_labels.append(item)
        elif isinstance(item, RecordSource):
            if _is_admitted_inventory(item):
                has_admitted = True
            resolved.append(item)
            split_names.append(splits[0] if len(splits) == 1 else "")
            source_labels.append(type(item).__name__)
        else:
            raise TypeError(
                "Each source item must be a URI string or RecordSource; "
                f"got {type(item).__name__}."
            )

    if len(resolved) == 1:
        final_source = resolved[0]
    else:
        final_source = ConcatRecordSource(resolved, split_names=split_names)

    descriptor: dict[str, Any] = {
        "sources": source_labels,
        "splits": splits,
        "num_examples": len(final_source),
        "is_admitted_inventory": has_admitted,
    }
    source_name = ",".join(source_labels)
    split_name = ",".join(splits)
    return final_source, has_admitted, descriptor, source_name, split_name


def _check_sources_emit_host_keys(
    source: RecordSource, host_schema: BatchSchema
) -> None:
    """Reject a source that declares it cannot emit a top-level ``host_schema`` field.

    Sources opt in through ``missing_record_keys()`` (key to reason); without this
    check the gap surfaces only as a missing leaf when the first batch is validated.
    """
    from justdata.core.engine import ConcatRecordSource

    children = source.sources if isinstance(source, ConcatRecordSource) else (source,)
    for child in children:
        missing_record_keys = getattr(child, "missing_record_keys", None)
        if missing_record_keys is None:
            continue
        for key, reason in missing_record_keys().items():
            if key in host_schema:
                raise ValueError(
                    f"The compiled host_schema requires leaf {key!r}, but {reason}."
                )


def _make_sidecar_tracking_handler(
    sidecar: MetadataSidecar,
    source: RecordSource,
    view_descriptors: tuple[Mapping[str, Any], ...],
):
    combined_view_meta = combined_view_metadata(view_descriptors)

    def _on_consume(tracking: Any) -> None:
        global_record_indices, _view_ids, padding_mask = tracking
        sidecar.record_batch(
            source,
            global_record_indices,
            padding_mask,
            view_metadata=combined_view_meta,
        )

    return _on_consume


@dataclass(frozen=True)
class PipelineBundle:
    """Immutable descriptor of a compiled v2.0 pipeline (holds zero OS resources)."""

    mode: PipelineMode
    spec: PipelineSpec
    topology: TopologySpec
    config: ExecutedConfig
    cardinality: int
    run_key: jax.Array
    host_schema: BatchSchema
    device_schema: BatchSchema
    device_transform: DeviceTransform
    _source: RecordSource = field(repr=False)
    _plan: PipelinePlan = field(repr=False)
    _loader_options: LoaderOptions = field(repr=False)
    _sidecar: MetadataSidecar | None = field(default=None, repr=False)
    _bound_epoch: int | None = field(default=None, repr=False)
    _bound_epoch_is_replay: bool = field(default=False, repr=False)
    _start_batch: int = field(default=0, repr=False)
    _source_name: str = field(default="", repr=False)
    _split_name: str = field(default="", repr=False)

    def _resolve_epoch(self, epoch: int | None) -> int:
        if epoch is None:
            return self._bound_epoch if self._bound_epoch is not None else 0
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError(f"`epoch` must be a non-negative integer, got {epoch!r}.")
        if self._bound_epoch is not None and epoch != self._bound_epoch:
            if self._bound_epoch_is_replay:
                raise ReplayError(
                    "invalid_replay_cursor",
                    "epoch_mismatch",
                    f"Replay bundle is bound to epoch {self._bound_epoch}, got epoch={epoch}.",
                )
            raise ValueError(
                f"Stochastic-freeze cached bundle is bound to epoch {self._bound_epoch}, "
                f"got epoch={epoch}."
            )
        return epoch

    def iter_host(
        self,
        *,
        epoch: int | None = None,
        metadata_mode: MetadataMode | None = None,
    ) -> HostBatchIterator:
        """Return a context-managed ``HostBatchIterator`` yielding host NumPy batches."""
        from justdata.core.engine import build_host_iterator

        resolved_epoch = self._resolve_epoch(epoch)
        effective_mode = (
            self._loader_options.metadata_mode
            if metadata_mode is None
            else metadata_mode
        )
        if effective_mode not in get_args(MetadataMode):
            raise ValueError(
                f"metadata_mode must be 'none', 'numeric_only', or 'full'; got {effective_mode!r}."
            )
        validate_sidecar_usage(
            self._sidecar,
            metadata_mode=effective_mode,
            process_count=self.topology.process_count,
        )
        return build_host_iterator(
            self._source,
            self._plan,
            loader_options=self._loader_options,
            topology=self.topology,
            epoch=resolved_epoch,
            start_batch=self._start_batch,
            metadata_mode=effective_mode,
            sidecar=self._sidecar,
            trace_span=jax.profiler.TraceAnnotation,
            return_host_tracking=False,
            source_name=self._source_name,
            split_name=self._split_name,
        )

    def iter_device(
        self,
        *,
        sharding: Sharding | None = None,
        prefetch: int | None = None,
        epoch: int | None = None,
        validate_every_batch: bool = False,
    ) -> DeviceBatchIterator:
        """Return a context-managed H2D ``DeviceBatchIterator``.

        ``prefetch=None`` resolves to ``0`` when ``num_workers == 0`` (host iteration and
        H2D run synchronously on the consumer thread) and to ``2`` otherwise (a background
        ``justdata-device-prefetch`` thread). An explicit integer always overrides.
        """
        from justdata.core.engine import build_host_iterator

        resolved_epoch = self._resolve_epoch(epoch)
        if self._loader_options.metadata_mode == "full":
            raise ValueError(
                "metadata_mode='full' is only supported on iter_host(); "
                "use metadata_mode='numeric_only' or 'none' for iter_device()/iter_ready()."
            )

        resolved_sharding = resolve_device_sharding(sharding, self.topology)
        if prefetch is None:
            resolved_prefetch = 0 if self._loader_options.num_workers == 0 else 2
        else:
            resolved_prefetch = prefetch
        track_sidecar = self._sidecar is not None
        on_consume = (
            _make_sidecar_tracking_handler(
                self._sidecar,
                self._source,
                self._plan.view_descriptors,
            )
            if self._sidecar is not None
            else None
        )
        on_clean_close = (
            self._sidecar.flush
            if self._sidecar is not None and not self._sidecar.immutable
            else None
        )

        host_iter = build_host_iterator(
            self._source,
            self._plan,
            loader_options=self._loader_options,
            topology=self.topology,
            epoch=resolved_epoch,
            start_batch=self._start_batch,
            metadata_mode=self._loader_options.metadata_mode,
            sidecar=None,
            trace_span=jax.profiler.TraceAnnotation,
            return_host_tracking=track_sidecar,
            source_name=self._source_name,
            split_name=self._split_name,
        )

        prefetcher = DevicePrefetcher(
            host_iter,
            topology=self.topology,
            global_batch_size=self._loader_options.global_batch_size,
            sharding=resolved_sharding,
            prefetch=resolved_prefetch,
            expected_schema=self.host_schema,
            metadata_mode=self._loader_options.metadata_mode,
            validate_every_batch=validate_every_batch,
            cardinality=self.cardinality,
            expect_tracking=track_sidecar,
            on_consume_tracking=on_consume,
            on_clean_close=on_clean_close,
        )
        return DeviceBatchIterator(prefetcher)

    def iter_ready(
        self,
        *,
        key: jax.Array | None = None,
        sharding: Sharding | None = None,
        prefetch: int | None = None,
        epoch: int | None = None,
        validate_every_batch: bool = False,
    ) -> ReadyBatchIterator:
        """Return a context-managed ``ReadyBatchIterator`` running ``device_transform``.

        JIT-compiles ``device_transform`` when ``num_workers > 0`` and executes eagerly
        when ``num_workers == 0``. ``prefetch`` resolves as in ``iter_device``, so
        ``num_workers == 0`` alone runs host and device synchronously on the consumer
        thread. Defaults ``key=None`` to ``self.run_key`` when
        ``device_transform.is_stochastic`` is True.
        """
        device_iter = self.iter_device(
            sharding=sharding,
            prefetch=prefetch,
            epoch=epoch,
            validate_every_batch=validate_every_batch,
        )
        return ReadyBatchIterator(
            device_iter,
            self.device_transform,
            key=key,
            run_key=self.run_key,
            jit_compile=self._loader_options.num_workers > 0,
        )

    def describe(self) -> str:
        """Return a human-readable summary of host/device stages, schemas, and topology."""
        lines = [
            f"PipelineBundle(mode={self.mode!r}, spec={type(self.spec).__name__}, "
            f"cardinality={self.cardinality}, data_shards={self.topology.effective_data_shards}, "
            f"dp_processes={self.topology.effective_dp_process_count})",
            "[Host/Grain]",
            f"  preprocess: {[type(op).__name__ for op in self._plan.host.preprocess]}",
            f"  augment:    {[type(op).__name__ for op in self._plan.host.augment]}",
            "  host_schema:",
        ]
        for path, spec in self.host_schema.to_leaves():
            lines.append(f"    {'.'.join(path)}: {spec.dtype}{list(spec.shape)}")
        lines.append("[Device/JAX]")
        if isinstance(self.device_transform, DeviceStage):
            for idx, op in enumerate(self.device_transform.ops):
                cp = f", cutpoint={op.cutpoint!r}" if op.cutpoint else ""
                lines.append(
                    f"  [{idx}] {type(op).__name__}(scope={op.scope!r}, "
                    f"stochastic={op.is_stochastic}{cp})"
                )
        else:
            lines.append(
                f"  {type(self.device_transform).__name__}(stochastic={self.device_transform.is_stochastic})"
            )
        lines.append("  device_schema:")
        for path, spec in self.device_schema.to_leaves():
            lines.append(f"    {'.'.join(path)}: {spec.dtype}{list(spec.shape)}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ReplayEpoch:
    """Bound replay epoch handle returning a resumable bundle and cursor metadata."""

    bundle: PipelineBundle
    state: ReplayState
    remaining_batches: int
    remaining_examples: int


def _assemble_pipeline_bundle(
    active_source: RecordSource,
    spec: PipelineSpec,
    active_plan: PipelinePlan,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    source_descriptor: Mapping[str, Any],
    backend_versions: Mapping[str, str],
    run_key: jax.Array | None = None,
    pre_filter: Mapping[str, Any] | None = None,
    pre_filter_digest: str | None = None,
    cache_descriptor: Mapping[str, Any] | None = None,
    sidecar: MetadataSidecar | None = None,
    bound_epoch: int | None = None,
    source_name: str = "",
    split_name: str = "",
) -> PipelineBundle:
    """Assemble a specialized ``PipelineBundle`` and ``ExecutedConfig`` snapshot."""
    from justdata.core.engine import compute_epoch_cardinality

    cardinality = compute_epoch_cardinality(
        len(active_source),
        global_batch_size=loader_options.global_batch_size,
        drop_remainder=loader_options.effective_drop_remainder,
    )
    host_batch_size = topology.host_batch_size(loader_options.global_batch_size)
    host_schema = _specialize_schema(active_plan.host_schema, host_batch_size)
    device_schema = _specialize_schema(
        active_plan.device_schema, loader_options.global_batch_size
    )
    resolved_run_key = (
        make_run_key(loader_options.seed, loader_options.view)
        if run_key is None
        else run_key
    )
    sidecar_descriptor = (
        None
        if sidecar is None
        else {
            "immutable": sidecar.immutable,
            "path": None if sidecar.path is None else os.fspath(sidecar.path),
            "policy": sidecar.policy,
        }
    )
    config = ExecutedConfig.from_v2(
        spec=spec,
        source=source_descriptor,
        loader_options=loader_options,
        topology=topology,
        backend_versions=backend_versions,
        pre_filter=pre_filter,
        pre_filter_digest=pre_filter_digest,
        mixing_scope=loader_options.mixing_scope,
        cache=cache_descriptor,
        sidecar=sidecar_descriptor,
        host_schema=host_schema,
        device_schema=device_schema,
    )
    return PipelineBundle(
        mode=loader_options.mode,
        spec=spec,
        topology=topology,
        config=config,
        cardinality=cardinality,
        run_key=resolved_run_key,
        host_schema=host_schema,
        device_schema=device_schema,
        device_transform=active_plan.device,
        _source=active_source,
        _plan=active_plan,
        _loader_options=loader_options,
        _sidecar=sidecar,
        _bound_epoch=bound_epoch,
        _bound_epoch_is_replay=False,
        _start_batch=0,
        _source_name=source_name,
        _split_name=split_name,
    )


def _build_bundle(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
    replay: bool = False,
) -> tuple[PipelineBundle, str | None, str | None, int, dict[str, str]]:
    from justdata.core.engine import IndexedRecordSource

    if not isinstance(spec, PipelineSpec):
        raise TypeError(f"`spec` must be a PipelineSpec, got {type(spec).__name__}.")
    if not isinstance(loader_options, LoaderOptions):
        raise TypeError(
            f"`loader_options` must be a LoaderOptions, got {type(loader_options).__name__}."
        )

    resolved_topology = topology_from_jax() if topology is None else topology
    if not isinstance(resolved_topology, TopologySpec):
        raise TypeError(
            f"`topology` must be a TopologySpec or None, got {type(resolved_topology).__name__}."
        )
    resolved_topology.validate_global_batch_size(loader_options.global_batch_size)

    validated_filter = validate_metadata_filter(pre_filter)
    validate_sidecar_usage(
        sidecar,
        metadata_mode=loader_options.metadata_mode,
        process_count=resolved_topology.process_count,
    )

    full_plan = spec.compile(
        loader_options.mode,
        start_cutpoint=None,
        mixing_scope=loader_options.mixing_scope,
        data_shards=resolved_topology.effective_data_shards,
    )
    raw_source, has_admitted, source_descriptor, source_name, split_name = (
        _resolve_sources(source, split, data_dir=data_dir)
    )
    _check_sources_emit_host_keys(raw_source, full_plan.host_schema)
    if has_admitted and validated_filter is not None:
        raise ValueError(
            "`pre_filter` is not allowed when loading an AdmittedInventory; "
            "apply selection filters during `admit_inventory()`."
        )

    provenance = get_source_provenance(raw_source)
    raw_source_digest = provenance.digest
    source_descriptor["source_digest"] = raw_source_digest
    if raw_source_digest is None:
        if replay:
            raise ReplayError(
                "unsupported_replay",
                "unverified_source_provenance",
                f"Source {source_name!r} has unverified provenance (no source digest); "
                "replay needs a verified source or an explicit fingerprint.",
            )
        if cache is not None:
            from justdata.core.cache import CacheError

            raise CacheError(
                "unverified_source_provenance",
                getattr(cache, "path", ""),
                f"Source {source_name!r} has unverified provenance (no source digest); "
                "caching needs a verified source or an explicit fingerprint.",
            )
        logger.warning(
            "Source {!r} has unverified provenance (no source digest); caching and "
            "replay are unavailable for it.",
            source_name,
        )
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

    backend_versions = collect_backend_versions(spec.backend_versions())
    run_key = make_run_key(loader_options.seed, loader_options.view)

    active_plan = full_plan
    cache_descriptor: dict[str, Any] | None = None
    bound_epoch: int | None = None

    if cache is not None and raw_source_digest is not None:
        from justdata.core.cache import (
            CachePolicy,
            compute_cache_fingerprint,
            describe_upstream_host_plan,
            materialize_host_cache,
            resolve_cache_cutpoint,
        )

        if not isinstance(cache, CachePolicy):
            raise TypeError(
                f"`cache` must be a CachePolicy or None, got {type(cache).__name__}."
            )
        resolved_cutpoint, froze_stochastic = resolve_cache_cutpoint(full_plan, cache)
        device_ops = (
            full_plan.device.prefix_through("device_frontend").ops
            if resolved_cutpoint == "device_frontend"
            and isinstance(full_plan.device, DeviceStage)
            else ()
        )
        upstream_desc = describe_upstream_host_plan(
            full_plan, resolved_cutpoint, device_ops=device_ops
        )
        upstream_backend_versions = (
            {k: v for k, v in backend_versions.items() if k != "jax"}
            if resolved_cutpoint in HOST_CUTPOINTS
            else backend_versions
        )
        fingerprint = compute_cache_fingerprint(
            source_digest=raw_source_digest,
            pre_filter_digest=pre_filter_digest,
            upstream_stage_plan_json=upstream_desc,
            upstream_backend_versions=upstream_backend_versions,
            cutpoint=resolved_cutpoint,
            froze_stochastic=froze_stochastic,
            run_seed=loader_options.seed,
            view=loader_options.view,
        )
        if resolved_cutpoint in HOST_CUTPOINTS:
            cached_store = materialize_host_cache(
                active_source,
                full_plan,
                cache,
                resolved_cutpoint=resolved_cutpoint,
                fingerprint=fingerprint,
                loader_options=loader_options,
                topology=resolved_topology,
                froze_stochastic=froze_stochastic,
            )
        elif resolved_cutpoint == "device_frontend":
            cached_store = materialize_device_cache(
                active_source,
                full_plan,
                cache,
                resolved_cutpoint=resolved_cutpoint,
                fingerprint=fingerprint,
                loader_options=loader_options,
                topology=resolved_topology,
                froze_stochastic=froze_stochastic,
                run_key=run_key,
                source_name=source_name,
                split_name=split_name,
            )
        else:
            raise ValueError(f"Unsupported cache cutpoint: {resolved_cutpoint!r}.")

        active_source = cached_store
        active_plan = spec.compile(
            loader_options.mode,
            start_cutpoint=resolved_cutpoint,
            mixing_scope=loader_options.mixing_scope,
            data_shards=resolved_topology.effective_data_shards,
        )
        if resolved_cutpoint == "host_preprocessed":
            frozen_stochastic_ops = sum(
                op.is_stochastic for op in full_plan.host.preprocess
            )
            active_plan = replace(
                active_plan,
                host=replace(active_plan.host, op_index_offset=frozen_stochastic_ops),
            )
        if froze_stochastic:
            bound_epoch = 0
        cache_descriptor = {
            "cutpoint": resolved_cutpoint,
            "fingerprint": fingerprint,
            "froze_stochastic": froze_stochastic,
            "path": os.fspath(cache.path),
        }

    bundle = _assemble_pipeline_bundle(
        active_source,
        spec,
        active_plan,
        loader_options=loader_options,
        topology=resolved_topology,
        source_descriptor=source_descriptor,
        backend_versions=backend_versions,
        run_key=run_key,
        pre_filter=None if validated_filter is None else validated_filter.to_dict(),
        pre_filter_digest=pre_filter_digest,
        cache_descriptor=cache_descriptor,
        sidecar=sidecar,
        bound_epoch=bound_epoch,
        source_name=source_name,
        split_name=split_name,
    )
    return (
        bundle,
        raw_source_digest,
        pre_filter_digest,
        len(active_source),
        backend_versions,
    )


def load(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle:
    """Compile and return a ``PipelineBundle`` for a v2.0 dataset source and spec."""
    bundle, *_ = _build_bundle(
        source,
        split,
        spec,
        loader_options=loader_options,
        data_dir=data_dir,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=pre_filter,
    )
    return bundle


def load_inventory(
    admitted: AdmittedInventory,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
) -> PipelineBundle:
    """Load an ``AdmittedInventory`` into a ``PipelineBundle`` (post-admission filtering forbidden)."""
    from justdata.core.inventory import AdmittedInventory

    if not isinstance(admitted, AdmittedInventory):
        raise TypeError(
            f"`admitted` must be a v2 AdmittedInventory, got {type(admitted).__name__}."
        )
    return load(
        admitted,
        None,
        spec,
        loader_options=loader_options,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=None,
    )


def load_replay_epoch(
    source: str | RecordSource | Sequence[str | RecordSource],
    split: str | Sequence[str] | None,
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    epoch: int = 0,
    state: ReplayState | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> ReplayEpoch:
    """Load or resume a deterministic committed-batch ``ReplayEpoch``."""
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ReplayError(
            "invalid_replay_cursor",
            "state_format",
            f"Replay epoch must be a non-negative integer, got {epoch!r}.",
        )
    if state is not None and not isinstance(state, ReplayState):
        raise TypeError(
            f"`state` must be a ReplayState or None, got {type(state).__name__}."
        )
    if cache is not None and getattr(cache, "allow_stochastic_freeze", False):
        raise ReplayError(
            "unsupported_replay",
            "stochastic_cache_freeze",
            "load_replay_epoch does not support CachePolicy(allow_stochastic_freeze=True).",
        )
    if sidecar is not None:
        if not isinstance(sidecar, MetadataSidecar):
            raise TypeError(
                f"`sidecar` must be a MetadataSidecar or None, got {type(sidecar).__name__}."
            )
        if not sidecar.immutable:
            raise ReplayError(
                "unsupported_replay",
                "streaming_sidecar",
                "load_replay_epoch requires an immutable MetadataSidecar (from_inventory/from_metadata) "
                "or sidecar=None.",
            )

    bundle, raw_source_digest, pre_filter_digest, num_examples, backend_versions = (
        _build_bundle(
            source,
            split,
            spec,
            loader_options=loader_options,
            data_dir=data_dir,
            topology=topology,
            cache=cache,
            sidecar=sidecar,
            pre_filter=pre_filter,
            replay=True,
        )
    )
    assert raw_source_digest is not None  # replay=True rejects unverified sources

    expected_state = ReplayState(
        schema=REPLAY_SCHEMA_V2,
        source_digest=canonical_source_digest(raw_source_digest, pre_filter_digest),
        config_digest=bundle.config.sha256(),
        run_seed=loader_options.seed,
        epoch=epoch,
        view=loader_options.view,
        global_batch_size=loader_options.global_batch_size,
        drop_remainder=loader_options.effective_drop_remainder,
        total_batches=bundle.cardinality,
        next_batch=0,
        mixing_scope=loader_options.mixing_scope,
        data_shards=bundle.topology.effective_data_shards,
        backend_versions=backend_versions,
    )

    if state is not None:
        state.validate_compatible(expected_state)
        resolved_state = state
    else:
        resolved_state = expected_state

    cursor = resolved_state.next_batch
    remaining_batches = resolved_state.total_batches - cursor
    if loader_options.effective_drop_remainder:
        remaining_examples = remaining_batches * loader_options.global_batch_size
    else:
        remaining_examples = max(
            0, num_examples - cursor * loader_options.global_batch_size
        )

    bound_bundle = replace(
        bundle,
        _bound_epoch=resolved_state.epoch,
        _bound_epoch_is_replay=True,
        _start_batch=cursor,
    )
    return ReplayEpoch(
        bundle=bound_bundle,
        state=resolved_state,
        remaining_batches=remaining_batches,
        remaining_examples=remaining_examples,
    )


__all__ = [
    "PipelineBundle",
    "ReplayEpoch",
    "load",
    "load_inventory",
    "load_replay_epoch",
]
