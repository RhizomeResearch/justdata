"""Pure-JAX pipeline loading, bundle descriptors, and committed-batch replay entrypoints."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
import functools
import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, get_args

import jax
from jax.sharding import Sharding
from loguru import logger

from xylax.core.executed_config import ExecutedConfig
from xylax.core.filters import MetadataFilter, validate_metadata_filter
from xylax.core.metadata import (
    MetadataMode,
    MetadataSidecar,
    combined_view_metadata,
    validate_sidecar_usage,
)
from xylax.core.protocols import (
    HOST_CUTPOINTS,
    ArraySpec,
    BatchSchema,
    DeviceTransform,
    PipelineMode,
    RecordSource,
    SourceProvenance,
    describe_source_tree,
    descriptor_splits,
    get_record_keys,
    get_source_provenance,
    memoize_source_provenance,
    release_source_handles,
    walk_record_sources,
)
from xylax.core.replay import (
    REPLAY_SCHEMA,
    ReplayError,
    ReplayState,
    canonical_source_digest,
    collect_backend_versions,
    collect_source_backend_versions,
)
from xylax.core.sources import get_source_loader
from xylax.core.specs import (
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    ResolvedArtifacts,
    TopologySpec,
)
from xylax.jax.etl import materialize_device_cache
from xylax.jax.prefetch import (
    DeviceBatchIterator,
    DevicePrefetcher,
    ReadyBatchIterator,
    resolve_device_sharding,
)
from xylax.jax.prng import make_run_key
from xylax.jax.stages import DeviceStage
from xylax.jax.topology import topology_from_jax
from xylax.sources.uris import register_builtin_uri_loaders

if TYPE_CHECKING:
    from xylax.core.cache import CachePolicy
    from xylax.core.engine import HostBatchIterator
    from xylax.core.inventory import AdmittedInventory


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


def _is_admitted_inventory(source: RecordSource) -> bool:
    from xylax.core.inventory import AdmittedInventory

    return any(
        isinstance(node, AdmittedInventory) for node in walk_record_sources(source)
    )


def _normalize_splits(split: str | Sequence[str]) -> list[str]:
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


@dataclass(frozen=True)
class _ResolvedSources:
    source: RecordSource
    labels: list[str]
    splits: list[str]

    @property
    def name(self) -> str:
        return ",".join(self.labels)

    @property
    def split_name(self) -> str:
        return ",".join(self.splits)


def _resolve_sources(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    split: str | Sequence[str] | None,
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> _ResolvedSources:
    """Resolve homogeneous URI string(s) or ``RecordSource``(s) into one ``RecordSource``.

    URIs name catalog splits and require ``split``; ``RecordSource``s already select
    their split, so ``split`` must be ``None`` for them.
    """
    from xylax.core.engine import ConcatRecordSource

    register_builtin_uri_loaders()
    items: list[Any]
    if isinstance(source, (str, RecordSource)):
        items = [source]
    elif isinstance(source, Sequence) and not isinstance(source, bytes):
        items = list(source)
        if not items:
            raise ValueError("`source` sequence must not be empty.")
    else:
        raise TypeError(
            "`source` must be a URI string, a RecordSource, or a sequence of either; "
            f"got {type(source).__name__}."
        )
    for item in items:
        if not isinstance(item, (str, RecordSource)):
            raise TypeError(
                "Each source item must be a URI string or RecordSource; "
                f"got {type(item).__name__}."
            )
    uris = [item for item in items if isinstance(item, str)]
    if uris and len(uris) != len(items):
        raise ValueError(
            "`source` must not mix URI strings and RecordSource objects; build "
            "RecordSources for every entry (e.g. with xylax.sources) instead."
        )

    resolved: list[RecordSource] = []
    split_names: list[str] = []
    labels: list[str] = []
    splits: list[str] = []
    if uris:
        if split is None:
            raise ValueError(
                f"`split` is required when loading URI source(s) {uris!r}."
            )
        splits = _normalize_splits(split)
        for uri in uris:
            loaded = get_source_loader(uri)(uri, splits, data_dir=data_dir)
            if not loaded:
                raise ValueError(
                    f"Source loader for {uri!r} returned no RecordSource splits."
                )
            resolved.extend(loaded)
            if len(loaded) == len(splits):
                split_names.extend(splits)
            else:
                split_names.extend(f"{uri}[{i}]" for i in range(len(loaded)))
            labels.append(uri)
    else:
        if split is not None:
            raise ValueError(
                "`split` must be None when `source` is a RecordSource; RecordSource "
                "builders select their split themselves (e.g. "
                "xylax.sources.from_manifest(..., split=...))."
            )
        resolved = [item for item in items if isinstance(item, RecordSource)]
        split_names = [""] * len(resolved)
        labels = [type(item).__name__ for item in resolved]

    final_source = (
        resolved[0]
        if len(resolved) == 1
        else ConcatRecordSource(resolved, split_names=split_names)
    )
    return _ResolvedSources(source=final_source, labels=labels, splits=splits)


def _schema_branches(source: RecordSource) -> Iterator[RecordSource]:
    """Yield the nodes that define emitted record keys below schema-transparent wrappers."""
    from xylax.core.engine import ConcatRecordSource, IndexedRecordSource

    if isinstance(source, ConcatRecordSource):
        for child in source.sources:
            yield from _schema_branches(child)
    elif isinstance(source, IndexedRecordSource):
        yield from _schema_branches(source.source)
    else:
        yield source


def _validate_source_input_keys(
    source: RecordSource, plans: Sequence[PipelinePlan]
) -> None:
    """Fail before worker spawn when a source cannot emit a plan's required input keys.

    Logs a warning for explicit ``project(columns=...)`` targets the plan strips and
    the remaining stripped keys once at DEBUG.
    """
    from xylax.sources.mapping import ProjectedRecordSource

    required_groups = {plan.host.required_input_keys for plan in plans}
    accepted_sets = {plan.host.accepted_input_keys for plan in plans}
    accepted = (
        None
        if None in accepted_sets
        else frozenset().union(*(a for a in accepted_sets if a is not None))
    )
    branches = [
        (branch, get_record_keys(branch)) for branch in _schema_branches(source)
    ]
    # Every branch is validated before any drop warning, so a failing load logs nothing.
    for branch, keys in branches:
        if keys is None:
            continue
        for required in required_groups:
            for group in required:
                if not any(key in keys for key in group):
                    available = sorted(keys - {"metadata"})
                    raise ValueError(
                        f"{type(branch).__name__} emits top-level keys "
                        f"{available}, but the spec requires one of {list(group)}. "
                        "Rename a column with xylax.sources.project(source, "
                        f"columns={{{group[0]!r}: '<column>'}})."
                    )
    if accepted is None:
        return
    dropped: set[str] = set()
    for branch, keys in branches:
        mapped: set[str] = set()
        # Explicit mapping targets are known even when the child's keys are not.
        if isinstance(branch, ProjectedRecordSource):
            mapped = set(branch.projection.columns or {})
            unused = sorted(mapped - accepted)
            if unused:
                logger.warning(
                    "Projected columns {} are not consumed by the spec (accepted input "
                    "keys: {}) and are dropped at HostStage.preprocess[0].",
                    unused,
                    sorted(accepted),
                )
        if keys is not None:
            dropped |= keys - accepted - mapped
    if dropped:
        logger.debug(
            "Source keys {} are not consumed by the spec and are dropped at "
            "HostStage.preprocess[0].",
            sorted(dropped),
        )


def _merge_backend_versions(
    spec: PipelineSpec, source_versions: Mapping[str, str]
) -> dict[str, str]:
    extra = dict(spec.backend_versions())
    for key, val in source_versions.items():
        existing = extra.setdefault(key, val)
        if existing != val:
            raise ValueError(
                f"Spec and source report conflicting backend version for {key!r}: "
                f"{existing!r} vs {val!r}."
            )
    return collect_backend_versions(extra)


@dataclass(frozen=True)
class _SourceSetup:
    """Source state shared by every bundle built from one ``source`` argument."""

    raw_source: RecordSource
    active_source: RecordSource
    provenance: SourceProvenance
    descriptor: dict[str, Any]
    source_name: str
    split_name: str
    pre_filter: MetadataFilter | None
    pre_filter_digest: str | None
    source_backend_versions: dict[str, str]


# One scope for the provenance check and the descriptor tree, so each node's digest is
# computed once per load().
@memoize_source_provenance()
def _prepare_source(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    plans: Sequence[PipelinePlan],
    *,
    split: str | Sequence[str] | None,
    data_dir: str | os.PathLike[str] | None,
    pre_filter: MetadataFilter | None,
    cache: CachePolicy | None,
    replay: bool = False,
) -> _SourceSetup:
    validated_filter = validate_metadata_filter(pre_filter)
    resolved = _resolve_sources(source, split, data_dir=data_dir)
    raw_source = resolved.source
    _validate_source_input_keys(raw_source, plans)
    has_admitted = _is_admitted_inventory(raw_source)
    if has_admitted and validated_filter is not None:
        raise ValueError(
            "`pre_filter` is not allowed when loading an AdmittedInventory; "
            "apply selection filters during `admit_inventory()`."
        )

    provenance = get_source_provenance(raw_source)
    if provenance.mode == "unverified":
        reason = (
            f"Source {resolved.name!r} has unverified provenance (no source digest)"
        )
        if replay:
            raise ReplayError(
                "unsupported_replay",
                "unverified_source_provenance",
                f"{reason}; replay needs a verified source or an explicit fingerprint.",
            )
        if cache is not None:
            from xylax.core.cache import CacheError

            raise CacheError(
                "unverified_source_provenance",
                getattr(cache, "path", ""),
                f"{reason}; caching needs a verified source or an explicit fingerprint.",
            )
        logger.warning(
            "{}; caching and replay are unavailable for it.",
            reason,
        )

    from xylax.core.engine import IndexedRecordSource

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

    tree = describe_source_tree(raw_source)
    descriptor: dict[str, Any] = {
        "sources": resolved.labels,
        "splits": resolved.splits,
        "provenance": provenance.mode,
        "source_digest": provenance.digest,
        "num_examples": len(raw_source),
        "is_admitted_inventory": has_admitted,
        "descriptors": [tree],
    }
    return _SourceSetup(
        raw_source=raw_source,
        active_source=active_source,
        provenance=provenance,
        descriptor=descriptor,
        source_name=resolved.name,
        # RecordSource inputs record no requested split, but the splits they report
        # still label worker errors.
        split_name=resolved.split_name or ",".join(descriptor_splits(tree)),
        pre_filter=validated_filter,
        pre_filter_digest=pre_filter_digest,
        source_backend_versions=collect_source_backend_versions(raw_source),
    )


def _describe_source_lines(node: Mapping[str, Any], *, depth: int) -> list[str]:
    details = [
        f"{key}={node[key]!r}"
        for key in ("source_kind", "dataset", "split", "num_examples", "provenance")
        if node.get(key) not in (None, "")
    ]
    lines = [f"{'  ' * depth}- {node.get('kind', '?')}({', '.join(details)})"]
    for child in node.get("children", ()):
        lines.extend(_describe_source_lines(child, depth=depth + 1))
    return lines


def _flatten_artifact_lines(
    mapping: Mapping[str, Any], *, prefix: str = ""
) -> list[str]:
    lines: list[str] = []
    for key in sorted(mapping):
        value = mapping[key]
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            if value:
                lines.extend(_flatten_artifact_lines(value, prefix=path))
        else:
            lines.append(f"  {path}: {value}")
    return lines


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
        from xylax.core.engine import build_host_iterator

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
            skip_worker_preflight=True,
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
        ``xylax-device-prefetch`` thread). An explicit integer always overrides.
        """
        from xylax.core.engine import build_host_iterator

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
            skip_worker_preflight=True,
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
            # Sidecar tracking reads metadata in this process, reopening source handles.
            on_close=(
                functools.partial(release_source_handles, self._source)
                if track_sidecar
                else None
            ),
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
        """Return a human-readable summary of source, host/device stages, schemas, and topology."""
        source_desc = self.config.to_dict()["source"]
        lines = [
            f"PipelineBundle(mode={self.mode!r}, spec={type(self.spec).__name__}, "
            f"cardinality={self.cardinality}, data_shards={self.topology.effective_data_shards}, "
            f"dp_processes={self.topology.effective_dp_process_count})",
            "[Source]",
            f"  provenance:    {source_desc.get('provenance')}",
            f"  source_digest: {source_desc.get('source_digest')}",
            f"  num_examples:  {source_desc.get('num_examples')}",
        ]
        for descriptor in source_desc.get("descriptors", ()):
            lines.extend(_describe_source_lines(descriptor, depth=1))
        if self._plan.resolved_artifacts:
            artifact_lines = _flatten_artifact_lines(self._plan.resolved_artifacts)
            if artifact_lines:
                lines.append("[Artifacts]")
                lines.extend(artifact_lines)
        lines += [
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
    resolved_artifacts: Mapping[str, Any] = MappingProxyType({}),
) -> PipelineBundle:
    """Assemble a specialized ``PipelineBundle`` and ``ExecutedConfig`` snapshot."""
    from xylax.core.engine import compute_epoch_cardinality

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
        resolved_artifacts=resolved_artifacts or active_plan.resolved_artifacts,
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


def _validate_load_args(
    spec: PipelineSpec,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec | None,
    sidecar: MetadataSidecar | None,
) -> TopologySpec:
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
    validate_sidecar_usage(
        sidecar,
        metadata_mode=loader_options.metadata_mode,
        process_count=resolved_topology.process_count,
    )
    return resolved_topology


def _compile_full_plan(
    spec: PipelineSpec,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    *,
    artifacts: ResolvedArtifacts | None = None,
) -> PipelinePlan:
    if artifacts is not None:
        return spec.compile_with_artifacts(
            loader_options.mode,
            artifacts=artifacts,
            start_cutpoint=None,
            mixing_scope=loader_options.mixing_scope,
            data_shards=topology.effective_data_shards,
        )
    return spec.compile(
        loader_options.mode,
        start_cutpoint=None,
        mixing_scope=loader_options.mixing_scope,
        data_shards=topology.effective_data_shards,
    )


@dataclass(frozen=True)
class _CacheResolution:
    cutpoint: str
    froze_stochastic: bool
    upstream_desc: str
    upstream_backend_versions: dict[str, str]
    fingerprint: str

    @property
    def shared_key(self) -> tuple[Any, ...]:
        return (
            self.cutpoint,
            self.upstream_desc,
            tuple(sorted(self.upstream_backend_versions.items())),
            self.froze_stochastic,
        )


def _resolve_cache(
    cache: CachePolicy,
    full_plan: PipelinePlan,
    setup: _SourceSetup,
    *,
    backend_versions: Mapping[str, str],
    loader_options: LoaderOptions,
) -> _CacheResolution:
    from xylax.core.cache import (
        CachePolicy,
        compute_cache_fingerprint,
        describe_upstream_host_plan,
        resolve_cache_cutpoint,
    )

    if not isinstance(cache, CachePolicy):
        raise TypeError(
            f"`cache` must be a CachePolicy or None, got {type(cache).__name__}."
        )
    source_digest = setup.provenance.digest
    assert source_digest is not None  # _prepare_source rejects unverified caching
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
        else dict(backend_versions)
    )
    fingerprint = compute_cache_fingerprint(
        source_digest=source_digest,
        pre_filter_digest=setup.pre_filter_digest,
        upstream_stage_plan_json=upstream_desc,
        upstream_backend_versions=upstream_backend_versions,
        cutpoint=resolved_cutpoint,
        froze_stochastic=froze_stochastic,
        run_seed=loader_options.seed,
        view=loader_options.view,
    )
    return _CacheResolution(
        cutpoint=resolved_cutpoint,
        froze_stochastic=froze_stochastic,
        upstream_desc=upstream_desc,
        upstream_backend_versions=upstream_backend_versions,
        fingerprint=fingerprint,
    )


def _materialize_cache(
    resolution: _CacheResolution,
    full_plan: PipelinePlan,
    cache: CachePolicy,
    setup: _SourceSetup,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    run_key: jax.Array,
) -> RecordSource:
    from xylax.core.cache import materialize_host_cache

    if resolution.cutpoint in HOST_CUTPOINTS:
        return materialize_host_cache(
            setup.active_source,
            full_plan,
            cache,
            resolved_cutpoint=resolution.cutpoint,
            fingerprint=resolution.fingerprint,
            loader_options=loader_options,
            topology=topology,
            froze_stochastic=resolution.froze_stochastic,
        )
    if resolution.cutpoint == "device_frontend":
        return materialize_device_cache(
            setup.active_source,
            full_plan,
            cache,
            resolved_cutpoint=resolution.cutpoint,
            fingerprint=resolution.fingerprint,
            loader_options=loader_options,
            topology=topology,
            froze_stochastic=resolution.froze_stochastic,
            run_key=run_key,
            source_name=setup.source_name,
            split_name=setup.split_name,
        )
    raise ValueError(f"Unsupported cache cutpoint: {resolution.cutpoint!r}.")


def _cache_tail_plan(
    spec: PipelineSpec,
    full_plan: PipelinePlan,
    resolution: _CacheResolution,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    artifacts: ResolvedArtifacts | None = None,
) -> PipelinePlan:
    if artifacts is not None:
        tail_plan = spec.compile_with_artifacts(
            loader_options.mode,
            artifacts=artifacts,
            start_cutpoint=resolution.cutpoint,
            mixing_scope=loader_options.mixing_scope,
            data_shards=topology.effective_data_shards,
        )
    else:
        tail_plan = spec.compile(
            loader_options.mode,
            start_cutpoint=resolution.cutpoint,
            mixing_scope=loader_options.mixing_scope,
            data_shards=topology.effective_data_shards,
        )
    if resolution.cutpoint == "host_preprocessed":
        frozen_stochastic_ops = sum(
            op.is_stochastic for op in full_plan.host.preprocess
        )
        tail_plan = replace(
            tail_plan,
            host=replace(tail_plan.host, op_index_offset=frozen_stochastic_ops),
        )
    return tail_plan


def _source_descriptor(
    setup: _SourceSetup, extra_fields: Mapping[str, Any] | None
) -> dict[str, Any]:
    descriptor = dict(setup.descriptor)
    if extra_fields:
        collisions = sorted(set(extra_fields) & set(descriptor))
        if collisions:
            raise ValueError(
                f"Extra source fields {collisions} collide with canonical source keys."
            )
        descriptor.update(extra_fields)
    return descriptor


def _bundle_from_setup(
    setup: _SourceSetup,
    spec: PipelineSpec,
    full_plan: PipelinePlan,
    *,
    active_source: RecordSource,
    resolution: _CacheResolution | None,
    cache: CachePolicy | None,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    sidecar: MetadataSidecar | None,
    run_key: jax.Array,
    backend_versions: Mapping[str, str],
    extra_source_fields: Mapping[str, Any] | None = None,
    artifacts: ResolvedArtifacts | None = None,
    source_bytes: int = 0,
) -> PipelineBundle:
    from xylax.core.engine import preflight_worker_transforms

    active_plan = full_plan
    cache_descriptor: dict[str, Any] | None = None
    bound_epoch: int | None = None
    if resolution is not None:
        assert cache is not None
        active_plan = _cache_tail_plan(
            spec,
            full_plan,
            resolution,
            loader_options=loader_options,
            topology=topology,
            artifacts=artifacts,
        )
        if resolution.froze_stochastic:
            bound_epoch = 0
        cache_descriptor = {
            "cutpoint": resolution.cutpoint,
            "fingerprint": resolution.fingerprint,
            "froze_stochastic": resolution.froze_stochastic,
            "path": os.fspath(cache.path),
        }
    if loader_options.num_workers > 0:
        preflight_worker_transforms(
            (*active_plan.host.preprocess, *active_plan.host.augment),
            loader_options.num_workers,
            source_bytes=source_bytes,
        )
    return _assemble_pipeline_bundle(
        active_source,
        spec,
        active_plan,
        loader_options=loader_options,
        topology=topology,
        source_descriptor=_source_descriptor(setup, extra_source_fields),
        backend_versions=backend_versions,
        run_key=run_key,
        pre_filter=None if setup.pre_filter is None else setup.pre_filter.to_dict(),
        pre_filter_digest=setup.pre_filter_digest,
        cache_descriptor=cache_descriptor,
        sidecar=sidecar,
        bound_epoch=bound_epoch,
        source_name=setup.source_name,
        split_name=setup.split_name,
        resolved_artifacts=full_plan.resolved_artifacts,
    )


def _build_bundle(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
    loader_options: LoaderOptions,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
    replay: bool = False,
    _compiled_plan: PipelinePlan | None = None,
    _extra_source_fields: Mapping[str, Any] | None = None,
) -> PipelineBundle:
    """Build one bundle; ``_compiled_plan`` replaces ``spec``'s full (uncached) plan."""
    (bundle,) = _load_bundles_for_specs(
        source,
        (spec,),
        split=split,
        loader_options=loader_options,
        data_dir=data_dir,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=pre_filter,
        replay=replay,
        plans=None if _compiled_plan is None else (_compiled_plan,),
        extra_source_fields=_extra_source_fields,
    )
    return bundle


def _load_bundles_for_specs(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    specs: Sequence[PipelineSpec],
    *,
    split: str | Sequence[str] | None = None,
    loader_options: LoaderOptions,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
    lineage: _SourceSetup | None = None,
    replay: bool = False,
    plans: Sequence[PipelinePlan] | None = None,
    extra_source_fields: Mapping[str, Any] | None = None,
) -> list[PipelineBundle]:
    """Load one bundle per spec, resolving source, filter, and cache setup once.

    With a cache, every spec must share one upstream cache prefix (cutpoint, plan,
    backend versions, and stochastic freeze), which is materialized or opened once.
    ``lineage`` is the setup of the raw source ``source`` was materialized from; the
    bundles then record that source (splits, descriptors, filter, backend versions) in
    their config, as cache-hit bundles do, so split guards still see it, while their
    ``provenance`` and ``source_digest`` remain those of ``source`` itself.

    ``plans`` replaces the specs' full (uncached) plans; with a cache they define the
    cached upstream prefix while each cache-hit tail is still compiled from its spec.
    """
    from xylax.core.engine import preflight_worker_source

    spec_list = list(specs)
    if not spec_list:
        return []
    topologies = [
        _validate_load_args(
            spec, loader_options=loader_options, topology=topology, sidecar=sidecar
        )
        for spec in spec_list
    ]
    resolved_topology = topologies[0]
    artifacts_list: list[ResolvedArtifacts | None]
    if plans is None:
        artifacts_list = [
            spec.resolve_artifacts(data_dir=data_dir) for spec in spec_list
        ]
        full_plans = [
            _compile_full_plan(
                spec, loader_options, resolved_topology, artifacts=artifacts
            )
            for spec, artifacts in zip(spec_list, artifacts_list, strict=True)
        ]
    elif cache is None:
        artifacts_list = [None] * len(spec_list)
        full_plans = list(plans)
    else:
        full_plans = list(plans)
        artifacts_list = [
            spec.resolve_artifacts(data_dir=data_dir) for spec in spec_list
        ]
        for full_plan, artifacts in zip(full_plans, artifacts_list, strict=True):
            assert artifacts is not None
            if dict(full_plan.resolved_artifacts) != dict(artifacts.provenance):
                raise ValueError(
                    "Pre-compiled PipelinePlan.resolved_artifacts does not match "
                    "spec.resolve_artifacts(data_dir=...) provenance; recompile the "
                    "plan against the active data_dir before caching."
                )
    setup = _prepare_source(
        source,
        full_plans,
        split=split,
        data_dir=data_dir,
        pre_filter=pre_filter,
        cache=cache,
        replay=replay,
    )
    if lineage is not None:
        # The store is the active source, so provenance and digest stay its own.
        setup = replace(
            setup,
            descriptor={
                **lineage.descriptor,
                "provenance": setup.provenance.mode,
                "source_digest": setup.provenance.digest,
            },
            pre_filter=lineage.pre_filter,
            pre_filter_digest=lineage.pre_filter_digest,
            source_name=lineage.source_name,
            split_name=lineage.split_name,
            source_backend_versions=lineage.source_backend_versions,
        )
    versions = [
        _merge_backend_versions(spec, setup.source_backend_versions)
        for spec in spec_list
    ]
    run_key = make_run_key(loader_options.seed, loader_options.view)

    active_source = setup.active_source
    resolutions: list[_CacheResolution | None] = [None] * len(spec_list)
    if cache is not None:
        resolved = [
            _resolve_cache(
                cache,
                plan,
                setup,
                backend_versions=backend_versions,
                loader_options=loader_options,
            )
            for plan, backend_versions in zip(full_plans, versions, strict=True)
        ]
        if len({r.shared_key for r in resolved}) != 1:
            raise ValueError(
                "All specs loaded together must share one cache prefix (cutpoint, "
                "upstream host plan, backend versions, and stochastic freeze)."
            )
        active_source = _materialize_cache(
            resolved[0],
            full_plans[0],
            cache,
            setup,
            loader_options=loader_options,
            topology=resolved_topology,
            run_key=run_key,
        )
        resolutions = list(resolved)
    source_bytes = (
        preflight_worker_source(active_source, loader_options.num_workers)
        if loader_options.num_workers > 0
        else 0
    )

    return [
        _bundle_from_setup(
            setup,
            spec,
            plan,
            active_source=active_source,
            resolution=resolution,
            cache=cache,
            loader_options=loader_options,
            topology=resolved_topology,
            sidecar=sidecar,
            run_key=run_key,
            backend_versions=backend_versions,
            extra_source_fields=extra_source_fields,
            artifacts=artifacts,
            source_bytes=source_bytes,
        )
        for spec, plan, resolution, backend_versions, artifacts in zip(
            spec_list, full_plans, resolutions, versions, artifacts_list, strict=True
        )
    ]


def load(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
    loader_options: LoaderOptions,
    data_dir: str | os.PathLike[str] | None = None,
    topology: TopologySpec | None = None,
    cache: CachePolicy | None = None,
    sidecar: MetadataSidecar | None = None,
    pre_filter: MetadataFilter | None = None,
) -> PipelineBundle:
    """Compile and return a ``PipelineBundle`` for a v2.0 dataset source and spec.

    ``source`` is a catalog URI (``"hf:..."``, ``"tfds:..."``, ...) with ``split``,
    a ``RecordSource`` (``split=None``), or a homogeneous sequence of either.
    """
    return _build_bundle(
        source,
        spec,
        split=split,
        loader_options=loader_options,
        data_dir=data_dir,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=pre_filter,
    )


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
    from xylax.core.inventory import AdmittedInventory

    if not isinstance(admitted, AdmittedInventory):
        raise TypeError(
            f"`admitted` must be a v2 AdmittedInventory, got {type(admitted).__name__}."
        )
    return load(
        admitted,
        spec,
        loader_options=loader_options,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=None,
    )


def load_replay_epoch(
    source: str | RecordSource | Sequence[str] | Sequence[RecordSource],
    spec: PipelineSpec,
    *,
    split: str | Sequence[str] | None = None,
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

    bundle = _build_bundle(
        source,
        spec,
        split=split,
        loader_options=loader_options,
        data_dir=data_dir,
        topology=topology,
        cache=cache,
        sidecar=sidecar,
        pre_filter=pre_filter,
        replay=True,
    )
    # Replay identity is what the bundle's config records; replay=True already
    # rejected unverified sources, so the source digest is set.
    config = bundle.config.to_dict()
    filter_config = config["pre_filter"]
    pre_filter_digest = None if filter_config is None else filter_config["digest"]

    expected_state = ReplayState(
        schema=REPLAY_SCHEMA,
        source_digest=canonical_source_digest(
            config["source"]["source_digest"], pre_filter_digest
        ),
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
        backend_versions=config["backend_versions"],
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
            0, len(bundle._source) - cursor * loader_options.global_batch_size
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
