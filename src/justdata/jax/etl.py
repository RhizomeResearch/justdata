"""Main-process host-local JAX ETL driver for caches, stats, and offline views."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec, Sharding
import numpy as np

from justdata.core._storage import ArrowRecordStore, ArrowRecordWriter
from justdata.core.cache import (
    CachePolicy,
    _materialize_cache_store,
    open_cached_store,
)
from justdata.core.metadata import apply_metadata_mode
from justdata.core.protocols import (
    DeviceTransform,
    RecordSource,
    release_source_handles,
)
from justdata.core.specs import LoaderOptions, PipelinePlan, TopologySpec
from justdata.jax.prefetch import build_leaf_shardings, compile_device_runner
from justdata.jax.prng import make_run_key
from justdata.jax.stages import DeviceStage
from justdata.jax.topology import make_single_device_sharding

_RUNTIME_BATCH_KEYS = frozenset(
    {
        "batch_index",
        "epoch",
        "global_record_index",
        "padding_mask",
        "repetition_index",
        "view",
    }
)


def _resolve_device_prefix(
    device: DeviceTransform,
    cutpoint: str | None,
) -> DeviceTransform:
    if cutpoint is None:
        return device
    if isinstance(device, DeviceStage):
        return device.prefix_through(cutpoint)
    prefix_fn = getattr(device, "prefix_through", None)
    if callable(prefix_fn):
        return prefix_fn(cutpoint)
    raise TypeError(
        f"Device transform of type {type(device).__name__} does not support cutpoint slicing ({cutpoint!r})."
    )


def _local_etl_sharding(batch_size: int) -> tuple[Sharding, int]:
    """Choose a local-host single-device or 1D mesh sharding dividing ``batch_size``."""
    local_devices = jax.local_devices()
    num_devices = len(local_devices)
    if num_devices > 1 and batch_size >= num_devices and batch_size % num_devices == 0:
        mesh = Mesh(np.array(local_devices), ("data",))
        return NamedSharding(mesh, PartitionSpec("data")), num_devices
    return make_single_device_sharding(local_devices[0]), 1


def _strip_string_metadata(
    sample: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return a device-safe copy of ``sample`` plus its full original metadata dict."""
    raw_meta = sample.get("metadata")
    full_meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else None
    return apply_metadata_mode(dict(sample), "numeric_only"), full_meta


def _zero_template_like(sample: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: np.zeros_like(np.asarray(x)), sample)


def _stack_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    return jax.tree_util.tree_map(lambda *xs: np.stack(xs, axis=0), *samples)


def _slice_valid_tree(tree: Any, valid_mask: np.ndarray, batch_size: int) -> Any:
    def _slice_leaf(leaf: Any) -> np.ndarray:
        arr = np.asarray(leaf)
        return arr[valid_mask] if arr.ndim >= 1 and arr.shape[0] == batch_size else arr

    return jax.tree_util.tree_map(_slice_leaf, tree)


def _unbatch_row(tree: Any, row_idx: int, batch_size: int) -> Any:
    def _row_leaf(leaf: Any) -> np.ndarray:
        arr = np.asarray(leaf)
        return arr[row_idx] if arr.ndim >= 1 and arr.shape[0] == batch_size else arr

    return jax.tree_util.tree_map(_row_leaf, tree)


def _run_and_slice_valid_batch(
    host_batch: dict[str, Any],
    *,
    sharding: Sharding,
    runner: Callable[[dict[str, Any]], dict[str, Any]],
    batch_size: int,
    fallback_mask: np.ndarray | None = None,
    fallback_indices: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    leaf_shardings = build_leaf_shardings(host_batch, sharding)
    device_in = jax.device_put(host_batch, leaf_shardings)
    device_out = runner(device_in)
    host_out = jax.device_get(device_out)

    raw_mask = (
        host_out.get("padding_mask", fallback_mask)
        if fallback_mask is not None
        else host_out["padding_mask"]
    )
    raw_indices = (
        host_out.get("global_record_index", fallback_indices)
        if fallback_indices is not None
        else host_out["global_record_index"]
    )
    valid_mask = np.asarray(raw_mask, dtype=np.bool_)
    valid_batch = _slice_valid_tree(host_out, valid_mask, batch_size)
    valid_indices = np.asarray(raw_indices, dtype=np.int64)[valid_mask]
    return valid_batch, valid_indices


def _close_iterator(iterator: Any) -> None:
    close_fn = getattr(iterator, "close", None)
    if callable(close_fn):
        close_fn()


def _iter_canonical_device_batches(
    source: RecordSource,
    plan: PipelinePlan,
    *,
    loader_options: LoaderOptions,
    cutpoint: str | None = None,
    epoch: int = 0,
    key: jax.Array | None = None,
    source_name: str = "",
    split_name: str = "",
) -> Iterator[tuple[dict[str, Any], np.ndarray, list[dict[str, Any] | None]]]:
    """Stream canonical ``0..N-1`` records through HostStage + local JIT DeviceStage prefix."""
    from justdata.core.engine import iter_canonical_records

    device_prefix = _resolve_device_prefix(plan.device, cutpoint)
    batch_size = max(1, loader_options.global_batch_size)
    sharding, _ = _local_etl_sharding(batch_size)
    runner = compile_device_runner(
        device_prefix,
        key=key,
        jit_compile=loader_options.num_workers > 0,
    )

    transforms = (*plan.host.preprocess, *plan.host.augment)
    record_iter = iter_canonical_records(
        source,
        transforms,
        num_workers=loader_options.num_workers,
        per_worker_buffer_size=loader_options.per_worker_buffer_size,
        intra_op_threads=loader_options.intra_op_threads,
        run_seed=loader_options.seed,
        epoch=epoch,
        view=loader_options.view,
        op_index_offset=plan.host.op_index_offset,
        source_name=source_name,
        split_name=split_name,
    )

    pending_samples: list[dict[str, Any]] = []
    pending_indices: list[int] = []
    pending_metadata: list[dict[str, Any] | None] = []
    batch_idx = 0

    def _run_pending() -> tuple[
        dict[str, Any], np.ndarray, list[dict[str, Any] | None]
    ]:
        nonlocal batch_idx
        real_count = len(pending_samples)
        pad_count = batch_size - real_count
        samples_padded = list(pending_samples)
        if pad_count > 0:
            zero_row = _zero_template_like(pending_samples[0])
            samples_padded.extend(zero_row for _ in range(pad_count))

        stacked = _stack_samples(samples_padded)
        mask = np.zeros((batch_size,), dtype=np.bool_)
        mask[:real_count] = True
        rec_indices = np.full((batch_size,), -1, dtype=np.int64)
        rec_indices[:real_count] = np.asarray(pending_indices, dtype=np.int64)

        stacked["padding_mask"] = mask
        stacked["global_record_index"] = rec_indices
        stacked["epoch"] = np.int32(epoch)
        stacked["view"] = np.int32(loader_options.view)
        stacked["batch_index"] = np.int64(batch_idx)
        batch_idx += 1

        valid_batch, valid_indices = _run_and_slice_valid_batch(
            stacked,
            sharding=sharding,
            runner=runner,
            batch_size=batch_size,
            fallback_mask=mask,
            fallback_indices=rec_indices,
        )
        return valid_batch, valid_indices, list(pending_metadata)

    try:
        for idx, raw_sample in enumerate(record_iter):
            cleaned, full_meta = _strip_string_metadata(raw_sample)
            pending_samples.append(cleaned)
            pending_indices.append(idx)
            pending_metadata.append(full_meta)
            if len(pending_samples) == batch_size:
                yield _run_pending()
                pending_samples.clear()
                pending_indices.clear()
                pending_metadata.clear()

        if pending_samples:
            yield _run_pending()
    finally:
        _close_iterator(record_iter)


def iter_valid_device_batches(
    source: RecordSource,
    plan: PipelinePlan,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec | None = None,
    cutpoint: str | None = None,
    epoch: int = 0,
    key: jax.Array | None = None,
    canonical_order: bool = False,
    source_name: str = "",
    split_name: str = "",
    skip_worker_preflight: bool = False,
) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """Run HostStage + local JIT DeviceStage prefix and yield ``(valid_batch, valid_indices)``.

    Requires single-host execution (``topology.process_count == 1``) and strips all
    ``padding_mask == False`` rows from every yielded batch. ``skip_worker_preflight``
    skips the worker pickle preflight for a source a ``PipelineBundle`` already
    checked; it applies to the batched path only (``canonical_order=False``).
    """
    if topology is not None and topology.process_count != 1:
        raise ValueError(
            "justdata.jax.etl requires single-host execution (topology.process_count == 1); "
            f"got process_count={topology.process_count}."
        )

    if canonical_order:
        canonical_iter = _iter_canonical_device_batches(
            source,
            plan,
            loader_options=loader_options,
            cutpoint=cutpoint,
            epoch=epoch,
            key=key,
            source_name=source_name,
            split_name=split_name,
        )
        try:
            for valid_batch, valid_indices, _ in canonical_iter:
                yield valid_batch, valid_indices
        finally:
            _close_iterator(canonical_iter)
        return

    from justdata.core.engine import build_host_iterator

    device_prefix = _resolve_device_prefix(plan.device, cutpoint)
    sharding, local_shards = _local_etl_sharding(loader_options.global_batch_size)
    local_topo = TopologySpec(
        process_index=0,
        process_count=1,
        local_device_count=local_shards,
        data_shards=local_shards,
    )
    eval_options = loader_options.replace(
        mode="eval",
        drop_remainder=False,
        metadata_mode="numeric_only",
    )
    runner = compile_device_runner(
        device_prefix,
        key=key,
        jit_compile=loader_options.num_workers > 0,
    )

    with build_host_iterator(
        source,
        plan,
        loader_options=eval_options,
        topology=local_topo,
        epoch=epoch,
        start_batch=0,
        metadata_mode="numeric_only",
        sidecar=None,
        trace_span=jax.profiler.TraceAnnotation,
        return_host_tracking=False,
        skip_worker_preflight=skip_worker_preflight,
        source_name=source_name,
        split_name=split_name,
    ) as host_iter:
        for host_batch in host_iter:
            batch_size = int(np.asarray(host_batch["padding_mask"]).shape[0])
            valid_batch, valid_indices = _run_and_slice_valid_batch(
                host_batch,
                sharding=sharding,
                runner=runner,
                batch_size=batch_size,
            )
            if valid_indices.shape[0] > 0:
                yield valid_batch, valid_indices


def materialize_device_cache(
    source: RecordSource,
    plan: PipelinePlan,
    policy: CachePolicy,
    *,
    resolved_cutpoint: str | None,
    fingerprint: str,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    froze_stochastic: bool = False,
    run_key: jax.Array | None = None,
    source_name: str = "",
    split_name: str = "",
) -> ArrowRecordStore:
    """Materialize a device-stage Arrow IPC v2 cache in canonical ``0..N-1`` order.

    Each host builds the full cache on its own ``policy.path`` (node-local SSD on
    multi-host clusters) under a non-blocking build lock. Executes ``HostStage``
    followed by local
    ``jax.jit(DeviceStage.prefix_through(resolved_cutpoint))`` (or the full
    ``DeviceStage`` when ``resolved_cutpoint is None``), unbatches valid rows
    (stripping ``padding_mask == False`` tail rows), preserves original string/scalar
    metadata for ``metadata.arrow``, and enforces ``policy.max_bytes`` and
    ``policy.max_examples`` incrementally via ``ArrowRecordWriter``.
    """
    if not isinstance(policy, CachePolicy):
        raise TypeError(f"`policy` must be a CachePolicy, got {type(policy).__name__}.")
    if not isinstance(topology, TopologySpec):
        raise TypeError(
            f"`topology` must be a TopologySpec, got {type(topology).__name__}."
        )

    def _populate(writer: ArrowRecordWriter) -> None:
        device_prefix = _resolve_device_prefix(plan.device, resolved_cutpoint)
        effective_key = (
            run_key if (froze_stochastic or device_prefix.is_stochastic) else None
        )
        if effective_key is None and device_prefix.is_stochastic:
            effective_key = make_run_key(loader_options.seed, loader_options.view)

        batches = _iter_canonical_device_batches(
            source,
            plan,
            loader_options=loader_options,
            cutpoint=resolved_cutpoint,
            epoch=0,
            key=effective_key,
            source_name=source_name,
            split_name=split_name,
        )
        try:
            for valid_batch, valid_indices, valid_host_meta in batches:
                num_valid = int(valid_indices.shape[0])
                payload_tree = {
                    k: v for k, v in valid_batch.items() if k not in _RUNTIME_BATCH_KEYS
                }
                for row_idx in range(num_valid):
                    record = _unbatch_row(payload_tree, row_idx, num_valid)
                    host_meta = valid_host_meta[row_idx]
                    src_idx = int(valid_indices[row_idx])
                    if host_meta is None:
                        src_meta = source.get_record_metadata(src_idx)
                        host_meta = dict(src_meta) if src_meta else {}
                    dev_meta = record.get("metadata")
                    merged_meta = dict(host_meta)
                    if isinstance(dev_meta, Mapping):
                        for mk, mv in dev_meta.items():
                            merged_meta.setdefault(mk, mv)
                    if merged_meta:
                        record["metadata"] = merged_meta
                    writer.write(record)
        finally:
            _close_iterator(batches)

    try:
        return _materialize_cache_store(
            policy,
            fingerprint=fingerprint,
            topology=topology,
            populate_writer=_populate,
            open_store_fn=open_cached_store,
        )
    finally:
        # Metadata merges reopen source handles in this process.
        release_source_handles(source)


__all__ = [
    "iter_valid_device_batches",
    "materialize_device_cache",
]
