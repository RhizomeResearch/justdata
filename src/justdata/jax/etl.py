"""Main-process host-local JAX ETL driver for caches, stats, and offline views."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec, Sharding
import numpy as np

from justdata.core._storage import (
    CACHE_SCHEMA_V2,
    ArrowRecordStore,
    ArrowRecordWriter,
    StorageError,
)
from justdata.core.cache import CacheError, CachePolicy, open_cached_store
from justdata.core.metadata import numeric_metadata
from justdata.core.protocols import DeviceTransform, RecordSource
from justdata.core.specs import LoaderOptions, PipelinePlan, TopologySpec
from justdata.jax.prefetch import build_leaf_shardings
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
    cleaned = dict(sample)
    raw_meta = cleaned.get("metadata")
    full_meta: dict[str, Any] | None = None
    if isinstance(raw_meta, Mapping):
        full_meta = dict(raw_meta)
        num_meta = numeric_metadata(full_meta)
        if num_meta:
            cleaned["metadata"] = num_meta
        else:
            cleaned.pop("metadata", None)
    return cleaned, full_meta


def _zero_template_like(sample: Any) -> Any:
    if isinstance(sample, Mapping):
        return {k: _zero_template_like(v) for k, v in sample.items()}
    if isinstance(sample, list):
        return [_zero_template_like(v) for v in sample]
    if isinstance(sample, tuple):
        items = [_zero_template_like(v) for v in sample]
        if hasattr(sample, "_fields"):
            return type(sample)(*items)
        return tuple(items)
    if sample is None:
        return None
    arr = np.asarray(sample)
    return np.zeros_like(arr)


def _stack_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    return jax.tree_util.tree_map(lambda *xs: np.stack(xs, axis=0), *samples)


def _slice_valid_tree(tree: Any, valid_mask: np.ndarray, batch_size: int) -> Any:
    if isinstance(tree, Mapping):
        return {
            k: _slice_valid_tree(v, valid_mask, batch_size) for k, v in tree.items()
        }
    if isinstance(tree, list):
        return [_slice_valid_tree(v, valid_mask, batch_size) for v in tree]
    if isinstance(tree, tuple):
        items = [_slice_valid_tree(v, valid_mask, batch_size) for v in tree]
        if hasattr(tree, "_fields"):
            return type(tree)(*items)
        return tuple(items)
    if tree is None:
        return None
    arr = np.asarray(tree)
    if arr.ndim >= 1 and arr.shape[0] == batch_size:
        return arr[valid_mask]
    return arr


def _unbatch_row(tree: Any, row_idx: int, batch_size: int) -> Any:
    if isinstance(tree, Mapping):
        return {k: _unbatch_row(v, row_idx, batch_size) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_unbatch_row(v, row_idx, batch_size) for v in tree]
    if isinstance(tree, tuple):
        items = [_unbatch_row(v, row_idx, batch_size) for v in tree]
        if hasattr(tree, "_fields"):
            return type(tree)(*items)
        return tuple(items)
    if tree is None:
        return None
    arr = np.asarray(tree)
    if arr.ndim >= 1 and arr.shape[0] == batch_size:
        return arr[row_idx]
    return arr


def _compile_prefix(
    device_prefix: DeviceTransform,
    *,
    key: jax.Array | None,
    jit_compile: bool,
) -> Any:
    if not jit_compile:
        return lambda batch: device_prefix(batch, key)
    if key is None:
        return jax.jit(lambda batch: device_prefix(batch, None))
    compiled = jax.jit(device_prefix)
    return lambda batch: compiled(batch, key)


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
    runner = _compile_prefix(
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

        leaf_shardings = build_leaf_shardings(stacked, sharding)
        device_in = jax.device_put(stacked, leaf_shardings)
        device_out = runner(device_in)
        host_out = jax.device_get(device_out)

        valid_mask = np.asarray(host_out.get("padding_mask", mask), dtype=np.bool_)
        valid_batch = _slice_valid_tree(host_out, valid_mask, batch_size)
        valid_indices = np.asarray(
            host_out.get("global_record_index", rec_indices), dtype=np.int64
        )[valid_mask]
        valid_meta = list(pending_metadata)
        return valid_batch, valid_indices, valid_meta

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
) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """Run HostStage + local JIT DeviceStage prefix and yield ``(valid_batch, valid_indices)``.

    Requires single-host execution (``topology.process_count == 1``) and strips all
    ``padding_mask == False`` rows from every yielded batch.
    """
    if topology is not None and topology.process_count != 1:
        raise ValueError(
            "justdata.jax.etl requires single-host execution (topology.process_count == 1); "
            f"got process_count={topology.process_count}."
        )

    if canonical_order:
        for valid_batch, valid_indices, _ in _iter_canonical_device_batches(
            source,
            plan,
            loader_options=loader_options,
            cutpoint=cutpoint,
            epoch=epoch,
            key=key,
            source_name=source_name,
            split_name=split_name,
        ):
            yield valid_batch, valid_indices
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
    runner = _compile_prefix(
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
        source_name=source_name,
        split_name=split_name,
    ) as host_iter:
        for host_batch in host_iter:
            batch_size = int(np.asarray(host_batch["padding_mask"]).shape[0])
            leaf_shardings = build_leaf_shardings(host_batch, sharding)
            device_in = jax.device_put(host_batch, leaf_shardings)
            device_out = runner(device_in)
            host_out = jax.device_get(device_out)

            valid_mask = np.asarray(host_out["padding_mask"], dtype=np.bool_)
            valid_batch = _slice_valid_tree(host_out, valid_mask, batch_size)
            valid_indices = np.asarray(host_out["global_record_index"], dtype=np.int64)[
                valid_mask
            ]
            if valid_indices.shape[0] > 0:
                yield valid_batch, valid_indices


def _translate_storage_error(
    exc: StorageError,
    *,
    path: str,
    topology: TopologySpec,
) -> CacheError:
    if exc.code == "quota_exceeded":
        return CacheError("quota_exceeded", path, str(exc))
    if exc.code == "concurrent_build":
        if topology.process_count > 1:
            return CacheError(
                "concurrent_multihost_build",
                path,
                f"Multiple hosts missed simultaneously on shared cache path {path}; "
                "pre-materialize once or use node-local SSD.",
            )
        return CacheError(
            "concurrent_multihost_build",
            path,
            f"Another writer currently holds the cache lock for {path}.",
        )
    if exc.code == "unsupported_v1_format":
        return CacheError("unsupported_v1_format", path, str(exc))
    if exc.code == "invalid_path":
        return CacheError("invalid_path", path, str(exc))
    return CacheError("corrupt", path, str(exc))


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

    existing = open_cached_store(policy, expected_fingerprint=fingerprint)
    if existing is not None:
        return existing

    root = Path(policy.path).absolute()
    cache_path = os.fspath(root)
    device_prefix = _resolve_device_prefix(plan.device, resolved_cutpoint)
    effective_key = (
        run_key if (froze_stochastic or device_prefix.is_stochastic) else None
    )
    if effective_key is None and device_prefix.is_stochastic:
        effective_key = jax.random.fold_in(
            jax.random.key(loader_options.seed),
            jnp.uint32(loader_options.view),
        )

    try:
        with ArrowRecordWriter(
            root,
            schema=CACHE_SCHEMA_V2,
            fingerprint=fingerprint,
            max_examples=policy.max_examples,
            max_bytes=policy.max_bytes,
            reject_if_exists=False,
        ) as writer:
            # Re-check after acquiring the exclusive build lock in case another writer
            # published an identical cache while we were checking.
            existing = open_cached_store(policy, expected_fingerprint=fingerprint)
            if existing is not None:
                writer.abort()
                return existing

            for (
                valid_batch,
                valid_indices,
                valid_host_meta,
            ) in _iter_canonical_device_batches(
                source,
                plan,
                loader_options=loader_options,
                cutpoint=resolved_cutpoint,
                epoch=0,
                key=effective_key,
                source_name=source_name,
                split_name=split_name,
            ):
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
            writer.commit()
    except CacheError:
        raise
    except StorageError as exc:
        raise _translate_storage_error(exc, path=cache_path, topology=topology) from exc

    return ArrowRecordStore.open(
        root,
        expected_schema=CACHE_SCHEMA_V2,
        mmap=policy.mmap,
        verify_sha256=False,
    )


__all__ = [
    "iter_valid_device_batches",
    "materialize_device_cache",
]
