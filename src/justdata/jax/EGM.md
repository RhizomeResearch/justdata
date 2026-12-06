# `justdata.jax`

## Overview

`justdata.jax` is the pure-JAX runtime, sharding, PRNG, device-stage execution, and pipeline orchestration layer for
`justdata`. It layers strictly on top of `justdata.core` without importing modality packages (`justdata.vision` or
`justdata.acoustic`), providing live JAX mesh topology inspection, coordinate-addressed PRNG folding, cutpoint-sliceable
`DeviceStage` composition, zero-collective GSPMD batch mixing, double-buffered async H2D prefetching, host-local JAX ETL
for caches and single-host `float64` Welford statistics, and the top-level `load`, `load_inventory`, and
`load_replay_epoch` entrypoints.

## Interface

- `[__init__.py:__all__]` — Re-exports 25 public symbols across `etl`, `loader`, `mixing`, `prefetch`, `prng`, `stages`,
  `stats`, and `topology`.
- `[loader.py:PipelineBundle]`, `[loader.py:ReplayEpoch]`, `[loader.py:load]`, `[loader.py:load_inventory]`,
  `[loader.py:load_replay_epoch]`, `[loader.py:_assemble_pipeline_bundle]` — Immutable, zero-resource compiled pipeline
  descriptor (`iter_host`, `iter_device`, `iter_ready`, `describe`), bound replay handle (`bundle`, `state`,
  `remaining_batches`, `remaining_examples`), primary v2 loading entrypoints, and internal bundle-assembly helper shared
  cross-package with `justdata.vision.pipelines`. `load(source, spec, *, split=None, ...)` and `load_replay_epoch`
  accept one URI, one `RecordSource`, or a homogeneous sequence of either: `split` is required for URIs and must be
  `None` for `RecordSource`s, and mixed sequences raise `ValueError`. `[loader.py:_load_bundles_for_specs]` resolves the
  source, `pre_filter`, cache, and worker preflight once for multi-spec callers (corruption builders), requiring every
  spec to share one cache prefix; its private `lineage` argument lets spectrogram corruption bundles built over a
  feature cache record the raw source's names, splits, descriptors, `pre_filter`, and backend versions, so DCASE split
  guards and cache/replay keys still see them, while `provenance` and `source_digest` stay the store's own.
  `justdata.vision.eval_buckets` reuses `_prepare_source`, `_bundle_from_setup`, `_compile_full_plan`,
  `_merge_backend_versions`, and `_validate_load_args` to build every bucket's bundle from one setup.
  `[loader.py:_prepare_source]` runs under `memoize_source_provenance()`, so each node's digest is evaluated once per
  setup.
- `[stages.py:DeviceStage]` — Frozen ordered tuple of pure batch-level `DeviceOp`s satisfying `DeviceTransform`,
  exposing `is_stochastic`, `stochastic_op_names`, `cutpoints`, `cutpoint_index`, `prefix_through`, and `suffix_after`
  with coordinate-folded per-op PRNG dispatch.
- `[prng.py:fold_sample_keys]`, `[prng.py:fold_batch_key]`, `[prng.py:make_run_key]`, `[prng.py:require_key]`,
  `[prng.py:resolve_sample_keys]`, `[prng.py:IntLike]` — Coordinate-addressed deterministic JAX PRNG key folding with
  disjoint per-sample/per-batch domain tags and `jax_enable_x64`-invariant `(is_neg, hi, lo)` `uint32` word encoding.
- `[mixing.py:sample_beta]`, `[mixing.py:smooth_labels]`, `[mixing.py:sample_valid_partner_indices]`,
  `[mixing.py:apply_scoped_batch_mix]`, `[mixing.py:validate_num_classes]`, `[mixing.py:is_sparse_int_labels]`,
  `[mixing.py:broadcast_mix_coefficient]`, `[mixing.py:blend_prepared_labels]`, `[mixing.py:mask_prepared_labels]`,
  `[mixing.py:record_hard_label_metadata]` (re-exporting `[../core/protocols.py:MixingScope]` and
  `[../core/protocols.py:LabelMixMode]`) — Mesh-agnostic, padding-mask-aware `per_device` (`[D, B_local]` `vmap`) and
  `global` batch mixing and shared label-blending helpers using a fixed 16-step Marsaglia-Tsang log-Gamma `Beta(a, b)`
  sampler with Ahrens-Dieter small-alpha boosting.
- `[prefetch.py:DevicePrefetcher]`, `[prefetch.py:DeviceBatchIterator]`, `[prefetch.py:ReadyBatchIterator]`,
  `[prefetch.py:compile_device_runner]`, `[prefetch.py:resolve_device_sharding]`, `[prefetch.py:build_leaf_shardings]`,
  `[prefetch.py:validate_host_batch_for_device]` — Context-managed async double-buffered H2D transfer thread, shared
  single-argument runner/JIT compiler (also consumed by `etl.py`), per-leaf sharding builder, string-free schema
  validator, and optional JIT-compiled device-transform iterator.
- `[topology.py:topology_from_jax]`, `[topology.py:batch_axis_shard_count]`,
  `[topology.py:validate_sharding_for_topology]`, `[topology.py:make_single_device_sharding]`,
  `[topology.py:is_single_device_sharding]` — Live JAX device and 1D/2D `Mesh` inspection into JAX-free `TopologySpec`
  descriptors and sharding compatibility assertions.
- `[etl.py:iter_valid_device_batches]`, `[etl.py:materialize_device_cache]` — Host-local JAX ETL driver running
  `HostStage` + `DeviceStage.prefix_through(cutpoint)` (or the full `DeviceStage` when `resolved_cutpoint=None`, used by
  `justdata.acoustic.corruptions`; JIT-compiled via `compile_device_runner` when `num_workers > 0`, eager when
  `num_workers == 0`, with optional `canonical_order: bool = False` and `skip_worker_preflight: bool = False`, which
  `compute_feature_stats` sets because the bundle already ran the preflight), stripping `padding_mask == False` tail
  rows, and materializing `device_frontend` or full-stage Arrow IPC v2 caches in canonical `0..N-1` order.
- `[stats.py:compute_feature_stats]` — Single-host eval-mode `float64` Welford feature statistics streaming over valid
  device batches (supporting optional `cutpoint`, resetting `layout=None` at `"device_frontend"`) with main-process
  string `groupby` metadata joins.

## Invariants

- **Acyclic Layering & Exemption Scope**: `justdata.jax` is exempt from Ruff `TID251`, imports only `jax`, `numpy`,
  stdlib, and `justdata.core.*`, and never imports `justdata.vision` or `justdata.acoustic`; conversely, `justdata.core`
  never imports `justdata.jax`.
- **Zero-Resource Bundles & Scoped Resource Lifetimes**: `[loader.py:PipelineBundle]` holds no live worker processes,
  threads, or device queues; `[loader.py:PipelineBundle.iter_host]`, `[loader.py:PipelineBundle.iter_device]`, and
  `[loader.py:PipelineBundle.iter_ready]` own iterator lifetimes via context managers (`__enter__`/`__exit__`, `close`,
  and `weakref.finalize`), defaulting `prefetch=None` to `0` (synchronous consumer-thread execution) when
  `num_workers == 0` and `2` otherwise, flushing mutable `MetadataSidecar` updates only on clean close/exhaustion, and
  suppressing flushes on unhandled exceptions (`[prefetch.py:DevicePrefetcher.close]`). The prefetch producer thread
  holds only a weak reference to its `DevicePrefetcher`, so an abandoned, unclosed iterator is still finalized.
- **Multi-Host Sharding, Scalar Replication & Cardinality Lockstep**: `[topology.py:topology_from_jax]` rejects meshes
  where hosts hold non-contiguous, uneven, or partially overlapping coordinates along `data_axis`;
  `[prefetch.py:resolve_device_sharding]` requires an explicit `NamedSharding` matching `topology.effective_data_shards`
  when `topology.process_count > 1`; `[prefetch.py:build_leaf_shardings]` shards rank >= 1 leaves on axis 0 and
  replicates rank-0 scalars (`PartitionSpec()`); `[prefetch.py:DevicePrefetcher]` checks global batch cardinality via
  `multihost_utils.assert_equal` when `jax.distributed.is_initialized()` and transfers via `jax.device_put`
  (single-host) or `jax.make_array_from_process_local_data` (multi-host); `[loader.py:PipelineBundle.iter_device]`
  forbids `metadata_mode == 'full'` and `[prefetch.py:validate_host_batch_for_device]` rejects string/bytes/object
  leaves and schema mismatches.
- **Coordinate-Addressed PRNG & Cutpoint Continuity**: `[prng.py:fold_sample_keys]` (`0x53414D50`) and
  `[prng.py:fold_batch_key]` (`0x42415443`) encode integer coordinates into unsigned `(is_neg, hi, lo)` `uint32` words
  so `-1` sentinels never collide with non-negative indices and folding is independent of `jax_enable_x64`;
  `[stages.py:DeviceStage]` enforces unique non-empty cutpoints, fails via `[prng.py:require_key]` when a stochastic
  stage is called with `key=None`, and preserves `op_index_offset` across `[stages.py:DeviceStage.suffix_after]` so
  cached suffixes draw identical PRNG keys to uncached runs.
- **Zero-Collective Scoped Mixing & Padding Safety**: `[mixing.py:sample_beta]` replaces `jax.random.beta`'s
  `lax.while_loop` with a 16-step `lax.scan` Marsaglia-Tsang log-Gamma sampler (Ahrens-Dieter boost for `alpha < 1`,
  `jax.nn.sigmoid(log_g1 - log_g2)`), emitting zero cross-device collectives under `[mixing.py:apply_scoped_batch_mix]`
  `per_device` `[D, B_local]` `vmap`; `[mixing.py:sample_valid_partner_indices]` and
  `[mixing.py:_invoke_local_with_mask_guard]` ensure padded rows (`padding_mask == False`) are never chosen as mix
  partners and padded rows or shards with `<= 1` valid row remain exact identities.
- **Strict Inventory, Replay, Cache & ETL Contracts**: `[loader.py:_build_bundle]` rejects `pre_filter` on
  `AdmittedInventory` with `ValueError` and `[loader.py:load_inventory]` exposes no `pre_filter` parameter;
  `[loader.py:_validate_source_input_keys]` checks `get_record_keys` (through schema-transparent `ConcatRecordSource` /
  `IndexedRecordSource`) against each plan's `HostStage.required_input_keys` before any record read, pointing to
  `justdata.sources.project(...)` on a miss; only after every branch passes does it warn on explicit
  `project(columns=...)` targets the leading `SelectInputKeys` strips (even when the child's keys are unknown), and
  logging other stripped keys at DEBUG; `[loader.py:_build_bundle]` evaluates `get_source_provenance(raw_source)` once
  (recording its digest, possibly `None`, as `ExecutedConfig["source"]["source_digest"]`), raises
  `CacheError("unverified_source_provenance")` for unverified sources with a `CachePolicy`
  (`ReplayError("unsupported_replay", "unverified_source_provenance")` under `load_replay_epoch`) and logs a warning
  otherwise, propagates `HostStage.op_index_offset` on `"host_preprocessed"` cache tails, excludes `"jax"` from
  `upstream_backend_versions` for `HOST_CUTPOINTS` cache fingerprints, and binds stochastic-freeze caches to
  `_bound_epoch = 0` (raising `ValueError` on `epoch != 0`); `[loader.py:load_replay_epoch]` forbids
  `CachePolicy(allow_stochastic_freeze=True)` and mutable sidecars, verifies exact `ReplayState` parity, and rejects
  mismatched `epoch` arguments on the returned bundle (`ReplayError`); `[etl.py:materialize_device_cache]` builds the
  full cache on each host, while `[etl.py:iter_valid_device_batches]` and `[stats.py:compute_feature_stats]` require
  `topology.process_count == 1` (and `bundle.mode == 'eval'` for stats); `[prefetch.py:ReadyBatchIterator]` JIT-compiles
  `device_transform` when `num_workers > 0` and runs eagerly when `num_workers == 0`; when compiling,
  `[prefetch.py:_build_device_runner]` (shared by `ReadyBatchIterator` and `compile_device_runner`) passes the transform
  object itself to `jax.jit` and passes `key` as a traced argument, so successive runners and iterators over the same
  stage reuse one JAX trace instead of recompiling, except that a deterministic (`key=None`) transform which is
  unhashable (e.g. a `DeviceStage` holding an unhashable custom op) is jitted through a fresh per-runner wrapper.

## Side Effects

- **JAX Runtime & Profiler Activity**: Queries live JAX device/process topology (`jax.local_devices`,
  `jax.process_index`, `jax.process_count`, `jax.distributed.is_initialized`), triggers XLA H2D transfers and `jax.jit`
  compilation caches (`[prefetch.py:_put_batch_to_device]`, `[prefetch.py:ReadyBatchIterator]`,
  `[prefetch.py:compile_device_runner]`), runs `multihost_utils.assert_equal` collective checks in distributed runs, and
  emits `jax.profiler.TraceAnnotation` spans (`justdata.host.next`, `justdata.h2d`, `justdata.prefetch_wait`,
  `justdata.device_transform`).
- **Background Prefetch Thread & Host Resource Teardown**: `[prefetch.py:DevicePrefetcher]` spawns a daemon thread
  (`justdata-device-prefetch`) when `prefetch > 0`, manages a bounded `queue.Queue` and a `threading.Semaphore` acquired
  before H2D transfer to cap in-flight HBM allocations, joins the thread on `close()` or finalization, closes the
  underlying `HostBatchIterator`, then runs its `on_close` callback (`PipelineBundle.iter_device` passes
  `release_source_handles` when sidecar tracking keeps source handles open in the main process).
  `[stats.py:compute_feature_stats]` and `[etl.py:materialize_device_cache]` release source handles in `finally`.
- **Disk Cache & Sidecar I/O**: `[loader.py:_build_bundle]` registers the built-in `hf:` / `tfds:` catalog loaders,
  resolves URI sources (which may fetch/cache external data), opens or eagerly materializes host
  (`materialize_host_cache`) or `device_frontend` (`[etl.py:materialize_device_cache]`) Arrow IPC v2 stores under
  `FileLock`, and updates/flushes caller `MetadataSidecar` instances as batches are consumed in the main process.

## Verification

- Run:
  `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py tests/test_cross_modal_parity.py`
- Run: `uv run pytest tests/test_import_firewall.py`
