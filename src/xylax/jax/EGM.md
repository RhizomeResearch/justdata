# `xylax.jax`

## Overview

`xylax.jax` is the pure-JAX runtime, sharding, PRNG, device-stage execution, and pipeline orchestration layer for
`xylax`. It layers strictly on top of `xylax.core` and `xylax.sources` without importing modality packages
(`xylax.vision`, `xylax.acoustic`, `xylax.text`, or `xylax.multimodal`), providing live JAX mesh topology inspection,
coordinate-addressed PRNG folding, cutpoint-sliceable `DeviceStage` composition, zero-collective GSPMD batch mixing and
`PrepareLabelsOp`, double-buffered async H2D prefetching, host-local JAX ETL for caches and single-host `float64`
Welford statistics, and the top-level `load`, `load_inventory`, and `load_replay_epoch` entrypoints.

## Interface

- `[__init__.py:__all__]` — Re-exports 26 public symbols across `etl`, `loader`, `mixing` (including `PrepareLabelsOp`),
  `prefetch`, `prng`, `stages`, `stats`, and `topology`.
- `[loader.py:PipelineBundle]`, `[loader.py:ReplayEpoch]`, `[loader.py:load]`, `[loader.py:load_inventory]`,
  `[loader.py:load_replay_epoch]`, `[loader.py:_build_bundle]` — Immutable, zero-resource compiled pipeline descriptor
  (`iter_host`, `iter_device`, `iter_ready`, `describe`), bound replay handle (`bundle`, `state`, `remaining_batches`,
  `remaining_examples`), primary v2 loading entrypoints, and internal single-bundle builder shared cross-package with
  `xylax.vision.pipelines`. `[loader.py:_build_bundle]` is the single-spec wrapper (`replay`, `_compiled_plan`,
  `_extra_source_fields`) over `[loader.py:_load_bundles_for_specs]`, the one orchestrator, which chains
  `[loader.py:_prepare_source]` (URI/`RecordSource` resolution via `[loader.py:_resolve_sources]` plus input-key,
  `pre_filter`, and provenance checks into a `[loader.py:_SourceSetup]`), `[loader.py:_resolve_cache]` (cutpoint and
  fingerprint as a `[loader.py:_CacheResolution]`), `[loader.py:_materialize_cache]`, the worker preflight, and
  `[loader.py:_bundle_from_setup]` (cache-hit tail plan from `[loader.py:_cache_tail_plan]`, then
  `[loader.py:_assemble_pipeline_bundle]`); `load_replay_epoch` reads its replay identity (source digest, `pre_filter`
  digest, backend versions) back from the bundle's `ExecutedConfig`. `load(source, spec, *, split=None, ...)` and
  `load_replay_epoch` accept one URI, one `RecordSource`, or a homogeneous sequence of either: `split` is required for
  URIs and must be `None` for `RecordSource`s, and mixed sequences raise `ValueError`. `[loader.py:_resolve_sources]`
  names each resolved URI source after its requested split when the catalog loader returns exactly one source per split,
  otherwise `"<uri>[<i>]"` (`RecordSource` inputs get `""`), and combines several sources into one `ConcatRecordSource`
  carrying those names. `[loader.py:_prepare_source]` builds the canonical `ExecutedConfig["source"]` descriptor
  (`sources`: URIs or `RecordSource` type names; `splits`: requested URI splits, empty for `RecordSource` inputs;
  `provenance`, `source_digest`, `num_examples`, `is_admitted_inventory`, `descriptors`) and the worker-error split
  label: the requested URI splits, or for `RecordSource` inputs the comma-joined `descriptor_splits` of the descriptor
  tree, so a failed read in a builder-made source still names its split, into which `[loader.py:_source_descriptor]`
  merges internal callers' extra fields (e.g. `record_seeds_sha256` for seeded dense files, `eval_bucket_digest` for
  bucketed eval), raising `ValueError` when one collides with a canonical key. `[loader.py:_merge_backend_versions]`
  merges `spec.backend_versions()` with the source graph's versions (`ValueError` on a conflicting key) through
  `collect_backend_versions`. `[loader.py:_load_bundles_for_specs]` resolves the source, `pre_filter`, cache, and worker
  preflight once for all its specs (one for `_build_bundle`, several for corruption builders), requiring every spec to
  share one cache prefix, and takes the private `replay`, `plans`, and `extra_source_fields` arguments; its private
  `lineage` argument lets spectrogram corruption bundles built over a feature cache record the raw source's names,
  splits, descriptors, `pre_filter`, and backend versions, so DCASE split guards and cache/replay keys still see them,
  while `provenance` and `source_digest` stay the store's own. `xylax.vision.eval_buckets` reuses `_SourceSetup`,
  `_prepare_source`, `_bundle_from_setup`, `_compile_full_plan`, `_merge_backend_versions`, and `_validate_load_args` to
  build every bucket's bundle from one setup; `xylax.acoustic.corruptions` reuses `_SourceSetup`, `_prepare_source`, and
  `_merge_backend_versions` for its spectrogram base cache and `_load_bundles_for_specs` (as does `xylax.vision.minic`)
  for corruption bundles. `[loader.py:_prepare_source]` runs under `memoize_source_provenance()`, so each node's digest
  is evaluated once per setup. `[loader.py:_load_bundles_for_specs]` resolves external artifacts once per spec via
  `spec.resolve_artifacts(data_dir=data_dir)` (skipping when `plans is not None and cache is None`, and verifying exact
  provenance parity when `plans is not None and cache is not None`), compiles full and cache-hit tail plans via
  `spec.compile_with_artifacts(...)`, captures `source_bytes` once per source from `preflight_worker_source`, runs
  `preflight_worker_transforms` once per bundle's final `active_plan` inside `_bundle_from_setup`, forwards
  `resolved_artifacts` into `ExecutedConfig.from_v2(...)`, and renders a modality-neutral `[Artifacts]` block in
  `PipelineBundle.describe()` whenever `plan.resolved_artifacts` is non-empty.
- `[stages.py:DeviceStage]` — Frozen ordered tuple of pure batch-level `DeviceOp`s satisfying `DeviceTransform`,
  exposing `is_stochastic`, `stochastic_op_names`, `cutpoints`, `cutpoint_index`, `prefix_through`, and `suffix_after`
  with coordinate-folded per-op PRNG dispatch.
- `[prng.py:fold_sample_keys]`, `[prng.py:fold_batch_key]`, `[prng.py:make_run_key]`, `[prng.py:require_key]`,
  `[prng.py:resolve_sample_keys]`, `[prng.py:IntLike]` — Coordinate-addressed deterministic JAX PRNG key folding with
  disjoint per-sample/per-batch domain tags and `jax_enable_x64`-invariant `(is_neg, hi, lo)` `uint32` word encoding.
  `resolve_sample_keys` splits a scalar typed key or a raw `(2,)` key into `B` per-sample keys, uses a typed `Key[B]` or
  raw `(B, 2)` key array as is, and raises `ValueError` for any other shape.
- `[mixing.py:PrepareLabelsOp]`, `[mixing.py:_prepare_target_labels]`, `[mixing.py:sample_beta]`,
  `[mixing.py:smooth_labels]`, `[mixing.py:sample_valid_partner_indices]`, `[mixing.py:apply_scoped_batch_mix]`,
  `[mixing.py:validate_num_classes]`, `[mixing.py:is_sparse_int_labels]`, `[mixing.py:broadcast_mix_coefficient]`,
  `[mixing.py:blend_prepared_labels]`, `[mixing.py:mask_prepared_labels]`, `[mixing.py:record_hard_label_metadata]`
  (re-exporting `[../core/protocols.py:MixingScope]` and `[../core/protocols.py:LabelMixMode]`) — Deterministic
  per-sample label conversion/smoothing (`PrepareLabelsOp` with `PrepareLabelsOp.from_contract(...)`, shared by vision,
  text, and multimodal) and mesh-agnostic, padding-mask-aware `per_device` (`[D, B_local]` `vmap`) and `global` batch
  mixing using a fixed 16-step Marsaglia-Tsang log-Gamma `Beta(a, b)` sampler with Ahrens-Dieter small-alpha boosting.
  `smooth_labels` keeps sparse integer labels unchanged when `label_smoothing == 0.0`, `one_hot=False`, and
  `bce_target=False`, otherwise converts them to `float32` one-hot `[..., num_classes]`; dense float (or rank >= 2
  integer/bool with trailing `num_classes`) targets are cast to `float32`; smoothing applies
  `targets * (1 - eps) + eps / num_classes`.
- `[prefetch.py:DevicePrefetcher]`, `[prefetch.py:DeviceBatchIterator]`, `[prefetch.py:ReadyBatchIterator]`,
  `[prefetch.py:compile_device_runner]`, `[prefetch.py:resolve_device_sharding]`, `[prefetch.py:build_leaf_shardings]`,
  `[prefetch.py:validate_host_batch_for_device]` — Context-managed async double-buffered H2D transfer thread, shared
  single-argument runner/JIT compiler (also consumed by `etl.py`), per-leaf sharding builder, string-free schema
  validator, and optional JIT-compiled device-transform iterator.
- `[topology.py:topology_from_jax]`, `[topology.py:batch_axis_shard_count]`,
  `[topology.py:validate_sharding_for_topology]`, `[topology.py:make_single_device_sharding]`,
  `[topology.py:is_single_device_sharding]` — Live JAX device and 1D/2D `Mesh` inspection into JAX-free `TopologySpec`
  descriptors and sharding compatibility assertions. `[topology.py:_resolve_mesh_data_axis]` resolves
  `topology_from_jax`'s `data_axis`: an explicit axis must exist in the mesh, a 1D mesh uses its sole axis, a multi-axis
  mesh uses `"data"` when present, and anything else raises `ValueError`. `topology_from_jax` raises `ValueError` when
  `data_axis` is set with `mesh=None`, and validates an optional keyword `global_batch_size` via
  `TopologySpec.validate_global_batch_size` on both the mesh and no-mesh paths. `batch_axis_shard_count` returns 1 for
  single-device shardings or an unsharded axis 0, multiplies mesh axis sizes for a tuple `PartitionSpec` batch entry,
  and probes `shard_shape` for custom `Sharding` subclasses.
- `[etl.py:iter_valid_device_batches]`, `[etl.py:materialize_device_cache]` — Host-local JAX ETL driver running
  `HostStage` + `DeviceStage.prefix_through(cutpoint)` (or the full `DeviceStage` when `resolved_cutpoint=None`, used by
  `xylax.acoustic.corruptions`; JIT-compiled via `compile_device_runner` when `num_workers > 0`, eager when
  `num_workers == 0`, with optional `canonical_order: bool = False` and `skip_worker_preflight: bool = False`, honored
  only when `canonical_order=False` and set by `compute_feature_stats` because the bundle already ran the preflight),
  stripping `padding_mask == False` tail rows, and materializing `device_frontend` or full-stage Arrow IPC caches in
  canonical `0..N-1` order. `[etl.py:_local_etl_sharding]` uses a 1D `"data"` `Mesh` over `jax.local_devices()` only
  when there is more than one local device and `batch_size` is a multiple of the device count (at least one row per
  device), otherwise `local_devices[0]`; canonical tail rows are zero-padded (`[etl.py:_zero_template_like]`).
  `materialize_device_cache` strips `[etl.py:_RUNTIME_BATCH_KEYS]` (`batch_index`, `epoch`, `global_record_index`,
  `padding_mask`, `repetition_index`, `view`) and writes each record with its host metadata (from the batch, else the
  source's `get_record_metadata`), to which the device output's metadata adds only missing keys.
- `[stats.py:compute_feature_stats]` — Single-host eval-mode `float64` Welford feature statistics streaming over valid
  device batches (supporting optional `cutpoint`, resetting `layout=None` at `"device_frontend"`) with main-process
  string `groupby` metadata joins.

## Invariants

- **Acyclic Layering & Exemption Scope**: `xylax.jax` is exempt from Ruff `TID251`, imports only `jax`, `numpy`, stdlib,
  `loguru`, `xylax.core.*`, and `xylax.sources.*` (`[loader.py:_resolve_sources]` registers the built-in URI loaders
  from `xylax.sources.uris`, and `[loader.py:_validate_source_input_keys]` reads
  `xylax.sources.mapping.ProjectedRecordSource`), and never imports `xylax.vision`, `xylax.acoustic`, `xylax.text`, or
  `xylax.multimodal`; conversely, neither `xylax.core` nor `xylax.sources` imports `xylax.jax`.
- **Zero-Resource Bundles & Scoped Resource Lifetimes**: `[loader.py:PipelineBundle]` holds no live worker processes,
  threads, or device queues; `[loader.py:PipelineBundle.iter_host]`, `[loader.py:PipelineBundle.iter_device]`, and
  `[loader.py:PipelineBundle.iter_ready]` own iterator lifetimes via context managers (`__enter__`/`__exit__`, `close`,
  and `weakref.finalize`), defaulting `prefetch=None` to `0` (synchronous consumer-thread execution) when
  `num_workers == 0` and `2` otherwise, flushing mutable `MetadataSidecar` updates only on clean close/exhaustion, and
  suppressing flushes on unhandled exceptions (`[prefetch.py:DevicePrefetcher.close]`): `iter_device` passes a mutable
  sidecar's `flush` as `DevicePrefetcher`'s `on_clean_close`, which runs only after a clean, non-failed close. The
  prefetch producer thread holds only a weak reference to its `DevicePrefetcher`, so an abandoned, unclosed iterator is
  still finalized. `HostBatchIterator` (core) and `[prefetch.py:ReadyBatchIterator]` register their own
  `weakref.finalize` (never a clean close), while `[prefetch.py:DeviceBatchIterator]` relies on its wrapped
  `DevicePrefetcher`'s finalizer. `[loader.py:PipelineBundle.iter_host]` accepts a per-call `metadata_mode` override
  (`None` falls back to `LoaderOptions.metadata_mode`), raises `ValueError` for values outside `MetadataMode`, and runs
  `validate_sidecar_usage` against the effective mode.
- **Multi-Host Sharding, Scalar Replication & Cardinality Lockstep**: `[topology.py:topology_from_jax]` rejects meshes
  where hosts hold non-contiguous, uneven, or partially overlapping coordinates along `data_axis`;
  `[prefetch.py:resolve_device_sharding]` requires an explicit `NamedSharding` matching `topology.effective_data_shards`
  when `topology.process_count > 1`, places single-shard runs on `local_devices[0]` via
  `[topology.py:make_single_device_sharding]`, and otherwise (single host, `effective_data_shards > 1`, no explicit
  sharding) builds a 1D `"data"` `Mesh` over the first `effective_data_shards` local devices, raising `ValueError` when
  too few local devices exist; `[prefetch.py:build_leaf_shardings]` shards rank >= 1 leaves on axis 0 and replicates
  rank-0 scalars (`PartitionSpec()`); `[prefetch.py:DevicePrefetcher]` checks global batch cardinality via
  `multihost_utils.assert_equal` over a `jnp.int32` scalar when `jax.distributed.is_initialized()` and transfers via
  `jax.device_put` (single-host) or `jax.make_array_from_process_local_data` (multi-host);
  `[loader.py:PipelineBundle.iter_device]` forbids `metadata_mode == 'full'`. `[prefetch.py:DevicePrefetcher]` runs
  `[prefetch.py:validate_host_batch_for_device]` on the first host batch only, or on every batch when
  `validate_every_batch=True` (forwarded by `[loader.py:PipelineBundle.iter_device]` and `iter_ready`); the validator
  always rejects string/bytes/object leaves and, given an `expected_schema`, checks each declared leaf's presence, rank,
  sized (non-`None`) axes, and dtype; undeclared extra leaves pass, `dtype="string"` schema leaves are skipped, and
  `metadata.*` leaves are skipped under `metadata_mode="none"`.
- **Coordinate-Addressed PRNG & Cutpoint Continuity**: `[prng.py:fold_sample_keys]` (`0x53414D50`) and
  `[prng.py:fold_batch_key]` (`0x42415443`) encode integer coordinates into unsigned `(is_neg, hi, lo)` `uint32` words
  so `-1` sentinels never collide with non-negative indices and folding is independent of `jax_enable_x64`;
  `[stages.py:DeviceStage]` enforces unique non-empty cutpoints, fails via `[prng.py:require_key]` when a stochastic
  stage is called with `key=None`, and preserves `op_index_offset` across `[stages.py:DeviceStage.suffix_after]` so
  cached suffixes draw identical PRNG keys to uncached runs.
- **Zero-Collective Scoped Mixing & Padding Safety**: `[mixing.py:sample_beta]` replaces `jax.random.beta`'s
  `lax.while_loop` with a 16-step `lax.scan` Marsaglia-Tsang log-Gamma sampler (Ahrens-Dieter boost for `alpha < 1`,
  `jax.nn.sigmoid(log_g1 - log_g2)`), emitting zero cross-device collectives under `[mixing.py:apply_scoped_batch_mix]`
  `per_device` `[D, B_local]` `vmap` (`[mixing.py:_sample_log_gamma_fixed]` is the fixed-step scan;
  `apply_scoped_batch_mix` infers the `vmap` `out_axes` with `jax.eval_shape`, mapping rank-0 mixer outputs to `None`
  and every other leaf to axis 0); `[mixing.py:sample_valid_partner_indices]` and
  `[mixing.py:_invoke_local_with_mask_guard]` ensure padded rows (`padding_mask == False`) are never chosen as mix
  partners and padded rows or shards with `<= 1` valid row remain exact identities: `sample_valid_partner_indices`
  `argsort`s uniform keys in `[0, 1)` for valid rows and `2.0` for padded rows, packing the shuffled valid indices into
  the prefix `[0:valid_count]`, cyclically shifts every valid row's partner by one valid rank when the draw is the full
  identity and `valid_count >= 2` (so no shard self-mixes entirely), and padded rows keep identity partners.
- **Strict Inventory, Replay, Cache & ETL Contracts**: `[loader.py:_prepare_source]` rejects `pre_filter` on
  `AdmittedInventory` with `ValueError` and `[loader.py:load_inventory]` exposes no `pre_filter` parameter;
  `[loader.py:_validate_source_input_keys]` checks `get_record_keys` (through schema-transparent `ConcatRecordSource` /
  `IndexedRecordSource`) against each plan's `HostStage.required_input_keys` before any record read, pointing to
  `xylax.sources.project(...)` on a miss; only after every branch passes does it warn on explicit `project(columns=...)`
  targets the leading `SelectInputKeys` strips (even when the child's keys are unknown), and logging other stripped keys
  at DEBUG; `[loader.py:_prepare_source]` evaluates `get_source_provenance(raw_source)` once (recording its digest,
  possibly `None`, as `ExecutedConfig["source"]["source_digest"]`), raises `CacheError("unverified_source_provenance")`
  for unverified sources with a `CachePolicy` (`ReplayError("unsupported_replay", "unverified_source_provenance")` under
  `load_replay_epoch`) and logs a warning otherwise; `[loader.py:_cache_tail_plan]` propagates
  `HostStage.op_index_offset` on `"host_preprocessed"` cache tails, `[loader.py:_resolve_cache]` excludes `"jax"` from
  `upstream_backend_versions` for `HOST_CUTPOINTS` cache fingerprints, and `[loader.py:_bundle_from_setup]` binds
  stochastic-freeze caches to `_bound_epoch = 0` (raising `ValueError` on `epoch != 0`); `[loader.py:load_replay_epoch]`
  rejects a non-integer, boolean, or negative `epoch` with `ReplayError("invalid_replay_cursor", "state_format")`,
  forbids `CachePolicy(allow_stochastic_freeze=True)` and mutable sidecars, verifies exact `ReplayState` parity, and
  binds the returned bundle so `[loader.py:PipelineBundle._resolve_epoch]` rejects a mismatched iterator `epoch` with
  `ReplayError("invalid_replay_cursor", "epoch_mismatch")`; `[etl.py:materialize_device_cache]` builds the full cache on
  each host, while `[etl.py:iter_valid_device_batches]` always runs host-locally (an internal `process_count == 1`
  topology and a `jax.local_devices()` sharding, full `0..N-1` pass) and raises `ValueError` only when given an optional
  `topology` with `process_count != 1`, and `[stats.py:compute_feature_stats]` requires
  `bundle.topology.process_count == 1` and `bundle.mode == 'eval'`; `[prefetch.py:ReadyBatchIterator]` JIT-compiles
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
  emits `jax.profiler.TraceAnnotation` spans (`xylax.host.next`, `xylax.h2d`, `xylax.prefetch_wait`,
  `xylax.device_transform`).
- **Background Prefetch Thread & Host Resource Teardown**: `[prefetch.py:DevicePrefetcher]` spawns a daemon thread
  (`xylax-device-prefetch`) when `prefetch > 0`, manages a bounded `queue.Queue` and a `threading.Semaphore` acquired
  before H2D transfer to cap in-flight HBM allocations. On `close()` or finalization,
  `[prefetch.py:_finalize_prefetcher]` sets the stop event, drains queued device batches (host shared memory was already
  copied and unlinked by `HostBatchIterator`), joins the thread with `timeout=5.0`, closes the underlying
  `HostBatchIterator`, then runs its `on_close` callback (`PipelineBundle.iter_device` passes `release_source_handles`
  when sidecar tracking keeps source handles open in the main process); error exits close with
  `suppress_clean_callbacks=True`. `[stats.py:compute_feature_stats]` and `[etl.py:materialize_device_cache]` release
  source handles in `finally`.
- **Disk Cache & Sidecar I/O**: `[loader.py:_resolve_sources]` registers the built-in `hf:` / `tfds:` catalog loaders
  and resolves URI sources (which may fetch/cache external data); `[loader.py:_materialize_cache]` opens or eagerly
  materializes host (`materialize_host_cache`) or `device_frontend` (`[etl.py:materialize_device_cache]`) Arrow IPC
  stores under `FileLock`; bundles update/flush caller `MetadataSidecar` instances as batches are consumed in the main
  process.

## Verification

- Run:
  `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py tests/test_vision_mixing.py tests/acoustic/test_batch_mixup.py`
  (without the flag, `tests/sharding_harness.py:require_4_devices` runs every selected 4-device test in one
  forced-4-device subprocess per session and reports each result back to its test).
- Run: `uv run pytest tests/test_cross_modal_parity.py tests/test_import_firewall.py`
