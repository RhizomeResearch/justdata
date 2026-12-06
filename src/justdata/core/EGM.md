# `justdata.core`

## Overview

`justdata.core` is the modality-neutral, JAX- and SciPy-free host execution foundation for `justdata`. It defines the
core protocols and static batch schema contracts; frozen declarative pipeline, topology, and loader specs; thread-safe
registries and URI prefix source loader dispatch; canonical `ExecutedConfig` v2 snapshots; serializable pre-index
metadata filters and main-process JSONL sidecars; Arrow IPC v2 random-access storage (`records.arrow` and
`metadata.arrow`); eager auto-gated stage caching; strict SHA-256-verified offline inventory admission; committed-batch
replay state; pure-NumPy `float64` Welford feature statistics; and the internal Grain-backed random-access host engine.

## Interface

- `[__init__.py:__all__]` — Re-exports 58 package-level symbols, keeping 11 Arrow-backed cache and inventory exports
  lazy via PEP 562 `[__init__.py:__getattr__]` (`AdmittedInventory`, `CacheError`, `CachePolicy`, `InventoryAsset`,
  `InventoryFilter`, `InventoryLoadError`, `InventoryRecord`, `InventorySource`, `admit_inventory`, `inspect_cache`,
  `open_inventory`).
- `[protocols.py:RecordSource]`, `[protocols.py:HostTransform]`, `[protocols.py:DeviceOp]`,
  `[protocols.py:DeviceTransform]`, `[protocols.py:ArraySpec]`, `[protocols.py:BatchSchema]`,
  `[protocols.py:CANONICAL_ARRAY_DTYPES]`, `[protocols.py:ALLOWED_ARRAY_DTYPES]`, `[protocols.py:HOST_CUTPOINTS]` (the
  `ResolvedCutpoint` values without `"device_frontend"`, in alias order), and the shared runtime aliases
  `[protocols.py:MixingScope]`, `[protocols.py:LabelMixMode]`, `[protocols.py:ResolvedCutpoint]`,
  `[protocols.py:PipelineMode]`, `[protocols.py:OpScope]` — Runtime-checkable host/device protocols and immutable,
  picklable nested leaf-schema descriptors (`to_leaves`, `from_leaves`, `to_dict`, `from_dict`).
- `[protocols.py:ProvenanceMode]`, `[protocols.py:SourceProvenance]`, `[protocols.py:get_source_provenance]`,
  `[protocols.py:dominant_provenance_mode]`, `[protocols.py:ColumnarMetadataSource]`,
  `[protocols.py:walk_record_sources]`, `[protocols.py:release_source_handles]`, `[protocols.py:describe_source_tree]`,
  `[protocols.py:get_record_keys]`, `[protocols.py:memoize_source_provenance]` — Source provenance (`verified`,
  `user_fingerprint`, `unverified`; optional `provenance()`, else `source_digest()` where `None` means unverified), a
  context manager that memoizes `get_source_provenance` per node (by identity, through a `ContextVar`; nested scopes
  share the outer memo), the optional streaming metadata protocol (`metadata_column_paths`, `iter_metadata_batches`),
  and duck-typed source-graph helpers over optional `child_sources()`, `release_handles()`, `describe_source()`, and
  `record_keys()` hooks.
- `[specs.py:_SerializableConfig]`, `[specs.py:_WrappedPipelineSpecMixin]`, `[specs.py:HostStage]`,
  `[specs.py:PipelinePlan]`, `[specs.py:PipelineSpec]`, `[specs.py:TopologySpec]`, `[specs.py:LoaderOptions]`,
  `[specs.py:coordinate_schema_fields]`, `[specs.py:get_config_field]`, `[specs.py:resolve_pipeline_spec_class]`,
  `[specs.py:SelectInputKeys]` — Frozen validated config mixin (`to_dict`, `to_json`, `from_dict`, `from_json`,
  `replace`, `hash`), wrapped-spec serialization mixin, ordered host stage tuple (with `op_index_offset` preserving
  full-pipeline host RNG `op_index` on cutpoint tails, AND-of-ORs `required_input_keys`, and `accepted_input_keys` read
  from a leading `SelectInputKeys`), the deterministic top-level input-key selector, compiled host/device plan, abstract
  preset-resolvable spec (`from_preset`, `preset_hash`, `backend_versions`, `compile`), data-parallel shard topology,
  runtime loader options, and shared spec/schema helpers.
- `[registry.py:Registry]`, `[registry.py:DatasetInfo]`, `[registry.py:PRESET_REGISTRY]`,
  `[registry.py:DATASET_REGISTRY]`, `[registry.py:VISION_CORRUPTION_REGISTRY]`,
  `[registry.py:ACOUSTIC_CORRUPTION_REGISTRY]`, `[registry.py:CORRUPTION_REGISTRIES]`,
  `[registry.py:get_corruption_registry]`, `[registry.py:qualified_name]`, `[registry.py:Modality]` — Thread-safe
  exact-key registries with explicit aliases and modality-scoped corruption registry lookup.
- `[sources.py:SourceLoader]`, `[sources.py:register_source_loader]`, `[sources.py:get_source_loader]`,
  `[sources.py:list_source_prefixes]`, `[sources.py:source_cache_dir]`, `[sources.py:normalize_record_index]`,
  `[sources.py:file_stat_entry]`, `[sources.py:strip_uri_prefix]`, `[sources.py:split_uri_options]`,
  `[sources.py:stream_sha256_entries]`, `[sources.py:root_relative_posix_path]`, `[sources.py:root_relative_stat_entry]`
  — URI prefix `RecordSource` loader protocol (`exist_ok=True` makes re-registration a no-op), longest-prefix resolver,
  `~/.cache/justdata` cache directory helper, and shared index/stat/URI/digest utilities (`split_uri_options` splits
  `<prefix><name>?k=v` and rejects unknown, duplicate, or empty options; `stream_sha256_entries` hashes length-prefixed
  canonical JSON entries in `O(1)` RAM).
- `[executed_config.py:ExecutedConfig]`, `[executed_config.py:build_executed_config_v2]`,
  `[executed_config.py:canonical_config_json]`, `[executed_config.py:canonical_config_sha256]`,
  `[executed_config.py:normalize_backend_versions]` — Frozen `schema_version=2` canonical JSON execution snapshot
  (`from_dict`, `from_v2`, `to_dict`, `to_json`, `to_bytes`, `sha256`).
- `[filters.py:MetadataFilter]`, `[filters.py:validate_metadata_filter]`, `[filters.py:filter_by_metadata]`,
  `[filters.py:groupby_metadata]`, `[filters.py:hashable_metadata_value]`, `[filters.py:lookup_metadata_key]`,
  `[filters.py:normalize_group_keys]` — Serializable `&`-composable exact, `*_in`, and custom callable `predicate`
  (`MetadataFilter(predicate=...)`) pre-index metadata filters and groupings streamed batch by batch over
  `ColumnarMetadataSource` leaves with type-safe PyArrow comparisons (per child for `ConcatRecordSource`, via the parent
  for monotonic `IndexedRecordSource`, reading only the selected rows' metadata when the parent cannot stream), falling
  back to `RecordSource.get_record_metadata` for predicates, nested keys, unsupported Arrow types, and non-columnar
  sources, with deterministic index SHA-256 digests (`select_indices`, `select_with_digest`, `digest_for_indices`,
  `digest`), plus shared metadata key/group normalization helpers; each `*_in` value set is coerced to an Arrow array
  once per column type per filter pass (`[filters.py:_membership_value_set]`).
- `[metadata.py:MetadataSidecar]`, `[metadata.py:apply_metadata_mode]`, `[metadata.py:numeric_metadata]`,
  `[metadata.py:stable_int64_hash]`, `[metadata.py:python_value]`, `[metadata.py:json_value]`,
  `[metadata.py:get_metadata_value]`, `[metadata.py:derive_row_id]`, `[metadata.py:combined_view_metadata]`,
  `[metadata.py:validate_sidecar_usage]`, `[metadata.py:MetadataMode]`, `[metadata.py:VALID_METADATA_MODES]`,
  `[metadata.py:SidecarPolicy]`, `[metadata.py:RESERVED_METADATA_KEYS]` — Metadata projection (`full`, `numeric_only`,
  `none`), process-stable 63-bit integer hashing, per-row/per-view metadata derivation (`derive_row_id` normalizes an
  explicit `row_id` through `python_value` before its integer check; `derive_row_id` and the sidecar share
  `[metadata.py:_composite_identity_hash]` over `python_value`-normalized `dataset`/`split`/`clip_id`, so worker and
  sidecar `row_id`s agree), and main-process JSONL sidecar tracking (`record_metadata`, `record_batch`, `from_metadata`,
  `from_inventory`, `write_jsonl`, `read_jsonl`, `flush`, `close`, `digest`; `record_batch` cleans and keys
  `view_metadata` once per batch, at the first valid row).
- `[_storage.py:ArrowRecordWriter]`, `[_storage.py:ArrowRecordStore]`, `[_storage.py:StoreManifest]`,
  `[_storage.py:ColumnSpec]`, `[_storage.py:MetadataColumnSpec]`, `[_storage.py:StagedRecordsSummary]`,
  `[_storage.py:StorageError]`, `[_storage.py:verify_store]`, `[_storage.py:open_store]`,
  `[_storage.py:write_arrow_store]`, `[_storage.py:detect_v1_artifact]`, `[_storage.py:extract_specs_from_schema]`,
  `[_storage.py:metadata_arrow_type]`, `[_storage.py:record_column_arrow_type]`, `[_storage.py:canonical_json_bytes]`,
  `[_storage.py:file_sha256]`, and storage constants (`CACHE_SCHEMA_V2`, `INVENTORY_SCHEMA_V2`, `VALID_SCHEMAS_V2`,
  `V1_SCHEMAS`, `DEFAULT_RECORD_BATCH_SIZE`, `SUPPORTED_ARRAY_DTYPES`, `SUPPORTED_METADATA_DTYPES`, `MANIFEST_FILE`,
  `METADATA_FILE`, `RECORDS_FILE`, `LEGACY_RECORDS_FILE`) — Internal Arrow IPC v2 record storage, non-blocking locked
  atomic publisher, and manifest/Arrow integrity verifier; `ArrowRecordStore` is a verified `ColumnarMetadataSource`
  with `record_keys`, `describe_source`, and non-destructive `release_handles`.
- `[cache.py:CachePolicy]`, `[cache.py:CacheError]`, `[cache.py:CacheCutpoint]`, `[cache.py:ResolvedCutpoint]`,
  `[cache.py:resolve_cache_cutpoint]`, `[cache.py:describe_upstream_host_plan]`, `[cache.py:compute_cache_fingerprint]`,
  `[cache.py:open_cached_store]`, `[cache.py:materialize_host_cache]`, `[cache.py:inspect_cache]`,
  `[cache.py:translate_cache_storage_error]`, `[cache.py:_materialize_cache_store]`, `[cache.py:_corruption_base_cache]`
  — Eager, quota-bounded (`max_bytes`, `max_examples`), auto-gated stage-typed disk caching (`justdata.cache.v2`),
  shared Arrow store materialization with `justdata.jax.etl` (including `"spectrogram_eval_full"` cutpoint description
  for `justdata.acoustic.corruptions`), shared corruption base-cache cutpoint validation (`"auto"` or
  `"host_preprocessed"`), and full SHA-256 cache state inspection (`missing`, `incomplete`, `complete`, `corrupt`,
  `unsupported_v1_format`).
- `[inventory.py:InventoryAsset]`, `[inventory.py:InventoryRecord]`, `[inventory.py:InventorySource]`,
  `[inventory.py:InventoryFilter]`, `[inventory.py:InventoryLoadError]`, `[inventory.py:AdmittedInventory]`,
  `[inventory.py:admit_inventory]`, `[inventory.py:open_inventory]`, `[inventory.py:manifest_digest]` — Offline
  SHA-256-verified admission into Arrow IPC v2 snapshots (`justdata.inventory.v2`) implementing `RecordSource` with
  structured failure attribution (`issue`, `report`); `AdmittedInventory` is a leaf forwarding the store's columnar,
  key, description, and handle-release hooks (column paths and keys read from the cached manifest).
- `[replay.py:REPLAY_SCHEMA_V2]`, `[replay.py:ReplayError]`, `[replay.py:ReplayState]`,
  `[replay.py:canonical_source_digest]`, `[replay.py:collect_backend_versions]`,
  `[replay.py:collect_source_backend_versions]`, `[replay.py:count_real_examples]` — Committed-batch replay cursor
  (`justdata.replay.v2`), exact compatibility checking, monotonic `with_next_batch` advancement, import-free backend
  version collection (plus conflict-checked `backend_versions()` merged across a source graph), and `padding_mask`
  valid-row counting.
- `[stats.py:WelfordAccumulator]`, `[stats.py:accumulate_batch_stats]`, `[stats.py:resolve_batch_axes]` — Layout-aware
  pure-NumPy `float64` Chan/Welford population mean/std accumulators returning `float32` summaries.
- `[engine.py:build_host_iterator]`, `[engine.py:iter_canonical_records]`, `[engine.py:HostBatchIterator]`,
  `[engine.py:HostWorkerError]`, `[engine.py:ConcatRecordSource]`, `[engine.py:IndexedRecordSource]`,
  `[engine.py:compute_epoch_cardinality]`, `[engine.py:make_host_rng]`, `[engine.py:compute_worker_intra_op_threads]`,
  `[engine.py:assert_worker_isolation]`, `[engine.py:estimate_shm_batch_bytes]`, `[engine.py:check_dev_shm_preflight]`,
  `[engine.py:SHM_MIN_NBYTES]`, `[engine.py:preflight_worker_source]` — Internal Grain random-access host engine with
  block-interleaved sharding, 4-round Feistel shuffling, record-addressed `PCG64` RNG, shared-memory transport
  (`>= 64 KiB`), worker thread clamping, and a Protocol 5 worker-source preflight; the combinators implement
  `child_sources`, monotonic `provenance`, `describe_source`, and `record_keys`.

## Invariants

- **Strict Import Firewall & Core Acyclicity**: Modules under `justdata.core` never import `jax`, `jaxlib`, `scipy`
  (enforced by Ruff `TID251`), `tensorflow`, `torch`, `torchcodec`, `justdata.jax`, `justdata.vision`, or
  `justdata.acoustic`; `grain` is imported strictly lazily inside `[engine.py:build_host_iterator]`,
  `[engine.py:iter_canonical_records]`, `[engine.py:_grain_map]`, `[engine.py:_start_grain_mp_iterator]`, and
  `[engine.py:_SlotExecuteTransform._map_slot_to_record]` so importing `justdata.core` or `justdata.core.engine` leaves
  both `grain` and `jax` out of `sys.modules`.
- **Static Schemas, Topology & Loader Validation**: `[protocols.py:ArraySpec]` restricts dtypes to
  `ALLOWED_ARRAY_DTYPES` and confines `dtype='string'` to scalar `shape=()` metadata leaves; `[specs.py:PipelinePlan]`
  forbids `dtype='bfloat16'` in `host_schema` (restricting `bfloat16` to `device_schema`); `[protocols.py:BatchSchema]`
  stores sorted nested fields in `MappingProxyType` with pickle-safe `__getstate__`/`__setstate__`;
  `[specs.py:TopologySpec]` requires `0 <= effective_dp_process_index < effective_dp_process_count <= process_count`,
  `effective_data_shards % effective_dp_process_count == 0`, and `global_batch_size` divisible by both
  `effective_data_shards` and `effective_dp_process_count`; `[specs.py:LoaderOptions]` defaults
  `effective_drop_remainder` to `mode == 'train'`.
- **Thread-Safe Duplicate-Rejecting Registries**: `[registry.py:Registry]` synchronizes mutations under `threading.Lock`
  and rejects duplicate keys, self-referential aliases, and key/alias collisions; `[sources.py:register_source_loader]`
  and `[sources.py:get_source_loader]` guard `_SOURCE_LOADERS` with `_SOURCE_LOCK`, reject duplicate prefixes unless
  `exist_ok=True` (which keeps the first loader), and dispatch by longest registered URI prefix.
- **Monotonic Provenance & Canonical Source Graphs**: `[protocols.py:SourceProvenance]` carries a non-empty digest iff
  its mode is not `"unverified"`; `ConcatRecordSource` and `IndexedRecordSource` take the dominant child mode
  (`unverified` > `user_fingerprint` > `verified`) and keep their pre-provenance digest payloads for verified children;
  `[protocols.py:walk_record_sources]` yields each node once in pre-order, preferring `child_sources()` over legacy
  `.sources`/`._source`, and every core safety, backend-version, and handle-release walk goes through it.
- **Fail-Closed Unverified Caching & Replay**: `justdata.jax.loader` and `justdata.acoustic.corruptions` read
  `[protocols.py:get_source_provenance]` once per load (the loader's source setup runs under
  `memoize_source_provenance()`, and combinator `describe_source()` hooks go through `get_source_provenance`);
  unverified sources raise `CacheError("unverified_source_provenance")` with a `CachePolicy` and
  `ReplayError("unsupported_replay", "unverified_source_provenance")` in `load_replay_epoch`, and otherwise load with a
  warning and a `None` `source_digest`.
- **Deterministic Random-Access Sharding, Sentinel Padding & Worker Isolation**: `[engine.py:_SlotExecuteTransform]`
  maps each slot deterministically via block-interleaved indices (`u = b*B_global + d*B_local + i`, or
  `b*B_global + i*D + d` when `num_repeats > 1`) and (in `mode="train"`) 4-round Feistel `index_shuffle` seeded by
  `SHA-256("justdata.feistel.v2:<run_seed>:<epoch>:<view>")`, derives worker-count-invariant `PCG64` RNGs via
  `[engine.py:make_host_rng]`, emits sentinel `-1` tail rows (`padding_mask=False`, `global_record_index=-1`,
  `supervision_valid=False`) reconciled against dynamic `None` dimensions, and never transmits string metadata over
  multiprocessing IPC (joining `metadata_mode='full'` in the main process); with `num_workers > 0`,
  `[engine.py:preflight_worker_source]` pickles the source graph once (Protocol 5, buffers counted out-of-band) before
  any record read, raising `RuntimeError` on `torch`/`torchvision`/`torchaudio`/`torchcodec`/`tensorflow` or `justdata`
  device-package references, `TypeError` on unpicklable members, and warning above 256 MiB or 25% of available RAM
  across workers; `[engine.py:assert_worker_isolation]` (and its read-only `[engine.py:_check_worker_isolation]` after
  every worker record read and host-transform pass) rejects those banned modules and non-CPU XLA backends (both errors
  point to `num_workers=0`, `justdata.sources.from_records`/`from_columns`, or a local Arrow cache) while
  `[engine.py:check_dev_shm_preflight]` fails fast on Linux when `/dev/shm` cannot hold
  `num_workers * per_worker_buffer_size * estimated_shm_batch_bytes`.
- **Arrow IPC v2 Integrity, Atomic Publication & v1 Rejection**: `[_storage.py:ArrowRecordWriter]` writes uncompressed
  little-endian C-contiguous `records.arrow` (`col_0`, `col_1`, ...) and single-RecordBatch `metadata.arrow` into
  `.<name>.tmp.<pid>` under a non-blocking `FileLock(f"{path}.lock", timeout=0)`, enforces `max_examples` and
  `max_bytes` incrementally and on `finish_records()`, and publishes via `os.replace` without mutating live mmap'd
  inodes; `[_storage.py:verify_store]` and `[_storage.py:detect_v1_artifact]` reject legacy `records.tfrecord` or `*.v1`
  manifests with `code="unsupported_v1_format"`; `[_storage.py:ArrowRecordStore]` pickles only `(path, manifest, mmap)`
  and re-opens handles lazily per PID/fork; with `mmap=True` it keeps every visited record batch's zero-copy fields
  keyed by batch index (so shuffled reads skip IPC batch re-reads), cleared on fork reset and `release_handles`/`close`.
- **Auto-Gated Caching & Narrow Fingerprints**: `[cache.py:resolve_cache_cutpoint]` rejects cutpoints downstream of
  stochastic host or pre-frontend device ops unless `allow_stochastic_freeze=True`
  (`CacheError("stochastic_upstream")`); `[cache.py:compute_cache_fingerprint]` hashes only
  `(schema, source_digest, pre_filter_digest, upstream_stage_plan_json, upstream_backend_versions, cutpoint)` (adding
  `stochastic_freeze: (run_seed, epoch=0, view)` only when `froze_stochastic=True`) so changing downstream
  augmentations, batch size, or worker counts never invalidates a deterministic cache.
- **Inventory Admission, Replay & Sidecar Safety**: `[inventory.py:admit_inventory]` verifies every asset's 64-hex
  SHA-256 digest before `reader`/`adapter`/`validate`/`InventoryFilter`, enforces unique `record_id` and
  `metadata.example_id` equality, rejects (`"invalid_schema"`) `metadata.*` schema leaves that are non-scalar or outside
  `_storage.SUPPORTED_METADATA_DTYPES`, commits `report.json` whose SHA-256 is stored as `manifest.fingerprint`, and
  re-verifies via `[inventory.py:open_inventory]`; `[replay.py:ReplayState]` rejects `justdata.replay.v1`
  (`"unsupported_v1_format"`), requires exact equality across all fields except `next_batch`, and enforces monotonic
  `with_next_batch`; `[metadata.py:validate_sidecar_usage]` requires `metadata_mode == "numeric_only"`, forbids mutable
  `MetadataSidecar` when `process_count > 1`, and rejects reserved `RESERVED_METADATA_KEYS` (`row_id`,
  `row_fingerprint`, `view_id`, `view_fingerprint`).
- **Canonical JSON & Population Statistics**: `[executed_config.py:canonical_config_json]` and
  `[_storage.py:canonical_json_bytes]` emit UTF-8 sorted-key compact JSON with `allow_nan=False`;
  `[specs.py:PipelineSpec.preset_hash]` hashes `"justdata.preset.v2:" + canonical_config_json(self.to_dict())` to a
  64-hex SHA-256 digest; `[stats.py:WelfordAccumulator]` always includes batch axis `0`, merges moments in `float64`,
  and returns `float32` population `mean`/`std`.

## Side Effects

- **In-Memory Registry & Lock Mutations**: `[registry.py:Registry.register]`, `[registry.py:Registry.register_alias]`,
  `[sources.py:register_source_loader]`, and `[metadata.py:_path_lock]` acquire module/instance `threading.Lock` locks
  and mutate process-global registration/lock tables.
- **Worker Process & Native Threadpool Mutation**: `[engine.py:build_host_iterator]` and
  `[engine.py:iter_canonical_records]` spawn Grain multiprocessing workers when `num_workers > 0`, allocate and unlink
  POSIX `/dev/shm` `SharedMemoryArray` buffers (flushed via `SharedMemoryArray._del_thread_pool` on close/finalizer),
  set `os.environ.setdefault("JAX_PLATFORMS", "cpu")` plus `jax_config.update("jax_platforms", "cpu")` via
  `sys.modules.get("jax")` in `[engine.py:assert_worker_isolation]`, and clamp OpenCV (`cv2.setNumThreads`), BLAS/OpenMP
  (`threadpoolctl.threadpool_limits`), and PyArrow (`pa.set_cpu_count`, `pa.set_io_thread_count(1)`) thread pools inside
  worker processes.
- **Locked Disk I/O & Atomic File/Directory Replacement**: `[_storage.py:ArrowRecordWriter]`,
  `[cache.py:materialize_host_cache]`, and `[inventory.py:admit_inventory]` create sibling `.lock` files and
  `.<name>.tmp.<pid>` staging directories, write `records.arrow`, `metadata.arrow`, `manifest.json`, and optional
  `report.json`, publish atomically via `os.replace`, and clean up staging/backup trees via `shutil.rmtree`;
  `[_storage.py:ArrowRecordStore]` lazily opens `pyarrow.memory_map` or `pyarrow.OSFile` handles, which
  `[protocols.py:release_source_handles]` closes after metadata filtering/grouping, after the main-process `/dev/shm`
  probe when workers own all reads, on `HostBatchIterator` close, and when `iter_canonical_records` finishes;
  `[metadata.py:MetadataSidecar.write_jsonl]` creates parent directories, writes a sibling `NamedTemporaryFile`,
  `os.fsync`s file and directory descriptors, and atomically `os.replace`s the JSONL sidecar.

## Verification

- Run: `uv run pytest tests/test_import_firewall.py tests/test_grain_engine_resources.py tests/test_arrow_storage_v2.py`
- Run: `uv run pytest tests/test_inventory.py tests/test_cache_execution.py tests/test_replay.py`
- Run: `uv run pytest tests/test_cross_modal_parity.py`
