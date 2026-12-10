# `xylax.core`

## Overview

`xylax.core` is the modality-neutral, JAX- and SciPy-free host execution foundation for `xylax`. It defines the core
protocols and static batch schema contracts; frozen declarative pipeline, topology, and loader specs; thread-safe
registries and URI prefix source loader dispatch; canonical `ExecutedConfig` v2 snapshots; serializable pre-index
metadata filters and main-process JSONL sidecars; Arrow IPC random-access storage (`records.arrow` and
`metadata.arrow`); eager auto-gated stage caching; strict SHA-256-verified offline inventory admission; committed-batch
replay state; pure-NumPy `float64` Welford feature statistics; and the internal Grain-backed random-access host engine.

## Interface

- `[__init__.py:__all__]` — Re-exports 60 package-level symbols (including `NormalizeLabelTransform` and
  `ResolvedArtifacts`), keeping 11 Arrow-backed cache and inventory exports lazy via PEP 562 `[__init__.py:__getattr__]`
  (`AdmittedInventory`, `CacheError`, `CachePolicy`, `InventoryAsset`, `InventoryFilter`, `InventoryLoadError`,
  `InventoryRecord`, `InventorySource`, `admit_inventory`, `inspect_cache`, `open_inventory`).
- `[protocols.py:RecordSource]`, `[protocols.py:HostTransform]`, `[protocols.py:DeviceOp]`,
  `[protocols.py:DeviceTransform]`, `[protocols.py:ArraySpec]`, `[protocols.py:BatchSchema]`,
  `[protocols.py:CANONICAL_ARRAY_DTYPES]`, `[protocols.py:ALLOWED_ARRAY_DTYPES]`, `[protocols.py:HOST_CUTPOINTS]` (the
  `ResolvedCutpoint` values without `"device_frontend"`, in alias order), and the shared runtime aliases
  `[protocols.py:MixingScope]`, `[protocols.py:LabelMixMode]`, `[protocols.py:MultiLabelEncoding]`,
  `[protocols.py:ResolvedCutpoint]`, `[protocols.py:PipelineMode]`, `[protocols.py:OpScope]` — Runtime-checkable
  host/device protocols and immutable, picklable nested leaf-schema descriptors (`to_leaves`, `from_leaves`, `to_dict`,
  `from_dict`).
- `[labels.py:NormalizeLabelTransform]`, `[labels.py:CompiledLabelContract]`, `[labels.py:validate_label_spec_fields]`,
  `[labels.py:compile_label_contract]`, `[labels.py:_unpack_1d_sequence]` — Shared JAX-free host label normalization
  (`single_label` -> `int64`, `multi_label` with `"indices"` unique-index scatter or `"multi_hot"` exact-length
  `{0, 1}`/bool/finite-`[0, 1]` vector -> `float32[C]`), 1-D sequence/binary-buffer validation, and 7-field label spec
  validation/compilation helpers shared by `xylax.text` and `xylax.multimodal`.
- `[protocols.py:ProvenanceMode]`, `[protocols.py:SourceProvenance]`, `[protocols.py:get_source_provenance]`,
  `[protocols.py:dominant_provenance_mode]`, `[protocols.py:ColumnarMetadataSource]`,
  `[protocols.py:walk_record_sources]`, `[protocols.py:release_source_handles]`, `[protocols.py:describe_source_tree]`,
  `[protocols.py:iter_descriptor_nodes]`, `[protocols.py:descriptor_splits]`, `[protocols.py:get_record_keys]`,
  `[protocols.py:memoize_source_provenance]` — Source provenance (`verified`, `user_fingerprint`, `unverified`; optional
  `provenance()`, else `source_digest()` where `None` means unverified), a context manager that memoizes
  `get_source_provenance` per node (by identity, through a `ContextVar`; nested scopes share the outer memo), the
  optional streaming metadata protocol (`metadata_column_paths`, `iter_metadata_batches`), and duck-typed source-graph
  helpers over optional `child_sources()`, `release_handles()`, `describe_source()`, and `record_keys()` hooks.
  `iter_descriptor_nodes` walks a descriptor tree in pre-order (skipping malformed nodes, since recorded descriptors may
  come from a saved config), and `descriptor_splits` returns its distinct non-empty `split` values in order.
- `[specs.py:_SerializableConfig]`, `[specs.py:_WrappedPipelineSpecMixin]`, `[specs.py:ResolvedArtifacts]`,
  `[specs.py:HostStage]`, `[specs.py:PipelinePlan]`, `[specs.py:PipelineSpec]`, `[specs.py:TopologySpec]`,
  `[specs.py:LoaderOptions]`, `[specs.py:coordinate_schema_fields]`, `[specs.py:get_config_field]`,
  `[specs.py:resolve_pipeline_spec_class]`, `[specs.py:SelectInputKeys]`, `[specs.py:_coerce_nested_config]`,
  `[specs.py:_validate_compile_args]` — Frozen validated config mixin (`to_dict`, `to_json`, `from_dict`, `from_json`,
  `replace`, `hash`), wrapped-spec mixin (delegating `resolve_artifacts` only, never `compile_with_artifacts`), typed
  `ResolvedArtifacts(provenance, runtime)` separating recursively frozen JSON provenance from opaque in-process handles,
  ordered host stage tuple (with `op_index_offset`, `required_input_keys`, and `accepted_input_keys`), top-level
  input-key selector, compiled `PipelinePlan` (carrying recursively frozen, pickle-safe `resolved_artifacts` with v2.0
  unpickle fallback), abstract preset-resolvable `PipelineSpec` (`from_preset`, `preset_hash`, `backend_versions`,
  concrete `resolve_artifacts` / `compile_with_artifacts`, abstract `compile`), topology, loader options, and shared
  config/schema helpers.
- `[registry.py:Registry]`, `[registry.py:DatasetInfo]`, `[registry.py:PRESET_REGISTRY]`,
  `[registry.py:DATASET_REGISTRY]`, `[registry.py:VISION_CORRUPTION_REGISTRY]`,
  `[registry.py:ACOUSTIC_CORRUPTION_REGISTRY]`, `[registry.py:CORRUPTION_REGISTRIES]`,
  `[registry.py:get_corruption_registry]`, `[registry.py:qualified_name]`, `[registry.py:Modality]`,
  `[registry.py:CorruptionModality]` — Thread-safe exact-key registries with explicit aliases, four-modality
  `DatasetInfo.modality` (`"vision"`, `"acoustic"`, `"text"`, `"multimodal"`), and two-modality corruption lookup
  (`"vision"`, `"acoustic"`). `DatasetInfo.builder` is the dotted path of the `from_<dataset>(root, ...)` function for a
  release the user downloads, and `None` for datasets reached by URI or generic builders.
- `[sources.py:SourceLoader]`, `[sources.py:register_source_loader]`, `[sources.py:get_source_loader]`,
  `[sources.py:list_source_prefixes]`, `[sources.py:source_cache_dir]`, `[sources.py:normalize_record_index]`,
  `[sources.py:strip_uri_prefix]`, `[sources.py:split_uri_options]`, `[sources.py:parse_uri_bool]`,
  `[sources.py:parse_uri_list]`, `[sources.py:stream_sha256_entries]`, `[sources.py:root_relative_posix_path]`,
  `[sources.py:root_relative_stat_entry]` — URI prefix `RecordSource` loader protocol (`exist_ok=True` makes
  re-registration a no-op), longest-prefix resolver, `~/.cache/xylax` cache directory helper, and shared
  index/stat/URI/digest utilities (`split_uri_options` splits `<prefix><name>?k=v` and rejects unknown, duplicate, or
  empty options; `parse_uri_bool` accepts `1/true/yes/y` and `0/false/no/n` in any case and raises `ValueError` naming
  the key otherwise; `parse_uri_list` splits a comma-separated option into stripped names in order and rejects empty or
  repeated entries, leaving vocabulary checks to the caller; `stream_sha256_entries` hashes length-prefixed canonical
  JSON entries in `O(1)` RAM). The removed pre-2.0 prefixes in `[sources.py:_REMOVED_PREFIXES]` (`hf_audio:`,
  `local_audio:`) are never registered; `get_source_loader` only names them in its lookup `ValueError` hint, pointing
  callers at `hf:` and the `xylax.sources` builders. A name registered in `DATASET_REGISTRY` with a
  `DatasetInfo.builder` raises a `ValueError` naming that builder instead, since such a dataset has no URI.
- `[executed_config.py:ExecutedConfig]`, `[executed_config.py:build_executed_config_v2]`,
  `[executed_config.py:canonical_config_json]`, `[executed_config.py:canonical_config_sha256]`,
  `[executed_config.py:normalize_backend_versions]` — Frozen canonical JSON execution snapshot (`from_dict`, which
  canonicalizes any mapping without validating `schema_version` or layout, `from_v2`, `to_dict`, `to_json`, `to_bytes`,
  `sha256`). Only `build_executed_config_v2` (behind `from_v2`) builds the versioned payload: `schema_version=2`;
  `pipeline` (`spec_type`, `preset_hash`, `spec`, plus optional `resolved_artifacts` attached only when non-empty);
  `source`; `pre_filter` (`{filter, digest}` or `None`); `loader_options` (plus `effective_drop_remainder`); `topology`
  (plus `effective_data_shards`, `effective_dp_process_index`, `effective_dp_process_count`); `mixing_scope`;
  `normalize_backend_versions` output; and optional `cache`, `sidecar`, `replay`, `host_schema`, and `device_schema`.
- `[filters.py:MetadataFilter]`, `[filters.py:validate_metadata_filter]`, `[filters.py:filter_by_metadata]`,
  `[filters.py:groupby_metadata]`, `[filters.py:hashable_metadata_value]`, `[filters.py:lookup_metadata_key]`,
  `[filters.py:normalize_group_keys]` — Serializable `&`-composable exact, `*_in`, and custom callable `predicate`
  (`MetadataFilter(predicate=...)`) pre-index metadata filters and groupings streamed batch by batch over
  `ColumnarMetadataSource` leaves with type-safe PyArrow comparisons (per child for `ConcatRecordSource`, via the parent
  for monotonic `IndexedRecordSource`, reading only the selected rows' metadata when the parent cannot stream), falling
  back to `RecordSource.get_record_metadata` for predicates, nested keys, unsupported Arrow types, and non-columnar
  sources, with deterministic index SHA-256 digests (`select_indices`, `select_with_digest`, `digest_for_indices`,
  `digest`), plus shared metadata key/group normalization helpers; each `*_in` value set is coerced to an Arrow array
  once per column type per filter pass (`[filters.py:_membership_value_set]`). `MetadataFilter` holds `name`, `version`,
  `predicate`, `criteria`, and `children: tuple[MetadataFilter, ...] = ()`; `to_dict()` emits `kind` `"and"` (children
  under `"filters"`), `"predicate"`, or `"criteria"`. `select_indices` and `groupby_metadata` share
  `[filters.py:_iter_key_chunks]`, which streams concat children with running row offsets and monotonic index views
  through their parent with a cursor.
- `[metadata.py:MetadataSidecar]`, `[metadata.py:apply_metadata_mode]`, `[metadata.py:numeric_metadata]`,
  `[metadata.py:stable_int64_hash]`, `[metadata.py:python_value]`, `[metadata.py:json_value]`,
  `[metadata.py:get_metadata_value]`, `[metadata.py:derive_row_id]`, `[metadata.py:combined_view_metadata]`,
  `[metadata.py:validate_sidecar_usage]`, `[metadata.py:MetadataMode]`, `[metadata.py:VALID_METADATA_MODES]`,
  `[metadata.py:SidecarPolicy]`, `[metadata.py:RESERVED_METADATA_KEYS]` — Metadata projection (`full`, `numeric_only`,
  `none`), process-stable 63-bit integer hashing, per-row/per-view metadata derivation (`derive_row_id` normalizes an
  explicit `row_id` through `python_value` before its integer check; `derive_row_id` and the sidecar share
  `[metadata.py:_composite_identity_hash]` over `python_value`-normalized `dataset`/`split`/`clip_id`, so worker and
  sidecar `row_id`s agree), and main-process JSONL sidecar tracking (`add(example_id, metadata, *, identity=None)`,
  `add_view(example_id, view_id, metadata)`, `add_view_metadata(example_id, metadata) -> view_id`, `record_metadata`,
  `record_batch`, `from_metadata`, `from_inventory`, `write_jsonl`, `read_jsonl`, `flush`, `close`, `digest`; the three
  `add*` mutators raise `ValueError` on an immutable sidecar; `record_batch` cleans and keys `view_metadata` once per
  batch, at the first valid row). As a context manager, a clean `__exit__` calls `close()` (flushing), while an
  exceptional exit marks the sidecar closed without writing to disk.
- `[_storage.py:ArrowRecordWriter]`, `[_storage.py:ArrowRecordStore]`, `[_storage.py:StoreManifest]`,
  `[_storage.py:ColumnSpec]`, `[_storage.py:MetadataColumnSpec]`, `[_storage.py:StagedRecordsSummary]`,
  `[_storage.py:StorageError]`, `[_storage.py:verify_store]`, `[_storage.py:open_store]`,
  `[_storage.py:write_arrow_store]`, `[_storage.py:extract_specs_from_schema]`, `[_storage.py:metadata_arrow_type]`,
  `[_storage.py:record_column_arrow_type]`, `[_storage.py:canonical_json_bytes]`, `[_storage.py:file_sha256]`, and
  storage constants (`CACHE_SCHEMA`, `INVENTORY_SCHEMA`, `VALID_SCHEMAS`, `DEFAULT_RECORD_BATCH_SIZE`,
  `SUPPORTED_ARRAY_DTYPES`, `SUPPORTED_METADATA_DTYPES`, `MANIFEST_FILE`, `METADATA_FILE`, `RECORDS_FILE`) — Internal
  Arrow IPC record storage, non-blocking locked atomic publisher, and manifest/Arrow integrity verifier;
  `ArrowRecordStore` is a verified `ColumnarMetadataSource` with `record_keys`, `describe_source`, and non-destructive
  `release_handles`; its `open(path, *, expected_schema=None, mmap=True, verify_sha256=True)` classmethod runs
  `verify_store` in the main process and returns the lazy reader, `get_metadata_column(key | path)` returns one
  `metadata.arrow` column (`KeyError` when absent, `RuntimeError` once closed), `manifest_sha256()` hashes
  `manifest.json`, and `source_digest()` returns the manifest fingerprint, else `manifest_sha256()`. `StorageError` (a
  `RuntimeError`) carries `.code`, `.message`, `.path`, and `.details`, with codes `concurrent_build`,
  `corrupt_artifact`, `invalid_path`, `invalid_schema`, `missing_artifact`, `quota_exceeded`, and `snapshot_exists`.
  `SUPPORTED_ARRAY_DTYPES` adds `int8`, `uint32`, and `uint64` to `CANONICAL_ARRAY_DTYPES` and excludes the device-only
  `bfloat16`; `SUPPORTED_METADATA_DTYPES` covers `string`, `bool`, the integer dtypes except `uint64`, and
  `float16`/`float32`/`float64`; nested metadata paths are stored under synthetic `__meta_<n>` column IDs;
  `DEFAULT_RECORD_BATCH_SIZE = 256`.
- `[cache.py:CachePolicy]`, `[cache.py:CacheError]`, `[cache.py:CacheCutpoint]`, `[cache.py:ResolvedCutpoint]`,
  `[cache.py:resolve_cache_cutpoint]`, `[cache.py:describe_upstream_host_plan]`, `[cache.py:compute_cache_fingerprint]`,
  `[cache.py:open_cached_store]`, `[cache.py:materialize_host_cache]`, `[cache.py:inspect_cache]`,
  `[cache.py:translate_cache_storage_error]`, `[cache.py:_materialize_cache_store]`, `[cache.py:_corruption_base_cache]`
  — Eager, quota-bounded (`max_bytes`, `max_examples`), auto-gated stage-typed disk caching (`xylax.cache.v1`), shared
  Arrow store materialization with `xylax.jax.etl` (including `"spectrogram_eval_full"` cutpoint description for
  `xylax.acoustic.corruptions`), shared corruption base-cache cutpoint validation (`"auto"` or `"host_preprocessed"`),
  and full SHA-256 cache state inspection (`missing`, `incomplete`, `complete`, `corrupt`).
- `[inventory.py:InventoryAsset]`, `[inventory.py:InventoryRecord]`, `[inventory.py:InventorySource]`,
  `[inventory.py:InventoryFilter]`, `[inventory.py:InventoryLoadError]`, `[inventory.py:AdmittedInventory]`,
  `[inventory.py:admit_inventory]`, `[inventory.py:open_inventory]`, `[inventory.py:manifest_digest]` — Offline
  SHA-256-verified admission into Arrow IPC snapshots (`xylax.inventory.v1`) implementing `RecordSource` with structured
  failure attribution (`issue`, `report`); `AdmittedInventory` is a leaf forwarding record reads,
  `iter_metadata_batches`, and `release_handles` to the store, reading `metadata_column_paths` and `record_keys` from
  the cached manifest, and exposing its own `describe_source`
  (`{kind: "admitted_inventory", inventory_id, num_examples, provenance: "verified"}`) and `source_digest` (SHA-256 of
  the canonical manifest JSON).
- `[replay.py:REPLAY_SCHEMA]`, `[replay.py:ReplayError]`, `[replay.py:ReplayState]`,
  `[replay.py:canonical_source_digest]`, `[replay.py:collect_backend_versions]`,
  `[replay.py:collect_source_backend_versions]`, `[replay.py:count_real_examples]` — Committed-batch replay cursor
  (`xylax.replay.v1`), exact compatibility checking, monotonic `with_next_batch` advancement, import-free backend
  version collection (plus conflict-checked `backend_versions()` merged across a source graph), and `padding_mask`
  valid-row counting; `cache.py` reuses the private `[replay.py:_is_positive_int]` and `[replay.py:_is_nonnegative_int]`
  validators.
- `[stats.py:WelfordAccumulator]`, `[stats.py:accumulate_batch_stats]`, `[stats.py:resolve_batch_axes]` — Layout-aware
  pure-NumPy `float64` Chan/Welford population mean/std accumulators returning `float32` summaries.
- `[engine.py:build_host_iterator]`, `[engine.py:iter_canonical_records]`, `[engine.py:HostBatchIterator]`,
  `[engine.py:HostWorkerError]`, `[engine.py:ConcatRecordSource]`, `[engine.py:IndexedRecordSource]`,
  `[engine.py:compute_epoch_cardinality]`, `[engine.py:make_host_rng]`, `[engine.py:compute_worker_intra_op_threads]`,
  `[engine.py:assert_worker_isolation]`, `[engine.py:estimate_shm_batch_bytes]`, `[engine.py:check_dev_shm_preflight]`,
  `[engine.py:SHM_MIN_NBYTES]`, `[engine.py:preflight_worker_source]` (returning `est_bytes: int`),
  `[engine.py:preflight_worker_transforms]` (per-op Protocol 5 preflight and cumulative spawn-RAM check) — Internal
  Grain random-access host engine with block-interleaved sharding, 4-round Feistel shuffling, record-addressed `PCG64`
  RNG, shared-memory transport (`>= 64 KiB`), worker thread clamping (including unconditional
  `TOKENIZERS_PARALLELISM=false` and `RAYON_NUM_THREADS=1` at the top of `_WorkerInitFn.__call__`), and worker
  source/transform preflight; the combinators implement `child_sources`, monotonic `provenance`, `describe_source`, and
  `record_keys`.
- `trace_span: Callable[[str], AbstractContextManager[Any]] | None = None` on `[engine.py:build_host_iterator]` and
  `[engine.py:HostBatchIterator]` — Optional profiling hook: each host batch fetch runs inside
  `trace_span("xylax.host.next")`, and no span opens when it is `None`; `xylax.jax.loader` and `xylax.jax.etl` pass
  `jax.profiler.TraceAnnotation`, so the core engine stays JAX-free.

## Invariants

- **Strict Import Firewall & Core Acyclicity**: Modules under `xylax.core` never import `jax`, `jaxlib`, `scipy`
  (enforced by Ruff `TID251`), `tensorflow`, `torch`, `torchcodec`, `xylax.jax`, `xylax.sources`, `xylax.vision`,
  `xylax.acoustic`, `xylax.text`, or `xylax.multimodal`; `grain` is imported strictly lazily inside
  `[engine.py:build_host_iterator]`, `[engine.py:iter_canonical_records]`, `[engine.py:_grain_map]`,
  `[engine.py:_start_grain_mp_iterator]`, and `[engine.py:_SlotExecuteTransform._map_slot_to_record]` so importing
  `xylax.core` or `xylax.core.engine` leaves both `grain` and `jax` out of `sys.modules`. These are module-level and
  static import rules: at runtime `[specs.py:resolve_pipeline_spec_class]` returns an already-loaded concrete
  `PipelineSpec` subclass by qualified name and otherwise `importlib.import_module`s the module named by a serialized
  `base_spec_type` only when it starts with `"xylax."` (`ValueError` otherwise or when the module is not found,
  `TypeError` unless it resolves to a concrete `PipelineSpec` subclass), so deserializing a wrapped spec can load the
  modality package defining its base spec.
- **Static Schemas, Topology & Loader Validation**: `[protocols.py:ArraySpec]` restricts dtypes to
  `ALLOWED_ARRAY_DTYPES` and restricts `dtype='string'` to scalar `shape=()` leaves (it has no path context;
  `BatchSchema` and `PipelinePlan` do not check where string leaves sit); `[specs.py:PipelinePlan.__post_init__]` raises
  `TypeError` unless `host` is a `HostStage`, `device` is callable with a boolean `is_stochastic`, both schemas are
  `BatchSchema`s, `supported_cutpoints` is a non-string sequence, and `view_descriptors` is a non-string sequence of
  mappings (frozen into `MappingProxyType`s), and raises `ValueError` for a `bfloat16` leaf in `host_schema`
  (restricting `bfloat16` to `device_schema`), a non-integer or `< 1` `num_repeats`, a non-string, empty, or duplicate
  cutpoint, and a `layout` that is neither `None` nor a non-empty `str`; `[protocols.py:BatchSchema]` stores sorted
  nested fields in `MappingProxyType` with pickle-safe `__getstate__`/`__setstate__`; `[specs.py:TopologySpec]` requires
  `0 <= effective_dp_process_index < effective_dp_process_count <= process_count` and
  `effective_data_shards % effective_dp_process_count == 0`, and `[specs.py:TopologySpec.validate_global_batch_size]`
  requires `global_batch_size` divisible by `effective_data_shards` (hence by `effective_dp_process_count`);
  `[specs.py:LoaderOptions]` defaults `effective_drop_remainder` to `mode == 'train'`.
- **Thread-Safe Duplicate-Rejecting Registries**: `[registry.py:Registry]` synchronizes mutations under `threading.Lock`
  and rejects duplicate keys, self-referential aliases, and key/alias collisions; `[sources.py:register_source_loader]`
  and `[sources.py:get_source_loader]` guard `_SOURCE_LOADERS` with `_SOURCE_LOCK`, reject duplicate prefixes unless
  `exist_ok=True` (which keeps the first loader), and dispatch by longest registered URI prefix.
- **Monotonic Provenance & Canonical Source Graphs**: `[protocols.py:SourceProvenance]` carries a non-empty digest iff
  its mode is not `"unverified"`; `ConcatRecordSource` and `IndexedRecordSource` take the dominant child mode
  (`unverified` > `user_fingerprint` > `verified`) and keep their pre-provenance digest payloads for verified children,
  so existing cache fingerprints stay valid: `[engine.py:ConcatRecordSource.provenance]` digests
  `canonical_config_sha256({"kind": "concat", "sources": [...]})` with one `{digest, length}` entry per child (plus
  `split` when `split_names` is set; an empty concat hashes an empty list), `[engine.py:IndexedRecordSource.provenance]`
  digests `{"kind": "indexed", "source_digest", "pre_filter_digest", "count"}`, and `source_digest()` returns these
  digests; `[protocols.py:walk_record_sources]` yields each node once in pre-order, preferring `child_sources()` over
  legacy `.sources`/`._source`, and every core safety, backend-version, and handle-release walk goes through it.
- **Fail-Closed Unverified Caching & Replay**: `xylax.jax.loader` and `xylax.acoustic.corruptions` read
  `[protocols.py:get_source_provenance]` once per load (the loader's source setup runs under
  `memoize_source_provenance()`, and combinator `describe_source()` hooks go through `get_source_provenance`);
  unverified sources raise `CacheError("unverified_source_provenance")` with a `CachePolicy` and
  `ReplayError("unsupported_replay", "unverified_source_provenance")` in `load_replay_epoch`, and otherwise load with a
  warning and a `None` `source_digest`.
- **Deterministic Random-Access Sharding, Sentinel Padding & Worker Isolation**: `[engine.py:_SlotExecuteTransform]`
  maps each slot deterministically via block-interleaved indices (`u = b*B_global + d*B_local + i`, or
  `b*B_global + i*D + d` when `num_repeats > 1`) and (in `mode="train"`) 4-round Feistel `index_shuffle` seeded by
  `SHA-256("xylax.feistel.v1:<run_seed>:<epoch>:<view>")`, derives worker-count-invariant `PCG64` RNGs via
  `[engine.py:make_host_rng]`, emits sentinel `-1` tail rows (`padding_mask=False`, `global_record_index=-1`,
  `supervision_valid=False`) reconciled against dynamic `None` dimensions, and never transmits string metadata over
  multiprocessing IPC (joining `metadata_mode='full'` in the main process); with `num_workers > 0`,
  `[engine.py:preflight_worker_source]` pickles the source graph once (Protocol 5, buffers counted out-of-band) before
  any record read, raising `RuntimeError` on `torch`/`torchvision`/`torchaudio`/`torchcodec`/`tensorflow`, `xylax.jax`,
  or `xylax.{vision,acoustic}.device` references, `TypeError` on unpicklable members, and warning above 256 MiB or 25%
  of available RAM across workers; `[engine.py:assert_worker_isolation]` (and its read-only
  `[engine.py:_check_worker_isolation]` after every worker record read and host-transform pass) rejects those banned
  modules (pointing to `num_workers=0`, `xylax.sources.from_records`/`from_columns`, or a local Arrow cache) and non-CPU
  XLA backends while `[engine.py:check_dev_shm_preflight]` fails fast on Linux when `/dev/shm` cannot hold
  `num_workers * per_worker_buffer_size * estimated_shm_batch_bytes`.
- **Host Batch Assembly**: `[engine.py:build_host_iterator]` maps one `[engine.py:_SlotExecuteTransform]` call per slot
  over `grain.MapDataset.range(total_slots)` through `[engine.py:_grain_map]` (a lazily defined `grain.transforms.Map`
  wrapper), batches with `[engine.py:_batch_samples_with_sentinel_reconciliation]`, and maps
  `[engine.py:_PostBatchTransform]`, which pops the internal `_batch_index` and attaches rank-0 `epoch` (`int32`),
  `view` (`int32`), and `batch_index` (`int64`). The slot map keeps canonical order outside `mode="train"`, sends every
  slot to record `0` when `N == 1`, and otherwise calls `index_shuffle(index=perm_pos, max_index=N - 1, ...)`. Host
  transforms run in `_SlotExecuteTransform` (batches) and `[engine.py:_CanonicalRecordTransform]` (the per-record
  `iter_canonical_records` stream feeding cache materialization, called inline when `num_workers == 0`); both inherit
  `[engine.py:_WorkerTransformBase]` (unpickling isolation, thread clamping, attributed source reads) and call
  `[engine.py:_apply_host_transforms]` with their own `op_index_offset`, which derives the per-record `make_host_rng`
  generators. With `num_workers > 0`, `[engine.py:_PostBatchTransform]` (per batch) and `_CanonicalRecordTransform` (per
  record) make non-object numeric leaves of `>= SHM_MIN_NBYTES` (65,536 bytes) C-contiguous via
  `[engine.py:_ensure_large_arrays_contiguous]` for Grain's `copy_to_shm`, and `[engine.py:_start_grain_mp_iterator]`
  chains `.to_iter_dataset(...)` (`num_threads=0`, `prefetch_buffer_size=0`),
  `grain.experimental.WithOptionsIterDataset` with `DatasetOptions(min_shm_size=SHM_MIN_NBYTES)`, and
  `.mp_prefetch(..., worker_init_fn=_WorkerInitFn(...))`. With `return_host_tracking=True`,
  `[engine.py:HostBatchIterator.__next__]` yields `(batch, (global_record_index, view_ids, padding_mask))` as `int64`,
  `int64`, and `bool` arrays (`global_record_index` and `padding_mask` copied). Normal exhaustion closes the iterator
  and flushes the sidecar; an exception from the raw iterator or an exceptional `with` exit closes it without flushing
  the sidecar; source handles are released in every case.
- **Worker Isolation Entry Points & Thread Clamping**: `[engine.py:_BANNED_WORKER_MODULES]` is `tensorflow`, `torch`,
  `torchaudio`, `torchcodec`, `torchvision`, `xylax.jax`, `xylax.vision.device`, and `xylax.acoustic.device` (with
  submodules). `preflight_worker_source` detects them in `[engine.py:_WorkerPreflightPickler.reducer_override]` from a
  module object's name, every class in a type's MRO, or an instance's `__module__` plus its type's MRO;
  `build_host_iterator(..., skip_worker_preflight=True)` skips the repeat `preflight_worker_source` and
  `preflight_worker_transforms` checks for `iter_host` / `iter_device`, whose bundle already ran them. In each worker
  the picklable `[engine.py:_WorkerInitFn]` unconditionally clamps `TOKENIZERS_PARALLELISM=false` and
  `RAYON_NUM_THREADS=1`, sets `_IN_GRAIN_WORKER = True`, runs `assert_worker_isolation()`, then applies the
  `compute_worker_intra_op_threads` budget via `[engine.py:_apply_worker_thread_limits]`;
  `[engine.py:_WorkerTransformBase.__setstate__]` re-runs `assert_worker_isolation()` and re-applies the limits on every
  worker unpickle; and `[engine.py:_ensure_current_worker_thread_clamped]` clamps each new OS thread once (tracked in
  `_CLAMPED_WORKER_THREAD_IDS`). `threadpoolctl` limiter handles stay alive in `_WORKER_THREADPOOL_LIMITERS` because
  libgomp stores `num_threads` per thread. The read-only `_check_worker_isolation` (banned modules plus
  `[engine.py:_check_worker_jax_backends]`) runs only inside workers.
- **`/dev/shm` Preflight Sizing**: `[engine.py:check_dev_shm_preflight]`
  `(*, num_workers, per_worker_buffer_size, estimated_shm_batch_bytes, shm_path="/dev/shm")` compares against `statvfs`
  `f_bavail * f_frsize` and is a no-op off Linux, when `num_workers <= 0` or the estimate is `<= 0`, or when `shm_path`
  is missing. `[engine.py:estimate_shm_batch_bytes]` `(host_schema, host_batch_size, *, record=None)` raises
  `ValueError` for a dynamic inner dimension without `record`; `build_host_iterator` measures host slot 0 in the main
  process as that record when the schema has a dynamic leaf, `num_workers > 0`, and Linux `/dev/shm` exists.
  `iter_canonical_records` accepts `estimated_shm_record_bytes` (a non-negative int or `None`); without it, the full
  transform chain runs on record 0 in the main process when Linux `/dev/shm` exists, and elsewhere the estimate is 0,
  which skips the preflight.
- **Sentinel Metadata Template & Static View IDs**: `[engine.py:_build_sentinel_metadata_template]` is built only under
  `"numeric_only"`: it combines the `host_schema`'s batched non-string `metadata.*` leaves (dynamic dims as `0`) with
  record 0's numeric metadata leaves (from `source.get_record_metadata(0)`, whose exceptions propagate from
  `build_host_iterator`), adds `int64` `row_id`/`view_id` scalars whenever any metadata or a sidecar is present, and
  raises `ValueError` on a record-0 `view_id` key. Collation zero-fills sentinel rows that miss a key or mismatch the
  first valid row's leaf shape or dtype. `[engine.py:_derive_static_view_id]` hashes
  `combined_view_metadata(plan.view_descriptors)` via `MetadataSidecar.view_key`, yielding 0 without descriptors.
  Standalone `[metadata.py:apply_metadata_mode]` drops empty `metadata` without injecting `row_id`/`view_id`.
- **Arrow IPC Integrity, Atomic Publication & v1 Rejection**: `[_storage.py:ArrowRecordWriter]` writes uncompressed
  little-endian C-contiguous `records.arrow` (`col_0`, `col_1`, ...) and single-RecordBatch `metadata.arrow` into
  `.<name>.tmp.<pid>` under a non-blocking `FileLock(f"{path}.lock", timeout=0)`, enforces `max_examples` before each
  `write()` and `max_bytes` incrementally on writes and record-batch flushes, re-checks `max_bytes` against the
  finalized file sizes in `finish_records()`, and publishes via `os.replace` without mutating live mmap'd inodes;
  `[_storage.py:ArrowRecordStore]` pickles only `(path, manifest, mmap)` and re-opens handles lazily per PID/fork; with
  `mmap=True` it keeps every visited record batch's zero-copy fields keyed by batch index (so shuffled reads skip IPC
  batch re-reads), cleared on fork reset and `release_handles`/`close`, while with `mmap=False` it caches only the
  current `records.arrow` batch's fields. `[_storage.py:ArrowRecordWriter.commit]` publishes a new target with a single
  `os.replace(staging, path)`; for an existing target with `reject_if_exists=False` (the default, also for
  `write_arrow_store`) it renames the live path to a `.<name>.old.<pid>.<hex8>` backup, runs
  `os.replace(staging, path)`, restores the backup on failure, and removes it after success, while
  `reject_if_exists=True` raises `StorageError("snapshot_exists")`. `verify_store` with `verify_sha256=True` checks full
  SHA-256 and requires every non-final `records.arrow` RecordBatch to match the first batch's row count; with
  `verify_sha256=False` (the `CachePolicy` open path) it checks manifest structure, byte sizes, Arrow magic/footer, and
  schemas, reconciling only the first and last RecordBatch row counts with `count`. Both modes require the
  manifest-derived Arrow schemas and exactly one `metadata.arrow` RecordBatch of `count` rows (0 rows when the manifest
  declares no metadata columns). `[_storage.py:ArrowRecordStore.iter_metadata_batches]` checks store state
  (`RuntimeError` when closed) and column names (`KeyError`) when called, not on the first `next()`, then yields
  zero-copy slices of at most `[_storage.py:_METADATA_SLICE_ROWS]` (65,536) `metadata.arrow` rows without opening
  `records.arrow`; `AdmittedInventory` forwards to it.
- **Auto-Gated Caching & Narrow Fingerprints**: `[cache.py:resolve_cache_cutpoint]` rejects cutpoints downstream of
  stochastic host or pre-frontend device ops unless `allow_stochastic_freeze=True`
  (`CacheError("stochastic_upstream")`); `[cache.py:compute_cache_fingerprint]` hashes only
  `(schema, source_digest, pre_filter_digest, upstream_stage_plan_json, upstream_backend_versions, cutpoint)` (adding
  `stochastic_freeze: (run_seed, epoch=0, view)` only when `froze_stochastic=True`) so changing downstream
  augmentations, batch size, or worker counts never invalidates a deterministic cache. The `"cutpoint"` key is added
  only when `cutpoint` is not `None`: `xylax.jax.loader` passes the resolved cutpoint and the acoustic
  spectrogram-corruption base cache passes `"spectrogram_eval_full"`.
- **Cache Cutpoint Resolution & Build Lifecycle**: with `cutpoint="auto"`, a stochastic `host_preprocess` under
  `allow_stochastic_freeze=True` freezes at `"host_preprocessed"` when supported, else at the plan's first supported
  cutpoint, and raises `CacheError("invalid_cutpoint")` when the plan declares none; a stochastic `host_augment` without
  a `"host_preprocessed"` cutpoint also raises `"invalid_cutpoint"`, else resolves to `"host_preprocessed"`. A
  deterministic host resolves to `"device_frontend"` when declared and no stochastic device op runs at or before the
  frontend boundary, else to `"host_ready"`, else to `"host_preprocessed"`, else raises `"invalid_cutpoint"`; a
  stochastic pre-frontend device op thus moves `"auto"` to a host cutpoint, and only an explicit `"device_frontend"`
  without `allow_stochastic_freeze=True` raises `"stochastic_upstream"` for it.
  `[cache.py:_detect_pre_frontend_stochastic_device_op]` scans `plan.device.ops` in order up to and including the first
  op tagged `cutpoint == "device_frontend"`, so every stochastic device op counts when no op carries that tag.
  `[cache.py:_materialize_cache_store]` is the shared double-checked writer lifecycle behind every `CachePolicy` build
  (`materialize_host_cache` and `xylax.jax.etl.materialize_device_cache`, which the acoustic spectrogram-corruption base
  cache also uses): it returns an existing store first when `[cache.py:open_cached_store]` accepts it, then raises
  `CacheError("invalid_path")` before building when the cache path's parent directory is missing instead of creating it.
  `open_cached_store` returns `None` for a missing artifact and raises `CacheError` `"corrupt"` for other storage
  errors, `"incompatible"` on a fingerprint mismatch, and `"quota_exceeded"` when the existing cache exceeds
  `max_examples` or `max_bytes`; `_materialize_cache_store` propagates these instead of rebuilding.
  `[cache.py:translate_cache_storage_error]` maps `StorageError` `concurrent_build` to `"concurrent_multihost_build"`
  (naming the shared path when `process_count > 1`, else the other lock holder), passes `quota_exceeded` and
  `invalid_path` through unchanged, and maps any other code to `"corrupt"`.
- **Inventory Admission, Replay & Sidecar Safety**: `[inventory.py:admit_inventory]` verifies every asset's 64-hex
  SHA-256 digest before `reader`/`adapter`/`validate`/`InventoryFilter`, enforces unique `record_id` and
  `metadata.example_id` equality, adds `metadata.example_id` as `ArraySpec((), "string")` when absent and rejects
  (`"invalid_schema"`) any other `example_id` spec, `metadata.*` schema leaves that are non-scalar or outside
  `_storage.SUPPORTED_METADATA_DTYPES`, and non-metadata `string` leaves, fails with `"snapshot_exists"` before reading
  any asset when `snapshot_dir` (or a symlink there) already exists, writes through
  `ArrowRecordWriter(reject_if_exists=True)`, commits `report.json` whose SHA-256 is stored as `manifest.fingerprint`,
  and re-verifies via `[inventory.py:open_inventory]`; `[replay.py:ReplayState]` rejects any schema but
  `xylax.replay.v1` (`"schema"`), requires exact equality across all fields except `next_batch`, and enforces monotonic
  `with_next_batch`; `[metadata.py:validate_sidecar_usage]` requires `metadata_mode == "numeric_only"` and forbids
  mutable `MetadataSidecar` when `process_count > 1`; `[metadata.py:MetadataSidecar._record_row]` and
  `[metadata.py:MetadataSidecar.from_inventory]` reject rows carrying reserved `RESERVED_METADATA_KEYS` (`row_id`,
  `row_fingerprint`, `view_id`, `view_fingerprint`).
- **Inventory Reopening & Replay Error Reasons**: `[inventory.py:InventoryLoadError]` issue codes are
  `invalid_declaration`, `invalid_splits`, `missing_source`, `missing_split`, `duplicate_id`, `invalid_schema`,
  `invalid_record`, `asset_read`, `digest_mismatch`, `reader_failed`, `adapter_failed`, `filter_failed`,
  `snapshot_exists`, `snapshot_io`, `snapshot_digest_mismatch`, and `invalid_snapshot`. `[inventory.py:open_inventory]`
  fails with `InventoryLoadError` `"invalid_snapshot"` on an empty manifest `fingerprint` and, with
  `verify_sha256=True`, with `"snapshot_digest_mismatch"` when the `report.json` SHA-256 differs from it; the
  `report.json` snapshot digests and the `metadata.arrow` `example_id` identities/order are checked whatever
  `verify_sha256` is. `[inventory.py:AdmittedInventory.__getstate__]` pickles
  `(path, report, manifest, schema.to_dict(), mmap)` and `__setstate__` rebuilds the schema via `BatchSchema.from_dict`,
  so spawned workers never pickle `MappingProxyType`. `[replay.py:ReplayState]` reports reason `"schema"` under status
  `"incompatible_replay"` for an unknown schema, `"state_format"` under `"incompatible_replay"` for a malformed
  `source_digest`/`config_digest`, `mixing_scope`, `data_shards`, malformed or empty `backend_versions`, field set, or
  JSON, and under `"invalid_replay_cursor"` for a malformed `run_seed`/`epoch`/`view`/`total_batches`/`next_batch` or an
  invalid batch position (`global_batch_size`, `drop_remainder`, `next_batch > total_batches`); `with_next_batch` raises
  `"batch_position"` under `"invalid_replay_cursor"` for an index that is not a non-negative int, is below `next_batch`,
  or exceeds `total_batches`, and `validate_compatible` raises `"state_mismatch"` under `"incompatible_replay"` naming
  the differing fields.
- **Shared Identity Hash & Sidecar Verification**: `[metadata.py:stable_int64_hash]` is the shared 63-bit hash behind
  `row_id`/`view_id`, sidecar example keys, the acoustic `MetadataEncoder` `source_id_hash`/`example_id` fields,
  `corruption_identity_hash`, the vision and acoustic corruption `identity_salt`, and the vision continuous-stack
  per-step salt. `[metadata.py:MetadataSidecar.record_batch]` runs in the main process from
  `[engine.py:HostBatchIterator.__next__]` and the `xylax.jax.loader` sidecar tracking handler. `from_inventory` reads
  `metadata.arrow` through `ArrowRecordStore` and, like `record_metadata`, keys each retained row with
  `[metadata.py:_sidecar_example_id]` plus `[metadata.py:_identity]` (the composite `(dataset, split, clip_id)` when
  present, else `example_id`). Immutable verification compares `identities[row_id]` and
  `view_records[(row_id, view_id)]` exactly but checks `records[row_id]` per supplied key.
- **Canonical JSON & Population Statistics**: `[executed_config.py:canonical_config_json]` and
  `[_storage.py:canonical_json_bytes]` emit UTF-8 sorted-key compact JSON with `allow_nan=False`; `canonical_json_bytes`
  (behind `[inventory.py:AdmittedInventory.source_digest]`) and `[metadata.py:MetadataSidecar._clean_view_key]` (behind
  `view_key`, returning `stable_int64_hash(encoded) or 1`) use `ensure_ascii=False` and emit byte-equivalent UTF-8,
  while `[metadata.py:MetadataSidecar.digest]` keeps the default `ensure_ascii=True` and escapes non-ASCII characters;
  `[specs.py:_SerializableConfig.to_dict]` serializes fields through `[specs.py:_serialize_config_value]`, which
  recurses into nested `_SerializableConfig` via their `to_dict`, other dataclass instances field by field, and
  mappings, tuples, and lists (not `dataclasses.asdict`), feeding `to_json`, `hash`, and
  `[specs.py:PipelineSpec.preset_hash]`, which hashes `"xylax.preset.v1:" + canonical_config_json(self.to_dict())` to a
  64-hex SHA-256 digest; `[stats.py:WelfordAccumulator]` always includes batch axis `0`, merges moments in `float64`,
  and returns `float32` population `mean`/`std`.

## Side Effects

- **In-Memory Registry & Lock Mutations**: `[registry.py:Registry.register]`, `[registry.py:Registry.register_alias]`,
  `[sources.py:register_source_loader]`, and `[metadata.py:_path_lock]` acquire module/instance `threading.Lock` locks
  and mutate process-global registration/lock tables.
- **Worker Process & Native Threadpool Mutation**: `[engine.py:build_host_iterator]` and
  `[engine.py:iter_canonical_records]` spawn Grain multiprocessing workers when `num_workers > 0`, allocate and unlink
  POSIX `/dev/shm` `SharedMemoryArray` buffers (on close, early abort, or finalization,
  `[engine.py:_finalize_raw_iterator]` works around Grain's `close()` leaving already-started shard iterators open: it
  takes `_prefetch_ds_iter._buffer` under `_prefetch_ds_iter._lock` and cancels its pending futures, shuts down
  `_prefetch_ds_iter._executor` with `cancel_futures=True`, closes completed shard iterators, `_iterators_in_use`,
  `_exhausted_iterators`, and their `_maybe_nonnative_parent` chains, drains each `_buffer` via `get_nowait()` while
  releasing leaves through `SharedMemoryArray.unlink_on_del()` / `close_and_unlink_shm()`, runs `gc.collect()` to free
  the last element a Grain prefetch thread still holds in an exception-traceback cycle, and flushes
  `SharedMemoryArray._del_thread_pool`, so no segment outlives `close()`), set
  `os.environ.setdefault("JAX_PLATFORMS", "cpu")` plus `jax_config.update("jax_platforms", "cpu")` via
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

- Run:
  `uv run pytest tests/test_core_labels_and_artifacts.py tests/test_import_firewall.py tests/test_grain_engine_resources.py tests/test_arrow_storage.py`
- Run: `uv run pytest tests/test_inventory.py tests/test_cache_execution.py tests/test_replay.py`
- Run: `uv run pytest tests/test_cross_modal_parity.py`
