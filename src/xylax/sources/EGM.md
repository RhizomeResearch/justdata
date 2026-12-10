# `xylax.sources`

## Overview

Modality-neutral, JAX-, SciPy-, TensorFlow-, and PyTorch-free `RecordSource` builders for local folders, CSV/TSV/JSONL
manifests, in-memory records/columns/`pyarrow.Table`s, sharded Arrow IPC files, Hugging Face `datasets.Dataset`s, and
prepared TFDS ArrayRecord splits, plus the `wrap(...)` escape hatch and `project(...)` payload projection. Sources emit
undecoded payloads (paths, raw media bytes) and a `"metadata"` dict; modality `HostStage.preprocess` decoders own media
decoding.

## Interface

- `[__init__.py:__all__]` — PEP 562 lazy facade (`xylax._lazy.bind_lazy_exports`); importing `xylax.sources` loads only
  `uris.py` (to register catalog loaders) and no `pyarrow`, `datasets`, or `tensorflow_datasets`. Also exposed lazily as
  `xylax.sources`.
- `[tabular.py:from_folder]`, `[tabular.py:from_manifest]`, `[tabular.py:from_records]`, `[tabular.py:from_columns]`,
  `[tabular.py:from_arrow_table]`, `[tabular.py:LazyJsonlRecordSource]` — Build `[tabular.py:TabularRecordSource]`
  (`kind`: `[tabular.py:TabularSourceKind]`) over an immutable in-memory `pa.Table` or sibling
  `[tabular.py:LazyJsonlRecordSource]` over a byte-offset-indexed JSONL file (`in_memory: JsonlStorageMode = "auto"`,
  activating lazy mode at `>= 16 MiB` for JSONL and rejecting `in_memory=False` on CSV/TSV). Both share one
  `_JsonlSchemaTracker` + bounded `MAX_JSONL_LINE_BYTES` (`16 MiB`) + inline `manifest_sha256` single-pass reader and
  `_compute_tabular_provenance` helper, guaranteeing bit-identical `source_digest()`, `describe_source()`, and
  `__getitem__` values across `in_memory=True/False` while `LazyJsonlRecordSource` keeps only metadata/path columns in
  memory (`_meta`) and reads payload lines on demand via thread-safe `os.pread` (per-PID fd lifecycle matching
  `ArrowIPCRecordSource`, on-demand non-caching `.table`). Zero-column inputs and duplicate column names raise
  `ValueError`.
  - `from_folder` emits `path` (+ `label` for `<class>/<file>` trees), `example_id` = POSIX path relative to `root`, and
    `filename`/`class_name`/`class_index` metadata; class vocabularies come from `classes`, sibling split directories
    when `split` is set, or sorted class directories (`classes` on a tree resolving to `"unlabeled"` raises).
  - `from_manifest` reads CSV/TSV (`.tab`) via `pyarrow.csv` with pinned string ID/path/split columns (a leading UTF-8
    BOM never hides a pinned header) and JSONL via streaming `json.loads` with a deterministic type-promotion lattice;
    path columns (explicit or inferred from `path`/`image`/`mask`/`panoptic_mask`/`audio`) resolve against `base_dir`
    (default: the manifest's directory); nested-object cells are rejected, a JSONL list cell in non-label pinned string
    columns raises `ValueError`, while `label_column` under `class_to_index` allows `list<string>` (promoting all-empty
    `[]` splits to `list<string>` and rejecting non-string lists with `TypeError`), and a `split` no row carries raises
    `ValueError` listing the available splits.
- `[arrow.py:from_arrow]`, `[arrow.py:ArrowIPCRecordSource]` — Uncompressed Arrow IPC file shards (path, sorted glob, or
  sequence) indexed once at construction (`[arrow.py:_index_shard]` counts per-batch rows: zero-copy through a memory
  map with `mmap=True`, otherwise reading only the cheapest primitive or string column picked by
  `[arrow.py:_smallest_scalar_field]` when one exists; an unreadable file raises `ValueError`); records read through a
  per-process LRU handle pool (`max_open_shards`, `pa.memory_map` or `OSFile` with `mmap=False`) and an LRU record-batch
  cache (kept as column-name maps) holding up to `[arrow.py:_MMAP_CACHED_BATCHES]` zero-copy memory-mapped batches but
  at most one heap-backed batch (`OSFile` reads, or decompressed/realigned buffers; `[arrow.py:_owns_heap]`); cached
  batches are dropped with their shard's handle, on fork, and by `release_handles()` / `close()` (final, surviving
  pickle and copy). Cross-shard schemas compare names and types with nullability and field metadata ignored at every
  nesting depth. Repeated shards are detected by file identity (device and inode, so `..` and symlink spellings count),
  and a pruned leaf (`mmap=False`, `drop_unmapped=True`) reports only its read columns from `record_keys()`.
- `[wrapping.py:wrap]`, `[wrapping.py:WrappedRecordSource]` — Adapt any `__len__`/`__getitem__` object via `keys`, a
  picklable `adapter`, or mapping items; `metadata_fn(idx)` supplies payload-free metadata, applied after a wrapped
  `RecordSource`'s and an item's own `"metadata"`, so samples and filters see the same overrides; duck-typed CPU tensors
  become NumPy arrays, while tensors on a non-CPU device or with `requires_grad=True` raise `ValueError`.
- `[mapping.py:project]`, `[mapping.py:SchemaProjection]`, `[mapping.py:ProjectedRecordSource]` — Rename/fan-out
  (`columns={target: source}`), `drop_unmapped`, and `class_to_index` string-label mapping of the
  `[mapping.py:LABEL_KEY]` (`"label"`) field to `int64`; every builder's `columns`/`class_to_index`/`drop_unmapped`
  kwargs route through `[mapping.py:maybe_project]`. `SchemaProjection.__post_init__` (`[mapping.py:_validate_columns]`,
  `[mapping.py:_validate_class_to_index]`) raises `TypeError` for a non-mapping or non-string `columns` entry, a
  non-mapping `class_to_index`, non-string class names, non-`int` (or `bool`) indices, and a non-`bool` `drop_unmapped`,
  and `ValueError` for empty names, a `columns` entry naming `"metadata"`, an empty `class_to_index`, and negative
  indices. `[mapping.py:ProjectedRecordSource.record_keys]` returns `projection.output_keys(child_keys)`, so a chained
  `project(project(src, p1), p2)` validates `p2` against `p1`'s output keys without fusing the projections. Each
  projecting builder has two `@overload`s: without projection kwargs (`drop_unmapped: [mapping.py:KeepUnmapped]`) it is
  typed as its leaf, otherwise as `Leaf | ProjectedRecordSource`.
- `[hf.py:from_hf]`, `[hf.py:HFRecordSource]` — Map-style `datasets.Dataset` (or repository name + `split` loaded into
  `<data_dir>/hf`) with every decodable feature recursively cast to `decode=False`; metadata reads Arrow through the
  active `_indices` mapping; per-record reads use per-process cached `_indices`/`example_id`/media-`path`/metadata
  `ChunkedArray`s (built on first read, dropped on pickle; valid because `datasets` transforms return new `Dataset`s
  rather than mutating a wrapped dataset's table or indices). `metadata["filename"]` is the basename of the `path` field
  of the first media feature column (an `Image`/`Audio`-style feature stored as an Arrow struct with a `path` field);
  datasets without one emit no `filename`. With an open `datasets.Dataset`, `config_name`/`revision`/`data_dir` raise
  `ValueError`; `split` defaults to `ds.split` (else `""`) and `dataset_name` to `ds.info.dataset_name`, then
  `builder_name`, then `"hf"`.
- `[tfds.py:from_tfds]`, `[tfds.py:TFDSRecordSource]` — Prepared TFDS ArrayRecord split by name (under `data_dir`) or
  builder directory (the `tfds:` loader resolves names only, via `[tfds.py:_open_tfds_leaf]`, so a same-named working
  directory folder never shadows `<data_dir>/tfds`); `SkipDecoding` for `Image`; `Audio` follows its public
  `lazy_decode` flag: kept files become `{"bytes", "fallback_sample_rate"}` and PCM decoded at preparation becomes
  `{"array", "sampling_rate"}`. Records are read by `[tfds.py:_ExampleReader]` (`array_record`'s `ArrayRecordDataSource`
  \+ `deserialize_example_np`) over `[tfds.py:_stand_in_features_json]`, which rewrites `features.to_json()` so each
  `Audio` node is the `Tensor` it is stored as (a scalar string, the original file, when `lazy_decode=True`, otherwise
  the PCM tensor's shape, dtype, and encoding), so reads need no TensorFlow and never reopen the builder.
- `[uris.py:register_builtin_uri_loaders]` — Registers `[uris.py:HF_PREFIX]` (`hf:`; `?config=`, `?revision=`; other
  options fail with `from_hf(..., columns=...)` guidance) and `[uris.py:TFDS_PREFIX]` (`tfds:`) loaders with
  `exist_ok=True`; called on import of `xylax.sources` (and so of any module importing `xylax.sources.uris`, including
  `xylax.jax.loader`), on import of `xylax.vision`, `xylax.acoustic`, `xylax.text`, and `xylax.multimodal` (their
  `datasets.py`), and by `xylax.jax.loader._resolve_sources` before each source resolution (registration imports no
  backend).
- `[_types.py]` — Shared `FolderLayout`/`FolderExtensions`/`ManifestFormat`/`JsonlStorageMode` aliases, shared split
  literals (`TrainValSplit`, `TrainTestSplit`, `TrainValTestSplit`), `CANONICAL_TEXT_PAYLOAD_KEYS`,
  `excluded_text_columns`, `parse_metadata_columns_spec`, `DEFAULT_MEDIA_EXTENSIONS`, `IDENTITY_METADATA_KEYS`,
  `MAX_METADATA_BINARY_BYTES`, `METADATA_KEY`, `PathGuard` (and `_is_within`), argument validators (`validate_literal`,
  `require_str`, `require_bool`, `validate_fingerprint`, `validate_split_name`), folder-scan helpers (`is_hidden_name`,
  `normalize_extensions`), digest `schema_entries`, leaf `metadata_columns` resolution (`resolve_metadata_columns`,
  default-excluding `CANONICAL_TEXT_PAYLOAD_KEYS` plus `excluded_text_columns(columns)` across all six columnar leaf
  builders when `metadata_columns=None`), binary-ID decoding (`decode_metadata_binary`, `metadata_batch_column`), Arrow
  cell extraction (`arrow_cell_value`, `cell_reader`), `metadata_cell_value`, `constant_string_column`, and
  `example_id_value`.

## Invariants

- **Import Firewall**: Within `xylax`, modules import only `xylax.core` (including private `xylax.core._storage` helpers
  and constants in `tabular.py` and `arrow.py`) and the `xylax._lazy` facade helper in `__init__.py` (never `xylax.jax`,
  modality packages, `jax`, `scipy`, `grain`, `torch`, or `tensorflow`); `datasets` is imported lazily inside `hf.py`
  builders and `tensorflow_datasets` lazily inside `tfds.py` (`tests/test_import_firewall.py`).
- **TensorFlow Containment**: TFDS imports TensorFlow (`[tfds-audio]`, CPU-only `tensorflow-cpu` on x86_64 Linux) only
  while restoring `Audio` features in the process that calls `from_tfds`; a missing TensorFlow raises `ImportError`
  naming the extra. `[tfds.py:_hide_accelerators_from_tensorflow]` runs first in `TFDSRecordSource.__init__`, before any
  check that can raise, and calls `tf.config.set_visible_devices([], "GPU")` and `(..., "TPU")` on
  `sys.modules["tensorflow"]`, logging one warning listing the device types an already-initialized TensorFlow kept
  visible. `[tfds.py:_open_tfds_leaf]` also calls it when opening the builder fails, so accelerators are hidden even
  when `TFDSRecordSource` never runs. `[tfds.py:_import_tfds]` also requires an importable `array_record` (`ImportError`
  naming `[tfds]`), so a missing install fails at construction rather than on the first read. No TensorFlow op runs and
  Grain workers never import it; the stand-in features must serialize exactly like the dataset's (`RuntimeError`
  otherwise), and datasets without an `array_record` format raise `ValueError`.
- **Metadata Contract**: Every record carries `metadata` with `dataset`, `split`, and `example_id` (tabular, Arrow, and
  HF leaves use a non-null `example_id` column when present, else the record index, and `[_types.py:example_id_column]`
  stringifies streamed cells exactly as per-row `str(cell.as_py())` does, so float, bool, and binary ids agree on both
  paths); Arrow shards add `path` and media-bearing HF datasets add `filename`. `metadata_columns=None` auto-includes
  primitive scalar columns for tabular, Arrow, and HF leaves while excluding `CANONICAL_TEXT_PAYLOAD_KEYS` (`"text"`,
  `"text_pair"`) and any source column mapped to them via `columns=` (plus skipping `RESERVED_METADATA_KEYS` with one
  warning each); explicit `metadata_columns=[...]` overrides can still opt text columns back in. TFDS metadata is
  identity-only unless features are opted in, each opted-in feature costing a record read in `get_record_metadata`;
  explicit lists/mappings may rename reserved columns and opt in binary IDs (`<= 256 B`, UTF-8). Columnar leaves
  implement `ColumnarMetadataSource` and expose identity keys in `metadata_column_paths()` so `MetadataFilter` and
  `groupby_metadata` scan Arrow batches without reading payloads (HF `iter_metadata_batches` keeps its
  `example_id`/`filename` helper columns apart from user targets, so any non-reserved target name is safe). A
  `"metadata"` payload column is rejected.
- **Path Safety**: Folder scans skip dotfiles and reject symlinks unless `allow_symlinks=True` (then confined to
  `root`). `PathGuard` rejects symlinked leaves unconditionally (and symlinked directories below `base_dir`) unless
  `allow_symlinks=True`, and paths escaping a set `base_dir` unless `allow_external_paths=True`.
- **Provenance**: Folder, manifest, records/columns, Arrow IPC, HF (with `_fingerprint`), and TFDS leaves are
  `"verified"`; `from_arrow_table` is `"unverified"` without a non-empty `fingerprint` (`"user_fingerprint"` with one).
  `wrap` is `"user_fingerprint"` with `fingerprint`, otherwise inherits a wrapped `RecordSource`'s mode unless an
  `adapter`/`metadata_fn` makes it `"unverified"`; projections inherit their child's mode. Digests exclude host-local
  roots (relative keys, manifest bytes plus `base_dir` relative to the manifest, Arrow footers; records/columns hash
  path cells relative to `base_dir`, else the working directory at construction; TFDS omits `data_dir`). Every leaf,
  TFDS included, hashes `dataset_name`, which each record's `metadata["dataset"]` carries; structural digests are
  memoized and `stat_assets=True` re-stats files on every call, keying entries relative to the absolute
  `root`/`base_dir` (records/columns without `base_dir`, and paths outside it, keep host-absolute keys). Both stream
  table cells in 4,096-row batches. HF, `wrap`, and projection `describe_source()` hooks read provenance through
  `get_source_provenance`, so the loader's per-setup memo covers them; tabular, Arrow IPC, and TFDS leaves report their
  digest-free mode directly (tabular from its `kind`/`fingerprint`, Arrow and TFDS always `"verified"`).
  `HFRecordSource.backend_versions()` reports `datasets` and `TFDSRecordSource.backend_versions()` reports
  `tensorflow-datasets` and `array-record`; core `collect_source_backend_versions` merges them into replay and cache
  lineage.
- **Worker Safety**: Sources pickle without open handles; Arrow, lazy JSONL, and TFDS leaves reopen lazily per PID.
  Arrow IPC streams and inventory/cache stores (redirected to `open_inventory`/`CachePolicy`) are rejected:
  `[arrow.py:_reject_store_path]` raises `ValueError` when `manifest.json` in the path (or in the parent of a
  `records.arrow`/`metadata.arrow` path) has a `"schema"` in core's `VALID_SCHEMAS`. `mmap=False` with
  `drop_unmapped=True` reads only mapped payload and metadata columns. Arrow read and metadata-decode failures, from
  `__getitem__`, `get_record_metadata`, or streamed `iter_metadata_batches`, raise `RuntimeError`
  (`[arrow.py:ArrowIPCRecordSource._read_error]`) naming the shard path, shard index, and local row: the failing row for
  decode errors (`[arrow.py:_first_undecodable_row]`), and the first row of the shard or batch being read when
  `[arrow.py:ArrowIPCRecordSource._shard_metadata_batches]` fails to open a shard or read a batch.
- **Undecoded Media**: HF media features are always `decode=False` (zero `torchcodec`); custom-formatted, transform-
  wrapped, column-subsetted, streaming, and `DatasetDict` inputs are rejected. TFDS `int64` PCM is range-checked into
  `int16`; other non-native PCM dtypes raise `ValueError`; kept (`lazy_decode=True`) audio that does not read as bytes
  raises `TypeError`.

## Side Effects

- `from_hf("<repo>", split=...)` downloads into `source_cache_dir(data_dir, "hf")`; `from_tfds` reads prepared splits
  only (no downloads or preparation).
- `ArrowIPCRecordSource`, `LazyJsonlRecordSource`, and `TFDSRecordSource` hold OS handles after record reads until
  `release_handles()` (called by `xylax.core.protocols.release_source_handles`, `MetadataFilter.select_indices`, and
  `groupby_metadata`).
- `register_builtin_uri_loaders()` mutates the process-global `xylax.core.sources` loader registry.

## Verification

- Run:
  `uv run pytest tests/sources/test_tabular_sources.py tests/sources/test_arrow_sources.py tests/sources/test_wrap_and_provenance.py tests/sources/test_projection_and_preflight.py tests/sources/test_host_decode_handoff.py tests/sources/test_hf_source.py tests/sources/test_tfds_source.py tests/test_import_firewall.py`
- Optional backends with realistic offline fixtures (CI `sources-optional`; missing backends fail instead of skipping;
  `tests/sources/test_realistic_datasets.py` models CIFAR-10 over Arrow, Parquet, HF, TFDS, and `wrap` routes, ImageNet,
  COCO panoptic, LaRS, ESC-50, Speech Commands, and AudioSet; `build:distribution` needs `sources-optional` and
  `sources-tfds-audio`):
  `XYLAX_REQUIRE_OPTIONAL_SOURCES=1 uv run --locked --extra vision --extra acoustic --extra text --extra hf --extra tfds pytest tests/sources/test_hf_source.py tests/sources/test_tfds_source.py tests/sources/test_realistic_datasets.py tests/text/ tests/multimodal/`
- TFDS `Audio` datasets (TensorFlow; CI `sources-tfds-audio`):
  `XYLAX_REQUIRE_OPTIONAL_SOURCES=1 uv run --locked --extra vision --extra acoustic --extra tfds-audio pytest -o addopts= -m tfds_audio tests/sources/test_tfds_source.py tests/sources/test_realistic_datasets.py`
- Live upstream smoke tests (network; CI `live-sources`, on a pipeline schedule configured outside the repository or
  manually, `allow_failure: true`):
  `uv run --locked --extra vision --extra acoustic --extra hf pytest -o addopts= -m live_sources` (`tests/conftest.py`
  sets a temporary `HF_HOME` before collection, because `huggingface_hub` reads it once at import;
  `tests/sources/test_live_sources.py` bounds each test with a 120 s `SIGALRM` plus socket default timeout, asserts
  temporary-cache plus Hub-cache growth stays `<= 384 MiB` (Hub snapshot symlinks not counted twice; CIFAR-10 uses ~268
  MiB), fails if the Hub cache resolves outside the test `HF_HOME`, runs the Zenodo smoke only when
  `XYLAX_LIVE_ZENODO_URI` is set, with split `XYLAX_LIVE_ZENODO_SPLIT`, default `val`, and runs the SHIFT smoke, which
  downloads only the val/front `det_2d.json` (~51 MB) with `images=False`, checks its SHA-256 against the Hub, and
  indexes it, when `huggingface_hub` is importable)
- User guide: `docs/sources.md`.
