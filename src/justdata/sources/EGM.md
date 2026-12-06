# `justdata.sources`

## Overview

Modality-neutral, JAX-, SciPy-, TensorFlow-, and PyTorch-free `RecordSource` builders for local folders, CSV/TSV/JSONL
manifests, in-memory records/columns/`pyarrow.Table`s, sharded Arrow IPC files, Hugging Face `datasets.Dataset`s, and
prepared TFDS ArrayRecord splits, plus the `wrap(...)` escape hatch and `project(...)` payload projection. Sources emit
undecoded payloads (paths, raw media bytes) and a `"metadata"` dict; modality `HostStage.preprocess` decoders own media
decoding.

## Interface

- `[__init__.py:__all__]` — PEP 562 lazy facade (`justdata._lazy.bind_lazy_exports`); importing `justdata.sources` loads
  only `uris.py` (to register catalog loaders) and no `pyarrow`, `datasets`, or `tensorflow_datasets`. Also exposed
  lazily as `justdata.sources`.
- `[tabular.py:from_folder]`, `[tabular.py:from_manifest]`, `[tabular.py:from_records]`, `[tabular.py:from_columns]`,
  `[tabular.py:from_arrow_table]` — Build `[tabular.py:TabularRecordSource]` over an immutable in-memory `pa.Table`
  (`O(log num_batches)` row lookup; numeric/bool list cells extracted as zero-copy NumPy arrays, struct cells field by
  field, so nested numeric lists keep their dtypes). Zero-column inputs and duplicate column names raise `ValueError`.
  - `from_folder` emits `path` (+ `label` for `<class>/<file>` trees), `example_id` = POSIX path relative to `root`, and
    `filename`/`class_name`/`class_index` metadata; class vocabularies come from `classes`, sibling split directories
    when `split` is set, or sorted class directories (`classes` on a tree resolving to `"unlabeled"` raises).
  - `from_manifest` reads CSV/TSV (`.tab`) via `pyarrow.csv` with pinned string ID/path/split columns (a leading UTF-8
    BOM never hides a pinned header) and JSONL via streaming `json.loads` with a deterministic type-promotion lattice;
    path columns (explicit or inferred from `path`/`image`/`mask`/`panoptic_mask`/`audio`) resolve against `base_dir`
    (default: the manifest's directory); nested-object cells are rejected, and a `split` no row carries raises
    `ValueError` listing the available splits.
- `[arrow.py:from_arrow]`, `[arrow.py:ArrowIPCRecordSource]` — Uncompressed Arrow IPC file shards (path, sorted glob, or
  sequence) indexed once at construction; records read through a per-process LRU handle pool (`max_open_shards`,
  `pa.memory_map` or `OSFile` with `mmap=False`) and an LRU record-batch cache holding up to
  `[arrow.py:_MMAP_CACHED_BATCHES]` zero-copy memory-mapped batches but at most one heap-backed batch (`OSFile` reads,
  or decompressed/realigned buffers; `[arrow.py:_owns_heap]`); cached batches are dropped with their shard's handle, on
  fork, and by `release_handles()` / `close()` (final, surviving pickle and copy). Cross-shard schemas compare names and
  types with nullability and field metadata ignored at every nesting depth.
- `[wrapping.py:wrap]`, `[wrapping.py:WrappedRecordSource]` — Adapt any `__len__`/`__getitem__` object via `keys`, a
  picklable `adapter`, or mapping items; `metadata_fn(idx)` supplies payload-free metadata; duck-typed CPU tensors
  become NumPy arrays.
- `[mapping.py:project]`, `[mapping.py:SchemaProjection]`, `[mapping.py:ProjectedRecordSource]` — Rename/fan-out
  (`columns={target: source}`), `drop_unmapped`, and `class_to_index` string-label mapping to `int64`; every builder's
  `columns`/`class_to_index`/`drop_unmapped` kwargs route through `[mapping.py:maybe_project]`. Each projecting builder
  has two `@overload`s: without projection kwargs (`drop_unmapped: [mapping.py:KeepUnmapped]`) it is typed as its leaf,
  otherwise as `Leaf | ProjectedRecordSource`.
- `[hf.py:from_hf]`, `[hf.py:HFRecordSource]` — Map-style `datasets.Dataset` (or repository name + `split` loaded into
  `<data_dir>/hf`) with every decodable feature recursively cast to `decode=False`; metadata reads Arrow through the
  active `_indices` mapping.
- `[tfds.py:from_tfds]`, `[tfds.py:TFDSRecordSource]` — Prepared TFDS ArrayRecord split by name (under `data_dir`) or
  builder directory (the `tfds:` loader resolves names only, via `[tfds.py:_open_tfds_leaf]`, so a same-named working
  directory folder never shadows `<data_dir>/tfds`); `SkipDecoding` for `Image`; `Audio` follows its public
  `lazy_decode` flag: kept files become `{"bytes", "fallback_sample_rate"}` and PCM decoded at preparation becomes
  `{"array", "sampling_rate"}`. Records are read by `[tfds.py:_ExampleReader]` (`array_record` +
  `deserialize_example_np`) over `[tfds.py:_stand_in_features_json]`, whose `Audio` nodes are the plain tensors they are
  stored as, so reads need no TensorFlow and never reopen the builder.
- `[uris.py:register_builtin_uri_loaders]` — Registers `hf:` (`?config=`, `?revision=`; other options fail with
  `from_hf(..., columns=...)` guidance) and `tfds:` loaders with `exist_ok=True`; called on import of
  `justdata.sources`, `justdata.vision`, `justdata.acoustic`, and `justdata.jax.loader` (registration imports no
  backend).
- `[_types.py]` — Shared `FolderLayout`/`FolderExtensions`/`ManifestFormat` aliases, `DEFAULT_MEDIA_EXTENSIONS`,
  `PathGuard`, digest `schema_entries`, and leaf `metadata_columns` resolution.

## Invariants

- **Import Firewall**: Modules import only `justdata.core` (never `justdata.jax`, modality packages, `jax`, `scipy`,
  `grain`, `torch`, or `tensorflow`); `datasets` is imported lazily inside `hf.py` builders and `tensorflow_datasets`
  lazily inside `tfds.py` (`tests/test_import_firewall.py`).
- **TensorFlow Containment**: TFDS imports TensorFlow (`[tfds-audio]`, CPU-only `tensorflow-cpu` on x86_64 Linux) only
  while restoring `Audio` features in the process that calls `from_tfds`; a missing TensorFlow raises `ImportError`
  naming the extra. `[tfds.py:_hide_accelerators_from_tensorflow]` runs first in `TFDSRecordSource.__init__`, before any
  check that can raise, and hides GPUs/TPUs via `sys.modules` (warning when TensorFlow was initialized earlier).
  `[tfds.py:_import_tfds]` also requires an importable `array_record` (`ImportError` naming `[tfds]`), so a missing
  install fails at construction rather than on the first read. No TensorFlow op runs and Grain workers never import it;
  the stand-in features must serialize exactly like the dataset's (`RuntimeError` otherwise), and datasets without an
  `array_record` format raise `ValueError`.
- **Metadata Contract**: Every record carries `metadata` with `dataset`, `split`, and `example_id` (tabular, Arrow, and
  HF leaves use a non-null `example_id` column when present, else the record index, and `[_types.py:example_id_column]`
  stringifies streamed cells exactly as per-row `str(cell.as_py())` does, so float, bool, and binary ids agree on both
  paths); Arrow shards add `path` and media-bearing HF datasets add `filename`. `metadata_columns=None` auto-includes
  primitive scalar columns (skipping `RESERVED_METADATA_KEYS` with one warning each); explicit lists/mappings may rename
  reserved columns and opt in binary IDs (`<= 256 B`, UTF-8). Columnar leaves implement `ColumnarMetadataSource` and
  expose identity keys in `metadata_column_paths()` so `MetadataFilter` and `groupby_metadata` scan Arrow batches
  without reading payloads (HF `iter_metadata_batches` keeps its `example_id`/`filename` helper columns apart from user
  targets, so any non-reserved target name is safe). A `"metadata"` payload column is rejected.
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
  table cells in 4,096-row batches. `describe_source()` hooks read provenance through `get_source_provenance`, so the
  loader's per-setup memo covers them.
- **Worker Safety**: Sources pickle without open handles; Arrow and TFDS leaves reopen lazily per PID. Arrow IPC
  streams, v2 inventory/cache stores (redirected to `open_inventory`/`CachePolicy`), and v1 artifacts
  (`StorageError("unsupported_v1_format")`) are rejected; `mmap=False` with `drop_unmapped=True` reads only mapped
  payload and metadata columns. Arrow read and metadata-decode failures, from `__getitem__`, `get_record_metadata`, or
  streamed `iter_metadata_batches`, raise `RuntimeError` naming the shard path, shard index, and local row (the failing
  row for decode errors).
- **Undecoded Media**: HF media features are always `decode=False` (zero `torchcodec`); custom-formatted, transform-
  wrapped, column-subsetted, streaming, and `DatasetDict` inputs are rejected. TFDS `int64` PCM is range-checked into
  `int16`; other non-native PCM dtypes raise `ValueError`; kept (`lazy_decode=True`) audio that does not read as bytes
  raises `TypeError`.

## Side Effects

- `from_hf("<repo>", split=...)` downloads into `source_cache_dir(data_dir, "hf")`; `from_tfds` reads prepared splits
  only (no downloads or preparation).
- `ArrowIPCRecordSource` and `TFDSRecordSource` hold OS handles after record reads until `release_handles()` (called by
  `justdata.core.protocols.release_source_handles`, `MetadataFilter.select_indices`, and `groupby_metadata`).
- `register_builtin_uri_loaders()` mutates the process-global `justdata.core.sources` loader registry.

## Verification

- Run:
  `uv run pytest tests/sources/test_tabular_sources.py tests/sources/test_arrow_sources.py tests/sources/test_wrap_and_provenance.py tests/sources/test_hf_source.py tests/sources/test_tfds_source.py tests/test_import_firewall.py`
- Optional backends with realistic offline fixtures (CI `sources-optional`; missing backends fail instead of skipping):
  `JUSTDATA_REQUIRE_OPTIONAL_SOURCES=1 uv run --locked --extra vision --extra acoustic --extra hf --extra tfds pytest tests/sources/test_hf_source.py tests/sources/test_tfds_source.py tests/sources/test_realistic_datasets.py`
- TFDS `Audio` datasets (TensorFlow; CI `sources-tfds-audio`):
  `JUSTDATA_REQUIRE_OPTIONAL_SOURCES=1 uv run --locked --extra vision --extra acoustic --extra tfds-audio pytest -o addopts= -m tfds_audio tests/sources/test_tfds_source.py tests/sources/test_realistic_datasets.py`
- Live upstream smoke tests (network; CI `live-sources`, manual/weekly, non-gating):
  `uv run --locked --extra vision --extra acoustic --extra hf pytest -o addopts= -m live_sources` (`tests/conftest.py`
  sets a temporary `HF_HOME` before collection, because `huggingface_hub` reads it once at import)
- User guide: `docs/sources.md`.
