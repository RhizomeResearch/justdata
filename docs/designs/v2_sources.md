# Unified Random-Access Data Sources (`justdata.sources`) for v2.0.0

- **Author:** clementpoiret
- **Status:** Proposed
- **Date:** 2026-12-03

______________________________________________________________________

## Overview

`justdata` v2.0.0 splits data loading into a JAX-free Grain host stage and a pure-JAX device stage, built on
deterministic global Feistel shuffling, committed-batch `ReplayState` v2, pre-index `MetadataFilter`, `MetadataSidecar`
(main-process JSONL metadata/view tracking), and stage-typed Arrow IPC v2 caching (`CachePolicy` v2). Currently, the
source layer in front of that engine is split across modality-specific modules (`justdata.vision.host.sources` and
`justdata.acoustic.host.sources`), lacks standard local dataset layouts, and forces users with custom Python, Grain, or
PyTorch datasets to write repetitive `RecordSource` boilerplate.

This design introduces a strictly random-access, modality-neutral `justdata.sources` package layered directly above
`justdata.core` before tagging v2.0.0. It separates storage reading from payload projection and `HostStage.preprocess`
media decoding, keeps default runtime dependencies unchanged (`pyarrow>=18.0.0`), removes fragmented pre-2.0 source
prefixes (`hf_audio:`, `local_audio:`) without compatibility shims, and preserves every import-firewall,
worker-isolation, decode-safety, and split-leakage invariant.

## The Problem

Users adopting `justdata` v2.0.0 for custom or third-party datasets hit six recurring failures in the current source
layer:

1. **Missing and rigid local ingestion:** Vision has no folder or manifest loader (ImageFolder scanning exists only
   inside the Zenodo downloader, and dense helpers rely on manual `FilePairRecordSource` path lists). Acoustic
   `local_audio:` accepts only 7-column manifests (`path`, `label`, `split`, `clip_id`, `source_id`, `start_time`,
   `end_time`) and has no audio-folder loader.
1. **Boilerplate and worker traps for external datasets:** `justdata.load()` rejects any object missing any of the four
   `RecordSource` methods and interprets bare Python `Sequence` objects as `ConcatRecordSource` lists—blocking direct
   use of Python lists, Grain `RandomAccessDataSource`s (`ArrayRecordDataSource`, `bagz.Reader`), or PyTorch map-style
   `Dataset`s. Manually wrapping a PyTorch dataset into default spawned workers (`num_workers=4`) imports `torch` per
   worker, spawns unclamped ATen threadpools, and risks GPU CUDA context allocation; passing pre-normalized `float32`
   tensors into vision RGB normalization silently clips negative values to `0`.
1. **Modality-coupled duplication and decoding gaps:** Hugging Face loading is duplicated across `hf:` and `hf_audio:`,
   and `tfds:` exists only for vision, even though both modalities already decode paths/bytes in `HostStage.preprocess`.
   Decoupling storage from decoding exposes four preprocess gaps: `VisionSegmentationSpec` and `VisionPanopticSpec` omit
   mask decoding; `load_dense_from_files(..., seeds=...)` omits `DecodeVisionImage` before validation;
   `PreprocessWaveformTransform` neither seeks/slices `[start_time, end_time]` windows nor strips top-level `"path"`;
   and TFDS bypasses `justdata` decode guards while hiding audio sample rates and integer PCM scaling in dataset
   metadata.
1. **Scaling and cloud-mount bottlenecks:** Local sources store metadata as `tuple[dict[str, Any], ...]`, multiplying
   per-record Python heap across workers. `MetadataFilter` accelerates only `ArrowRecordStore` and `AdmittedInventory`,
   falling back to `O(N)` Python loops elsewhere. `source_digest()` calls `Path.stat()` on every file while serializing
   an `N`-entry JSON list—causing `O(N)` remote RPCs on mounted buckets and breaking cross-host cache/replay reuse when
   mount paths or `mtime_ns` differ.
1. **Provenance and API friction:** `justdata.load()` requires `split` as a second positional argument and silently
   ignores non-`None` `split` with `RecordSource`s. It evaluates `source_digest()` twice per `load()` (and 19× across
   `create_minic_datasets`), records only `type(source).__name__` in `ExecutedConfig`, and fails late inside workers on
   column mismatches.
1. **Incomplete optional-extra CI coverage:** PR CI tests only the default Nix environment, `[tfds]` pins an older
   `array-record` version without Python 3.13 wheels, and fresh-venv isolation probes omit `[tfds]`.

## Goals

- **Modality-neutral lazy package:** Expose `justdata.sources` via PEP 562 lazy loading in a strict acyclic DAG
  (`justdata.core <- justdata.sources <- justdata.jax / modalities`) with zero new default runtime dependencies.
- **Consolidated local and Arrow IPC loading:** Provide one PyArrow-table source (`from_folder`, `from_manifest`,
  `from_records`, `from_columns`, `from_arrow_table`) and one sharded uncompressed `mmap` Arrow IPC source
  (`from_arrow`).
- **Streaming decode-free metadata:** Support column-pruned vectorized `MetadataFilter` and `groupby_metadata` across
  Arrow-backed sources in `O(1)` open file descriptors (FDs) and `O(batch)` RAM with consistent `"example_id"` identity.
- **Framework-agnostic wrapping with zero-`torch` worker isolation:** Provide `wrap(...)` for Python sequences, Grain
  sources, and PyTorch map-style datasets with monotonic provenance propagation and unconditional zero-`torch` spawned
  workers.
- **Centralized host decoding and boundary input selection:** Close vision mask/panoptic and acoustic windowed-seek
  decoding gaps in `HostStage.preprocess` and strip unconsumed top-level inputs without changing any pinned
  `preset_hash()` digest.
- **Unified Hugging Face and generalized TFDS catalogs:** Replace `hf:` + `hf_audio:` with one `from_hf` / `hf:` backend
  and generalize `from_tfds` / `tfds:` as the sole lazy `tensorflow_datasets` module with Python 3.13 `array-record`
  support.
- **Catalog-only URIs and unified traversal with zero shims:** Restrict URIs to split-indexed catalogs, route all
  combinator walks through one core helper, and delete legacy modality source modules without compatibility shims.
- **Ergonomics, observability, and startup efficiency:** Make `split` optional for `RecordSource`s across loader
  entrypoints, validate required host inputs upfront, resolve shared source setup once across corruption sweeps, and
  keep `PipelineBundle` at zero open OS FDs at rest.
- **Offline PR verification plus non-gating live smoke suite:** Verify default and optional extras offline in PR CI with
  realistic local fixtures, complemented by a non-gating manual/weekly `-m live_sources` job.

## Non-Goals

- **Sequential or streaming execution (`IterDataset`):** No streaming engine for Hugging Face/PyTorch `IterableDataset`,
  `TFRecord`, or `ParquetIterDataset` in v2.0.0.
- **Format-specific container builders, heuristic pairing, or local-path URIs:** No built-in `ParquetSource`, standalone
  `[arrayrecord]`/`[bagz]` extras, stem-matching `paired_folders`, or `folder:`/`manifest:`/`arrow:`/ `parquet:` URI
  prefixes in v2.0.0.
- **Direct runtime cloud SDKs or engine-level FUSE staging:** No `gcsfs`/`s3fs`/`boto3`/`obstore` clients or
  block-strided FUSE staging in `justdata.core.engine` in v2.0.0.
- **PyTorch execution in spawned Grain workers:** No `allow_worker_torch` bypass or PyTorch thread-clamping hooks in
  `justdata.core.engine`.
- **Pre-2.0 compatibility shims:** No alias redirects or deprecated wrappers for `hf_audio:`, `local_audio:`, or deleted
  modality source modules.
- **Default dependency expansion or import-firewall exceptions:** No new default runtime packages (only a verified
  `pyarrow>=18.0.0` floor) and zero `torch`, `torchcodec`, or `tensorflow` imports under `src/justdata/`.
- **Network calls in required PR CI:** Required PR checks run offline against local fixtures; live upstream checks run
  only in the non-gating manual/weekly `-m live_sources` job.

## Open Questions

None. Resolved design trade-offs are documented in `## Alternatives Considered`.

## Critical User Journeys (CUJs)

### CUJ 1: Loading a local custom image or audio dataset with filtering and caching

- **Given:** A user has a class-directory tree (`<root>/<split>/<class>/<file>`), an unlabeled folder (`<root>/<file>`),
  or a CSV/TSV/JSONL manifest with custom column names and optional audio time windows.
- **When:** The user calls `justdata.sources.from_folder(...)` or `justdata.sources.from_manifest(...)` with column
  renaming, then passes the source to `justdata.load(...)` with a `MetadataFilter` and `CachePolicy`.
- **Then:** `from_folder` builds a deterministic cross-split class vocabulary and feeds vision or acoustic specs without
  renaming; `from_manifest` enforces path and split safety while preserving scalar columns for vectorized
  `MetadataFilter`; `HostStage.preprocess` decodes media within safety budgets (seeking `[start_time, end_time]` audio
  windows); unconsumed top-level columns are stripped at the host boundary; and `CachePolicy` keys off a portable
  streaming digest.

### CUJ 2: Loading a paired semantic or panoptic segmentation dataset

- **Given:** A user has paired RGB images and 8-bit grayscale, 16-bit grayscale, or COCO RGB panoptic PNG masks (in
  Python sequences or a manifest), or mask-free evaluation images, and compiles a `VisionSegmentationSpec` or
  `VisionPanopticSpec` preset.
- **When:** The user builds a source via `from_records(...)`, `from_columns(...)`, or `from_manifest(...)`, and loads it
  via `justdata.load(...)`, `load_dense_from_files(...)`, or standalone `dense_views_from_files(...)`.
- **Then:** The source emits raw paths without eager decoding; `DecodeVisionImage` decodes grayscale semantic or RGB
  panoptic masks under safety guards while passing materialized integer masks (including negative ignore values) through
  and allowing mask-free evaluation; explicit `mask_dtype` is enforced consistently across dense helpers; and all pinned
  `spec.preset_hash()` digests remain unchanged.

### CUJ 3: Loading local Arrow IPC files or caller-read Parquet tables across multi-worker Grain pools

- **Given:** A user holds one or more uncompressed Arrow IPC files (possibly with non-uniform `RecordBatch` sizes across
  1,000+ shards) on local NVMe, or reads a small local Parquet file via `pyarrow.parquet.read_table(...)`.
- **When:** The user passes `justdata.sources.from_arrow(paths)` or
  `justdata.sources.from_arrow_table(table, fingerprint=...)` to
  `justdata.load(..., loader_options=LoaderOptions(..., num_workers=4))`.
- **Then:** `from_arrow` indexes non-uniform batches via PyArrow C++ without faulting binary payload pages under default
  `mmap=True`, rejects Arrow IPC stream files with `ValueError`, keeps `PipelineBundle` at zero open OS FDs at rest,
  bounds per-worker handles to `max_open_shards`, streams `MetadataFilter` without reading binary blobs, and reports
  shard path and local row index inside `HostWorkerError` on read failures.

### CUJ 4: Wrapping a custom Python sequence, Grain `RandomAccessDataSource`, or PyTorch map-style `Dataset`

- **Given:** A user holds an in-memory Python list, a Grain `ArrayRecordDataSource` / `bagz.Reader` with a picklable
  parser, or a PyTorch map-style `Dataset` returning `(tensor, label)` tuples.
- **When:** The user wraps it with `justdata.sources.wrap(obj, ...)` and calls `justdata.load(...)`, later enabling
  `CachePolicy` or `load_replay_epoch()`.
- **Then:** `justdata.sources` imports neither `grain` nor `torch`; uncached non-replay `load()` succeeds without a
  `fingerprint` while logging `provenance: "unverified"`; `CachePolicy` and `load_replay_epoch()` fail closed until
  `fingerprint=...` is set; duck-typed CPU tensors convert to NumPy arrays while out-of-range float images raise
  `ValueError`; any `torch`-referencing graph under `num_workers > 0` fails closed on uncached execution while a
  `num_workers=0`-warmed `CachePolicy` store trains at `num_workers=4` on cache hits.

### CUJ 5: Loading Hugging Face and TFDS datasets across vision and acoustic specs

- **Given:** A user installs `justdata[vision,hf]`, `justdata[acoustic,hf]`, or `justdata[vision|acoustic,tfds]` and
  loads via `"hf:<repo>"`, `from_hf(...)`, `"tfds:<name>"`, or `from_tfds(...)`—including datasets with auxiliary scalar
  columns or raw integer-PCM TFDS audio (`speech_commands`).
- **When:** The user compiles a vision classification, DINOv2, segmentation, or acoustic `AudioPreset` bundle.
- **Then:** `from_hf` casts all `Image`/`Audio` features to undecoded mode (zero `torchcodec`), keeps Arrow metadata
  aligned with active slice/filter indices, and serves both modalities without `hf_audio:`; `from_tfds` holds zero open
  FDs at rest, enforces undecoded reads on encoded media, attaches sample rates for both encoded and raw-PCM audio
  without importing `tensorflow`, and produces a host-portable digest; unconsumed columns are stripped at the host
  boundary; and `backend_versions` records `datasets`, `tensorflow-datasets`, and `array-record`.

### CUJ 6: Training over sharded containers stored in GCS or Amazon S3

- **Given:** A team stores sharded uncompressed Arrow IPC files (with an ID/label scalar column and moderate batch
  counts) or TFDS ArrayRecord splits in GCS or Amazon S3, with local NVMe scratch on the training host.
- **When:** The user copies shards once to local NVMe (`gcloud storage cp` / `aws s3 cp`)—or mounts the bucket with
  `gcsfuse` / Mountpoint for S3, opens with `from_arrow(..., mmap=False)` (or `tfds:`), and runs a one-time
  `num_workers=1` staging pass via `admit_inventory(..., snapshot_dir=local_nvme_path)` or
  `CachePolicy(local_nvme_path, ...)`—then trains at `num_workers=4` from local NVMe.
- **Then:** Startup computes a portable `mtime_ns`-free digest with no per-record HTTP HEAD requests; staging writes
  strictly to local NVMe (never FUSE mounts); and training runs global Feistel shuffling, multi-worker `mmap` reading,
  background H2D prefetching, and `jax.jit`.

## Proposed Architecture

### 1. Package Topology and Three-Layer Acyclic DAG

`justdata` enforces a strict one-way three-layer dependency graph below the modality packages (arrows indicate allowed
import dependencies):

```mermaid
flowchart TD
    Core["justdata.core<br/>protocols, canonical tree walker, URI registry,<br/>storage, cache, replay, filters, metadata, engine"]
    Sources["justdata.sources (PEP 562 lazy)<br/>tabular, arrow, wrap, project, hf, tfds, uris<br/>zero jax, scipy, grain, torch, tensorflow, or modality imports"]
    Jax["justdata.jax<br/>loader, prefetch, stages, mixing, etl"]
    Vision["justdata.vision<br/>specs, DecodeVisionImage, host/device,<br/>domain sources: wilds, zenodo"]
    Acoustic["justdata.acoustic<br/>configs, PreprocessWaveformTransform,<br/>domain source: dcase2025"]

    Sources -->|imports| Core
    Jax -->|imports| Sources
    Jax -->|imports| Core
    Vision -->|imports| Sources
    Vision -->|imports| Jax
    Vision -->|imports| Core
    Acoustic -->|imports| Sources
    Acoustic -->|imports| Jax
    Acoustic -->|imports| Core
```

- **`justdata.core`** holds only schema-neutral primitives and never imports `justdata.sources`.
- **`justdata.sources`** is exposed lazily via PEP 562 `__getattr__`. Importing `justdata.sources` registers built-in
  `hf:` and `tfds:` URI loaders (touching only `justdata.core.sources`) while keeping `pyarrow`, `datasets`,
  `tensorflow_datasets`, `grain`, `jax`, `jaxlib`, `scipy`, `PIL`, `cv2`, `soundfile`, `soxr`, `av`, `torch`, and
  `tensorflow` unimported.
- **Firewall ownership:** `justdata.sources` sits inside the strict host import firewall; `justdata.sources.tfds` is the
  sole module allowed to lazily import `tensorflow_datasets`, and `grain` stays confined to `justdata.core.engine`.
- **Modality source cleanup:** Legacy modality local, HF, and TFDS source modules are deleted without shims. Vision
  retains only `wilds` and `zenodo`; acoustic retains only `dcase2025`.

### 2. Core Protocols, Provenance, Traversal, and Streaming Metadata

#### Provenance Protocol (`justdata.core.protocols`)

Add a single-source `Literal` alias and frozen descriptor in `justdata.core.protocols`, keeping `core.protocols` free of
`pyarrow`, `core.cache`, and `core.replay` imports:

```python
from dataclasses import dataclass
from typing import Literal

ProvenanceMode = Literal["verified", "user_fingerprint", "unverified"]


@dataclass(frozen=True)
class SourceProvenance:
    mode: ProvenanceMode
    digest: str | None  # any non-empty str iff mode != "unverified", else None
```

- Widen `RecordSource.source_digest(self) -> str | None` so unverified sources return `None`, and provide
  `get_source_provenance(source: RecordSource) -> SourceProvenance` (reading optional `provenance()`, or mapping
  `source_digest()` where `None -> "unverified"`, non-empty `str -> "verified"`, and `""`/invalid types raise
  `ValueError`, keeping 4-method custom `RecordSource`s and existing `ArrowRecordStore` fingerprints compatible).
- **Monotonic composition:** Pure combinators (`ConcatRecordSource`, `IndexedRecordSource`, `ProjectedRecordSource`)
  compose provenance monotonically (`unverified` dominates `user_fingerprint`, which dominates `verified`), hashing
  child digests plus combinator configuration via `canonical_config_sha256` whenever all children have non-`None`
  digests.
- **Fail-closed caching and replay:** Cache entrypoints (`justdata.jax.loader` and acoustic spectrogram base-cache
  materialization) check `SourceProvenance` directly and raise `CacheError("unverified_source_provenance", ...)`;
  `load_replay_epoch()` raises `ReplayError("unsupported_replay", "unverified_source_provenance", ...)`. Uncached,
  non-replay `load()` evaluates `get_source_provenance()` once, logs a warning on `"unverified"`, and records
  `"provenance"` and `"source_digest"` in `ExecutedConfig["source"]` and `PipelineBundle.describe()`.

#### Canonical Source-Graph Traversal and Handle Lifecycle (`justdata.core.protocols`)

- Add optional `child_sources() -> tuple[RecordSource, ...]`, canonical pre-order
  `walk_record_sources(source: RecordSource) -> Iterator[RecordSource]` (preferring `child_sources()` over legacy
  wrapper attributes so no node is visited twice; `AdmittedInventory` remains a leaf without `child_sources()`), and
  non-destructive `release_source_handles(source)` invoking optional `release_handles()` on handle-owning leaves
  (`ArrowRecordStore`, `AdmittedInventory`, `ArrowIPCRecordSource`, `TFDSRecordSource`) without permanently closing them
  for multi-epoch reuse.
- All safety, provenance, backend-version, and handle-release walks—including `AdmittedInventory` `pre_filter` blocking,
  DCASE `SplitLeakageError` checks, and `finally:` handle cleanup across filters, eval buckets, stats, canonical
  materialization, and iterators—route through `walk_record_sources`.
- `ConcatRecordSource` and `IndexedRecordSource` are schema-transparent during preflight (validating each branch /
  unwrapping subsets), whereas `ProjectedRecordSource` and `WrappedRecordSource` are schema-transforming (stopping
  preflight unwrapping and owning their emitted `record_keys()`).

#### Streaming Columnar Metadata and Introspection (`justdata.core.protocols`, `justdata.core.filters`)

- **`ColumnarMetadataSource`:** Optional structural protocol implemented by columnar leaves (`ArrowRecordStore`,
  `AdmittedInventory`, `TabularRecordSource`, `ArrowIPCRecordSource`, `HFRecordSource`) and forwarded verbatim by
  `ProjectedRecordSource`:
  - `metadata_column_paths() -> Mapping[str, tuple[str, ...]] | None` (returning `None` when a wrapper wraps a
    non-columnar child, triggering fallback).
  - `iter_metadata_batches(columns: Sequence[str]) -> Iterator[Any]`: streams requested metadata columns in `O(1)` open
    FDs and `O(batch)` RAM without reading media payloads.
- **`justdata.core.filters`:** Replaces concrete store lookups with `ColumnarMetadataSource` streaming, applies
  type-safe Arrow comparisons with automatic per-column fallback to `get_record_metadata(idx)` on unsupported types,
  evaluates `ConcatRecordSource` per child (preserving missing-key vs. `None` semantics), and streams monotonic
  `IndexedRecordSource` subsets in `O(batch)` RAM.
- **Optional introspection hooks:** `describe_source()` / `describe_source_tree(source)` (recorded in
  `ExecutedConfig["source"]["descriptors"]` from the pre-cache raw source and rendered under `[Source]` in
  `PipelineBundle.describe()`), `record_keys() -> frozenset[str] | None` (validated before worker spawn), and
  `backend_versions() -> Mapping[str, str]` (gathered via `walk_record_sources` into `collect_backend_versions()`).

### 3. Declarative Payload Projection and Leaf Metadata Retention (`justdata.sources.mapping`)

Payload schema projection uses one minimal, frozen, JSON-serializable descriptor and composable wrapper:

```python
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class SchemaProjection:
    columns: Mapping[str, str] | None = None  # target_key -> source_column
    class_to_index: Mapping[str, int] | None = None  # label str -> int64
    drop_unmapped: bool = False
```

- **Payload-only `justdata.sources.project(...)`:** Exposed as
  `project(source, *, columns=None, class_to_index=None, drop_unmapped=False) -> ProjectedRecordSource` for post-hoc
  composition on any `RecordSource` (including `AdmittedInventory`, `ConcatRecordSource`, `from_folder(...)`, and
  `wrap(...)`). With default `drop_unmapped=False`, `columns` renames mapped columns in place while keeping unmapped
  columns intact (rejecting target-key collisions with `ValueError`); `drop_unmapped=True` opts into closed-schema
  top-level pruning. `class_to_index` maps canonical string or multi-label `sample["label"]` to `int64` without mutating
  metadata (custom non-`"label"` targets compose `project(..., columns={"custom_target": "label"})`).
  `ProjectedRecordSource` delegates `get_record_metadata`, `metadata_column_paths`, and `iter_metadata_batches` verbatim
  to its child, hashes `SchemaProjection.to_dict()` into `source_digest()`, and propagates provenance monotonically.
  Chained `project(project(src, p1), p2)` validates `p2` against `p1.record_keys()` without algebraic fusion.
- **Leaf-only `metadata_columns` extraction:** Export
  `justdata.core.metadata.RESERVED_METADATA_KEYS = frozenset({"row_id", "row_fingerprint", "view_id", "view_fingerprint"})`
  as the single source of truth. The seven leaf-backed builders (`from_manifest`, `from_records`, `from_columns`,
  `from_arrow_table`, `from_arrow`, `from_hf`, `from_tfds`) accept
  `metadata_columns: Sequence[str] | Mapping[str, str] | None = None` directly and hash it into each leaf's
  `source_digest()`, guaranteeing identical keys across `get_record_metadata(idx)`, `sample["metadata"]`, and
  `ColumnarMetadataSource`:
  - Columnar leaves (`TabularRecordSource`, `ArrowIPCRecordSource`, `HFRecordSource`) share one resolver helper:
    `metadata_columns=None` retains primitive scalar columns (excluding binary/nested types unless explicitly opted in)
    while auto-skipping `RESERVED_METADATA_KEYS` with one warning per skipped column; explicit `metadata_columns`
    (including `()` or `{"src_row_id": "row_id"}`) extracts and renames directly before auto-skip runs, raising
    `ValueError` only on reserved *output* keys.
  - `TFDSRecordSource` emits identity-only metadata when `metadata_columns=None` and reads only opted-in scalar fields
    across both paths when explicit `metadata_columns` is provided.

### 4. Built-In Modality-Neutral Sources (`justdata.sources`)

Every built-in source holds zero open OS FDs at rest on `PipelineBundle`, normalizes negative/out-of-bounds indices,
emits matching `"example_id"` across `get_record_metadata(idx)` and `source[idx]["metadata"]`, and streams digest
updates into `hashlib.sha256()`. Unless noted, leaf builders accept `metadata_columns=None` alongside payload projection
kwargs `**projection_kwargs` (`columns=None, class_to_index=None, drop_unmapped=False`), returning the raw leaf when all
payload kwargs are default and wrapping with `project(...)` otherwise.

#### Unified Arrow-Table Source (`justdata.sources.tabular`)

One immutable `pyarrow.Table`-backed `TabularRecordSource` replaces per-record Python dict lists across local loaders,
implementing `ColumnarMetadataSource` and memoized structural digests (`stat_assets=False`). Five constructors build it:

- **`from_folder(root, *, split=None, layout="auto", classes=None, extensions=None, allow_symlinks=False, stat_assets=False, dataset_name=None) -> TabularRecordSource`**
  - Emits canonical `"path"` (and `"label"` in `"class_folders"` mode) feeding both vision and acoustic specs directly;
    callers needing custom projection compose `project(...)`.
  - Uses single-source `FolderLayout = Literal["auto", "class_folders", "unlabeled"]` and
    `FolderExtensions = Sequence[str] | Literal["all"] | None`. Ignores dotfiles, defaults to modality-neutral media
    extensions (`DEFAULT_MEDIA_EXTENSIONS`), fails closed on ambiguous directory structures under `layout="auto"`,
    builds deterministic cross-split class vocabularies across validated sibling splits (or fails closed against
    explicit `classes`), enforces symlink containment, sets `example_id` to POSIX root-relative path, and hashes
    structure by default (`stat_assets=True` stats files unmemoized).
- **`from_manifest(path, *, split=None, base_dir=None, format="auto", split_column="split", path_columns=None, string_columns=None, allow_symlinks=False, allow_external_paths=False, stat_assets=False, dataset_name=None, metadata_columns=None, **projection_kwargs) -> TabularRecordSource`**
  - Uses single-source `ManifestFormat = Literal["auto", "csv", "tsv", "jsonl"]`. Preserves string ID/path/split/label
    columns in hardened CSV/TSV parsing, streams JSONL via stdlib JSON with deterministic Arrow type promotion
    (preserving multi-label lists and arbitrary line lengths), rejects mixed split-tagged/split-less rows or omitted
    `split` on split-tagged manifests, resolves relative paths strictly against `base_dir` (default
    `manifest_path.parent`) with independent `allow_external_paths` and `allow_symlinks` guards, defaults `example_id`
    to row index `str(idx)` when absent, and hashes manifest bytes plus options (`stat_assets=True` stats referenced
    paths unmemoized).
- **`from_records(records, *, path_columns=(), base_dir=None, allow_symlinks=False, allow_external_paths=False, stat_assets=False, dataset_name="records", split="", metadata_columns=None, **projection_kwargs) -> TabularRecordSource`**
  and **`from_columns(columns_map, *, ..., dataset_name="columns", ...)`**
  - Builds a `TabularRecordSource` from explicit Python record dicts or column lists (replacing `FilePairRecordSource`
    and backing dense vision helpers). Enforces `allow_external_paths=False` only when `base_dir is not None`, while
    `allow_symlinks=False` guards declared `path_columns` unconditionally. Structural digest by default
    (`stat_assets=True` unmemoized).
- **`from_arrow_table(table, *, fingerprint=None, dataset_name="arrow_table", split="", metadata_columns=None, **projection_kwargs) -> TabularRecordSource`**
  - Wraps a caller-owned `pyarrow.Table` (covering small local Parquet files via `pq.read_table(...)`). Provenance is
    `"user_fingerprint"` when non-empty `fingerprint` is supplied (`""` raises `ValueError`), else `"unverified"`.

#### Sharded Arrow IPC Source (`justdata.sources.arrow`)

- **`from_arrow(paths, *, base_dir=None, mmap=True, max_open_shards=16, stat_assets=False, dataset_name=None, split="", metadata_columns=None, **projection_kwargs) -> ArrowIPCRecordSource`**
  - Accepts a path, sequence of paths, or sorted glob; validates Arrow IPC file format (rejecting IPC streams with
    `ValueError`), redirects `justdata.inventory.v2` / `justdata.cache.v2` / v1 store directories via shared core
    helpers, and validates cross-shard schema equivalence.
  - **PyArrow C++ batch indexing & lazy LRU handle pool:** Indexes non-uniform `RecordBatch` row offsets strictly via
    PyArrow C++ `pa.ipc.open_file` (faulting zero binary payload pages under default `mmap=True` and pruning to a single
    scalar column under `mmap=False` when available), then closes all handles before returning. Reopens lazily per
    worker PID inside a bounded LRU pool (`max_open_shards=16`), streams `iter_metadata_batches` one shard at a time
    (`O(1)` open FDs, `O(batch)` RAM), and attributes read failures with shard path, shard index, and local row index.
  - **Digest policy:** Portable by default (`stat_assets=False`, memoized): streams SHA-256 over mount-independent
    `(rel_key, file_size, shard_row_count, footer_sha256)`, schema, and `metadata_columns` (`stat_assets=True` adds
    `mtime_ns` unmemoized).

#### Framework-Agnostic Protocol Wrapper (`justdata.sources.wrap`)

- **`wrap(source, *, keys=None, adapter=None, metadata_fn=None, fingerprint=None, dataset_name=None, split="") -> WrappedRecordSource`**
  - Duck-types strictly on `__len__` and `__getitem__` (zero `import grain` or `torch`), accepting Python sequences,
    Grain `RandomAccessDataSource`s (`ArrayRecordDataSource`, `ArrayRecordReader`, `bagz.Reader`), and PyTorch map-style
    `Dataset`s. Callers needing post-hoc projection compose `project(...)`.
  - Adapts tuples via `keys=(...)` or arbitrary items via picklable `adapter`; converts CPU tensor leaves via
    `.detach().cpu().numpy()` while rejecting GPU tensors or `requires_grad=True`; never calls `source[idx]` inside
    `get_record_metadata(idx)` (using `metadata_fn` + matching `example_id = str(idx)`).
  - **Provenance rules:** Rejects `fingerprint=""`. Explicit `fingerprint` yields `"user_fingerprint"` while hashing any
    non-`None` child digest; omitted `fingerprint` yields `"unverified"` whenever `source` is not a `RecordSource` or
    `adapter`/`metadata_fn` is set, and otherwise propagates child provenance monotonically.
  - **Unconditional zero-`torch` worker isolation & uniform Protocol 5 preflight:** After cache resolution, when
    `num_workers > 0`, `justdata.core.engine` runs one uniform Pickle Protocol 5 preflight over the active source graph
    (zero type special cases, zero `core -> sources` imports, zero buffer copies for NumPy and PyArrow tables). One pass
    rejects unpicklable closures (`TypeError`), warns when `num_workers * est_bytes > 256 MiB` (or `> 25%` available
    RAM), and rejects transitive `torch`, `torchvision`, `torchaudio`, `torchcodec`, `tensorflow`, and `justdata` device
    references (`RuntimeError`)—including inside mixed combinators—while allowing `num_workers=0`-warmed caches to train
    at `num_workers=4` on cache hits. Preflight runs once per bundle (not repeated across epochs). Inside spawned
    workers, `assert_worker_isolation()` checks the full banned module set at init, unpickle, post-`__getitem__`, and
    post-transform, directing PyTorch callers to `num_workers=0`, `from_records`/`from_columns`, or local Arrow staging.

#### Unified Hugging Face Source (`justdata.sources.hf`, `[hf]` extra)

- **`from_hf(dataset_or_name, *, split=None, config_name=None, revision=None, data_dir=None, dataset_name=None, metadata_columns=None, **projection_kwargs) -> HFRecordSource`**
  and catalog URI **`hf:<repo>[?config=...&revision=...]`**:
  - Uses unified `<data_dir>/hf` cache storage (requiring explicit `split` for string repo names) or wraps an open
    `datasets.Dataset`. Column renaming uses Python kwargs or `project(...)` rather than URI query parameters.
  - Fails closed on `IterableDataset` (`TypeError`), `with_transform`, and non-default or column-subsetted formats
    (`ValueError` directing callers to `ds.reset_format()`). Recursively casts every `Image` and `Audio` feature to
    undecoded mode (`decode=False`), keeps `get_record_metadata` and streaming `iter_metadata_batches` aligned with
    active slice/filter/shard indices without flattening, hashes dataset identity/fingerprint/options in
    `source_digest()`, and reports `datasets` in `backend_versions()`.

#### Generalized TFDS Source (`justdata.sources.tfds`, `[tfds]` extra)

- **`from_tfds(dataset_or_dir, *, split, data_dir=None, dataset_name=None, metadata_columns=None, **projection_kwargs) -> TFDSRecordSource`**
  and catalog URI **`tfds:<name>`**:
  - Sole module allowed to lazily import `tensorflow_datasets`. Accepts a dataset name or versioned directory and
    requires explicit `split` (pre-opened `ArrayRecordDataSource`s use `wrap(...)`).
  - Inspects dataset metadata without opening ArrayRecord shard FDs at construction, builds recursive undecoded feature
    decoders, and lazily opens the split per worker PID on first record access.
  - Embeds static `sample_rate` as `fallback_sample_rate` on encoded `Audio` dicts so container headers remain
    authoritative; for raw-PCM `Audio(file_format=None)` features, validates/normalizes integer PCM (handling TFDS's
    16-bit-in-`int64` convention fail-closed) and emits `{"array": pcm_array, "sampling_rate": int(sample_rate)}`
    whenever `feature.sample_rate` is declared (or `{"array": pcm_array}` when `None`).
  - Defaults to identity-only metadata across both paths with opt-in `metadata_columns`, records `ClassLabel` names in
    `describe_source()`, omits host-local `data_dir` from `source_digest()`, and reports `tensorflow-datasets` and
    `array-record` in `backend_versions()`.

### 5. Single Decode Path (`HostStage.preprocess`) and Boundary Input Selection

```mermaid
flowchart TD
    subgraph Main["Main Process (load() Preflight, Filtering & Cache Resolution)"]
        Src["RecordSource<br/>(raw paths / bytes / undecoded HF & TFDS)"]
        Proj["SchemaProjection<br/>(optional rename, class_to_index, drop_unmapped)"]
        Pre["load() Preflight<br/>record_keys() vs required_input_keys<br/>+ dropped-mapping check + single get_source_provenance()"]
        Flt["MetadataFilter<br/>(streaming ColumnarMetadataSource)"]
        Cache["Cache Resolution<br/>(cache hit -> ArrowRecordStore; miss -> raw source)"]
        Pkl["Uniform Protocol 5 Worker Pickle Preflight<br/>(once on active_source when num_workers > 0)"]
        Src --> Proj --> Pre --> Flt --> Cache --> Pkl
    end

    subgraph Worker["Grain Workers (Per-Sample Execution)"]
        Sel["HostStage.preprocess[0]: SelectInputKeys<br/>(strip unconsumed top-level keys on full plans)"]
        Dec["HostStage.preprocess[1..]: Decode<br/>Vision: DecodeVisionImage (RGB + path fallback + auto/panoptic masks)<br/>Acoustic: PreprocessWaveformTransform (seek/window + label/filename)"]
        Aug["HostStage.augment -> Grain SHM"]
        Sel --> Dec --> Aug
    end

    subgraph Dev["Device"]
        DevStage["DeviceStage (iter_device / iter_ready)"]
    end

    Pkl --> Sel
    Aug --> DevStage
```

#### Boundary Input Selection and Preflight (`justdata.core.specs`, `justdata.jax.loader`)

- **`SelectInputKeys` & `HostStage` contracts:** Add a frozen deterministic `HostTransform`,
  `SelectInputKeys(accepted_keys: tuple[str, ...])`, at `HostStage.preprocess[0]` on full (`start_cutpoint is None`)
  built-in plans (omitted on cache-hit tail plans and custom `PipelineSpec`s), exposing read-only
  `HostStage.accepted_input_keys`. Because it lives in `HostStage.preprocess`, batched iteration, canonical cache
  materialization, device ETL, and corruption wrappers enforce it uniformly and hash it into
  `describe_upstream_host_plan()` without changing any pinned `preset_hash()`. Custom `PipelineSpec` authors consuming
  multi-column sources should either prepend `SelectInputKeys(...)` or pass `drop_unmapped=True` so unconsumed
  non-numeric columns do not reach `DevicePrefetcher` or `ArrowRecordWriter`.
- **Built-in spec input contracts (exact key tuples in Detailed Implementation Plan):** `VisionClassificationSpec`
  requires image/path + `"label"`; `VisionDINOv2Spec` requires image/path (subsuming its label-drop transform);
  `VisionSegmentationSpec` requires image/path with optional mask/validity (permitting mask-free eval);
  `VisionPanopticSpec` requires image/path + `"panoptic_mask"` + `"segments"`; `AudioPreset` requires
  waveform/audio/path with optional label, sample-rate/window metadata, and (on AST presets across train and eval)
  explicit AST mix-partner keys.
- **Strict preflight ordering:** `load()` (1) validates `record_keys()` across schema-transparent combinators against
  `HostStage.required_input_keys`, raising `ValueError` with the needed `columns={...}` rename; (2) logs a `WARNING`
  only when an explicitly mapped `SchemaProjection.columns` target key falls outside `accepted_input_keys` (logging
  remaining dropped keys once at `DEBUG`); (3) evaluates `get_source_provenance()` once; (4) applies `MetadataFilter`;
  (5) resolves `CachePolicy` (checking provenance fail-closed); and (6) runs uniform Protocol 5 worker pickle preflight
  once on `active_source` when `num_workers > 0` (and on cache-miss materialization).

#### Vision and Acoustic Host Decoding

- **Vision (`justdata.vision.host.decode`, `geometry`, `pipelines`, `specs`):**
  - Declare single-source `MaskDecodeMode = Literal["uint8", "uint16", "auto", "panoptic"]`, default mask decoders to
    `mask_dtype="auto"` returning unified contiguous 2-D `[H, W]` masks across all modes (strict 8/16-bit grayscale PNG
    decoding and COCO RGB/RGBA/grayscale panoptic PNG decoding inside `justdata.vision.host.decode`, preserving
    materialized integer masks with negative ignore values and skipping `mask=None`).
  - Add `"path"` fallback (unconditionally stripping top-level `"path"` into `metadata`) in `DecodeVisionImage`, wire
    mask/panoptic decoding in `VisionSegmentationSpec` and `VisionPanopticSpec` with zero new `Vision*Spec` fields, and
    tighten `normalize_rgb_array` to raise `ValueError` on `NaN`/`Inf`, `< 0.0`, or `> 255.0`.
  - Keep `DenseGeometryTransform` pure geometry (zero decoding calls or cache-plan drift). `dense_views_from_files`
    defaults to `mask_dtype="auto"` and returns `(TabularRecordSource, DecodeAndDenseGeometryTransform)`.
    `load_dense_from_files` defaults to `mask_dtype="auto"`, builds its `TabularRecordSource` directly via
    `from_columns(...)`, and routes both `seeds=[...]` and explicit-`mask_dtype` `seeds=None` through
    `justdata.jax.loader`'s compiled-plan helper with `DecodeVisionImage(mask_key=..., mask_dtype=resolved_mode)` in
    `HostStage.preprocess` (zero upfront main-process file opens, single worker decode, `describe_upstream_host_plan()`
    hashing `mask_dtype` automatically, unmodified `preset_hash()`).
- **Acoustic (`justdata.acoustic.host.decoding`, `adapters`, `preprocessing`, `configs`):**
  - Add bounded-seek `AudioDecoder.decode_window(...)` (libsndfile frame seeking; PyAV non-selected stream discard +
    bounded seek/slice) with strict `(start_time, end_time)` validation and a bounded pre-roll discard ceiling
    preventing keyframe-loop CPU DoS.
  - Forward `fallback_sample_rate` only when no container header rate is decoded, fail closed in `to_float32_waveform`
    on unsupported raw integer dtypes, and update `PreprocessWaveformTransform` to forward windows, move
    window/path/rate transport keys out of top-level output into `metadata`, and normalize optional scalar/multi-label
    targets with zero new `AudioPreset` fields.

### 6. Loader Entrypoints, Catalog-Only URIs, Domain Adapters, and Cloud Staging

- **Uniform loader signatures & shared corruption setup:** Update `load`, `load_replay_epoch`, `create_minic_datasets`,
  `create_audio_corruption_datasets`, `load_bucketed_eval`, and `create_corruption_datasets` to accept homogeneous
  `source: str | RecordSource | Sequence[str] | Sequence[RecordSource]` with
  `(..., source, spec, *, split=None, loader_options, ...)` (matching `load_inventory`), raising `ValueError` on mixed
  URI/`RecordSource` sequences, `split=None` with URIs, or non-`None` `split` with `RecordSource`s. Keep DCASE helpers
  `make_source_dataset` and `make_target_dataset` at their domain-defaulted public signatures. Resolve shared
  source/provenance/filter/cache setup once across multi-spec corruption loops (`N× -> 1×`; `19× -> 1×` for full
  Mini-C).
- **Catalog-only URI registration:** `justdata.sources.uris.register_builtin_uri_loaders()` registers `hf:` and `tfds:`
  idempotently without importing optional libraries and is invoked from `justdata.sources.__init__`,
  `justdata.vision.datasets`, `justdata.acoustic.datasets`, and `justdata.jax.loader._resolve_sources()`, preserving
  JAX-free eager registration on modality import. Unrecognized or removed prefixes (`hf_audio:`, `local_audio:`) raise
  `ValueError` listing active catalog prefixes and directing local files to `justdata.sources` Python builders.
- **Domain adapter rebasing & cached split-leakage guard:**
  - `zenodo.py` keeps all archive security guards and composes folder scanning over
    `from_folder(..., layout="class_folders", extensions=sorted(_IMAGE_EXTENSIONS))` while preserving direct
    `source[idx]["image"]` decoding and archive metadata/digests.
  - `wilds.py` keeps main-process `torch`/`wilds`/`pandas` isolation, `full_idxs` alignment, split guards, and nested
    dicts while adding `provenance()`, `describe_source()`, and `record_keys()`.
  - `dcase2025.py` backs its index with `TabularRecordSource` (reading manifests via `from_manifest` while preserving
    DCASE split aliases, `data_dir` fallback, `decode_audio=True` via `decode_window`, and `manifest_path=None`
    structural digests). `justdata.acoustic.stats` validates DCASE splits across `ExecutedConfig["source"]["splits"]`,
    live source traversal, **and** recursive pre-cache `ExecutedConfig["source"]["descriptors"]` so cached pre-built
    DCASE bundles cannot bypass `SplitLeakageError`.
- **Cloud staging & observability:** `CachePolicy.path`, `MetadataSidecar.path`, and `admit_inventory(snapshot_dir=...)`
  require local storage (e.g., NVMe), never FUSE mounts. `iter_canonical_records` stays at `B = 1` in v2.0.0; GCS/S3
  workflows use one-time NVMe copies or `num_workers=1` warmup over `mmap=False` mounts. `ExecutedConfig["source"]`
  records `provenance`, `source_digest`, and recursive `descriptors`; `PipelineBundle.describe()` renders `[Source]`;
  and `HostWorkerError` includes shard path, shard index, and local row index.

### 7. Packaging and Verification Contract

- **Dependencies:** Default dependencies add zero new packages and pin `pyarrow>=18.0.0`; `[tfds]` pins
  `array-record>=0.9.0; sys_platform != 'win32'`. Fresh-venv packaging probes cover `base`, `vision`, `acoustic`, `hf`,
  and `tfds` (asserting `tensorflow`, `torch`, and `torchcodec` are not installed, and `jax`, `jaxlib`, `scipy`, and
  `grain` remain unimported on host package import).
- **Offline PR CI + non-gating live smoke (`-m live_sources`):** Required PR jobs run offline without `torch`, adding an
  isolated `[vision,acoustic,hf,tfds]` job running realistic local fixtures modeled on CIFAR-10, ImageNet, COCO/LaRS,
  ESC-50, Speech Commands, AudioSet, DCASE, and WILDS. Live upstream smoke tests run only in a manual/weekly
  `allow_failure: true` job (`<= 16` examples/dataset, `<= 120 s` timeout, `<= 256 MiB` temp cache ceiling), triaging
  upstream drift separately from library/decoder regressions.

## Alternatives Considered

### Alternative 1: Adding a sequential `IterDataset` streaming tier alongside random-access `RecordSource`

- **Pros:** Supports streaming Hugging Face `IterableDataset`, PyTorch `IterableDataset`, `TFRecord`, and Grain
  `ParquetIterDataset`.
- **Cons:** Splits `justdata.core.engine` into two execution contracts and breaks or degrades global Feistel shuffling,
  multi-host sharding, `ReplayState` v2, pre-index `MetadataFilter`, `MetadataSidecar`, and `CachePolicy` v2.
- **Reason for Rejection:** Doubles engine surface and weakens core determinism/replay guarantees before v2.0.0.

### Alternative 2: Direct runtime cloud storage SDKs (`gcsfs`/`s3fs`/`obstore`) or engine-level FUSE block-striding

- **Pros:** Direct SDKs accept `gs://`/`s3://` URLs without staging; block-striding attempts `1×` FUSE egress on a
  single multi-worker cold cache build.
- **Cons:** Under global Feistel shuffling, cloud SDKs generate uncorrelated random HTTP `GET` reads with high latency,
  API billing, and heavy SDK dependencies; variable-shape `/dev/shm` limits cap block-striding to `<= 16` rows,
  overlapping up to `num_workers×` on 256–1,024-row Arrow batches while fighting large-batch FUSE shards.
- **Reason for Rejection:** `B = 1` dispatch plus one-time NVMe copy or `num_workers=1` warmup over `mmap=False` mounts
  provides predictable `1×` egress without `/dev/shm` exhaustion or cloud SDK dependencies.

### Alternative 3: Built-in `ParquetSource`, standalone `[arrayrecord]`/`[bagz]` extras, heuristic `paired_folders`, and local-path URIs

- **Pros:** Dedicated named sources for Parquet/ArrayRecord/Bagz, stem-based image/mask pairing, and string-only local
  URIs (`folder:`, `manifest:`, `arrow:`).
- **Cons:** Random-access Parquet decompresses multi-MB row groups per lookup (or multiplies table RAM by
  `1 + num_workers`); raw ArrayRecord/Bagz blobs still require user parsers and lack Windows wheels; stem-matching
  heuristics break across dataset suffix conventions and risk silent misalignment; local-path URIs collide with
  `?`/`&`/`#`/`=`/Windows colons.
- **Reason for Rejection:** `from_arrow`, `from_arrow_table(pq.read_table(...))`, `[hf]` Parquet caching, `tfds:` +
  `wrap(...)`, explicit `from_records`/`from_columns`/`from_manifest`, and catalog-only URIs cover these workflows
  without format bloat or fragile string DSLs.

### Alternative 4: Allowing PyTorch `Dataset` execution inside spawned Grain workers (silently or via `allow_worker_torch`)

- **Pros:** Runs `torch.utils.data.Dataset` with `num_workers > 0` without staging or path extraction.
- **Cons:** Importing `torch` in spawned workers adds hundreds of MiB RSS per worker, risks unclamped ATen threadpools
  and CUDA context conflicts alongside JAX XLA, violates zero-`torch` worker isolation, injects PyTorch hooks into
  `justdata.core.engine`, and adds PyTorch install weight to PR CI.
- **Reason for Rejection:** Failing closed unconditionally on `torch`-referencing active graphs under `num_workers > 0`
  preserves worker isolation while `num_workers=0`, path extraction, and `num_workers=0`-warmed `CachePolicy` stores
  cover PyTorch interop.

### Alternative 5: Alternative provenance and digest models (mandatory `fingerprint`, `str | None` / sentinels, or default `mtime_ns` digests)

- **Pros:** Mandatory `fingerprint` ensures non-null digests everywhere; `str | None` avoids `SourceProvenance`; default
  `mtime_ns` detects in-place file edits without `stat_assets=True`.
- **Cons:** Mandatory `fingerprint` forces `O(N)` startup hashing or dummy constants (`"v1"`) that poison caches;
  `str | None` cannot distinguish computed digests from caller fingerprints, and sentinels hash into valid digests in
  combinators; default `mtime_ns` triggers `O(N)` remote RPCs on FUSE and breaks cross-host cache/replay reuse.
- **Reason for Rejection:** `SourceProvenance(mode, digest)` with fail-closed caching/replay and portable structural /
  manifest / footer digests (plus opt-in `stat_assets=True` and `admit_inventory()`) balance ergonomics and safety.

### Alternative 6: Alternative loader/projection boundaries (auto-wrapping `Sequence`s, positional `split`, `project(..., metadata_columns=...)`, or custom Flatbuffer parsing)

- **Pros:** Auto-wrapping saves one `wrap(...)` call; positional `split` keeps `load(uri, split)`; post-hoc
  `metadata_columns` on `project(...)` mirrors leaf kwargs; a custom Python Flatbuffer parser avoids body reads on
  scalar-free `mmap=False` Arrow shards and emits open-time compression warnings.
- **Cons:** Bare `Sequence`s already mean `ConcatRecordSource`; positional `split` fails on every `RecordSource`
  builder; dual `metadata_columns` ownership diverges on reserved keys and TFDS; hand-rolling binary Flatbuffer
  vtable/`soffset` parsing over untrusted files duplicates PyArrow C++'s verifier for a narrow edge case.
- **Reason for Rejection:** Explicit `wrap(...)`/`from_records(...)`, uniform `(source, spec, *, split=None, ...)`,
  leaf-only `metadata_columns` with 3-field payload-only `SchemaProjection`, and 100% PyArrow C++ `pa.ipc.open_file`
  indexing keep contracts single-source and minimal.

### Alternative 7: Retaining pre-2.0 source shims or bundling optional catalog extras in default dependencies

- **Pros:** Avoids migrating pre-2.0 call sites and eliminates optional extra install flags.
- **Cons:** Locks modality-coupled prefixes and duplicate modules into v2.x and pulls heavy third-party dependency trees
  into every minimal install.
- **Reason for Rejection:** v2.0.0 is unreleased, so atomic removal with optional extras keeps default installs minimal
  and the v2.x API unified.

## Non-Functional Requirements

- **Security & Untrusted-Input Bounds:** Enforce `<= 256 MiB` encoded file cap, `<= 32,768` px/side, `<= 64,000,000`
  decoded pixels, strict grayscale 8/16-bit PNG validation, `<= 67,108,864` decoded `float32` audio samples, bounded
  pre-roll discard ceiling, fail-closed unsupported raw integer audio dtypes (including out-of-range TFDS `int64` PCM),
  and `ValueError` on non-finite, negative, or `> 255.0` float RGB arrays. Default `allow_symlinks=False` and
  `allow_external_paths=False`, ignore dotfiles, reject mixed split manifests, provide no default `pickle.loads` decoder
  in `wrap(...)`, and preserve `zenodo:`, `wilds:`, `AdmittedInventory`, and DCASE `SplitLeakageError` guards.
- **Resource & Memory Limits:** Zero open OS FDs at rest on `PipelineBundle`; `max_open_shards=16` per worker process in
  `from_arrow`; `O(1)` open FDs and `O(batch)` RAM in streaming `ColumnarMetadataSource` filters; `O(1)` RAM streaming
  `source_digest()`; and uniform Protocol 5 spawn-RAM warning above `256 MiB` (or `> 25%` available RAM) across all
  active worker sources.
- **Cutover & Compatibility:** Atomically remove `hf_audio:`, `local_audio:`, legacy modality source modules, and `hf:`
  column query options; standardize `(source, spec, *, split=None, ...)` signatures; unify HF cache under
  `<data_dir>/hf`; and keep existing `justdata.inventory.v2` snapshots readable and all 20 vision + 27 acoustic
  `spec.preset_hash()` digests bit-identical (pre-redesign caches/replays fail closed via updated digests and
  `backend_versions`).

## Risks & Limits

| Risk / Limit                                                                                    | Impact                                                                                                                                                          | Mitigation                                                                                                                                                        |
| ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| In-place file/shard edits preserving size/footer (`stat_assets=False`)                          | Stale cache or replay reuse after in-place asset overwrite.                                                                                                     | Document `stat_assets=True` for mutable trees and `admit_inventory()` for SHA-256 content pinning.                                                                |
| Caller forgets to bump `fingerprint` on `wrap` / `from_arrow_table`                             | Stale cache/replay reuse after editing in-memory data or `adapter`.                                                                                             | Record `provenance: "user_fingerprint"` in `ExecutedConfig` and warn in cache/replay errors.                                                                      |
| Placing cache, sidecar, or inventory outputs on FUSE mounts                                     | Atomic `filelock` / `os.replace` publishing fails or corrupts outputs.                                                                                          | Require local NVMe output directories in Section 6 and `docs/sources.md`.                                                                                         |
| `mmap=True`, compressed shards, or scalar-free `mmap=False` shards on FUSE                      | Remote `mmap` page faults/`SIGBUS`; compressed IPC amplifies random I/O; scalar-free `mmap=False` open reads batch rows via full batch load.                    | Document `mmap=False` on remote mounts, uncompressed IPC with `1–8` batches/shard and an ID/label scalar column, and local NVMe staging for multi-epoch training. |
| Large in-memory active sources (`num_workers > 0`), preflight memo RAM, and lazy worker imports | Spawned workers duplicate in-memory buffers (`(1 + num_workers) * nbytes`); Pickler memo uses `O(#objects)` RAM once; lazy `import torch` runs once in workers. | Uniform post-cache Protocol 5 preflight warns above `256 MiB` (guiding to `from_arrow` / `num_workers=0`); post-read/transform worker guards abort on record 0.   |
| `normalize_rgb_array` float range `(1.0, 255.0]` ambiguity                                      | All-positive normalized floats in `[0.0, 255.0]` cannot be distinguished from `[0, 255]` float images.                                                          | Document unnormalized `[0, 255]` or `[0, 1]` contract; reject `< 0.0`, `> 255.0`, and `NaN`/`Inf`.                                                                |
| Row-oriented TFDS metadata reads & `array-record` Windows support                               | Explicit `metadata_columns` on `from_tfds` performs `O(N)` protobuf reads; `array-record` has no Windows wheels.                                                | Default `from_tfds` to identity-only metadata; recommend Arrow staging for repeated filtering; gate `array-record` to `sys_platform != 'win32'`.                  |
| Multi-million-row JSONL manifest startup speed                                                  | Streaming Python JSON parsing (~100k–300k rows/s) is slower than C++ CSV parsing on very large manifests.                                                       | Keep C++ Arrow CSV for CSV/TSV manifests and recommend CSV or Arrow IPC for multi-million-row datasets.                                                           |
| Upstream dataset drift in live smoke tests                                                      | External Hub/Zenodo outages or schema edits can break `-m live_sources`.                                                                                        | Keep `live-sources` non-gating (`allow_failure: true`, manual + weekly, `<= 256 MiB` disk cap) with drift-vs-bug triage.                                          |

## Additional Resources

- Repository architecture and invariants: [AGENTS.md](../../AGENTS.md)
- V2 architecture spec: [v2_architecture.md](./v2_architecture.md)
- Vision pipeline contracts: [vision.md](../vision.md)
- Acoustic pipeline contracts: [acoustic.md](../acoustic.md)
- Inventory, caching, and replay contracts: [inventory.md](../inventory.md)

## Future Improvements

- **Sequential / streaming `IterDataset` mode:** Opt-in sequential iterator path with explicit windowed-shuffle and
  Grain-checkpoint semantics separate from random-access `RecordSource` if multi-TB streaming becomes required after
  v2.0.0.
- **Schema-defined `ArrayRecord` / `Bagz` builders:** Thin optional-extra builders over shared `max_open_shards` pooling
  and explicit non-pickle `RecordCodec` descriptors if concrete schemas emerge beyond `tfds:` and `wrap(...)`.
- **Macro-contiguous per-worker cloud staging:** Per-worker shard-aligned local-NVMe `.part` spooling inside host cache
  materialization if single-call multi-worker FUSE staging proves necessary after v2.0.0.

______________________________________________________________________

## Detailed Implementation Plan

### Incremental Execution Sequence

Execute in five incremental slices, verifying each checkpoint before starting the next so the repository stays buildable
and testable throughout:

1. **Core primitives and provenance narrowing (`src/justdata/core/`, `src/justdata/jax/loader.py`,
   `src/justdata/acoustic/corruptions.py`):** Implement provenance, traversal, handle release, `ColumnarMetadataSource`,
   `RESERVED_METADATA_KEYS`, `exist_ok: bool = False` on `register_source_loader`, `SelectInputKeys`, streaming
   `filters.py` (including `groupby_metadata`), `_storage.py`/`inventory.py` hooks, `replay.py` backend versions, and
   uniform Protocol 5 worker preflight + isolation in `engine.py`, alongside minimal `get_source_provenance()` /
   `digest is None` fail-closed narrowing in `src/justdata/jax/loader.py` and `src/justdata/acoustic/corruptions.py` so
   `ty check src/` passes immediately.
   - **Checkpoint:**
     `uv run pytest tests/test_inventory.py tests/test_loader_nested_metadata.py tests/test_arrow_storage_v2.py tests/test_import_firewall.py`
     and `sh tests/doctor/test_lint.sh` pass.
1. **Modality-neutral `justdata.sources` package and `pyproject.toml` baseline (`src/justdata/sources/`,
   `src/justdata/__init__.py`, `pyproject.toml`, `uv.lock`):**
   - **Code & Docs:** Implement `src/justdata/sources/{__init__,_types,mapping,tabular,arrow,wrap,hf,tfds,uris}.py`
     (defining `register_builtin_uri_loaders()` in `uris.py` without invoking it eagerly from `__init__.py` until Slice
     4's atomic URI cutover so legacy `vision/datasets.py` never collides), export `"sources"` from
     `src/justdata/__init__.py`, and author `src/justdata/sources/EGM.md`.
   - **Config & Lockfile:** Apply the `pyproject.toml` dependency, `ty` allowlist, and pytest marker/addopts updates
     specified under `pyproject.toml & uv.lock` below, then regenerate `uv.lock` via `jj restore uv.lock` and
     `"$UVX" uv@0.11.16 lock` (using `AGENTS.md`'s `UVX=...` lookup).
   - **Tests & Firewall:** In `tests/test_import_firewall.py`, transiently allow both legacy and new `tfds.py` paths and
     add `src/justdata/sources/` to both `test_static_ast_host_firewall` and
     `test_core_acyclic_from_jax_and_modalities`. Create
     `tests/sources/{test_tabular_sources,test_arrow_sources,test_wrap_and_provenance,test_hf_source,test_tfds_source}.py`
     (scoping `test_hf_source.py` and `test_tfds_source.py` to direct `from_hf(...)` / `from_tfds(...)` `RecordSource`
     APIs; URI cutover and end-to-end `load()` / decode-handoff assertions land in Slice 4).
   - **Checkpoint:**
     `uv run pytest tests/sources/test_tabular_sources.py tests/sources/test_arrow_sources.py tests/sources/test_wrap_and_provenance.py tests/sources/test_hf_source.py tests/sources/test_tfds_source.py tests/test_import_firewall.py`
     and `sh tests/doctor/test_lint.sh` pass.
1. **Vision and acoustic host decoding, specs, and non-breaking domain updates (`src/justdata/vision/`,
   `src/justdata/acoustic/`):**
   - **Vision:** Update `src/justdata/vision/host/decode.py` (unified 2-D `[H, W]` masks, default `mask_dtype="auto"`,
     unconditional `"path"` pop/fallback, and deleting `NormalizeVisionRecord`), `src/justdata/vision/host/__init__.py`
     (removing `NormalizeVisionRecord` and adding lazy exports for `MaskDecodeMode`, `PngMaskDecodeMode`, and
     `decode_panoptic_mask_payload`), `src/justdata/vision/specs.py`, `src/justdata/vision/host/geometry.py`
     (`read_original_mask` and pure `DenseGeometryTransform`, deferring `dense_views_from_files` rebase to Slice 4
     alongside `pipelines.py`), and `src/justdata/vision/host/sources/{zenodo,wilds}.py`.
   - **Acoustic:** Update `src/justdata/acoustic/{schema,presets,configs}.py` and
     `src/justdata/acoustic/host/{decoding,adapters,preprocessing}.py` (with `decode_window` delegating full-clip file
     windows to `decode_file`).
   - **Tests & Examples:** Update `tests/test_vision_host_auto_augment.py` and `tests/test_dense_geometry.py` (2-D
     `[H, W]` assertions, `decode_mask_png` invalid-`dtype` regexes, and removed `NormalizeVisionRecord` tests), and
     update `examples/vision/lars_local_inventory.py` for 2-D masks.
   - **Checkpoint:**
     `uv run pytest tests/test_vision_preset_contracts.py tests/acoustic/test_model_presets.py tests/test_vision_host_auto_augment.py tests/test_dense_geometry.py tests/test_lars_local_example.py tests/test_segmentation.py tests/acoustic/test_decoding.py tests/acoustic/test_source_target_builders.py tests/test_vision_zenodo_sources.py tests/test_vision_wilds_sources.py`
     and `sh tests/doctor/test_lint.sh` pass with all 20 vision and 27 acoustic `preset_hash()` digests unchanged.
1. **Atomic cutover of loader signatures, URI registrations, dense/DCASE sources, legacy deletions, and call sites:**
   - **URI & Core Loader Cutover:** Wire eager `register_builtin_uri_loaders()` into `src/justdata/sources/__init__.py`,
     `src/justdata/vision/datasets.py`, `src/justdata/acoustic/datasets.py`, and `src/justdata/jax/loader.py`; update
     `src/justdata/jax/{loader,prefetch,stats,etl}.py` and `src/justdata/corruptions.py`.
   - **Modality Pipelines & Facades:** Update `src/justdata/vision/{minic,eval_buckets,pipelines}.py`,
     `src/justdata/vision/host/geometry.py` (`dense_views_from_files`), `src/justdata/vision/host/__init__.py` (adding
     `DecodeAndDenseGeometryTransform`), `src/justdata/vision/host/sources/__init__.py`,
     `src/justdata/acoustic/{corruptions,dcase2025,stats}.py`, `src/justdata/acoustic/host/sources/dcase2025.py`, and
     `src/justdata/acoustic/host/{__init__,sources/__init__}.py`.
   - **Deletions & Firewall:** Delete legacy modality source modules (`vision/host/sources/{files,hf,tfds}.py`,
     `acoustic/host/sources/{hf,local,_manifests}.py`) and legacy source tests; finalize `tests/test_import_firewall.py`
     and `tests/test_modalities.py`.
   - **Tests, Benchmarks & Examples:** Update all existing test suites (including the five
     `tests/acoustic/test_golden_*_frontend.py` suites, `tests/test_dense_geometry.py`'s default-`"auto"` mask rejection
     test, `tests/acoustic/test_source_target_builders.py`, and `tests/test_corruptions.py`), benchmarks, and examples;
     add
     `tests/sources/{test_projection_and_preflight,test_host_decode_handoff,test_realistic_datasets,test_live_sources}.py`.
   - **Checkpoint:** Full `uv run pytest`, 4-device `tests/test_device_prefetch_sharding.py`, and
     `sh tests/doctor/test_lint.sh` pass.
1. **Doctor scripts, CI pipeline, and documentation:** Update `tests/doctor/test_lint.sh`,
   `tests/doctor/test_package_support.sh`, `.gitlab-ci.yml`, `docs/sources.md`, and all public docs + `EGM.md` files
   (including `src/justdata/vision/host/sources/EGM.md` and `src/justdata/acoustic/host/sources/EGM.md`).
   - **Checkpoint:** All offline Verification Plan checks pass (full default suite, 4-device sharding suite,
     `"$UVX" uv@0.11.16 lock --check`, `sh tests/doctor/test_lint.sh`, `sh tests/doctor/test_package_support.sh`, and
     the offline `sources-optional` suite; `-m live_sources` remains opt-in).

### Target Files to Create, Modify, and Delete

#### Core Protocols, Metadata, and Storage (`src/justdata/core/`)

1. **`src/justdata/core/protocols.py`** (Modify)

   - **Type / Scope:** Leaf core protocols and helpers (JAX-, SciPy-, Grain-, PyArrow-, cache-, and replay-free).
   - **Proposed Changes:**
     - Declare `ProvenanceMode = Literal["verified", "user_fingerprint", "unverified"]` once and validate runtime values
       via `typing.get_args(ProvenanceMode)`.
     - Add frozen `SourceProvenance(mode: ProvenanceMode, digest: str | None)` requiring `digest` to be a non-empty
       `str` when `mode != "unverified"` and `None` when `mode == "unverified"`.
     - Widen `RecordSource.source_digest(self) -> str | None` and add
       `get_source_provenance(source: RecordSource) -> SourceProvenance` (mapping `None` to `"unverified"`, non-empty
       `str` to `"verified"`, and rejecting `""` or any non-`None`, non-`str` return value with `ValueError`; never
       importing `cache` or `replay` exceptions).
     - Support duck-typed optional `child_sources() -> tuple[RecordSource, ...]` (not a required `RecordSource` protocol
       member), and add pre-order `walk_record_sources(source: RecordSource) -> Iterator[RecordSource]` (preferring
       `child_sources()` over `.sources` / `._source` to prevent duplicate visits) and
       `release_source_handles(source: RecordSource) -> None` (invoking optional `release_handles()` across
       `walk_record_sources`).
     - Add `describe_source_tree(source: RecordSource) -> dict[str, Any]` attaching `"children"` recursively for
       combinators and defaulting custom 4-method sources lacking `describe_source()` to
       `{"kind": type(source).__name__, "num_examples": len(source), "provenance": get_source_provenance(source).mode}`.
       Support duck-typed optional `record_keys() -> frozenset[str] | None` (returning static top-level keys of
       `__getitem__`, including `"metadata"` whenever `__getitem__` emits `"metadata"`) and add helper
       `get_record_keys(source: RecordSource) -> frozenset[str] | None`.
     - Add runtime-checkable `ColumnarMetadataSource` protocol with
       `metadata_column_paths() -> Mapping[str, tuple[str, ...]] | None` (mapping batch column names to logical dotted
       metadata path tuples, or `None` when wrapping a non-columnar child) and
       `iter_metadata_batches(columns: Sequence[str]) -> Iterator[Any]` (yielding `pyarrow.RecordBatch` slices whose
       fields match `columns` in order).

1. **`src/justdata/core/metadata.py`** (Modify)

   - **Type / Scope:** Core metadata transport and sidecar persistence.
   - **Proposed Changes:** Export
     `RESERVED_METADATA_KEYS: frozenset[str] = frozenset({"row_id", "row_fingerprint", "view_id", "view_fingerprint"})`
     and alias `_TRANSPORT_FIELDS = RESERVED_METADATA_KEYS` as the single source of truth imported by
     `justdata.sources`.

1. **`src/justdata/core/sources.py`** (Modify)

   - **Type / Scope:** Core URI loader registry and path/digest helpers.
   - **Proposed Changes:**
     - Add `exist_ok: bool = False` to `register_source_loader(prefix: str, *, exist_ok: bool = False)` under
       `_SOURCE_LOCK` (skipping re-registration when `exist_ok=True` and `prefix in _SOURCE_LOADERS`).
     - Add streaming SHA-256 helper `stream_sha256_entries(header: Mapping[str, Any], entries: Iterable[Any]) -> str`
       (streaming length-prefixed canonical JSON of `header` and each entry into a `hashlib.sha256()` hasher and
       returning `.hexdigest()`) and path/stat helpers `root_relative_posix_path(path: Path, root: Path) -> str` (using
       `path.relative_to(root).as_posix()`, raising `ValueError` outside `root`) and
       `root_relative_stat_entry(path: Path, root: Path) -> tuple[str, int, int]` (returning
       `(rel_posix, st.st_size, st.st_mtime_ns)` and propagating `OSError`/`FileNotFoundError` to fail closed under
       `stat_assets=True`, unlike `file_stat_entry`); export all three in `src/justdata/core/sources.py:__all__`.
     - Update `get_source_loader` error messages for unregistered or removed prefixes (`hf_audio:`, `local_audio:`) to
       list active catalog prefixes, note required modality imports (`justdata.vision` / `justdata.acoustic`), and
       direct callers to `justdata.sources` Python builders for local data.

1. **`src/justdata/core/specs.py`** (Modify)

   - **Type / Scope:** Core declarative pipeline plan specs.
   - **Proposed Changes:**
     - Add frozen deterministic `HostTransform` `SelectInputKeys(accepted_keys: tuple[str, ...])`
       (`is_stochastic = False`) whose `__post_init__` raises `TypeError` on non-`str` entries and `ValueError` on
       empty, duplicate, or unsorted keys or missing `"metadata"`, implements
       `to_dict(self) -> dict[str, Any]: return {"accepted_keys": list(self.accepted_keys)}`, and caches its lookup
       `frozenset` outside dataclass `fields()` so `describe_upstream_host_plan()` -> `canonical_config_json()` never
       encounters a `frozenset`.
     - Implement `SelectInputKeys.__call__` with an `O(1)` fast path returning `sample` unchanged when all keys are
       accepted, else returning a filtered dict of accepted keys.
     - Add `required_input_keys: tuple[tuple[str, ...], ...] = ()` (AND-of-ORs: every inner group requires at least one
       present key) and read-only `@property accepted_input_keys -> frozenset[str] | None` on `HostStage` (deriving from
       `preprocess[0]` when `isinstance(preprocess[0], SelectInputKeys)`) without altering `PipelineSpec.to_dict()` or
       pinned `preset_hash()` digests.

1. **`src/justdata/core/filters.py`** (Modify)

   - **Type / Scope:** Pre-index metadata filtering and grouping.
   - **Proposed Changes:**
     - Replace `_resolve_arrow_store()` `sys.modules` lookups in both `MetadataFilter.select_indices()` and
       `groupby_metadata()` with `ColumnarMetadataSource` streaming via `iter_metadata_batches(columns)` (`O(1)` open
       FDs, `O(batch)` RAM), releasing handles in `finally:` via `release_source_handles(source)`.
     - Enforce exact per-type integer bounds (`int8`..`uint64`, returning an all-False mask on out-of-range literals
       instead of `ArrowInvalid`/`OverflowError`), losslessly widen `float16`/`float32` batch columns to `float64` for
       exact Python float equality, decode `dictionary` columns per batch via `dictionary_decode()`, cast `string_view`
       to `large_string`, handle `null`-typed columns, and fall back to `get_record_metadata(idx)` on unsupported Arrow
       types.
     - Stream `groupby_metadata` over `iter_metadata_batches(resolved_cols)` accumulating unique non-`NaN` keys per
       batch, preserving cross-child `bool`-vs-numeric collision checks across `ConcatRecordSource`, open-store
       validation on 0-row stores, and returning `{}` when any grouping key is absent on
       `ArrowRecordStore`/`AdmittedInventory`.
     - Dispatch `ConcatRecordSource` per child with running row offsets (never synthesizing null columns across
       heterogeneous schemas); dispatch `IndexedRecordSource` via a running cursor over parent batches when indices are
       monotonically increasing (cached at construction), falling back to `get_record_metadata(idx)` when unsorted.

1. **`src/justdata/core/_storage.py`** & **`src/justdata/core/inventory.py`** (Modify)

   - **Type / Scope:** Arrow IPC v2 record storage and offline verified inventory.
   - **Proposed Changes:**
     - Implement `ColumnarMetadataSource` (`metadata_column_paths`, `iter_metadata_batches` validating open-store state
       even on `columns=()` or `len == 0`), `provenance()`, `describe_source()`, `record_keys()` (returning top-level
       record keys `frozenset(path[0] for path in field_paths)`), and non-destructive `release_handles()` (closing
       cached FDs under lock without marking the store permanently closed) on `ArrowRecordStore`.
     - Forward those hooks on `AdmittedInventory`, reading `metadata_column_paths()` directly from cached
       `manifest.json` metadata without lazily opening `metadata.arrow`, keeping `AdmittedInventory` a leaf without
       `child_sources()`, and preserving on-disk `justdata.inventory.v2` layout and `source_digest()`.

1. **`src/justdata/core/replay.py`** (Modify)

   - **Type / Scope:** Committed-batch replay state and backend versioning.
   - **Proposed Changes:** Add `collect_source_backend_versions(source: RecordSource) -> dict[str, str]` iterating
     `walk_record_sources(source)` and merging optional `backend_versions()` dicts (raising `ValueError` on conflicting
     values for the same key). Callers (`loader.py`, `acoustic/corruptions.py`) merge `spec.backend_versions()` with
     `collect_source_backend_versions(raw_source)` (raising `ValueError` on spec-vs-source conflicts) and pass the
     result as `extra=` to `collect_backend_versions(extra=...)` (which rejects shadowing core keys).

1. **`src/justdata/core/engine.py`** & **`src/justdata/core/__init__.py`** (Modify)

   - **Type / Scope:** Internal Grain host execution engine, core combinators, and core package facade.
   - **Proposed Changes:**
     - Update `ConcatRecordSource` and `IndexedRecordSource` to implement `child_sources()`, monotonic `provenance()`
       (empty `ConcatRecordSource(())` returns
       `SourceProvenance("verified", canonical_config_sha256({"kind": "concat", "children": []}))`;
       `IndexedRecordSource` preserves child provenance mode monotonically, returning `("unverified", None)` when child
       digest is `None`), `source_digest() -> str | None`, `describe_source()`, and `record_keys()`; cache index
       monotonicity in `IndexedRecordSource.__init__`.
     - Add `preflight_worker_source(source: RecordSource, num_workers: int) -> None`: executes C `pickle.Pickler` with a
       null write sink, `protocol=5`, and `buffer_callback` across the entire active source graph without type-based
       special cases (measuring `AdmittedInventory.report` dicts and counting `np.ndarray`, `pyarrow.Table`, and
       `bytearray` zero-copy `PickleBuffer` views with Pickler memo deduplication).
     - Inside `reducer_override`, inspect `obj.__module__`, `cls.__mro__`, and `ModuleType.__name__` before
       `obj.__reduce_ex__` runs to reject banned modules (`torch`, `torchvision`, `torchaudio`, `torchcodec`,
       `tensorflow`, `justdata.jax`, `justdata.vision.device`, `justdata.acoustic.device`) including inside mixed
       combinators (`RuntimeError`), and translate unpicklable-closure failures from `Pickler.dump()` to `TypeError`.
     - Compute `est_bytes = pickled_stream_bytes + sum(unique_pickle_buffer_nbytes)` and read available RAM
       dependency-free from `/proc/meminfo` (`MemAvailable`, fallback POSIX
       `os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")`, fallback `None`), warning when
       `num_workers * est_bytes > 256 MiB` (or `> 25%` of detected available RAM).
     - Add `skip_worker_preflight: bool = False` on `build_host_iterator` so `PipelineBundle` skips redundant
       multi-epoch preflight while direct callers and `iter_canonical_records` still run it once when `num_workers > 0`.
     - Whenever `num_workers > 0`, run `preflight_worker_source` (unless `skip_worker_preflight=True`) before the
       `/dev/shm` probe (`slot_fn(0)` / `fn(0)`) in both `build_host_iterator` and `iter_canonical_records`. Immediately
       after the probe (including on probe exception), invoke `release_source_handles(source)` unconditionally in
       `iter_canonical_records` (plus in `finally:` and `HostBatchIterator._close_internal()`), and in
       `build_host_iterator` only when
       `num_workers > 0 and metadata_mode != "full" and sidecar is None and not return_host_tracking`.
     - Expand `assert_worker_isolation()` to check the full banned module set and invoke a direct `sys.modules`
       membership check immediately after `_read_source_record` and `_apply_host_transforms` inside
       `_SlotExecuteTransform.__call__` and `_CanonicalRecordTransform.__call__` (never swallowed by `HostWorkerError`).
       Keep `iter_canonical_records` at single-record (`B = 1`) dispatch and keep `HostWorkerError`'s 6 picklable fields
       unchanged (`stage="source_getitem"`, formatting shard path/index/local row in message and `path`).
     - In `src/justdata/core/__init__.py`, export `ColumnarMetadataSource`, `ProvenanceMode`, `RESERVED_METADATA_KEYS`,
       `SelectInputKeys`, `SourceProvenance`, `describe_source_tree`, `get_record_keys`, `get_source_provenance`,
       `release_source_handles`, and `walk_record_sources`.

#### New `justdata.sources` Package (`src/justdata/sources/`)

1. **`src/justdata/sources/__init__.py`** & **`src/justdata/sources/_types.py`** (Create)

   - **Type / Scope:** Public PEP 562 lazy package facade and shared aliases, path guards, Arrow extractor, and columnar
     metadata resolver (zero JAX, SciPy, Grain, Torch, TensorFlow, or modality imports).
   - **Proposed Changes:**
     - In `__init__.py`, bind lazy exports via `justdata._lazy.bind_lazy_exports` for `FolderExtensions`,
       `FolderLayout`, `ManifestFormat`, `SchemaProjection`, `ProjectedRecordSource`, `TabularRecordSource`,
       `ArrowIPCRecordSource`, `WrappedRecordSource`, `HFRecordSource`, `TFDSRecordSource`, `from_folder`,
       `from_manifest`, `from_records`, `from_columns`, `from_arrow`, `from_arrow_table`, `wrap`, `from_hf`,
       `from_tfds`, and `project`; invoke `register_builtin_uri_loaders()` on import starting in Slice 4's atomic URI
       cutover.
     - In `_types.py`, declare single-source aliases `FolderLayout`, `FolderExtensions`, `ManifestFormat` (validating
       all runtime `Literal` values via `typing.get_args(...)`) and exact
       `DEFAULT_MEDIA_EXTENSIONS: frozenset[str] = frozenset({".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp", ".aac", ".aif", ".aifc", ".aiff", ".au", ".caf", ".flac", ".m4a", ".mka", ".mkv", ".mov", ".mp3", ".mp4", ".oga", ".ogg", ".opus", ".rf64", ".w64", ".wav", ".webm", ".wma"})`
       (normalizing caller `extensions` case-insensitively with optional leading `"."`; empty sequence or blank string
       raises `ValueError`).
     - Import `RESERVED_METADATA_KEYS` from `justdata.core.metadata`; implement `resolve_contained_path` enforcing
       `allow_symlinks=False` unconditionally and `allow_external_paths=False` whenever `base_dir is not None`;
       implement the hidden-dotfile filter.
     - Implement one shared zero-boxing Arrow cell extractor reused by `tabular.py` and `arrow.py`: numeric/boolean
       `list`/`large_list`/`fixed_size_list` slices extract via `.values.to_numpy(zero_copy_only=False)` (reshaping
       `fixed_size_list` dimensions into `np.ndarray`); string lists convert to `list[str]`; binary columns return
       `bytes`; primitive scalars convert via `.as_py()`.
     - Implement one shared columnar metadata-column resolver reused by `TabularRecordSource`, `ArrowIPCRecordSource`,
       and `HFRecordSource`:
       - Under `metadata_columns=None`, apply a strict scalar allowlist: retain only `bool`, `int8..uint64`,
         `float16/32/64`, `string`, `large_string`, `string_view`, `null`, and `dictionary` whose value type is one of
         those scalars, excluding declared media/path columns and auto-skipping `RESERVED_METADATA_KEYS` with one
         `loguru` warning per skipped column; skip all other Arrow types (including binary, list, struct, map, decimal,
         date, timestamp, and duration).
       - Under explicit `metadata_columns` (`Sequence[str]` or `Mapping[str, str]`), raise `ValueError` on empty names,
         duplicate targets, missing source columns, or reserved output keys; allow the scalar types above, decode
         opted-in `binary`/`large_binary`/`fixed_size_binary` scalars `<= 256` bytes as UTF-8 `str` (`ValueError` if
         `> 256` bytes or invalid UTF-8), and raise `ValueError` on unsupported non-scalar/nested/temporal Arrow types
         (`list`/`large_list`/`fixed_size_list`, `struct`, `map`, `decimal`, `date`, `timestamp`, `duration`).

1. **`src/justdata/sources/mapping.py`** (Create)

   - **Type / Scope:** Payload-only schema projection wrapper.
   - **Proposed Changes:**
     - Implement frozen `SchemaProjection(columns=None, class_to_index=None, drop_unmapped=False)` targeting the
       `"label"` key with deterministic `to_dict()` / `sha256()`. Validate non-empty target/source names in `columns`
       (`ValueError`; self-mappings and multi-target fan-out from one source column allowed) and non-empty
       `class_to_index` (`str` keys, strict non-`bool` `int >= 0` values; `TypeError`/`ValueError` otherwise).
     - Implement `project(source, *, columns=None, class_to_index=None, drop_unmapped=False) -> ProjectedRecordSource`
       and internal `maybe_project(leaf, *, columns=None, class_to_index=None, drop_unmapped=False)` (used by all leaf
       builders to return the raw leaf when all payload projection kwargs are default and wrap via `project(...)`
       otherwise).
     - In `ProjectedRecordSource.__init__`, when `source.record_keys() is not None`, validate eagerly that all source
       columns in `columns.values()` exist and, under default `drop_unmapped=False`, that no mapped target key collides
       with a different unmapped existing source column (`ValueError`).
     - Expose `child_sources()` and `_source`, monotonic `provenance()`, post-projection `record_keys()`, and
       `describe_source()`; delegate `get_record_metadata`, `metadata_column_paths` (returning `None` for non-columnar
       children), and `iter_metadata_batches` verbatim to the child.
     - In `class_to_index` execution, leave missing `"label"` keys untouched (supporting unlabeled eval), map `str` to
       `np.int64` and 1-D `Sequence[str]` or 1-D `np.ndarray` of strings to contiguous 1-D `np.ndarray(dtype=np.int64)`
       (empty sequence -> empty `int64` array), raising `ValueError` on unknown label strings or `None` and `TypeError`
       on `int`/`bool`/`float`/`bytes`.

1. **`src/justdata/sources/tabular.py`** (Create)

   - **Type / Scope:** Unified PyArrow-table-backed source and five constructors (`from_folder`, `from_manifest`,
     `from_records`, `from_columns`, `from_arrow_table`).
   - **Proposed Changes:**
     - Declare single-source `TabularSourceKind = Literal["folder", "manifest", "records", "columns", "arrow_table"]`
       (validating runtime values via `typing.get_args(TabularSourceKind)`) and implement `TabularRecordSource` storing
       an immutable `pyarrow.Table` with `kind: TabularSourceKind`, precomputed cumulative chunk offsets
       (`bisect_right`) for `O(log num_chunks)` zero-copy cell access via `_types.py`'s Arrow cell extractor (never
       copying buffers via `combine_chunks()`), streaming `ColumnarMetadataSource`, shared leaf `metadata_columns`
       resolution hashed into `source_digest()`, memoized `stat_assets=False` structural SHA-256 digest (unmemoized when
       `stat_assets=True`), zero open FDs, and consistent `"example_id"`.
     - Implement
       `from_folder(root, *, split=None, layout="auto", classes=None, extensions=None, allow_symlinks=False, stat_assets=False, dataset_name=None) -> TabularRecordSource`:
       - Validate `split` when set (rejecting `""`, `/`, `\`, or `..` with `ValueError`); set `scan_root = root / split`
         if `split is not None` else `root` (raising `FileNotFoundError` if nonexistent and `NotADirectoryError` if not
         a directory); default `dataset_name = Path(root).name`.
       - Under `layout="auto"`, select `"unlabeled"` for depth-1 matching files with zero non-hidden media subdirs,
         `"class_folders"` for zero depth-1 files with `>= 1` non-hidden direct-media subdir and zero deeper subdirs,
         and raise `ValueError` otherwise (mixed depth, 3-level tree with `split=None`, or 0 matched files).
       - Under explicit `layout="class_folders"`, allow nested files per class and reject loose depth-1 matching files
         directly inside `scan_root` (`ValueError`). Allow `split is not None` with `layout="unlabeled"` (scanning
         `root / split`). Raise `ValueError` on 0 matched files under every layout (`"auto"`, `"class_folders"`,
         `"unlabeled"`).
       - Ignore empty class directories under both `classes is None` and explicit `classes` (unless total matched files
         == 0). When `split is not None`, resolved `layout == "class_folders"`, and `classes is None`, union sorted
         class dirs across validated sibling split dirs (zero direct media files, `>= 1` media class subdir, and
         overlapping class names or standard split names `train`/`val`/`test`/`dev`/`eval`). When `classes` is explicit,
         validate non-empty unique strings and raise `ValueError` if `scan_root` contains a non-hidden class directory
         outside `classes`.
       - Filter `.` dotfiles and extensions via `DEFAULT_MEDIA_EXTENSIONS` (`extensions="all"` opt-in), sort by POSIX
         path relative to `root`, enforce symlink containment, set `example_id` to POSIX path relative to `root`, emit
         `"path"` (and `"label"`), and emit metadata keys
         `{"dataset", "split", "example_id", "filename", "class_name", "class_index"}` (omitting class keys when
         unlabeled).
     - Implement
       `from_manifest(path, *, split=None, base_dir=None, format="auto", split_column="split", path_columns=None, string_columns=None, allow_symlinks=False, allow_external_paths=False, stat_assets=False, dataset_name=None, metadata_columns=None, columns=None, class_to_index=None, drop_unmapped=False)`:
       - Raise `ValueError` on unknown suffixes under `format="auto"`. Parse CSV/TSV (including `.tab` files mapped to
         `"tsv"`) with `pa.csv.read_csv`, pinning `pa.string()` on `split_column`, resolved `path_columns`,
         `(columns or {}).get("label", "label")` when `class_to_index` is set, and `string_columns` defaulting to
         `("id", "example_id", "clip_id", "source_id", "filename")` intersected with headers; set `null_values=[""]`,
         `true_values=["true", "True", "TRUE"]`, `false_values=["false", "False", "FALSE"]`, `timestamp_parsers=[]`;
         raise `ValueError` on 0-byte files while allowing header-only 0-row CSV/TSV files.
       - Parse JSONL via streaming stdlib `json.loads` (avoiding `pyarrow.json.read_json`'s `1 MiB` block-size limit on
         long lines; 0-byte/0-line files or non-dict JSONL lines raise `ValueError`) with deterministic Arrow type
         promotion (`null` promotes to any type; `int`+`float` -> `float64`; `bool`+`int` or incompatible scalar mixes
         -> `string`; homogeneous `bool`/`int`/`float`/`str` lists -> `pa.list_(elem_type)` with `int`+`float` ->
         `float64`; nested dicts or mixed scalar+list values raise `ValueError`).
       - When `path_columns=None`, infer source columns mapped via `columns` to
         `("path", "image", "mask", "panoptic_mask", "audio")` plus any unmapped string column already carrying one of
         those five canonical names. Preserve `None` or `""` cells inside declared `path_columns` as `None` without path
         resolution or stat errors (supporting optional segmentation `"mask"` columns).
       - Reject mixed split-tagged/split-less rows, `split=None` on split-tagged manifests (unless `split_column=None`),
         and non-`None` `split` on split-less manifests; allow 0-row filtered splits; default
         `base_dir = manifest_path.parent` and `example_id` to column `"example_id"` when non-null else `str(idx)`
         within the loaded split; wrap via `maybe_project`.
     - Implement
       `from_records(records, *, path_columns=(), base_dir=None, allow_symlinks=False, allow_external_paths=False, stat_assets=False, dataset_name="records", split="", metadata_columns=None, columns=None, class_to_index=None, drop_unmapped=False)`,
       `from_columns(columns_map, *, path_columns=(), base_dir=None, allow_symlinks=False, allow_external_paths=False, stat_assets=False, dataset_name="columns", split="", metadata_columns=None, columns=None, class_to_index=None, drop_unmapped=False)`,
       and
       `from_arrow_table(table, *, fingerprint=None, dataset_name="arrow_table", split="", metadata_columns=None, columns=None, class_to_index=None, drop_unmapped=False)`:
       - Reject unequal column lengths or 0-column inputs (`ValueError`; 0-row typed column maps yield 0-row sources),
         fill ragged record keys with `None`, reject non-Arrow Python objects (`TypeError` directing callers to
         `wrap(...)`), reject `fingerprint=""` (`ValueError`), apply `_types.py` `base_dir=None` containment rules,
         derive `example_id` from stringified non-null `"example_id"` column when present else `str(idx)`, and wrap via
         `maybe_project`.

1. **`src/justdata/sources/arrow.py`** (Create)

   - **Type / Scope:** Sharded uncompressed Arrow IPC source.
   - **Proposed Changes:**
     - Implement `ArrowIPCRecordSource` (with optional `_included_fields: tuple[int, ...] | None = None`) and
       `from_arrow(paths, *, base_dir=None, mmap=True, max_open_shards=16, stat_assets=False, dataset_name=None, split="", metadata_columns=None, columns=None, class_to_index=None, drop_unmapped=False)`:
       - **Path resolution & format validation:** Accept a single file path (missing literal file ->
         `FileNotFoundError`), sorted glob string (0 matches -> `FileNotFoundError`), or non-empty sequence of file
         paths (empty sequence `paths=[]` -> `ValueError`). Detect v2/v1 inventory/cache directories via
         `MANIFEST_FILE`, `RECORDS_FILE`, `VALID_SCHEMAS_V2`, and `detect_v1_artifact` from `justdata.core._storage`
         (redirecting v2 stores, failing v1 with `"unsupported_v1_format"`, and rejecting non-store directories with
         `ValueError`). Validate `ARROW1` header/footer magic (rejecting IPC streams with `ValueError`) and
         `max_open_shards >= 1` (`ValueError`).
       - **PyArrow C++ batch indexing & footer hash:** Validate cross-shard schema equivalence (exact field names and
         Arrow types in order, ignoring custom schema metadata). Index cumulative per-`RecordBatch` row offsets
         (`bisect_right`, skipping 0-row shards) via `pa.ipc.open_file`: open via `pa.memory_map` when `mmap=True`, and
         via `pa.OSFile` with `IpcReadOptions(included_fields=[smallest_scalar_col_idx])` when `mmap=False` and at least
         one fixed-width or scalar column exists (falling back to `get_batch(i).num_rows` only on scalar-free
         binary-only `mmap=False` shards). Read the 4-byte footer length before trailing `ARROW1` to hash
         `(file_size - footer_len - 10 : file_size)` into `footer_sha256`, then close all handles before returning.
       - **Metadata, cell extraction & `mmap=False` column pruning:** Reuse `_types.py`'s columnar leaf
         `metadata_columns` resolver and Arrow cell extractor; expose
         `record_keys() -> frozenset(self._schema.names) | {"metadata"}`. When `mmap=False` and `drop_unmapped=True`,
         pass `_included_fields` (the union of mapped payload source field indices and retained leaf metadata field
         indices) to `ArrowIPCRecordSource` so `mmap=False` payload readers use `IpcReadOptions(included_fields=...)`
         without altering leaf `source_digest()`. When `_included_fields == ()`, `__getitem__(idx)` skips `get_batch()`
         (never passing `included_fields=[]`) and returns `{"metadata": dict(self.get_record_metadata(idx))}`. Wrap via
         `maybe_project`.
       - **Lazy PID LRU pool & streaming metadata:** Reopen lazily per PID (`pa.set_io_thread_count(1)`) inside a
         bounded LRU pool (`max_open_shards=16`, keyed on shard index under `mmap=True` and
         `(shard_idx, is_metadata_only)` under `mmap=False`). Implement `release_handles()`, `.close()`,
         `weakref.finalize`, and streaming `iter_metadata_batches(columns)` one shard at a time.
       - **Digest, metadata & error attribution:** Compute memoized portable
         `(rel_key, file_size, shard_row_count, footer_sha256)` + schema + `metadata_columns` digest (`rel_key` relative
         to `base_dir` if set, `path.name` for single shard, else relative to `commonpath`; `stat_assets=True` adds
         `mtime_ns` unmemoized). Emit metadata keys
         `{"dataset", "split", "example_id", "path", ...resolved_metadata_columns}` (deriving `example_id` from
         stringified non-null `"example_id"` column when present, else `str(idx)`), and format shard path, shard index,
         and local row index into read error messages.

1. **`src/justdata/sources/wrap.py`** (Create)

   - **Type / Scope:** Framework-agnostic duck-typed protocol wrapper.
   - **Proposed Changes:**
     - Implement `WrappedRecordSource` and
       `wrap(source, *, keys=None, adapter=None, metadata_fn=None, fingerprint=None, dataset_name=None, split="")` (zero
       projection kwargs, zero `import grain` or `torch`).
     - Validate `__len__` and `__getitem__`; reject setting both `keys` and `adapter` (`ValueError`); if neither is set
       and `source[idx]` is not a `Mapping`, raise `TypeError` directing callers to `keys` or `adapter`; return
       `frozenset(keys) | {"metadata"}` from `record_keys()` when `keys` is set (else `None`).
     - Recursively convert CPU tensor leaves across dicts, lists, and tuples via `.detach().cpu().numpy()`, rejecting
       GPU tensors or `requires_grad=True` with `ValueError`.
     - Never invoke `source[idx]` in `get_record_metadata(idx)`; build `get_record_metadata(idx)` from default identity
       fields `{"dataset": dataset_name, "split": split, "example_id": str(idx)}` overlaid by `metadata_fn(idx)`, and in
       `__getitem__(idx)` overlay any `adapter`-emitted `"metadata"` mapping on top (lowest-to-highest precedence:
       default identity fields < `metadata_fn(idx)` < `adapter` metadata).
     - Reject `fingerprint=""`; elevate unverified children under explicit `fingerprint` while hashing non-`None` child
       digests; yield `"unverified"` when `fingerprint is None` and (`not isinstance(source, RecordSource)` or
       `adapter`/`metadata_fn` is set), else propagate child provenance monotonically.
     - Record `adapter.__qualname__` in `describe_source()`, and expose `child_sources()` and `_source` when wrapping a
       `RecordSource`.

1. **`src/justdata/sources/hf.py`** (Create)

   - **Type / Scope:** Unified Hugging Face Arrow source (`[hf]` extra).
   - **Proposed Changes:**
     - Implement `HFRecordSource` and
       `from_hf(dataset_or_name, *, split=None, config_name=None, revision=None, data_dir=None, dataset_name=None, metadata_columns=None, columns=None, class_to_index=None, drop_unmapped=False)`:
       - Lazily import `datasets` (raising `pip install "justdata[hf]"` `ImportError`), load string repo names into
         `<data_dir>/hf` (raising `ValueError` when `split=None`), and for pre-opened `datasets.Dataset` instances
         default `split` / `dataset_name` from dataset metadata when omitted (explicit non-`None` `split` overrides
         `ds.split` in metadata and digest; `split=""` raises `ValueError`). Expose
         `HFRecordSource.record_keys() -> frozenset(ds.column_names) | {"metadata"}`.
       - Reject `IterableDataset` (`TypeError`), active `with_transform`, any non-`None` `ds.format["type"]` (e.g.,
         `"torch"`, `"tensorflow"`, `"jax"`, `"custom"`, `"pandas"`, `"polars"`, `"arrow"`, `"numpy"`), and
         column-subsetted formats (`ValueError` directing callers to `ds.reset_format()`).
       - Recursively walk `ds.features` (`Features`, `Sequence`, `List`, nested dicts) and cast every `datasets.Image`
         and `datasets.Audio` feature to `decode=False`.
       - Use `_types.py`'s shared columnar leaf `metadata_columns` resolver hashed into `source_digest()` (falling back
         to `SourceProvenance("unverified", None)` if `ds._fingerprint` is `None`) and wrap via `maybe_project`.
       - Map indices through `ds._indices` in `get_record_metadata(idx)` (extracting `filename` via
         `pc.struct_field(..., "path")` without reading binary buffers, with `example_id` from column `"example_id"` or
         `str(idx)`) and stream requested metadata columns indexed in chunks through `ds._indices` in
         `iter_metadata_batches(columns)` without calling `flatten_indices()`.
       - Report `{"datasets": datasets.__version__}` in `backend_versions()`.

1. **`src/justdata/sources/tfds.py`** (Create)

   - **Type / Scope:** Generalized TFDS ArrayRecord source (`[tfds]` extra; sole lazy `tensorflow_datasets` site in
     `src/justdata/`).
   - **Proposed Changes:**
     - Implement `TFDSRecordSource` and
       `from_tfds(dataset_or_dir, *, split, data_dir=None, dataset_name=None, metadata_columns=None, columns=None, class_to_index=None, drop_unmapped=False)`:
       - Lazily import `tensorflow_datasets`; require explicit `split` (`ValueError` on `None`); raise
         `FileNotFoundError` for a nonexistent `os.PathLike` and `ValueError` when both an existing directory
         `dataset_or_dir` and non-`None` `data_dir` are passed; open existing directories via `builder_from_directory`
         and string dataset names via `read_only_builder.builder_from_files(dataset_or_dir, data_dir=data_dir)` (zero
         ArrayRecord FDs opened in `__init__`, exact split-slice length from `builder.info.splits[split].num_examples`,
         defaulting `dataset_name = builder.name` when `None`).
       - Build recursive nested `tfds.decode.SkipDecoding()` decoders across `FeaturesDict` / `Sequence` exclusively for
         `tfds.features.Image` and encoded `tfds.features.Audio(file_format != None)` features (leaving raw-PCM
         `Audio(file_format=None)` decoded by TFDS to NumPy arrays), and lazily open
         `tfds.builder_from_directory(self._builder_dir).as_data_source(split=self._split, decoders=self._decoders)` per
         worker PID on first `__getitem__`.
       - In `__getitem__`, wrap raw `bytes` from every encoded `tfds.features.Audio(file_format != None)` feature (keyed
         by feature path regardless of column name) into
         `{"bytes": raw_bytes, "fallback_sample_rate": int(feature.sample_rate)}` when `feature.sample_rate is not None`
         (or `{"bytes": raw_bytes}` when `None`). For raw-PCM `Audio(file_format=None)` features, pass native
         `int16`/`int32`/`uint8`/`float32` through and treat `dtype=int64` only as signed 16-bit PCM (validating
         `[-32768, 32767]` and casting to `np.int16`, raising `ValueError` outside bounds and directing custom 24/32-bit
         datasets to `wrap(...)`), emitting `{"array": pcm_array, "sampling_rate": int(feature.sample_rate)}` when
         `feature.sample_rate is not None` and `{"array": pcm_array}` when `None` (requiring no new branches in
         `acoustic/host/adapters.py`).
       - Implement leaf `metadata_columns` consistently across `get_record_metadata(idx)` and
         `__getitem__(idx)["metadata"]`: `None` emits identity-only metadata
         `{"dataset": dataset_name, "split": split, "example_id": str(idx)}`; explicit `metadata_columns` reads only
         opted-in scalar fields, decoding `bytes` scalars `<= 256` bytes as UTF-8 `str` (`ValueError` on invalid or
         oversized bytes). Wrap via `maybe_project`.
       - Implement `release_handles()`, omit host-local `data_dir` and display-only `dataset_name` from
         `source_digest()` (hashing
         `(kind="tfds", dataset=builder.name, config, version, split, length, metadata_columns)`), record `ClassLabel`
         names in `describe_source()`, and report `{"tensorflow-datasets": ..., "array-record": ...}` in
         `backend_versions()`.

1. **`src/justdata/sources/uris.py`** & **`src/justdata/sources/EGM.md`** (Create)

   - **Type / Scope:** Modality-neutral catalog URI registration table and package documentation.
   - **Proposed Changes:** Implement `register_builtin_uri_loaders()` (importing only `justdata.core.sources` at
     registration time, registering `hf:` with `?config=`/`?revision=` via `split_uri_options` -> `from_hf` and `tfds:`
     -> `from_tfds` using `register_source_loader(..., exist_ok=True)` with no module boolean flag, and deferring
     optional imports inside loader callables). Author `src/justdata/sources/EGM.md` covering interfaces, DAG
     invariants, firewall rules, provenance, and verification.

#### Top-Level, Loader, and Cross-Modal Entrypoints

1. **`src/justdata/__init__.py`** & **`src/justdata/EGM.md`** (Modify)

   - **Type / Scope:** Top-level lazy package facade and root package documentation.
   - **Proposed Changes:** Add `"sources"` to `bind_lazy_exports(..., submodules=("sources",))` and `__all__`; update
     `src/justdata/EGM.md` for `justdata.sources` and homogeneous `(source, spec, *, split=None, ...)` loader
     signatures.

1. **`src/justdata/jax/loader.py`**, **`src/justdata/jax/prefetch.py`**, **`src/justdata/jax/stats.py`**, &
   **`src/justdata/jax/etl.py`** (Modify)

   - **Type / Scope:** Pure-JAX pipeline loader, `PipelineBundle`, async device prefetcher, replay, feature stats, and
     device ETL.
   - **Proposed Changes:**
     - Type `source: str | RecordSource | Sequence[str] | Sequence[RecordSource]` across `load` and `load_replay_epoch`
       with `(source, spec, *, split=None, loader_options, ...)`; reject mixed URI/`RecordSource` sequences, non-`None`
       `split` with `RecordSource`s, and `split=None` with URIs (`ValueError`).
     - Call `register_builtin_uri_loaders()` in `_resolve_sources()`, route `_is_admitted_inventory()` through
       `walk_record_sources(source)`, and delete superseded `_check_sources_emit_host_keys`.
     - Evaluate `get_source_provenance()` once and record exact `ExecutedConfig["source"]` keys:
       `{"sources": list[str], "splits": list[str], "provenance": ProvenanceMode, "source_digest": str | None, "num_examples": int, "is_admitted_inventory": bool, "descriptors": [describe_source_tree(raw_source)]}`
       (rendering `provenance`, `source_digest`, `num_examples`, and compact tree summary under `[Source]` in
       `PipelineBundle.describe()`).
     - Raise `CacheError("unverified_source_provenance", cache.path, ...)` directly in `_build_bundle()` and
       `ReplayError("unsupported_replay", "unverified_source_provenance", ...)` directly in `load_replay_epoch()`.
     - Validate `get_record_keys()` across schema-transparent combinators (stopping at `ProjectedRecordSource` /
       `WrappedRecordSource`) against `plan.host.required_input_keys`; emit a `loguru` `WARNING` only when an explicitly
       mapped `SchemaProjection.columns` target key on a `ProjectedRecordSource` falls outside
       `plan.host.accepted_input_keys`, logging remaining dropped keys once at `DEBUG`; merge `spec.backend_versions()`
       and `collect_source_backend_versions(raw_source)` (raising `ValueError` on conflicting values) and pass the
       result as `extra=` to `collect_backend_versions(extra=...)`.
     - Run `preflight_worker_source` after cache resolution on `active_source` when `loader_options.num_workers > 0`
       (passing `skip_worker_preflight=True` from `PipelineBundle` into `build_host_iterator` so multi-epoch iteration
       never repeats it), and run it on the raw source inside `iter_canonical_records` on cache misses.
     - Add keyword-only `_compiled_plan: PipelinePlan | None = None` and
       `_extra_source_fields: Mapping[str, Any] | None = None` to `_build_bundle(...)` (used by `load_dense_from_files`
       to eliminate duplicate bundle-assembly plumbing): merge `_extra_source_fields` into `ExecutedConfig["source"]`
       (raising `ValueError` on collisions with canonical keys), and when `cache is not None`, hash `_compiled_plan` via
       `describe_upstream_host_plan` while compiling the cache-hit tail via
       `spec.compile(..., start_cutpoint=resolved_cutpoint)`.
     - Add package-internal helper
       `_load_bundles_for_specs(source, specs: Sequence[PipelineSpec], *, split=None, loader_options, data_dir=None, topology=None, cache=None, sidecar=None, pre_filter=None) -> list[PipelineBundle]`
       (not in `__all__`): return `[]` on empty `specs`; resolve `raw_source`, provenance, `pre_filter`, and
       `collect_source_backend_versions` once; validate `get_record_keys()` once per distinct `required_input_keys`;
       when `cache is not None`, verify all specs share identical
       `(resolved_cutpoint, upstream_stage_plan_json, upstream_backend_versions, froze_stochastic)` (raising
       `ValueError` if any spec diverges) and materialize/open once; run `preflight_worker_source` once on
       `active_source` when `num_workers > 0`; return `list[PipelineBundle]` in 1-to-1 positional order.
     - In `src/justdata/jax/prefetch.py`, add `on_close: Callable[[], None] | None = None` to
       `DevicePrefetcher.__init__` and `_finalize_prefetcher(...)`, invoking `on_close()` unconditionally after
       `thread.join()` and `close_host()` (covering normal exhaustion, early break, exception, and GC finalization). In
       `PipelineBundle.iter_device()`, pass `on_close=functools.partial(release_source_handles, self._source)` whenever
       `track_sidecar` is True (capturing `self._source`, never `DevicePrefetcher`), closing main-process FDs lazily
       reopened by buffered sidecar tracking when `prefetch > 0`.
     - Call `release_source_handles(source)` in `finally:` of `compute_feature_stats` (`src/justdata/jax/stats.py`) and
       `materialize_device_cache` (`src/justdata/jax/etl.py`).

1. **`src/justdata/corruptions.py`** (Modify)

   - **Type / Scope:** Cross-modal corruption dispatch.
   - **Proposed Changes:** Update `create_corruption_datasets` overloads to accept homogeneous
     `source: str | RecordSource | Sequence[str] | Sequence[RecordSource]` with
     `(modality, source, spec, *, split=None, ...)`.

#### Vision Package (`src/justdata/vision/`)

1. **`src/justdata/vision/host/decode.py`** (Modify)

   - **Type / Scope:** Vision bounded host decoding.
   - **Proposed Changes:**
     - Keep `MaskDtype = Literal["uint8", "uint16"]`, declare single-source
       `PngMaskDecodeMode = Literal["uint8", "uint16", "auto"]` and
       `MaskDecodeMode = Literal["uint8", "uint16", "auto", "panoptic"]`, validate runtime values via
       `typing.get_args(...)`, and export `MaskDecodeMode`, `PngMaskDecodeMode`, and `decode_panoptic_mask_payload` in
       `decode.py:__all__`.
     - Add internal `_normalize_mask_dtype(dtype, *, allow_panoptic: bool) -> MaskDecodeMode` normalizing
       `np.uint8`/`np.dtype("uint8") -> "uint8"` and `np.uint16`/`np.dtype("uint16") -> "uint16"` on `decode_mask_png`
       and `decode_mask_payload` (raising `ValueError` listing the allowed modes on unsupported dtypes). Standardize
       `decode_mask_png` (accepting `PngMaskDecodeMode` or `np.uint8`/`np.uint16`/`np.dtype`) and `decode_mask_payload`
       (accepting `MaskDecodeMode` or `np.uint8`/`np.uint16`/`np.dtype`) on default `dtype = "auto"` returning
       contiguous **2-D `[H, W]`** `np.ndarray`s across every mode (squeezing `[H, W, 1]` input arrays to `[H, W]`):
       - `"uint8"` / `"uint16"`: validate `_PNG_SIGNATURE_AND_HEADER_CHUNK` and `_GRAYSCALE_PNG_HEADER` for strict
         8/16-bit grayscale PNGs or range-check integer/`bool` arrays -> `uint8` / `uint16 [H, W]`.
       - `"auto"`: decode 8/16-bit grayscale PNGs and grayscale PIL images to `uint8` or `uint16 [H, W]`; pass
         materialized integer arrays (`uint8`/`uint16`/`int16`/`int32`/`int64`, including negative `ignore_value=-1`)
         through preserving integer dtype as contiguous `[H, W]`; cast `bool` arrays to `uint8 [H, W]`.
       - `"panoptic"`: dispatch to
         `decode_panoptic_mask_payload(value: Any, *, max_bytes: int | None = None, max_dim: int | None = None, max_pixels: int | None = None) -> np.ndarray`,
         decoding COCO RGB/RGBA (`R + 256*G + 65536*B`) or grayscale PNGs and integer arrays to contiguous 2-D
         `int64 [H, W]`.
     - Keep `DecodeVisionImage` dataclass fields unchanged (no `path_key` field) while widening and defaulting
       `mask_dtype: MaskDecodeMode = "auto"` (strict string `MaskDecodeMode` for frozen JSON hashing). In `__call__`,
       unconditionally remove `"path"` via `raw_path = out.pop("path", None)`: decode `raw_path` into
       `out[self.image_key]` when `self.image_key` is absent or `None` (`out[self.image_key]` wins when both are
       non-null), when `raw_path is not None` populate `out["metadata"]["path"]` and `out["metadata"]["filename"]` from
       `raw_path` when absent, and skip mask decoding when `out.get(self.mask_key) is None`.
     - Tighten `normalize_rgb_array` to raise `ValueError` on `NaN`/`Inf`, `< 0.0`, or `> 255.0`.
     - Delete `NormalizeVisionRecord` (in Slice 3 alongside `vision/host/__init__.py` and
       `tests/test_vision_host_auto_augment.py`).

1. **`src/justdata/vision/specs.py`** (Modify)

   - **Type / Scope:** Vision declarative specs and `HostStage` compilation.
   - **Proposed Changes:**
     - Prepend `SelectInputKeys(...)` at `HostStage.preprocess[0]` on full (`start_cutpoint is None`) plans with exact
       sorted accepted key tuples and `required_input_keys`:
       - `VisionClassificationSpec`: accepted `("image", "label", "metadata", "path")`; required `(("image", "path"),)`
         (never requiring `"label"`, matching `AudioPreset`, `VisionSegmentationSpec`, and unlabeled WILDS / folder
         splits).
       - `VisionDINOv2Spec`: accepted `("image", "metadata", "path")` (replacing `_DropKeysTransform(("label",))`);
         required `(("image", "path"),)`.
       - `VisionSegmentationSpec`: accepted `("annotation_valid_mask", "image", "mask", "metadata", "path")`; required
         `(("image", "path"),)` (never requiring `"mask"`).
       - `VisionPanopticSpec`: accepted
         `("annotation_valid_mask", "image", "metadata", "panoptic_mask", "path", "segments")`; required
         `(("image", "path"), ("panoptic_mask",), ("segments",))`.
     - Wire `DecodeVisionImage(mask_key="mask", mask_dtype="auto")` in `VisionSegmentationSpec._build_host_stage` (both
       recorded and non-recorded) and `DecodeVisionImage(mask_key="panoptic_mask", mask_dtype="panoptic")` in
       `VisionPanopticSpec._build_host_stage` with zero new fields on `Vision*Spec` dataclasses (all 20 pinned
       `preset_hash()` digests unchanged).

1. **`src/justdata/vision/host/geometry.py`** & **`src/justdata/vision/pipelines.py`** (Modify)

   - **Type / Scope:** Vision dense geometry and dense-file pipeline helpers.
   - **Proposed Changes:**
     - Refactor `geometry.py:read_original_mask` to delegate to `decode.py`'s unified grayscale-auto and panoptic PNG
       decoders.
     - Keep `DenseGeometryTransform` (`geometry.py`) pure geometry (unchanged fields, zero decoding calls, zero
       `describe_upstream_host_plan()` drift). Add frozen `HostTransform` dataclass
       `DecodeAndDenseGeometryTransform(decode_op: DecodeVisionImage, geometry_op: DenseGeometryTransform)` (exported in
       `geometry.py:__all__`) exposing `@property record_seeds`, and rebase
       `dense_views_from_files(..., mask_dtype="auto")` (normalizing `np.uint8`/`np.uint16`/`np.dtype` via
       `decode.py:_normalize_mask_dtype`) onto `from_columns(..., allow_symlinks=True)` returning
       `(TabularRecordSource, DecodeAndDenseGeometryTransform(...))` (preserving `example_id = str(idx)`, pickling,
       `.record_seeds`, and direct `transform(source[i], None)` calls).
     - Update `load_dense_from_files` (`pipelines.py`) to default `mask_dtype="auto"` (mapping `None -> "auto"` and
       normalizing `np.uint8`/`np.uint16`/`np.dtype` via `_normalize_mask_dtype` across both `seeds=None` and
       `seeds=[...]`), construct its `TabularRecordSource` directly via `from_columns(..., allow_symlinks=True)`, and
       delegate all three branches through `justdata.jax.loader` (deleting the duplicate `_assemble_pipeline_bundle`
       plumbing; zero main-process file opens, single worker decode, and `mask_dtype` hashed into
       `describe_upstream_host_plan()`):
       - `seeds is None and resolved_mode == "auto"`: call `load(source, spec, ...)` directly with the unmodified
         `VisionSegmentationSpec`.
       - `seeds is None and resolved_mode != "auto"`: compile `spec.compile(resolved_options.mode, ...)` and replace
         only the `DecodeVisionImage` op in `host.preprocess` with
         `DecodeVisionImage(mask_key="mask" if mask_paths is not None else None, mask_dtype=resolved_mode)` (preserving
         `SelectInputKeys`, `required_input_keys`, and train `HostStage.augment` placement so
         `CachePolicy(cutpoint="auto")` selects `"host_preprocessed"`), then call
         `_build_bundle(..., _compiled_plan=custom_plan)`.
       - `seeds is not None`: retain `cache is not None -> ValueError`; build `seeded_plan` from `train_plan`,
         preserving `train_plan.host.preprocess[0]` (`SelectInputKeys`) and `train_plan.host.required_input_keys`,
         setting
         `HostStage.preprocess = (SelectInputKeys(...), DecodeVisionImage(mask_key=..., mask_dtype=resolved_mode), ValidateDenseSample(...), DenseGeometryTransform(record_seeds=...), optional SemanticTargetsTransform)`
         (preserving `ValidateDenseSample`'s `uint8`/`uint16` dtype-preserving contract) with `augment=()`, and call
         `_build_bundle(..., _compiled_plan=seeded_plan, _extra_source_fields={"record_seeds_sha256": canonical_config_sha256(geometry_op.record_seeds)})`.

1. **`src/justdata/vision/minic.py`** & **`src/justdata/vision/eval_buckets.py`** (Modify)

   - **Type / Scope:** Vision corruption and bucketed evaluation helpers.
   - **Proposed Changes:** Update `create_minic_datasets` and `load_bucketed_eval` to homogeneous
     `(source, spec, *, split=None, ...)`; update `CorruptedVisionSpec.compile` to use
     `dataclasses.replace(base_plan.host, augment=(transform, *base_plan.host.augment))`; delegate the corruption loop
     in `create_minic_datasets` to `justdata.jax.loader._load_bundles_for_specs(...)` (`N× -> 1×`; `19× -> 1×` for full
     Mini-C); call `release_source_handles(raw_source)` in `finally:` of `load_bucketed_eval`.

1. **`src/justdata/vision/datasets.py`**, **`src/justdata/vision/host/sources/zenodo.py`**, &
   **`src/justdata/vision/host/sources/wilds.py`** (Modify)

   - **Type / Scope:** Vision URI registrations and domain benchmark sources.
   - **Proposed Changes:**
     - In `datasets.py`, replace vision-local `hf:` and `tfds:` registrations with `register_builtin_uri_loaders()`
       (keeping `zenodo:` and `wilds:` and removing the URI-prefix `"zenodo:"` entry from `DATASET_REGISTRY`).
     - In `zenodo.py`, import `source_cache_dir` directly from `justdata.core.sources`, retain
       `_imagefolder_class_to_label(root)`, compose directory scanning over
       `from_folder(..., layout="class_folders", classes=sorted(class_to_label), extensions=sorted(_IMAGE_EXTENSIONS))`,
       validate/translate `from_folder`'s unknown-class and 0-file `ValueError`s to preserve
       `f"Zenodo ImageFolder split {split!r} contains classes absent from the archive-wide vocabulary: {names}."` and
       `f"Zenodo ImageFolder split {split!r} has no images."`, run eager `_validate_image_file(path)` over scanned
       paths, and preserve direct `source[idx]["image"]` decoding, archive-checksum digests, archive metadata
       (`record_id`, `archive`, `class_name`, `class_index`), and all archive security guards.
     - In `wilds.py`, import `source_cache_dir` directly from `justdata.core.sources`, retain main-process isolation,
       `full_idxs`, split guards, and nested WILDS dicts (without `ColumnarMetadataSource`), and add `provenance()`,
       `describe_source()`, and `record_keys()` (returning `frozenset({"image", "metadata"})` when
       `self._labels is None` and `frozenset({"image", "label", "metadata"})` otherwise).

1. **`src/justdata/vision/host/__init__.py`**, **`src/justdata/vision/host/sources/__init__.py`** (Modify), and
   **`src/justdata/vision/host/sources/{files,hf,tfds}.py`** (Delete)

   - **Type / Scope:** Vision host lazy facades and legacy source removal.
   - **Proposed Changes:**
     - In `src/justdata/vision/host/__init__.py`, remove `NormalizeVisionRecord` and add lazy re-exports
       (`TYPE_CHECKING`, `_SUBMODULE_EXPORTS`, `__all__`) for `MaskDecodeMode`, `PngMaskDecodeMode`, and
       `decode_panoptic_mask_payload` (Slice 3) and `DecodeAndDenseGeometryTransform` (Slice 4).
     - Delete `src/justdata/vision/host/sources/files.py`, `src/justdata/vision/host/sources/hf.py`, and
       `src/justdata/vision/host/sources/tfds.py` (zero shims); in `src/justdata/vision/host/sources/__init__.py` (Slice
       4), remove deleted-module exports, remove the redundant `source_cache_dir` re-export, and delete the orphaned
       `_normalize_scalar_int_label` helper and eager `import numpy as np`; retain `wilds` and `zenodo`.

#### Acoustic Package (`src/justdata/acoustic/`)

1. **`src/justdata/acoustic/schema.py`** & **`src/justdata/acoustic/presets.py`** (Modify)

   - **Type / Scope:** Canonical acoustic schema constants and preset definitions.
   - **Proposed Changes:** Move canonical `AST_MIX_WAVEFORM`, `AST_MIX_LABEL`, and `AST_MIX_LAMBDA` key constants from
     `presets.py` into `schema.py` (re-exporting in `presets.py` so `src/justdata/acoustic/device/compat/ast.py`
     continues importing via `presets.py` unchanged) so `configs.py` references them without circular imports.

1. **`src/justdata/acoustic/host/decoding.py`** & **`src/justdata/acoustic/host/adapters.py`** (Modify)

   - **Type / Scope:** Acoustic bounded host decoding and shared sample adapter path.
   - **Proposed Changes:**
     - Add
       `AudioDecoder.decode_window(self, payload: Any, *, start_time: float | None = None, end_time: float | None = None, fallback_sample_rate: int | None = None, format_hint: str | None = None, source: str = "audio") -> tuple[np.ndarray, np.int32]`:
       - Validate `(start_time, end_time)` in seconds via one shared validator: reject `bool`/non-numeric with
         `TypeError`; reject `NaN`/`±Inf`/negative/inverted/zero-width-positive windows with `ValueError`; treat
         `(None, None)`, `(0.0, 0.0)`, `(0.0, None)`, and `(None, 0.0)` as full-clip sentinels; normalize
         `(None, end > 0)` to `(0.0, end)`; support half-open `(start > 0, None)`.
       - Payload dispatch: unwrap `Mapping` payloads (`"bytes"` -> encoded bytes, else `"path"` -> file path, else
         `ValueError`, matching `decode_payload`); full-clip sentinels delegate file paths directly to
         `self.decode_file(path, fallback_sample_rate=fallback_sample_rate, format_hint=format_hint, source=source)`
         (preserving `tests/acoustic/test_source_target_builders.py`) and bytes payloads directly to
         `self.decode_bytes(...)`; windowed `bytes`/`bytearray`/`memoryview` payloads wrap `io.BytesIO` on the same
         bounded-seek `soundfile`/PyAV path; non-encoded payloads raise `TypeError` (in-memory arrays stay on
         `_decode_or_get_waveform`'s array branch + `slice_waveform_window`).
       - Convert seconds via `int(round(t * sample_rate))`, clamping `[start_frame, end_frame]` to `[0, total_frames]`
         (returning contiguous `(0, channels)` `float32` after applying `self._apply_desired_channels(...)` when
         `start_frame >= total_frames`).
       - In `soundfile` decoding, check requested window frames against `self.max_samples` (rather than full-file
         `header_frames`), seek to `start_frame`, and read at most the window frames.
       - In PyAV decoding, demux only the selected audio stream while discarding non-selected streams, align via frame
         PTS with sample-counter fallback when PTS is `None`, and raise `ValueError` if discarded pre-roll exceeds
         `min(_MAX_DECODED_AUDIO_SAMPLES, max(self.max_samples, 2_000_000))` or `kept_samples > self.max_samples`.
     - Update `adapters.py:_decode_or_get_waveform` to accept `start_time`/`end_time`, extract declared `payload_sr`
       solely from `"sampling_rate"` and `fallback_sr` from `"fallback_sample_rate"` on encoded `"audio"` mappings,
       route encoded payloads through
       `AudioDecoder.decode_window(..., fallback_sample_rate=payload_sr if payload_sr is not None else fallback_sr)` (so
       container header rates stay authoritative and `fallback_sample_rate` is never passed into `_resolve_sample_rate`
       as a declared rate), and return the 5-tuple
       `(waveform, decoded_sr, payload_sr, detected_layout, already_windowed: bool)`.
     - Update `adapt_acoustic_sample` to call `slice_waveform_window` only when `not already_windowed` (preventing
       double-slicing); update `slice_waveform_window` to use the shared window validator and clamping; raise
       `ValueError` in `to_float32_waveform` on unsupported integer dtypes (including unscaled `int64`).

1. **`src/justdata/acoustic/host/preprocessing.py`** & **`src/justdata/acoustic/configs.py`** (Modify)

   - **Type / Scope:** Acoustic waveform preprocessing transform and preset compilation.
   - **Proposed Changes:**
     - Update `PreprocessWaveformTransform.__call__` to forward `start_time`/`end_time` into `_decode_or_get_waveform`,
       invoke `slice_waveform_window` when `not already_windowed` (handling in-memory waveforms identically), preserve
       unconditional metadata writes (`ORIGINAL_SAMPLE_RATE`, `"original_duration"`, `"num_channels"`,
       `"channel_strategy"`, `DURATION`), copy `START_TIME`/`END_TIME` as `float` into `metadata` when non-`None` and
       absent, resolve `raw_path` from `sample.get(PATH)` (falling back to `audio["path"]` when `audio` is a `Mapping`)
       and when `raw_path is not None` populate `metadata[PATH]` and `metadata[FILENAME] = Path(raw_path).name` when
       absent, and exclude
       `{AUDIO, WAVEFORM, PATH, START_TIME, END_TIME, SAMPLE_RATE, "sampling_rate", ORIGINAL_SAMPLE_RATE, DURATION, METADATA}`
       from raw pass-through copying (re-emitting canonical `WAVEFORM`, `SAMPLE_RATE`, `DURATION`, `METADATA`).
     - Normalize optional `sample["label"]` in `PreprocessWaveformTransform.__call__` (with one uniform rule that any
       non-finite floating-point value raises `ValueError`):
       - absent or `None`: omit `"label"`.
       - scalar `int`/`np.integer` (excluding `bool`/`np.bool_`): 0-D `np.int64`.
       - scalar `float`/`np.floating`: 0-D `np.float32` (`ValueError` if non-finite).
       - `np.ndarray`: integer -> contiguous `np.int64`; floating -> contiguous `np.float32` (`ValueError` if any
         element is non-finite); `bool`, string, bytes, or `object` -> `TypeError`.
       - 1-D `list`/`tuple`: empty -> `np.empty((0,), dtype=np.int64)`; all strict `int` (excluding `bool`) -> 1-D
         `np.int64`; numeric containing `float` (excluding `bool`) -> 1-D `np.float32` (`ValueError` if non-finite);
         nested or non-numeric elements -> `TypeError`.
       - all other types (including `bool`, `str`, `bytes`): `TypeError` (directing string labels to
         `project(..., class_to_index=...)`).
     - Update `AudioPreset.compile` (`configs.py`) to prepend `SelectInputKeys(tuple(sorted((*base_keys, *ast_keys))))`
       at `HostStage.preprocess[0]` on `start_cutpoint is None` plans—where
       `base_keys = ("audio", "duration", "end_time", "label", "metadata", "original_sample_rate", "path", "sample_rate", "sampling_rate", "start_time", "waveform")`
       and `ast_keys = (AST_MIX_LABEL, AST_MIX_LAMBDA, AST_MIX_WAVEFORM)` on `ast_kaldi_fbank` presets across both train
       and eval (placing `"ast_mix_*"` ahead of `"audio"` in sorted order)—and set
       `HostStage.required_input_keys = (("waveform", "audio", "path"),)` with zero new fields on `AudioPreset` (all 27
       pinned `preset_hash()` digests unchanged).

1. **`src/justdata/acoustic/corruptions.py`**, **`src/justdata/acoustic/dcase2025.py`**, &
   **`src/justdata/acoustic/stats.py`** (Modify)

   - **Type / Scope:** Acoustic corruption builder, DCASE helper entrypoints, and split-leakage validation.
   - **Proposed Changes:**
     - **Signature & `CorruptedAudioSpec`:** Update `create_audio_corruption_datasets` to homogeneous
       `(source, spec, *, split=None, ...)`; update `CorruptedAudioSpec.compile` to use
       `dataclasses.replace(base_plan.host, augment=(transform, *base_plan.host.augment))`.
     - **Shared sweep setup:** Delegate the waveform corruption loop in `create_audio_corruption_datasets` to
       `justdata.jax.loader._load_bundles_for_specs(...)`.
     - **Spectrogram base cache (`_materialize_spectrogram_base`):** Raise
       `CacheError("unverified_source_provenance", cache.path, ...)` when provenance is `"unverified"`; merge
       `spec.backend_versions()` with `collect_source_backend_versions(raw_source)` and pass as `extra=` to
       `collect_backend_versions(extra=...)`; validate `get_record_keys()`; release handles via
       `release_source_handles(raw_source)` in `finally:`; update the cached `load(cached_store, wrapped_spec, ...)`
       call (removing positional `split`).
     - Keep `make_source_dataset` / `make_target_dataset` public signatures in `acoustic/dcase2025.py` unchanged and
       update only `_make_dcase_bundle`'s internal `load(dataset, resolved_spec, split=split, ...)` call.
     - In `acoustic/stats.py`, route `_iter_underlying_sources()` through `walk_record_sources(bundle._source)`, remove
       the early `return` on non-empty `splits` in `_validate_bundle_splits()`, and recursively check
       `ExecutedConfig["source"]["descriptors"]` nodes where `descriptor.get("kind") == "dcase2025_task1"` so cached
       pre-built `DCASE2025RecordSource` bundles still enforce `SplitLeakageError`.

1. **`src/justdata/acoustic/datasets.py`** & **`src/justdata/acoustic/host/sources/dcase2025.py`** (Modify)

   - **Type / Scope:** Acoustic URI registrations and DCASE 2025 Task 1 benchmark source.
   - **Proposed Changes:**
     - In `datasets.py`, remove `hf_audio:` and `local_audio:` registrations and call `register_builtin_uri_loaders()`
       alongside `dcase2025:` and `dcase2025_task1`.
     - In `dcase2025.py` (upon deleting `_manifests.py`), read manifest files via
       `from_manifest(manifest_path, split=None, split_column=None, path_columns=(), string_columns=...)` pinning all
       header columns except `start_time`/`end_time` to `pa.string()` (preserving leading-zero DCASE IDs); inline
       DCASE's `("split", "subset", "partition")` uniform-split check and `manifest_path.parent` -> `data_dir`
       audio-path fallback.
     - Back the index with `TabularRecordSource` (removing the legacy `.records` property), implement `provenance()`,
       `record_keys()`, and `ColumnarMetadataSource`, emit `sample["metadata"]` in both `decode_audio=True` and
       `decode_audio=False` modes, and route `decode_audio=True` through `AudioDecoder.decode_window` +
       `infer_duration`.
     - Compute `DCASE2025RecordSource.source_digest()` by hashing manifest file SHA-256 +
       `(dataset, split, length, decode_audio)` when `manifest_path is not None`, falling back to the backing
       `TabularRecordSource` structural digest when `manifest_path is None`; emit
       `{"kind": "dcase2025_task1", "dataset": ..., "split": ...}` in `describe_source()`; preserve `SplitLeakageError`,
       `allow_stats_on_split`, `assert_stats_allowed`, and filename-token parsers.

1. **`src/justdata/acoustic/host/sources/__init__.py`**, **`src/justdata/acoustic/host/__init__.py`** (Modify), and
   **`src/justdata/acoustic/host/sources/{hf,local,_manifests}.py`** (Delete)

   - **Type / Scope:** Acoustic host lazy facades and legacy source removal.
   - **Proposed Changes:** Delete `src/justdata/acoustic/host/sources/hf.py`,
     `src/justdata/acoustic/host/sources/local.py`, and `src/justdata/acoustic/host/sources/_manifests.py` (zero shims);
     in `src/justdata/acoustic/host/sources/__init__.py`, remove exports for deleted modules and symmetrically remove
     the redundant `source_cache_dir` re-export (matching `vision/host/sources/__init__.py`); retain `dcase2025` and
     `_dcase`.

#### Packaging, CI, Lint, and Firewall

1. **`pyproject.toml`** & **`uv.lock`** (Modify)

   - **Type / Scope:** Package metadata, optional extras, type-check allowlist, pytest markers, and pinned lockfile.
   - **Proposed Changes:**
     - Pin `pyarrow>=18.0.0` in default dependencies (zero new default packages) and bump
       `array-record>=0.9.0; sys_platform != 'win32'` under `[tfds]`.
     - Add `"tensorflow_datasets.**"` and `"datasets.**"` to `[tool.ty.analysis].allowed-unresolved-imports`.
     - Register `optional_sources` and `live_sources` pytest markers, set
       `addopts = ["-m", "not golden and not live_sources"]`, and keep `src/justdata/sources/**` out of
       `[tool.ruff.lint.per-file-ignores]` so it inherits global `TID251` rules.
     - Regenerate `uv.lock` via `jj restore uv.lock` followed by `"$UVX" uv@0.11.16 lock` (using `AGENTS.md`'s
       `UVX=$(devenv shell -- sh -c 'command -v uvx' | tail -1)` sequence).

1. **`tests/test_import_firewall.py`**, **`tests/test_modalities.py`**, **`tests/doctor/test_lint.sh`**, &
   **`tests/doctor/test_package_support.sh`** (Modify)

   - **Type / Scope:** Static AST/Ruff import firewall, core boundary checks, and fresh-venv extras isolation probes.
   - **Proposed Changes:**
     - In `tests/test_import_firewall.py`, add `src/justdata/sources/` to `test_static_ast_host_firewall`, add a
       `SRC_JUSTDATA_DIR / "sources"` walk in `test_core_acyclic_from_jax_and_modalities` forbidding imports of
       `("justdata.jax", "justdata.vision", "justdata.acoustic")`, update `OPTIONAL_LAZY_TFDS_MODULE` to
       `"src/justdata/sources/tfds.py"`, add `"sources"` to `test_top_level_lazy_exports_resolve_cleanly`, probe
       `justdata.sources` (confirming `hf:`/`tfds:` registration with zero `pyarrow`/`datasets`/`tensorflow_datasets`
       imports) and `justdata.sources.hf`, remove deleted legacy `hf` subprocess probes, and assert `justdata.core`
       never imports `justdata.sources`.
     - In `tests/test_modalities.py`, add `"justdata.sources"` to `forbidden_prefixes` in
       `test_core_has_no_vision_acoustic_jax_or_legacy_framework_imports`.
     - In `tests/doctor/test_lint.sh`, add `src/justdata/sources/_firewall_probe.py` to the `TID251` rejection loop.
     - In `tests/doctor/test_package_support.sh`, extend the extras loop to `base vision acoustic hf tfds`; assert
       `importlib.util.find_spec(...) is None` for `tensorflow`, `torch`, and `torchcodec`; assert `jax`, `jaxlib`,
       `scipy`, and `grain` remain absent from `sys.modules` on host package import; in `[tfds]`, assert
       `justdata.sources` / `justdata.sources.tfds` import isolation *before* exercising `read_only_builder` +
       `tfds.decode.SkipDecoding()` and assert `tensorflow not in sys.modules` afterward.

1. **`.gitlab-ci.yml`** (Modify)

   - **Type / Scope:** CI pipeline definition.
   - **Proposed Changes:**
     - Pin both new jobs to `.gitlab-ci.yml`'s existing digest
       `ghcr.io/astral-sh/uv:0.11.16-python3.12-trixie-slim@sha256:438bad5bb636f6cc60765ed25f294c74dd896e6d14b2093c3467a37b5d03a78a`.
     - Add an offline, `torch`-free `sources-optional` job running
       `JUSTDATA_REQUIRE_OPTIONAL_SOURCES=1 uv run --locked --extra vision --extra acoustic --extra hf --extra tfds pytest tests/sources/test_hf_source.py tests/sources/test_tfds_source.py tests/sources/test_realistic_datasets.py`,
       and add `sources-optional` to `build:distribution.needs`.
     - Add a non-gating `live-sources` job (`when: manual` + weekly scheduled trigger, `allow_failure: true`, excluded
       from `build:distribution.needs`) running
       `uv run --locked --extra vision --extra acoustic --extra hf pytest -o addopts= -m live_sources`.

#### New Source Tests (`tests/sources/`)

1. **`tests/sources/test_tabular_sources.py`** (Create)

   - **Test Scenarios:**
     - `from_folder`: 8-param signature, `layout="auto"` pass/reject, `DEFAULT_MEDIA_EXTENSIONS` vs. `"all"` and caller
       extension normalization, sibling split discovery, explicit `classes`, `root`-relative `example_id`, symlink
       guards.
     - `from_manifest`: hardened CSV/TSV (`.tab`) typing/nulls/booleans/0-byte vs. 0-row split, streaming JSONL
       (`> 1 MiB` lines, type-promotion lattice, multi-label lists), split errors, inferred `path_columns`, `example_id`
       fallback.
     - `from_records` / `from_columns` / `from_arrow_table`: `O(log num_chunks)` zero-boxing list-to-NumPy extraction,
       `base_dir=None` vs. set containment, unconditional symlink guard, leaf `metadata_columns` (reserved-key auto-skip
       vs. pre-skip rename, binary opt-in `<= 256 B` UTF-8), spawn-RAM warning, memoized vs. `stat_assets=True` digests.
     - `filters.py`: Arrow filter type-safety matrix (`int8`..`uint64`, `float16`/`float32`, `dictionary`,
       `string_view`, `null`) and streaming `groupby_metadata` across `ConcatRecordSource` and `IndexedRecordSource`.

1. **`tests/sources/test_arrow_sources.py`** (Create)

   - **Test Scenarios:**
     - PyArrow C++ open-time indexing on non-uniform batches (`mmap=True`, `mmap=False` scalar-column pruning verified
       via byte-counting `pa.PythonFile`, scalar-free fallback, 0-row shards) and zero-boxing numeric list extraction.
     - IPC stream rejection, v2/v1 store redirect, `mmap=False` + `drop_unmapped=True` local `included_fields` pruning
       (surviving `MetadataFilter` and `ConcatRecordSource`, unchanged leaf `source_digest()`) and empty-projection
       guard.
     - Handle lifecycle: `release_handles()` zero-FD checks after `load()`, `MetadataFilter`, `groupby_metadata`,
       `HostBatchIterator.close()`, `iter_device(prefetch=2)` with an attached `MetadataSidecar` (normal exhaustion,
       early break, and error teardown), `load_bucketed_eval`, `compute_feature_stats`, and `materialize_device_cache`,
       plus handle preservation across `build_host_iterator(..., return_host_tracking=True)`.
     - Portable footer digest vs. `stat_assets=True`, `num_workers=2` spawn workers, and shard-attributed
       `HostWorkerError`.

1. **`tests/sources/test_wrap_and_provenance.py`** (Create)

   - **Test Scenarios:**
     - 7-param `wrap(...)` + post-hoc `project(wrap(...))`, mutual exclusion of `keys` vs. `adapter`, mock Grain
       `ArrayRecordReader`/`bagz.Reader`, nested CPU tensor stubs (GPU/`requires_grad` rejection), and
       `normalize_rgb_array` float-range errors.
     - Uniform post-cache Protocol 5 `preflight_worker_source` (closures, spawn-RAM warnings including large
       `AdmittedInventory.report`, mixed `ConcatRecordSource([from_folder(...), wrap(torch_ds)])`,
       `num_workers=0`-warmed cache hit succeeding at `num_workers=4`, preflight before `/dev/shm` probe,
       single-execution multi-epoch cadence) and post-read/post-transform worker `assert_worker_isolation()`.
     - `WrappedRecordSource` provenance cases, empty `fingerprint=""` rejection, and monotonic provenance across
       combinators, `CachePolicy`, `load_replay_epoch`, and spectrogram corruption caching.

1. **`tests/sources/test_projection_and_preflight.py`** (Create)

   - **Test Scenarios:**
     - 3-field `SchemaProjection` (`drop_unmapped=False` vs. `True`, eager missing-column and target-collision checks,
       `class_to_index` on `str`, sequences, NumPy string arrays, unlabeled rows, and invalid types).
     - Homogeneous `source` sequence rejection of mixed `[uri, RecordSource]` lists, targeted `WARNING` on unconsumed
       explicit `columns` targets vs. `DEBUG` on unmapped scalar columns, and `SelectInputKeys` across `iter_host`,
       `iter_device`, `iter_ready`, `CachePolicy`, and corruptions (preserving `AST_MIX_*` in sorted order and
       `annotation_valid_mask`, serializing via `to_dict()` in `describe_upstream_host_plan()`).
     - Eager `hf:`/`tfds:` registration via `exist_ok=True` on JAX-free import, unified `hf:` URI resolution across
       vision and acoustic, removed `hf_audio:`/`local_audio:`/`?image_column` error diagnostics, `walk_record_sources`
       blocking `pre_filter` on wrapped `AdmittedInventory`, cached DCASE `SplitLeakageError` via `ExecutedConfig`
       descriptors (with non-DCASE descriptor guard), `_load_bundles_for_specs` 1× startup I/O across
       duplicate-preserving multi-corruption calls, and `ExecutedConfig["source"]` / `PipelineBundle.describe()` /
       `backend_versions`.

1. **`tests/sources/test_hf_source.py`** & **`tests/sources/test_tfds_source.py`** (Create)

   - **Test Scenarios (Slice 2 direct `from_hf(...)` / `from_tfds(...)` `RecordSource` APIs):**
     - `test_hf_source.py`: direct `from_hf(...)` across vision and acoustic datasets (zero `torchcodec`), recursive
       `decode=False`, leaf `metadata_columns`, `ds._indices` alignment across
       `.select()`/`.filter()`/`.shard()`/`.train_test_split()`, non-default/column-subsetted format rejection,
       `ds._fingerprint is None -> unverified`, `split=None` error, `<data_dir>/hf`, `record_keys()`, and
       `backend_versions`.
     - `test_tfds_source.py`: zero-FD metadata-only init, lazy `builder_from_directory` reopen (including split slices),
       recursive `SkipDecoding()` scoped to `Image` and encoded `Audio(file_format != None)`, encoded-audio raw-`bytes`
       dict wrapping with `fallback_sample_rate`, raw-PCM `Audio(file_format=None)` emitting
       `{"array", "sampling_rate"}` / `{"array"}` (native dtypes, validated `int64` -> `np.int16`, out-of-range
       `ValueError`), leaf `metadata_columns` (including `<= 256 B` UTF-8 `bytes` IDs), `release_handles()`,
       `data_dir`-free digest, `ClassLabel` in `describe_source()`, `backend_versions`, and a
       `@pytest.mark.optional_sources` hermetic local ArrayRecord roundtrip (using `pytest.importorskip` locally and
       failing if `JUSTDATA_REQUIRE_OPTIONAL_SOURCES=1` is set).

1. **`tests/sources/test_host_decode_handoff.py`** (Create)

   - **Test Scenarios (Slice 4 end-to-end host decode handoff):**
     - `DecodeVisionImage` unconditional `"path"` pop/fallback (both `"image"`-absent and both-present cases), unified
       2-D `[H, W]` output across `mask_dtype` modes (`"auto"`, `"uint8"`, `"uint16"`, `"panoptic"`, `mask=None`, and
       `np.uint8`/`np.uint16` normalization), pure `DenseGeometryTransform`, `DecodeAndDenseGeometryTransform`
       pickling/`.record_seeds`/direct call, and `load_dense_from_files` routing both `seeds=[...]` and
       explicit-`mask_dtype` `seeds=None` (including `CachePolicy(cutpoint="auto")`) through `_build_bundle` with zero
       main-process opens and `mask_dtype` hashed into `describe_upstream_host_plan()`.
     - `read_original_mask` parity, `DCASE2025RecordSource(decode_audio=True/False)` + leading-zero CSV preservation +
       `manifest_path=None` digest, `AudioDecoder.decode_window` single-pass slicing across both `adapt_acoustic_sample`
       and `PreprocessWaveformTransform` (encoded and in-memory waveforms, full-clip `decode_file` delegation,
       `(None, end > 0)` normalization, window-scoped `soundfile` budgets, PyAV pre-roll discard ceiling), end-to-end
       `from_hf`/`from_tfds` multi-label acoustic normalization and `fallback_sample_rate` handoff, `sample["label"]`
       normalization table, and zero raw transport key leakage into `iter_device()` or `CachePolicy`.

1. **`tests/sources/test_realistic_datasets.py`** & **`tests/sources/test_live_sources.py`** (Create)

   - **Test Scenarios:**
     - `test_realistic_datasets.py`: Offline realistic-dataset matrix (`< 10 MiB` temp disk) modeled on ImageNet
       (`from_folder` with missing-synset `val`), CIFAR-10 (`from_hf`, TFDS with opted-in `bytes` ID, `from_arrow`,
       `from_arrow_table(pq.read_table)`, `wrap`), COCO/LaRS (semantic, panoptic, mask-free eval), ESC-50 & Speech
       Commands (folders, manifests with filters/windows, HF audio, TFDS encoded + raw-PCM `int64` audio), AudioSet
       multi-label JSONL, and wrapped `ArrayRecordReader`/`bagz.Reader`.
     - `test_live_sources.py`: `@pytest.mark.live_sources` checks enforcing `<= 120 s` per test via `signal.alarm(120)`
       \+ `socket.setdefaulttimeout(120)` and `<= 256 MiB` temp cache ceiling via recursive `tmp_path` scan over
       `from_hf("uoft-cs/cifar10", split="test[:16]", columns={"image": "img"})`,
       `from_hf("hf-internal-testing/librispeech_asr_dummy", config_name="clean", split="validation[:8]")` (asserting
       zero `torchcodec`), and optional env-gated `JUSTDATA_LIVE_ZENODO_URI`.

#### Existing Tests, Benchmarks, Examples, and Documentation

1. **Legacy modality source tests** (Delete)

   - **Exact Paths:** `tests/test_vision_hf_sources.py`, `tests/acoustic/test_sources_hf.py`,
     `tests/acoustic/test_sources_local.py`.
   - **Proposed Changes:** Delete (coverage migrated and expanded into `tests/sources/`).

1. **Existing test suites** (Modify)

   - **Exact Paths:** `tests/test_loader.py`, `tests/test_loader_nested_metadata.py`, `tests/test_replay.py`,
     `tests/test_cache_execution.py`, `tests/test_corruptions.py`, `tests/test_executed_config.py`,
     `tests/test_finalization.py`, `tests/test_identity_sidecars.py`, `tests/test_inventory.py`,
     `tests/test_classification.py`, `tests/test_cross_modal_parity.py`, `tests/test_device_prefetch_sharding.py`,
     `tests/test_pipeline_contracts.py`, `tests/test_pipelines.py`, `tests/test_segmentation.py`,
     `tests/test_segmentation_presets.py`, `tests/test_dense_geometry.py`, `tests/test_lars_local_example.py`,
     `tests/test_materialized_sources.py`, `tests/test_source_cache_paths.py`, `tests/test_vision_host_auto_augment.py`,
     `tests/test_vision_preset_contracts.py`, `tests/test_vision_wilds_sources.py`,
     `tests/test_vision_zenodo_sources.py`, `tests/acoustic/test_acoustic_registry.py`,
     `tests/acoustic/test_ast_pipeline.py`, `tests/acoustic/test_audio_corruption_datasets.py`,
     `tests/acoustic/test_batch_mixup.py`, `tests/acoustic/test_batching.py`, `tests/acoustic/test_decoding.py`,
     `tests/acoustic/test_eval_views.py`, `tests/acoustic/test_feature_stats.py`,
     `tests/acoustic/test_golden_ast_frontend.py`, `tests/acoustic/test_golden_ced_frontend.py`,
     `tests/acoustic/test_golden_efficientat_frontend.py`, `tests/acoustic/test_golden_panns_frontend.py`,
     `tests/acoustic/test_golden_passt_frontend.py`, `tests/acoustic/test_manifest_formats.py`,
     `tests/acoustic/test_model_presets.py`, `tests/acoustic/test_pipeline_contracts.py`,
     `tests/acoustic/test_source_target_builders.py`.
   - **Proposed Changes:**
     - **Loader & golden call sites (Slice 4):** Update `load` / `load_replay_epoch` / corruption call sites (including
       all five `tests/acoustic/test_golden_*_frontend.py` modules: `load(source, None, spec, ...)` ->
       `load(source, spec, ...)`), `ExecutedConfig["source"]` assertions, eager `hf:`/`tfds:` registry checks, and
       `tests/acoustic/test_source_target_builders.py` `fake_load` signatures.
     - **Vision masks & `NormalizeVisionRecord`:** In Slice 3, update 2-D `[H, W]` mask assertions, update both
       `decode_mask_png(..., dtype=np.int32)` invalid-`dtype` regexes (`test_dense_geometry.py:622`,
       `test_vision_host_auto_augment.py:426`), and remove `NormalizeVisionRecord` tests. In Slice 4, update
       `test_dense_geometry.py:test_file_views_reject_masks_that_png_decoding_would_rewrite` to pass explicit
       `mask_dtype="uint8"` for strict 8-bit PNG rejection and add `"auto"` coverage verifying 16-bit acceptance and
       RGB/JPEG rejection.
     - **Deleted legacy source & facade removals (Slice 4):** Replace deleted legacy source imports in
       `tests/test_segmentation.py:707` (`FilePairRecordSource` -> `from_columns`),
       `tests/acoustic/test_pipeline_contracts.py:38, 552-594` (`load_huggingface_audio_splits` / `"hf_audio:synthetic"`
       -> `from_hf`), `tests/acoustic/test_decoding.py`, `tests/test_materialized_sources.py`,
       `tests/test_source_cache_paths.py`, and `tests/acoustic/test_manifest_formats.py`; remove `"zenodo:"` from
       `DATASET_REGISTRY` assertions in `tests/test_pipelines.py` (`len >= 10`) and
       `tests/test_vision_zenodo_sources.py`; update removed `source_cache_dir` re-export checks in
       `tests/test_corruptions.py`, `tests/test_source_cache_paths.py:21, 52-56` (import from `justdata.core.sources`),
       and `tests/acoustic/test_acoustic_registry.py:17-71` (also removing `hf_audio:`/`local_audio:` checks).
     - **DCASE, AST & parity regressions (Slice 4):** Update `DCASE2025RecordSource(decode_audio=False)` assertions in
       `tests/test_materialized_sources.py`; update `tests/acoustic/test_feature_stats.py`'s synthetic fixture to expose
       `{"kind": "dcase2025_task1", "split": "dev_test"}` via `describe_source()`; add an explicit-partner `AST_MIX_*`
       regression test in `tests/acoustic/test_ast_pipeline.py`; update checked doc/example lists in
       `tests/test_cross_modal_parity.py` for `docs/sources.md` and the three new example scripts.

1. **Benchmarks and example scripts** (Modify & Create)

   - **Modify Exact Paths:** `benchmarks/gpu_preflight.py`, `benchmarks/benchmark_input_resources.py`,
     `benchmarks/benchmark_performance.py`, `examples/acoustic/create_audio_corruptions.py`,
     `examples/acoustic/dcase2025_efficientat.py`, `examples/acoustic/hf_audio_dataset.py`,
     `examples/vision/cifar10_classification.py`, `examples/vision/compute_cifar_channel_stats.py`,
     `examples/vision/create_minic_corruptions.py`, `examples/vision/equinox_training_loop.py`,
     `examples/vision/hf_vision_dataset.py`, `examples/vision/imagenet16_zenodo.py`,
     `examples/vision/lars_local_inventory.py`, `examples/vision/semantic_targets.py`, `examples/vision/wilds_fmow.py`.
   - **Create Exact Paths:** `examples/vision/imagenet_class_folder.py`,
     `examples/vision/custom_arrow_parquet_and_wrap.py`, `examples/acoustic/esc50_and_speech_commands.py`.
   - **Proposed Changes:** Update loader signatures and `justdata.sources` imports (replacing `hf_audio:` with `hf:`,
     migrating `?image_column=img` in vision examples and `equinox_training_loop.py` CLI help text to
     `from_hf("uoft-cs/cifar10", split=..., columns={"image": "img"})`, and updating `lars_local_inventory.py` for 2-D
     `[H, W]` `decode_mask_png` output); add the three benchmark-dataset example guides.

1. **Public documentation and `EGM.md` files** (Create & Modify)

   - **Create Exact Path:** `docs/sources.md`.
   - **Modify Exact Paths:** `README.md`, `AGENTS.md`, `docs/vision.md`, `docs/acoustic.md`, `docs/dcase2025.md`,
     `docs/inventory.md`, `docs/migration_v2.md`, `docs/presets.md`, `src/justdata/EGM.md`, `src/justdata/core/EGM.md`,
     `src/justdata/jax/EGM.md`, `src/justdata/vision/EGM.md`, `src/justdata/vision/host/EGM.md`,
     `src/justdata/vision/host/sources/EGM.md`, `src/justdata/acoustic/EGM.md`, `src/justdata/acoustic/host/EGM.md`,
     `src/justdata/acoustic/host/sources/EGM.md` (leave `docs/designs/v2_architecture.md` untouched per `AGENTS.md`).
   - **Proposed Changes:**
     - Author `docs/sources.md` covering all `justdata.sources` builders, leaf `metadata_columns` vs. payload-only
       `project(...)`, `SchemaProjection`, `SourceProvenance`, custom `PipelineSpec` `SelectInputKeys` /
       `drop_unmapped=True` guidance, catalog-only URIs vs. Python builders vs. `admit_inventory()`, benchmark-dataset
       and Parquet recipes, wrapping `ArrayRecordReader`/`bagz.Reader`/PyTorch `Dataset`s (`num_workers=0`, path
       extraction, or local Arrow staging), and GCS/S3 staging (uncompressed Arrow IPC with an ID/label scalar column
       and `1–8` batches/shard, `mmap=False` on remote mounts, local NVMe output paths only).
     - Update existing docs and `EGM.md` files (including unified 2-D `[H, W]` masks, removing the `[:, :, 0]` slice on
       `decode_mask_png(...)` in `docs/inventory.md:87`, `DecodeAndDenseGeometryTransform` return-type docs in
       `docs/vision.md` and `src/justdata/vision/host/EGM.md`, removed `_check_sources_emit_host_keys` in
       `src/justdata/jax/EGM.md`, and deleted legacy modules in `src/justdata/{vision,acoustic}/host/sources/EGM.md`).
       Format all edited Markdown with `uv run --locked --only-group lint mdformat --wrap 120`.

### Verification Plan

- **Focused Source, Realistic-Dataset, Firewall & Contract Suites (Offline):**
  - `uv run pytest tests/sources/ tests/test_import_firewall.py tests/test_modalities.py tests/test_cross_modal_parity.py tests/test_vision_preset_contracts.py tests/acoustic/test_model_presets.py`
  - Verify all 20 vision and 27 acoustic built-in `spec.preset_hash()` digests remain unchanged.
- **Full Default Suite (Offline):**
  - `uv run pytest` (excludes `-m golden` and `-m live_sources`).
- **Multi-Device Sharding & Multi-Process Suite (Offline):**
  - `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_device_prefetch_sharding.py`
- **Static Analysis, Import Firewall & Formatting:**
  - `sh tests/doctor/test_lint.sh` (Ruff lint + `TID251` probes including `src/justdata/sources/_firewall_probe.py`,
    Ruff format including Markdown Python fences, `mdformat --check --wrap 120`, and `ty check src/`).
- **Packaging, Lockfile & Optional Extras Isolation:**
  - `"$UVX" uv@0.11.16 lock --check` (using `AGENTS.md`'s `UVX=$(devenv shell -- sh -c 'command -v uvx' | tail -1)`
    lookup).
  - `sh tests/doctor/test_package_support.sh` (fresh-venv wheel/sdist installs for `base`, `vision`, `acoustic`, `hf`,
    and `tfds`, asserting `tensorflow`, `torch`, and `torchcodec` are not installed via `find_spec`, `jax`, `jaxlib`,
    `scipy`, and `grain` remain absent from `sys.modules` on host import, and `read_only_builder` +
    `tfds.decode.SkipDecoding()` imports zero `tensorflow`).
- **Hermetic Optional-Backend CI Suite (`sources-optional` job, Offline, `torch`-free):**
  - `JUSTDATA_REQUIRE_OPTIONAL_SOURCES=1 uv run --locked --extra vision --extra acoustic --extra hf --extra tfds pytest tests/sources/test_hf_source.py tests/sources/test_tfds_source.py tests/sources/test_realistic_datasets.py`
- **Opt-In Live Smoke Suite (`live-sources` job, Manual/Weekly Scheduled, Non-Gating `allow_failure: true`):**
  - `uv run --locked --extra vision --extra acoustic --extra hf pytest -o addopts= -m live_sources` (verifying
    `<= 256 MiB` temp disk ceiling, `<= 120 s` per-test timeout, `<= 16` examples/dataset, zero `torchcodec` imports,
    and end-to-end `iter_ready()` batches).
