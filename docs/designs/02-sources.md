# Unified Random-Access Data Sources (`justdata.sources`) for v2.0.0

- **Author:** clementpoiret
- **Status:** Implemented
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
- **Catalog-only URIs and unified traversal with zero shims:** Restrict generic URIs to split-indexed catalogs, route
  all combinator walks through one core helper, and delete legacy modality source modules without compatibility shims.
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
  via `justdata.load(...)`, `load_dense_from_files(...)`, or standalone `dense_views_from_files(...)`. Panoptic
  `segments` tables are nested, so they come from `from_records(...)`, `from_columns(...)`, or Arrow sources; manifests
  reject nested objects.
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

- **Given:** A user installs `justdata[vision,hf]`, `justdata[acoustic,hf]`, or `justdata[vision|acoustic,tfds]`
  (`[tfds-audio]` for TFDS datasets with `Audio` features) and loads via `"hf:<repo>"`, `from_hf(...)`, `"tfds:<name>"`,
  or `from_tfds(...)`—including datasets with auxiliary scalar columns or raw integer-PCM TFDS audio
  (`speech_commands`).
- **When:** The user compiles a vision classification, DINOv2, segmentation, or acoustic `AudioPreset` bundle.
- **Then:** `from_hf` casts every decodable feature (`Image`, `Audio`, and other features with a `decode` flag) to
  undecoded mode (zero `torchcodec`), keeps Arrow metadata aligned with active slice/filter indices, and serves both
  modalities without `hf_audio:`; `from_tfds` holds zero open FDs at rest, enforces undecoded reads on encoded media,
  attaches sample rates to audio stored either as files or as PCM, runs no TensorFlow op (TensorFlow is imported only in
  the main process, only for `Audio` datasets, and never reaches workers or accelerators), and produces a host-portable
  digest; unconsumed columns are stripped at the host boundary; and `backend_versions` records `datasets`,
  `tensorflow-datasets`, and `array-record`.

### CUJ 6: Training over sharded containers stored in GCS or Amazon S3

- **Given:** A team stores sharded uncompressed Arrow IPC files (with an ID/label scalar column and moderate batch
  counts) or TFDS ArrayRecord splits in GCS or Amazon S3, with local NVMe scratch on the training host.
- **When:** The user copies shards once to local NVMe (`gcloud storage cp` / `aws s3 cp`)—or mounts the bucket with
  `gcsfuse` / Mountpoint for S3, opens with `from_arrow(..., mmap=False)` (or `tfds:`), and runs a one-time staging pass
  `load(..., loader_options=LoaderOptions(..., num_workers=1), cache=CachePolicy(local_nvme_path, ...))`, which eagerly
  materializes the cache at the resolved cutpoint ([`_materialize_cache`](../../src/justdata/jax/loader.py):
  [`materialize_host_cache`](../../src/justdata/core/cache.py) for host cutpoints,
  [`materialize_device_cache`](../../src/justdata/jax/etl.py) for `device_frontend`)—then trains at `num_workers=4` from
  local NVMe (over the copy, or over the same source and `CachePolicy`, whose fingerprint excludes worker count, so
  workers read the local cache store).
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
    Sources["justdata.sources (PEP 562 lazy)<br/>tabular, arrow, wrapping, mapping, hf, tfds, uris<br/>zero jax, scipy, grain, torch, tensorflow, or modality imports"]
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
  `hf:` and `tfds:` URI loaders through `justdata.core.sources` (which loads `justdata.core`'s eager, schema-neutral
  modules: executed_config, filters, metadata, protocols, registry, replay, specs, and stats) while keeping `pyarrow`,
  `datasets`, `tensorflow_datasets`, `grain`, `jax`, `jaxlib`, `scipy`, `PIL`, `cv2`, `soundfile`, `soxr`, `av`,
  `torch`, and `tensorflow` unimported.
- **Firewall ownership:** `justdata.sources` sits inside the strict host import firewall; `justdata.sources.tfds` is the
  sole module allowed to lazily import `tensorflow_datasets`, and `grain` stays confined to `justdata.core.engine`.
  justdata never imports `tensorflow` itself: TFDS imports it to restore `Audio` features, and `justdata.sources.tfds`
  only configures that already-imported module through `sys.modules`.
- **Modality source cleanup:** Legacy modality local, HF, and TFDS source modules are deleted without shims. Vision
  retains only `wilds` and `zenodo`; acoustic retains only `dcase2025` (plus `_dcase`, a JAX-free re-export of
  `DCASE_CLASSES`).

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
  `source_digest()` where `None -> "unverified"`, non-empty `str -> "verified"`, and `""` raises `ValueError`; a
  `provenance()` hook returning anything but a `SourceProvenance` raises `TypeError`; keeping 4-method custom
  `RecordSource`s and existing `ArrowRecordStore` fingerprints compatible).
- **Monotonic composition:** Pure combinators (`ConcatRecordSource`, `IndexedRecordSource`, `ProjectedRecordSource`)
  compose provenance monotonically (`unverified` dominates `user_fingerprint`, which dominates `verified`), hashing
  child digests plus combinator configuration via `canonical_config_sha256` whenever all children have non-`None`
  digests. `ConcatRecordSource` hashes `{"kind": "concat", "sources": [...]}` with each entry's digest and length, plus
  its split whenever the concat carries split names (as every loader-built concat does), so an empty concat hashes an
  empty `sources` list; the key predates this design and is kept so existing cache fingerprints stay valid.
- **Fail-closed caching and replay:** One shared source setup (`justdata.jax.loader._prepare_source`, used by `load()`,
  `load_replay_epoch()`, multi-spec corruption loops, and acoustic spectrogram base-cache materialization) checks
  `SourceProvenance` before `MetadataFilter` runs: on `"unverified"` it raises
  `CacheError("unverified_source_provenance", ...)` when a cache is requested and
  `ReplayError("unsupported_replay", "unverified_source_provenance", ...)` for replay; otherwise it logs a warning.
  Provenance is memoized per node for the whole setup (`memoize_source_provenance()`), so the check and the descriptor
  tree evaluate each digest once. The setup records `"sources"` (URIs, or `RecordSource` type names), `"splits"` (the
  requested URI splits, even when a catalog loader's entries are renamed `"<uri>[<i>]"`; empty for `RecordSource`
  inputs), `"provenance"`, `"source_digest"`, pre-filter `"num_examples"`, `"is_admitted_inventory"`, and
  `"descriptors"` in `ExecutedConfig["source"]`; internal callers may add fields (`record_seeds_sha256` for seeded dense
  files, `eval_bucket_digest` for bucketed eval), and a collision with a canonical key raises `ValueError`.
  `PipelineBundle.describe()` renders the provenance, digest, and `num_examples` under `[Source]`.
- **Cached-store lineage:** The spectrogram corruption path prepares the raw source once, builds or opens its base
  cache, and then sets up that cached `ArrowRecordStore` as its own leaf. Bundles served from the store keep the raw
  source's lineage (descriptors, filter, source/split names, and backend versions); their provenance is the store's,
  since it identifies the active source.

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
  `AdmittedInventory`, `TabularRecordSource`, `ArrowIPCRecordSource`, `HFRecordSource`, and the
  `TabularRecordSource`-backed `DCASE2025RecordSource`) and forwarded verbatim by `ProjectedRecordSource`:
  - `metadata_column_paths() -> Mapping[str, tuple[str, ...]] | None` (returning `None` when a wrapper wraps a
    non-columnar child, triggering fallback).
  - `iter_metadata_batches(columns: Sequence[str]) -> Iterator[Any]`: streams requested metadata columns in `O(1)` open
    FDs and `O(batch)` RAM without reading media payloads. `ArrowRecordStore` (and so `AdmittedInventory`) validates
    open-store state and column names when called, then yields zero-copy slices of its single metadata batch.
- **`justdata.core.filters`:** Replaces concrete store lookups with `ColumnarMetadataSource` streaming, applies
  type-safe Arrow comparisons with automatic per-column fallback to `get_record_metadata(idx)` on unsupported types,
  evaluates `ConcatRecordSource` per child (preserving missing-key vs. `None` semantics), and streams monotonic
  `IndexedRecordSource` subsets in `O(batch)` RAM. When the parent of a monotonic subset cannot stream columns, the
  filter reads `get_record_metadata` for the selected rows only.
- **Optional introspection hooks:** `describe_source()` / `describe_source_tree(source)` (recorded in
  `ExecutedConfig["source"]["descriptors"]` from the pre-cache raw source and rendered under `[Source]` in
  `PipelineBundle.describe()`), `record_keys() -> frozenset[str] | None` (validated before worker spawn), and
  `backend_versions() -> Mapping[str, str]` (gathered via `walk_record_sources` by `collect_source_backend_versions()`,
  then merged with the spec's own versions into `collect_backend_versions()`; two nodes, or the spec and a node,
  reporting different versions of one package raise `ValueError`).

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
  top-level pruning that keeps only mapped targets plus `"metadata"`. `columns` may not name `"metadata"` as a target or
  a source (`ValueError`): leaf builders own metadata through `metadata_columns`. `class_to_index` maps canonical string
  or multi-label `sample["label"]` to `int64` without mutating metadata (custom non-`"label"` targets compose
  `project(..., columns={"custom_target": "label"})`). `ProjectedRecordSource` delegates `get_record_metadata`,
  `metadata_column_paths`, and `iter_metadata_batches` verbatim to its child, hashes `SchemaProjection.to_dict()` into
  `source_digest()`, and propagates provenance monotonically. Chained `project(project(src, p1), p2)` validates `p2`
  against the inner `ProjectedRecordSource.record_keys()` (`p1.output_keys(...)` over the child's keys) without
  algebraic fusion. `SchemaProjection` also exposes `sha256()`, `output_keys()`, `validate_input_keys()`, and `apply()`;
  its `__post_init__` raises `TypeError` for a non-mapping or non-string `columns` and non-integer indices, and
  `ValueError` for empty names, an empty `class_to_index`, and negative indices. `justdata.sources.mapping` also exports
  `KeepUnmapped` and `maybe_project`, and `ProjectedRecordSource` exposes `.source` and `.projection`.
- **Leaf-only `metadata_columns` extraction:** Export
  `justdata.core.metadata.RESERVED_METADATA_KEYS = frozenset({"row_id", "row_fingerprint", "view_id", "view_fingerprint"})`
  as the single source of truth. The seven leaf-backed builders (`from_manifest`, `from_records`, `from_columns`,
  `from_arrow_table`, `from_arrow`, `from_hf`, `from_tfds`) accept
  `metadata_columns: Sequence[str] | Mapping[str, str] | None = None` directly and hash it into each leaf's
  `source_digest()`, guaranteeing identical keys across `get_record_metadata(idx)`, `sample["metadata"]`, and
  `ColumnarMetadataSource`:
  - Columnar leaves (`TabularRecordSource`, `ArrowIPCRecordSource`, `HFRecordSource`) share one resolver helper:
    `metadata_columns=None` retains primitive scalar columns (excluding binary and nested types, and the path columns of
    tabular builders) while auto-skipping `RESERVED_METADATA_KEYS` with one warning per skipped column; explicit
    `metadata_columns` (including `()` or `{"src_row_id": "row_id"}`) extracts and renames directly before auto-skip
    runs, accepts scalar columns and short binary identifiers only (valid UTF-8 of at most 256 bytes; nested, list, and
    struct columns raise `ValueError`), and raises `ValueError` on reserved *output* keys.
  - Source-owned keys are never taken through `metadata_columns`: `dataset`, `split`, `example_id`, and `metadata` (plus
    `path` for `from_arrow` and `filename` for media-bearing `from_hf`, which derives it from the first media column's
    `path`). Explicit `metadata_columns` targeting them raise `ValueError` (in every leaf, `from_tfds` included); under
    `metadata_columns=None` they are skipped without a warning. The one exception is identity: a columnar leaf's data
    column named `example_id` supplies each record's `example_id`, and a null or absent cell falls back to `str(idx)`,
    the row index in the built source (after `from_manifest` split filtering). Streamed `iter_metadata_batches` columns
    stringify each cell exactly as per-row reads do (`str(cell.as_py())`), so float, bool, and binary `example_id`
    columns give the same identity on both paths. A data column (or TFDS feature) named `metadata` would be overwritten
    by source metadata, so every leaf rejects it at construction with `ValueError`, whatever `metadata_columns` is.
  - `TFDSRecordSource` emits identity-only metadata when `metadata_columns=None` and reads only opted-in scalar fields
    across both paths when explicit `metadata_columns` is provided.

### 4. Built-In Modality-Neutral Sources (`justdata.sources`)

Every built-in source holds zero open OS FDs at rest on `PipelineBundle`, normalizes negative/out-of-bounds indices,
emits matching `"example_id"` across `get_record_metadata(idx)` and `source[idx]["metadata"]`, and streams digest
updates into `hashlib.sha256()`. Unless noted, leaf builders accept `metadata_columns=None` alongside payload projection
kwargs `**projection_kwargs` (`columns=None, class_to_index=None, drop_unmapped=False`), returning the raw leaf when all
payload kwargs are default and wrapping with `project(...)` otherwise. Typed overloads make that visible: a call without
projection kwargs is typed as the leaf, any other call as `Leaf | ProjectedRecordSource`.

#### Unified Arrow-Table Source (`justdata.sources.tabular`)

One immutable `pyarrow.Table`-backed `TabularRecordSource` replaces per-record Python dict lists across local loaders,
implementing `ColumnarMetadataSource` and memoized structural digests (`stat_assets=False`) and exposing `.table`,
`.kind` (the single-source `TabularSourceKind` alias, exported by `justdata.sources.tabular`), `.dataset_name`, and
`.split`. Every constructor raises `ValueError` for duplicate column names. Five constructors build it:

- **`from_folder(root, *, split=None, layout="auto", classes=None, extensions=None, allow_symlinks=False, stat_assets=False, dataset_name=None) -> TabularRecordSource`**
  - Emits canonical `"path"` (and `"label"` in `"class_folders"` mode) feeding both vision and acoustic specs directly;
    callers needing custom projection compose `project(...)`. Metadata carries `filename` (plus `class_name` and
    `class_index` in `"class_folders"` mode). Explicit `classes` with a layout that resolves to `"unlabeled"` raises
    `ValueError`.
  - Uses single-source `FolderLayout = Literal["auto", "class_folders", "unlabeled"]` and
    `FolderExtensions = Sequence[str] | Literal["all"] | None`. Ignores dotfiles, defaults to modality-neutral media
    extensions (`DEFAULT_MEDIA_EXTENSIONS`, internal to `justdata.sources._types` and not re-exported), fails closed on
    ambiguous directory structures under `layout="auto"`, builds deterministic cross-split class vocabularies across
    validated sibling splits (or fails closed against explicit `classes`), enforces symlink containment, sets
    `example_id` to POSIX root-relative path, and hashes structure by default (`stat_assets=True` stats files
    unmemoized).
- **`from_manifest(path, *, split=None, base_dir=None, format="auto", split_column="split", path_columns=None, string_columns=None, allow_symlinks=False, allow_external_paths=False, stat_assets=False, dataset_name=None, metadata_columns=None, **projection_kwargs) -> TabularRecordSource | ProjectedRecordSource`**
  - Uses single-source `ManifestFormat = Literal["auto", "csv", "tsv", "jsonl"]`. Preserves string ID/path/split columns
    in hardened CSV/TSV parsing (`string_columns`, when given, replaces the default ID list `id`, `example_id`,
    `clip_id`, `source_id`, `filename`; the label column stays a string only when `class_to_index` is given, so numeric
    labels parse as integers), streams JSONL via stdlib JSON with deterministic Arrow type promotion (preserving
    multi-label lists and arbitrary line lengths; the pinned string columns apply to JSONL too, where a list cell in one
    raises `ValueError`). With `path_columns=None`, string columns named `path`, `image`, `mask`, `panoptic_mask`, or
    `audio` (directly, or as the `columns` source of one of these targets) are treated as paths; a canonical-named
    column renamed to a non-canonical target is not. `split_column=None` disables split handling. It rejects mixed
    split-tagged/split-less rows, an omitted `split` on split-tagged manifests, a `split` value no row carries (listing
    the available splits), and any `split` when no row carries a split value (including `split_column=None`); a
    header-only CSV/TSV manifest is the exception, yielding an empty source labelled with the requested `split`, while a
    JSONL manifest without rows raises `ValueError`. It resolves relative paths strictly against `base_dir` (default
    `manifest_path.parent`) with independent `allow_external_paths` and `allow_symlinks` guards, defaults `example_id`
    to row index `str(idx)` when absent, and hashes manifest bytes plus options, including `base_dir` relative to the
    manifest's directory (`stat_assets=True` stats referenced paths unmemoized). Cells must be scalars or homogeneous
    lists: nested objects are rejected.
- **`from_records(records, *, path_columns=(), base_dir=None, allow_symlinks=False, allow_external_paths=False, stat_assets=False, dataset_name="records", split="", metadata_columns=None, **projection_kwargs) -> TabularRecordSource | ProjectedRecordSource`**
  and **`from_columns(columns_map, *, ..., dataset_name="columns", ...)`**
  - Builds a `TabularRecordSource` from explicit Python record dicts or column lists (replacing `FilePairRecordSource`
    and backing dense vision helpers). Enforces `allow_external_paths=False` only when `base_dir is not None`, while
    `allow_symlinks=False` rejects symlinked leaf files unconditionally and symlinked directories below `base_dir` when
    one is set. The memoized digest hashes every column, with path cells relative to `base_dir` (else the working
    directory) so it does not depend on the mount point (`stat_assets=True` unmemoized). Struct cells extract field by
    field, so numeric lists inside them (such as a panoptic `segments` table) keep their dtypes. Empty input and columns
    of unequal length raise `ValueError`.
- **`from_arrow_table(table, *, fingerprint=None, dataset_name="arrow_table", split="", metadata_columns=None, **projection_kwargs) -> TabularRecordSource | ProjectedRecordSource`**
  - Wraps a caller-owned `pyarrow.Table` (covering small local Parquet files via `pq.read_table(...)`). Provenance is
    `"user_fingerprint"` when non-empty `fingerprint` is supplied (`""` raises `ValueError`), else `"unverified"`. A
    table without columns raises `ValueError`.

#### Sharded Arrow IPC Source (`justdata.sources.arrow`)

- **`from_arrow(paths, *, base_dir=None, mmap=True, max_open_shards=16, stat_assets=False, dataset_name=None, split="", metadata_columns=None, **projection_kwargs) -> ArrowIPCRecordSource | ProjectedRecordSource`**
  - Accepts a path, sequence of paths, or sorted glob (a `str` that names no existing file; directories and repeated
    shards raise `ValueError`); validates Arrow IPC file format (rejecting IPC streams with `ValueError`); rejects v1
    store directories via the shared core `detect_v1_artifact` (`StorageError("unsupported_v1_format")`) and
    `justdata.inventory.v2` / `justdata.cache.v2` store directories (read from their `manifest.json` against core's
    schema constants), and the `records.arrow` / `metadata.arrow` files inside them, with a `ValueError` pointing to
    `open_inventory(...)` / `CachePolicy`; and validates cross-shard schema equivalence on field names and types
    (ignoring nullability and field metadata at every nesting depth, and schema metadata). `base_dir` roots the digest's
    relative shard keys (a shard outside it raises `ValueError`; by default the shards' common path), and
    `dataset_name=None` falls back to the single shard's stem or the shards' common parent directory name.
    `ArrowIPCRecordSource` exposes `.paths` and `.schema`.
  - **PyArrow C++ batch indexing & lazy LRU handle pool:** Indexes non-uniform `RecordBatch` row offsets strictly via
    PyArrow C++ `pa.ipc.open_file` (faulting zero binary payload pages under default `mmap=True` and pruning to a single
    scalar column under `mmap=False` when available), then closes all handles before returning. Reopens lazily per
    worker PID inside a bounded LRU pool (`max_open_shards=16`), streams `iter_metadata_batches` one shard at a time
    (`O(1)` open FDs, `O(batch)` RAM), and raises read and metadata-decode failures, streamed metadata reads included,
    as `RuntimeError` naming the shard path, shard index, and local row index (the failing row for decode errors, the
    batch's first row for unreadable batches; the engine wraps them in `HostWorkerError`). Under `mmap=False` with
    `drop_unmapped=True`, payload reads prune to the mapped and metadata columns. `release_handles()` drops pooled
    handles but keeps the source reusable; `close()` is final (pickled or copied closed sources stay closed), and later
    reads raise `RuntimeError`.
  - **Digest policy:** Portable by default (`stat_assets=False`, memoized): streams SHA-256 over mount-independent
    `(rel_key, file_size, shard_row_count, footer_sha256)`, schema, `metadata_columns`, total row count, and the
    `dataset` / `split` names every record's metadata carries (`stat_assets=True` adds `mtime_ns` unmemoized).

#### Framework-Agnostic Protocol Wrapper (`justdata.sources.wrapping`)

The module is named `wrapping` so that `justdata.sources.wrap` stays the lazily exported function.

- **`wrap(source, *, keys=None, adapter=None, metadata_fn=None, fingerprint=None, dataset_name=None, split="") -> WrappedRecordSource`**
  - Duck-types strictly on `__len__` and `__getitem__` (zero `import grain` or `torch`), accepting Python sequences,
    Grain `RandomAccessDataSource`s (`ArrayRecordDataSource`, `ArrayRecordReader`, `bagz.Reader`), and PyTorch map-style
    `Dataset`s, exposing the wrapped object as `WrappedRecordSource.source`. Callers needing post-hoc projection compose
    `project(...)`.
  - Adapts tuple or list items via `keys=(...)` or arbitrary items via picklable `adapter` (not both; `keys` may not
    contain `"metadata"`), and passes mapping items through; converts CPU tensor leaves via `.detach().cpu().numpy()`
    while rejecting GPU tensors or `requires_grad=True`; never calls `source[idx]` inside `get_record_metadata(idx)`
    (using `metadata_fn` + matching `example_id = str(idx)`). When the wrapped object is a `RecordSource`, its own
    `get_record_metadata(idx)` overlays the identity fields. `record_keys()` returns `keys` plus `"metadata"` when
    `keys` is given, else the child's keys plus `"metadata"` for a wrapped `RecordSource` without an `adapter`, else
    `None`; an `adapter` or `metadata_fn` returning a non-mapping raises `TypeError`. `metadata_fn` output is applied
    last, so it may replace identity fields (`example_id`, `dataset`, `split`) consistently for filters, sidecars, and
    samples. A `"metadata"` mapping emitted by the adapter or item is merged into that sample's metadata only; filters
    and sidecars see `get_record_metadata`, so filterable fields belong in `metadata_fn`. `dataset_name=None` falls back
    to the wrapped object's type name.
  - **Provenance rules:** Rejects `fingerprint=""`. Explicit `fingerprint` yields `"user_fingerprint"` while hashing any
    non-`None` child digest; omitted `fingerprint` yields `"unverified"` whenever `source` is not a `RecordSource` or
    `adapter`/`metadata_fn` is set, and otherwise propagates child provenance monotonically.
  - **Unconditional zero-`torch` worker isolation & uniform Protocol 5 preflight:** After cache resolution, when
    `num_workers > 0`, `justdata.core.engine` runs one uniform Pickle Protocol 5 preflight over the active
    `RecordSource` graph (host transforms are pickled later by Grain and covered by the in-worker checks below; zero
    type special cases, zero `core -> sources` imports, zero buffer copies for NumPy and PyArrow tables). One pass
    rejects unpicklable closures (`TypeError`), warns when `num_workers * est_bytes > 256 MiB` (or `> 25%` available
    RAM), and rejects transitive `torch`, `torchvision`, `torchaudio`, `torchcodec`, `tensorflow`, `justdata.jax`, and
    `justdata` device-package references (`RuntimeError`)—including inside mixed combinators—while allowing
    `num_workers=0`-warmed caches to train at `num_workers=4` on cache hits. Preflight runs once per bundle (not
    repeated across epochs). Inside spawned workers, `assert_worker_isolation()` checks the full banned module set and
    non-CPU XLA backends at init and unpickle, and its read-only form repeats both checks after every `__getitem__` and
    host-transform pass, directing PyTorch callers to `num_workers=0`, `from_records`/`from_columns`, or local Arrow
    staging.

#### Unified Hugging Face Source (`justdata.sources.hf`, `[hf]` extra)

- **`from_hf(dataset_or_name, *, split=None, config_name=None, revision=None, data_dir=None, dataset_name=None, metadata_columns=None, **projection_kwargs) -> HFRecordSource | ProjectedRecordSource`**
  and catalog URI **`hf:<repo>[?config=...&revision=...]`**:
  - Uses unified `<data_dir>/hf` cache storage (requiring explicit `split` for string repo names) or wraps an open
    `datasets.Dataset`, exposed as `HFRecordSource.dataset`. Column renaming uses Python kwargs or `project(...)` rather
    than URI query parameters.
  - Fails closed on `IterableDataset` and `DatasetDict` (`TypeError`), `with_transform`, and non-default or
    column-subsetted formats (`ValueError` directing callers to `ds.reset_format()`). Recursively casts every decodable
    feature (`Image`, `Audio`, and any other feature with a `decode` flag) to undecoded mode (`decode=False`), keeps
    `get_record_metadata` and streaming `iter_metadata_batches` aligned with active slice/filter/shard indices without
    flattening, hashes dataset identity/fingerprint/options (plus length, columns, `metadata_columns`, and the
    `dataset_name` it reports, so renaming invalidates caches) in `source_digest()`, and reports `datasets` in
    `backend_versions()`. A dataset without a `datasets` fingerprint has `"unverified"` provenance.
  - Passing `config_name`, `revision`, or `data_dir` with an open `datasets.Dataset` raises `ValueError` (they apply
    only when loading by name). For an open dataset, `split=None` defaults to `ds.split` (or `""`; an explicit
    `split=""` raises `ValueError`), and `dataset_name` falls back to `info.dataset_name`, then `info.builder_name`,
    then `"hf"`.

#### Generalized TFDS Source (`justdata.sources.tfds`, `[tfds]` and `[tfds-audio]` extras)

- **`from_tfds(dataset_or_dir, *, split, data_dir=None, dataset_name=None, metadata_columns=None, **projection_kwargs) -> TFDSRecordSource | ProjectedRecordSource`**
  and catalog URI **`tfds:<name>`** (which reads datasets already prepared as ArrayRecord under `<data_dir>/tfds`;
  preparing data stays a separate `download_and_prepare(file_format="array_record")` step, which needs the network and,
  for many datasets, TensorFlow):
  - Sole module allowed to lazily import `tensorflow_datasets`. Accepts a dataset name or versioned directory and
    requires explicit `split` (pre-opened `ArrayRecordDataSource`s use `wrap(...)`). An `os.PathLike` is always a
    directory (a missing one raises `FileNotFoundError`); a string counts as a directory only if one exists at that
    path, otherwise it is a dataset name, resolved under `data_dir` or, when `data_dir=None`, TFDS's own default data
    directory. The `tfds:` loader always resolves names under `<data_dir>/tfds`, so a same-named folder in the working
    directory never shadows the catalog. Combining `data_dir` with a directory raises `ValueError`.
  - Requires `array_record` at construction (`ImportError` naming `justdata[tfds]`; it ships no Windows wheels), since
    every read goes through it.
  - Inspects dataset metadata without opening ArrayRecord shard FDs at construction, builds recursive undecoded feature
    decoders (`SkipDecoding` for `Image`), and lazily opens the split per worker PID on first record access.
  - **TensorFlow-free reads:** construction records the split's ArrayRecord file instructions (after selecting the
    `array_record` format, failing closed with `ValueError` when the dataset was not prepared in it) and a stand-in of
    `features.to_json()` in which every `Audio` node becomes the `Tensor` it is stored as: a scalar string when
    `lazy_decode=True`, else the PCM tensor's shape, dtype, and encoding. The stand-in must serialize exactly like the
    dataset's own features or construction raises `RuntimeError`. Every process, workers included, reads records with
    `array_record`'s `ArrayRecordDataSource` and the stand-in's `deserialize_example_np`, so no TensorFlow op ever runs
    and reads never reopen the TFDS builder.
  - **Audio by stored form:** the public `to_json_content().lazy_decode` flag decides the output. Files kept with
    `lazy_decode=True` must read as bytes (else `TypeError`) and become `{"bytes", "fallback_sample_rate"}` (or
    `{"bytes"}` when `feature.sample_rate` is `None`) so justdata's decoder applies its guards and container headers
    remain authoritative. PCM decoded at preparation time (the TFDS default, as in `speech_commands`) is
    validated/normalized fail-closed (handling TFDS's 16-bit-in-`int64` convention) and becomes
    `{"array": pcm_array, "sampling_rate": int(sample_rate)}` whenever `feature.sample_rate` is declared (or
    `{"array": pcm_array}` when `None`).
  - **TensorFlow containment (`[tfds-audio]`):** TFDS needs TensorFlow to construct `Audio` features, so opening such a
    dataset imports it once in the calling process; a missing TensorFlow raises `ImportError` naming `[tfds-audio]`. The
    extra installs CPU-only `tensorflow-cpu` on x86_64 Linux (`tensorflow` on arm64 Linux and Apple-silicon macOS;
    TensorFlow publishes no Intel macOS wheels). As the first step of `TFDSRecordSource` construction, before any check
    that can raise, `justdata.sources.tfds` hides `GPU` and `TPU` devices from that TensorFlow
    (`tf.config.set_visible_devices([], ...)`), logging one warning when TensorFlow was already initialized and its
    devices can no longer be hidden; `from_tfds` also hides them when opening the dataset fails after TensorFlow was
    imported. Grain workers never import TensorFlow, so the worker ban stays unconditional.
  - Defaults to identity-only metadata across both paths with opt-in `metadata_columns`, records `ClassLabel` names in
    `describe_source()` (keyed by slash-joined feature path), always reports `"verified"` provenance, omits host-local
    `data_dir` from `source_digest()` but hashes `dataset_name`, which every record's `metadata["dataset"]` carries (so
    renaming invalidates caches, as for every other leaf), reports the builder name as `describe_source()["dataset"]`,
    reads (and opens) the split in the calling process for `get_record_metadata` when `metadata_columns` is set, and
    reports `tensorflow-datasets` and `array-record` in `backend_versions()`.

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
  `HostStage.accepted_input_keys`. `accepted_keys` is any sequence of strings, stored as a tuple, that must be
  non-empty, unique, sorted, free of empty strings, and include `"metadata"` (`ValueError` otherwise; a bare string,
  non-sequence, or non-string entry raises `TypeError`). Because it lives in `HostStage.preprocess`, batched iteration,
  canonical cache materialization, device ETL, and corruption wrappers enforce it uniformly (the spectrogram corruption
  plan runs over a base cache whose plan already applied it, so its own plan carries none) and hash it into
  `describe_upstream_host_plan()` without changing any pinned `preset_hash()`. Custom `PipelineSpec` authors consuming
  multi-column sources should either prepend `SelectInputKeys(...)` or pass `drop_unmapped=True` so unconsumed
  non-numeric columns do not reach `DevicePrefetcher` or `ArrowRecordWriter`.
- **Built-in spec input contracts (exact key tuples in `justdata.vision.specs` and `justdata.acoustic.configs`):**
  `VisionClassificationSpec` requires image/path + `"label"` (image/path only, with any `label` stripped, when
  `labeled=False`, which raises `ValueError` when Mixup or CutMix alpha is above `0`); `VisionDINOv2Spec` requires
  image/path (subsuming its label-drop transform); `VisionSegmentationSpec` requires image/path with optional
  mask/validity (permitting mask-free eval); `VisionPanopticSpec` requires image/path + `"panoptic_mask"` + `"segments"`
  with optional validity (`annotation_valid_mask`); `AudioPreset` requires waveform/audio/path with optional label,
  sample-rate/window metadata, and (on AST presets across train and eval) explicit AST mix-partner keys.
- **Strict preflight ordering:** after validating the `pre_filter` type and resolving the source, `load()` (1) validates
  `record_keys()` across schema-transparent combinators against `HostStage.required_input_keys`, raising `ValueError`
  with the needed `columns={...}` rename; (2) logs a `WARNING` when an explicitly mapped `SchemaProjection.columns`
  target key falls outside `accepted_input_keys`, even when the child's keys are unknown (logging remaining dropped keys
  once at `DEBUG`); (3) rejects a `pre_filter` on an `AdmittedInventory`; (4) evaluates `get_source_provenance()` once,
  failing closed for unverified sources when a cache or replay is requested; (5) applies `MetadataFilter`; (6) resolves
  `CachePolicy`; and (7) runs uniform Protocol 5 worker pickle preflight once on `active_source` when `num_workers > 0`
  (and on cache-miss materialization). Later passes over the bundle's source (iteration, `compute_feature_stats`) skip
  the repeat preflight.

#### Vision and Acoustic Host Decoding

- **Vision (`justdata.vision.host.decode`, `geometry`, `pipelines`, `specs`):**
  - Declare single-source `MaskDecodeMode = Literal["uint8", "uint16", "auto", "panoptic"]` (beside the narrower
    `MaskDtype = Literal["uint8", "uint16"]` and PNG-only `PngMaskDecodeMode = Literal["uint8", "uint16", "auto"]`; mask
    arguments also accept `np.uint8` / `np.uint16`), default mask decoders to `mask_dtype="auto"` returning unified
    contiguous 2-D `[H, W]` masks across all modes (strict 8/16-bit grayscale PNG decoding and COCO RGB/RGBA/grayscale
    panoptic PNG decoding inside `justdata.vision.host.decode`, preserving materialized integer masks with negative
    ignore values and skipping `mask=None`).
  - Add `"path"` fallback in `DecodeVisionImage`: top-level `"path"` is always stripped and recorded as
    `metadata["path"]` / `metadata["filename"]` unless the record's metadata already carries those keys (which then
    win). Wire mask/panoptic decoding in `VisionSegmentationSpec` and `VisionPanopticSpec` with zero new `Vision*Spec`
    fields, and tighten `normalize_rgb_array` to raise `ValueError` on `NaN`/`Inf`, `< 0.0`, or `> 255.0` for float and
    integer arrays alike. Float arrays with a maximum `<= 1.0` are read as `[0, 1]` images and scaled by 255; conversion
    to `uint8` truncates. `uint8` input passes unchecked, bool arrays read as 0/1, integer arrays are never rescaled, a
    CHW-looking array (`shape[0] <= 4 < shape[-1]`) is transposed to HWC, and channels beyond 3 are dropped.
  - Keep `DenseGeometryTransform` pure geometry (zero decoding calls or cache-plan drift). `dense_views_from_files`
    defaults to `mask_dtype="auto"` and returns `(TabularRecordSource, DecodeAndDenseGeometryTransform)`. Both dense
    helpers take PNG mask modes only (`"panoptic"` is rejected), and `load_dense_from_files` also accepts
    `mask_dtype=None` as `"auto"`. Both reject symlinked files unless `allow_symlinks=True`. `load_dense_from_files`
    defaults to `mask_dtype="auto"`, builds its `TabularRecordSource` via `dense_views_from_files` (which calls
    `from_columns(...)`), and routes both `seeds=[...]` and non-`"auto"` `mask_dtype` with `seeds=None` through
    `justdata.jax.loader`'s compiled-plan helper with `DecodeVisionImage(mask_key=..., mask_dtype=resolved_mode)` in
    `HostStage.preprocess` (zero upfront main-process file opens, single worker decode, `describe_upstream_host_plan()`
    hashing `mask_dtype` automatically, unmodified `preset_hash()`).
- **Acoustic (`justdata.acoustic.host.decoding`, `adapters`, `preprocessing`, `configs`):**
  - Add bounded-seek `AudioDecoder.decode_window(...)` (libsndfile frame seeking on seekable files with a known length;
    PyAV demuxing only the selected stream + bounded seek/slice) with strict `(start_time, end_time)` validation and a
    bounded pre-roll discard ceiling (`min(67,108,864, max(max_samples, 2,000,000))` samples) preventing keyframe-loop
    CPU DoS. A windowed read that libsndfile cannot seek (no frame count, or a non-seekable file) falls back to PyAV
    when it is allowed, as libsndfile decode errors do. Because float window columns cannot hold `None`,
    `end_time == 0.0` means "to the end of the clip" for any start, and a window starting past the clip end yields an
    empty `(0, C)` waveform. After a seek, PyAV frames without a timestamp fail closed instead of being aligned by a
    sample counter.
  - Apply the decoded-sample budget (`max_samples`) to in-memory arrays (HF arrays, TFDS raw PCM, `wrap(...)` output) as
    well as to decoded files. Arrays are converted whole before windowing, so the budget bounds the full array.
  - Forward `fallback_sample_rate` only when no container header rate is decoded, for bytes, paths, and `{bytes, path}`
    payloads alike. The fallback is the payload's own rate, then its `"fallback_sample_rate"`, then the record's sample
    rate field; a declared rate that contradicts the header raises `ValueError`. Fail closed in `to_float32_waveform` on
    unsupported raw integer dtypes, and update `PreprocessWaveformTransform` to forward windows, move window/path/rate
    transport keys out of top-level output into `metadata`, and normalize optional numeric scalar/multi-label targets
    with zero new `AudioPreset` fields (string, bytes, bool, and nested labels raise `TypeError`; map string labels with
    `project(..., class_to_index=...)`).

### 6. Loader Entrypoints, Catalog-Only URIs, Domain Adapters, and Cloud Staging

- **Uniform loader signatures & shared corruption setup:** Update `load`, `load_replay_epoch`, `create_minic_datasets`,
  `create_audio_corruption_datasets`, `load_bucketed_eval`, and `create_corruption_datasets` to accept homogeneous
  `source: str | RecordSource | Sequence[str] | Sequence[RecordSource]` with
  `(..., source, spec, *, split=None, loader_options, ...)` (`load_inventory(admitted, spec, *, loader_options, ...)`
  takes an `AdmittedInventory` and no `split`), raising `ValueError` on mixed URI/`RecordSource` sequences, `split=None`
  with URIs, or non-`None` `split` with `RecordSource`s. An empty `source` sequence raises `ValueError` and a
  non-string, non-`RecordSource` item raises `TypeError`. For URIs, `split` may also be a sequence of splits, which are
  concatenated; when a catalog loader returns a different number of sources than splits requested, the entries are named
  `"<uri>[<i>]"`. Several resolved sources become one `ConcatRecordSource` carrying those split names. Keep DCASE
  helpers `make_source_dataset` and `make_target_dataset` at their domain-defaulted public signatures. Resolve shared
  source/provenance/filter/cache setup once across multi-spec corruption loops (`N× -> 1×`; `19× -> 1×` for full
  Mini-C). `load_bucketed_eval` likewise prepares its source once (input-key and provenance checks before scanning
  per-record `(H, W)` metadata, plus one worker preflight) and builds each bucket's bundle from that shared setup over
  an `IndexedRecordSource` subset, recording the caller's source and an `eval_bucket_digest` in
  `ExecutedConfig["source"]`.
- **Catalog-only generic URI registration:** `justdata.sources.uris.register_builtin_uri_loaders()` registers `hf:` and
  `tfds:` idempotently without importing optional libraries and is invoked from `justdata.sources.__init__`,
  `justdata.vision.datasets`, `justdata.acoustic.datasets`, and `justdata.jax.loader._resolve_sources()`, preserving
  JAX-free eager registration on modality import. The generic layer registers no local-path prefix, so `folder:`,
  `manifest:`, `arrow:`, and other unregistered or removed prefixes (`hf_audio:`, `local_audio:`) raise `ValueError`
  from [`get_source_loader`](../../src/justdata/core/sources.py) listing active prefixes and directing local files to
  `justdata.sources` Python builders. Modality domain adapters register their own dataset loaders:
  [`justdata.vision.datasets`](../../src/justdata/vision/datasets.py) registers the `zenodo:` and `wilds:` catalogs, and
  [`justdata.acoustic.datasets`](../../src/justdata/acoustic/datasets.py) registers `dcase2025:` and the bare
  `dcase2025_task1` name. `dcase2025:<path>` is the single local-path URI: it names a DCASE manifest file or directory
  (relative paths resolve against `data_dir` first, and a bare `dcase2025:` falls back to `data_dir`;
  [`_resolve_manifest_path`](../../src/justdata/acoustic/host/sources/dcase2025.py)). It stays a domain loader rather
  than a generic path DSL because it applies DCASE manifest discovery, split aliases, and `data_dir` fallback and yields
  `DCASE2025RecordSource` nodes whose `dcase2025` source labels and `dcase2025_task1` descriptors feed the
  `SplitLeakageError` guard below.
- **Domain adapter rebasing & cached split-leakage guard:**
  - `zenodo.py` keeps all archive security guards and composes folder scanning over
    `from_folder(..., layout="class_folders", extensions=sorted(_IMAGE_EXTENSIONS))` while preserving direct
    `source[idx]["image"]` decoding and archive metadata/digests. It remains an in-memory exception to the streaming
    goals: building a split header-validates every image in the main process, keeps per-record metadata as a tuple of
    dicts, and hashes an N-entry `[example_id, label]` list into `source_digest()`.
  - `wilds.py` keeps main-process `torch`/`wilds`/`pandas` isolation, `full_idxs` alignment, split guards, and nested
    dicts while adding `provenance()`, `describe_source()`, and `record_keys()`.
  - `dcase2025.py` backs its index with a `from_columns` `TabularRecordSource` (reading manifests via `from_manifest`
    while preserving DCASE split aliases, `data_dir` fallback, `decode_audio=True` via `decode_window`, and
    `manifest_path=None` structural digests). Manifest-backed digests hash the manifest bytes plus dataset, split,
    length, and `decode_audio`, not the host-local `data_dir` that fallback paths resolve against.
    `justdata.acoustic.stats` validates DCASE splits across `ExecutedConfig["source"]["splits"]`, live source traversal,
    **and** recursive pre-cache `ExecutedConfig["source"]["descriptors"]` so cached pre-built DCASE bundles cannot
    bypass `SplitLeakageError`. The guard is deliberately conservative: a recorded split bearing a DCASE split name is
    checked whatever the source, and once any source label contains `dcase2025` every recorded split must be a known
    DCASE split.
- **Cloud staging & observability:** `CachePolicy.path`, `MetadataSidecar.path`, and `admit_inventory(snapshot_dir=...)`
  require local storage (e.g., NVMe), never FUSE mounts; this is a documented requirement, not a runtime filesystem
  check. `iter_canonical_records` stays at `B = 1` in v2.0.0; GCS/S3 workflows use one-time NVMe copies or a
  `num_workers=1` `CachePolicy` warmup over `mmap=False` mounts. `ExecutedConfig["source"]` records the keys listed in
  Section 2, including `provenance`, `source_digest`, and recursive `descriptors`; `PipelineBundle.describe()` renders
  `[Source]`; and `HostWorkerError` wraps source read failures (`stage="source_getitem"`), whose message carries the
  shard path, shard index, and local row index from the source's own error. `HostWorkerError.path` comes from the
  top-level source's `path` attribute only, so it is `None` for sharded and composed sources. Source read failures carry
  no sample, so `HostWorkerError.record_id` is the row index in the iterated source (the filtered `IndexedRecordSource`
  when a `pre_filter` is set), not an `example_id`.

### 7. Packaging and Verification Contract

- **Dependencies:** Default dependencies add zero new packages and pin `pyarrow>=18.0.0`; `[tfds]` pins
  `tensorflow-datasets>=4.9.10` (the first release that restores datasets under protobuf 7) and
  `array-record>=0.9.0; sys_platform != 'win32'`; `[tfds-audio]` adds `tensorflow-cpu>=2.20` on x86_64 Linux and
  `tensorflow>=2.20` on arm64 Linux and Apple-silicon macOS (no Intel macOS wheels exist). Fresh-venv packaging probes
  cover `base`, `vision`, `acoustic`, `hf`, and `tfds` (asserting `tensorflow`, `torch`, and `torchcodec` are not
  installed, that the TFDS and `array_record` read entrypoints work without TensorFlow, and that `jax`, `jaxlib`,
  `scipy`, and `grain` remain unimported on host package import).
- **Offline PR CI + non-gating live smoke (`-m live_sources`):** Required PR jobs run offline without `torch`, adding an
  isolated `[vision,acoustic,hf,tfds]` job running realistic local fixtures modeled on CIFAR-10 (Arrow, Parquet, HF,
  TFDS, `wrap`), ImageNet, COCO panoptic, LaRS, ESC-50, Speech Commands, and AudioSet (DCASE and WILDS keep their own
  domain suites). A separate `[vision,acoustic,tfds-audio]` job runs the `tfds_audio`-marked tests (excluded by default)
  over TFDS datasets storing audio both ways, including a Grain worker run that fails if TensorFlow reaches the worker.
  Live upstream smoke tests run only in a manual/weekly `allow_failure: true` job installing `[vision,acoustic,hf]`
  (Hugging Face Hub and an opt-in Zenodo URI; no live TFDS), triaging upstream drift separately from library/decoder
  regressions. Catalog tests read `<= 16` examples per dataset (the Zenodo smoke, gated on `JUSTDATA_LIVE_ZENODO_URI`
  with its split from `JUSTDATA_LIVE_ZENODO_SPLIT`, default `val`, downloads its whole archive). Each test runs under a
  `120 s` `SIGALRM` and socket timeout, and asserts after the run that its temporary cache, Hugging Face Hub files
  included, stayed within `256 MiB`. `huggingface_hub` reads `HF_HOME` once at import, and collection imports
  `datasets`, so `tests/conftest.py` points `HF_HOME` at a temporary directory before any test module loads, and the
  live suite fails if the Hub cache resolves outside it. The weekly run is a pipeline schedule configured outside the
  repository. The `sources-optional` and `sources-tfds-audio` jobs both gate the distribution build.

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
  `wrap(...)`, explicit `from_records`/`from_columns`/`from_manifest`, and catalog-only generic URIs cover these
  workflows without format bloat or fragile string DSLs; the only local-path URI is the domain-specific
  `dcase2025:<path>` manifest loader (Section 6).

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

### Alternative 8: Reading TFDS `Audio` datasets with TensorFlow in every process, or with no TensorFlow at all

- **Pros:** Calling `builder.as_data_source(...)` in each worker reuses TFDS end to end. Parsing `dataset_info.json` and
  `features.json` directly would avoid TensorFlow everywhere.
- **Cons:** TFDS rebuilds `Audio` with TensorFlow, so every Grain worker would import it (measured: about 11 s, 0.5 GiB
  RSS, and 15 extra OS threads per process), lifting the worker ban; and TFDS's lazy audio decoder runs TensorFlow ops,
  which initialize devices. Reading the metadata files directly re-implements TFDS split and file-format resolution on
  internal modules whose signatures have changed between releases.
- **Reason for Rejection:** Importing TensorFlow once in the main process and reading through public TFDS
  (`to_json`/`from_json`, `deserialize_example_np`, split file instructions) and `array_record` APIs keeps workers
  TensorFlow-free and accelerators untouched, and a serialized-spec equality check fails closed if TFDS changes.

## Non-Functional Requirements

- **Security & Untrusted-Input Bounds:** Enforce `<= 256 MiB` encoded image file cap (audio is bounded by its decoded
  sample budget instead), `<= 32,768` px/side, `<= 64,000,000` decoded pixels, strict grayscale 8/16-bit PNG validation,
  `<= 67,108,864` decoded `float32` audio samples, bounded pre-roll discard ceiling, fail-closed unsupported raw integer
  audio dtypes (including out-of-range TFDS `int64` PCM), and `ValueError` on non-finite, negative, or `> 255.0` float
  RGB arrays. Default `allow_symlinks=False` and `allow_external_paths=False`, ignore dotfiles, reject mixed split
  manifests, provide no default `pickle.loads` decoder in `wrap(...)`, and preserve `zenodo:`, `wilds:`,
  `AdmittedInventory`, and DCASE `SplitLeakageError` guards.
- **Resource & Memory Limits:** Zero open OS FDs at rest on `PipelineBundle`; `max_open_shards=16` per worker process in
  `from_arrow`; `O(1)` open FDs and `O(batch)` RAM in streaming `ColumnarMetadataSource` filters; `O(1)` RAM streaming
  `source_digest()`; and uniform Protocol 5 spawn-RAM warning above `256 MiB` (or `> 25%` available RAM) across all
  active worker sources.
- **Cutover & Compatibility:** Atomically remove `hf_audio:`, `local_audio:`, legacy modality source modules, and `hf:`
  column query options; standardize `(source, spec, *, split=None, ...)` signatures; unify HF cache under
  `<data_dir>/hf`; and keep existing `justdata.inventory.v2` snapshots readable and all 20 vision + 27 acoustic
  `spec.preset_hash()` digests bit-identical under the source redesign (pre-redesign caches/replays fail closed via
  updated digests and `backend_versions`). The later `VisionClassificationSpec.labeled` field re-pinned the 15
  classification presets (including `wilds:*`); the DINOv2 and dense presets are unchanged.

## Risks & Limits

| Risk / Limit                                                                                    | Impact                                                                                                                                                                                                 | Mitigation                                                                                                                                                                                                      |
| ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| In-place file/shard edits preserving size/footer (`stat_assets=False`)                          | Stale cache or replay reuse after in-place asset overwrite.                                                                                                                                            | Document `stat_assets=True` for mutable trees and `admit_inventory()` for SHA-256 content pinning.                                                                                                              |
| Caller forgets to bump `fingerprint` on `wrap` / `from_arrow_table`                             | Stale cache/replay reuse after editing in-memory data or `adapter`.                                                                                                                                    | Record `provenance: "user_fingerprint"` in `ExecutedConfig`; [`docs/sources.md`](../sources.md) and builder docstrings require bumping it. No runtime check: a stale `fingerprint` reuses caches/replays.       |
| Placing cache, sidecar, or inventory outputs on FUSE mounts                                     | Atomic `filelock` / `os.replace` publishing fails or corrupts outputs.                                                                                                                                 | Require local NVMe output directories in Section 6 and `docs/sources.md`.                                                                                                                                       |
| `mmap=True`, compressed shards, or scalar-free `mmap=False` shards on FUSE                      | Remote `mmap` page faults/`SIGBUS`; compressed IPC amplifies random I/O; scalar-free `mmap=False` open reads batch rows via full batch load.                                                           | Document `mmap=False` on remote mounts, uncompressed IPC with `1–8` batches/shard and an ID/label scalar column, and local NVMe staging for multi-epoch training.                                               |
| Large in-memory active sources (`num_workers > 0`), preflight memo RAM, and lazy worker imports | Spawned workers duplicate in-memory buffers (`(1 + num_workers) * nbytes`); Pickler memo uses `O(#objects)` RAM once; lazy `import torch` runs once in workers.                                        | Uniform post-cache Protocol 5 preflight warns above `256 MiB` (guiding to `from_arrow` / `num_workers=0`); post-read/transform worker guards abort on record 0.                                                 |
| `normalize_rgb_array` float range `(1.0, 255.0]` ambiguity                                      | All-positive normalized floats in `[0.0, 255.0]` cannot be distinguished from `[0, 255]` float images.                                                                                                 | Document unnormalized `[0, 255]` or `[0, 1]` contract; reject `< 0.0`, `> 255.0`, and `NaN`/`Inf`.                                                                                                              |
| Row-oriented TFDS metadata reads & `array-record` Windows support                               | Explicit `metadata_columns` on `from_tfds` performs `O(N)` protobuf reads; `array-record` has no Windows wheels.                                                                                       | Default `from_tfds` to identity-only metadata; recommend Arrow staging for repeated filtering; gate `array-record` to `sys_platform != 'win32'` and fail at construction with `ImportError` when it is missing. |
| TensorFlow in the main process for TFDS `Audio` datasets                                        | `[tfds-audio]` adds a large dependency; opening an `Audio` dataset imports TensorFlow once (seconds, ~0.5 GiB RSS), and a GPU `tensorflow` build initialized elsewhere could claim accelerator memory. | Separate opt-in extra with CPU-only `tensorflow-cpu` on x86_64 Linux; no TensorFlow op runs; GPUs/TPUs hidden after opening (warning if TensorFlow was already initialized); workers stay TensorFlow-free.      |
| Multi-million-row JSONL manifest startup speed                                                  | Streaming Python JSON parsing (~100k–300k rows/s) is slower than C++ CSV parsing on very large manifests.                                                                                              | Keep C++ Arrow CSV for CSV/TSV manifests and recommend CSV or Arrow IPC for multi-million-row datasets.                                                                                                         |
| Upstream dataset drift in live smoke tests                                                      | External Hub/Zenodo outages or schema edits can break `-m live_sources`.                                                                                                                               | Keep `live-sources` non-gating (`allow_failure: true`, manual + weekly, `<= 256 MiB` disk cap) with drift-vs-bug triage.                                                                                        |

## Additional Resources

- Repository architecture and invariants: [AGENTS.md](../../AGENTS.md)
- V2 architecture spec: [01-architecture.md](./01-architecture.md)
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
