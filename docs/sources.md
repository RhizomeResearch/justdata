# Data Sources (`xylax.sources`)

`xylax.sources` builds random-access `RecordSource`s for every modality: local folders and manifests, in-memory records
and `pyarrow.Table`s, sharded Arrow IPC files, Hugging Face datasets, prepared TFDS splits, and arbitrary indexable
objects. Sources only **read storage**: they emit raw paths, undecoded media bytes, raw text, labels, and a `"metadata"`
dict. Decoding and tokenization happen later, inside the spec's `HostStage.preprocess`, under the same safety budgets
for every source.

```text
xylax.core  <-  xylax.sources  <-  xylax.jax / xylax.vision / xylax.acoustic / xylax.text / xylax.multimodal
```

Importing `xylax.sources` is cheap: it registers the `hf:` and `tfds:` catalog URIs and imports no backend (`pyarrow`,
`datasets`, `tensorflow_datasets`, `grain`, `jax`, `torch`, or `tensorflow`). Each builder loads its module on first
use. The package adds no default dependency beyond `pyarrow>=18.0.0`.

## Choosing a Source

| Data you have                                                          | Use                                                        | Extra     |
| ---------------------------------------------------------------------- | ---------------------------------------------------------- | --------- |
| `<root>/<split>/<class>/<file>` or a flat folder of media files        | `from_folder(root, split=...)`                             | none      |
| CSV / TSV / JSONL manifest with paths, labels, windows                 | `from_manifest(path, split=..., columns=...)`              | none      |
| Python dicts or column lists (paired images/masks, ...)                | `from_records(...)` / `from_columns(...)`                  | none      |
| A `pyarrow.Table` (for example a small Parquet file)                   | `from_arrow_table(pq.read_table(path), fingerprint=...)`   | none      |
| Uncompressed Arrow IPC shards on local disk                            | `from_arrow(paths_or_glob)`                                | none      |
| A Hugging Face Hub repository or open `datasets.Dataset`               | `"hf:<repo>"` URI or `from_hf(...)`                        | `[hf]`    |
| A prepared TFDS dataset (ArrayRecord)                                  | `"tfds:<name>"` URI or `from_tfds(...)`                    | `[tfds]`¹ |
| Python list, Grain `RandomAccessDataSource`, PyTorch `Dataset`         | `wrap(obj, keys=... or adapter=...)`                       | none      |
| Content-pinned, validated snapshot of any source                       | `xylax.admit_inventory(...)` + `xylax.load_inventory(...)` | none      |
| Benchmark catalogs                                                     | `"zenodo:..."`, `"wilds:..."`, `"shift:..."` URIs          | modality² |
| A benchmark release you downloaded (Cityscapes, ACDC, DCASE 2025, ...) | `from_<dataset>(root, split=...)`                          | modality  |

¹ `[tfds-audio]` for datasets with `Audio` features; see [`from_tfds`](#from_tfds).

² `shift:` downloads (`download=true`) also need `[hf]`; see [datasets.md](datasets.md#driving-scenes-shift).

**URI or builder?** It depends on who chooses where the files live:

- **xylax chooses: use a URI.** A URI names a dataset that xylax downloads, or that a library lays out, under
  `<data_dir>/<scheme>/`: `hf:<repo>[?config=...&revision=...]`, `tfds:<name>`, and the modality catalogs `zenodo:`,
  `wilds:` and `shift:` (after `import xylax.vision`). Pass `split=` and, optionally, `data_dir=` to `xylax.load`. Every
  URI has a typed function with the same behavior (`from_hf`, `from_tfds`, and, in `xylax.vision.host.sources`,
  `load_shift_splits`, `load_zenodo_imagefolder_splits` and `load_wilds_vision_splits`).
- **You choose: use a builder.** Files you wrote or extracted are read by a Python function that takes their location:
  the generic builders above for your own data, and `from_<dataset>(root, *, split, ...)` for a benchmark release you
  downloaded. Those live in `xylax.vision.datasets` ([list](datasets.md#local-benchmark-releases)),
  `xylax.acoustic.datasets` ([DCASE 2025](dcase2025.md)), `xylax.text.datasets` (`from_uk_lex`), and
  `xylax.multimodal.datasets` (`from_mm_imdb`). Pass the source to `xylax.load` without `split=`.

A URI never contains a path, so there are no `folder:`, `manifest:` or `arrow:` prefixes, and no column query options.
Loading a downloaded release by its dataset name (`xylax.load("acdc", ...)`) raises a `ValueError` that names its
builder. The pre-2.0 `hf_audio:` and `local_audio:` prefixes are gone and raise `ValueError` pointing here.

## Loading a Source

Runnable versions of every builder below live in [`examples/sources/`](../examples/README.md#sources), and
[datasets.md](datasets.md) lists ready-made recipes for popular datasets.

Every loader entrypoint (`xylax.load`, `xylax.load_replay_epoch`, `create_minic_datasets`,
`create_audio_corruption_datasets`, `load_bucketed_eval`, `xylax.create_corruption_datasets`) takes
`(source, spec, *, split=None, ...)`:

- a URI string (or a sequence of URIs) requires `split=` (one name or a sequence of names);
- a `RecordSource` (or a sequence of them, concatenated) requires `split=None`;
- mixed URI / `RecordSource` sequences raise `ValueError`.

```python
import xylax
from xylax.core.specs import LoaderOptions
from xylax.sources import from_folder
import xylax.vision  # noqa: F401
from xylax.vision.specs import VisionClassificationSpec

options = LoaderOptions(global_batch_size=64, mode="train", seed=0, num_workers=4)
spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)

# A catalog URI names the dataset; split= picks the split.
from_uri = xylax.load("hf:ylecun/mnist", spec, split="train", loader_options=options)
# A RecordSource is already one split, so split= stays None.
from_disk = xylax.load(
    from_folder("/data/digits", split="train"), spec, loader_options=options
)
```

Before spawning workers, `load()` checks the source's top-level keys (`record_keys()`) against the keys the spec needs.
A source that emits `img` instead of `image` fails immediately with the `columns={...}` rename to apply, instead of
failing inside a worker.

## Builders

All builders below normalize negative indices, emit a matching `metadata["example_id"]` from both
`source.get_record_metadata(idx)` and `source[idx]["metadata"]`, hold no open file descriptors at rest, and pickle into
spawned workers. All builders except `from_folder` and `wrap` accept the payload projection keywords `columns`,
`class_to_index`, and `drop_unmapped` (see [Projection](#projection-and-metadata)) plus leaf `metadata_columns`. For
`from_folder` and `wrap` sources, apply the same projection afterwards with `project(source, columns=...)`.

### `from_folder`

```python
from xylax.sources import from_folder

train = from_folder("/data/imagenet", split="train")  # <root>/train/<class>/<file>
unlabeled = from_folder("/data/unlabeled", layout="unlabeled")  # <root>/<file>
```

- Emits `path` and, for class-folder trees, `label` (an `int64` class index). Both vision and acoustic specs read these
  keys directly.
- `layout="auto"` picks `"class_folders"` or `"unlabeled"` from the tree and fails closed on ambiguous structures.
- With `split` set, the class vocabulary is the sorted union of class directories across sibling split directories, so a
  `val` split missing some classes keeps the same indices as `train`. Pass `classes=[...]` to pin it; unknown class
  directories then raise `ValueError`, as does `classes` on a tree that resolves to `"unlabeled"`.
- Dotfiles are ignored. `extensions` defaults to common image and audio suffixes (`"all"` disables the filter). Symlinks
  are rejected unless `allow_symlinks=True`, which still confines them to `root`.
- `example_id` is the POSIX path relative to `root`; metadata adds `filename`, `class_name`, and `class_index`.

### `from_manifest`

```python
from xylax.sources import from_manifest

esc50_fold5 = from_manifest(
    "ESC-50-master/meta/esc50.csv",
    base_dir="ESC-50-master/audio",
    split_column="fold",
    split="5",
    columns={"path": "filename", "label": "target"},
    metadata_columns=["category"],
    dataset_name="esc50",
)
```

- Formats: CSV, TSV (`.tsv`, `.tab`), and JSONL (`format="auto"` picks by suffix). CSV/TSV parse with Arrow's C++
  reader; ID, path, and split columns stay strings (`"0042"` keeps its leading zeros), empty cells are nulls, and
  timestamps are never inferred. JSONL streams line by line (bounded at `MAX_JSONL_LINE_BYTES = 16 MiB`) with a
  deterministic type-promotion lattice and supports list cells — including multi-label string lists
  (`["EU", "TAXATION"]`) mapped via `class_to_index`.
- Splits: rows carry `split_column` (default `"split"`). A split-tagged manifest requires `split=`, and a `split` no row
  carries raises `ValueError` listing the available splits; a manifest with some untagged rows is rejected; pass
  `split_column=None` for split-less manifests.
- Paths: path columns (explicit `path_columns`, or inferred from columns mapped to `path`, `image`, `mask`,
  `panoptic_mask`, or `audio`) resolve against `base_dir` (default: the manifest's directory). Paths escaping `base_dir`
  and symlinks are rejected unless `allow_external_paths=True` / `allow_symlinks=True`. Empty path cells stay `None`
  (for example optional segmentation masks).
- Audio windows: `start_time` / `end_time` columns (seconds) are decoded as windows; the host decoder seeks to the
  window instead of decoding the whole file. `end_time` of `None` or `0.0` means "to the end of the clip".
- Cells must be scalars or lists; nested objects (such as panoptic `segments` tables) are rejected, so build those with
  `from_records` / `from_columns` or store them in Arrow.
- Size & lazy JSONL (`in_memory`): `in_memory="auto"` (default) keeps CSV/TSV and small JSONL manifests (`< 16 MiB`) in
  memory as a `TabularRecordSource`, and switches JSONL files `>= 16 MiB` to `LazyJsonlRecordSource`, which indexes
  12-byte `(offset, length)` line spans once and reads payload lines on demand via thread-safe `os.pread` while keeping
  only metadata and path columns in memory. Both modes produce bit-identical `source_digest()`, `describe_source()`, and
  records. Pass `in_memory=True` or `in_memory=False` on JSONL explicitly (`in_memory=False` raises `ValueError` on
  CSV/TSV). For multi-million-row indexes or network mounts, prefer sharded uncompressed Arrow IPC with `from_arrow`.

### `from_records` and `from_columns`

```python
from xylax.sources import from_columns

lars = from_columns(
    {"image": image_paths, "mask": mask_paths},
    path_columns=("image", "mask"),
    base_dir="/data/lars",
)
```

Build a source from a sequence of dicts or a mapping of equal-length columns (ragged record keys fill with `None`). Path
columns are checked against `base_dir` when it is set, and symlinked paths are rejected unless `allow_symlinks=True`.
Values must be Arrow-convertible; pass arbitrary Python objects through `wrap(...)` instead.

### `from_arrow_table` (and Parquet)

```python
import pyarrow.parquet as pq

from xylax.sources import from_arrow_table

source = from_arrow_table(
    pq.read_table("train.parquet"),
    fingerprint="train.parquet@sha256:...",
    columns={"image": "img"},
)
```

Serves a caller-owned `pyarrow.Table`. Without `fingerprint` the source is `"unverified"` (see
[Provenance](#provenance-caching-and-replay)); set it to a value that changes whenever the table content does. The table
is copied into each spawned worker, so this route suits tables that fit comfortably in RAM `1 + num_workers` times;
convert larger Parquet datasets to Arrow IPC and use `from_arrow`.

A zero-copy view such as `table.slice(start, length)` still references its parent's buffers, and pickling it ships every
parent chunk the slice overlaps (the whole table when it has one chunk) to every worker. Pass a compacted copy instead,
for example `table.take(pa.array(range(start, start + length)))`.

### `from_arrow`

```python
from xylax.sources import from_arrow

source = from_arrow("/nvme/shards/train-*.arrow", columns={"image": "img"})
```

- Accepts one path, a sorted glob, or a sequence of paths to **uncompressed Arrow IPC files** with identical schemas.
  IPC streams raise `ValueError`, and `xylax.inventory.v1` / `xylax.cache.v1` directories are redirected to
  `open_inventory` / `CachePolicy`.
- Record-batch offsets are indexed once at construction through PyArrow (non-uniform batch sizes are fine) without
  touching binary payload pages. Records are then read through a per-process LRU pool of at most `max_open_shards`
  handles; read errors name the shard path, shard index, and local row.
- `mmap=True` (default) memory-maps shards; use `mmap=False` on network mounts. With `mmap=False` and
  `drop_unmapped=True`, only mapped payload columns and retained metadata columns are read.
- The digest is portable across hosts and mount points: relative shard key, size, row count, and footer hash (no
  `mtime_ns` unless `stat_assets=True`).

### `from_hf`

```python
from xylax.sources import from_hf

cifar = from_hf("uoft-cs/cifar10", split="test", columns={"image": "img"})
librispeech = from_hf(
    "hf-internal-testing/librispeech_asr_dummy", config_name="clean", split="validation"
)
```

- Accepts a repository name (with required `split`, cached under `<data_dir>/hf`) or an open map-style
  `datasets.Dataset`. One backend serves vision, acoustic, text, and multimodal specs.
- Every `Image` and `Audio` feature, including nested ones, is cast to `decode=False`, so Hugging Face never decodes
  media (no `torchcodec`); xylax's host decoders do.
- `IterableDataset`s, `with_transform`, and custom or column-subsetted formats are rejected; call `ds.reset_format()`
  first. Metadata stays aligned with `.select()`, `.filter()`, `.shard()`, and `.train_test_split()` views.
- `hf:<repo>?config=<name>&revision=<rev>` is the URI form; any other query option raises `ValueError`.
- `datasets>=4` no longer runs dataset loading scripts, so repositories that ship only a `<name>.py` script (for example
  `google/speech_commands` and `frgfm/imagenette`) fail to load. Use a parquet copy of the dataset or its original
  files; [datasets.md](datasets.md) lists working repositories.

### `from_tfds`

```python
from xylax.sources import from_tfds

speech = from_tfds(
    "speech_commands", split="test", data_dir="/data/tensorflow_datasets"
)
```

- Reads **prepared** TFDS ArrayRecord splits by name (under `data_dir`) or builder directory; it never downloads or
  prepares data. `split` is required and supports slices. A missing `array-record` raises `ImportError` when the source
  is built, not on the first read.
- Encoded `Image` features stay raw bytes, decoded on the host by xylax.
- `Audio` features follow how the dataset stored them:
  - `lazy_decode=True` keeps the original file. It is emitted as `{"bytes": ..., "fallback_sample_rate": rate}` and
    decoded on the host by xylax (with its size and sample budgets); container headers stay authoritative over the
    declared rate.
  - The TFDS default (`lazy_decode=False`, used by catalog datasets such as `speech_commands`) stores PCM decoded at
    preparation time. It is emitted as `{"array": pcm, "sampling_rate": rate}`; TFDS's 16-bit-in-`int64` PCM is
    range-checked into `int16`.
- Metadata is identity-only by default (`dataset`, `split`, `example_id`); opt scalar fields in with `metadata_columns`.
  Each such read decodes a record, so stage to Arrow for repeated filtering.
- `tfds:<name>` resolves under `<data_dir>/tfds`.

#### TensorFlow and Audio datasets

TFDS can only restore `Audio` features with TensorFlow installed, so opening a dataset that has them needs the
`[tfds-audio]` extra (without it, `from_tfds` raises `ImportError` naming the extra). Image-only and tensor datasets
need only `[tfds]` and never import TensorFlow. With `[tfds-audio]`:

- TensorFlow is the CPU-only `tensorflow-cpu` build on x86_64 Linux, which cannot use a GPU or TPU. Arm64 Linux and
  Apple-silicon macOS get `tensorflow`; Intel macOS gets no TensorFlow (none is published for it), and Windows is
  unsupported (no `array-record` wheels).
- TensorFlow is imported only in the process that calls `from_tfds`, once, while TFDS reads the dataset's feature
  description (several seconds and roughly 0.5 GiB of RAM). xylax then reads records through `array_record` with
  stand-in features that store audio as plain tensors, so no TensorFlow op ever runs, TensorFlow never initializes a
  device, and Grain workers never import it.
- xylax also hides GPUs and TPUs from that TensorFlow (`tf.config.set_visible_devices([], ...)`), so code that later
  runs TensorFlow in the same process still cannot claim accelerator memory that JAX uses. If TensorFlow was already
  initialized before `from_tfds`, its devices cannot be hidden anymore, and xylax logs a warning.
- Do not install `tensorflow-cpu` next to a GPU `tensorflow` build: both install the same `tensorflow` package.

### `wrap`

```python
from xylax.sources import wrap

source = wrap(
    torch_dataset,  # any object with __len__ and __getitem__
    keys=("image", "label"),  # name tuple items; or pass a picklable adapter=
    fingerprint="my-dataset-v3",
)
```

- Duck-types `__len__` / `__getitem__` (no `grain` or `torch` import) and accepts Python sequences, Grain
  `RandomAccessDataSource`s (`ArrayRecordDataSource`, `bagz.Reader`, ...), and PyTorch map-style datasets.
- Items are dicts, tuples named by `keys`, or anything a picklable `adapter` turns into a dict (for example a function
  deserializing ArrayRecord bytes; there is no built-in `pickle.loads` decoder). CPU tensors become NumPy arrays; GPU
  tensors and tensors requiring gradients raise `ValueError`. Float images must be unnormalized `[0, 1]` or `[0, 255]`
  values: vision normalization raises `ValueError` on negative, `> 255`, or non-finite inputs.
- `metadata_fn(idx)` supplies metadata without reading the item, which keeps `MetadataFilter` cheap.
- `wrap` takes no projection keywords; rename keys through `keys=` / `adapter=` or with `project(...)`.
- See [Workers](#workers-and-pytorch-datasets) for `num_workers` rules.

## Projection and Metadata

Payload projection and metadata selection are separate:

- **`columns` / `class_to_index` / `drop_unmapped`** reshape the record payload, on any builder or post hoc with
  `xylax.sources.project(source, ...)`, which returns a `ProjectedRecordSource` whose `.projection` is the serializable
  `SchemaProjection` hashed into the source digest (including over `wrap(...)`, `ConcatRecordSource`, or
  `AdmittedInventory`). `columns={"target": "source_column"}` renames in place and keeps other columns (target
  collisions raise `ValueError`); `drop_unmapped=True` keeps only mapped columns plus `metadata`. `class_to_index` maps
  string labels (or lists of strings) in `"label"` to `int64` and raises on unknown classes; unlabeled rows pass
  through. Projection never changes metadata.
- **`metadata_columns`** is a leaf option choosing which source columns become `metadata` entries. The default retains
  scalar columns (booleans, integers, floats, strings) while automatically excluding canonical text payload columns
  (`"text"`, `"text_pair"`) and any source column mapped to them via `columns={"text": ...}` (so full document prose
  never bloats `metadata.arrow` or `MetadataSidecar`), and skips the reserved transport keys `row_id`,
  `row_fingerprint`, `view_id`, and `view_fingerprint` with a warning. Pass an explicit list or mapping to select,
  rename (for example `{"src_row_id": "row_id"}`), or opt short text/binary ID columns (`<= 256` bytes of UTF-8) into
  metadata; for multi-prose scientific tables with extra unmapped text columns (`abstract`, `ocr_text`), pass an
  explicit scalar `metadata_columns=[...]`.

Columnar sources (folder, manifest, records/columns, Arrow table, Arrow IPC, Hugging Face, and the `shift:` catalog)
stream metadata as Arrow batches, so `pre_filter=filter_by_metadata(...)` and `groupby_metadata(...)` scan only the
requested columns without reading images or audio. Other sources fall back to `get_record_metadata(idx)` per record.

## Host Decoding and Input Selection

Sources hand undecoded payloads to the spec's host stage:

- **Vision:** `DecodeVisionImage` decodes `image` bytes or paths (falling back to a top-level `path`) and moves `path` /
  `filename` into metadata. `VisionPairedSegmentationSpec` decodes `mask` paths as 8/16-bit grayscale PNGs
  (`mask_dtype="auto"`). `VisionDenseSpec` target families decode their own annotations while validating: `semantic`
  decodes `mask` the same way (its `mask_dtype`), and `panoptic` decodes COCO RGB `panoptic_mask` PNGs to `int64` IDs.
  Masks are 2-D `[H, W]`. Mask-free evaluation rows are allowed.
- **Acoustic:** `PreprocessWaveformTransform` decodes `audio` bytes/paths, `path`, or in-memory `waveform`s, seeks
  `[start_time, end_time]` windows, and normalizes `label` (integers to `int64`, floats to `float32`, lists to arrays;
  string labels need `class_to_index`).
- **Text & Multimodal:** `TokenizeAndPackTextOp`, `TokenizeUnwindowedTextOp`, and `PackPretokenizedTextOp` consume raw
  `text` / `text_pair` strings or unpadded `input_ids` in `HostStage.preprocess` and emit compact numeric `int32`/`bool`
  tensors; `VisionTextSpec` merges vision and text host stages in one `SelectInputKeys` boundary.

Built-in specs start their host stage with `SelectInputKeys`, which drops top-level keys the spec does not consume (for
example extra manifest columns) before they reach batching, caches, or the device. If you write a custom `PipelineSpec`
for a multi-column source, prepend `SelectInputKeys(...)` to its preprocess stage or build the source with
`drop_unmapped=True`, so that unconsumed string columns never reach `DevicePrefetcher` or `ArrowRecordWriter`.

## Provenance, Caching, and Replay

Every source reports a `SourceProvenance(mode, digest)`:

| Mode                 | Produced by                                                                                                          |
| -------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `"verified"`         | Folder, manifest, records/columns, Arrow IPC, Hugging Face (with a dataset fingerprint), TFDS, URIs                  |
| `"user_fingerprint"` | `from_arrow_table(..., fingerprint=...)`, `wrap(..., fingerprint=...)`                                               |
| `"unverified"`       | Without `fingerprint`: `from_arrow_table`, and `wrap` over a non-`RecordSource` or with an `adapter` / `metadata_fn` |

Combinators (`ConcatRecordSource`, subsets, `project`) take the weakest child mode. Unverified sources load and iterate
normally (with a warning), but `CachePolicy` raises `CacheError("unverified_source_provenance")` and
`load_replay_epoch()` raises `ReplayError("unsupported_replay", "unverified_source_provenance")`, because a cache or
replay cursor cannot be checked against an unknown source. Pass a `fingerprint` that changes whenever the data or
adapter changes.

Digests are portable: they hash relative paths, manifest bytes, Arrow footers, or dataset fingerprints, never absolute
roots or `mtime_ns` (`from_records` / `from_columns` hash path cells relative to `base_dir`, or to the working directory
when no `base_dir` is given; `from_manifest` hashes its `base_dir` relative to the manifest's directory). In-place edits
that keep file sizes and footers unchanged are therefore invisible; use `stat_assets=True` for mutable trees, or
`admit_inventory()` to pin content by SHA-256. `ExecutedConfig["source"]` records `provenance`, `source_digest`, and the
source tree `descriptors`, and `PipelineBundle.describe()` prints them under `[Source]`.

## Workers and PyTorch Datasets

With `num_workers > 0`, `load()` pickles the active source once before spawning workers:

- unpicklable members (lambdas, closures, open handles) raise `TypeError`;
- references to `torch`, `torchvision`, `torchaudio`, `torchcodec`, `tensorflow`, or xylax device packages raise
  `RuntimeError`, because workers must stay free of those frameworks;
- a warning is logged when `num_workers` copies of the pickled source exceed 256 MiB or 25% of available RAM.

To use a PyTorch map-style dataset, either load with `num_workers=0`, extract its file paths and labels into
`from_records` / `from_columns`, or stage it once: load it with `num_workers=0`, a `fingerprint`, and a local
`CachePolicy` (which materializes eagerly); later loads with `num_workers=4` hit the cache, so workers read the local
Arrow store instead of the wrapped dataset.

## Cloud Storage (GCS, Amazon S3)

xylax has no cloud SDK dependency; train from local disk:

1. Store data as uncompressed Arrow IPC shards with an ID or label scalar column and roughly 1–8 record batches per
   shard (or as TFDS ArrayRecord splits).
1. Copy shards once to local NVMe (`gcloud storage cp`, `aws s3 cp`) and open them with `from_arrow(...)`.
   Alternatively, mount the bucket (`gcsfuse`, Mountpoint for S3), open it with `from_arrow(..., mmap=False)` (never
   `mmap=True` on FUSE), and run one staging `load(...)` with `LoaderOptions(num_workers=1, ...)` and
   `cache=CachePolicy(path=<local dir>, max_bytes=..., max_examples=...)`, which materializes the cache eagerly.
1. Train with `num_workers=4` from the local copy, or repeat the same `load(...)` with the same source and
   `CachePolicy`: worker count is not part of the cache fingerprint, so it hits the cache and workers read the local
   Arrow store.

`CachePolicy.path`, `MetadataSidecar.path`, and `admit_inventory(snapshot_dir=...)` must be local paths: they publish
through file locks and atomic renames, which FUSE mounts do not support reliably.

## Dataset Recipes

[datasets.md](datasets.md) gives the source call, preset, and download notes for CIFAR, MNIST, Imagenette, ImageNet,
Food-101, WILDS, SHIFT, Speech Commands, ESC-50, UrbanSound8K, AudioSet, DCASE 2025, and more, backed by the runnable
catalogs [`examples/vision/popular_datasets.py`](../examples/vision/popular_datasets.py) and
[`examples/acoustic/popular_datasets.py`](../examples/acoustic/popular_datasets.py) (SHIFT by
[`examples/vision/shift_multitask.py`](../examples/vision/shift_multitask.py)).

## Testing

- Default suite (offline): `uv run pytest`.
- Optional backends (offline, local fixtures; CI job `sources-optional`):
  `XYLAX_REQUIRE_OPTIONAL_SOURCES=1 uv run --locked --extra vision --extra acoustic --extra hf --extra tfds pytest tests/sources/test_hf_source.py tests/sources/test_tfds_source.py tests/sources/test_realistic_datasets.py`.
  Without the variable, tests needing a missing backend are skipped.
- TFDS `Audio` datasets (TensorFlow; CI job `sources-tfds-audio`):
  `XYLAX_REQUIRE_OPTIONAL_SOURCES=1 uv run --locked --extra vision --extra acoustic --extra tfds-audio pytest -o addopts= -m tfds_audio tests/sources/test_tfds_source.py tests/sources/test_realistic_datasets.py`.
- Live upstream smoke tests (network, non-gating manual/weekly CI job `live-sources`):
  `uv run --locked --extra vision --extra acoustic --extra hf pytest -o addopts= -m live_sources`. The Zenodo case runs
  only when `XYLAX_LIVE_ZENODO_URI` names an archive (for example `zenodo:<record>?file=<name>`);
  `XYLAX_LIVE_ZENODO_SPLIT` picks its split (default `val`). The SHIFT case downloads one 51 MB label file and checks
  its SHA-256, indexing, metadata filtering, and the missing-file message.
