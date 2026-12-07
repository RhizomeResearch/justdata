# DCASE 2025 Task 1

`justdata.acoustic.dcase2025` provides split-safe dataset builders (`make_source_dataset`, `make_target_dataset`),
manifest/row parsers, and split-leakage guards (`SplitLeakageError`, `assert_stats_allowed`) for DCASE 2025 Task 1
acoustic scene classification. All manifest parsing, `DCASE2025RecordSource`, and split-safety symbols are implemented
JAX-free in `justdata.acoustic.host.sources.dcase2025` and re-exported from `justdata.acoustic.dcase2025` and
`justdata.acoustic`.

General acoustic loading is in [acoustic.md](acoustic.md), and statistics outside DCASE in
[extending.md](extending.md#dataset-statistics). Runnable scripts:
[`dcase2025_efficientat.py`](../examples/acoustic/dcase2025_efficientat.py),
[`compute_dcase_source_stats.py`](../examples/acoustic/compute_dcase_source_stats.py), and
[`create_audio_corruptions.py`](../examples/acoustic/create_audio_corruptions.py).

## Direct EfficientAT 1-second view

```python
import justdata
import justdata.acoustic  # registers acoustic presets and URI source loaders
from justdata.acoustic import AudioPreset
from justdata.core import LoaderOptions

spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")

bundle = justdata.load(
    "dcase2025_task1",
    spec,
    split="dev_train_25",
    loader_options=LoaderOptions(
        global_batch_size=64,
        mode="train",
        seed=0,
        metadata_mode="numeric_only",
    ),
    data_dir="/path/to/dcase",
)

with bundle.iter_ready(epoch=0) as batches:
    batch = next(iter(batches))
    features = batch["features"]  # float32 [64, 1, 128, 100] on JAX device
    labels = batch["label"]
    padding_mask = batch["padding_mask"]
```

## Split safety

Statistics are allowed on `dev_train_25` and blocked on `dev_test` and `eval` by default (`allow_stats_on_split`),
raising `SplitLeakageError` to prevent accidental target leakage:

```python
from justdata.acoustic.dcase2025 import assert_stats_allowed

assert_stats_allowed("dev_train_25")
```

Use `allow_override=True` only when an experimental protocol explicitly permits it. Device group tables
(`known_train_devices`, `real_devices`, `simulated_devices`) and manifest parsers (`parse_scene_from_row`,
`parse_device_from_row`, `parse_city_from_row`, `parse_source_recording_id`) are exported from
`justdata.acoustic.dcase2025`.

`assert_stats_allowed` knows only `dev_train_25`, `dev_test`, and `eval`; any other split name raises plain `ValueError`
(`Unknown DCASE 2025 split`). `SplitLeakageError` subclasses `ValueError`, and `allow_override=True` downgrades it to a
`RuntimeWarning`.

## Manifest format

Load DCASE data as `dcase2025_task1` with `data_dir`, or as `dcase2025:<path>` for an explicit manifest path (relative
paths are looked up under `data_dir` first when one is given). `dcase2025_task1:<path>` names and a bare `dcase2025:`
without `data_dir` raise `ValueError`.

**Finding the manifest:**

- A `data_dir` (or `dcase2025:` path) that is a directory resolves to the first existing file among `manifest.csv`,
  `metadata.csv`, `dcase2025_task1.csv`, `manifest.tsv`, `metadata.tsv`, `manifest.jsonl`, and `metadata.jsonl`.
  Otherwise loading raises `ValueError`. Any other file must be named explicitly with `dcase2025:<path>`.
- Manifests are parsed strictly by `justdata.sources.from_manifest`, so ragged rows raise. `.csv` files are always read
  as comma-separated. Use a `.tsv` / `.tab` suffix for tab-separated files, or `.jsonl`.

**Columns:**

- **Audio path:** one of `path`, `audio_path`, `filepath`, `file_path`, or `filename`. Relative paths resolve against
  the manifest's directory, then `data_dir`.
- **Split:** `split`, `subset`, or `partition`. Values must be the requested split names (`dev_train_25`, `dev_test`,
  `eval`).
- **Scene:** `scene_label`, `scene`, `scene_name`, `class_name`, or a `label` / `target` holding a class name or index,
  falling back to the filename. Records carry an integer `label` (index into `DCASE_CLASSES`) when any row of the split
  parses a scene; rows without a parsable scene then get `-1`.
- **Device:** `device`, `device_id`, `recording_device`, `source_device`, or `domain`, falling back to the last `a`–`d`
  / `s1`–`s10` filename token. A row whose device cannot be parsed raises `ValueError`, unless its split is `eval`, in
  which case the device becomes `"unknown"`.
- **City, location, segment, and source recording:** `city`, `location_id`, `segment_id`, and `source_recording_id` are
  read from same-named columns, or parsed from DCASE-style filenames such as `airport-lisbon-1000-40000-0-a.wav` (scene,
  city, location, segment, device).
- **Optional:** `example_id`, `clip_id`, `source_id`, `start_time` / `end_time` (or `start` / `end`), and `fold`. Window
  bounds are seconds: `AudioDecoder.decode_window` seeks and decodes only that window, an empty or `0` bound means the
  clip start or end, and `end_time <= start_time` otherwise raises `ValueError` at decode time.

```text
filename,scene_label,split
audio/airport-lisbon-1000-40000-0-a.wav,airport,dev_train_25
audio/bus-lyon-1001-40001-3-s2.wav,bus,dev_train_25
audio/park-vienna-1002-40002-7-b.wav,park,dev_test
```

Each record's manifest metadata includes `dataset`, `split`, `example_id`, `clip_id`, `source_id`, `filename`, `path`,
`start_time`, `end_time`, `scene_label`, `scene_id`, `device`, `device_type` (`real` / `simulated` / `unknown`),
`is_known_device`, `city`, `location_id`, `segment_id`, `source_recording_id`, and `fold`. `pre_filter` and `groupby`
read these fields without decoding audio.

A DCASE manifest (`dcase2025:` or `dcase2025_task1`) in which some rows carry a `split` / `subset` / `partition` value
and others do not raises `ValueError` naming the first split-less row, because that row would be served to every
requested split, including both a stats split and a test split. A manifest in which no row has a split value serves
every row to each requested split. `justdata.sources.from_manifest` likewise rejects manifests that mix rows with and
without a `split_column` value.

## Source stats for DCASE device A

`justdata.acoustic.stats.compute_feature_stats` requires a single-host (`topology.process_count == 1`) evaluation-mode
(`bundle.mode == "eval"`) `PipelineBundle` so preprocessing and frontends are deterministic and `drop_remainder=False`
retains every real example. Because `make_source_dataset` defaults to `mode="train"` on `"dev_train_25"` when
`loader_options=None`, pass an explicit eval-mode `LoaderOptions` when building a `stats_bundle`:

```python
import justdata.acoustic
from justdata.acoustic.dcase2025 import make_source_dataset
from justdata.acoustic.stats import compute_feature_stats
from justdata.core import LoaderOptions

stats_bundle = make_source_dataset(
    split="dev_train_25",
    source_domain={"device": "A"},
    spec="dcase2025_task1_efficientat_32k_1s",
    loader_options=LoaderOptions(global_batch_size=64, mode="eval"),
    data_dir="/path/to/dcase",
)

# Defaults: feature_key="features", axes=("time",), groupby="device", cutpoint="device_frontend"
stats = compute_feature_stats(
    stats_bundle,
    axes=("time",),
    groupby="device",
)
```

Why `feature_key="features"` is the default: at `cutpoint="device_frontend"`, every acoustic frontend emits canonical
`"features"` prior to final `output_key` layout remapping (even for presets whose final model input key is `"inputs"`,
such as `dcase2025_task1_native_44k_1s`). `compute_feature_stats` validates every split recorded in `bundle.config` via
`assert_stats_allowed(split, allow_override=allow_override)` (including the `dcase2025_task1` source descriptors, so
bundles served from a `CachePolicy` cache keep the guard), streams valid (`padding_mask == True`) rows through
`justdata.jax.etl`, joins string `groupby` keys in the main process via `source.get_record_metadata(idx)` (zero strings
over worker IPC), and accumulates exact `np.float64` Welford/Chan statistics (returning `np.float32` `mean`/`std`
arrays). Pass `cutpoint=None` and `feature_key=spec.output_key or "features"` if you instead want statistics after full
post-frontend normalization and layout conversion.

`stats` maps each group value (`"all"` when `groupby=None`) to `{"mean", "std", "count", "axes", "feature_key"}`.
`count` is the number of reduced positions (clips × frames for `axes=("time",)`).

- **Default cutpoint:** at `cutpoint="device_frontend"` the features are canonical `[B, T, F, C]`. Reducing over time
  therefore leaves `[F, C]`: `stats["A"]["mean"].shape == (128, 1)` for `dcase2025_task1_efficientat_32k_1s`.
- **`cutpoint=None`:** reduces the final layout instead, e.g. `(128,)` for the `btf` native preset.
- **`groupby`:** reads record metadata. The default `"device"` exists only on DCASE sources and raises `KeyError`
  elsewhere.

## Target datasets and metadata filtering

`make_source_dataset` and `make_target_dataset` both return a `PipelineBundle`:

```python
from justdata.acoustic.dcase2025 import make_source_dataset, make_target_dataset
from justdata.core import LoaderOptions, filter_by_metadata

train_bundle = make_source_dataset(
    split="dev_train_25",
    source_domain={"device": "A"},
    spec="dcase2025_task1_efficientat_32k_1s",
    loader_options=LoaderOptions(global_batch_size=64, mode="train", seed=0),
    pre_filter=filter_by_metadata(city_in=("vienna", "lyon")),
    data_dir="/path/to/dcase",
)

target_bundle = make_target_dataset(
    split="dev_test",
    target_domain={"device": "B"},
    spec="dcase2025_task1_efficientat_32k_1s",
    loader_options=LoaderOptions(global_batch_size=64, mode="eval"),
    data_dir="/path/to/dcase",
)
```

Key filtering rules:

- `source_domain` / `target_domain` are converted to a serializable `MetadataFilter` via `filter_by_metadata(**domain)`.
  When `pre_filter` is also supplied, they compose via `filter_by_metadata(**domain) & pre_filter`.
- All filtering runs upfront over manifest metadata (`source.get_record_metadata(i)`) before waveform decoding, building
  an exact `IndexedRecordSource` whose filter definition and selected-index SHA-256 hash into `ExecutedConfig`,
  `CachePolicy`, and `ReplayState` v2.
- Raw anonymous callables and post-index dynamic `filter_fn` are rejected. Use
  `MetadataFilter(name, version, predicate)` for custom named manifest predicates, or
  `groupby_metadata(source, "device")` to build per-group `MetadataFilter`s.
- Default modes when `loader_options=None`: `make_source_dataset` uses `mode="train"` on `"dev_train_25"` (and
  `mode="eval"` on other splits) with `allow_stats=True`; `make_target_dataset` defaults to `split="dev_test"`,
  `mode="eval"`, and `allow_stats=False`. Whenever `loader_options` is passed explicitly, its `mode` is honored
  verbatim.
- `allow_stats=True` runs `assert_stats_allowed(split, allow_override=allow_override)` before loading. With it,
  `make_source_dataset(split="dev_test")` raises `SplitLeakageError`, and a split name outside `dev_train_25` /
  `dev_test` / `eval` raises `ValueError`. Pass `allow_stats=False` to build bundles over non-DCASE splits (e.g. an
  `hf:` `"train"` split).

## Metadata modes and sidecars

`LoaderOptions.metadata_mode` defaults to `"numeric_only"`, keeping batches purely numeric for JAX device transfers. To
retain string fields (`device`, `city`, `scene_label`, `filename`, `source_id`) for downstream evaluation joins, attach
a `MetadataSidecar` (flushed atomically in the main process on iterator `.close()` for single-host runs, or built
immutably via `MetadataSidecar.from_metadata` for multi-host runs):

```python
import justdata
from justdata.acoustic import AudioPreset
from justdata.core import LoaderOptions, MetadataSidecar

spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
sidecar = MetadataSidecar(path="dcase_metadata.jsonl", policy="resume")

bundle = justdata.load(
    "dcase2025_task1",
    spec,
    split="dev_test",
    loader_options=LoaderOptions(
        global_batch_size=64,
        mode="eval",
        metadata_mode="numeric_only",
    ),
    data_dir="/path/to/dcase",
    sidecar=sidecar,
)
```

For interactive inspection of original strings on host without device transfer, call
`bundle.iter_host(metadata_mode="full")`. DCASE evaluation metrics (`macro_classwise_accuracy`, `per_device_accuracy`,
`per_scene_accuracy`, `confusion_matrix`) live in `justdata.acoustic.evals`.
