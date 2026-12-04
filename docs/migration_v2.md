# Migrating from `justdata` v1.7.0 to v2.0.0

`justdata` v2.0.0 is a breaking major release that removes `tensorflow`, `tf.data`, `torch`, `torchcodec`, and `librosa`
from runtime dependencies and replaces them with a **JAX-free Google Grain + NumPy host layer** and a **pure-JAX device
layer**.

If you need to stay on TensorFlow or v1 APIs, pin:

```toml
dependencies = ["justdata>=1.7,<2.0"]
```

______________________________________________________________________

## 1. Dependencies and extras

| v1.7.0                                                                                              | v2.0.0                                                                                                           | Action                                                                                                                                                                                       |
| :-------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Core installed `loguru`, `tensorflow>=2.18.1`, and `tensorflow-datasets>=4.9.9`                     | Core installs `grain`, `numpy`, `pyarrow`, `jax`, `loguru`, `filelock`, `threadpoolctl`                          | Remove `tensorflow-cpu` / `exclude-dependencies` workarounds and `configure_tensorflow_cpu(...)`. Install your JAX accelerator plugin (`jax[cuda12]`, `jax[tpu]`) separately if needed.      |
| `[vision]` installed `datasets[vision]`, `filelock`, and `pillow`                                   | `[vision]` installs `pillow` and `opencv-python-headless`; `filelock` moved to core; `[hf]` installs `datasets`  | Change `justdata[vision]` to `justdata[vision,hf]` when using Hugging Face (`hf:` / `justdata.sources.from_hf`) sources.                                                                     |
| `[acoustic]` installed `datasets[audio]`, `soundfile`, `soxr`, `librosa`, `torch`, and `torchcodec` | `[acoustic]` installs `soundfile` and `soxr`; `[hf]` installs `datasets`; `[acoustic-ffmpeg]` adds optional `av` | Change `justdata[acoustic]` to `justdata[acoustic,hf]` for Hugging Face audio (former `hf_audio:`, now `hf:` / `from_hf`); add `acoustic-ffmpeg` only for MP4/M4A/AAC/WebM containers.       |
| TFDS sources worked without a prefix or extra                                                       | Pre-built ArrayRecord TFDS splits require `[tfds]` and the `tfds:` URI prefix                                    | Install `justdata[tfds]` and use `"tfds:<name>"` or `justdata.sources.from_tfds(...)` (unconverted TFRecord-only TFDS datasets are unsupported).                                             |
| `[golden]` and `[wilds]` shared `torch` resolution                                                  | `[tool.uv] conflicts` declares `[golden]` and `[wilds]` mutually exclusive (`pytorch-cpu` scoped to `[golden]`)  | Do not combine `--extra golden --extra wilds` in one `uv sync`. Downstream `pip` users pass `--extra-index-url https://download.pytorch.org/whl/cpu` for CPU PyTorch wheels with `[golden]`. |

______________________________________________________________________

## 2. Core loading API: `load_ds` -> `load` / `load_inventory` / `load_replay_epoch`

v1's 34-parameter `load_ds`, `fetch_ds`, `return_raw_ds=True` / `finalize_epoch`, and 4-tuple stage factories are
replaced by `PipelineBundle`, `LoaderOptions`, and frozen `PipelineSpec` subclasses.

**v1.7.0:**

```python
import justdata.vision
from justdata.core.loader import load_ds
from justdata.core.registry import get_pipeline

pipeline = get_pipeline(dataset="cifar10", overrides={"laug_kwargs": {"enable": True}})
train_ds, n_batches = load_ds(
    dataset_names_arg=["hf:cifar10"],
    splits_arg={"hf:cifar10": ["train"]},
    dataset_type="train",
    batch_size=128,
    seed=42,
    pipeline=pipeline,
    num_classes=10,
    metadata_mode="numeric_only",
    as_numpy=True,
)
for batch in train_ds:
    ...
```

**v2.0.0:**

```python
import justdata
import justdata.vision
from justdata.core import LoaderOptions
from justdata.sources import from_hf
from justdata.vision import VisionClassificationSpec

spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
bundle = justdata.load(
    # CIFAR-10 on the Hub names its image column `img`; project it onto `image`.
    from_hf("uoft-cs/cifar10", split="train", columns={"image": "img"}),
    spec,
    loader_options=LoaderOptions(
        global_batch_size=128,
        mode="train",
        seed=42,
        metadata_mode="numeric_only",
    ),
)

# Notebook / standalone consumption:
with bundle.iter_ready(epoch=0) as batches:
    for batch in batches:
        ...

# Or fused inside @eqx.filter_jit / jax.jit:
# with bundle.iter_device(sharding=sharding, epoch=0) as raw_batches:
#     for raw_batch in raw_batches:
#         batch = bundle.device_transform(raw_batch, bundle.run_key)
```

Key changes to update in caller code:

- **Single runtime options object (`LoaderOptions`):** `global_batch_size` is **required** (no default). `dataset_type`
  becomes `mode: Literal["train", "eval"] = "train"`. `num_workers=0` alone runs `iter_device()` / `iter_ready()`
  synchronously and eagerly for debugging (an explicit `prefetch=N` enables background H2D overlap).
- **Changed defaults:**
  - `drop_remainder` defaulted to `False` in v1; `LoaderOptions(drop_remainder=None)` now resolves to `True` in
    `"train"` and `False` in `"eval"`. Pass `drop_remainder=False` to keep the v1 train-mode tail batch.
  - `metadata_mode` defaulted to `"full"` in v1 (unless the pipeline set it); `LoaderOptions.metadata_mode` now defaults
    to `"numeric_only"`, so string metadata leaves no longer appear in batches. Use a `MetadataSidecar` or
    `bundle.iter_host(metadata_mode="full")` to read them.
  - Batch mixers (MixUp, CutMix, `WavMix`, ...) draw partners within each device shard under the default
    `LoaderOptions.mixing_scope="per_device"`; v1 mixed across the whole `tf.data` batch. Pass `mixing_scope="global"`
    to mix across the global batch.
- **`source` first, keyword-only `split`:** The signature is
  `load(source, spec, *, split=None, loader_options, data_dir=None, topology=None, cache=None, sidecar=None, pre_filter=None)`.
  A URI string (or list of URIs) requires `split=`; a `RecordSource` (or list of them) already selects its split, so
  `split` must stay `None`. Mixing URI strings and `RecordSource`s in one sequence raises `ValueError`.
- **Explicit catalog URIs or `RecordSource`s:** Unprefixed dataset names (e.g. `"cifar10"`) are no longer routed to
  TFDS. URIs name catalog datasets only (`"hf:"`, `"tfds:"`, `"zenodo:"`, `"wilds:"`, `"dcase2025:"`,
  `"dcase2025_task1"`); build everything else with the `justdata.sources` builders. See
  [Source loaders](#source-loaders) and [the sources guide](sources.md).
- **Immutable `PipelineBundle` & context-managed iterators:** `PipelineBundle` holds zero OS resources (no `.close()`).
  Always iterate `bundle.iter_host()`, `bundle.iter_device()`, or `bundle.iter_ready()` inside a `with` block (or call
  `.close()`) so Grain workers and shared memory clean up promptly.
- **Reusable epochs & replay:** Replace `return_raw_ds=True` + `tools["finalize_epoch"](..., seed=...)` with
  `bundle.iter_*(epoch=epoch_idx)` (or `justdata.load_replay_epoch(..., epoch=epoch_idx, state=saved_state)` for
  committed-batch $O(1)$ mid-epoch resume).
- **Always-available `ExecutedConfig`:** Replace `return_config=True` tuple unpacking with `bundle.config`
  (`schema_version=2`, `.sha256()`, `.to_bytes()`).
- **Multi-GPU / multi-host topology:** Pass `topology=justdata.jax.topology_from_jax(mesh, data_axis="data")` (or
  `topology=None` to auto-detect from JAX) and pass `sharding=NamedSharding(mesh, P("data"))` to `iter_device` /
  `iter_ready`.

### `load_ds` argument map

| v1.7.0 `load_ds` argument                                                                                                      | v2.0.0                                                                                                                                                                                                           |
| :----------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dataset_names_arg`, `splits_arg`                                                                                              | `load(source, spec, split=...)` for catalog URIs, or `load(record_source, spec)`. For per-dataset split mappings, build one `RecordSource` per split (for example `from_hf(repo, split=...)`) and pass the list. |
| `dataset_type`                                                                                                                 | `LoaderOptions.mode` (`"train"` / `"eval"`)                                                                                                                                                                      |
| `batch_size`, `seed`, `drop_remainder`                                                                                         | `LoaderOptions.global_batch_size` (global across processes), `LoaderOptions.seed`, `LoaderOptions.drop_remainder`                                                                                                |
| `pipeline`, `num_classes`                                                                                                      | `spec` (for example `VisionClassificationSpec.from_preset(...).replace(num_classes=...)`; acoustic class counts live in `AudioPreset.label_transform`)                                                           |
| `preprocess_fn`, `augment_fn`, `late_augment_fn`, `postprocess_fn`                                                             | Removed. Express host work as `HostTransform`s in a `HostStage` and device work as `DeviceOp`s in a `justdata.jax.DeviceStage`, both held by the `PipelinePlan` that a custom `PipelineSpec.compile()` returns.  |
| `shuffle_buffer`, `deterministic`                                                                                              | Removed: train mode shuffles the full epoch with a stateless Feistel permutation, and every pipeline is deterministic.                                                                                           |
| `cache_dataset`, `cache_path`, `cache_model_inputs`, `model_input_cache_path`, `allow_train_model_input_cache`, `cache_policy` | `cache=CachePolicy(path, cutpoint=..., max_bytes=..., max_examples=...)`                                                                                                                                         |
| `data_dir`                                                                                                                     | `data_dir=`                                                                                                                                                                                                      |
| `return_raw_ds`, `return_config`                                                                                               | `bundle.iter_*(epoch=...)`, `bundle.config`                                                                                                                                                                      |
| `as_numpy`                                                                                                                     | Removed: `iter_host()` yields NumPy host batches; `iter_device()` / `iter_ready()` yield `jax.Array` batches.                                                                                                    |
| `metadata_mode`                                                                                                                | `LoaderOptions.metadata_mode` (default `"numeric_only"`)                                                                                                                                                         |
| `sidecar_metadata_path`, `metadata_sidecar`, `sidecar_metadata_policy`                                                         | `sidecar=MetadataSidecar(path=..., policy=...)`                                                                                                                                                                  |
| `filter_fn`, `source_filter_fn`                                                                                                | `pre_filter=MetadataFilter(...)`                                                                                                                                                                                 |
| `map_parallel_calls`, `private_threadpool_size`                                                                                | `LoaderOptions.num_workers` (Grain worker processes) and `LoaderOptions.per_worker_buffer_size`                                                                                                                  |
| `max_intra_op_parallelism`                                                                                                     | `LoaderOptions.intra_op_threads` (per-worker BLAS/OpenMP/PyArrow/OpenCV threads)                                                                                                                                 |
| `prefetch`                                                                                                                     | `bundle.iter_device(prefetch=...)` / `bundle.iter_ready(prefetch=...)`                                                                                                                                           |

### `load_inventory` and `load_replay_epoch`

Both moved from `justdata.core` to the top-level `justdata` package (with `ReplayEpoch`) and take a spec plus
`LoaderOptions` instead of positional `dataset_type`, `batch_size`, and `seed`. `load_replay_epoch` now accepts any
source (not only an `AdmittedInventory`), `view` moved to `LoaderOptions.view`, and the returned
`ReplayEpoch(bundle, state, remaining_batches, remaining_examples)` exposes a `bundle` to iterate instead of `batches`:

```python
# v1.7.0:
# from justdata.core import load_inventory, load_replay_epoch
# train_ds, n_batches = load_inventory(admitted, "train", 32, 17, pipeline=pipeline)
# replay = load_replay_epoch(
#     admitted, "train", 32, 17, pipeline=pipeline, epoch=3, state=saved_state
# )

# v2.0.0:
import justdata
from justdata.core import LoaderOptions

options = LoaderOptions(global_batch_size=32, mode="train", seed=17)
bundle = justdata.load_inventory(admitted, spec, loader_options=options)
replay = justdata.load_replay_epoch(
    admitted, spec, loader_options=options, epoch=3, state=saved_state
)
with replay.bundle.iter_ready() as batches:
    ...
```

### Source loaders

v2 URIs name catalog datasets only. Local files, in-memory data, and Hugging Face or TFDS datasets with non-canonical
columns are built in Python with the modality-neutral, JAX/torch/TensorFlow-free `justdata.sources` package (see
[the sources guide](sources.md)) and passed to `load` with `split=None`. Builders emit undecoded payloads (paths, media
bytes); vision and acoustic host stages decode them. Every builder accepts `columns={target: source}`, `class_to_index`,
and `drop_unmapped` (or wrap a source in `project(...)`) to map columns onto spec keys such as `image`, `mask`,
`panoptic_mask`, `audio`/`path`, and `label`; string labels need `class_to_index`.

| v1.7.0 (or 2.0 pre-release) source                                                                                    | v2.0.0                                                                                                                                                       |
| :-------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hf:<name>` (`load_huggingface_vision_splits`, fixed `image` / `label` columns)                                       | `"hf:<repo>"` with `split=` (only `?config=` and `?revision=` options), or `from_hf("<repo>", split=..., columns={"image": "<column>"})` for renamed columns |
| `hf_audio:<name>` (`load_huggingface_audio_splits(audio_column=, label_column=, decode_mode=)`)                       | `"hf:<repo>"` or `from_hf("<repo>", split=..., config_name=..., columns={"audio": "<column>", "label": "<column>"})`; audio is always `decode=False`         |
| `hf:<name>?image_column=...&label_column=...&mask_column=...` / `hf_audio:<name>?audio_column=...` (2.0 pre-releases) | `from_hf(..., columns={...})`; any `hf:` query option other than `config` / `revision` raises `ValueError`                                                   |
| `local_audio:<manifest>` (`load_local_audio_manifest_splits`)                                                         | `from_manifest(path, split=..., split_column=..., columns={"path": "<column>", "label": "<column>"}, class_to_index=...)`                                    |
| Unprefixed TFDS names / `tfds:<name>`                                                                                 | `"tfds:<name>"` or `from_tfds(name, split=..., data_dir=...)` (`[tfds]`, prepared ArrayRecord splits only)                                                   |
| `justdata.vision.host.sources.{files,hf,tfds}` (`FilePairRecordSource`, ...; 2.0 pre-releases)                        | `justdata.sources.{from_records,from_columns,from_folder,from_manifest,from_hf,from_tfds}`                                                                   |
| `justdata.acoustic.host.sources.{hf,local,_manifests}` (2.0 pre-releases)                                             | `justdata.sources.{from_hf,from_manifest}`                                                                                                                   |
| `NormalizeVisionRecord` (2.0 pre-releases)                                                                            | Removed; vision host stages decode source payloads in `HostStage.preprocess`                                                                                 |
| `source_cache_dir` re-exported from modality packages                                                                 | `justdata.core.sources.source_cache_dir`                                                                                                                     |
| In-memory or custom datasets                                                                                          | `from_records`, `from_columns`, `from_arrow_table`, `from_arrow` (sharded uncompressed Arrow IPC), or `wrap(...)` for sequences, Grain, and PyTorch datasets |

- **Removed prefixes fail with guidance:** `hf_audio:` and `local_audio:` have no shims; resolving them raises
  `ValueError` pointing at `hf:` and the `justdata.sources` builders.
- **Hugging Face cache directory:** `hf:` / `from_hf` downloads into `<data_dir>/hf` (v1 used `hf/vision` and
  `hf/acoustic`), so existing v1 Hub caches are not reused.
- **Source provenance:** `bundle.config` records each source's provenance (`verified`, `user_fingerprint`, or
  `unverified`), digest, and descriptor. `CachePolicy` and `load_replay_epoch` reject `unverified` sources, such as
  `from_arrow_table` or `wrap` over a non-`RecordSource` without `fingerprint=`.
- **Torch-backed datasets:** `wrap` accepts PyTorch map-style datasets by duck typing, but sources that import `torch`
  must run with `LoaderOptions(num_workers=0)`.
- **Custom loaders return `RecordSource`s:** A function registered with `register_source_loader(prefix)` now has the
  signature `(dataset_name, splits, *, data_dir=None) -> list[RecordSource]` instead of returning `tf.data.Dataset`s.
  Parse query options with `justdata.core.sources.split_uri_options(uri, prefix, allowed=(...))`.
- **No default loader:** `register_default_source_loader` is removed; every dataset name needs a registered prefix.

______________________________________________________________________

## 3. Presets, specs, and retired core modules

- **No `get_pipeline`, `smart_merge`, `core/presets.py`, or `core/adapters.py`:** Replace
  `get_pipeline(dataset=..., preset=..., overrides=...)` with `Spec.from_preset(name).replace(...)`
  (`VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionSegmentationSpec`, `VisionPanopticSpec`, `AudioPreset`).
- **Strict preset lookup:** v1 lower-cased the name, matched the longest registered prefix, and otherwise fell back to
  `_default`. `PRESET_REGISTRY` uses exact, case-sensitive keys with 5 explicit vision aliases (`cifar10 -> cifar`,
  `imagenet -> _default`, `imagenette -> _default`, `stanford_dogs -> _default`, `zenodo -> _default`); any other name
  (for example `"CIFAR10"` or `"my_dataset"`) raises `ValueError`. Use `from_preset("_default")` explicitly for custom
  datasets.
- **New v2 preset hash contract:** Replace `get_resolved_preset(name).hash()` with `spec.preset_hash()` (64-char SHA-256
  over `"justdata.preset.v2:" + spec.to_json()`). Stored v1 preset hashes will not match v2 hashes.
- **No global adapter registry (`core/adapters.py`):** Built-in `RecordSource`s emit canonical records directly.
  `InventorySource.adapter` accepts `Callable[[dict], dict] | None` only (string adapter names are rejected).

### Removed `justdata.core` exports

| v1.7.0 `justdata.core`                                                                                            | v2.0.0                                                                                                                              |
| :---------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| `load_inventory`, `load_replay_epoch`, `ReplayEpoch`                                                              | `justdata.load_inventory`, `justdata.load_replay_epoch`, `justdata.ReplayEpoch`                                                     |
| `compute_feature_stats`                                                                                           | `justdata.compute_feature_stats` (or `justdata.acoustic.stats.compute_feature_stats` with DCASE split checks)                       |
| `register_preset`, `get_resolved_preset`, `get_dataset_presets`, `merge_with_presets`, `ResolvedPreset`           | `PRESET_REGISTRY.register(name, spec, aliases=())`, `Spec.from_preset(name)`, `PRESET_REGISTRY.get(name)`                           |
| `register_dataset`, `get_dataset_info`, `get_task_for_dataset`                                                    | `DATASET_REGISTRY.register(name, DatasetInfo(name, modality, task_type, default_preset))`, `DATASET_REGISTRY.get(name)` (exact key) |
| `register_pipeline`, `get_pipeline`, `get_pipeline_for_dataset`, `has_pipeline`, `list_pipelines`, `DataPipeline` | Removed; pipelines are `PipelineSpec` subclasses (`PRESET_REGISTRY.has(name)`, `PRESET_REGISTRY.list()`)                            |
| `finalize_dataset`                                                                                                | Removed; iterate `bundle.iter_*()`                                                                                                  |
| `metadata_filter_predicate(**criteria)`                                                                           | `filter_by_metadata(**criteria)` (returns a `MetadataFilter`)                                                                       |
| `get_adapter`, `register_adapter`                                                                                 | Removed; pass a callable `InventorySource.adapter`                                                                                  |
| `register_default_source_loader`                                                                                  | Removed; register an explicit prefix with `register_source_loader`                                                                  |
| `load_ds`, `fetch_ds`, `configure_tensorflow_cpu`, `make_stats_iterator`                                          | See the [quick-reference API map](#7-quick-reference-api-map)                                                                       |

### v1 `*_kwargs` overrides -> spec fields

v1 vision overrides were nested dictionaries; v2 specs use flat typed fields. Classification mapping
(`VisionClassificationSpec`):

| v1.7.0 key                                                                                                                                                                                | v2.0.0 field                                                                                                     |
| :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| `aug_kwargs`: `image_size`, `crop_type`, `padding`, `pad_mode`, `interpolation`, `augment_type`                                                                                           | Same names                                                                                                       |
| `aug_kwargs["crop_kwargs"]`: `scale`, `ratio`                                                                                                                                             | `crop_scale`, `crop_ratio`                                                                                       |
| `aug_kwargs`: `ra_kwargs`, `ta_kwargs`, `cj_kwargs`                                                                                                                                       | `ra_config=RandAugmentConfig(...)`, `ta_config=TrivialAugmentConfig(...)`, `color_jitter=ColorJitterConfig(...)` |
| `aug_kwargs["enable"] = False`                                                                                                                                                            | `augment_type="none"` and `crop_type="none"`                                                                     |
| `aug_kwargs`: `mode="ssl"`, `n_global_crops`, `n_local_crops`, `gc_kwargs["scale"]`, `lc_kwargs["scale"]`                                                                                 | `VisionDINOv2Spec(n_global_crops=..., n_local_crops=..., global_crop_scale=..., local_crop_scale=...)`           |
| `laug_kwargs`: `mixup_alpha`, `cutmix_alpha`, `switch_prob`, `label_smoothing`, `bce_target`, `label_mode`, `random_erasing_prob`, `permute_image`                                        | Same names                                                                                                       |
| `laug_kwargs["prob"]`                                                                                                                                                                     | `mix_prob`                                                                                                       |
| `laug_kwargs["enable"] = False`                                                                                                                                                           | `mixup_alpha=0.0`, `cutmix_alpha=0.0`                                                                            |
| `postproc_kwargs`: `train_image_size`, `normalize_image`, `normalization_mode`, `normalization_params`, `one_hot_labels`, `num_classes`, `keep_hard_label_in_metadata`, `val_resize_size` | Same names                                                                                                       |
| `postproc_kwargs["eval_view_config"]` (dict with `image_size`)                                                                                                                            | `eval_view_config=EvalViewConfig(...)` (no `image_size`; see [Vision changes](#5-vision-changes))                |
| `postproc_kwargs["is_training"]`                                                                                                                                                          | `LoaderOptions.mode`                                                                                             |
| `postproc_kwargs`: `class_names`, `image_keys`, `label_keys`; `preproc_kwargs["image_key"]`                                                                                               | No equivalent; records use the canonical `image` / `label` keys                                                  |

Spec dataclass defaults are not the v1 function defaults. A spec built directly (not through `from_preset`) starts from
`mixup_alpha=0.0`, `cutmix_alpha=0.0`, `label_smoothing=0.0`, `padding=0`, `pad_mode="CONSTANT"`, and
`interpolation="bicubic"`, whereas v1 `make_late_augmentations` defaulted to `0.8` / `1.0` / `0.1` and
`make_augmentations` to `padding=4`, `pad_mode="REFLECT"`, `interpolation="bilinear"`. Set these fields explicitly.

______________________________________________________________________

## 4. Schemas, filtering, inventory, caching, and replay

### `tf.TensorSpec` -> `ArraySpec` / `BatchSchema`

Replace every `tf.TensorSpec` in `admit_inventory(..., output_signature=...)` with `justdata.core.ArraySpec` (and
optional `BatchSchema`):

```python
# v1.7.0:
# output_signature={"image": tf.TensorSpec([None, None, 3], tf.uint8)}

# v2.0.0:
from justdata.core import ArraySpec

output_signature = {"image": ArraySpec((None, None, 3), "uint8")}
```

### `InventoryFilter` and `MetadataFilter` (removal of post-index `filter_fn`)

- **`InventoryFilter` signature changed:** `InventoryFilter(transformation_id, predicate)` ->
  `InventoryFilter(name, version, predicate)`. `load_inventory` omits `pre_filter` (passing `pre_filter=` raises
  `TypeError`), and `load` and `load_replay_epoch` reject `pre_filter` on an `AdmittedInventory` with `ValueError`.
- **Dynamic post-index `filter_fn` removed:** Replace `source_filter_fn` and `filter_fn` with load-time serializable
  `MetadataFilter` passed via `pre_filter=` (evaluated upfront over manifest/Arrow metadata before decoding). Raw
  anonymous callables raise `TypeError`.
- **`filter_by_metadata` / `groupby_metadata` no longer take a dataset:** v1 `filter_by_metadata(ds, **criteria)`
  returned a filtered `tf.data.Dataset` and `groupby_metadata(ds, keys)` returned a `dict` of datasets. v2
  `filter_by_metadata(**criteria)` returns a `MetadataFilter`, and `groupby_metadata(source, keys)` scans a
  `RecordSource`'s metadata and returns `dict[group_value, MetadataFilter]`, one `pre_filter` per group:

```python
from justdata.core import MetadataFilter, filter_by_metadata, groupby_metadata

# Declarative column predicate (supports exact match and *_in membership):
f1 = filter_by_metadata(device="A", city_in=("vienna", "lyon"))

# Custom named predicate:
f2 = MetadataFilter(
    "non_silent", "1.0", predicate=lambda meta: meta.get("rms", 1.0) > 0.01
)

combined = f1 & f2  # passed as pre_filter=combined to load() or load_replay_epoch()

# One MetadataFilter per device value of a RecordSource:
# for device, flt in groupby_metadata(source, "device").items():
#     bundle = justdata.load(source, spec, loader_options=opts, pre_filter=flt)
```

### Eager stage-typed `CachePolicy` v2 (removal of v1 lazy cache materialization)

v1 flags (`cache_dataset`, `cache_path`, `cache_model_inputs`, `model_input_cache_path`,
`allow_train_model_input_cache`, and
`CachePolicy(input_identity=..., materialization="lazy", callbacks_are_deterministic=...)` passed as `cache_policy=`)
are removed. Pass a single eager `CachePolicy`, whose first argument is now the cache directory, to `cache=`:

```python
from pathlib import Path
from justdata.core import CachePolicy

policy = CachePolicy(
    Path("/local_ssd/cache/my-stage"),
    cutpoint="auto",  # or "host_preprocessed" | "host_ready" | "device_frontend"
    max_bytes=16 * 1024**3,
    max_examples=500_000,
)
```

### Metadata modes and `MetadataSidecar`

- `metadata_mode="full"` is supported **only** on `bundle.iter_host(metadata_mode="full")`. `iter_device()` and
  `iter_ready()` take no `metadata_mode` argument and raise `ValueError` when the bundle was built with
  `LoaderOptions(metadata_mode="full")`.
- Replace `sidecar_metadata_path` / `sidecar_metadata_policy` / `metadata_sidecar` kwargs with a single `sidecar=`
  argument (`MetadataSidecar(path=..., policy=...)` for single-host runs, or immutable
  `MetadataSidecar.from_inventory(admitted)` / `MetadataSidecar.from_metadata(records)` for multi-host runs and
  `load_replay_epoch`).

### `ReplayState` fields

| v1.7.0 field                                                                                            | v2.0.0 field                                                          |
| :------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------- |
| `inventory_digest`                                                                                      | `source_digest` (source digest combined with the `pre_filter` digest) |
| `batch_size`                                                                                            | `global_batch_size`                                                   |
| `python_version`, `tensorflow_version`, `justdata_version`                                              | `backend_versions` (mapping)                                          |
| —                                                                                                       | `mixing_scope`, `data_shards` (new)                                   |
| `schema`, `config_digest`, `run_seed`, `epoch`, `view`, `drop_remainder`, `total_batches`, `next_batch` | Unchanged names; `schema` is now `"justdata.replay.v2"`               |

`with_next_batch`, `to_json`, and `from_json` keep their v1 names.

### Persisted v1 artifact rejection (`"unsupported_v1_format"`)

v2.0 uses uncompressed Arrow IPC (`metadata.arrow` + `records.arrow` + `manifest.json`) and bumps all schema tags
(`justdata.inventory.v2`, `justdata.cache.v2`, `justdata.replay.v2`, `ExecutedConfig` `schema_version=2`). Opening v1
artifacts fails fast without silent conversion:

| Artifact                                     | Exception / Return                   | Machine-readable code                                                                |
| :------------------------------------------- | :----------------------------------- | :----------------------------------------------------------------------------------- |
| `justdata.inventory.v1` / `records.tfrecord` | `InventoryLoadError`                 | `err.issue["code"] == "unsupported_v1_format"`                                       |
| `justdata.cache.v1` / `records.tfrecord`     | `CacheError` / `inspect_cache(path)` | `err.code == "unsupported_v1_format"` / `result["state"] == "unsupported_v1_format"` |
| `justdata.replay.v1`                         | `ReplayError`                        | `err.reason == "unsupported_v1_format"`                                              |

Re-admit offline inventories, rebuild local caches, and start fresh `ReplayState` v2 checkpoints when upgrading.

______________________________________________________________________

## 5. Vision changes

- **Explicit host/device namespaces:** Move low-level vision imports to their v2 homes:
  - `justdata.vision.geometry` -> `justdata.vision.host.geometry` (and `justdata.vision.host.decode.decode_mask_png`;
    optional static device upsampling in `justdata.vision.device.geometry.upsample_logits_to_canvas`)
  - `justdata.vision.corruptions` -> `justdata.vision.host.corruptions`
  - `justdata.vision.compositing` -> `justdata.vision.host.compositing`
  - `justdata.vision.colorspace` -> `justdata.vision.host.colorspace`
  - `justdata.vision.horizon` -> `justdata.vision.host.horizon`
  - `justdata.vision.poisson` -> `justdata.vision.host.poisson`
  - `justdata.vision.filters` (and `justdata.vision.utils.gaussian_filter2d`) -> `justdata.vision.host.filters`
  - `justdata.vision.encodings.{semantic_targets,panoptic_targets,heatmaps}` ->
    `justdata.vision.host.{semantic_targets,panoptic_targets,heatmaps}` (late device mask expansion in
    `justdata.vision.device.targets.ExpandTargetIndexMapOp`)
  - `justdata.vision.sources.load_{zenodo_imagefolder,wilds_vision}_splits` ->
    `justdata.vision.host.sources.{zenodo,wilds}.load_*_splits` (returning `RecordSource` lists);
    `load_huggingface_vision_splits` -> `justdata.sources.from_hf` (see [Source loaders](#source-loaders))
  - `justdata.vision.stages.EvalViewConfig` -> `justdata.vision.EvalViewConfig`
- **Removed vision modules:**
  - `justdata.vision.augmentations` (including `register_augment_strategy` / `register_crop_strategy`): select
    augmentation through spec fields (`augment_type`, `ra_config`, `ta_config`, `color_jitter`, `crop_type`); the host
    ops are `justdata.vision.host.auto_augment.{RandAugment,TrivialAugment,TrivialAugmentWide}`.
  - `justdata.vision.pipelines.default_{classification,segmentation,panoptic}_pipeline` and
    `justdata.vision.tasks.{classification,segmentation,panoptic,depth}`: use `Vision*Spec.from_preset(...)`;
    `justdata.vision.pipelines` now only provides `load_dense_from_files`.
  - `justdata.vision.stages` (other than `EvalViewConfig`), `justdata.vision.transforms`, and `justdata.vision.utils`
    (TensorFlow helpers).
- **`EvalViewConfig` inherits `image_size`:** `EvalViewConfig` no longer carries its own `image_size` field; it inherits
  `VisionClassificationSpec.image_size` and uses `EvalViewConfig.resize_size` (falling back to
  `VisionClassificationSpec.val_resize_size`, where `"auto"` — or `None` under `mode="resize_crop"` — resolves to
  `int(image_size / 0.875)`).
- **Dense evaluation canvases & original masks:** `VisionSegmentationSpec` and `VisionPanopticSpec` pad eval frames onto
  a static patch-aligned `eval_canvas` (1 XLA compile; use `justdata.vision.load_bucketed_eval` for multi-aspect
  bucketing). `VisionSegmentationSpec(recorded_geometry=False, patch_align=True)` without `eval_canvas` no longer pads
  each frame to its own `patch_size` multiple: it evaluates on the square of side `image_size` rounded up to
  `patch_size`, shrinking frames whose short-side resize overflows it. Batched dense eval omits variable-shape
  `original_mask`; read ground truth on host via
  `justdata.vision.host.geometry.read_original_mask(source, idx, key="mask"|"panoptic_mask")`.
- **`dense_views_from_files` return value:** `justdata.vision.host.geometry.dense_views_from_files` now returns
  `(TabularRecordSource, DecodeAndDenseGeometryTransform)` instead of a `tf.data.Dataset`. Use
  `justdata.vision.pipelines.load_dense_from_files(...)` to get a ready `PipelineBundle`.
- **2-D masks decoded on host:** `decode_mask_png` returns `[H, W]` instead of v1's `[H, W, 1]`, and its default
  `dtype="auto"` follows the PNG bit depth (`"uint8"` / `"uint16"` require that depth; `decode_mask_payload` also
  accepts `"panoptic"`). Segmentation and panoptic specs decode mask paths or bytes in `HostStage.preprocess`, so
  sources emit undecoded `mask` / `panoptic_mask` payloads. `normalize_rgb_array` rejects float images containing NaN,
  Inf, or values outside `[0, 255]`.
- **Vision corruptions bumped to version `"2.0.0"`:** Update `"1.0.0"` version literals in `apply_corruption`,
  `apply_corruption_at`, `apply_corruption_stack`, and `get_corruption_descriptor` to `"2.0.0"`. Inputs are NumPy
  `ndarray`s and seeds are `PCG64` `SeedLike` (`int`, `(a, b)`, `np.ndarray`, `SeedSequence`) instead of `tf.Tensor`.
- **`create_minic_datasets` signature:** v1
  `create_minic_datasets(corruption_types, severity=3, *, corruption_versions=None, **load_ds_kwargs)` returning
  `(datasets, n)` becomes
  `create_minic_datasets(source, spec, *, split=None, corruption_types, severity=3, loader_options, corruption_versions=None, ...)`
  returning a `PipelineBundle` (for a `str` `corruption_types`) or `list[PipelineBundle]` (for a sequence):

```python
from justdata.core import LoaderOptions
from justdata.sources import from_hf
from justdata.vision import VisionClassificationSpec
from justdata.vision.minic import create_minic_datasets

bundles = create_minic_datasets(
    from_hf("uoft-cs/cifar10", split="test", columns={"image": "img"}),
    VisionClassificationSpec.from_preset("cifar10"),
    corruption_types=["gaussian_blur", "contrast_reduction"],
    severity=3,
    loader_options=LoaderOptions(global_batch_size=256, mode="eval"),
)
```

- **Dense `photometric` contrast domain:** `PhotometricDistortionOp` now runs on device after geometry, computing its
  grayscale contrast luminance mean strictly over `source_valid_mask` pixels and restoring `CONSTANT` pad fill
  afterward.

______________________________________________________________________

## 6. Acoustic and DCASE 2025 changes

- **Removed `justdata.audio` alias:** Replace every `import justdata.audio` / `from justdata.audio ...` with
  `justdata.acoustic`.
- **Removed `ast_pipeline`:** AST presets (`ast_audioset_16k_10s_fbank128`, `ast_esc50_16k_5s_fbank128`,
  `ast_speechcommands_16k_1s_fbank128`) compile directly through `AudioPreset` + `justdata.load`.
- **`AudioPreprocessConfig.resampler`:** Narrowed to `Literal["soxr", "identity"] = "soxr"` (v1 default:
  `"tensorflow"`):

| v1.7.0 `resampler`                                | v2.0.0                                                                                  |
| :------------------------------------------------ | :-------------------------------------------------------------------------------------- |
| `"tensorflow"` (v1 default), `"kaiser_best"`      | `"soxr"` — closest equivalent; outputs are not numerically identical                    |
| `"hf_audio"` (resampled by Hugging Face decoding) | `"soxr"`; Hugging Face sources always load `Audio(decode=False)`, so justdata resamples |
| `"soxr"`, `"identity"`                            | Unchanged                                                                               |

- **`MelConfig.filterbank_impl`:** v2 accepts `"kaldi_compatible"` (new default; v1 default was `"tf"`), `"slaney"`,
  `"htk"`, `"torchaudio"`, and `"efficientat_kaldi"`, and each requires a matching `mel_scale` / `mel_norm`:

| v1.7.0 `filterbank_impl`                                                                      | v2.0.0                                                                                                                                                          |
| :-------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"librosa"` with `mel_scale="slaney"`, `mel_norm="slaney"` (all PANNs presets)                | `"slaney"` with `mel_scale="slaney"`, `mel_norm="slaney"`                                                                                                       |
| `"librosa"` / `"torchaudio_or_kaldi_compatible"` with `mel_scale="htk"`                       | `"htk"` with `mel_scale="htk"` and the same `mel_norm` — closest equivalent; outputs are not numerically identical                                              |
| `"torchaudio_or_kaldi_compatible"` with `mel_scale="slaney"`, `mel_norm="slaney"`             | `"slaney"` with `mel_scale="slaney"`, `mel_norm="slaney"` (v1 used `librosa.filters.mel` for both `"librosa"` and `"torchaudio_or_kaldi_compatible"`)           |
| `"librosa"` / `"torchaudio_or_kaldi_compatible"` with `mel_scale="slaney"`, `mel_norm="none"` | No v2 equivalent (`"slaney"` always applies Slaney normalization)                                                                                               |
| `"tf"` (v1 default; HTK scale, no normalization)                                              | `"htk"` with `mel_scale="htk"`, `mel_norm="none"` — closest equivalent; outputs are not numerically identical (v1 used `tf.signal.linear_to_mel_weight_matrix`) |
| `"kaldi_compatible"`, `"torchaudio"`, `"efficientat_kaldi"`                                   | Unchanged                                                                                                                                                       |

- **`LabelTransformConfig` event rasterization:** v1.7.0 rasterized event lists into `[num_frames, C]` targets from
  `num_frames`, `frame_hop_seconds`, `hop_length`, and `sample_rate`; `LabelTransformConfig` now raises `ValueError`
  when any of them is set. Rasterize events before loading and supply `event_frames` labels as dense `[T_frames, C]`
  arrays.
- **`CodecSimulationConfig.bitrate`:** Removed; no codec read it. Passing `bitrate` to `CodecSimulationConfig`,
  `CodecSimulation`, or `codec_simulation` raises `TypeError`; drop the argument.
- **`RIRConvolutionConfig.rir_dataset`:** Any non-`None` value raises `ValueError` at construction because dataset
  loading is not implemented. Pass an explicit impulse response with `RIRConvolution(rir=...)`.
- **`FeatureNormConfig.mean` / `std` path strings:** Only numeric tuples or `None` are accepted; a string raises
  `ValueError`. Compute the statistics (for example with `compute_feature_stats`) and pass them as tuples.
- **`AudioPreset.eval_views`:** A non-empty mapping raises `ValueError`. Configure evaluation views with
  `segment.eval_mode="multi_crop"` and `segment.num_views`.
- **Torch-free decoding (`AudioDecoder`):** Hugging Face sources (`hf:` / `from_hf`, replacing `hf_audio:`) always force
  `Audio(decode=False)`, and the host stage decodes via `soundfile` (+ optional `[acoustic-ffmpeg]` `av`); the v1
  `hf_audio:` loader option `decode_mode="hf_native"|"justdata"` is removed.
- **Manifest windows and labels:** `PreprocessWaveformTransform` decodes only the `[start_time, end_time]` window of a
  record (via `AudioDecoder.decode_window`) when those fields are set, and normalizes labels on host. String labels (for
  example a former `local_audio:` manifest with class names) must be mapped to ids with `class_to_index=` on the
  `justdata.sources` builder.
- **`WAVEFORM_LENGTH`:** Host segmentation emits `waveform_length: int32` for masked AST DC removal, `valid_frames`
  zero-masking, and pre-STFT `WavMix` length tracking.
- **`compute_feature_stats` & removal of `make_stats_iterator`:**
  - `justdata.core.stats.make_stats_iterator` is removed.
  - `justdata.acoustic.stats.compute_feature_stats` now accepts a single-host (`process_count == 1`), eval-mode
    (`mode="eval"`) `PipelineBundle` instead of a `tf.data.Dataset`.
  - Default `feature_key` changed from **`"inputs"` -> `"features"`** (matching the canonical output emitted at
    `cutpoint="device_frontend"` before final `output_key` remapping).
  - Because `make_source_dataset` defaults to `mode="train"` on `"dev_train_25"` when `loader_options=None`, pass
    `loader_options=LoaderOptions(global_batch_size=..., mode="eval")` explicitly when building a `stats_bundle`:

```python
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
stats = compute_feature_stats(stats_bundle, axes=("time",), groupby="device")
```

- **`make_source_dataset` / `make_target_dataset`:** Return `PipelineBundle` directly (no `(ds, n)` tuple unpacking).
  The v1 `preset=` keyword is renamed `spec=` (it accepts a preset name or an `AudioPreset`), and v1 `**load_kwargs`
  become explicit keywords (`global_batch_size`, `loader_options`, `data_dir`, `topology`, `cache`, `sidecar`,
  `pre_filter`). Replace `source_filter_fn` / `filter_fn` with `pre_filter=MetadataFilter(...)` (composed with
  `source_domain` / `target_domain` via `&`).
- **Audio corruptions module & builder signature:** Import `create_audio_corruption_datasets` from
  `justdata.acoustic.corruptions` (the v1 `justdata.acoustic.corruptions.datasets` module is gone; operator modules
  moved to `justdata.acoustic.host.corruptions`). v1
  `create_audio_corruption_datasets(corruption_types, severity, base_dataset, preset, *, split="validation", seed=0, corruption_domain="waveform", **load_kwargs)`
  becomes
  `create_audio_corruption_datasets(source, spec, *, split=None, corruption_types, severity=3, loader_options, corruption_domain="waveform", corruption_versions=None, ...)`
  (`seed` moves to `LoaderOptions.seed`) and returns `PipelineBundle | list[PipelineBundle]`. When
  `corruption_domain="spectrogram"`, pass `loader_options=LoaderOptions(..., mode="eval")` on a single host and supply
  exactly one of `cache: CachePolicy` or `cache_dir: str | os.PathLike[str]`. The modality dispatcher
  `justdata.create_corruption_datasets(modality, corruption_types, severity, base_dataset, preset, ...)` likewise
  becomes
  `justdata.create_corruption_datasets(modality, source, spec, *, split=None, corruption_types, loader_options, ...)`.
- **Acoustic corruption versions:** v1 audio corruptions were unversioned. Every built-in audio corruption is now
  registered at version `"2.0.0"` (`list_audio_corruption_versions(name)`), selectable through
  `corruption_versions={name: "2.0.0"}`, and `register_audio_corruption(name)` gains `version="2.0.0"`,
  `uses_randomness=True`, and `max_input_rank=2` keywords.

### Acoustic module relocations and removals

The v1 flat `justdata.acoustic` namespace was split into JAX-free root modules (configs, presets, schema keys, datasets,
metrics), a NumPy `host/` package, and a pure-JAX `device/` package:

| v1.7.0                                                                                                                                                                                                         | v2.0.0                                                                                                                                                                                  |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `justdata.acoustic.{adapters,channel,decoding,eval_views,preprocessing,resampling,segment}`                                                                                                                    | `justdata.acoustic.host.{adapters,channel,decoding,eval_views,preprocessing,resampling,segment}`                                                                                        |
| `justdata.acoustic.metadata.MetadataEncoder`                                                                                                                                                                   | `justdata.acoustic.host.metadata.MetadataEncoder`                                                                                                                                       |
| `justdata.acoustic.{MetadataSidecar,stable_int64_hash}`                                                                                                                                                        | `justdata.core.{MetadataSidecar,stable_int64_hash}`                                                                                                                                     |
| `justdata.acoustic.sources` (`hf_audio:` / `local_audio:` / `dcase2025:` loaders)                                                                                                                              | `dcase2025:` -> `justdata.acoustic.host.sources.dcase2025`; `hf_audio:` / `local_audio:` -> `justdata.sources.{from_hf,from_manifest}` (see [Source loaders](#source-loaders))          |
| `justdata.acoustic.augment.waveform`                                                                                                                                                                           | `justdata.acoustic.host.waveform_augment`                                                                                                                                               |
| `justdata.acoustic.augment.{spectrogram,batch,patchout}`                                                                                                                                                       | `justdata.acoustic.device.augment.{spectrogram,batch,patchout}`                                                                                                                         |
| `justdata.acoustic.{frontends,layouts,normalization,labels,pipelines}`                                                                                                                                         | `justdata.acoustic.device.{frontends,layouts,normalization,labels,pipelines}`                                                                                                           |
| `justdata.acoustic.compat.{ast,efficientat}` helpers                                                                                                                                                           | `justdata.acoustic.device.compat.{ast,efficientat}`; preset factories (`ast_*`, `ced_*`, `panns_*`, `passt_*`, `dcase2025_task1_*`, `*_frontend`) are exported from `justdata.acoustic` |
| `justdata.acoustic.postprocessing.{default_output_key,expected_audio_static_shape,frontend_output_kind}`                                                                                                       | `justdata.acoustic.{default_output_key,expected_audio_static_shape,frontend_output_kind}`                                                                                               |
| `justdata.acoustic.filters.{filter_by_metadata,groupby_metadata}`                                                                                                                                              | `justdata.acoustic.{filter_by_metadata,groupby_metadata}` (re-exported from `justdata.core.filters`; see [section 4](#4-schemas-filtering-inventory-caching-and-replay))                |
| `justdata.acoustic.labels.transform_label`                                                                                                                                                                     | Removed; batched device equivalent `justdata.acoustic.device.labels.transform_audio_labels`                                                                                             |
| `register_audio_*`, `get_audio_*`, `has_audio_*`, `list_audio_*` component registries (except corruptions)                                                                                                     | Removed; components are configured through `AudioPreset` fields                                                                                                                         |
| `justdata.acoustic.jax.{as_numpy_iterator,to_numpy}`, `batching.pad_nested`, `postprocessing.{make_model_input_stage,set_static_audio_shape}`, `stages.{make_preprocessing_stage,make_segment_stage}`, `tasks` | Removed; `AudioPreset.compile()` builds the host and device stages                                                                                                                      |
| `justdata.acoustic.{get_dataset_presets,get_resolved_preset,merge_with_presets,register_preset}`                                                                                                               | `AudioPreset.from_preset(name)`, `PRESET_REGISTRY.register(name, preset)`                                                                                                               |

______________________________________________________________________

## 7. Quick-reference API map

| v1.7.0 API / Module                                                                     | v2.0.0 Replacement                                                                                                 |
| :-------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- |
| `justdata.core.loader.load_ds(...)`                                                     | `justdata.load(source, spec, split=..., loader_options=LoaderOptions(...))` (`split=None` for `RecordSource`s)     |
| `justdata.core.loader.fetch_ds(...)`                                                    | `justdata.sources` builders / `justdata.core.sources.get_source_loader(uri)` / `admit_inventory`                   |
| `hf_audio:` / `local_audio:` URIs                                                       | `hf:` / `justdata.sources.from_hf` / `justdata.sources.from_manifest`                                              |
| `justdata.core.{load_inventory,load_replay_epoch,ReplayEpoch}`                          | `justdata.{load_inventory,load_replay_epoch,ReplayEpoch}` (spec + `LoaderOptions` signatures)                      |
| `justdata.core.registry.get_pipeline(...)` / `smart_merge`                              | `Spec.from_preset(name).replace(...)` + `PRESET_REGISTRY`                                                          |
| `justdata.core.presets.get_resolved_preset(name).hash()`                                | `spec.preset_hash()` (`justdata.preset.v2:` SHA-256)                                                               |
| `register_preset` / `register_dataset` / `register_pipeline`                            | `PRESET_REGISTRY.register` / `DATASET_REGISTRY.register` / custom `PipelineSpec` subclass                          |
| `justdata.core.adapters` (`@register_adapter`)                                          | Removed; `RecordSource` emits canonical records; `InventorySource.adapter` callable/`None`                         |
| `register_default_source_loader`                                                        | Removed; `register_source_loader(prefix)` returning `list[RecordSource]`                                           |
| `return_raw_ds=True` + `tools["finalize_epoch"]`                                        | `bundle.iter_*(epoch=...)` or `justdata.load_replay_epoch(...)`                                                    |
| `return_config=True`                                                                    | `bundle.config` (`ExecutedConfig`, `schema_version=2`)                                                             |
| `tf.TensorSpec` in `output_signature`                                                   | `justdata.core.ArraySpec` / `BatchSchema`                                                                          |
| `InventoryFilter(transformation_id, predicate)`                                         | `InventoryFilter(name, version, predicate)`                                                                        |
| `filter_fn` / `source_filter_fn`                                                        | `pre_filter=MetadataFilter(...)` / `filter_by_metadata(...)` (rejected on `AdmittedInventory`)                     |
| `filter_by_metadata(ds, ...)` / `groupby_metadata(ds, keys)`                            | `filter_by_metadata(...)` -> `MetadataFilter` / `groupby_metadata(source, keys)` -> `MetadataFilter`s              |
| `ReplayState.{inventory_digest,batch_size}`                                             | `ReplayState.{source_digest,global_batch_size}`                                                                    |
| `cache_dataset` / `cache_model_inputs` / lazy `CachePolicy` / `cache_policy=`           | `cache=CachePolicy(path, cutpoint="auto"\|..., max_bytes=..., max_examples=...)`                                   |
| `configure_tensorflow_cpu(...)`                                                         | Removed (zero TensorFlow in v2.0)                                                                                  |
| `justdata.core.stats.make_stats_iterator`                                               | Removed (handled internally by `justdata.jax.etl` & `compute_feature_stats`)                                       |
| `justdata.audio`                                                                        | `justdata.acoustic`                                                                                                |
| `justdata.acoustic.compat.ast.ast_pipeline`                                             | `AudioPreset.from_preset("ast_*")` + `justdata.load`                                                               |
| `justdata.acoustic.corruptions.datasets.create_audio_corruption_datasets`               | `justdata.acoustic.corruptions.create_audio_corruption_datasets(source, spec, *, split=None, ...)`                 |
| `create_minic_datasets(corruption_types, severity, **load_ds_kwargs)`                   | `create_minic_datasets(source, spec, *, split=None, corruption_types, loader_options, ...)`                        |
| `make_source_dataset(..., preset=...)` / `make_target_dataset(..., preset=...)`         | `make_source_dataset(..., spec=...)` / `make_target_dataset(..., spec=...)`                                        |
| `AudioPreprocessConfig(resampler="tensorflow"\|"kaiser_best"\|"hf_audio")`              | `AudioPreprocessConfig(resampler="soxr")` (closest equivalent)                                                     |
| `MelConfig(filterbank_impl="librosa")` (Slaney scale and norm)                          | `MelConfig(mel_scale="slaney", mel_norm="slaney", filterbank_impl="slaney")`                                       |
| `MelConfig(filterbank_impl="tf")` (v1 default)                                          | `MelConfig(mel_scale="htk", mel_norm="none", filterbank_impl="htk")` (closest equivalent)                          |
| `acoustic.stats.compute_feature_stats(ds, feature_key="inputs")`                        | `acoustic.stats.compute_feature_stats(eval_bundle, feature_key="features")`                                        |
| `justdata.acoustic.{frontends,augment,labels,...}` flat namespace                       | `justdata.acoustic.{host,device}.*` (see [Acoustic module relocations](#acoustic-module-relocations-and-removals)) |
| `justdata.vision.{geometry,corruptions,compositing,colorspace,horizon,poisson,filters}` | `justdata.vision.host.{geometry,corruptions,compositing,colorspace,horizon,poisson,filters}`                       |
| `justdata.vision.encodings.{semantic_targets,panoptic_targets,heatmaps}`                | `justdata.vision.host.{semantic_targets,panoptic_targets,heatmaps}`                                                |
| `justdata.vision.sources`                                                               | `justdata.vision.host.sources.{zenodo,wilds}`; Hugging Face via `justdata.sources.from_hf`                         |
| `justdata.vision.augmentations` / `pipelines.default_*_pipeline` / `tasks`              | Removed; configure `Vision*Spec` fields                                                                            |
| `justdata.vision.tasks.depth`                                                           | Removed                                                                                                            |
