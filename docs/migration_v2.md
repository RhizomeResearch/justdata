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

| v1.7.0                                                                               | v2.0.0                                                                                                           | Action                                                                                                                                                                                       |
| :----------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Core installed `tensorflow>=2.18.1` and `tensorflow-datasets>=4.9.9`                 | Core installs `grain`, `numpy`, `pyarrow`, `jax`, `loguru`, `filelock`, `threadpoolctl`                          | Remove `tensorflow-cpu` / `exclude-dependencies` workarounds and `configure_tensorflow_cpu(...)`. Install your JAX accelerator plugin (`jax[cuda12]`, `jax[tpu]`) separately if needed.      |
| `[vision]` installed `datasets`                                                      | `[vision]` installs `pillow` and `opencv-python-headless`; `[hf]` installs `datasets`                            | Change `justdata[vision]` to `justdata[vision,hf]` when using `hf:` sources.                                                                                                                 |
| `[acoustic]` installed `datasets[audio]`, `torch`, `torchcodec`, `soundfile`, `soxr` | `[acoustic]` installs `soundfile` and `soxr`; `[hf]` installs `datasets`; `[acoustic-ffmpeg]` adds optional `av` | Change `justdata[acoustic]` to `justdata[acoustic,hf]` for `hf_audio:` sources; add `acoustic-ffmpeg` only for MP4/M4A/AAC/WebM containers.                                                  |
| TFDS sources worked without a prefix or extra                                        | Pre-built ArrayRecord TFDS splits require `[tfds]` and the `tfds:` URI prefix                                    | Install `justdata[tfds]` and use `"tfds:<name>"` (unconverted TFRecord-only TFDS datasets are unsupported).                                                                                  |
| `[golden]` and `[wilds]` shared `torch` resolution                                   | `[tool.uv] conflicts` declares `[golden]` and `[wilds]` mutually exclusive (`pytorch-cpu` scoped to `[golden]`)  | Do not combine `--extra golden --extra wilds` in one `uv sync`. Downstream `pip` users pass `--extra-index-url https://download.pytorch.org/whl/cpu` for CPU PyTorch wheels with `[golden]`. |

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
from justdata.vision import VisionClassificationSpec

spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
bundle = justdata.load(
    "hf:cifar10",
    "train",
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
  becomes `mode: Literal["train", "eval"] = "train"` (`drop_remainder` defaults to `True` in `"train"` and `False` in
  `"eval"`). `num_workers=0` alone runs `iter_device()` / `iter_ready()` synchronously and eagerly for debugging (an
  explicit `prefetch=N` enables background H2D overlap).
- **Explicit URI prefixes:** Unprefixed dataset names (e.g. `"cifar10"`) are no longer routed to TFDS; pass an explicit
  URI prefix (`"hf:"`, `"hf_audio:"`, `"zenodo:"`, `"local_audio:"`, `"dcase2025:"`, `"dcase2025_task1"`, `"wilds:"`,
  `"tfds:"`) or a `RecordSource` instance.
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

______________________________________________________________________

## 3. Presets, specs, and retired core modules

- **No `get_pipeline`, `smart_merge`, `core/presets.py`, or `core/adapters.py`:** Replace
  `get_pipeline(dataset=..., preset=..., overrides=...)` with `Spec.from_preset(name).replace(...)`
  (`VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionSegmentationSpec`, `VisionPanopticSpec`, `AudioPreset`).
- **Explicit vision aliases:** `PRESET_REGISTRY` uses exact-key lookup with 5 explicit vision aliases
  (`cifar10 -> cifar`, `imagenet -> _default`, `imagenette -> _default`, `stanford_dogs -> _default`,
  `zenodo -> _default`) instead of implicit prefix matching.
- **New v2 preset hash contract:** Replace `get_resolved_preset(name).hash()` with `spec.preset_hash()` (64-char SHA-256
  over `"justdata.preset.v2:" + spec.to_json()`). Stored v1 preset hashes will not match v2 hashes.
- **No global adapter registry (`core/adapters.py`):** Built-in `RecordSource`s emit canonical records directly.
  `InventorySource.adapter` accepts `Callable[[dict], dict] | None` only (string adapter names are rejected).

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
  anonymous callables raise `TypeError`:

```python
from justdata.core import MetadataFilter, filter_by_metadata, groupby_metadata

# Declarative column predicate (supports exact match and *_in membership):
f1 = filter_by_metadata(device="A", city_in=("vienna", "lyon"))

# Custom named predicate:
f2 = MetadataFilter(
    "non_silent", "1.0", predicate=lambda meta: meta.get("rms", 1.0) > 0.01
)

combined = f1 & f2  # passed as pre_filter=combined to load() or load_replay_epoch()
```

### Eager stage-typed `CachePolicy` v2 (removal of v1 lazy cache materialization)

v1 flags (`cache_dataset`, `cache_path`, `cache_model_inputs`, `model_input_cache_path`,
`allow_train_model_input_cache`, and `CachePolicy(materialization="lazy", callbacks_are_deterministic=...)`) are
removed. Pass a single eager `CachePolicy` to `cache=`:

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

- `metadata_mode="full"` is supported **only** on `bundle.iter_host(metadata_mode="full")`; passing `"full"` to
  `iter_device()` or `iter_ready()` raises `ValueError`.
- Replace `sidecar_metadata_path` / `sidecar_metadata_policy` / `metadata_sidecar` kwargs with a single `sidecar=`
  argument (`MetadataSidecar(path=..., policy=...)` for single-host runs, or immutable
  `MetadataSidecar.from_inventory(admitted)` / `MetadataSidecar.from_metadata(records)` for multi-host runs and
  `load_replay_epoch`).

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
  - `justdata.vision.encodings.{semantic_targets,panoptic_targets,heatmaps}` ->
    `justdata.vision.host.{semantic_targets,panoptic_targets,heatmaps}` (late device mask expansion in
    `justdata.vision.device.targets.ExpandTargetIndexMapOp`)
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
  `(FilePairRecordSource, DenseGeometryTransform)` instead of a `tf.data.Dataset`. Use
  `justdata.vision.pipelines.load_dense_from_files(...)` to get a ready `PipelineBundle`.
- **Vision corruptions bumped to version `"2.0.0"`:** Update `"1.0.0"` version literals in `apply_corruption`,
  `apply_corruption_at`, `apply_corruption_stack`, and `get_corruption_descriptor` to `"2.0.0"`. Inputs are NumPy
  `ndarray`s and seeds are `PCG64` `SeedLike` (`int`, `(a, b)`, `np.ndarray`, `SeedSequence`) instead of `tf.Tensor`.
  `create_minic_datasets` returns `PipelineBundle` (for `str`) or `list[PipelineBundle]` (for sequence) instead of
  `(datasets, n)`.
- **Dense `photometric` contrast domain:** `PhotometricDistortionOp` now runs on device after geometry, computing its
  grayscale contrast luminance mean strictly over `source_valid_mask` pixels and restoring `CONSTANT` pad fill
  afterward.

______________________________________________________________________

## 6. Acoustic and DCASE 2025 changes

- **Removed `justdata.audio` alias:** Replace every `import justdata.audio` / `from justdata.audio ...` with
  `justdata.acoustic`.
- **Removed `ast_pipeline`:** AST presets (`ast_audioset_16k_10s_fbank128`, `ast_esc50_16k_5s_fbank128`,
  `ast_speechcommands_16k_1s_fbank128`) compile directly through `AudioPreset` + `justdata.load`.
- **`AudioPreprocessConfig.resampler`:** Narrowed to `Literal["soxr", "identity"] = "soxr"`. Replace `"tf"`,
  `"kaiser_best"`, or `"librosa"` with `"soxr"`.
- **`MelConfig.filterbank_impl`:** Replaced `"librosa"` with `"slaney"` (all PANNs presets now use `"slaney"`), which
  requires `mel_scale="slaney"` and `mel_norm="slaney"`.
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
- **Torch-free decoding (`AudioDecoder`):** `hf_audio:` always forces `Audio(decode=False)` and decodes via `soundfile`
  (+ optional `[acoustic-ffmpeg]` `av`); v1 `decode_mode="torchcodec"|"justdata"` options are removed.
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
  Replace `source_filter_fn` / `filter_fn` with `pre_filter=MetadataFilter(...)` (composed with `source_domain` /
  `target_domain` via `&`).
- **Audio corruptions module & spectrogram domain:** Replace
  `from justdata.acoustic.corruptions.datasets import create_audio_corruption_datasets` with
  `from justdata.acoustic.corruptions import create_audio_corruption_datasets`. Returns
  `PipelineBundle | list[PipelineBundle]`. When `corruption_domain="spectrogram"`, pass
  `loader_options=LoaderOptions(..., mode="eval")` on a single host and supply exactly one of `cache: CachePolicy` or
  `cache_dir: str | os.PathLike[str]`.

______________________________________________________________________

## 7. Quick-reference API map

| v1.7.0 API / Module                                                             | v2.0.0 Replacement                                                                             |
| :------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------------------- |
| `justdata.core.loader.load_ds(...)`                                             | `justdata.load(source, split, spec, loader_options=LoaderOptions(...))`                        |
| `justdata.core.loader.fetch_ds(...)`                                            | `justdata.core.sources.get_source_loader(uri)` / `RecordSource` / `admit_inventory`            |
| `justdata.core.registry.get_pipeline(...)` / `smart_merge`                      | `Spec.from_preset(name).replace(...)` + `PRESET_REGISTRY`                                      |
| `justdata.core.presets.get_resolved_preset(name).hash()`                        | `spec.preset_hash()` (`justdata.preset.v2:` SHA-256)                                           |
| `justdata.core.adapters` (`@register_adapter`)                                  | Removed; `RecordSource` emits canonical records; `InventorySource.adapter` callable/`None`     |
| `return_raw_ds=True` + `tools["finalize_epoch"]`                                | `bundle.iter_*(epoch=...)` or `justdata.load_replay_epoch(...)`                                |
| `return_config=True`                                                            | `bundle.config` (`ExecutedConfig`, `schema_version=2`)                                         |
| `tf.TensorSpec` in `output_signature`                                           | `justdata.core.ArraySpec` / `BatchSchema`                                                      |
| `InventoryFilter(transformation_id, predicate)`                                 | `InventoryFilter(name, version, predicate)`                                                    |
| `filter_fn` / `source_filter_fn`                                                | `pre_filter=MetadataFilter(...)` / `filter_by_metadata(...)` (rejected on `AdmittedInventory`) |
| `cache_dataset` / `cache_model_inputs` / lazy `CachePolicy`                     | Eager `CachePolicy(path, cutpoint="auto"\|..., max_bytes=..., max_examples=...)`               |
| `configure_tensorflow_cpu(...)`                                                 | Removed (zero TensorFlow in v2.0)                                                              |
| `justdata.core.stats.make_stats_iterator`                                       | Removed (handled internally by `justdata.jax.etl` & `compute_feature_stats`)                   |
| `justdata.audio`                                                                | `justdata.acoustic`                                                                            |
| `justdata.acoustic.compat.ast.ast_pipeline`                                     | `AudioPreset.from_preset("ast_*")` + `justdata.load`                                           |
| `justdata.acoustic.corruptions.datasets.create_audio_corruption_datasets`       | `justdata.acoustic.corruptions.create_audio_corruption_datasets`                               |
| `AudioPreprocessConfig(resampler="tf"\|"kaiser_best"\|"librosa")`               | `AudioPreprocessConfig(resampler="soxr"\|"identity")`                                          |
| `MelConfig(filterbank_impl="librosa")`                                          | `MelConfig(mel_scale="slaney", mel_norm="slaney", filterbank_impl="slaney")`                   |
| `acoustic.stats.compute_feature_stats(ds, feature_key="inputs")`                | `acoustic.stats.compute_feature_stats(eval_bundle, feature_key="features")`                    |
| `justdata.vision.{geometry,corruptions,compositing,colorspace,horizon,poisson}` | `justdata.vision.host.{geometry,corruptions,compositing,colorspace,horizon,poisson}`           |
| `justdata.vision.encodings.{semantic_targets,panoptic_targets,heatmaps}`        | `justdata.vision.host.{semantic_targets,panoptic_targets,heatmaps}`                            |
| `justdata.vision.tasks.depth`                                                   | Removed                                                                                        |
