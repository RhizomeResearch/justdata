# Vision Pipelines

`justdata.vision` is the computer vision modality package for Grain + NumPy host ingestion and pure-JAX device execution
across image classification, DINOv2 self-supervised learning, recorded-geometry semantic and panoptic segmentation,
compositing, and versioned `2.0.0` corruption benchmarks — with **zero `tensorflow` or `torch`** in `justdata[vision]`.

Current pipeline support covers image classification, DINOv2 SSL, semantic segmentation, and panoptic segmentation.
Object detection and depth estimation are out of scope in v2.0. Shared offline inventory, Arrow IPC v2 caching, and
replay contracts live in [docs/inventory.md](inventory.md). Loading popular datasets is covered in
[datasets.md](datasets.md), and the figures on this page come from the `plot_*.py` scripts in
[`examples/vision/`](../examples/README.md#figures).

______________________________________________________________________

## 1. Why justdata owns image transforms

Vision models depend on exact preprocessing semantics: header-guarded RGB decoding, crop and resize interpolation, pixel
domain, normalization, label encoding, tensor layout, and recorded dense geometry. In v2.0, `justdata.vision` assigns
every primitive one authoritative backend across a strict one-way H2D boundary:

- **Pillow (`[vision]`):** `uint8` RGB decoding (with 256 MiB / 32,768 px / 64M-pixel header guards), `timm`-parity
  antialiased bicubic/bilinear crops and resizing, and permanent host CPU `RandAugment` / `TrivialAugment` /
  `TrivialAugmentWide`.
- **OpenCV (`opencv-python-headless`, `[vision]`):** Multi-channel `float32` `restore_dense_scores` /
  `restore_dense_predictions`, spatial 2D filters, and host vision corruptions.
- **Pure NumPy (`np.float64`):** Recorded dense geometry coordinate math, compact `int16` semantic/panoptic target
  encoding, compositing, and FFT DST-I Poisson seamless cloning.
- **Pure JAX (`justdata.vision.device`):** Post-H2D `uint8 -> float32 / 255.0` scaling, pointwise photometrics, DINOv2
  asymmetric multi-crop transforms (including unconditional 2-pass separable `9×9` `GaussianBlur`), channel
  normalization, `NHWC -> NCHW`, `RandomErasing`, zero-collective `[D, B_local]` `Mixup`/`CutMix`, and late
  `ExpandTargetIndexMapOp`.

______________________________________________________________________

## 2. Vision canonical schema

Raw, host, and device vision samples use these keys:

| Key                               | Meaning                                                                                                                                                                                                   |
| :-------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `image`                           | `uint8 [H, W, 3]` on host; scaled/normalized `float32` (`NCHW` when `permute_image=True`) on device.                                                                                                      |
| `global_crops`, `local_crops`     | DINOv2 SSL views (`[B, n_global, ...]` and optional `[B, n_local, ...]`); `uint8` on host, normalized `float32` on device.                                                                                |
| `ibot_masks`, `ibot_mask_weights` | DINOv2 train-only device outputs when `ibot_masking` is enabled: `bool[B, n_global, H_p, W_p]` block masks and `float32` inverse-count weights (`0.0` on unmasked/padded rows).                           |
| `label`                           | Optional class index, one-hot/multi-hot vector, or task target.                                                                                                                                           |
| `mask`                            | Optional semantic segmentation mask (`uint8`/`uint16`/`int16`/`int32`/`int64`, `HW`).                                                                                                                     |
| `panoptic_mask`                   | Optional `int64` `HW` segment-ID map for panoptic segmentation.                                                                                                                                           |
| `segments`                        | Optional panoptic segment table (`segment_ids`, `category_ids`, `is_crowd`, `valid_mask`); batches add recomputed `area` (`int32`) and `bbox` (`int32 [S, 4]`).                                           |
| `geometry`                        | Top-level numeric recorded-geometry dictionary on dense pipelines (survives metadata filtering).                                                                                                          |
| `source_valid_mask`               | `bool [H, W]` marking pixels from the resized source frame (excluding synthetic border padding).                                                                                                          |
| `pixel_valid_mask`                | `bool [H, W]` stricter supervision mask (excluding padding, ignore/void labels, crowds); panoptic `targets["pixel_valid_mask"]` also drops overflow things under `overflow_policy="exclude_supervision"`. |
| `targets`                         | Optional semantic/panoptic targets: compact `int16` `target_index_map` on host; 4D bool `masks` on device.                                                                                                |
| `metadata`                        | Optional nested metadata (`dataset`, `split`, `example_id`, `filename`, `row_id`, `view_id`).                                                                                                             |

Every batched `PipelineBundle` element also carries `padding_mask`, `global_record_index`, `epoch`, `view`, and
`batch_index` (plus `repetition_index` when Repeated Augmentation `num_repeats > 1` is active).

______________________________________________________________________

## 3. Host/Device architecture and locked CPU Pillow RA/TA

Vision specs (`VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionSegmentationSpec`, `VisionPanopticSpec`) compile
into a JAX-free `HostStage` (Grain workers) and a pure-JAX `DeviceStage`:

```mermaid
flowchart TD
    Source["RecordSource (undecoded payloads)<br/>hf: / tfds: / zenodo: / wilds: catalogs /<br/>justdata.sources builders / AdmittedInventory"]

    subgraph Host["HostStage: justdata.vision.host (Grain workers, zero JAX, zero SciPy)"]
        Preprocess["1. host_preprocess<br/>guarded decode, deterministic views"]
        Augment["2. host_augment<br/>corruptions, stochastic crops, CPU Pillow RA/TA"]
        Preprocess --> Augment
    end

    subgraph Device["DeviceStage: justdata.vision.device (pure JAX)"]
        Scale["1. ScaleUint8ToFloat32"]
        Photometric["2. Photometrics"]
        Normalize["3. NormalizeImage, optional PermuteNHWCToNCHW"]
        Mix["4. RandomErasingOp, MixupCutMixOp / PrepareLabelsOp, or IBOTBlockMaskOp"]
        Expand["5. ExpandTargetIndexMapOp"]
        Scale --> Photometric --> Normalize --> Mix --> Expand
    end

    Source --> Preprocess
    Augment -->|"one-way async H2D<br/>uint8 images + int16 target_index_map"| Scale
```

- **Input key selection:** every built-in spec prepends `SelectInputKeys(...)` at `HostStage.preprocess[0]`, stripping
  top-level source keys the spec does not consume. Every spec accepts `image`, `path`, and `metadata`; classification
  also accepts `label` (unless `labeled=False`), segmentation `mask` and `annotation_valid_mask`, and panoptic
  `panoptic_mask`, `annotation_valid_mask`, and `segments`. When a source reports `record_keys()`, `load()` checks them
  against the required inputs (`image` or `path`, plus `label` for classification unless `labeled=False`, and
  `panoptic_mask` and `segments` for panoptic) before spawning workers and raises `ValueError` suggesting
  `justdata.sources.project(source, columns=...)` when one is missing.
- **`host_preprocess`:** decode with header guards (256 MiB encoded file, 32,768 px per side, 64,000,000 decoded
  pixels), PNG IHDR mask checks, and RGB `uint8` conversion, followed by every deterministic view: `EvalViewConfig`
  views, eval crops, non-stochastic `crop_type` crops, and eval-mode dense geometry plus compact `int16`
  `target_index_map`.
- **`host_augment`:** host corruptions, stochastic `crop_type` crops, train-mode DINOv2 stacked crops, CPU Pillow RA/TA,
  or train-mode recorded dense geometry plus compact `int16` `target_index_map`.
- **Step 1:** scales `uint8 -> float32 / 255.0` and, for `CONSTANT` dense padding, restores exact `float32`
  `image_pad_value / 255.0` on `~source_valid_mask`.
- **Step 2 (train mode, or `augment_eval=True` on classification):** `PhotometricDistortionOp`
  (`source_valid_mask`-masked contrast plus `CONSTANT` restore), unmasked `ColorJitterOp`, or `DINOv2PhotometricOp`
  (ColorJitter, Grayscale, `9×9` separable GaussianBlur, Solarize).
- **Step 3:** `mean_std` or `per_image` normalization, then `NHWC -> NCHW` when `permute_image=True`.
- **Step 4 (classification & DINOv2):** `RandomErasingOp`, then zero-collective `[D, B_local]` `padding_mask`-aware
  `MixupCutMixOp` (or `PrepareLabelsOp` when mixing is off) for classification; or zero-collective stratified
  `IBOTBlockMaskOp` (`ibot_masks`, `ibot_mask_weights`) for DINOv2 training when `ibot_masking` is enabled.
- **Step 5 (dense semantic/panoptic targets):** late expansion of `int16[B, H, W]` into `bool[B, T, H, W]`
  `targets["masks"]`.

### Permanent host CPU Pillow RA/TA backend

`RandAugment`, `TrivialAugment`, and `TrivialAugmentWide` run permanently on **host CPU Pillow** inside Grain workers
(`justdata.vision.host.auto_augment`, compiled into `HostStage.augment`). Empirical GPU and TPU benchmarks showed that
unconditional 4-family pure-JAX RA/TA exceeded the 3% end-to-end step-time gate on Tesla T4 and degraded TPU v5e1
throughput, whereas CPU Pillow RA/TA executes in parallel Grain workers at ~0% accelerator step overhead and ~3× v1.7.0
input throughput.

- Preserves the canonical 14-operation `RAND_AUGMENT_OPS` pool (`Identity`, `AutoContrast`, `Equalize`, `Rotate`,
  `Posterize`, `Solarize`, `Color`, `Contrast`, `Brightness`, `Sharpness`, `ShearX`, `ShearY`, `TranslateX`,
  `TranslateY`) and the 31-bin magnitude scale (`B = 30`: `RandAugment` takes a continuous `magnitude` in `[0, 30]` plus
  optional Gaussian `magnitude_std` noise, the noisy level clipped to `[0, 30]`, while `TrivialAugment` and
  `TrivialAugmentWide` draw an integer bin `m ~ U{0..30}`) in `[0, 255]` `uint8` image space between sequential layers.
- Configured via frozen `RandAugmentConfig` and `TrivialAugmentConfig` (`wide=True` for `TrivialAugmentWide`,
  `wide=False` for `TrivialAugment`) on `VisionClassificationSpec` or non-recorded `VisionSegmentationSpec`.
- For non-recorded segmentation (`VisionSegmentationSpec(recorded_geometry=False, emit_semantic_targets=False)`), affine
  ops (`Rotate`, `ShearX`, `ShearY`, `TranslateX`, `TranslateY`) warp the image with bilinear interpolation and the raw
  `mask` with nearest-neighbor interpolation (filling vacated pixels with `mask_fill_value`, default `255`). All RA/TA
  (`augment_type != "none"`, `ra_config`, or `ta_config`) is forbidden on recorded-geometry (`recorded_geometry=True`)
  pipelines, and `VisionPanopticSpec` has no RA/TA fields.

Non-recorded segmentation emits the paired `mask` (no `geometry` or `targets`). It must pass
`emit_semantic_targets=False` because the default `True` raises `ValueError` without recorded geometry; it also rejects
`geometry`, `photometric`, `color_jitter`, `keep_original_mask=True`, and `augment_type="color_jitter"`:

```python
import justdata.vision
from justdata.vision import RandAugmentConfig, VisionSegmentationSpec

paired_spec = VisionSegmentationSpec(
    recorded_geometry=False,
    emit_semantic_targets=False,
    image_size=224,
    crop_type="random_resized",
    augment_type="rand_augment",
    ra_config=RandAugmentConfig(),
    mask_fill_value=255,
)
```

### Classification crops, `EvalViewConfig`, and caching

- All 7 `crop_type` modes (`none`, `random_resized`, `random_resized_hvflip`, `random_pad`, `random_hflip`,
  `resize_random_hflip`, `random_rot90_hflip`) live in `justdata.vision.host.crops` with record-addressed `PCG64` RNG.
- `EvalViewConfig(mode="center_crop"|"resize_crop"|"multi_crop", resize_size=None, num_crops=1, include_flip=False, interpolation="bilinear")`
  inherits target `image_size` from `VisionClassificationSpec.image_size` (using `resize_size` when set else
  `val_resize_size`, where `"auto"` — or `None` under `mode="resize_crop"` — resolves to `int(image_size / 0.875)`).
  Every mode emits `view_metadata` (`crop_box`, `scale`, `flip`, `view_index`); multi-view 5D `[B, V, H, W, 3]` output
  (each `DeviceOp` handling the view axis itself through rank-generic broadcasting, nested `jax.vmap`, or axis-aware
  transposes; `DeviceStage` adds no `vmap`) is emitted whenever `num_views > 1`
  (`V = (num_crops if mode == "multi_crop" else 1) * (2 if include_flip else 1)`), while `V == 1` emits 4D
  `[B, H, W, 3]`.
- **Stage-typed caching (`CachePolicy`):** Vision plans support `"host_preprocessed"` (auto-selected when
  `HostStage.augment` is stochastic) and `"host_ready"` (auto-selected for deterministic vision pipelines, keeping
  cached images 4× smaller as `uint8`).

### Device photometrics and normalization

`VisionClassificationSpec.color_jitter` takes a
`ColorJitterConfig(brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0, probability=1.0)`, applied on device in train
mode when `augment_type="color_jitter"` (the `imagenet_resnet` preset uses
`brightness=contrast=saturation=0.4, hue=0.1`). Setting `color_jitter` with any other `augment_type` raises `ValueError`
instead of being ignored. Normalization uses `normalization_params=(mean, std)` in `[0, 1]` units; `IMAGENET_MEAN`,
`IMAGENET_STD`, and `IMAGENET_NORM` (the `(mean, std)` pair) are exported from `justdata.vision`, and
`normalization_mode="per_image"` standardizes each image instead.

To look at augmentations, set `normalize_image=False` and `permute_image=False` so device outputs stay `[0, 1]` NHWC
images, and disable Mixup/CutMix (`mixup_alpha=0.0, cutmix_alpha=0.0`). This is how
[`plot_augmentations.py`](../examples/vision/plot_augmentations.py) draws five training views of one photo per preset:

![Five training views of one harbour photo under the imagenet_resnet, _default, TrivialAugmentWide, imagenet_a3, and wilds:rxrx1_strong presets](assets/vision-augmentations.jpg)

DINOv2 emits two global and eight local crops per image, each with its own photometric draw:

![DINOv2 global and local crops of one photo](assets/vision-dinov2-crops.jpg)

______________________________________________________________________

## 4. How to choose a preset

Import `justdata.vision` to register all **20 built-in vision presets** and **5 explicit exact-key aliases**
(`cifar10 -> cifar`, `imagenet -> _default`, `imagenette -> _default`, `stanford_dogs -> _default`,
`zenodo -> _default`). Customize any preset with `Spec.from_preset(...).replace(...)` and record `spec.preset_hash()`
(`justdata.preset.v2:` SHA-256) in experiment metadata:

| Use case                                   | Preset & Spec Class                                                                                                  |
| :----------------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| CIFAR-10 / CIFAR-100 32 px classification  | `VisionClassificationSpec.from_preset("cifar10")` or `"cifar100"`.                                                   |
| Standard ImageNet ViT / ConvNeXt recipe    | `VisionClassificationSpec.from_preset("imagenet")` (`_default`).                                                     |
| Legacy ImageNet ResNet (`ColorJitter`)     | `VisionClassificationSpec.from_preset("imagenet_resnet")`.                                                           |
| ResNet Strikes Back recipes                | `VisionClassificationSpec.from_preset("imagenet_a1" \| "imagenet_a2" \| "imagenet_a3")`.                             |
| DINOv2 multi-crop self-supervised learning | `VisionDINOv2Spec.from_preset("dinov2")`.                                                                            |
| Embeddings or pseudo-labels, no labels     | Any classification preset with `.replace(labeled=False)` ([below](#unlabeled-data-and-embeddings)).                  |
| WILDS image classification                 | `VisionClassificationSpec.from_preset("wilds:{camelyon17,fmow,iwildcam,rxrx1}")` (or `*_strong`).                    |
| Non-recorded paired segmentation           | `VisionSegmentationSpec.from_preset("kitti_road")`.                                                                  |
| Recorded semantic segmentation             | `VisionSegmentationSpec.from_preset("segmentation_a2")` (`a3` lighter, `a1` large scale jitter).                     |
| Recorded panoptic segmentation             | `VisionPanopticSpec` built from a `segmentation_a*` geometry ([§15](#15-generic-segmentation-augmentation-presets)). |

Two preset families need specializing before `compile()` or `justdata.load()`:

- **Classification label count:** `VisionClassificationSpec.compile()` raises `ValueError` when `num_classes` is `None`
  and Mixup/CutMix, `one_hot_labels`, `label_smoothing`, or `bce_target` is active in `single_label` mode. Every CIFAR
  and ImageNet preset enables Mixup/CutMix and label smoothing, so call `.replace(num_classes=...)` on them (not needed
  with `labeled=False`).
- **Segmentation classes:** the `segmentation_a*` presets ship empty `geometry.class_values`, so compiling them raises
  `ValueError` until you call `spec.replace(geometry=spec.geometry.replace(class_values=...))`. They are
  `VisionSegmentationSpec` presets: `VisionPanopticSpec.from_preset("segmentation_a2")` raises `TypeError`, so build a
  `VisionPanopticSpec` from their geometry instead ([§15](#15-generic-segmentation-augmentation-presets)).

See [docs/presets.md](presets.md) for the complete table of all 20 vision presets and defaults.

______________________________________________________________________

### Unlabeled data and embeddings

`VisionClassificationSpec(labeled=False)` runs a classification preset's preprocessing over images without labels, for
example to extract embeddings with a pretrained model or to make pseudo-labels:

```python
import justdata
from justdata.core.specs import LoaderOptions
from justdata.sources import from_folder
from justdata.vision.specs import VisionClassificationSpec

spec = VisionClassificationSpec.from_preset("imagenet_resnet").replace(labeled=False)
bundle = justdata.load(
    from_folder("images/", layout="unlabeled"),
    spec,
    loader_options=LoaderOptions(
        global_batch_size=256, mode="eval", drop_remainder=False
    ),
)
with bundle.iter_ready() as batches:
    for batch in batches:
        embeddings = model(batch["image"])  # your model
        keep = batch["padding_mask"]  # False on the final batch's padding rows
        record_ids = batch["global_record_index"][keep]
```

With `labeled=False`, the spec requires only `image` or `path`, strips a `label` the source carries (so labelled sources
work too), declares no `label` schema leaf, and skips label normalization, `PrepareLabelsOp`, and
`keep_hard_label_in_metadata`. The label options (`num_classes`, `label_mode`, `one_hot_labels`, `label_smoothing`,
`bce_target`) are ignored, so presets that train with them load in eval mode unchanged. Eval views, `augment_eval`, and
train-mode image augmentation still apply. Mixup and CutMix mix images through their labels, so `compile()` raises
`ValueError` when either would be active; set `mixup_alpha=0.0` and `cutmix_alpha=0.0` for unlabelled train mode.
`global_record_index` (and `metadata` under `metadata_mode="full"`) joins each row back to its source record.

## 5. WILDS source loading

Install `justdata[vision,wilds]` and import `justdata.vision`. WILDS sources (`wilds:`) construct their path and
metadata tables strictly in the **main process** (`justdata.vision.host.sources.wilds`) so spawned Grain workers never
import `torch` or `wilds`. A dataset exposing on-disk image paths raises `FileNotFoundError` for a missing image file
and `ValueError` for a missing `metadata_array` or required `y_array`; only datasets exposing no on-disk paths are
decoded into in-memory `uint8` arrays:

```python
from pathlib import Path

import justdata
import justdata.vision
from justdata.core import CachePolicy, LoaderOptions
from justdata.vision import VisionClassificationSpec

local_ssd = Path("/local_ssd/justdata")
wilds_ds = "wilds:fmow?split_scheme=time_after_2016&download=true"
spec = VisionClassificationSpec.from_preset("wilds:fmow").replace(num_classes=62)

bundle = justdata.load(
    wilds_ds,
    spec,
    split="train",
    loader_options=LoaderOptions(
        global_batch_size=32,
        mode="train",
        seed=0,
        metadata_mode="numeric_only",
    ),
    data_dir=local_ssd / "sources",
    cache=CachePolicy(
        local_ssd / "cache/fmow-train-224",
        cutpoint="auto",  # wilds:fmow has deterministic host stages -> caches compact uint8 at "host_ready"
        max_bytes=64 * 1024**3,
        max_examples=200_000,
    ),
)
```

Supported WILDS datasets are image classification only: `camelyon17`, `fmow`, `iwildcam`, and `rxrx1`. Separate query
options with `&`; unknown or duplicate options raise `ValueError`:

| Option            | Default    | Behavior                                                                                                                                                                                                                 |
| :---------------- | :--------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `download`        | `false`    | Download missing data into `<data_dir>/wilds` (`true`/`1`/`yes`/`y` or `false`/`0`/`no`/`n`).                                                                                                                            |
| `split_scheme`    | `official` | WILDS split scheme passed to `wilds.get_dataset` (e.g. `time_after_2016` for FMoW).                                                                                                                                      |
| `version`         | WILDS' own | WILDS dataset version string.                                                                                                                                                                                            |
| `unlabeled`       | `false`    | Allowed only with unlabeled splits (`*_unlabeled`, `extra_unlabeled`), which already enable WILDS' unlabeled data and load without labels. Load labeled and unlabeled splits in separate `load()` calls.                 |
| `source_metadata` | none       | FMoW only: `location_id`, `timestamp`, or both (comma-separated), aligned through WILDS' authoritative `full_idxs` public-to-raw mapping. Unknown, duplicate, or target-equivalent fields (`y`, `category`) fail closed. |

Inspect string `wilds_source` fields on host via `bundle.iter_host(metadata_mode="full")` or persist them via
`MetadataSidecar`.

### Other source URIs and extras

Import `justdata.vision` to register the `zenodo:` and `wilds:` catalogs along with the modality-neutral `hf:` and
`tfds:` catalogs from `justdata.sources` (shared with `justdata.acoustic`). URI strings require `split=...`. Install the
extras listed for each prefix:

| URI                                 | Extras                         | Contract                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| :---------------------------------- | :----------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `hf:<repo>`, `tfds:<name>`          | `[vision,hf]`, `[vision,tfds]` | Modality-neutral catalogs; see [sources.md](sources.md#from_hf).                                                                                                                                                                                                                                                                                                                                                                                        |
| `zenodo:<record_id>?file=<archive>` | `[vision]`                     | `record_id` is a positive integer and `file` (the only option, required) is the archive basename in that record. The zip or tar archive must be an ImageFolder: `<split>/<class>/<image>` at the top level or under one top-level directory; files directly under a split directory are ignored. Labels index the sorted union of class folder names across splits. Checksums are verified when the record declares one (`md5` or `<algorithm>:<hex>`). |
| `wilds:<dataset>[?option=...]`      | `[vision,wilds]`               | See the option table above.                                                                                                                                                                                                                                                                                                                                                                                                                             |

Catalog URIs never rename columns. When a dataset's columns differ from the spec's input keys, build the source in
Python and pass it to `justdata.load` with `split=None`. For example, CIFAR-10 on the Hugging Face Hub names its image
column `img`:

```python
import justdata
import justdata.sources
import justdata.vision  # noqa: F401
from justdata.core import LoaderOptions
from justdata.vision import VisionClassificationSpec

cifar_test = justdata.sources.from_hf(
    "uoft-cs/cifar10", split="test", columns={"image": "img"}
)
bundle = justdata.load(
    cifar_test,
    VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10),
    loader_options=LoaderOptions(global_batch_size=256, mode="eval"),
)
```

`justdata.sources.project(source, columns={...})` renames columns on any existing `RecordSource`, and `from_folder`,
`from_manifest`, `from_records`, `from_columns`, `from_arrow_table`, `from_arrow`, `from_tfds`, and `wrap` build sources
from local folders, CSV/TSV/JSONL manifests, in-memory data, Arrow IPC shards, prepared TFDS splits, or any indexable
object (see [docs/sources.md](sources.md)). Sources emit undecoded payloads (paths, bytes, or `{bytes, path}` mappings);
the spec's `DecodeVisionImage` decodes them in `host_preprocess`. When `image` is absent it decodes a top-level `path`
instead, and it always moves `path` into `metadata["path"]` / `metadata["filename"]` (unless already set). Segmentation
specs decode `mask` with `mask_dtype="auto"` (8-/16-bit grayscale PNG following the IHDR bit depth, or materialized
`bool`/`uint8`/`uint16`/`int16`/`int32`/`int64` arrays), and panoptic specs decode `panoptic_mask` with
`mask_dtype="panoptic"` (COCO RGB/RGBA PNG as `R + 256*G + 65536*B`, or grayscale ids, into `int64`).

For remote/downloaded sources, `data_dir` is a cache root namespaced under `hf/`, `wilds/`, `zenodo/`, and `tfds/`
(default `~/.cache/justdata`).

**Untrusted-media and Zenodo security bounds:** Shared `justdata.vision.host.decode` enforces the **256 MiB encoded file
cap, 32,768 px per-dimension limit, and 64,000,000-pixel decoded budget** on every image and mask the built-in specs
decode, whatever the source. `hf:` and `from_hf` force `decode=False` on every media feature so raw bytes always pass
through these guards, and `normalize_rgb_array` raises `ValueError` on materialized non-`uint8` images containing
NaN/Inf or values outside `[0, 255]` instead of clipping them. `zenodo:` additionally enforces positive numeric record
IDs, basename-only archive names, HTTPS `zenodo.org` origin pinning, 60 s network timeout, 1 h overall deadline, 20 GiB
archive limit, exact declared size and checksum verification, 100,000-member / 100 GiB extraction budgets,
regular-files-and-directories-only extraction (rejecting symlinks, special files, duplicates, and path escapes), and
per-archive interprocess locking.

______________________________________________________________________

## 6. CIFAR, ImageNet, DINOv2, and WILDS preset contracts

- **CIFAR (`cifar`, `cifar100`):** 32 px inputs, `random_pad(padding=4)`, horizontal flip, host CPU Pillow
  TrivialAugmentWide, CIFAR-10 / CIFAR-100 normalization, `NCHW` layout, Mixup 0.8 / CutMix 1.0, RandomErasing 0.25.
- **ImageNet (`_default`, `imagenet_resnet`, `imagenet_a1`/`a2`/`a3`):** ImageNet mean/std normalization, deterministic
  evaluation views (`val_resize_size="auto"` -> 256 px for `_default`/`imagenet_resnet`, `None` for A1/A2, `236` with
  `train_image_size=160` for FixRes A3), host CPU Pillow RandAugment (or device ColorJitter for `imagenet_resnet`),
  optional Repeated Augmentation via `.replace(num_repeats=3)`, and device Mixup/CutMix.
- **DINOv2 (`dinov2`):** Host extracts stacked `uint8` `global_crops` (`[B, 2, 224, 224, 3]`) and `local_crops`
  (`[B, 8, 98, 98, 3]`, $7 \times 14$ for ViT-\*/14 patch alignment); device applies asymmetric `ColorJitter` (with
  per-crop random permutation of active brightness/contrast/saturation/hue ops matching `torchvision`),
  `RandomGrayscale`, unconditional 2-pass separable `9×9` `GaussianBlur` (`sigma in [0.1, 2.0]`), `Solarize` at
  threshold `0.5`, ImageNet normalization, `NCHW`, and stratified rectangular `IBOTBlockMaskOp` (`IBOTMaskingConfig`,
  `patch_size=14`, `mask_probability=0.5`, `mask_ratio_min_max=(0.1, 0.5)`) emitting `ibot_masks` (`bool[B, 2, 16, 16]`)
  and `ibot_mask_weights` (`float32[B, 2, 16, 16]`, zeroed on padded rows; pass `ibot_masking=None` to opt out).
  `global_blur_probs=(1.0, 0.1)` and `local_blur_prob=0.5` apply blur with probability `p`, matching the intended
  BYOL/DINO/DINOv2 design rather than the inverted `keep_p = 1 - p` bug in `facebookresearch/dinov2`
  (`dinov2/data/transforms.py`); pass `.replace(global_blur_probs=(0.0, 0.9))` only if bug-for-bug parity is explicitly
  required. In `mode="eval"` it emits no crops or iBOT masks: a single `image` (`[B, 224, 224, 3]` on host) resized on
  the shorter side to `int(224 / 0.875) = 256` px and center-cropped, then normalized without photometric augmentation.
- **WILDS (`wilds:*` and `wilds:*_strong`):** Benchmark-faithful defaults (`camelyon17` 96 px, `fmow` 224 px, `iwildcam`
  448 px, `rxrx1` 256 px with `random_rot90_hflip` and `normalization_mode="per_image"`) plus opt-in `_strong` recipes
  with Mixup/CutMix disabled by default.

______________________________________________________________________

## 7. Evaluation split safety

Passing `LoaderOptions(global_batch_size=..., mode="eval")` compiles every vision spec in evaluation mode: no training
crops, no RA/TA, no photometric augmentation, no Mixup/CutMix or RandomErasing (unless `augment_eval=True` is set
explicitly on `VisionClassificationSpec`), deterministic `0..N-1` record order, and `drop_remainder=False` by default so
every real sample is retained with `padding_mask=True`.

______________________________________________________________________

## 8. Metadata modes for JAX

`LoaderOptions.metadata_mode` (`"numeric_only"` by default, `"none"`, or host-only `"full"`) and `MetadataSidecar` joins
are shared with acoustic pipelines and described in [inventory.md](inventory.md#metadata-sidecars). For vision,
`view_id` is reserved in record metadata: it always comes from `PipelinePlan.view_descriptors`, so a record carrying a
`view_id` key raises `ValueError` under `metadata_mode="numeric_only"`.

______________________________________________________________________

## 9. Golden compatibility and contract tests

- `tests/test_golden_poisson.py` provides **3 golden tests** comparing pure-NumPy `np.float64`
  `justdata.vision.host.poisson.seamless_clone` against pinned `opencv-python-headless==5.0.0.93`
  `cv2.seamlessClone(NORMAL_CLONE)` (part of the 26-test golden suite in [docs/golden_tests.md](golden_tests.md)).
- `tests/test_vision_preset_contracts.py` pins the `spec.preset_hash()` of all 20 built-in vision presets and validates
  the 16 classification/SSL presets and 5 aliases (`justdata.preset.v2:` hex format, distinctness, round-trip hash
  stability, normalization, and deterministic eval contracts). The behavior of the 4 dense segmentation presets
  (`kitti_road`, `segmentation_a1`/`a2`/`a3`) is tested in `tests/test_presets.py` and
  `tests/test_segmentation_presets.py`.
- `tests/test_v1_numerical_parity.py` verifies v2.0 deterministic numerical parity against frozen v1.7.0 snapshots in
  `tests/fixtures/v1_7_reference.npz` with zero TensorFlow installed.

______________________________________________________________________

## 10. Versioned image corruptions

All 19 decoded-image corruptions live in `justdata.vision.host.corruptions` (NumPy, OpenCV, Pillow) and bump their
registered descriptor version to **`2.0.0`** in v2.0. `get_corruption_descriptor(name, version)` returns an immutable
plain-Python `CorruptionDescriptor`; `list_corruption_descriptors()` lists all descriptors in stable order.

```python
from justdata.vision.host.corruptions import apply_corruption

shifted = apply_corruption(
    decoded_rgb_uint8,
    name="gaussian_noise",
    version="2.0.0",
    severity=3,
    seed=(123, 456),  # int, tuple/sequence of ints, ndarray, or SeedSequence -> PCG64
)
```

- **Five standard version-`2.0.0` operators** (`uint8` RGB HWC -> `uint8` RGB HWC): `gaussian_blur` (`sigma` 0.5, 1.0,
  2.0, 3.0, 4.0 via OpenCV depthwise `filter2D` + reflect-101), `gaussian_noise` (unit-range std 0.01, 0.02, 0.04, 0.08,
  0.16 via `PCG64`), `jpeg_compression` (Pillow RGB 4:2:0 quality 90, 75, 55, 35, 15), `contrast_reduction` (factor 0.9,
  0.75, 0.6, 0.45, 0.3 around 127.5), and `brightness_reduction` (factor 0.9, 0.8, 0.7, 0.6, 0.5).
- **Four Mini-C family operators** (`blur`, `noise`, `digital`, `weather` at version `2.0.0`) remain available directly
  via `apply_minic_corruption` and through `create_minic_datasets`.

[`plot_corruptions.py`](../examples/vision/plot_corruptions.py) renders every standard and Mini-C operator at severities
1–5:

![Standard and Mini-C image corruptions of one harbour photo at severities 1 to 5](assets/vision-corruptions.jpg)

`justdata.vision.minic.create_minic_datasets` (also dispatched via `justdata.create_corruption_datasets("vision", ...)`)
returns a `PipelineBundle` for a single string or `list[PipelineBundle]` for a sequence. It prepends the corruption to
`HostStage.augment`, so the corruption runs after `host_preprocess` (decode plus any deterministic view: eval
resize/center crop, `EvalViewConfig` views, non-stochastic `crop_type` crops, or eval-mode dense geometry) and before
stochastic crops, RA/TA, and device normalization. In `mode="eval"` the corruption therefore sees the resized eval view,
not the original image. Each bundle records `corruption`, `corruption_version`, `corruption_identity`,
`corruption_identity_hash`, `severity`, and `corruption_domain` in view descriptors and metadata. Every per-corruption
`load()` shares one corruption-independent base `cache: CachePolicy`: `cutpoint="auto"` resolves to
`"host_preprocessed"`, and an explicit `"host_ready"` or `"device_frontend"` raises `ValueError`:

```python
import justdata.sources
import justdata.vision
from justdata.core import LoaderOptions
from justdata.vision import VisionClassificationSpec
from justdata.vision.minic import create_minic_datasets

spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
cifar_test = justdata.sources.from_hf(
    "uoft-cs/cifar10", split="test", columns={"image": "img"}
)
bundles = create_minic_datasets(
    cifar_test,
    spec,
    corruption_types=["gaussian_noise", "jpeg_compression", "blur"],
    severity=3,
    loader_options=LoaderOptions(global_batch_size=128, mode="eval", seed=0),
)
```

### Continuous strength, episodes, and scene inputs

Descriptors declaring `identity_parameters` accept continuous strengths in `[0, max_strength]` (strength 0 is identity,
integers match severity rows, intermediate values interpolate via `linear`, `log`, or `nearest`).
`resolve_parameters(name, version, strength)` returns the float32-rounded parameters without rendering:

```python
from justdata.vision.host.corruptions import Horizon, apply_corruption_at

result = apply_corruption_at(
    frame_uint8,
    name="haze",
    version="2.0.0",
    strength=2.4,
    seed=(frame_index, 7),
    episode_seed=(episode_index, 7),
    horizon=Horizon(612.0, 640.0, camera_height_m=2.0, focal_length_px=1365.4),
)
result.image  # uint8, same shape
result.record.to_dict()  # resolved parameters, mode, inputs, episode_seed source
```

- `seed` drives per-frame `PCG64` draws; `episode_seed` drives episode-persistent draws (droplet layout, rain slant,
  motion angle, glitter column, haze texture; derived via salt `0x45504953` when omitted).
- Auxiliary inputs `depth_m` (`float32` HW in metres), `horizon` (`Horizon`), and `region` (`bool` HW) are validated
  against each descriptor's declared `auxiliary_inputs` and ordered `modes`.
- Under `spatial_scale_policy="relative_to_width"`, spatial parameters scale by `width / reference_width` before
  rendering while recorded parameters stay in reference pixels.
- `apply_corruption_stack(image, steps=[(name, version, strength), ...], seed=..., episode_seed=None, ...)` chains
  continuous-strength descriptors in `float32`, clips each step to `[0, 1]`, rounds once half-to-even at the end, and
  records `result.record.identity` (`stack:sha256:...`). Because host corruptions run purely in NumPy/OpenCV, outputs
  are deterministically byte-identical with zero TF Grappler constant-folding drift.

### Scene condition corruptions

All ten conditions below are version `2.0.0` and photometric (`label_effect="none"`), accepting `uint8` or `float32` RGB
in `[0, 255]` and returning `uint8` (round half to even). `lens_droplets`, `rain`, and `sun_glitter` use
`spatial_scale_policy="relative_to_width"` with reference width 1024 and `motion_blur` with reference width 224; the
other six use `"absolute_pixels"` and have no reference width:

| Name                 | Model                                                                                                                                                                         | Severity 1–5                                                                              | Source of the values                                   |
| :------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------- | :----------------------------------------------------- |
| `haze`               | `I = J t + A (1 - t)` in display space. `t = exp(-beta d)` from `depth_m`, flat-water `horizon` geometry, or homogeneous `t`. Airlight `A` from dark channel. Patchiness 0.3. | `beta` 0.003, 0.005, 0.01, 0.02, 0.04 1/m; homogeneous `t` 0.85 to 0.25                   | Sakaridis et al. (Foggy Cityscapes); ImageNet-C plasma |
| `low_light`          | Linear-light exposure gain, Gaussian noise of variance `signal * shot + read`, camera gain `clip(0.6 mean(L) / mean(noisy), 1, cap)`.                                         | gain 0.5 to 0.03; shot 1/2000 to 1/120; read `exp(2.18 ln shot + 1.20)`; cap 1.5 to 6     | Request; Brooks et al. noise model                     |
| `sun_glitter`        | Thresholded anisotropic noise under an episode-fixed column band, bloom, screen blend, veiling. Region from `region`, else below `horizon`, else lower half.                  | band sigma 0.08 to 0.25 of width; lit share 0.02 to 0.22; bloom 0.1 to 0.5; veil 1 to 0.8 | Request                                                |
| `lens_droplets`      | Feathered ellipses showing a mirrored, minified (3×), blurred view with darker rim; episode layout; droplet `k` fades in between counts `k` and `k + 1`.                      | count 4, 8, 16, 28, 45; max radius 14 to 38 px; opacity 0.7 to 0.9                        | Request; Halimeh and Roser model                       |
| `rain`               | Albumentations `RandomRain`: grey 200 streaks of length H/8, slant within ±10 px per episode, 7 px box blur, saturating add, brightness 0.7.                                  | drops per row 1/4, 1/3, 1, 2, 4                                                           | Albumentations defaults                                |
| `motion_blur`        | ImageMagick one-sided Gaussian along a ray; angle within ±45° per episode, ±2° per frame; reference width 224.                                                                | (radius, sigma) (10, 3), (15, 5), (15, 8), (15, 12), (20, 15)                             | ImageNet-C                                             |
| `overexposure`       | Linear-light gain with clipping.                                                                                                                                              | gain 1.3, 1.6, 2.0, 2.6, 3.4                                                              | Request                                                |
| `white_balance_warm` | Red and blue gains from Planckian blackbody table relative to 6500 K in display space.                                                                                        | 5500, 4500, 4000, 3500, 3000 K                                                            | Albumentations / Kornia Planckian table                |
| `white_balance_cool` | Same as `white_balance_warm`.                                                                                                                                                 | 7500, 9000, 10500, 12500, 15000 K                                                         | Albumentations / Kornia Planckian table                |
| `shot_noise`         | `Poisson(x / q) q` in display space, `q = 1 / c`.                                                                                                                             | `c` 60, 25, 12, 5, 3                                                                      | ImageNet-C                                             |

The same script sweeps each condition through strengths 1–5 with `apply_corruption_at` (passing a `Horizon` to
`sun_glitter`) and stacks haze, rain, and lens droplets with `apply_corruption_stack`:

![Scene condition corruptions of one harbour photo at strengths 1 to 5, plus a haze, rain, and lens droplet stack](assets/vision-conditions.jpg)

[`maritime_conditions.py`](../examples/vision/maritime_conditions.py) drifts a condition over an episode of frames and
records each frame's parameters.

______________________________________________________________________

## 11. Vision/acoustic parity guarantees

See the shared parity contract table in [docs/acoustic.md](acoustic.md#9-visionacoustic-parity-guarantees), enforced
continuously by `tests/test_cross_modal_parity.py`.

______________________________________________________________________

## 12. Replayable dense segmentation

Use `VisionSegmentationSpec(recorded_geometry=True, geometry=DenseGeometryConfig(...))` (or specialize a
`segmentation_a*` preset) for paired, aspect-preserving dense training and deterministic evaluation. Spec validation
rejects simultaneous `photometric` and `color_jitter`, and forbids all RA/TA (`augment_type != "none"`, `ra_config`, or
`ta_config`) when `recorded_geometry=True`:

```python
import numpy as np

import justdata
import justdata.vision
from justdata.core import LoaderOptions
from justdata.vision import DenseGeometryConfig, VisionSegmentationSpec
from justdata.vision.host.geometry import (
    read_original_mask,
    restore_dense_predictions,
)

spec = VisionSegmentationSpec(
    recorded_geometry=True,
    geometry=DenseGeometryConfig(
        class_values=(0, 1, 2),
        ignore_value=255,
        train_crop_size=512,
        train_resize_range=(512, 1024),
        horizontal_flip_probability=0.5,
        eval_long_side=1024,
        eval_upscale=False,
        patch_size=16,
        image_pad_mode="CONSTANT",
        image_pad_value=(0.0, 0.0, 0.0),
        image_antialias=True,
    ),
    eval_canvas=(576, 1024),  # static patch-aligned eval canvas -> 1 XLA compile
    emit_semantic_targets=True,
)
```

- **Training geometry:** Samples either an inclusive shorter-side integer from `train_resize_range` or a fit-scale
  factor from `train_scale_range` (exactly one required), resizes in aspect-preserving host `np.float64` coordinates,
  pads to fit `train_crop_size`, crops uniformly, flips horizontally with `horizontal_flip_probability`, and pads to
  `patch_size`.
- **Static `eval_canvas` and opt-in `load_bucketed_eval`:** Evaluation caps the longer side at `eval_long_side` (without
  upscaling unless `eval_upscale=True`) and pads bottom/right onto `eval_canvas` (when `None`, falls back to
  `geometry.eval_canvas` before defaulting to the patch-aligned square derived from `eval_long_side`; pass an explicit
  patch-aligned `(H, W)` rectangle such as `(576, 1024)` for 16:9 frames). For mixed-aspect evaluation sets, call
  `justdata.vision.load_bucketed_eval(source, spec, *, split=None, loader_options, buckets, data_dir=None, topology=None)`.
  It partitions records into $K \le 6$ fixed-canvas bundles without decoding pixels and returns
  `list[tuple[tuple[int, int], PipelineBundle]]` in caller bucket order. Iterate those bundles in lockstep across hosts;
  empty buckets are omitted consistently on every host. It requires:
  - `loader_options.mode == "eval"`;
  - a recorded `VisionSegmentationSpec` or a `VisionPanopticSpec`;
  - 1 to 6 unique, patch-aligned `(H, W)` buckets;
  - a source whose `get_record_metadata(index)` provides manifest dimensions as `height`/`width`,
    `image_height`/`image_width`, or a 2-sequence `original_size` (also `image_shape`, `image_size`, or `shape`).
- **Masked `photometric` vs. unmasked `color_jitter` & `CONSTANT` pad restoration:** On `DeviceStage`,
  `ScaleUint8ToFloat32` restores exact `float32` `image_pad_value / 255.0` on `~source_valid_mask` whenever
  `image_pad_mode == "CONSTANT"`. `PhotometricDistortionOp` computes its grayscale contrast luminance mean strictly over
  `source_valid_mask` (with an empty-mask guard across all pad modes) and restores `image_pad_value / 255.0` on
  `~source_valid_mask` for `CONSTANT` borders; `ColorJitterOp` remains unmasked. Neither alters masks or validity.
- **Validity masks:** `source_valid_mask` marks pixels coming from the resized source frame (including ignore regions);
  `pixel_valid_mask` additionally excludes ignore labels, unavailable `annotation_valid_mask`, and panoptic void/crowd
  pixels, while panoptic `targets["pixel_valid_mask"]` also drops overflow thing pixels under
  `overflow_policy="exclude_supervision"`; `padding_mask` marks real batch rows.
- **Original ground-truth mask lookup:** Static batched evaluation omits variable-shape `original_mask`. Retrieve
  original-resolution ground truth on host via
  `justdata.vision.host.geometry.read_original_mask(source, int(global_record_index), key="mask")` (or
  `key="panoptic_mask"`), which reads `source[index][key]` from any `RecordSource` (`AdmittedInventory`,
  `justdata.sources` builders, `ConcatRecordSource`, `hf:`, or custom) and returns a 2-D `[H, W]` array.
  `"panoptic_mask"` decodes through `decode_panoptic_mask_payload` (8-bit RGB/RGBA PNGs or `uint8[H, W, 3|4]` arrays as
  `R + 256*G + 65536*B`, 8-/16-bit grayscale PNGs or integer arrays as ids, all `int64`); every other key decodes
  through `decode_mask_payload(dtype="auto")` (PNG bytes, paths, and `{bytes, path}` payloads as 8-/16-bit grayscale
  PNGs, or materialized integer `[H, W]` / `[H, W, 1]` arrays). Alternatively, use `iter_host` at `global_batch_size=1`
  with `keep_original_mask=True`.

### Numeric records and replay

`sample["geometry"]` carries `version` (`2` for new records; version-1 records remain replayable), `original_size`,
`resized_size`, `model_input_size`, `grid_size`, `crop_box`, `pre_padding`, `post_padding`, `horizontal_flip`,
`is_training`, `image_antialias`, `image_interpolation`, `mask_interpolation`, `alignment`, `image_pad_mode`,
`image_pad_value`, `mask_fill_value`, `class_values`, and `patch_size`.

Versions 1 and 2 share these persisted integer codes. Replay, `center_dense_crop`, and restoration reject records that
carry any other value:

| Field                 | Code                                                                          |
| :-------------------- | :---------------------------------------------------------------------------- |
| `image_interpolation` | `1` (bilinear RGB resampling)                                                 |
| `mask_interpolation`  | `0` (nearest-neighbor categorical resampling)                                 |
| `alignment`           | `1` (half-pixel centers)                                                      |
| `image_pad_mode`      | `0` = `"CONSTANT"`, `1` = `"REFLECT"`, `2` = `"SYMMETRIC"` (never renumbered) |

Direct host helpers in `justdata.vision.host.geometry`:

- `sample_dense_geometry(original_size, config, *, is_training, seed=None, rng=None, eval_canvas=None)`
- `center_dense_crop(record, center, *, offset=(0, 0))` (object-centric crop repositioning on training records)
- `replay_dense_geometry(sample, record, *, categorical_fields=None)` (replays RGB, mask, validity, and optional extra
  paired integer/boolean HW maps without an RNG)
- `decode_mask_png(contents, *, dtype="auto")` (validates 16-byte PNG signature and 8-/16-bit grayscale IHDR before
  Pillow decode and returns a 2-D `[H, W]` mask; `"auto"` follows the IHDR bit depth, `"uint8"` / `"uint16"` require it;
  rejects palette, RGB, and JPEG masks); `justdata.vision.host.decode.decode_mask_payload(value, *, dtype="auto")` also
  accepts paths, `{bytes, path}` mappings, grayscale PIL images, and integer arrays, always returning 2-D `[H, W]`, with
  `MaskDecodeMode` `"uint8"`, `"uint16"`, `"auto"`, or `"panoptic"` (`int64` panoptic ids)
- `dense_views_from_files(image_paths, config, *, mask_paths=None, mask_dtype="auto", seeds=None, eval_canvas=None, fixed_eval_canvas=False, allow_symlinks=False) -> tuple[TabularRecordSource, DecodeAndDenseGeometryTransform]`
  (JAX-free host components: the source emits undecoded `path` and `mask` file paths, and the transform decodes then
  applies dense geometry) and
  `justdata.vision.pipelines.load_dense_from_files(..., mask_dtype="auto", allow_symlinks=False) -> PipelineBundle`
  (wrapped bundle builder). Both reject symlinked image or mask files unless `allow_symlinks=True`.

### Semantic class-mask targets (compact `int16` transport)

When `emit_semantic_targets=True`, host workers run `justdata.vision.host.semantic_targets.semantic_map_to_targets` and
emit 1D target metadata (`class_ids`, `class_indices`, `target_valid_mask`, `num_targets`, `supervision_valid`) plus a
compact 2D **`target_index_map: int16[H, W]`** (sparse `class_values` slot indices `0..len(class_values)-1`, `-1` for
void/ignore). At the **end** of `DeviceStage`, `ExpandTargetIndexMapOp` (`justdata.vision.device.targets`) expands
`target_index_map` into 4D boolean `targets["masks"]` (`[B, T, H, W]`) while retaining `target_index_map` for
index-aware losses.

### Original-coordinate scoring

`justdata.vision.host.geometry.restore_dense_scores(scores, record, *, from_model_input=False)` and
`restore_dense_predictions(logits, record, *, from_model_input=False)` run on the main host process using OpenCV
`cv2.INTER_LINEAR` (`half_pixel_centers=True`, matching v1.7 TF eager bilinear within `atol <= 1e-4`): by default
(`from_model_input=False`), they first bilinearly resize `scores` to `model_input_size` (skipped when
`from_model_input=True`, which requires `scores` already at `model_input_size`), slice off `post_padding` to
`resized_size`, and bilinearly resize to `original_size`. Only deterministic evaluation records have an inverse: both
raise `ValueError` for training records, flipped views, pre-padded views, or any `crop_box` other than
`[0, 0, *resized_size]`. Transfer compact patch-grid logits D2H (up to `256×` smaller than canvas resolution at
`patch_size=16`) to avoid XLA recompilations. When static-shape device canvas upsampling is desired inside JIT, call
`justdata.vision.device.geometry.upsample_logits_to_canvas(logits, canvas_size)`.

______________________________________________________________________

## 13. Panoptic segmentation

Configure panoptic pipelines with
`VisionPanopticSpec(geometry=PanopticGeometryConfig(...), class_values=..., thing_class_values=..., void_value=0, max_segments=128, max_targets=None, overflow_policy="error", eval_canvas=None, ...)`.
Source samples provide `image`, `panoptic_mask` (`int64` HW; `decode_panoptic_rgb` computes `R + 256*G + 65536*B` in
`int64`), and `segments`: a mapping of equal-length arrays `segment_ids` (`int64`), `category_ids` (`int32`), `is_crowd`
(`bool`), and `valid_mask` (`bool`); other dtypes raise `ValueError`. Batched `segments` keep only segments visible in
the view, padded to `max_segments`, and add recomputed `area` (`int32 [B, S]`) and `bbox` (`int32 [B, S, 4]`).

- Host workers run `justdata.vision.host.panoptic_targets.panoptic_map_to_targets` (sorting stuff in `class_values`
  order then things by category and segment ID, excluding crowds/void, enforcing `overflow_policy` in
  `("error", "exclude_supervision", "merge_by_category")`, and tracking `num_overflow_things`) and ship compact
  `int16[H, W]` `target_index_map` (contiguously packed `0..count-1`, `-1` for void) over IPC/PCIe — cutting mask
  transport volume by `(T / 2)×` (32×–64× for `max_targets=64..128`).
- `ExpandTargetIndexMapOp` expands `target_index_map` to `targets["masks"]` (`bool [B, max_targets, H, W]`) at the end
  of `DeviceStage`.
- Direct host helpers `sample_panoptic_geometry`, `replay_panoptic_geometry`, `panoptic_map_to_targets`, and
  `panoptic_map_to_semantic` live in `justdata.vision.host.geometry` and `justdata.vision.host.panoptic_targets`.

______________________________________________________________________

## 14. Loading local LaRS archives

[`examples/vision/lars_local_inventory.py`](../examples/vision/lars_local_inventory.py) admits one LaRS v1.0.0 split
into an Arrow IPC v2 snapshot (`justdata.inventory.v2`), writes `metadata.jsonl`, `source.json`, and
`executed_config.json`, and inspects the first `PipelineBundle` batch:

```bash
uv run python examples/vision/lars_local_inventory.py \
  --images-archive ~/Downloads/lars_v1.0.0_images.zip \
  --annotations-archive ~/Downloads/lars_v1.0.0_annotations.zip \
  --split val --limit 4 --labels semantic --preset segmentation_a2 \
  --output-dir /tmp/lars-val-semantic

uv run python examples/vision/lars_local_inventory.py \
  --images-archive ~/Downloads/lars_v1.0.0_images.zip \
  --annotations-archive ~/Downloads/lars_v1.0.0_annotations.zip \
  --split val --limit 4 --labels panoptic --preset segmentation_a2 \
  --output-dir /tmp/lars-val-panoptic
```

Inspect admitted records directly (remember `AdmittedInventory` implements `RecordSource`):

```python
from pathlib import Path
import justdata

semantic = justdata.open_inventory(Path("/tmp/lars-val-semantic") / "snapshot")
panoptic = justdata.open_inventory(Path("/tmp/lars-val-panoptic") / "snapshot")
with semantic, panoptic:
    semantic_row = semantic[0]
    panoptic_row = panoptic[0]
    print(semantic_row["image"].shape, semantic_row["mask"].shape)
    print(panoptic_row["image"].shape, panoptic_row["panoptic_mask"].shape)
    print(panoptic_row["segments"]["segment_ids"])
```

Compare A1/A2/A3 semantic and panoptic views with
[`examples/vision/lars_segmentation_presets_plot.py`](../examples/vision/lars_segmentation_presets_plot.py):

```bash
uv run python examples/vision/lars_local_inventory.py \
  --images-archive ~/Downloads/lars_v1.0.0_images.zip \
  --annotations-archive ~/Downloads/lars_v1.0.0_annotations.zip \
  --split train --limit 5 --sample-seed 2025 --labels semantic \
  --output-dir /tmp/lars-five-semantic

uv run python examples/vision/lars_local_inventory.py \
  --images-archive ~/Downloads/lars_v1.0.0_images.zip \
  --annotations-archive ~/Downloads/lars_v1.0.0_annotations.zip \
  --split train --limit 5 --sample-seed 2025 --labels panoptic \
  --output-dir /tmp/lars-five-panoptic

uv run --with matplotlib python examples/vision/lars_segmentation_presets_plot.py \
  --semantic-inventory /tmp/lars-five-semantic \
  --panoptic-inventory /tmp/lars-five-panoptic \
  --output /tmp/lars-five-presets.png
```

![Five seeded random LaRS samples with A1, A2, and A3 RGB views and their semantic and panoptic labels](assets/lars-five-segmentation-presets.png)

______________________________________________________________________

## 15. Generic segmentation augmentation presets

The three recorded-geometry presets share a 512 × 512 training crop, horizontal flip probability 0.5, antialiased
bilinear RGB resize, exact nearest-neighbor categorical resize, patch size 16, 1,024-pixel longer-side eval cap, and
ImageNet normalization:

| Preset            | Strength | Fit-scale factor      | Masked RGB distortion (`PhotometricDistortionConfig`)                  |
| :---------------- | :------- | :-------------------- | :--------------------------------------------------------------------- |
| `segmentation_a3` | Low      | Uniform `[0.8, 1.25]` | None                                                                   |
| `segmentation_a2` | Medium   | Uniform `[0.5, 2.0]`  | Enabled (`p=0.5`, brightness `32/255`, contrast/sat `0.5`, hue `0.05`) |
| `segmentation_a1` | High     | Uniform `[0.1, 2.0]`  | Enabled (`p=0.5`, brightness `32/255`, contrast/sat `0.5`, hue `0.05`) |

[`plot_segmentation.py`](../examples/vision/plot_segmentation.py) shows paired training views under each preset, with
semantic labels and the panoptic segments of a `VisionPanopticSpec` built from `segmentation_a3` (unlabelled pixels
outside the original image are black):

![Paired image and label views of one harbour scene under segmentation_a3, a2, a1, and a panoptic spec](assets/vision-segmentation.jpg)

Specialize a preset for semantic or panoptic tasks with `.replace(...)`:

```python
import justdata.vision
from justdata.vision import (
    PanopticGeometryConfig,
    VisionPanopticSpec,
    VisionSegmentationSpec,
)

base = VisionSegmentationSpec.from_preset("segmentation_a2")
assert base.geometry is not None

semantic_spec = base.replace(
    geometry=base.geometry.replace(class_values=(0, 1, 2), ignore_value=255),
)

panoptic_spec = VisionPanopticSpec(
    geometry=PanopticGeometryConfig(
        train_crop_size=base.geometry.train_crop_size,
        train_resize_range=base.geometry.train_resize_range,
        train_scale_range=base.geometry.train_scale_range,
        horizontal_flip_probability=base.geometry.horizontal_flip_probability,
        eval_long_side=base.geometry.eval_long_side,
        patch_size=base.geometry.patch_size,
    ),
    class_values=(1, 3, 5, 11),
    thing_class_values=(11,),
    void_value=0,
    max_segments=64,
    photometric=base.photometric,
)
```

______________________________________________________________________

## 16. Compositing annotated instances

`justdata.vision.host.compositing.composite_instances` (version `2.1.0`, pure NumPy + Pillow with deterministic `PCG64`
seeds) pastes annotated object crops — or depth-matched null background pastes (`class_id=None`) — into a frame and
updates dense class and instance maps offline:

```python
from justdata.vision.host.colorspace import estimate_illuminant
from justdata.vision.host.compositing import (
    BlendingRule,
    Instance,
    PlacementRule,
    composite_instances,
)
from justdata.vision.host.horizon import Horizon

boat = Instance(
    image=crop_rgb_uint8,  # [h, w, 3] uint8; bottom row is the waterline
    alpha=crop_mask,  # [h, w] bool or float in [0, 1]
    class_id=3,  # None makes a null paste
    source_id="frame_0412/instance_7",
    anchor_row_fraction=0.71,
    source_horizon_offset_px=88.0,
    has_context=True,
    source_illuminant=tuple(
        float(v) for v in estimate_illuminant(source_frame_uint8 / 255.0)
    ),
)
result = composite_instances(
    frame_uint8,
    class_map,
    [boat],
    allowed=water_map,
    placement=PlacementRule(
        scale="horizon", max_scale=2.0, min_visible_pixels=64, border_margin_px=8
    ),
    blending=BlendingRule(mix=(("hard", 1.0), ("soft_edge", 1.0), ("harmonized", 2.0))),
    seed=(frame_index, 3),
    horizon=Horizon(612.0, 640.0),
    instance_map=instance_ids,
    valid=None,
)
```

- **Placement & horizon scaling:** Anchors sit at the crop bottom center (`keep_row` or `horizon` scale bounded to
  `[min_scale, max_scale]`). Rejection reasons (`no_allowed_anchor`, `scale_out_of_range`, `outside_margin`,
  `outside_allowed`, `overlap`, `too_small`, `no_null_source`, `null_source_outside_allowed`,
  `null_source_outside_valid`) are recorded per attempt in `result.records` (`PasteRecord`).
- **Blending (`hard`, `soft_edge`, `harmonized`):** Every mode composites with an explicit alpha (`edge_sigma_px=1.0` at
  reference width 1024; `harmonized` applies per-channel linear-light von Kries gains derived from Grey-Edge
  `estimate_illuminant` raised to `harmonization_strength`). Labels are written wherever final rendered alpha `>= 0.5`
  and `valid` holds.
- **Depth-matched null pastes (`class_id=None`):** Sample non-overlapping background windows within
  `null_source_max_shift` paste heights (default `0.5`) of the destination depth, enforcing alpha-weighted
  `max_outside_allowed_share` and strict `valid` coverage.
- **Standalone Poisson cloning:** `justdata.vision.host.poisson.seamless_clone` implements pure-NumPy `np.float64` FFT
  DST-I cloning matching OpenCV's `seamlessClone(NORMAL_CLONE)` (verified by `tests/test_golden_poisson.py`).
