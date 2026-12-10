# Popular Datasets

Recipes for loading well-known datasets with xylax. Each one gives the extras to install, where the data comes from, the
source call, and the preset to start from. Two runnable catalogs implement the vision and acoustic recipes below; SHIFT,
the [local benchmark releases](#local-benchmark-releases), and the
[text and multimodal benchmarks](#text-and-multimodal-benchmarks) have their own examples
([`shift_multitask.py`](../examples/vision/shift_multitask.py),
[`benchmark_datasets.py`](../examples/vision/benchmark_datasets.py),
[`uk_lex_and_text_classification.py`](../examples/text/uk_lex_and_text_classification.py),
[`vision_text_benchmarks.py`](../examples/multimodal/vision_text_benchmarks.py)):

```bash
python examples/vision/popular_datasets.py --list
python examples/vision/popular_datasets.py --dataset cifar10 --split test
python examples/acoustic/popular_datasets.py --list
python examples/acoustic/popular_datasets.py --dataset esc50 --split 5
```

Hub datasets download on first use into `<data_dir>/hf` (default `~/.cache/xylax/hf`); pass `--data-dir` to put them
elsewhere. Every Hub repository named here stores parquet files and loads with `datasets>=4`. Repositories that ship
only a dataset loading script, such as `google/speech_commands` and `frgfm/imagenette`, no longer load with
`datasets>=4`; use the copies or original archives listed below instead.

How the sources work is in [sources.md](sources.md), and presets are in [presets.md](presets.md).

## Image classification

| Dataset         | Source                                                                              | Preset, classes          | Download             |
| :-------------- | :---------------------------------------------------------------------------------- | :----------------------- | :------------------- |
| CIFAR-10        | `from_hf("uoft-cs/cifar10", split=..., columns={"image": "img"})`                   | `cifar10`, 10            | Hub, 144 MB          |
| CIFAR-100       | `from_hf("uoft-cs/cifar100", ..., columns={"image": "img", "label": "fine_label"})` | `cifar100`, 100          | Hub, 142 MB          |
| MNIST           | `"hf:ylecun/mnist"`                                                                 | `grayscale_28`, 10       | Hub, 18 MB           |
| Fashion-MNIST   | `"hf:zalando-datasets/fashion_mnist"`                                               | `grayscale_28`, 10       | Hub, 36 MB           |
| Tiny-ImageNet   | `"hf:zh-plus/tiny-imagenet"` (splits `train`, `valid`)                              | `_default` at 64 px, 200 | Hub, 161 MB          |
| Oxford-IIIT Pet | `from_hf("timm/oxford-iiit-pet", split=...)`                                        | `transfer_224`, 37       | Hub, 790 MB          |
| Food-101        | `"hf:ethz/food101"` (splits `train`, `validation`)                                  | `transfer_224`, 101      | Hub, 5.1 GB          |
| Imagenette      | `from_folder("imagenette2-320", split="train" or "val")`                            | `transfer_224`, 10       | fast.ai tarball      |
| ImageNet-1k     | `from_folder("<root>", split="train" or "val")`                                     | `imagenet`, 1000         | manual (ILSVRC-2012) |
| ImageNet-16     | `"zenodo:8027520?file=imagenet16.zip"` (splits `train`, `val`)                      | `transfer_224`, 16       | Zenodo, automatic    |
| Camelyon17      | `"wilds:camelyon17?download=true"`                                                  | `wilds:camelyon17`, 2    | WILDS, ~10 GB        |
| FMoW            | `"wilds:fmow?download=true"`                                                        | `wilds:fmow`, 62         | WILDS, ~50 GB        |
| iWildCam        | `"wilds:iwildcam?download=true"`                                                    | `wilds:iwildcam`, 182    | WILDS, ~11 GB        |
| RxRx1           | `"wilds:rxrx1?download=true"`                                                       | `wilds:rxrx1`, 1139      | WILDS, ~7 GB         |

Set `num_classes` when mixing or smoothing labels for a new dataset. Plain transfer with sparse labels needs no class
count. MNIST and Fashion-MNIST use `grayscale_28`: the host decoder replicates grayscale into RGB, preserving 28 px
resolution without flips.

### Hugging Face Hub datasets

Install `xylax[vision,hf]`. A `hf:` URI passes the Hub columns through unchanged, so it works when the repository
already has an `image` column and an integer `label` column. Use `from_hf` to rename columns or to keep extra metadata:

```python
import xylax
import xylax.vision  # noqa: F401
from xylax.core import LoaderOptions
from xylax.sources import from_hf
from xylax.vision import VisionClassificationSpec

options = LoaderOptions(global_batch_size=128, mode="train", seed=0)

cifar100 = xylax.load(
    from_hf(
        "uoft-cs/cifar100",
        split="train",
        columns={"image": "img", "label": "fine_label"},
        metadata_columns=["coarse_label"],
    ),
    VisionClassificationSpec.from_preset("cifar100").replace(num_classes=100),
    loader_options=options,
)
tiny_imagenet = xylax.load(
    "hf:zh-plus/tiny-imagenet",
    VisionClassificationSpec.from_preset("_default").replace(
        num_classes=200, image_size=64
    ),
    split="train",
    loader_options=options,
)
```

### Imagenette and ImageNet class folders

Imagenette is a 10-class ImageNet subset published by fast.ai as a tarball of `train/` and `val/` class folders:

```bash
curl -LO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar -xzf imagenette2-320.tgz
```

ImageNet-1k (ILSVRC-2012) has no public download. Request it from [image-net.org](https://image-net.org), then lay the
validation images out like the training ones, `<root>/val/<wnid>/*.JPEG`. Both trees load with `from_folder`, which
reads class indices from the sorted folder names and keeps `train` and `val` aligned
([`imagenet_class_folder.py`](../examples/vision/imagenet_class_folder.py)):

```python
import xylax
import xylax.vision  # noqa: F401
from xylax.core import LoaderOptions
from xylax.sources import from_folder
from xylax.vision import VisionClassificationSpec

bundle = xylax.load(
    from_folder("imagenette2-320", split="train"),
    VisionClassificationSpec.from_preset("transfer_224").replace(num_classes=10),
    loader_options=LoaderOptions(global_batch_size=64, mode="train", seed=0),
)
```

### Zenodo and WILDS catalogs

`import xylax.vision` registers the `zenodo:` and `wilds:` URIs. `zenodo:<record>?file=<archive>` downloads and checks
an archive from a Zenodo record, extracts it under `<data_dir>/zenodo`, and reads its class folders
([`imagenet16_zenodo.py`](../examples/vision/imagenet16_zenodo.py)). `wilds:` needs the `[wilds]` extra; its options
(`download`, `split_scheme`, `source_metadata`, ...) are in [vision.md §5](vision.md#5-wilds-source-loading), and
[`wilds_fmow.py`](../examples/vision/wilds_fmow.py) pairs FMoW with a local cache.

## Segmentation

[SHIFT](#driving-scenes-shift) is the only segmentation dataset xylax downloads. Several releases you download yourself
have a ready-made builder; see [local benchmark releases](#local-benchmark-releases). For any other dataset, build a
source with image and mask path columns, from a manifest or from Python lists:

```python
from xylax.sources import from_columns

source = from_columns(
    {"image": ["images/0001.jpg"], "mask": ["masks/0001.png"]},
    path_columns=("image", "mask"),
    base_dir="/data/my-segmentation",
)
```

Masks are 8- or 16-bit grayscale PNGs of class values; panoptic datasets use COCO RGB `panoptic_mask` PNGs plus a
`segments` table. The `segmentation_a1`/`a2`/`a3` presets are `VisionDenseSpec` recipes without labels: add the
dataset's label contract with `.replace(semantic=SemanticTargetConfig(class_values=...))` (or
`panoptic=PanopticTargetConfig(...)`). [vision.md §12–15](vision.md#12-replayable-dense-targets) covers the presets, and
[`lars_local_inventory.py`](../examples/vision/lars_local_inventory.py) admits the LaRS maritime dataset from its local
archives.

## Driving scenes (SHIFT)

| Dataset          | Source                                                   | Preset                                 | Download                     |
| :--------------- | :------------------------------------------------------- | :------------------------------------- | :--------------------------- |
| SHIFT (discrete) | `"shift:<view>?annotations=..."` (splits `train`, `val`) | `shift_detection` or `shift_multitask` | Hub, 17.7 GB for `val/front` |

[SHIFT](https://huggingface.co/datasets/RhizomeResearch/SHIFT) is a synthetic driving dataset with semantic masks,
depth, optical flow, 2D and 3D boxes, instance masks, and camera poses for six camera views (`front`, `left_stereo`,
`left_45`, `left_90`, `right_45`, `right_90`). `import xylax.vision` registers the `shift:` URI and lists each view as
`shift:<view>` in `DATASET_REGISTRY`. Install `xylax[vision]`, or `xylax[vision,hf]` to download with `download=true`.

The data root is `<data_dir>/shift` (default `~/.cache/xylax/shift`), laid out like the Hub repository, so
`discrete/images/<split>/<view>/` holds `det_2d.json`, `img.zip`, and one file per annotation. An existing directory in
that layout, such as one prepared for the official devkit, works as is. Missing files raise one `FileNotFoundError`
listing them (with their Hub sizes when the Hub answers within 5 s) and the `hf download` command that fetches them.
With `download=true`, xylax fetches exactly those files through `huggingface_hub`, after checking free disk space,
verifies each against the SHA-256 the Hub declares, and moves it into place only when it matches. `val/front` with every
annotation is 17.7 GB, of which `depth.zip` is 12.2 GB and `img.zip` 2.2 GB.

| URI option    | Default | Behavior                                                                                                        |
| :------------ | :------ | :-------------------------------------------------------------------------------------------------------------- |
| `annotations` | none    | Comma-separated subset of `semseg`, `depth`, `flow`, `det_3d`, `det_insseg_2d`; unknown or repeated names fail. |
| `download`    | `false` | Download missing files into the root (`true`/`1`/`yes`/`y` or `false`/`0`/`no`/`n`).                            |
| `revision`    | `main`  | Hub revision to download from.                                                                                  |

Each URI names one view; several URIs (`["shift:front", "shift:left_45"]`) concatenate views. In Python,
`xylax.vision.host.sources.load_shift_splits(view, splits, annotations=..., images=True, root=..., download=..., revision=...)`
returns the same `ShiftRecordSource`s and also takes `index_dir=`. With `images=False` it never reads or downloads
`img.zip` (2.2 GB for `val/front`, 13.5 GB for `train/front`): records keep labels, camera, and metadata without
`image`, which suits frame indexing, metadata filtering, and label statistics (`val/front` labels alone are 51 MB), and
image specs such as `VisionDenseSpec` reject the source.

xylax never extracts the archives. The first load indexes each file into Arrow IPC files under `<root>/.xylax/index/v1/`
(or `index_dir`), rebuilt when a file's size or modification time changes; records then read each ZIP member with one
positional read, checked against its ZIP header and CRC-32. Records follow `det_2d.json`: 50 labeled frames per
sequence. Frame 500 of each sequence has archive members but no labels, so it is skipped, and `describe_source()`
reports how many members were left out.

| Key                        | Needs           | Contents                                                                                                             |
| :------------------------- | :-------------- | :------------------------------------------------------------------------------------------------------------------- |
| `image`                    | `images=True`   | JPEG bytes, 1280×800.                                                                                                |
| `instances.boxes`          | always          | `float32[N, 4]` half-open `xyxy` pixels.                                                                             |
| `instances.class_ids`      | always          | `int32` index into `SHIFT_INSTANCE_CLASS_NAMES` (pedestrian, car, truck, bus, motorcycle, bicycle).                  |
| `instances.track_ids`      | always          | `int64` object ID, unique within a sequence; `(metadata.video_index, track_id)` is unique within one split and view. |
| `camera.intrinsics`        | always          | `float32[3, 3]`.                                                                                                     |
| `camera.extrinsics`        | always          | `float32[4, 4]` camera-to-world in a right-handed world (x forward, y left, z up, meters).                           |
| `mask`                     | `semseg`        | `uint8[H, W]` class IDs 0–22 (`SHIFT_SEMANTIC_CLASS_NAMES`).                                                         |
| `depth`                    | `depth`         | `float32[H, W]` meters (sky is 1000).                                                                                |
| `flow`                     | `flow`          | `float32[H, W, 2]` displacement `d` in pixels from the previous 100 ms frame: `frame(p) ≈ previous(p - d)`.          |
| `instances.boxes_3d`       | `det_3d`        | `float32[N, 10]`: center xyz in the camera frame, size `(l, h, w)`, box-to-camera quaternion `(w, x, y, z)`.         |
| `instances.mask_index_map` | `det_insseg_2d` | `int16[H, W]`: `-1`, or the row of the instance owning the pixel.                                                    |

The camera frame is x right, y down, z forward. SHIFT's simulator world is left-handed, so xylax mirrors its y axis to
emit a proper rigid transform.

Metadata holds `example_id` (`<view>/<video>/<frame:08d>`), `view`, `video`, `video_index`, `frame_index`, and the
frame's domain attributes: `weather_coarse`, `timeofday_coarse`, `weather_fine`, `timeofday_fine`, `town`, and simulator
parameters such as `cloudiness`, `fog_density`, and `sun_altitude_angle` (attributes whose values all parse as numbers
become `float64`). They are Arrow columns, so a pre-filter selects domains without reading images. Each annotation feeds
one `VisionDenseSpec` target family:

```python
import xylax
import xylax.vision  # noqa: F401
from xylax.core import LoaderOptions
from xylax.core.filters import filter_by_metadata
from xylax.vision import VisionDenseSpec

spec = VisionDenseSpec.from_preset("shift_multitask")
clear_days = xylax.load(
    "shift:front?annotations=semseg,depth,flow,det_3d,det_insseg_2d&download=true",
    spec,
    split="train",
    data_dir="/data/xylax",
    pre_filter=filter_by_metadata(weather_coarse="clear", timeofday_coarse="daytime"),
    loader_options=LoaderOptions(global_batch_size=8, mode="train", seed=0),
)
```

[`shift_multitask.py`](../examples/vision/shift_multitask.py) shows how to select a subset of annotations and maps boxes
back to original pixels.

## Local benchmark releases

These datasets sit behind a registration form or ship as large archives, so xylax reads the release you extracted
instead of downloading it. Each `from_<dataset>(root, *, split, ...)` builder in `xylax.vision.datasets` returns a
random-access source for `xylax.load(source, spec, ...)`. It indexes paths and labels up front and reads pixels only
when a record is loaded. Install `xylax[vision]`.

In the evaluation snippets, `model` stands for your own network; a comment gives the output shape the snippet expects.
[`benchmark_datasets.py`](../examples/vision/benchmark_datasets.py) loads one batch from any release in this section:

```bash
python examples/vision/benchmark_datasets.py muses /data/muses --task panoptic --uncertainty --split val
```

### Cityscapes, ADE20K, KITTI Road and COCO panoptic

Use the local source builders with the matching dense presets from [the catalog](presets.md#dense-vision). For example,
with the original Cityscapes fine labels:

```python
import xylax
from xylax.core import LoaderOptions
from xylax.vision import VisionDenseSpec
from xylax.vision.datasets import from_cityscapes

bundle = xylax.load(
    from_cityscapes("/data/cityscapes", split="train"),
    VisionDenseSpec.from_preset("cityscapes_semantic"),
    loader_options=LoaderOptions(global_batch_size=4, mode="train"),
)
```

### Real-IAD

[Real-IAD](https://realiad4ad.github.io/Real-IAD/) photographs each industrial part from five cameras. In the standard
manifests, training images are all normal and test images mix normal and defective parts with pixel masks.

```text
/data/Real-IAD/
├── realiad_jsons/audiojack.json    # official train/test split, one file per category
└── realiad_1024/audiojack/         # or realiad_256, realiad_512, realiad_raw
    ├── OK/S0001/audiojack_0001_OK_C1_<time>.jpg
    └── NG/HS/S1013/audiojack_1013_NG_HS_C2_<time>.jpg and .png (defect mask)
```

```python
import xylax
from xylax.core import LoaderOptions
from xylax.vision import VisionDenseSpec
from xylax.vision.datasets import from_real_iad

spec = VisionDenseSpec.from_preset("real_iad_anomaly")
train = from_real_iad("/data/Real-IAD", category="audiojack", split="train")
test = from_real_iad("/data/Real-IAD", category="audiojack", split="test")

bundle = xylax.load(
    train, spec, loader_options=LoaderOptions(global_batch_size=8, mode="train")
)
with bundle.iter_ready() as batches:
    for batch in batches:
        image = batch["image"]  # float32[8, 3, 1024, 1024]
        defect = batch["semantic"]["target_index_map"]  # int16[8, 1024, 1024]
        anomalous = batch["metadata"]["label"]  # int32[8], 1 for a defective image
```

- **Targets:** `target_index_map` is `1` on defect pixels, `0` on normal pixels, and `-1` on padding. A normal image has
  an all-zero map, so it still supervises the background.
- **Geometry:** the whole image fits a 1024 px canvas at the same scale in training and evaluation. Training only flips
  horizontally; it never crops, so a defect at the border stays in view. Pass `resolution="256"`, `"512"` or `"raw"` to
  read another archive; it is resized to the same canvas.
- **Views of one part:** `batch["metadata"]["camera_id"]` is the camera (1–5). `source.get_record_metadata(index)` adds
  `object_id` and `anomaly_class`; group the five views by `object_id` for sample-level scores.

Score each test image at the resolution of the archive you loaded:

```python
import numpy as np
from xylax.vision.host import restore_dense_scores

bundle = xylax.load(
    test,
    spec,
    loader_options=LoaderOptions(
        global_batch_size=8, mode="eval", drop_remainder=False
    ),
)
with bundle.iter_ready() as batches:
    for batch in batches:
        scores = np.asarray(model(batch["image"]))  # float[B, 1024, 1024] anomaly map
        for row in np.flatnonzero(batch["padding_mask"]):  # skip padded rows
            index = int(batch["global_record_index"][row])
            geometry = {key: value[row] for key, value in batch["geometry"].items()}
            score = restore_dense_scores(
                scores[row][..., None], geometry, from_model_input=True
            )[..., 0]
            truth = spec.semantic.decode_mask(test[index], image_hw=score.shape)
            view = test.get_record_metadata(index)  # label, object_id, camera_id
```

`truth` is the untouched ground truth (`uint8`, 1 on defects), so pixel metrics are computed without resizing a mask.

### PolypGen

[PolypGen 2021 v3](https://www.synapse.org/Synapse:syn45200214) collects colonoscopy stills and video sequences from six
centers, with binary polyp masks ([dataset paper](https://doi.org/10.1038/s41597-023-01981-y)).

```text
/data/PolypGen2021_MultiCenterData_v3/
├── data_C1/ ... data_C6/           # stills: images_C1/*.jpg, masks_C1/*_mask.jpg
└── sequenceData/
    ├── positive/seq1/ ... seq23/   # images_seq1/*.jpg, masks_seq1/*_mask.jpg
    └── negativeOnly/seq1_neg/ ... seq23_neg/   # polyp-free frames, no masks
```

```python
import xylax
from xylax.core import LoaderOptions
from xylax.vision import VisionDenseSpec
from xylax.vision.datasets import from_polypgen

spec = VisionDenseSpec.from_preset("polypgen_semantic")
train = from_polypgen("/data/PolypGen2021_MultiCenterData_v3", split="train")
test = from_polypgen("/data/PolypGen2021_MultiCenterData_v3", split="test")

bundle = xylax.load(
    train, spec, loader_options=LoaderOptions(global_batch_size=16, mode="train")
)
with bundle.iter_ready() as batches:
    for batch in batches:
        image = batch["image"]  # float32[16, 3, 512, 512]
        polyp = batch["semantic"]["target_index_map"]  # int16[16, 512, 512]
```

- **Split:** the release has no official split, so xylax holds out a center. `train` is the C1–C5 stills, positive
  sequences 1–15 and negative sequences 1–13; `test` is the C6 stills, positive sequences 16–23 and negative sequences
  14–23. A sequence never straddles the two splits.
- **Targets:** `target_index_map` is `1` on polyp pixels, `0` on background, and `-1` on padding. The masks are JPEGs,
  so xylax thresholds them at 128 before resizing. Negative-only frames get an all-background mask; a positive frame
  without its mask file raises `FileNotFoundError`.
- **Geometry:** the long side is resized to 512 px in both modes and the frame is padded to 512×512. Training only flips
  horizontally.
- **Complete extraction:** the builder indexes the folders it finds, so a partial extraction gives a smaller split
  without an error. The release has 8,037 frames; compare that with `len(train) + len(test)`.

Compare predictions with the original masks, per center or sequence:

```python
import numpy as np
from xylax.vision.host import restore_dense_scores

bundle = xylax.load(
    test,
    spec,
    loader_options=LoaderOptions(
        global_batch_size=16, mode="eval", drop_remainder=False
    ),
)
with bundle.iter_ready() as batches:
    for batch in batches:
        probabilities = np.asarray(model(batch["image"]))  # float[B, 512, 512]
        for row in np.flatnonzero(batch["padding_mask"]):  # skip padded rows
            index = int(batch["global_record_index"][row])
            geometry = {key: value[row] for key, value in batch["geometry"].items()}
            probability = restore_dense_scores(
                probabilities[row][..., None], geometry, from_model_input=True
            )[..., 0]
            prediction = probability >= 0.5  # threshold after restoring
            truth = spec.semantic.decode_mask(test[index], image_hw=prediction.shape)
            group = test.get_record_metadata(index)["group"]  # "C6", "seq16", ...
```

### ACDC

[ACDC](https://acdc.vision.ee.ethz.ch/) has 4,006 driving images in fog, night, rain and snow with Cityscapes classes:
1,600 for training, 406 for validation and 2,000 unlabeled test images. Extract `rgb_anon_trainvaltest.zip` and
`gt_trainval.zip` into one folder.

```text
/data/ACDC/
├── rgb_anon/fog/train/GOPR0475/<frame>_rgb_anon.png
└── gt/fog/train/GOPR0475/
    ├── <frame>_gt_labelTrainIds.png   # classes 0–18, void 255
    └── <frame>_gt_invIds.png          # 1 where the image is too degraded to read
```

```python
import xylax
from xylax.core import LoaderOptions
from xylax.vision import VisionDenseSpec
from xylax.vision.datasets import from_acdc

spec = VisionDenseSpec.from_preset("acdc_semantic")
train = from_acdc("/data/ACDC", split="train")  # all four conditions
val = from_acdc("/data/ACDC", split="val", weather="night")  # one condition

bundle = xylax.load(
    train, spec, loader_options=LoaderOptions(global_batch_size=4, mode="train")
)
with bundle.iter_ready() as batches:
    for batch in batches:
        image = batch["image"]  # float32[4, 3, 768, 768]
        classes = batch["semantic"]["target_index_map"]  # int16[4, 768, 768]
        degraded = batch["uncertainty"]["map"] == 1  # bool[4, 768, 768]
```

- **Targets:** `target_index_map` holds train IDs 0–18, and `-1` on void pixels and padding.
- **Invalid regions:** `uncertainty.map` is `1` where the adverse image is unreadable. Those pixels keep their semantic
  label, which the annotators took from the clear-weather reference, so they are not ignored. Use the map to weight the
  loss or to report accuracy on degraded regions separately.
- **Geometry:** training resizes the shorter side to 512–2048 px, takes a 768 px crop and flips. Evaluation keeps the
  full 1080×1920 frame, padded to 1088×1920.
- **Metadata:** `source.get_record_metadata(index)` gives `weather`, `sequence` and `path_to_reference_frame`. The
  reference is another drive past the same place, so it is not aligned pixel for pixel.
- **Complete extraction:** the builder indexes the frames it finds; check `len(source)` against the counts above.

Predict at the original resolution. The same loop serves the test split, which only needs `rgb_anon/`:

```python
import numpy as np
from xylax.vision.host import restore_dense_predictions

bundle = xylax.load(
    val,  # or from_acdc("/data/ACDC", split="test")
    spec,
    loader_options=LoaderOptions(
        global_batch_size=4, mode="eval", drop_remainder=False
    ),
)
with bundle.iter_ready() as batches:
    for batch in batches:
        logits = np.asarray(model(batch["image"]))  # float[B, 1088, 1920, 19]
        for row in np.flatnonzero(batch["padding_mask"]):  # skip padded rows
            index = int(batch["global_record_index"][row])
            geometry = {key: value[row] for key, value in batch["geometry"].items()}
            train_ids = restore_dense_predictions(
                logits[row], geometry, from_model_input=True
            )  # int32[1080, 1920], resized before the argmax
            if batch["semantic"]["supervision_valid"][row]:  # False on test frames
                truth = spec.semantic.decode_mask(val[index])  # uint8, void 255
```

`np.take(xylax.vision.annotations.CITYSCAPES_LABEL_IDS, train_ids)` converts the prediction to Cityscapes label IDs for
tools that expect them.

### MUSES

[MUSES](https://muses.ethz.ch/) has 2,500 driving scenes in clear, fog, rain and snow, by day and night: 1,500 for
training, 250 for validation and 750 unlabeled test scenes. Each scene has panoptic labels and a map of how certain the
annotators were. xylax reads the frame-camera task. Extract `frame_camera_trainvaltest.zip` and the annotation packages
you need into one folder:

```text
/data/muses/
├── meta.json                       # split, weather and sensor paths of every scene
├── frame_camera/train/fog/night/<scene>_frame_camera.png
├── gt_semantic/                    # task="semantic": gt_semantic_trainval.zip
├── gt_panoptic/                    # task="panoptic": gt_panoptic_trainval.zip
└── gt_uncertainty/                 # uncertainty=True: gt_uncertainty_trainval.zip
```

```python
import xylax
from xylax.core import LoaderOptions
from xylax.core.filters import filter_by_metadata
from xylax.vision import VisionDenseSpec
from xylax.vision.datasets import from_muses

spec = VisionDenseSpec.from_preset("muses_panoptic")
train = from_muses("/data/muses", split="train", task="panoptic", uncertainty=True)
val = from_muses("/data/muses", split="val", task="panoptic", uncertainty=True)

bundle = xylax.load(
    train,
    spec,
    pre_filter=filter_by_metadata(weather="fog"),  # optional: one condition
    loader_options=LoaderOptions(global_batch_size=4, mode="train"),
)
with bundle.iter_ready() as batches:
    for batch in batches:
        image = batch["image"]  # float32[4, 3, 768, 768]
        segment_ids = batch["panoptic"]["mask"]  # int32[4, 768, 768]
        segments = batch["panoptic"]["segments"]  # category_ids, is_crowd, ...
        certainty = batch["uncertainty"]["map"]  # uint8[4, 768, 768]
```

- **Tasks:** the panoptic `segments` table uses Cityscapes **label IDs** (things are 24–33). For semantic segmentation,
  call `from_muses(root, split=...)` with the `muses_semantic` preset: its `semantic.target_index_map` holds **train
  IDs** 0–18, like ACDC.
- **Test split:** the test scenes are unlabeled. Load them with `from_muses(root, split="test", task="image")` and
  `muses_semantic`, or with `spec.replace(panoptic=None)` for panoptic inference. Only `frame_camera/` is needed.
- **Uncertainty:** `uncertainty.map` is `0` where the label is certain, `127` where the instance is uncertain and `255`
  where the class is uncertain. It follows the image through every resize, crop and flip. Without `uncertainty=True` the
  map is zero and `uncertainty.available` is `False`.
- **Geometry:** the same as ACDC: 768 px training crops, and full frames padded to 1088×1920 for evaluation.
- **Metadata:** `weather` and `time_of_day` work with `filter_by_metadata`. Each record also lists `path_to_lidar`,
  `path_to_radar`, `path_to_event_camera` and the other sensor files, relative to the release root; xylax does not read
  them.

Restore predicted segment IDs, and the targets they are scored against, to the original 1080×1920 frame:

```python
import numpy as np
from xylax.vision.host import restore_dense_ids

bundle = xylax.load(
    val,
    spec,
    loader_options=LoaderOptions(
        global_batch_size=4, mode="eval", drop_remainder=False
    ),
)
with bundle.iter_ready() as batches:
    for batch in batches:
        predicted = np.asarray(model(batch["image"]))  # int[B, 1088, 1920] segment IDs
        for row in np.flatnonzero(batch["padding_mask"]):  # skip padded rows
            geometry = {key: value[row] for key, value in batch["geometry"].items()}
            prediction = restore_dense_ids(
                predicted[row], geometry, from_model_input=True
            )
            truth = restore_dense_ids(
                batch["panoptic"]["mask"][row], geometry, from_model_input=True
            )
            certainty = restore_dense_ids(
                batch["uncertainty"]["map"][row], geometry, from_model_input=True
            )
```

`restore_dense_ids` uses nearest-neighbor sampling, so it never invents a segment ID or an uncertainty level. The three
restored maps are the inputs of the uncertainty-aware panoptic quality script in the
[MUSES SDK](https://github.com/timbroed/MUSES).

### Wild-Time FMoW

[Wild-Time](https://wild-time.github.io/) turns FMoW satellite images into a temporal benchmark: train on early years
and test on later ones. `from_wild_time_fmow` reads the extracted
[WILDS FMoW v1.1 release](https://huggingface.co/datasets/pangwei/wilds-fmow) and reproduces the
[Wild-Time preprocessing](https://github.com/huaxiuyao/Wild-Time/blob/23b0696dc82479a0689d678f44328153a19527e1/wildtime/data/fmow.py)
without importing WILDS or loading a pickle.

```text
/data/fmow_v1.1/
├── rgb_metadata.csv
└── images/rgb_img_<id>.png
```

```python
import xylax
from xylax.core import LoaderOptions
from xylax.vision import VisionClassificationSpec
from xylax.vision.datasets import from_wild_time_fmow

root = "/data/fmow_v1.1"
spec = VisionClassificationSpec.from_preset("wilds:fmow")

# Eval-Fix: train through 2015, tune on held-out images from those years,
# then score each later year separately.
train = from_wild_time_fmow(root, years=range(2002, 2016), split="train")
heldout = from_wild_time_fmow(root, years=range(2002, 2016), split="heldout")
test = {
    year: from_wild_time_fmow(root, years=[year], split="all") for year in (2016, 2017)
}

bundle = xylax.load(
    train, spec, loader_options=LoaderOptions(global_batch_size=64, mode="train")
)
with bundle.iter_ready() as batches:
    for batch in batches:
        image = batch["image"]  # float32[64, 3, 224, 224]
        label = batch["label"]  # 62 classes
        year = batch["metadata"]["year"]  # calendar year of each image
```

- **Partitions:** `train` and `heldout` are Wild-Time's disjoint partitions of each year, and `all` is their union
  (upstream modes 0, 1 and 2).
- **Preset, not source:** the `wilds:fmow` **preset** supplies 224 px RGB, ImageNet normalization and 62 sparse labels.
  The `wilds:fmow` **source URI** is the WILDS benchmark, whose splits differ. `wilds:fmow_strong` adds xylax training
  augmentation; the reference transform only normalizes.
- **Reporting:** report average and worst-year accuracy over the test years. For Eval-Stream, train through one year,
  evaluate the following years with `split="all"`, and only then move the cutoff forward.

## Audio

| Dataset           | Source                                                                      | Preset                               | Download    |
| :---------------- | :-------------------------------------------------------------------------- | :----------------------------------- | :---------- |
| Speech Commands   | `from_hf("pollen-robotics/speech-commands-v0.02", ..., class_to_index=...)` | `ast_speechcommands_16k_1s_fbank128` | Hub, 3.3 GB |
| ESC-50            | `from_hf("ashraq/esc50", ...)` filtered by `fold`, or the CSV manifest      | `ast_esc50_16k_5s_fbank128`          | Hub, 773 MB |
| UrbanSound8K      | `from_hf("danavery/urbansound8K", ...)` filtered by `fold`, or the CSV      | `urbansound8k_32k_4s_logmel128`      | Hub, 7 GB   |
| AudioSet          | JSONL manifest with integer label lists                                     | `audioset_32k_10s_logmel128`         | manual      |
| DCASE 2025 Task 1 | `from_dcase2025(root, split=...)`                                           | `dcase2025_task1_efficientat_32k_1s` | manual      |
| LibriSpeech dummy | `"hf:hf-internal-testing/librispeech_asr_dummy?config=clean"`               | `audio_default_16k_waveform`         | Hub, 9 MB   |

Install `xylax[acoustic,hf]` to read Hub sources. The dataset-specific audio presets carry their own class counts and
clip durations.

### Speech Commands

`google/speech_commands` needs a loading script, so use the parquet copy `pollen-robotics/speech-commands-v0.02` (CC BY
4.0, splits `train`, `validation`, `test`). Its `label` column holds the command word, which `class_to_index` maps to
the 35 classes of the AST preset:

```python
import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic import AudioPreset
from xylax.core import LoaderOptions
from xylax.sources import from_hf

from xylax.acoustic.presets import SPEECH_COMMANDS_35
from xylax.core.filters import filter_by_metadata

bundle = xylax.load(
    from_hf(
        "pollen-robotics/speech-commands-v0.02",
        split="train",
        class_to_index={word: index for index, word in enumerate(SPEECH_COMMANDS_35)},
        metadata_columns={"word": "label", "speaker_id": "speaker_id"},
    ),
    AudioPreset.from_preset("ast_speechcommands_16k_1s_fbank128"),
    pre_filter=filter_by_metadata(word_in=SPEECH_COMMANDS_35),
    loader_options=LoaderOptions(global_batch_size=128, mode="train", seed=0),
)
```

### ESC-50 and UrbanSound8K folds

Both datasets ship cross-validation folds instead of splits. On the Hub they are one `train` split with a `fold` column,
so keep `fold` as metadata and select folds with a pre-filter, which reads only the metadata column:

```python
import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic import AudioPreset
from xylax.core import LoaderOptions
from xylax.core.filters import filter_by_metadata
from xylax.sources import from_hf

esc50 = from_hf(
    "ashraq/esc50",
    split="train",
    columns={"label": "target"},
    metadata_columns=["fold", "category"],
)
eval_fold = xylax.load(
    esc50,
    AudioPreset.from_preset("ast_esc50_16k_5s_fbank128"),
    pre_filter=filter_by_metadata(fold=5),
    loader_options=LoaderOptions(global_batch_size=32, mode="eval"),
)
```

With the original archives, `fold` becomes the split column of the CSV manifest. ESC-50 lists file names relative to
`audio/` ([`esc50_and_speech_commands.py`](../examples/acoustic/esc50_and_speech_commands.py)):

```python
from xylax.sources import from_manifest

esc50_fold5 = from_manifest(
    "ESC-50-master/meta/esc50.csv",
    base_dir="ESC-50-master/audio",
    split_column="fold",
    split="5",
    columns={"path": "filename", "label": "target"},
    metadata_columns=["category"],
)
```

UrbanSound8K stores clips as `audio/fold<N>/<slice_file_name>`, a path built from two CSV columns; the
`urbansound8k_local` recipe in [`popular_datasets.py`](../examples/acoustic/popular_datasets.py) builds that column in
Python and passes it to `from_columns`.

### AudioSet

AudioSet is distributed as YouTube IDs, so bring your own downloaded clips and write one JSONL line per clip with an
integer label list in the 527-class ontology order:

```json
{"path": "clips/--PJHxphWEs_30.flac", "labels": [0, 137], "split": "balanced_train"}
```

`from_manifest("audioset.jsonl", split="balanced_train", columns={"label": "labels"})` reads it, and the
`audioset_32k_10s_logmel128` preset turns the lists into multi-hot targets.

### DCASE 2025 Task 1

`xylax.acoustic.datasets.from_dcase2025(root, split="dev_train_25")` reads the manifest of the development set you
extracted under `root`. [dcase2025.md](dcase2025.md) covers the manifest format, split safety, and per-device
statistics.

## Text and multimodal benchmarks

| Dataset         | Source                                                                                  | Preset & classes                          | Extras        |
| :-------------- | :-------------------------------------------------------------------------------------- | :---------------------------------------- | :------------ |
| UK-LEX          | `xylax.text.from_uk_lex(root, split=..., subset="uk_lex69" \| "uk_lex18", years=...)`   | `modernbert`, 69 or 18 (multi-label)      | `text`        |
| MM-IMDb 2.0/1.0 | `xylax.multimodal.from_mm_imdb(root, split="train" \| "val" \| "test", version="auto")` | `multimodal_fusion_224`, 23 (multi-label) | `vision,text` |
| ArxivCap-60k    | `from_manifest(...)` / `from_arrow(...)` / `from_hf(...)`                               | `biomedclip_224`, 96 (multi-label)        | `vision,text` |
| BIOMEDICA-15k   | `from_arrow(...)` / `from_manifest(...)` / `from_hf(...)`                               | `biomedclip_224`, 64 (multi-label)        | `vision,text` |

Runnable offline demos live in
[`examples/text/uk_lex_and_text_classification.py`](../examples/text/uk_lex_and_text_classification.py) and
[`examples/multimodal/vision_text_benchmarks.py`](../examples/multimodal/vision_text_benchmarks.py).

### UK-LEX (Zenodo 6355465)

Download and extract UK-LEX from [Zenodo record 6355465](https://zenodo.org/records/6355465) (`uk-lex69.jsonl` or
`uk-lex18.jsonl`, ~250 MB). `from_uk_lex` reads the release through lazy byte-offset
`from_manifest(..., in_memory="auto")` so statute prose stays out of `metadata.arrow` and worker pickle size stays
constant with document length:

```python
import xylax
import xylax.text  # noqa: F401
from xylax.core import LoaderOptions
from xylax.text import TextSpec, from_uk_lex

train_src = from_uk_lex("/data/uklex", split="train", subset="uk_lex69")
eval_recent = from_uk_lex(
    "/data/uklex", split="all", subset="uk_lex69", years=list(range(2010, 2019))
)
spec = TextSpec.from_preset("modernbert").replace(
    max_length=8192,
    train_truncation="random_window",
    eval_truncation="head_tail",
    label_mode="multi_label",
    num_classes=69,
)
bundle = xylax.load(
    train_src,
    spec,
    loader_options=LoaderOptions(global_batch_size=16, mode="train", seed=0),
)
```

### MM-IMDb 2.0 (IDKG) and MM-IMDb 1.0

`from_mm_imdb` auto-detects both MM-IMDb 1.0 (`split.json` + `<id>.jpeg`/`<id>.json`) and MM-IMDb 2.0 IDKG
(`imdbtrain.txt`/`imdbdev.txt`/`imdbtest.txt` + `<id>.jpg`/`<id>.json`). Use `split="val"` for the development split (it
maps to upstream `"dev"` / `imdbdev.txt`):

```python
import xylax
import xylax.multimodal  # noqa: F401
from xylax.core import LoaderOptions
from xylax.multimodal import VisionTextSpec, from_mm_imdb
from xylax.text import TokenizerConfig

source = from_mm_imdb("/data/mmimdb_v2", split="train", version="auto")
base = VisionTextSpec.from_preset("multimodal_fusion_224")
spec = base.replace(
    text=base.text.replace(
        tokenizer=TokenizerConfig.from_hf(
            "answerdotai/ModernBERT-base",
            revision="8949b909ec900327062f0ebf497f51aef5e6f0c8",
        ),
        multi_text_policy="random_train_first_eval",
    ),
    label_mode="multi_label",
    num_classes=23,
)
bundle = xylax.load(
    source,
    spec,
    loader_options=LoaderOptions(global_batch_size=32, mode="train", seed=0),
)
```

### ArxivCap-60k (96-class) and BIOMEDICA-15k (64-class)

Curated scientific image+caption benchmarks load directly through `from_manifest`, `from_arrow`, or `from_hf` with
`biomedclip_224`. Pass `columns=` on the leaf builder and an explicit scalar `metadata_columns=[...]` whenever extra
prose columns (such as `abstract` or `ocr_text`) exist alongside the caption:

```python
import xylax
import xylax.multimodal  # noqa: F401
from xylax.core import LoaderOptions
from xylax.multimodal import VisionTextSpec
from xylax.sources import from_arrow, from_manifest

# ArxivCap-60k: JSONL manifest + local figure images (96 arXiv categories)
arxiv_source = from_manifest(
    "/data/arxivcap60k/arxivcap.jsonl",
    format="jsonl",
    split="train",
    split_column="split",
    path_columns=("figure_path",),
    base_dir="/data/arxivcap60k",
    dataset_name="arxivcap",
    columns={"image": "figure_path", "text": "caption", "label": "categories"},
    class_to_index=ARXIV_96_CLASS_TO_INDEX,
    metadata_columns=["year", "paper_id"],
)
arxiv_spec = VisionTextSpec.from_preset("biomedclip_224").replace(
    labeled=True,
    label_mode="multi_label",
    num_classes=96,
)

# BIOMEDICA-15k: sharded uncompressed Arrow IPC (64 MeSH descriptors)
bio_source = from_arrow(
    "/data/biomedica15k/train-*.arrow",
    dataset_name="biomedica",
    split="train",
    columns={"image": "image_path", "text": "caption_text", "label": "taxonomy_ids"},
    metadata_columns=["year", "pmc_id"],
)
bio_spec = VisionTextSpec.from_preset("biomedclip_224").replace(
    labeled=True,
    label_mode="multi_label",
    num_classes=64,
)

bundle = xylax.load(
    arxiv_source,
    arxiv_spec,
    loader_options=LoaderOptions(global_batch_size=32, mode="train", seed=0),
)
```
