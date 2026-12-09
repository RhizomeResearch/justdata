# Popular Datasets

Recipes for loading well-known datasets with xylax. Each one gives the extras to install, where the data comes from, the
source call, and the preset to start from. Two runnable catalogs implement every recipe on this page except SHIFT, which
has its own example ([`shift_multitask.py`](../examples/vision/shift_multitask.py)):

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
| MNIST           | `"hf:ylecun/mnist"`                                                                 | `cifar10`, 10            | Hub, 18 MB           |
| Fashion-MNIST   | `"hf:zalando-datasets/fashion_mnist"`                                               | `cifar10`, 10            | Hub, 36 MB           |
| Tiny-ImageNet   | `"hf:zh-plus/tiny-imagenet"` (splits `train`, `valid`)                              | `_default` at 64 px, 200 | Hub, 161 MB          |
| Oxford-IIIT Pet | `from_hf("timm/oxford-iiit-pet", split=...)`                                        | `_default`, 37           | Hub, 790 MB          |
| Food-101        | `"hf:ethz/food101"` (splits `train`, `validation`)                                  | `_default`, 101          | Hub, 5.1 GB          |
| Imagenette      | `from_folder("imagenette2-320", split="train" or "val")`                            | `imagenette`, 10         | fast.ai tarball      |
| ImageNet-1k     | `from_folder("<root>", split="train" or "val")`                                     | `imagenet`, 1000         | manual (ILSVRC-2012) |
| ImageNet-16     | `"zenodo:8027520?file=imagenet16.zip"` (splits `train`, `val`)                      | `zenodo`, 16             | Zenodo, automatic    |
| Camelyon17      | `"wilds:camelyon17?download=true"`                                                  | `wilds:camelyon17`, 2    | WILDS, ~10 GB        |
| FMoW            | `"wilds:fmow?download=true"`                                                        | `wilds:fmow`, 62         | WILDS, ~50 GB        |
| iWildCam        | `"wilds:iwildcam?download=true"`                                                    | `wilds:iwildcam`, 182    | WILDS, ~11 GB        |
| RxRx1           | `"wilds:rxrx1?download=true"`                                                       | `wilds:rxrx1`, 1139      | WILDS, ~7 GB         |

Every vision classification preset needs `num_classes`, so call `.replace(num_classes=N)` on it. MNIST and Fashion-MNIST
images are 28 px grayscale; the host decoder converts them to RGB and the 32 px `cifar10` preset pads them.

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
    VisionClassificationSpec.from_preset("imagenette").replace(num_classes=10),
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

The only built-in segmentation catalog is [SHIFT](#driving-scenes-shift). For other datasets, build a source with image
and mask path columns, from a manifest or from Python lists:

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
| SHIFT (discrete) | `"shift:<view>?annotations=..."` (splits `train`, `val`) | `segmentation_a2` plus target families | Hub, 17.7 GB for `val/front` |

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
from xylax.vision import (
    DepthTargetConfig,
    InstanceTargetConfig,
    SemanticTargetConfig,
    VisionDenseSpec,
)
from xylax.vision.host.sources import (
    SHIFT_INSTANCE_CLASS_VALUES,
    SHIFT_SEMANTIC_CLASS_VALUES,
)

spec = VisionDenseSpec.from_preset("segmentation_a2").replace(
    semantic=SemanticTargetConfig(class_values=SHIFT_SEMANTIC_CLASS_VALUES),
    instances=InstanceTargetConfig(
        class_values=SHIFT_INSTANCE_CLASS_VALUES, track_ids=True
    ),
    depth=DepthTargetConfig(),
)
clear_days = xylax.load(
    "shift:front?annotations=semseg,depth&download=true",
    spec,
    split="train",
    data_dir="/data/xylax",
    pre_filter=filter_by_metadata(weather_coarse="clear", timeofday_coarse="daytime"),
    loader_options=LoaderOptions(global_batch_size=8, mode="train", seed=0),
)
```

[`shift_multitask.py`](../examples/vision/shift_multitask.py) adds the flow and camera families, enables instance masks
and 3D boxes on the `instances` family, and maps boxes back to original pixels.

## Audio

| Dataset           | Source                                                                      | Preset                               | Download    |
| :---------------- | :-------------------------------------------------------------------------- | :----------------------------------- | :---------- |
| Speech Commands   | `from_hf("pollen-robotics/speech-commands-v0.02", ..., class_to_index=...)` | `ast_speechcommands_16k_1s_fbank128` | Hub, 3.3 GB |
| ESC-50            | `from_hf("ashraq/esc50", ...)` filtered by `fold`, or the CSV manifest      | `ast_esc50_16k_5s_fbank128`          | Hub, 773 MB |
| UrbanSound8K      | `from_hf("danavery/urbansound8K", ...)` filtered by `fold`, or the CSV      | `audio_default_32k_logmel128`, 10    | Hub, 7 GB   |
| AudioSet          | JSONL manifest with integer label lists                                     | `audioset_32k_10s_logmel128`         | manual      |
| DCASE 2025 Task 1 | `"dcase2025_task1"` URI                                                     | `dcase2025_task1_efficientat_32k_1s` | manual      |
| LibriSpeech dummy | `"hf:hf-internal-testing/librispeech_asr_dummy?config=clean"`               | `audio_default_16k_waveform`         | Hub, 9 MB   |

Install `xylax[acoustic,hf]`. Audio presets carry their own label transform; the generic `audio_default_*` presets need
`label_transform=LabelTransformConfig(mode="index", num_classes=N)`.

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

WORDS = (
    "backward", "bed", "bird", "cat", "dog", "down", "eight", "five", "follow",
    "forward", "four", "go", "happy", "house", "learn", "left", "marvin", "nine",
    "no", "off", "on", "one", "right", "seven", "sheila", "six", "stop", "three",
    "tree", "two", "up", "visual", "wow", "yes", "zero",
)  # fmt: skip

bundle = xylax.load(
    from_hf(
        "pollen-robotics/speech-commands-v0.02",
        split="train",
        class_to_index={word: index for index, word in enumerate(WORDS)},
        metadata_columns=["speaker_id"],
    ),
    AudioPreset.from_preset("ast_speechcommands_16k_1s_fbank128"),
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

`import xylax.acoustic` registers the `dcase2025_task1` URI, which reads the development set manifest under `data_dir`.
[dcase2025.md](dcase2025.md) covers the manifest format, split safety, and per-device statistics.
