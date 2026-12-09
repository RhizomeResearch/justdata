# Presets

Presets in `xylax` v2.0 are frozen, validated, canonically serializable `PipelineSpec` dataclasses registered in
`xylax.core.PRESET_REGISTRY`. They define model input resolution/duration, frontend semantics, crop and augmentation
policies, label transforms, normalization, and tensor layout while staying strictly seed- and mode-agnostic.

Runtime execution settings (`global_batch_size`, `mode`, `seed`, `view`, `num_workers`, `per_worker_buffer_size`,
`intra_op_threads`, `drop_remainder`, `mixing_scope`, `metadata_mode`) are owned solely by `LoaderOptions`. How a preset
is chosen for each task is in [vision.md §4](vision.md#4-how-to-choose-a-preset) and
[acoustic.md §4](acoustic.md#4-choosing-a-preset-and-loading-data); [datasets.md](datasets.md) pairs presets with
popular datasets.

______________________________________________________________________

## Constructing and customizing presets

Import the modality package first (`xylax.vision` or `xylax.acoustic`) to register its built-in presets, then resolve a
typed spec via `Spec.from_preset(name)` and customize fields immutably with `.replace(...)`:

```python
import xylax.acoustic  # noqa: F401
import xylax.vision  # noqa: F401
from xylax.acoustic import AudioPreset
from xylax.vision import (
    SemanticTargetConfig,
    VisionClassificationSpec,
    VisionDenseSpec,
)

cifar_spec = VisionClassificationSpec.from_preset("cifar10").replace(
    num_classes=10,
    num_repeats=3,
)

seg_spec = VisionDenseSpec.from_preset("segmentation_a2").replace(
    semantic=SemanticTargetConfig(class_values=(0, 1, 2), ignore_value=255),
    eval_canvas=(576, 1024),
)

audio_spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
```

Every `PipelineSpec` inherits from `_SerializableConfig` and validates its full contract on construction and on every
`.replace(...)` call — replacing v1's `get_pipeline`, `overrides`, and `smart_merge`. `PRESET_REGISTRY` is an exact-key
thread-safe registry with explicit aliases (no implicit prefix fallback); inspect registered names and aliases with
`PRESET_REGISTRY.list()` and `PRESET_REGISTRY.aliases()`.

______________________________________________________________________

## Hashable contracts (`xylax.preset.v1:`)

Every `PipelineSpec` serializes deterministically via `canonical_config_json` and computes a namespaced v2 SHA-256
digest via `preset_hash()`:

```python
import xylax.acoustic  # noqa: F401
import xylax.vision  # noqa: F401
from xylax.acoustic import AudioPreset
from xylax.vision import VisionClassificationSpec

vision_spec = VisionClassificationSpec.from_preset("cifar10")
audio_spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")

# 64-char SHA-256 of "xylax.preset.v1:" + spec.to_json().
print(vision_spec.preset_hash())
print(audio_spec.preset_hash())
```

- `spec.preset_hash()` hashes `"xylax.preset.v1:" + spec.to_json()` with SHA-256 (64 hex characters) so v1 and v2
  experiment hashes never collide.
- `spec.to_dict()`, `spec.to_json()`, `Spec.from_dict(...)`, and `Spec.from_json(...)` round-trip specs cleanly.
- Nested `_SerializableConfig` objects also expose `.hash()` (16-char SHA-256 prefix of `to_json()`).
- Store `spec.preset_hash()` in experiment metadata; a changed hash means the preprocessing, frontend, or augmentation
  contract changed.
- `tests/test_vision_preset_contracts.py` and `tests/acoustic/test_model_presets.py` pin the `preset_hash()` of every
  built-in preset and fail when a built-in preset has no pinned value; an intentional contract change updates the pinned
  value in the same change.

______________________________________________________________________

## Built-in preset catalog (47 presets + 5 aliases)

`xylax` ships **47 built-in presets** — **20 vision presets** (with **5 explicit exact-key aliases**) and **27 acoustic
presets**.

### Vision presets (20 canonical + 5 aliases)

| Preset                    | Spec Class                     | Aliases                                             | Contract summary                                                                                                                                                         |
| :------------------------ | :----------------------------- | :-------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `_default`                | `VisionClassificationSpec`     | `imagenet`, `imagenette`, `stanford_dogs`, `zenodo` | 224 px, `val_resize_size="auto"` (256 px), `random_resized`, bicubic, RandAugment (`m=9`), Mixup 0.8 / CutMix 1.0, RE 0.25, ImageNet norm, NCHW.                         |
| `cifar`                   | `VisionClassificationSpec`     | `cifar10`                                           | 32 px, `random_pad(padding=4)`, bilinear, TrivialAugmentWide, Mixup 0.8 / CutMix 1.0, RE 0.25, CIFAR-10 norm, NCHW.                                                      |
| `cifar100`                | `VisionClassificationSpec`     | —                                                   | 32 px, `random_pad(padding=4)`, bilinear, TrivialAugmentWide, Mixup 0.8 / CutMix 1.0, RE 0.25, CIFAR-100 norm, NCHW.                                                     |
| `imagenet_resnet`         | `VisionClassificationSpec`     | —                                                   | 224 px, `val_resize_size="auto"`, `random_resized`, ColorJitter (`0.4/0.4/0.4/0.1`), Mixup 0.2 / CutMix 1.0, RE 0.25, ImageNet norm.                                     |
| `imagenet_a1`             | `VisionClassificationSpec`     | —                                                   | RSB A1: 224 px, `val_resize_size=None`, RandAugment (`m=7`), Mixup 0.2 / CutMix 1.0, RE 0.35, label smoothing 0.1.                                                       |
| `imagenet_a2`             | `VisionClassificationSpec`     | —                                                   | RSB A2: 224 px, `val_resize_size=None`, RandAugment (`m=6`), Mixup 0.2 / CutMix 1.0, RE 0.25, label smoothing 0.1.                                                       |
| `imagenet_a3`             | `VisionClassificationSpec`     | —                                                   | RSB A3: 160 px train / 224 px eval (`val_resize_size=236`), RandAugment (`m=6`, `translate_const=72`), Mixup 0.1 / CutMix 1.0, RE 0.0.                                   |
| `dinov2`                  | `VisionDINOv2Spec`             | —                                                   | 2 global (224 px) + 8 local (98 px) crops, permuted ColorJitter, Grayscale, 9×9 separable `GaussianBlur`, Solarize, iBOT block masking (`patch_size=14`), ImageNet norm. |
| `wilds:camelyon17`        | `VisionClassificationSpec`     | —                                                   | 96 px, `crop_type="none"`, `augment_type="none"`, ImageNet norm (benchmark-faithful).                                                                                    |
| `wilds:fmow`              | `VisionClassificationSpec`     | —                                                   | 224 px, `crop_type="none"`, `augment_type="none"`, ImageNet norm (benchmark-faithful).                                                                                   |
| `wilds:iwildcam`          | `VisionClassificationSpec`     | —                                                   | 448 px, `crop_type="none"`, `augment_type="none"`, ImageNet norm (benchmark-faithful).                                                                                   |
| `wilds:rxrx1`             | `VisionClassificationSpec`     | —                                                   | 256 px, `random_rot90_hflip`, `normalization_mode="per_image"` (benchmark-faithful).                                                                                     |
| `wilds:camelyon17_strong` | `VisionClassificationSpec`     | —                                                   | 96 px, `random_rot90_hflip`, mild ColorJitter (`0.2/0.2/0.2/0.05`), ImageNet norm.                                                                                       |
| `wilds:fmow_strong`       | `VisionClassificationSpec`     | —                                                   | 224 px, `resize_random_hflip`, RandAugment (`m=9`), ImageNet norm.                                                                                                       |
| `wilds:iwildcam_strong`   | `VisionClassificationSpec`     | —                                                   | 448 px, `resize_random_hflip`, RandAugment (`m=9`, `translate_const=203`), ImageNet norm.                                                                                |
| `wilds:rxrx1_strong`      | `VisionClassificationSpec`     | —                                                   | 256 px, `random_rot90_hflip`, `random_erasing_prob=0.25`, `normalization_mode="per_image"`.                                                                              |
| `kitti_road`              | `VisionPairedSegmentationSpec` | —                                                   | Non-recorded paired image + `mask`, 224 px, `random_resized`, mask-synced RandAugment, `mask_fill_value=255`.                                                            |
| `segmentation_a3`         | `VisionDenseSpec`              | —                                                   | Recorded geometry, no target family, 512 px crop, fit-scale `[0.8, 1.25]`, no photometric distortion, 1024 px eval cap, patch 16.                                        |
| `segmentation_a2`         | `VisionDenseSpec`              | —                                                   | Recorded geometry, no target family, 512 px crop, fit-scale `[0.5, 2.0]`, masked photometric distortion, 1024 px eval cap, patch 16.                                     |
| `segmentation_a1`         | `VisionDenseSpec`              | —                                                   | Recorded geometry, no target family, 512 px crop, fit-scale `[0.1, 2.0]`, masked photometric distortion, 1024 px eval cap, patch 16.                                     |

`segmentation_a1`/`a2`/`a3` are dataset-agnostic `VisionDenseSpec` recipes without target families (they load images and
geometry only), so callers specialize them with their dataset's label contract via
`.replace(semantic=SemanticTargetConfig(class_values=..., ignore_value=...))`, `panoptic=PanopticTargetConfig(...)`, or
the other families in [vision.md §12](vision.md#target-families-and-batch-schema).
`tests/test_vision_preset_contracts.py` validates the 16 classification/SSL vision presets and 5 aliases (hex format,
distinctness, round-trip hash stability, normalization, and deterministic eval contracts) and also pins the
`preset_hash()` of all 20 vision presets, including the 4 segmentation presets (paired `kitti_road` and the recorded
dense `segmentation_a1`/`a2`/`a3`), whose recipe contracts are tested in `tests/test_presets.py` and
`tests/test_segmentation_presets.py`.

### Acoustic presets (27 canonical)

All 27 acoustic presets use `AudioPreprocessConfig.resampler = "soxr"` and `channel_strategy = "mono_mean"`:

| Model family               | Presets                                                                                                                                                                                                                                  |
| :------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **AST (3)**                | `ast_audioset_16k_10s_fbank128`, `ast_esc50_16k_5s_fbank128`, `ast_speechcommands_16k_1s_fbank128`                                                                                                                                       |
| **CED (5)**                | `ced_tiny_16k_logmel64`, `ced_mini_16k_logmel64`, `ced_small_16k_logmel64`, `ced_base_16k_logmel64`, `dcase2025_task1_ced_16k_1s`                                                                                                        |
| **EfficientAT / DyMN (6)** | `efficientat_32k_10s_logmel128`, `dymn_32k_10s_logmel128`, `dcase2025_task1_efficientat_32k_1s`, `dcase2025_task1_dymn_32k_1s`, `dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s`, `dcase2025_task1_efficientat_32k_1s_repeat_to_10s` |
| **PANNs Cnn14 (2)**        | `panns_cnn14_16k_10s_logmel64`, `panns_cnn14_32k_10s_logmel64`                                                                                                                                                                           |
| **PaSST (4)**              | `passt_32k_10s_logmel128`, `dcase2025_task1_passt_32k_1s`, `dcase2025_task1_passt_32k_1s_zero_pad_to_10s`, `dcase2025_task1_passt_32k_1s_repeat_to_10s`                                                                                  |
| **Generic & Native (7)**   | `audio_default_16k_waveform`, `audio_default_32k_logmel64`, `audio_default_32k_logmel128`, `audioset_16k_10s_logmel64`, `audioset_32k_10s_logmel64`, `audioset_32k_10s_logmel128`, `dcase2025_task1_native_44k_1s`                       |

______________________________________________________________________

## Acoustic frontend contracts

- **EfficientAT / DyMN (`efficientat_frontend`):** `32 kHz` mono, `n_fft=1024`, `win_length=800`, `hop_length=320`,
  symmetric Hann window (`window_periodic=False`), `center=True`, 128 HTK mel bins (`0..15000 Hz`,
  `filterbank_impl="efficientat_kaldi"`), `log(x + 1e-5)`, affine norm `(scale=0.2, bias=0.9)`, `bcft` layout
  (`(1, 128, round(duration * 100))`).
- **PaSST (`passt_frontend`):** Uses the same 32 kHz `efficientat_logmel` frontend and `bcft` layout as EfficientAT,
  adding `PATCH_GRID` metadata and `train_augment={"patchout": PATCHOUT}` (`structured_frequency=4`,
  `structured_time=40`).
- **CED (`ced_frontend`):** `16 kHz` mono, `n_fft=512`, `win_length=512`, `hop_length=160`, periodic Hann window,
  `center=True`, 64 HTK mel bins (`0..8000 Hz`, `filterbank_impl="torchaudio"`), dB compression (`top_db=120.0`), `btf`
  layout.
- **AST (`ast_frontend`):** `16 kHz` mono, `n_fft=512`, `win_length=400`, `hop_length=160`, symmetric Hann window
  (`window_periodic=False`), `center=False`, 128 HTK mel bins (`f_min=20.0`, `filterbank_impl="kaldi_compatible"`),
  `ast_kaldi_fbank` with `waveform_length`-masked DC removal and `valid_frames` zero-masking, target-length pad/crop
  (`1024`/`512`/`128` frames), AST normalization `(x - mean) / (std * 2)`, `btf` layout.
- **PANNs Cnn14 (`panns_frontend`):** `16 kHz` (`512/160`, `50..8000 Hz`) or `32 kHz` (`1024/320`, `50..14000 Hz`),
  `center=True`, 64 Slaney mel bins (`mel_scale="slaney"`, `mel_norm="slaney"`, `filterbank_impl="slaney"`), dB
  compression, `btf` layout.
- **Native DCASE (`dcase2025_task1_native_44k_1s`):** Preserves `44.1 kHz` audio (`soxr` resampler when inputs differ),
  128 HTK mel bins (`n_fft=1024`, `hop_length=320`, `f_max=14000 Hz`), `btf` layout, `output_key="inputs"`,
  `compatibility_status="declared"` (hash- and shape-pinned, not external-oracle certified).

______________________________________________________________________

## Executed configuration

Every `PipelineBundle` returned by `load` or `load_inventory`, and the `.bundle` of the `ReplayEpoch` returned by
`load_replay_epoch`, always carries an immutable `bundle.config: ExecutedConfig` (`schema_version=2`):

```python
from pathlib import Path

import xylax
import xylax.sources
import xylax.vision  # noqa: F401
from xylax.core import LoaderOptions
from xylax.vision import VisionClassificationSpec

cifar_spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
# CIFAR-10 on the Hugging Face Hub names its image column "img".
cifar_test = xylax.sources.from_hf(
    "uoft-cs/cifar10", split="test", columns={"image": "img"}
)
bundle = xylax.load(
    cifar_test,
    cifar_spec,
    loader_options=LoaderOptions(global_batch_size=256, mode="eval"),
)
Path("executed-xylax-config.json").write_bytes(bundle.config.to_bytes())
full_digest = bundle.config.sha256()
```

`ExecutedConfig` records:

- `schema_version` (`2`),
- `pipeline` (`spec_type`, `preset_hash`, canonical `spec` dict),
- `source` (`sources`, `splits`, `provenance` mode, `source_digest`, `num_examples`, `is_admitted_inventory`, and
  `descriptors` holding the source tree description),
- `pre_filter` (`filter` via `to_dict()` and selected-indices SHA-256 `digest` when set),
- `loader_options` (including `effective_drop_remainder`),
- `topology` (including `effective_data_shards`, `effective_dp_process_index`, `effective_dp_process_count`),
- `mixing_scope`, `backend_versions`, optional `cache` (`cutpoint`, `fingerprint`, `froze_stochastic`, `path`) and
  `sidecar` (`immutable`, `path`, `policy`), and concrete `host_schema` / `device_schema`. Replay cursors are not
  recorded here; they live in `ReplayState`, which binds `bundle.config.sha256()` as its `config_digest`.

`bundle.config.to_json()` uses sorted keys, compact separators, preserved Unicode, and finite JSON numbers.
`bundle.config.to_bytes()` returns its exact UTF-8 bytes, and `bundle.config.sha256()` returns the 64-character hex
digest used to bind `ReplayState` checkpoints.
