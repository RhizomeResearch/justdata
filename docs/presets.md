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

Import the modality package first (`xylax.vision`, `xylax.acoustic`, `xylax.text`, or `xylax.multimodal`) to register
its built-in presets, then resolve a typed spec via `Spec.from_preset(name)` and customize fields immutably with
`.replace(...)`:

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
- `tests/test_vision_preset_contracts.py`, `tests/acoustic/test_model_presets.py`,
  `tests/text/test_text_specs_and_presets.py`, and `tests/multimodal/test_multimodal_specs_and_presets.py` pin the
  `preset_hash()` of every built-in preset and fail when a built-in preset has no pinned value; an intentional contract
  change updates the pinned value in the same change.

______________________________________________________________________

## Built-in preset catalog

There are **82 built-in presets** (**40 vision, 34 acoustic, 4 text, and 4 multimodal**), plus two vision aliases.
Dataset names identify sources; a preset names the transform and target contract. `imagenette`, `stanford_dogs`, and
`zenodo` are no longer preset aliases. Use `transfer_224` for supervised transfer or `imagenet` to keep the strong
augmentation previously selected by these aliases. The `zenodo:` loader and dataset descriptions are unchanged.

### Classification and image encoders

| Preset                                                                                          | Input and targets                                                                                                                                                                                                                                                     |
| ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `grayscale_28`                                                                                  | MNIST/Fashion-MNIST baseline: native 28 px, three replicated RGB channels for grayscale sources, float `[0,1]`, no flips, integer labels.                                                                                                                             |
| `cifar10_standard`, `cifar100_standard`                                                         | 32 px, 4 px zero padding, random crop and horizontal flip, dataset normalization; integer labels.                                                                                                                                                                     |
| `cifar` (alias `cifar10`), `cifar100`                                                           | Same geometry; add TrivialAugmentWide, Mixup 0.8 / CutMix 1, smoothing 0.1 and random erasing 0.25.                                                                                                                                                                   |
| `transfer_224`                                                                                  | 224 px ImageNet normalization; train with random resized crop and flip, evaluate with a 256 px short side then center crop. Sparse labels need no `num_classes` override.                                                                                             |
| `clip_image_224`                                                                                | [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/clip.py) **image encoder**: in eval, bicubic short-side resize to 224, center crop, CLIP RGB mean/std, NCHW. Train mode is an unlabeled random-crop baseline. Text tokenization and pairing are external. |
| `_default` (alias `imagenet`), `imagenet_resnet`                                                | Strong xylax 224 px baselines. Both use batch mixing, smoothing and erasing. `_default` uses 31-bin RandAugment; `imagenet_resnet` uses ColorJitter.                                                                                                                  |
| `imagenet_a1`, `imagenet_a2`, `imagenet_a3`                                                     | [ResNet Strikes Back, §3 and Table 2](https://arxiv.org/html/2110.00476v1#S3.T2): train at 224/224/160, Mixup 0.2/0.1/0.1, CutMix 1, repeats 3/3/1, smoothing 0.1/0/0, no erasing. All evaluate at 224 after resizing the short side to 235 (`floor(224/0.95)`).      |
| `wilds:camelyon17`, `wilds:fmow`, `wilds:iwildcam`, `wilds:rxrx1`, and their `_strong` versions | [WILDS baselines](https://github.com/p-lambda/wilds/blob/main/examples/transforms.py), respectively 96/224/448/256 px. RxRx1 uses per-image, per-channel **sample** standard deviation; constant channels become zero. Strong variants are xylax augmentations.       |

RSB uses the
[timm increasing RandAugment policy](https://github.com/huggingface/pytorch-image-models/blob/v0.5.4/timm/data/auto_augment.py):
two draws, magnitudes 7/7/6 on the 0–10 scale, standard deviation 0.5, 50% application per draw. Use **sigmoid BCE on
the emitted labels**: xylax follows the paper's class-presence interpretation, taking the union of the selected labels.
To use timm's optional `BinaryCrossEntropy(target_threshold=...)` instead, set `bce_target=False` and threshold the
resulting mixture in the loss. `num_repeats` uses xylax's epoch/cardinality semantics, not timm's distributed sampler;
Pillow/JAX transforms are not RNG-identical to torchvision.

### Self-supervised vision

| Preset                                                                                                                      | Training batch                                                                                                                                                 | Model responsibility                                                                                |
| --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| [`mae`](https://github.com/facebookresearch/mae/blob/main/main_pretrain.py)                                                 | `image`: one unlabeled 224 px bicubic crop, area 0.2–1, flip, ImageNet normalization                                                                           | Random patch removal, restoration indices and reconstruction loss.                                  |
| [`simsiam`](https://github.com/facebookresearch/simsiam/blob/main/main_simsiam.py)                                          | Two 224 px bilinear global views, no locals; color jitter, grayscale and symmetric blur                                                                        | Predictor and stop-gradient.                                                                        |
| [`dino`](https://github.com/facebookresearch/dino/blob/main/main_dino.py)                                                   | Two 224 px global crops (area 0.4–1) + eight 96 px locals (0.05–0.4); asymmetric blur/solarization                                                             | Teacher/student routing, EMA, centering and temperatures.                                           |
| [`ibot_vitb16`](https://github.com/bytedance/ibot#ibot-pre-training-with-vits)                                              | Two globals (area 0.25–1), ten 96 px locals (0.05–0.25). Each global independently chooses no mask or a sampled 0.1–0.5 block-mask fraction; 14×14 token grid. | Masked globals for the student, clean globals for the teacher and unmasked locals.                  |
| [`dinov2`](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/collate.py) | Two globals, eight 98 px locals, 14 px patch size, stratified masks over valid global crops.                                                                   | Same crop routing; xylax's `ibot_masks` and weights retain `[record, global_view, grid_y, grid_x]`. |

Multi-crop specs use `VisionDINOv2Spec`, emit `global_crops` / `local_crops` in train mode and one `image` in eval. Crop
streams use xylax's finite 9×9 blur; blur probabilities are probabilities of **applying** blur. The DINOv2 wrapper
convention is described in [vision.md](vision.md#6-cifar-imagenet-dinov2-and-wilds-preset-contracts).

### Dense vision

These are xylax geometry baselines with official **annotation** conventions. Use `VisionDenseSpec.from_preset(...)`. The
local builders in `xylax.vision.datasets` read extracted releases and return ordinary sources for `xylax.load`.

| Preset                                                  | Source and supervision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `cityscapes_semantic`                                   | `from_cityscapes(root, split="train")` pairs `leftImg8bit` and `gtFine`. [Official raw `labelIds`](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py) map to 19 train IDs; all other IDs are ignored. If using preconverted `trainIds`, set `encoding="class_ids"` on the semantic config.                                                                                                                                                                                                                                                                        |
| `ade20k_semantic`                                       | `from_ade20k(root, split="training")` reads `ADEChallengeData2016/images` and `annotations`. Native IDs 1–150 become slots 0–149, 0 is void, as in [Mask2Former](https://github.com/facebookresearch/Mask2Former/blob/main/datasets/prepare_ade20k_sem_seg.py).                                                                                                                                                                                                                                                                                                                                              |
| `kitti_road_semantic`                                   | `from_kitti_road(data_road_root)` pairs the `training/image_2` frames with `*_road_*` GT, excluding lane GT. [KITTI Road](https://www.cvlibs.net/datasets/kitti/eval_road.php): red marks valid pixels, blue marks road. Valid background is class 0, road 1.                                                                                                                                                                                                                                                                                                                                                |
| `coco_panoptic_lsj`                                     | `from_coco_panoptic(root, split="train2017")` joins images and annotations by `image_id`. The RGB PNG is `R + 256*G + 65536*B`; `segments` accepts official `segments_info` rows. Uses the [80 thing / 53 stuff categories](https://github.com/cocodataset/panopticapi/blob/master/panoptic_coco_categories.json), crowd/void exclusion, and [1024 px large-scale jitter](https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/data/dataset_mappers/coco_panoptic_new_baseline_dataset_mapper.py). The default capacity of 128 covers the official train/val JSONs (maxima 98/71 segments). |
| `shift_detection`, `shift_multitask`                    | The default `shift:<view>` source supplies 2-D boxes, classes, track IDs and camera. For full supervision request `semseg,depth,flow,det_3d,det_insseg_2d` as in [the example](../examples/vision/shift_multitask.py); semantic ID 0 is ignored.                                                                                                                                                                                                                                                                                                                                                             |
| `segmentation_a1`, `segmentation_a2`, `segmentation_a3` | Geometry templates with no targets. Add the families your records contain. Train with 512 px crops and scale ranges 0.1–2, 0.5–2, or 0.8–1.25, respectively.                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `kitti_road`                                            | Legacy `VisionPairedSegmentationSpec` for an already-decoded single-channel class mask. Use `kitti_road_semantic` for the official RGB ground truth.                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

Semantic presets emit `semantic.target_index_map` (`-1` for invalid pixels) without expanding a full mask per class.
`semantic.class_ids` maps slots back to the configured IDs.

| Preset                            | Dataset-specific defaults                                                                                                                                                                                 |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `real_iad_anomaly`                | Fit the entire view into 1024 px with a paired horizontal flip during training; nonzero lossless defect mask pixels are foreground.                                                                       |
| `polypgen_semantic`               | Fit the entire frame into 512 px with a paired flip; threshold JPEG masks before geometry.                                                                                                                |
| `acdc_semantic`, `muses_semantic` | 768 px training crops with scale jitter and horizontal flips; full-frame evaluation at up to 1920 px, padded to 1088×1920. Train IDs and uncertainty maps are independent targets.                        |
| `muses_panoptic`                  | Same geometry; intact 24-bit segment IDs and visible segment tables. Set `panoptic.emit_targets=True` for per-target training masks. The 64-row table covers the released train/val JSONs (maxima 53/38). |

See the [source layouts, evaluation protocol and examples](datasets.md#local-benchmark-releases). Wild-Time FMoW reuses
`wilds:fmow` preprocessing with its own [temporal source](datasets.md#wild-time-fmow).

### Acoustic presets

All built-in acoustic presets use `AudioPreprocessConfig.resampler = "soxr"` and `channel_strategy = "mono_mean"`:

| Model family               | Presets                                                                                                                                                                                                                                                                         |
| :------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Environmental clips**    | `esc50_32k_5s_logmel128` (50 classes), `urbansound8k_32k_4s_logmel128` (10 classes); use official held-out folds.                                                                                                                                                               |
| **Speech Commands**        | `speechcommands35_16k_1s_waveform` and `speechcommands12_16k_1s_waveform`; integer labels must match `label_transform.class_names`. For 12-way keyword spotting provide the ten keywords plus sampled silence and unknown examples; a class count alone does not generate them. |
| **Speech/audio encoders**  | `whisper_16k_30s_logmel80`, `whisper_16k_30s_logmel128`, `beats_16k_10s_fbank128`.                                                                                                                                                                                              |
| **AST (3)**                | `ast_audioset_16k_10s_fbank128`, `ast_esc50_16k_5s_fbank128`, `ast_speechcommands_16k_1s_fbank128`                                                                                                                                                                              |
| **CED (5)**                | `ced_tiny_16k_logmel64`, `ced_mini_16k_logmel64`, `ced_small_16k_logmel64`, `ced_base_16k_logmel64`, `dcase2025_task1_ced_16k_1s`                                                                                                                                               |
| **EfficientAT / DyMN (6)** | `efficientat_32k_10s_logmel128`, `dymn_32k_10s_logmel128`, `dcase2025_task1_efficientat_32k_1s`, `dcase2025_task1_dymn_32k_1s`, `dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s`, `dcase2025_task1_efficientat_32k_1s_repeat_to_10s`                                        |
| **PANNs Cnn14 (2)**        | `panns_cnn14_16k_10s_logmel64`, `panns_cnn14_32k_10s_logmel64`                                                                                                                                                                                                                  |
| **PaSST (4)**              | `passt_32k_10s_logmel128`, `dcase2025_task1_passt_32k_1s`, `dcase2025_task1_passt_32k_1s_zero_pad_to_10s`, `dcase2025_task1_passt_32k_1s_repeat_to_10s`                                                                                                                         |
| **Generic & Native (7)**   | `audio_default_16k_waveform`, `audio_default_32k_logmel64`, `audio_default_32k_logmel128`, `audioset_16k_10s_logmel64`, `audioset_32k_10s_logmel64`, `audioset_32k_10s_logmel128`, `dcase2025_task1_native_44k_1s`                                                              |

### Text presets

Import `xylax.text` to register the 4 built-in `TextSpec` presets ([text.md](text.md) covers tokenization and
truncation):

| Preset                    | Tokenizer                                                                  | Length & Truncation                                            | Target Contract / Golden Status                                                                                            |
| :------------------------ | :------------------------------------------------------------------------- | :------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------- |
| `text_classification_512` | `None` (caller sets via `.replace(tokenizer=...)`)                         | `512`, `head` / `head`                                         | Single-label (`labeled=True`); task template.                                                                              |
| `text_multilabel_512`     | `None` (caller sets via `.replace(tokenizer=...)`)                         | `512`, `head_tail` / `head_tail` (`0.5`)                       | Multi-label (`num_classes` set via `.replace(num_classes=...)`); task template.                                            |
| `text_pair_512`           | `None` (caller sets via `.replace(tokenizer=...)`)                         | `512`, `head`, `text_pair=True`, `token_type_ids`              | Single-label cross-encoder pair; task template.                                                                            |
| `modernbert`              | `answerdotai/ModernBERT-base` (`8949b909ec900327062f0ebf497f51aef5e6f0c8`) | `512` (`.replace(max_length=8192)` for long docs), `head_tail` | Single-label default (override `label_mode="multi_label"` for UK-LEX); **Frontend Golden** (`transformers.AutoTokenizer`). |

#### Standalone text recipes (`EmbeddingGemma`, `DeBERTa-v3`)

Gated repositories and SentencePiece-only repositories stay outside the ungated built-in preset registry so every
built-in preset resolves anonymously:

- **Gated `google/embeddinggemma-300m` (`max_length=2048`):** Accept the Hub license and set `HF_TOKEN` (or export
  `tokenizer.json` locally and use `TokenizerConfig.from_file(path)`):

  ```python
  import xylax.text  # noqa: F401
  from xylax.text import TextSpec, TokenizerConfig

  spec = TextSpec.from_preset("text_classification_512").replace(
      tokenizer=TokenizerConfig.from_hf(
          "google/embeddinggemma-300m",
          revision="<40-hex-commit-sha>",
      ),
      max_length=2048,
      labeled=False,
  )
  ```

- **SentencePiece-only `microsoft/deberta-v3-base`:** Because DeBERTa-v3 ships only `spm.model` on the Hub (no
  `tokenizer.json`), tokenize in a `wrap(..., adapter=..., fingerprint=...)` adapter and feed
  `TokenizerConfig.pretokenized(pad_token_id=0)`:

  ```python
  import xylax.text  # noqa: F401
  from xylax.sources import wrap
  from xylax.text import TextSpec, TokenizerConfig

  source = wrap(
      raw_records,
      adapter=deberta_spm_adapter,  # returns {"input_ids": [...], "label": ...}
      fingerprint="deberta-v3-spm@v1",
  )
  spec = TextSpec.from_preset("text_classification_512").replace(
      tokenizer=TokenizerConfig.pretokenized(pad_token_id=0),
      max_length=512,
      num_classes=3,
  )
  ```

### Multimodal vision+text presets

Import `xylax.multimodal` to register the 4 built-in `VisionTextSpec` presets ([multimodal.md](multimodal.md)):

| Preset                  | Vision Branch (`labeled=False`)                                             | Text Branch (`labeled=False`)                                                                                             | Target Contract / Golden Status                                                                                     |
| :---------------------- | :-------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------ |
| `multimodal_fusion_224` | `transfer_224` (224 px bicubic, `IMAGENET_NORM`, NCHW)                      | `512`, `head_tail`, `tokenizer=None` (set via `.with_tokenizer(...)`)                                                     | `labeled=True`, `single_label` (override `multi_label`, `num_classes=23` for MM-IMDb).                              |
| `clip_224`              | `clip_image_224` (224 px bicubic, `val_resize_size=224`, `CLIP_NORM`, NCHW) | `openai/clip-vit-base-patch32` (`3d74acf9...`), `max_length=77`, `pad_token_id=49407`, `random_train_first_eval`          | `labeled=False` (contrastive); **Frontend Golden** (`transformers.CLIPTokenizerFast`).                              |
| `siglip2_224`           | 224 px bilinear direct resize (`crop_type="none"`, `SIGLIP_NORM`, NCHW)     | `google/siglip2-base-patch16-224` (`75de2d55...`), `max_length=64`, `lowercase=True`, `pad_token_id=0`                    | `labeled=False` (contrastive); **Frontend Golden** (`transformers.AutoTokenizer`).                                  |
| `biomedclip_224`        | `clip_image_224` (224 px bicubic, `val_resize_size=224`, `CLIP_NORM`, NCHW) | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (`9f341de2...`), `max_length=256`, `emit_token_type_ids=False` | `labeled=False` (override `labeled=True`, `multi_label` for ArxivCap/BIOMEDICA); **Frontend Golden** (`open_clip`). |

______________________________________________________________________

## Acoustic frontend contracts

- **EfficientAT / DyMN (`efficientat_frontend`):** `32 kHz` mono, `n_fft=1024`, `win_length=800`, `hop_length=320`,
  symmetric Hann window (`window_periodic=False`), `center=True`, 128 HTK mel bins (`0..15000 Hz`,
  `filterbank_impl="efficientat_kaldi"`), `log(x + 1e-5)`, affine norm `(scale=0.2, bias=0.9)`, `bcft` layout
  (`(1, 128, round(duration * 100))`).

- **PaSST (`passt_frontend`):** Uses the same 32 kHz `efficientat_logmel` frontend and `bcft` layout as EfficientAT,
  adding `PATCH_GRID` metadata. The
  [reference model](https://github.com/kkoutini/PaSST/blob/2a5c818afcc2a215b2a1aaf1ed8be71f89d43201/models/passt.py)
  drops **embedded tokens**; presets keep the full input in train and eval. Passing `train_augment={"patchout": ...}`
  explicitly removes raw bins, a different experiment.

- **CED (`ced_frontend`):** `16 kHz` mono, `n_fft=512`, `win_length=512`, `hop_length=160`, periodic Hann window,
  `center=True`, 64 HTK mel bins (`0..8000 Hz`, `filterbank_impl="torchaudio"`), dB compression (`top_db=120.0`), `btf`
  layout. The
  [HF extractor](https://huggingface.co/mispeech/ced-base/blob/db3e14a8db4c21b56b165261c39649741a900e7f/feature_extraction_ced.py)
  returns frequency before time; use `layout="bft"` for that interface. xylax applies `top_db` per clip; extractor
  batching can share the ceiling.

- **AST (`ast_frontend`):** `16 kHz` mono, `n_fft=512`, `win_length=400`, `hop_length=160`, symmetric Hann window
  (`window_periodic=False`), `center=False`, 128 HTK mel bins (`f_min=20.0`, `filterbank_impl="kaldi_compatible"`),
  `ast_kaldi_fbank` with `waveform_length`-masked DC removal and `valid_frames` zero-masking, target-length pad/crop
  (`1024`/`512`/`128` frames), AST normalization `(x - mean) / (std * 2)`, `btf` layout.

- **PANNs Cnn14 (`panns_frontend`):** `16 kHz` (`512/160`, `50..8000 Hz`) or `32 kHz` (`1024/320`, `50..14000 Hz`),
  `center=True`, 64 Slaney mel bins (`mel_scale="slaney"`, `mel_norm="slaney"`, `filterbank_impl="slaney"`), dB
  compression, `btf` layout. The
  [upstream Cnn14](https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/pytorch/models.py) accepts
  waveforms: pass xylax features at its post-logmel boundary (add the channel axis), or feed the waveform to the
  complete model.

- **Native DCASE (`dcase2025_task1_native_44k_1s`):** Preserves `44.1 kHz` audio (`soxr` resampler when inputs differ),
  128 HTK mel bins (`n_fft=2048`, `hop_length=320`, `f_max=14000 Hz`), avoiding empty low-frequency bands, `btf` layout,
  `output_key="inputs"`, `compatibility_status="declared"` (hash- and shape-pinned, not external-oracle certified).

- **[Whisper](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/audio.py):** mono
  16 kHz, 400-sample periodic Hann, 160 hop, final centered frame discarded before the 80 dB clip-relative floor.
  Encoder output is `[B,80,3000]` or `[B,128,3000]` (large-v3 family). Long-recording chunking, transcript/token targets
  and timestamps are caller-owned.

- **[BEATs](https://github.com/microsoft/unilm/blob/5bdcf477f4d05b495e0512503b7d5692ab1e4568/beats/BEATs.py):**
  unit-scale PCM multiplied by 32768, 25 ms Povey window / 10 ms hop, 128-bin Kaldi fbank and
  `(x - 15.41663) / (2 * 6.55582)`. A fixed 10 s clip emits `[B,998,128]`; checkpoint tokenization and masking are
  model-side.

For AST Speech Commands use `SPEECH_COMMANDS_35` from `xylax.acoustic.presets`
([checkpoint index CSV](https://github.com/YuanGongND/ast/blob/31088be8a3f6ef96416145c4b8d43c81f99eba7a/egs/speechcommands/data/speechcommands_class_labels_indices.csv)),
not alphabetic word order. Multi-hot AudioSet records may contain different numbers of integer tags; no manual padding
is needed. `AudioPreset.replace(input_duration=...)` updates the crop/pad window; checkpoint-specific explicit frame
targets remain fixed.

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
- `pipeline` (`spec_type`, `preset_hash`, canonical `spec` dict, plus optional `resolved_artifacts` when non-empty — for
  example resolved tokenizer SHA-256 and vocab metadata),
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
