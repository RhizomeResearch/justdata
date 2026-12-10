# Multimodal Vision+Text Pipelines

`xylax.multimodal` composes `xylax.vision` (`VisionClassificationSpec`) and `xylax.text` (`TextSpec`) directly inside
one `VisionTextSpec`, sharing unified input-key selection, caching, replay, 4-device sharding, and `ExecutedConfig`
provenance with zero duplicated image code.

Install both modality extras:

```bash
pip install "xylax[vision,text]"
```

For dataset recipes (`MM-IMDb 2.0/1.0`, `ArxivCap-60k`, `BIOMEDICA-15k`), see [datasets.md](datasets.md) and
[presets.md](presets.md); the runnable example is
[`examples/multimodal/vision_text_benchmarks.py`](../examples/multimodal/vision_text_benchmarks.py).

______________________________________________________________________

## 1. Canonical multimodal schema

`xylax.multimodal.schema` emits flat static keys on both host and device:

| Key              | Host dtype / shape              | Device dtype / shape                                               |
| :--------------- | :------------------------------ | :----------------------------------------------------------------- |
| `image`          | `uint8 [B, H, W, 3]`            | `float32 [B, 3, H, W]` (NCHW) or `[B, H, W, 3]`                    |
| `input_ids`      | `int32 [B, L]`                  | `int32 [B, L]`                                                     |
| `attention_mask` | `bool [B, L]`                   | `bool [B, L]`                                                      |
| `token_type_ids` | `int32 [B, L]` (optional)       | `int32 [B, L]` (when `text.emit_token_type_ids=True`)              |
| `label`          | `int64 [B]` or `float32 [B, C]` | `int64 [B]` or `float32 [B, C]` (optional when `labeled=False`)    |
| `metadata`       | Nested metadata dict            | Numeric-only metadata (raw `text`/`text_pair` excluded by default) |

Every batch also carries the standard coordinates (`padding_mask`, `global_record_index`, `epoch`, `view`,
`batch_index`).

______________________________________________________________________

## 2. `VisionTextSpec`: presets, `from_branches`, and `with_tokenizer`

Built-in multimodal presets cover both supervised fusion and contrastive vision-language backbones:

- `multimodal_fusion_224`: `transfer_224` vision + 512-token `head_tail` text (task template; supply tokenizer via
  `.with_tokenizer(...)`).
- `clip_224`: `clip_image_224` (`CLIP_NORM`) + `openai/clip-vit-base-patch32` (`max_length=77`, `pad_token_id=49407`,
  `multi_text_policy="random_train_first_eval"`), golden-certified against `transformers.CLIPTokenizerFast`.
- `siglip2_224`: 224 px bilinear direct resize (`SIGLIP_NORM`) + `google/siglip2-base-patch16-224` (`max_length=64`,
  `lowercase=True`, `pad_token_id=0`), golden-certified against `transformers.AutoTokenizer`.
- `biomedclip_224`: `clip_image_224` (`CLIP_NORM`) + `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`
  (`max_length=256`), golden-certified against `open_clip`.

Compose any `VisionClassificationSpec` and `TextSpec` (or preset names) via `VisionTextSpec.from_branches(...)`, which
automatically resets unimodal label, mixing, and repeat settings on both branches and places target configuration on
`VisionTextSpec`:

```python
import xylax.multimodal  # noqa: F401
import xylax.text  # noqa: F401
import xylax.vision  # noqa: F401
from xylax.multimodal import VisionTextSpec
from xylax.text import TokenizerConfig

spec = VisionTextSpec.from_branches(
    "transfer_224",
    "text_multilabel_512",
    labeled=True,
    label_mode="multi_label",
    num_classes=23,
).with_tokenizer(
    TokenizerConfig.from_hf(
        "answerdotai/ModernBERT-base",
        revision="8949b909ec900327062f0ebf497f51aef5e6f0c8",
    )
)
```

Branch constraints:

- `vision` must be label-free, mixing-free, repeat-free (`num_repeats=1`), and single-view (`eval_view_config` with
  `num_views == 1` is supported and preserves `view_descriptors` + `view_metadata`).
- `text` must be label-free (`labeled=False`, `num_classes=None`, `label_smoothing=0.0`).
- Calling `spec.with_tokenizer(...)` updates `spec.text.tokenizer` cleanly without touching `spec.vision`.

______________________________________________________________________

## 3. Caching, `/dev/shm`, and performance guidance

- **Training with compressed JPEGs:** Leave `cache=None` when streaming local NVMe JPEGs during training. Because
  stochastic vision crops force `CachePolicy(cutpoint="auto")` to `"host_preprocessed"`, caching during training stores
  uncompressed `uint8 [H, W, 3]` decoded bitmaps (~5–20× JPEG size) alongside compact token IDs.
- **Deterministic evaluation caching:** In `mode="eval"`, `CachePolicy(cutpoint="auto")` selects `"host_ready"` and
  caches final resized images and packed token IDs together for fast repeated evaluation.
- **Docker `/dev/shm` sizing:** At `224 px`, `global_batch_size=64`, `max_length <= 512`, `num_workers=4`, and
  `per_worker_buffer_size=2`, multimodal host batches require `~74 MiB` of `/dev/shm` (above Docker's `64 MiB` default).
  Pass `--shm-size=256m` (or larger) to Docker, or lower `per_worker_buffer_size` / `num_workers`.
- **Unmapped auxiliary prose columns:** `xylax.sources` automatically excludes `"text"`, `"text_pair"`, and any column
  mapped to them via `columns={"text": ...}` from default metadata. If a scientific table has extra raw text columns
  (for example `abstract` or `ocr_text`), pass an explicit scalar `metadata_columns=[...]` list so those columns stay
  out of `metadata.arrow` and `MetadataSidecar`.

______________________________________________________________________

## 4. Quickstart examples

### Multi-label fusion on `MM-IMDb 2.0` (`from_mm_imdb`)

```python
import xylax
import xylax.multimodal  # noqa: F401
from xylax.core import LoaderOptions
from xylax.multimodal import VisionTextSpec, from_mm_imdb
from xylax.text import TokenizerConfig

train_source = from_mm_imdb("/data/mmimdb_v2", split="train", version="auto")
base = VisionTextSpec.from_preset("multimodal_fusion_224")
tok_cfg = TokenizerConfig.from_hf(
    "answerdotai/ModernBERT-base",
    revision="8949b909ec900327062f0ebf497f51aef5e6f0c8",
)
spec = base.replace(
    text=base.text.replace(
        tokenizer=tok_cfg,
        multi_text_policy="random_train_first_eval",
    ),
    label_mode="multi_label",
    num_classes=23,
)
bundle = xylax.load(
    train_source,
    spec,
    loader_options=LoaderOptions(global_batch_size=32, mode="train", seed=0),
)
with bundle.iter_ready(epoch=0) as batches:
    batch = next(iter(batches))
    # batch["image"]:          float32 [32, 3, 224, 224]
    # batch["input_ids"]:      int32   [32, 512]
    # batch["attention_mask"]: bool    [32, 512]
    # batch["label"]:          float32 [32, 23]
```

### Contrastive image-caption training (`clip_224` / `siglip2_224`)

```python
import xylax
import xylax.multimodal  # noqa: F401
from xylax.core import LoaderOptions
from xylax.multimodal import VisionTextSpec
from xylax.sources import from_manifest

source = from_manifest(
    "/data/captions/train.jsonl",
    format="jsonl",
    split_column=None,
    path_columns=("image_path",),
    columns={"image": "image_path", "text": "captions"},
    # dataset, split, and example_id are always attached automatically; pass []
    # (or explicit scalar column names) to omit any extra manifest columns.
    metadata_columns=[],
)
bundle = xylax.load(
    source,
    VisionTextSpec.from_preset("clip_224"),
    loader_options=LoaderOptions(global_batch_size=64, mode="train", seed=0),
)
```
