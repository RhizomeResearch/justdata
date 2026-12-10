# Text Pipelines

`xylax.text` is the standalone text modality package for Grain + NumPy host tokenization, windowing, and static-shape
padding paired with pure-JAX device label preparation — with **zero `PIL`, `cv2`, `soundfile`, `transformers`,
`sentencepiece`, `torch`, or `tensorflow`** in `xylax[text]`. Pre-tokenized pipelines (`TokenizerConfig.pretokenized`)
run in base `xylax` with zero optional extras.

Install the standalone text extra:

```bash
pip install "xylax[text]"
```

For dataset recipes (`UK-LEX`, `DeBERTa-v3`, `EmbeddingGemma`), see [datasets.md](datasets.md) and
[presets.md](presets.md); the runnable example is
[`examples/text/uk_lex_and_text_classification.py`](../examples/text/uk_lex_and_text_classification.py).

______________________________________________________________________

## 1. Canonical text schema

Raw, host, and device text samples use flat static keys (`xylax.text.schema`):

| Key              | Meaning                                                                                                                  |
| :--------------- | :----------------------------------------------------------------------------------------------------------------------- |
| `text`           | Raw input `str` or non-empty `list[str]` / `tuple[str, ...]` (consumed in `HostStage.preprocess`, never sent H2D).       |
| `text_pair`      | Optional second `str` segment when `TextSpec.text_pair=True` (consumed in `HostStage.preprocess`).                       |
| `input_ids`      | Static `int32 [B, L]` right-padded with `pad_token_id`. Also accepted as unpadded input for `pretokenized`.              |
| `attention_mask` | Static `bool [B, L]` (`True` on content + special tokens, `False` on right-padding).                                     |
| `token_type_ids` | Optional static `int32 [B, L]` emitted only when `TextSpec.emit_token_type_ids=True`.                                    |
| `label`          | Optional target (`int64 [B]` sparse single-label, or `float32 [B, C]` multi-label / one-hot / smoothed).                 |
| `metadata`       | Optional nested metadata (`dataset`, `split`, `example_id`, scalar columns; raw `text`/`text_pair` excluded by default). |

Every batched `PipelineBundle` element also carries `padding_mask`, `global_record_index`, `epoch`, `view`, and
`batch_index`.

______________________________________________________________________

## 2. `TokenizerConfig` and cryptographic provenance

`TokenizerConfig` (`xylax.text`) is a frozen, JSON-round-trippable config with three tagged constructors:

```python
from xylax.text import TokenizerConfig

# 1. Pinned Hugging Face tokenizer.json (+ optional sibling tokenizer_config.json)
hf_tok = TokenizerConfig.from_hf(
    "answerdotai/ModernBERT-base",
    revision="8949b909ec900327062f0ebf497f51aef5e6f0c8",
)

# 2. Local tokenizer.json exported on disk (portable cache fingerprint; no absolute path in provenance)
file_tok = TokenizerConfig.from_file("/data/tokenizers/tokenizer.json", lowercase=False)

# 3. Zero-dependency pass-through for pre-tokenized IDs or custom wrap(..., adapter=...) tokenizers
pre_tok = TokenizerConfig.pretokenized(pad_token_id=0)
```

Key resolution and worker-safety guarantees:

- **Single main-process resolution:** `xylax.load(...)` calls `spec.resolve_artifacts(data_dir=...)` once in the main
  process into `<data_dir>/tokenizers` (default `~/.cache/xylax/tokenizers`). Pinned 40-hex commit SHAs already present
  in the cache resolve completely offline with zero network calls.
- **Cryptographic pinning:** The resolved `tokenizer.json` SHA-256 (and optional `tokenizer_config.json` SHA-256),
  `vocab_size`, `pad_token_id`, `lowercase`, and `add_special_tokens` are recorded in `ExecutedConfig`, `ReplayState`,
  host cache fingerprints, and the `[Artifacts]` block of `bundle.describe()`. Workers verify the SHA-256 on bounded
  file reads (`<= 128 MiB`) before loading `Tokenizer.from_buffer(raw)`.
- **Rayon threadpool clamping:** Spawned Grain workers unconditionally clamp `TOKENIZERS_PARALLELISM=false` and
  `RAYON_NUM_THREADS=1` before unpickling host ops, and Rust `Tokenizer` instances stay in a module-level per-PID cache
  so worker pickling stays fast and fork-safe.
- **Safety bounds:** Text ops enforce fixed caps of `MAX_TEXT_BYTES = 4 MiB` total UTF-8 per record and
  `MAX_TEXT_ITEMS = 64` for `list[str]` inputs, never logging raw prose on validation failures.

______________________________________________________________________

## 3. `TextSpec`: truncation, multi-text, pairs, and labels

`TextSpec` compiles into a JAX-free `HostStage` and a minimal pure-JAX `DeviceStage` (`PrepareLabelsOp` only when
single-label `one_hot_labels=True` or train `label_smoothing > 0.0`):

- **Truncation (`train_truncation`, `eval_truncation`, `head_ratio`):**
  - `"head"`: keeps leading content tokens while preserving trailing special tokens (`[SEP]`, `<eos>`).
  - `"head_tail"`: keeps `floor(budget * head_ratio)` leading tokens and the remaining `budget - head_len` trailing
    tokens, ideal for long documents such as legal statutes.
  - `"random_window"` (train only): samples a deterministic per-epoch `PCG64` window over full content tokens in
    `HostStage.augment` (skipping RNG draws when `len(content) <= budget`).
- **Multi-string inputs (`multi_text_policy`, `multi_text_separator`):**
  - `"first"` (default): selects the first string.
  - `"join"`: joins all strings with `multi_text_separator` (default `"\n\n"`).
  - `"random_train_first_eval"`: samples one candidate per epoch in `mode="train"` and deterministically selects the
    first candidate in `mode="eval"`.
- **Two-path numeric caching (`HOST_CUTPOINTS`):**
  - Deterministic pipelines (eval or deterministic train) emit static `input_ids`/`attention_mask` in
    `HostStage.preprocess` (`CachePolicy(cutpoint="auto")` selects `"host_ready"`).
  - Stochastic train pipelines (`random_window` or `random_train_first_eval`) tokenize once in `HostStage.preprocess`
    into numeric variable-length `int32` arrays (`_token_ids` or `(_flat_token_ids, _token_offsets)`) and slice windows
    in `HostStage.augment`, so `CachePolicy(cutpoint="auto")` caches tokenization once at `"host_preprocessed"` while
    keeping per-epoch randomness fresh.
- **Cross-encoder pairs (`text_pair=True`):** Encodes `(text, text_pair)` jointly under `longest_first` truncation,
  emitting `token_type_ids: int32 [B, L]` when `emit_token_type_ids=True`.
- **Multi-label supervision (`label_mode`, `multi_label_encoding`):**
  - `label_mode="single_label"` (default): integer scalars -> `int64 [B]` (or `float32 [B, C]` with
    `one_hot_labels=True` or train `label_smoothing > 0.0`).
  - `label_mode="multi_label"` with `multi_label_encoding="indices"` (default): scatters unique integer index lists
    (such as `[0, 14, 22]`) to `float32 [B, C]`.
  - `label_mode="multi_label"` with `multi_label_encoding="multi_hot"`: accepts exact-length `{0, 1}` integer, `bool`,
    or finite `[0.0, 1.0]` float vectors -> `float32 [B, C]`.

______________________________________________________________________

## 4. Quickstart examples

### Long-document multi-label classification (`UK-LEX` + `modernbert`)

```python
import xylax
import xylax.text  # noqa: F401
from xylax.core import CachePolicy, LoaderOptions
from xylax.text import TextSpec, from_uk_lex

source = from_uk_lex("/data/uklex", split="train", subset="uk_lex69")
spec = TextSpec.from_preset("modernbert").replace(
    max_length=8192,
    train_truncation="random_window",
    eval_truncation="head_tail",
    label_mode="multi_label",
    num_classes=69,
)
bundle = xylax.load(
    source,
    spec,
    loader_options=LoaderOptions(global_batch_size=32, mode="train", seed=0),
    cache=CachePolicy(
        "/nvme/cache/uklex_modernbert",
        max_bytes=16 * 1024**3,
        max_examples=100_000,
    ),
)
print(bundle.describe())
with bundle.iter_ready(epoch=0) as batches:
    batch = next(iter(batches))
    # batch["input_ids"]:      int32 [32, 8192]
    # batch["attention_mask"]: bool  [32, 8192]
    # batch["label"]:          float32 [32, 69]
```

### Cross-encoder pair classification (`text_pair_512`)

```python
import xylax
import xylax.text  # noqa: F401
from xylax.core import LoaderOptions
from xylax.sources import from_hf
from xylax.text import TextSpec, TokenizerConfig

source = from_hf(
    "nyu-mll/glue",
    config_name="mrpc",
    split="train",
    columns={"text": "sentence1", "text_pair": "sentence2", "label": "label"},
)
spec = TextSpec.from_preset("text_pair_512").replace(
    tokenizer=TokenizerConfig.from_hf(
        "answerdotai/ModernBERT-base",
        revision="8949b909ec900327062f0ebf497f51aef5e6f0c8",
    ),
    num_classes=2,
)
bundle = xylax.load(
    source,
    spec,
    loader_options=LoaderOptions(global_batch_size=32, mode="train", seed=0),
)
```

### Zero-dependency pre-tokenized pass-through (custom `sentencepiece` / `tiktoken`)

```python
import xylax
import xylax.text  # noqa: F401
from xylax.core import LoaderOptions
from xylax.sources import wrap
from xylax.text import TextSpec, TokenizerConfig

# Custom adapter returning unpadded integer input_ids + label
source = wrap(
    raw_records,
    adapter=my_sentencepiece_adapter,
    fingerprint="spm-v1-dataset-v1",
)
spec = TextSpec.from_preset("text_classification_512").replace(
    tokenizer=TokenizerConfig.pretokenized(pad_token_id=0),
    max_length=512,
    num_classes=4,
)
bundle = xylax.load(
    source,
    spec,
    loader_options=LoaderOptions(global_batch_size=32, mode="train", seed=0),
)
```
