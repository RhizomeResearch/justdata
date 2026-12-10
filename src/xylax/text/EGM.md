# `xylax.text`

## Overview

Standalone text modality package providing the canonical text sample schema, JAX-free declarative `TokenizerConfig` and
`TextSpec` pipeline compiler, 4 built-in presets (3 tokenizer-free task templates and `modernbert`), `UK-LEX` dataset
registration, and a strict host boundary (`./host/EGM.md`). Standalone tokenization runs on the optional `xylax[text]`
extra (`tokenizers>=0.22.2`, `huggingface-hub>=1.0`), while `TokenizerConfig.pretokenized(...)` runs in base `xylax`
with zero optional extras. `xylax.text` introduces no `*.device` subpackage: device label preparation reuses
`xylax.jax.mixing.PrepareLabelsOp` lazily inside `TextSpec.compile_with_artifacts(...)`.

## Interface

- **Package Entry (`__init__.py`)**: Eagerly imports JAX-free `datasets`, `presets`, `schema`, and `specs` (registering
  `uk_lex` and the 4 built-in text presets) and re-exports the schema constants, `TextSample`, `TokenizerConfig`,
  `TextSpec`, and text `Literal` aliases. Lazily exposes `host` and `[host/sources/uk_lex.py:from_uk_lex]` via PEP 562
  `xylax._lazy.bind_lazy_exports`.
- **Canonical Schema (`schema.py`)**: Key constants (`TEXT`, `TEXT_PAIR`, `INPUT_IDS`, `ATTENTION_MASK`,
  `TOKEN_TYPE_IDS`, `LABEL`, `METADATA`) and `[schema.py:TextSample]` TypedDict.
- **Declarative Configs & Compiler (`specs.py`)**:
  - Single-source `Literal` aliases `[specs.py:TokenizerSourceKind]`, `[specs.py:TextTruncationMode]`,
    `[specs.py:TextEvalTruncationMode]`, and `[specs.py:MultiTextPolicy]`.
  - `[specs.py:TokenizerConfig]` (`_SerializableConfig` subclass) with tagged constructors
    `from_file(path, *, pad_token_id=None, lowercase=False, add_special_tokens=True)`,
    `from_hf(repo_id, *, revision=None, filename="tokenizer.json", ...)`, and `pretokenized(*, pad_token_id=0)`.
    Validates `0 <= pad_token_id <= 2**31 - 1`, forbids mixed-mode fields, and rejects absolute paths, `..`, `\`, or
    `\x00` in `filename`.
  - `[specs.py:TextSpec]` (`PipelineSpec` subclass) validating `tokenizer` via `xylax.core.specs._coerce_nested_config`
    and delegating 7-field label validation/compilation to
    `xylax.core.labels.{validate_label_spec_fields,compile_label_contract}`:
    - `resolve_artifacts(*, data_dir=None)` fails fast naming `spec.replace(tokenizer=...)` when `tokenizer is None`,
      returns empty `ResolvedArtifacts()` immediately for `kind == "pretokenized"`, and otherwise delegates lazily to
      `xylax.text.host.tokenizer.resolve_tokenizer`.
    - `compile_with_artifacts(mode, *, artifacts, start_cutpoint=None, ...)` compiles Path A (deterministic: eval or
      deterministic train via `TokenizeAndPackTextOp` / `PackPretokenizedTextOp`) or Path B (stochastic train with
      `train_truncation="random_window"` or `multi_text_policy="random_train_first_eval"` via numeric-only
      `TokenizeUnwindowedTextOp` / `PackPretokenizedTextOp` in `HostStage.preprocess` + `SampleWindowAndFrameOp` in
      `HostStage.augment`) across `start_cutpoint in (None, *HOST_CUTPOINTS)`, attaching `DeviceStage` with optional
      `PrepareLabelsOp`, `supported_cutpoints=HOST_CUTPOINTS`, `num_repeats=1`, `layout=None`, and
      `resolved_artifacts=artifacts.provenance`.
    - `compile(...)` delegates to `compile_with_artifacts(..., artifacts=self.resolve_artifacts(data_dir=None))`.
    - `backend_versions()` reads installed `tokenizers` (and `huggingface-hub` for `kind == "hf"`) via
      `importlib.metadata` without importing native libraries, returning `{}` for `pretokenized` / `None`.
- **Presets & Datasets (`presets.py`, `datasets.py`)**:
  - Registers 4 presets in `PRESET_REGISTRY`: `text_classification_512`, `text_multilabel_512`, `text_pair_512`, and
    `modernbert` (`answerdotai/ModernBERT-base` at pinned SHA `8949b909ec900327062f0ebf497f51aef5e6f0c8`).
  - Registers
    `DatasetInfo("uk_lex", "text", "multi_label_classification", "modernbert", builder="xylax.text.datasets.from_uk_lex")`
    in `DATASET_REGISTRY`, calls `xylax.sources.uris.register_builtin_uri_loaders()`, and lazily exports `from_uk_lex`.
- **Subdirectories**:
  - `./host/EGM.md`: Main-process tokenizer resolver, per-PID buffer cache, text host transforms, and `from_uk_lex`.

## Invariants

- **Strict Import Firewall**: Importing `xylax.text` (including `schema`, `specs`, `presets`, `datasets`) never imports
  `jax`, `jaxlib`, `scipy`, `grain`, `tokenizers`, `huggingface_hub`, `transformers`, `PIL`, `cv2`, `soundfile`, `soxr`,
  `torch`, `tensorflow`, or `xylax.text.host`. `xylax.text` never imports `xylax.vision`, `xylax.acoustic`, or
  `xylax.multimodal`.
- **Static Batch Contract**: Host and device schemas always emit flat `input_ids: int32[B, L]`,
  `attention_mask: bool[B, L]`, optional `token_type_ids: int32[B, L]` (`emit_token_type_ids=True`), and optional
  `label` (`int64[B]` or `float32[B, C]`).
- **Two-Path Numeric Cutpoints**: Both Path A and Path B emit numeric-only leaves at `"host_preprocessed"` (Path B emits
  `(_flat_token_ids, _token_offsets)` for `random_train_first_eval` or `_token_ids` + optional `_token_type_ids` for
  `random_window`), ensuring `CachePolicy(cutpoint="auto")` works with Arrow IPC without storing raw strings.
- **Cross-Field Validation**: `text_pair=True` requires `train_truncation="head"`, `eval_truncation="head"`,
  `multi_text_policy="first"`, and non-`pretokenized` tokenizer; `pretokenized` requires `multi_text_policy="first"`;
  `label_smoothing` is forbidden `> 0.0` for `multi_label` and disabled in `mode="eval"`.

## Side Effects

- Importing `xylax.text` registers `uk_lex`, the 4 built-in text presets, and shared `hf:`/`tfds:` URI loaders in
  process-global `xylax.core` registries.
- Calling `resolve_artifacts()` on `kind == "hf"` may download pinned tokenizer files into
  `source_cache_dir(data_dir, "tokenizers")`. Calling `compile()` / `compile_with_artifacts()` lazily imports
  `xylax.text.host` and `xylax.jax.{stages,mixing}`.

## Verification

- Unit, preset, provenance, worker-clamping, and `UK-LEX` source tests:
  `uv run pytest tests/text/ tests/test_import_firewall.py tests/test_registry.py`
- Opt-in golden tokenizer parity & policy suite:
  `uv run pytest -o addopts= -m golden tests/text/golden/test_tokenizer_golden.py`
