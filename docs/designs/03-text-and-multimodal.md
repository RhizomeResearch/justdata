# Text (`xylax.text`) and Multimodal Vision+Text (`xylax.multimodal`) Pipelines

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-09 (implemented 2026-12-10)

______________________________________________________________________

## Overview

`xylax` v2.0 provides Grain-hosted, pure-JAX-device data pipelines for computer vision (`xylax.vision`) and acoustics
(`xylax.acoustic`) with zero TensorFlow, PyTorch, or SciPy direct dependencies, deterministic coordinate-addressed PRNG
(`PCG64` on host, Threefry on device), static-shaped numeric Host-to-Device (H2D) payloads, Arrow IPC stage caching, and
committed-batch `ReplayState` (defined in [01-architecture.md](./01-architecture.md)).

This design extends `xylax` with two layered modality packages—`xylax.text` (standalone text pipelines behind an
optional `xylax[text]` extra, plus zero-dependency pre-tokenized pass-through) and `xylax.multimodal` (image+text
pipelines composing `xylax.vision` and `xylax.text` directly)—alongside targeted core and source-layer prerequisites.
The API targets arbitrary user text and multimodal datasets and is documented and verified offline against four temporal
multi-label benchmarks (`UK-LEX`, `MM-IMDb 2.0`, `ArxivCap-60k`, and `BIOMEDICA-15k`) plus standard contrastive and
encoder model families (`ModernBERT`, `CLIP`, `SigLIP 2`, and `BiomedCLIP`).

Per-module symbols, internal invariants, and verification commands live in the directory blueprints:
[`src/xylax/EGM.md`](../../src/xylax/EGM.md), [`src/xylax/core/EGM.md`](../../src/xylax/core/EGM.md),
[`src/xylax/sources/EGM.md`](../../src/xylax/sources/EGM.md), [`src/xylax/jax/EGM.md`](../../src/xylax/jax/EGM.md),
[`src/xylax/text/EGM.md`](../../src/xylax/text/EGM.md),
[`src/xylax/text/host/EGM.md`](../../src/xylax/text/host/EGM.md),
[`src/xylax/text/host/sources/EGM.md`](../../src/xylax/text/host/sources/EGM.md),
[`src/xylax/multimodal/EGM.md`](../../src/xylax/multimodal/EGM.md), and
[`src/xylax/multimodal/host/sources/EGM.md`](../../src/xylax/multimodal/host/sources/EGM.md).

## The Problem

Users training JAX and Equinox models (including downstream training libraries such as `Equimo` and `rollfast`) on text
or image+text workloads previously had to leave `xylax` or write ad-hoc glue around it, hitting six structural barriers
in the initial v2.0.0 codebase:

1. **No text tokenization, windowing, or static-shape batching layer:** `xylax.jax.prefetch` rejects strings, bytes, and
   object arrays at the H2D boundary, and [presets.md](../presets.md)'s `clip_image_224` preset left text tokenization
   and pairing external. Callers had to hand-roll tokenizers, truncation/windowing for long documents (e.g.,
   2,000–10,000+ token legal statutes in `UK-LEX`), multi-string caption/plot selection (`MM-IMDb`, COCO), and
   `int32`/`bool` padding without breaking XLA static shapes or oversubscribing Rust Rayon threadpools inside spawned
   Grain workers.
1. **No multimodal composition without duplicating vision code:** `xylax.vision` and `xylax.acoustic` were isolated
   sibling packages with `Modality = Literal["vision", "acoustic"]`. Building an image+text pipeline forced callers
   either to copy vision's decode/crop/RandAugment/normalize stages or to stitch two disconnected iterators
   manually—breaking unified `SelectInputKeys`, `CachePolicy`, `ReplayState`, and `ExecutedConfig` provenance.
1. **Silent full-text metadata bloat in `xylax.sources`:** `resolve_metadata_columns()` auto-retained every scalar
   `string` / `large_string` column when `metadata_columns=None`, duplicating full documents into
   `sample["metadata"]["text"]`, `metadata.arrow`, and `MetadataSidecar`.
1. **Fragmented multi-label target ingestion:** `from_manifest(..., format="jsonl", class_to_index=...)` rejected JSONL
   multi-label string lists, vision and acoustic host normalizers did not share an unambiguous `indices` vs. `multi_hot`
   contract, and `PrepareLabelsOp` sat inside `xylax.vision.device.mixing` where a standalone text package could not
   import it.
1. **Missing provenance and storage boundaries for external tokenizers and stochastic text:** `ExecutedConfig.from_v2()`
   snapshotted `spec.to_dict()` rather than resolved compile-time artifacts, and `ArrowRecordWriter` forbids string
   leaves at the `"host_preprocessed"` cache cutpoint.
1. **Multi-worker RAM amplification on large local JSONL manifests:** Loading a `~250 MiB` JSONL corpus such as `UK-LEX`
   into an in-memory `TabularRecordSource` duplicated `~1.0 GiB` across 4 spawned Grain workers.

**Solution:** Add `xylax.text` (`xylax[text]` using standalone Rust `tokenizers` + `huggingface-hub>=1.0`) and a thin
`xylax.multimodal` package whose `VisionTextSpec` composes `VisionClassificationSpec(labeled=False)` and
`TextSpec(labeled=False)` directly—requiring zero edits to `VisionClassificationSpec` fields or pinned hashes and no new
`*.device` subpackages. Unlock both modalities with six core/sources prerequisites: leaf-level text-column metadata
exclusion, lazy byte-offset JSONL + multi-label `class_to_index` in `from_manifest`, shared host
`NormalizeLabelTransform` (`multi_label_encoding="indices" | "multi_hot"`) + pure-JAX `PrepareLabelsOp` in
`xylax.jax.mixing`, typed `ResolvedArtifacts` + `PipelineSpec.compile_with_artifacts`, per-transform worker preflight
with Rayon clamping, and a `CorruptionModality` split.

## Goals

- **Standalone `xylax.text` with strict dependency isolation:** Install `xylax[text]` (`tokenizers>=0.22.2`,
  `huggingface-hub>=1.0`) and execute text pipelines with zero `PIL`, `cv2`, `soundfile`, `soxr`, `transformers`,
  `sentencepiece`, `torch`, or `tensorflow` imports—and zero `scipy` imports in `xylax.text` source modules, eager
  `import xylax.text`, `xylax.text.host`, or spawned Grain workers. Run `TokenizerConfig.pretokenized` pipelines in base
  `xylax` with zero optional extras installed.
- **Zero-duplication `xylax.multimodal` composition and vision backward compatibility:** Compose
  `VisionClassificationSpec(labeled=False)` and `TextSpec(labeled=False)` inside `VisionTextSpec` (with
  `VisionTextSpec.from_branches(...)`) while keeping all 40 existing vision `preset_hash()` digests, `DecodeVisionImage`
  cache fingerprints, and vision/acoustic `ExecutedConfig.sha256()` digests bit-identical.
- **Static-shape, bandwidth-compact, cache-safe execution:** Emit flat numeric batches (`input_ids: int32[B, L]`,
  `attention_mask: bool[B, L]`, optional `token_type_ids: int32[B, L]`, plus `image` and `label`) with
  1-record-to-1-slot addressing compatible with Feistel shuffling, `ReplayState`, `MetadataSidecar`,
  single-XLA-compilation (`_cache_size() == 1`), and numeric-only `"host_preprocessed"` / `"host_ready"` Arrow IPC
  caching (`HOST_CUTPOINTS`).
- **Cryptographic tokenizer provenance and worker safety:** Keep `TokenizerConfig` (`from_file`, `from_hf`,
  `pretokenized`) JSON-round-trippable and offline-constructible; resolve external `tokenizer.json` (+ optional sibling
  `tokenizer_config.json`) once per `load()` in the main process; pin resolved byte SHA-256 into `ExecutedConfig`,
  `ReplayState`, host cache fingerprints, and `PipelineBundle.describe()`; clamp Rust Rayon threadpools in workers;
  preflight sources and host transforms; and enforce fixed host untrusted byte caps.
- **Shared multi-label supervision and leak-free metadata defaults:** Exclude canonical and `columns`-mapped text keys
  from default `metadata_columns=None` auto-retention across all six columnar leaf builders; support JSONL `list[str]` +
  `class_to_index` in `from_manifest`; share `NormalizeLabelTransform` (`xylax.core.labels`) and `PrepareLabelsOp`
  (`xylax.jax.mixing`).
- **Reusable lazy JSONL indexing, reference benchmarks, and golden-verified presets:** Add memory-bounded byte-offset
  JSONL support (`LazyJsonlRecordSource`, `in_memory="auto"`) to `xylax.sources.from_manifest`; ship `from_uk_lex` and
  `from_mm_imdb`; document and test generic-loader recipes for `ArxivCap-60k` and `BIOMEDICA-15k`; ship 8 built-in
  presets (4 tokenizer-free task templates and 4 ungated, pinned-SHA model-family presets certified against checked-in
  `[golden]` token-ID parity fixtures); and document standalone recipes for gated `EmbeddingGemma` and SentencePiece
  `DeBERTa-v3`.
- **Cross-modal parity and CI verification:** Pass 4-tier acyclic import firewall tests, Ruff `TID251`, `ty check src/`,
  fresh-venv `[text]` and base packaging probes, and 4-device sharding/cache/replay/sidecar parity tests across
  `("vision", "acoustic", "text", "multimodal")`.

## Non-Goals

- **Variable-shape batching or multi-document packing:** No dynamic per-batch sequence padding, no multi-document
  sequence packing, no variable-patch-count vision resizing (SigLIP 2 NaFlex), no `[B, K, L]` multi-chunk evaluation,
  and no static length-bucket text evaluation (`load_bucketed_text_eval` is deferred as a non-breaking follow-up).
- **Generative LM, MLM, or prompt templating in v1:** No autoregressive causal LM / captioning next-token targets, no
  masked language modeling (`MLM`), no multi-turn interleaved VLM chat templates, no `prompt_prefix` templating, and no
  `tail` truncation mode in `TextSpec`.
- **Missing-modality placeholders and data-loader modality/token dropout in v1:** Pipelines fail closed on missing
  required inputs; callers filter incomplete records via `MetadataFilter` and run modality dropout on post-encoder
  embeddings in model code.
- **Live Python `Tokenizer` objects inside `TokenizerConfig`:** Callers needing custom Python tokenizers
  (`sentencepiece` `.model`, `tiktoken`, etc.) tokenize via `xylax.sources.wrap(..., adapter=..., fingerprint=...)` +
  `TokenizerConfig.pretokenized(...)`.
- **Text or multimodal corruption suites:** Corruption registries remain scoped to
  `CorruptionModality = Literal["vision", "acoustic"]`.
- **Upstream dataset curation, scraping, or paper-specific private splits:** No 6.4M `ArxivCap` or 24M `BIOMEDICA`
  subsampling pipelines, no Zenodo/Google Drive downloaders inside `from_uk_lex` or `from_mm_imdb`
  ([02-sources.md](./02-sources.md) §6), and no private holdout split generators beyond upstream splits.
- **Forbidden runtime dependencies in base `xylax` and `xylax[text]`:** Zero `transformers`, `sentencepiece`, `torch`,
  `tensorflow`, or direct `scipy` dependencies in base `xylax` or `xylax[text]` (reference packages used to regenerate
  `[golden]` token-ID fixtures stay confined to the isolated PEP 723 script).

## Open Questions (Resolved)

- **Typed `ResolvedArtifacts` + concrete `PipelineSpec.compile_with_artifacts(...)`:** Base `PipelineSpec` adds frozen
  `ResolvedArtifacts(provenance, runtime)`, concrete no-op `resolve_artifacts(*, data_dir=None)`, and concrete
  `compile_with_artifacts(...)` defaulting to `self.compile(...)`, keeping abstract 4-parameter `PipelineSpec.compile`
  backward-compatible across all existing and third-party specs.
- **Canonical upstream `DATASET_REGISTRY` names:** `"arxivcap"` and `"biomedica"` register with `builder=None` and
  `default_preset="biomedclip_224"`, matching `audioset`; [datasets.md](../datasets.md) documents the `ArxivCap-60k` (96
  classes) and `BIOMEDICA-15k` (64 classes) generic-loader recipes.
- **`from_uk_lex` split surface:** Matches upstream Zenodo `6355465` chronological splits (`"train"`, `"val"`, `"test"`,
  `"all"`) with an optional `years: Sequence[int] | None = None` filter and scalar `year` metadata.

## Critical User Journeys (CUJs)

### CUJ 1: Long-Document Multi-Label Text Training, Caching, and Replay on UK-LEX (`xylax[text]`)

- **Given:** A user installs `xylax[text]` and downloads `uk-lex69.jsonl` (Zenodo `6355465`, `~250 MiB`) locally.
- **When:** The user builds `from_uk_lex(root, subset="uk_lex69", split="train")`, loads it with
  `TextSpec.from_preset("modernbert").replace(max_length=8192, label_mode="multi_label", num_classes=69, train_truncation="random_window", eval_truncation="head_tail")`,
  and attaches `MetadataFilter`, `CachePolicy`, and `load_replay_epoch(...)`.
- **Then:** `from_uk_lex` delegates to lazy byte-offset `from_manifest(..., in_memory="auto")`, keeping raw statute
  prose out of `metadata.arrow` / `MetadataSidecar` and keeping worker pickle size constant with prose length; tokenizer
  SHA-256 enters `ExecutedConfig`, `ReplayState`, cache fingerprints, and `bundle.describe()`;
  `CachePolicy(cutpoint="auto")` caches numeric unwindowed IDs at `"host_preprocessed"`; and JAX receives
  `int32[B, 8192]`, `bool[B, 8192]`, and `float32[B, 69]` with one XLA compilation and deterministic mid-epoch resume.

### CUJ 2: Multimodal Multi-Label Classification on MM-IMDb 2.0 (`xylax[vision,text]`)

- **Given:** A user installs `xylax[vision,text]` and holds an extracted local MM-IMDb 2.0 or 1.0 release.
- **When:** The user calls `from_mm_imdb(root, split="train")` and loads it with
  `VisionTextSpec.from_preset("multimodal_fusion_224").with_tokenizer(...).replace(num_classes=23, label_mode="multi_label")`
  (or `VisionTextSpec.from_branches("transfer_224", "text_multilabel_512", ...)`), optionally with
  `multi_text_policy="random_train_first_eval"`.
- **Then:** `from_mm_imdb` indexes poster paths, plot lists, 23-genre indices, and `year` without decoding JPEGs
  eagerly; `VisionTextSpec` reuses `xylax.vision`'s host/device image pipeline and `xylax.text`'s host tokenization; and
  device batches deliver flat static keys (`image`, `input_ids`, `attention_mask`, `label`) with zero vision
  duplication.

### CUJ 3: Generic-Loader Scientific Benchmarks (`ArxivCap-60k`, `BIOMEDICA-15k`) and Contrastive Presets

- **Given:** A user has a curated multimodal dataset on disk (JSONL/Arrow IPC + images) or on Hugging Face Hub.
- **When:** The user loads it via `from_manifest(..., class_to_index=...)`, `from_arrow(...)`, or `from_hf(...)` with
  `VisionTextSpec.from_preset("biomedclip_224")` (overriding `labeled=True, label_mode="multi_label", num_classes=96` or
  `64`), `"clip_224"`, or `"siglip2_224"`.
- **Then:** `from_manifest` maps multi-label JSONL string lists and activates lazy byte-offset reads for large
  manifests; text fields are excluded from default `metadata_columns=None` retention; and tokenizer resolution matches
  checked-in `[golden]` reference token IDs without `transformers` or `torch`.

### CUJ 4: Zero-Dependency Pre-Tokenized Pass-Through and Custom External Tokenizers (`DeBERTa-v3`, `tiktoken`)

- **Given:** A user runs base `xylax` with pre-tokenized records (`input_ids`) or a custom tokenizer attached via
  `xylax.sources.wrap(..., adapter=..., fingerprint=...)`.
- **When:** The user loads the source with `TextSpec(..., tokenizer=TokenizerConfig.pretokenized(pad_token_id=...))`.
- **Then:** Importing and running `xylax.text` never imports `tokenizers`, `huggingface_hub`, or `PIL`, while preserving
  validation, numeric windowing/padding, caching, replay, and worker preflight.

### CUJ 5: Cross-Encoder Pair Classification (`text_pair`) and Offline / Gated Local Tokenizers (`EmbeddingGemma`)

- **Given:** A user holds a paired-text dataset (`text`, `text_pair`, `label`) or a local `tokenizer.json` exported from
  a gated Hub model (`google/embeddinggemma-300m`).
- **When:** The user constructs
  `TextSpec.from_preset("text_pair_512").replace(tokenizer=TokenizerConfig.from_file(...))` (or
  `TokenizerConfig.from_hf(...)` with `HF_TOKEN`).
- **Then:** `text_pair` encodes both segments jointly under `longest_first` truncation emitting `input_ids`,
  `attention_mask`, and optional `token_type_ids`, with single-call main-process resolution and actionable `401`/`404`
  diagnostics.

______________________________________________________________________

## Architecture

### 1. Four-Tier Acyclic Package Topology & Import Firewall

`xylax` extends its strict one-way package DAG from two sibling modalities to three leaf modalities plus one composite
modality tier (`multimodal -> vision, text`), introducing no `*.device` subpackages for text or multimodal:

```mermaid
flowchart TD
    Core["xylax.core<br/>protocols, specs, labels, registry, executed_config, cache, engine"]
    Sources["xylax.sources<br/>_types, tabular (LazyJsonlRecordSource), arrow, hf, tfds, mapping"]
    Jax["xylax.jax<br/>loader, stages, prefetch, mixing (PrepareLabelsOp), etl, stats"]
    Vision["xylax.vision<br/>VisionClassificationSpec, CLIP_NORM, CorruptedVisionSpec"]
    Acoustic["xylax.acoustic<br/>AudioPreset, frontends, CorruptedAudio/SpectrogramSpec"]
    Text["xylax.text (xylax[text])<br/>schema, specs, presets, datasets, host (tokenizer, transforms, from_uk_lex)"]
    Multimodal["xylax.multimodal (xylax[vision,text])<br/>schema, specs (VisionTextSpec), presets (SIGLIP_NORM), datasets, host (from_mm_imdb)"]

    Sources --> Core
    Jax --> Core
    Jax --> Sources
    Vision --> Core
    Vision --> Sources
    Vision --> Jax
    Acoustic --> Core
    Acoustic --> Sources
    Acoustic --> Jax
    Text --> Core
    Text --> Sources
    Text --> Jax
    Multimodal --> Core
    Multimodal --> Sources
    Multimodal --> Jax
    Multimodal --> Vision
    Multimodal --> Text
```

Key boundaries (details in [`src/xylax/EGM.md`](../../src/xylax/EGM.md)):

- **Zero cross-leaf coupling & PEP 562 lazy facades:** `xylax.text` never imports `vision`, `acoustic`, `multimodal`, or
  image/audio libraries; `xylax.multimodal` composes only `vision` and `text`; eager imports keep `jax`, `jaxlib`,
  `scipy`, `grain`, `tokenizers`, `huggingface_hub`, `PIL`, `cv2`, `torch`, `tensorflow`, and `transformers` out of
  `sys.modules`.
- **Packaging (`pyproject.toml`):** Optional extra `text = ["tokenizers>=0.22.2", "huggingface-hub>=1.0"]` (no separate
  `[multimodal]` extra; multimodal installs `xylax[vision,text]`).
- **Worker & Rayon safety:** `_WorkerInitFn.__call__` unconditionally clamps `TOKENIZERS_PARALLELISM=false` and
  `RAYON_NUM_THREADS=1` before `assert_worker_isolation()`, while `tokenizers` stays strictly function-local inside
  `xylax.text.host.tokenizer`.

### 2. Core & Sources Prerequisites

Six modality-neutral foundations support text and multimodal without breaking existing vision or acoustic contracts:

1. **Modality & split taxonomy:** `CorruptionModality = Literal["vision", "acoustic"]` is split from
   `Modality = Literal["vision", "acoustic", "text", "multimodal"]`
   ([`src/xylax/core/EGM.md`](../../src/xylax/core/EGM.md)); `TrainValSplit`, `TrainTestSplit`, and `TrainValTestSplit`
   live in `xylax.sources._types` ([`src/xylax/sources/EGM.md`](../../src/xylax/sources/EGM.md)).
1. **Leaf-level text metadata exclusion:** `CANONICAL_TEXT_PAYLOAD_KEYS` (`"text"`, `"text_pair"`) and any source column
   mapped to them via `columns=` are excluded by default when `metadata_columns=None` across all six columnar leaf
   builders (`from_manifest`, `from_records`, `from_columns`, `from_arrow_table`, `from_arrow`, `from_hf`), while
   explicit `metadata_columns=[...]` overrides can opt columns back in
   ([`src/xylax/sources/EGM.md`](../../src/xylax/sources/EGM.md)).
1. **Lazy byte-offset JSONL & multi-label `class_to_index`:** `from_manifest(..., in_memory="auto")` switches JSONL
   files `>= 16 MiB` to sibling `LazyJsonlRecordSource` (single-pass bounded scan + `os.pread`, bit-identical
   `source_digest()` and `__getitem__` vs. `in_memory=True`), and JSONL `label_column` under `class_to_index` accepts
   `list<string>` ([`src/xylax/sources/EGM.md`](../../src/xylax/sources/EGM.md)).
1. **Shared host/device label contracts:** `xylax.core.labels.NormalizeLabelTransform`
   (`multi_label_encoding="indices" | "multi_hot"`) plus `validate_label_spec_fields` / `compile_label_contract`
   ([`src/xylax/core/EGM.md`](../../src/xylax/core/EGM.md)) pair with `xylax.jax.mixing.PrepareLabelsOp`
   ([`src/xylax/jax/EGM.md`](../../src/xylax/jax/EGM.md)).
1. **Main-process artifact resolution & provenance:** `ResolvedArtifacts(provenance, runtime)`,
   `PipelinePlan.resolved_artifacts`, `PipelineSpec.{resolve_artifacts,compile_with_artifacts}`, concrete wrapper
   passthroughs (`CorruptedVisionSpec`, `CorruptedAudioSpec`, `CorruptedSpectrogramSpec`), single-pass resolution +
   `[Artifacts]` rendering in `xylax.jax.loader`, and conditional `payload["pipeline"]["resolved_artifacts"]` omission
   in `ExecutedConfig` v2 ([`src/xylax/core/EGM.md`](../../src/xylax/core/EGM.md),
   [`src/xylax/jax/EGM.md`](../../src/xylax/jax/EGM.md)).
1. **Per-transform worker preflight:** `preflight_worker_source(...) -> int` and sibling
   `preflight_worker_transforms(...)` validate every host op individually and check cumulative worker spawn RAM across
   `iter_canonical_records`, `build_host_iterator`, `_bundle_from_setup`, and `load_bucketed_eval`
   ([`src/xylax/core/EGM.md`](../../src/xylax/core/EGM.md), [`src/xylax/vision/EGM.md`](../../src/xylax/vision/EGM.md)).

### 3. Standalone Text Pipeline (`xylax.text`)

Full symbol-level contracts live in [`src/xylax/text/EGM.md`](../../src/xylax/text/EGM.md),
[`src/xylax/text/host/EGM.md`](../../src/xylax/text/host/EGM.md), and
[`src/xylax/text/host/sources/EGM.md`](../../src/xylax/text/host/sources/EGM.md).

#### 3.1 `TokenizerConfig` & Main-Process Resolver

`TokenizerConfig` (`xylax.text.specs`) provides three tagged constructors (`from_file`, `from_hf`, `pretokenized`) with
strict mode-field validation, path-traversal guards on `filename`, and `0 <= pad_token_id <= 2**31 - 1`. Main-process
`resolve_tokenizer` resolves `"file"` / `"hf"` tokenizers into `source_cache_dir(data_dir, "tokenizers")` (probing
cached pinned 40-hex SHAs offline without network calls), loads optional companion `tokenizer_config.json`, strips
baked-in truncation/padding, verifies affine special-token framing + bidirectional `add_bos_token`/`add_eos_token`
reconciliation (or pair probing for `text_pair=True`), emits path-free `ResolvedArtifacts.provenance["tokenizer"]`, and
passes `_ResolvedTokenizerRuntime` privately in `ResolvedArtifacts.runtime`. Workers load verified buffer bytes
(`Tokenizer.from_buffer`) into a module-level per-PID immutable cache keyed by `(pid, sha256, max_length, strategy)`.

#### 3.2 `TextSpec`, Two-Path Numeric Compilation & Batch Contract

`TextSpec` (`xylax.text.specs`) is a flat frozen `PipelineSpec`:

| Field                         | Type / Default                                                  | Contract                                                                                           |
| :---------------------------- | :-------------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| `tokenizer`                   | `TokenizerConfig \| None = None`                                | Allowed `None` on task templates; resolve/compile fail fast naming `.replace(tokenizer=...)`.      |
| `max_length`                  | `int = 512`                                                     | `>= 4`; static sequence length `L` across all batches.                                             |
| `train_truncation`            | `Literal["head", "head_tail", "random_window"] = "head"`        | Must be `"head"` when `text_pair=True`.                                                            |
| `eval_truncation`             | `Literal["head", "head_tail"] = "head"`                         | Deterministic eval truncation; must be `"head"` when `text_pair=True`.                             |
| `head_ratio`                  | `float = 0.5`                                                   | Strict `(0.0, 1.0)`; `"head_tail"` keeps `floor(budget * head_ratio)` head tokens and tail rest.   |
| `text_pair`                   | `bool = False`                                                  | Joint `(text, text_pair)` encoding under `longest_first`; forbidden on `pretokenized`/`list[str]`. |
| `multi_text_policy`           | `Literal["first", "join", "random_train_first_eval"] = "first"` | Governs `list[str]` inputs; must be `"first"` when `text_pair=True` or `pretokenized`.             |
| `multi_text_separator`        | `str = "\n\n"`                                                  | Separator for `multi_text_policy="join"`.                                                          |
| `emit_token_type_ids`         | `bool = False`                                                  | Static schema switch controlling `token_type_ids: int32[B, L]`.                                    |
| `labeled`                     | `bool = True`                                                   | Includes `"label"` in accepted/required keys and batch schemas when `True`.                        |
| `label_mode`                  | `LabelMixMode = "single_label"`                                 | `"single_label"` or `"multi_label"` (rejects `"event_frames"`).                                    |
| `multi_label_encoding`        | `MultiLabelEncoding = "indices"`                                | `"indices"` or `"multi_hot"`; must be `"indices"` when `label_mode == "single_label"`.             |
| `num_classes`                 | `int \| None = None`                                            | Enforced `>= 1` at compile for `multi_label`, `one_hot_labels`, or train `label_smoothing > 0.0`.  |
| `one_hot_labels`              | `bool = False`                                                  | Converts sparse `single_label` `int64[B]` to `float32[B, C]` via `PrepareLabelsOp`.                |
| `label_smoothing`             | `float = 0.0`                                                   | `[0.0, 1.0)`; forbidden `> 0.0` for `multi_label`; disabled in `mode="eval"`.                      |
| `keep_hard_label_in_metadata` | `bool = True`                                                   | Preserves sparse `hard_label` metadata inside `PrepareLabelsOp`.                                   |

Canonical static batch leaves: `input_ids: int32[B, L]`, `attention_mask: bool[B, L]`, optional
`token_type_ids: int32[B, L]`, and optional `label` (`int64[B]` or `float32[B, C]`).

```text
Path A — Deterministic Text (eval mode, OR train without random_window / random_train_first_eval)
  HostStage.preprocess: SelectInputKeys ─► TokenizeAndPackTextOp (or PackPretokenizedTextOp) ─► NormalizeLabelTransform
  cutpoint="host_preprocessed" / "host_ready" (static numeric Arrow IPC)
  HostStage.augment = () ─► H2D ─► DeviceStage(() or (PrepareLabelsOp,))

Path B — Stochastic Text (train with random_window OR multi_text_policy="random_train_first_eval")
  HostStage.preprocess: SelectInputKeys ─► TokenizeUnwindowedTextOp (or PackPretokenizedTextOp) ─► NormalizeLabelTransform
                        [numeric-only (_flat_token_ids, _token_offsets) or _token_ids (+ optional _token_type_ids)]
  cutpoint="host_preprocessed" (numeric variable-length int32 Arrow IPC; caches tokenization once)
  HostStage.augment:    SampleWindowAndFrameOp (PCG64 RNG; pure-NumPy candidate/window slicing + framing)
  cutpoint="host_ready" ─► H2D ─► DeviceStage(() or (PrepareLabelsOp,))
```

#### 3.3 Built-In Text Presets & `from_uk_lex`

| Preset                    | `tokenizer`                                                                                                   | `max_length`                                             | Truncation / Pair                                     | Target Contract / Golden Oracle                                                                     |
| :------------------------ | :------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------- | :---------------------------------------------------- | :-------------------------------------------------------------------------------------------------- |
| `text_classification_512` | `None` (caller supplies via `.replace(tokenizer=...)`)                                                        | 512                                                      | `head` / `head`                                       | Single-label (`labeled=True`); task template                                                        |
| `text_multilabel_512`     | `None` (caller supplies)                                                                                      | 512                                                      | `head_tail` / `head_tail` (`head_ratio=0.5`)          | Multi-label (`num_classes` set via `.replace(num_classes=...)`); task template                      |
| `text_pair_512`           | `None` (caller supplies)                                                                                      | 512                                                      | `head` (`text_pair=True`, `emit_token_type_ids=True`) | Single-label; task template                                                                         |
| `modernbert`              | `TokenizerConfig.from_hf("answerdotai/ModernBERT-base", revision="8949b909ec900327062f0ebf497f51aef5e6f0c8")` | 512 (override `.replace(max_length=8192)` for long docs) | `head_tail` / `head_tail`                             | Single-label (`num_classes=None`; override for UK-LEX); golden oracle: `transformers.AutoTokenizer` |

`from_uk_lex(root, *, split="train", subset="uk_lex69", years=None, allow_symlinks=False)` reads user-downloaded Zenodo
`6355465` JSONL releases through lazy `from_manifest(..., in_memory="auto")`, keeping raw statute text out of metadata
and registering `DatasetInfo("uk_lex", ..., builder="xylax.text.datasets.from_uk_lex")`
([`src/xylax/text/host/sources/EGM.md`](../../src/xylax/text/host/sources/EGM.md)).

### 4. Multimodal Vision+Text Composition (`xylax.multimodal`)

Full symbol-level contracts live in [`src/xylax/multimodal/EGM.md`](../../src/xylax/multimodal/EGM.md) and
[`src/xylax/multimodal/host/sources/EGM.md`](../../src/xylax/multimodal/host/sources/EGM.md).

#### 4.1 `VisionTextSpec` & Branch Plan Merger

`VisionTextSpec` composes `vision: VisionClassificationSpec` (validated label-/mix-/repeat-free and single-view only)
and `text: TextSpec` (validated label-free) alongside the shared 7-field label contract, exposing
`VisionTextSpec.from_branches(vision, text, ...)` and `with_tokenizer(tokenizer)`. Compilation merges both compiled
branch plans across `start_cutpoint in (None, *HOST_CUTPOINTS)` into one `SelectInputKeys`, concatenated host preprocess
and augment stages (`vision -> text`), one flat `DeviceStage` (`vision -> text -> PrepareLabelsOp`), fail-closed
leaf-level merged `BatchSchema`s (preserving single-view `view_metadata`), `supported_cutpoints=HOST_CUTPOINTS`, and
forwarded `view_descriptors` / `resolved_artifacts`.

#### 4.2 Built-In Multimodal Presets, `from_mm_imdb`, and Registry Entries

| Preset                  | Vision Branch (`labeled=False`)                                                                                                   | Text Branch (`labeled=False`)                                                                                                                                     | Default Target / Golden Oracle                                                                                                                           |
| :---------------------- | :-------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `multimodal_fusion_224` | `transfer_224` (224 px bicubic, `IMAGENET_NORM`, random resized crop + flip)                                                      | `TextSpec(max_length=512, train_truncation="head_tail", eval_truncation="head_tail", tokenizer=None)`                                                             | `labeled=True`, `single_label` (override `label_mode="multi_label", num_classes=23` for MM-IMDb); task template                                          |
| `clip_224`              | `clip_image_224` (224 px bicubic, `val_resize_size=224`, `CLIP_NORM`, NCHW)                                                       | `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), `max_length=77`, `pad_token_id=49407`, `multi_text_policy="random_train_first_eval"` | `labeled=False` (contrastive); golden oracle: `transformers.CLIPTokenizerFast` (`pad_token_id=49407`; override `pad_token_id=0` for `open_clip`)         |
| `siglip2_224`           | 224 px bilinear direct resize (`val_resize_size=None`, `crop_type="none"`), `SIGLIP_NORM`, NCHW (matching `SiglipImageProcessor`) | `google/siglip2-base-patch16-224` (`75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`), `max_length=64`, `lowercase=True`, `pad_token_id=0`                               | `labeled=False` (contrastive); golden oracle: `transformers.AutoTokenizer` (`pad_token_id=0`, trailing `<eos>` via `add_eos_token`)                      |
| `biomedclip_224`        | `clip_image_224` (224 px bicubic, `val_resize_size=224`, `CLIP_NORM`, NCHW)                                                       | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (`9f341de24bfb00180f1b847274256e9b65a3a32e`), `max_length=256`, `emit_token_type_ids=False`            | `labeled=False` (override `labeled=True, label_mode="multi_label", num_classes=96` or `64` for ArxivCap-60k / BIOMEDICA-15k); golden oracle: `open_clip` |

`from_mm_imdb(root, *, split="train", version="auto", allow_symlinks=False)` reads extracted MM-IMDb 1.0 and 2.0 (IDKG)
releases into a `TabularRecordSource` with lazy image paths, `list[str]` plots, 23-genre index lists, and scalar
`year`/`imdb_id` metadata
([`src/xylax/multimodal/host/sources/EGM.md`](../../src/xylax/multimodal/host/sources/EGM.md)).
`xylax.multimodal.datasets` registers `mm_imdb` (with builder), `arxivcap` (`builder=None`), and `biomedica`
(`builder=None`); generic-loader recipes for `ArxivCap-60k` and `BIOMEDICA-15k` live in [datasets.md](../datasets.md).

______________________________________________________________________

## Alternatives Considered

### Alternative A: Mirrored `VisionImageConfig` and `TextBranchConfig` Dataclasses

- **Pros:** Hides classification-only fields from autocomplete when inspecting `VisionTextSpec.vision`.
- **Cons:** Duplicates 19 image/eval fields and 8 text fields across parallel config hierarchies, touches vision spec
  internals, and repeats for every future modality pair.
- **Reason for Rejection:** Composing `VisionClassificationSpec(labeled=False)` and `TextSpec(labeled=False)` via
  `VisionTextSpec.from_branches(...)` keeps all 40 pinned vision `preset_hash()` digests untouched and generalizes
  cleanly.

### Alternative B: Embedding Live Custom Python `Tokenizer` Objects in `TokenizerConfig`

- **Pros:** Lets callers pass a live `sentencepiece` or `tiktoken` object directly into `TextSpec`.
- **Cons:** Breaks JSON serialization, risks unpicklable C-extension handles or `torch`/`transformers` worker leaks, and
  duplicates `xylax.sources.wrap(...)`.
- **Reason for Rejection:** `wrap(..., adapter=..., fingerprint=...)` + `TokenizerConfig.pretokenized(...)` preserves
  worker preflight and `"user_fingerprint"` provenance while keeping `TokenizerConfig` JSON-serializable.

### Alternative C: Scoped `ContextVar` Resolution or Adding `data_dir` to Abstract `PipelineSpec.compile(...)`

- **Pros:** Avoids adding a concrete helper method on `PipelineSpec`.
- **Cons:** `ContextVar` hides `data_dir` from static typing and standalone `spec.compile()`; mutating abstract
  `PipelineSpec.compile(...)` breaks existing and third-party subclasses.
- **Reason for Rejection:** `resolve_artifacts(data_dir)` returning `ResolvedArtifacts` + concrete
  `compile_with_artifacts(...)` stays explicit, statically typed, and backward-compatible.

### Alternative D: Host `missing_modality_policy="mask_and_zero"`, Device `ModalityDropoutConfig`, and `TokenDropoutConfig` in v1

- **Pros:** Supports incomplete multimodal rows without pre-filtering and runs dropout inside the loader.
- **Cons:** Introduces cross-stage numerical hazards (`RandAugment`/`NormalizeImage` mutating zeroed pixels, all-zero
  `attention_mask` NaN attention gradients, wasted encoder compute) and forces two new `*.device` subpackages.
- **Reason for Rejection:** Filtering incomplete rows via `MetadataFilter` and applying post-encoder modality dropout in
  model code avoids those hazards and keeps both modalities free of `*.device` subpackages.

### Alternative E: Explicit Per-Branch RNG `op_index` Offsets in `core/engine.py` and `jax/stages.py`

- **Pros:** Keeps text `random_window` draws bit-identical when unrelated vision augmentations toggle.
- **Cons:** Adds core engine and `_cache_tail_plan` complexity unused by unimodal pipelines.
- **Reason for Rejection:** Fixed deterministic `vision -> text` concatenation preserves coordinate-addressed PRNG
  uniqueness and `_cache_tail_plan` offset math with zero core engine changes.

### Alternative F: Shipping `deberta_v3_512`, Gated `embeddinggemma_2048`, and Single-Integer Size Variants as Built-In Presets

- **Pros:** Exposes more named model presets in `PRESET_REGISTRY`.
- **Cons:** `DeBERTa-v3` ships only SentencePiece `spm.model` (HTTP 404 under standalone `tokenizers`), `EmbeddingGemma`
  is gated (HTTP 401), and duplicating presets solely for `max_length` or `image_size` inflates permanent hash
  contracts.
- **Reason for Rejection:** Model-family presets must resolve anonymously with `[golden]` parity tests; `EmbeddingGemma`
  and `DeBERTa-v3` are documented as recipes in [presets.md](../presets.md), and size variants use `.replace(...)`.

### Alternative G: In-Memory `TabularRecordSource`, One-Off `UKLexRecordSource`, or Auto-Downloading for `UK-LEX` and `MM-IMDb`

- **Pros:** Avoids disk seeks on small manifests or skips a manual download step.
- **Cons:** Duplicates `~250 MiB` corpora across every Grain worker, leaves `from_manifest` unfixed for large user JSONL
  corpora, and violates [02-sources.md](./02-sources.md) §6.
- **Reason for Rejection:** Lazy byte-offset `LazyJsonlRecordSource` inside `from_manifest(..., in_memory="auto")`
  solves worker RAM scaling once for all JSONL manifests while keeping `from_uk_lex` and `from_mm_imdb` clean local
  builders.

### Alternative H: Upstream Curation Helpers and Subset-Sized Registry Keys for `ArxivCap-60k` / `BIOMEDICA-15k`

- **Pros:** Automates subsampling 6.4M `ArxivCap` and 24M `BIOMEDICA` corpora into 60k/15k splits.
- **Cons:** Embeds paper-specific ETL that cannot run offline and ties registry keys to fixed row counts.
- **Reason for Rejection:** Generic disk/Hub loaders cover curated tables directly (matching `AudioSet`), with canonical
  `"arxivcap"` and `"biomedica"` registry names and documented recipes in [datasets.md](../datasets.md).

### Alternative I: Bundling `transformers`/`sentencepiece`, Dynamic Padding, Sequence Packing, or `[B, K, L]` Multi-Chunk Eval

- **Pros:** Covers SentencePiece natively, minimizes per-batch padding, or supports packed causal LM pretraining.
- **Cons:** Pulls heavy dependencies, triggers per-length XLA recompilations, breaks 1-to-1 Feistel shuffling and
  `ReplayState`, or multiplies batch rank in v1.
- **Reason for Rejection:** Standalone Rust `tokenizers` + stdlib `tokenizer_config.json` and strict 1-record-to-1-slot
  static `[B, L]` shapes preserve `xylax`'s core engine and XLA compilation invariants.

______________________________________________________________________

## Non-Functional Requirements

- **Security & Untrusted Input Safety:** Fixed host caps enforce `MAX_TEXT_BYTES = 4 MiB`, `MAX_TEXT_ITEMS = 64`,
  `MAX_TOKENIZER_BYTES = 128 MiB`, `MAX_TOKENIZER_CONFIG_BYTES = 1 MiB`, and `MAX_JSONL_LINE_BYTES = 16 MiB`; error
  messages never log raw prose; `PathGuard` and relative-path checks block symlinks and traversal; workers verify
  `sha256(raw) == expected_sha256` before `Tokenizer.from_buffer(raw)`.
- **Performance, Memory & `/dev/shm` Economics:** Compact `int32` + `bool` keeps `/dev/shm` at `20.0 MiB`
  (`max_length=8192`, `B=64`, `num_workers=4`, `per_worker_buffer_size=2`, `emit_token_type_ids=False`);
  `LazyJsonlRecordSource` scales worker pickle size at `~12 B/row + in-memory metadata/path columns`; leaf text
  exclusion keeps `metadata.arrow` and `MetadataSidecar` prose-free; worker Rayon clamping prevents threadpool
  oversubscription.
- **Backward Compatibility:** Zero modifications to `VisionClassificationSpec` fields, `DecodeVisionImage` fields, or
  the 40 pinned vision `preset_hash()` digests; empty `resolved_artifacts` is omitted from `ExecutedConfig` v2;
  `PrepareLabelsOp` and split literals remain re-exported at their previous locations. **Intentional default-metadata
  change:** sources with a literal `"text"` or `"text_pair"` column loaded with `metadata_columns=None` no longer
  auto-retain that column in metadata unless opted in via `metadata_columns=[...]`.

______________________________________________________________________

## Risks & Limits

| Risk / Limit                                                                                              | Impact                                                                                                                                                                   | Mitigation                                                                                                                                                       |
| :-------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Unpinned `TokenizerConfig.from_hf(..., revision=None)`, air-gapped nodes, or multi-host shared `data_dir` | Upstream Hub edits invalidate caches/replays; concurrent multi-host downloads risk 429s or NFS contention.                                                               | Pin 40-hex commit SHAs on built-in presets, probe cached pinned SHAs locally (`local_files_only=True`), and recommend pre-staged / node-local `data_dir`.        |
| `VisionTextSpec` + `CachePolicy(cutpoint="auto")` in training mode                                        | Stochastic vision crops force `"host_preprocessed"`, materializing uncompressed `uint8` images alongside compact token IDs.                                              | Use `cache=None` for NVMe JPEG multimodal training and `cutpoint="host_ready"` for deterministic eval caching; decoupled branch caching is a Future Improvement. |
| `multi_text_policy="random_train_first_eval"` on uncached training (`clip_224`, `MM-IMDb`)                | Tokenizes all `M <= 64` candidates per record even though `SampleWindowAndFrameOp` selects 1 per epoch.                                                                  | Keeps `"host_preprocessed"` numeric-only; text-only runs with large `M` can enable `CachePolicy(cutpoint="host_preprocessed")` to amortize tokenization.         |
| Lazy byte-offset JSONL startup scan and random `os.pread` I/O on non-local/FUSE filesystems               | One `O(file_size)` sequential scan + SHA-256 at open; random seeks are slower on high-latency FUSE mounts.                                                               | Keep manifests `< 16 MiB` in memory (`in_memory="auto"`), allow explicit `in_memory=True/False`, and recommend local NVMe or `from_arrow` on FUSE.               |
| `from_mm_imdb` in-memory plot storage and 26k–34k small-file startup I/O                                  | Scanning individual `<id>.json` files is slow on FUSE/NFS; plot lists duplicate across workers.                                                                          | `preflight_worker_source` alerts above `256 MiB` / `25%` RAM; stage on local NVMe or convert once to `from_arrow` on network mounts.                             |
| Silent truncation beyond `max_length`                                                                     | Long documents (`UK-LEX` >8,192 tokens) lose content past `max_length` under `head` / `head_tail`.                                                                       | Expose `train_truncation="random_window"` and `head_tail` with configurable `head_ratio` ([text.md](../text.md)).                                                |
| Unmapped auxiliary prose columns and post-hoc `project(leaf, ...)` under `metadata_columns=None`          | Secondary prose columns (`abstract`, `ocr_text`) or post-hoc renames remain auto-retained in metadata.                                                                   | Pass `columns=` on leaf builders and explicit `metadata_columns=[...]` on multi-prose tables ([datasets.md](../datasets.md), [sources.md](../sources.md)).       |
| Multimodal `224px` `/dev/shm` sizing in default Docker containers                                         | `VisionTextSpec` at `224px`, `B=64`, `num_workers=4`, `per_worker_buffer_size=2` needs `~74 MiB` `/dev/shm` (above Docker's `64 MiB` default).                           | Document container `--shm-size` or lowering `per_worker_buffer_size` / `num_workers` ([multimodal.md](../multimodal.md)).                                        |
| Future upstream release layout revisions (`UK-LEX`, `MM-IMDb`)                                            | Re-packaged upstream releases may alter JSON keys or split filenames (current Zenodo `6355465` and IDKG layouts are documented in the `host/sources/EGM.md` blueprints). | Fail closed with explicit missing-file / missing-column diagnostics; custom derived tables load directly via `from_manifest` / `from_arrow`.                     |

______________________________________________________________________

## Additional Resources

- [AGENTS.md](../../AGENTS.md): Repository architecture rules, pinned `uv@0.11.16` lockfile workflow, and verification
  commands.
- [01-architecture.md](./01-architecture.md) and [02-sources.md](./02-sources.md): Core v2.0 architecture and unified
  `xylax.sources` design.
- Package blueprints: [`src/xylax/EGM.md`](../../src/xylax/EGM.md),
  [`src/xylax/text/EGM.md`](../../src/xylax/text/EGM.md),
  [`src/xylax/multimodal/EGM.md`](../../src/xylax/multimodal/EGM.md).
- User guides: [text.md](../text.md), [multimodal.md](../multimodal.md), [presets.md](../presets.md),
  [datasets.md](../datasets.md), [golden_tests.md](../golden_tests.md).
- Upstream benchmarks: Chalkidis & Søgaard ACL 2022 UK-LEX (Zenodo `6355465`), MM-IMDb / MM-IMDb 2.0 (IDKG, ACM MM '23),
  `MMInstruction/ArxivCap`, `BIOMEDICA/biomedica_webdataset_24M`.

______________________________________________________________________

## Future Improvements

- **Static length-bucket text evaluation (`load_bucketed_text_eval`):** Mirror `xylax.vision.load_bucketed_eval`
  (`K <= 6` fixed sequence lengths) to reduce padded attention compute on skewed long-document evaluation sets.
- **Decoupled multimodal text caching:** Index-aligned column-overlay `RecordSource` or branch-scoped `CachePolicy` to
  cache compact tokenized text independently of compressed JPEGs.
- **Additional multimodal pairs (`AudioTextSpec`):** Generalize branch plan merging once a second pair exists.
- **Dedicated generative/SSL text specs (`TextMLMSpec`, `TextCausalLMSpec`):** Follow `xylax.vision`'s separate-spec
  pattern if masked language modeling or autoregressive single-example LM targets are needed.
- **Opt-in missing-modality boundary guards:** Host `SkipWhenInvalid` plus post-normalization device
  `CanonicalizeModalityMasksOp` barrier if incomplete multimodal rows must pass through without filtering.
