# Text (`xylax.text`) and Multimodal Vision+Text (`xylax.multimodal`) Pipelines

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-09

______________________________________________________________________

## Overview

`xylax` v2.0 provides Grain-hosted, pure-JAX-device data pipelines for computer vision (`xylax.vision`) and acoustics
(`xylax.acoustic`) with zero TensorFlow, PyTorch, or SciPy direct dependencies, deterministic coordinate-addressed PRNG
(`PCG64` on host, Threefry on device), static-shaped numeric Host-to-Device (H2D) payloads, Arrow IPC stage caching, and
committed-batch `ReplayState` (defined in [01-architecture.md](./01-architecture.md)).

This design extends `xylax` with two layered modality packages—`xylax.text` (standalone text pipelines behind an
optional `xylax[text]` extra, plus zero-dependency pre-tokenized pass-through) and `xylax.multimodal` (image+text
pipelines composing `xylax.vision` and `xylax.text` directly)—alongside targeted core and source-layer prerequisites.
The API targets arbitrary user text and multimodal datasets and will be documented and verified offline against four
temporal multi-label benchmarks (`UK-LEX`, `MM-IMDb 2.0`, `ArxivCap-60k`, and `BIOMEDICA-15k`) plus standard contrastive
and encoder model families (`ModernBERT`, `CLIP`, `SigLIP 2`, and `BiomedCLIP`).

## The Problem

Users training JAX and Equinox models (including downstream training libraries such as `Equimo` and `rollfast`) on text
or image+text workloads currently have to leave `xylax` or write ad-hoc glue around it, hitting six structural barriers
in the v2.0.0 codebase:

1. **No text tokenization, windowing, or static-shape batching layer:** `xylax.jax.prefetch` rejects strings, bytes, and
   object arrays at the H2D boundary, and [presets.md](../presets.md)'s existing `clip_image_224` preset leaves text
   tokenization and pairing external. Callers must hand-roll tokenizers, truncation/windowing for long documents (e.g.,
   2,000–10,000+ token legal statutes in `UK-LEX`), multi-string caption/plot selection (`MM-IMDb`, COCO), and
   `int32`/`bool` padding without breaking XLA static shapes or oversubscribing Rust Rayon threadpools inside spawned
   Grain workers.
1. **No multimodal composition without duplicating vision code:** `xylax.vision` and `xylax.acoustic` are isolated
   sibling packages with `Modality = Literal["vision", "acoustic"]`. Building an image+text pipeline today forces
   callers either to copy vision's decode/crop/RandAugment/normalize stages or to stitch two disconnected iterators
   manually—breaking unified `SelectInputKeys` (the leading host transform that prunes unused raw record keys),
   `CachePolicy`, `ReplayState` (mid-epoch resume cursor), and `ExecutedConfig` (canonical JSON run snapshot)
   provenance.
1. **Silent full-text metadata bloat in `xylax.sources`:** `resolve_metadata_columns()` (`src/xylax/sources/_types.py`)
   auto-retains every scalar `string` / `large_string` column when `metadata_columns=None`. For text datasets, this
   duplicates full documents into `sample["metadata"]["text"]`, buffers entire raw corpora in RAM to write the
   single-RecordBatch `metadata.arrow` (`src/xylax/core/_storage.py`, the Arrow side-table stored alongside cached
   record stores), inflates compact token caches with full raw document text, and bloats `MetadataSidecar` (the
   per-batch JSONL audit log written during iteration).
1. **Fragmented multi-label target ingestion:** `from_manifest(..., format="jsonl", class_to_index=...)`
   (`src/xylax/sources/tabular.py`) pins `"label"` as a scalar string column and raises `ValueError` on JSONL
   multi-label string lists. Meanwhile, vision's `_NormalizeClassificationLabel` does not scatter sparse index lists to
   multi-hot vectors, acoustic's `EncodeMultiHotLabels` misclassifies 2-class index lists `[0, 1]` as dense binary
   vectors, and `PrepareLabelsOp` sits inside `xylax.vision.device.mixing` where a standalone text package cannot import
   it.
1. **Missing provenance and storage boundaries for external tokenizers and stochastic text:** `ExecutedConfig.from_v2()`
   snapshots `spec.to_dict()` rather than resolved compile-time artifacts, so lazily downloaded or edited
   `tokenizer.json` files would bypass `ExecutedConfig.sha256()` and `ReplayState.config_digest`. Separately,
   `ArrowRecordWriter` forbids string leaves at the `"host_preprocessed"` cache cutpoint (the boundary after
   deterministic host preprocessing and before stochastic host augmentation; `CachePolicy(cutpoint="auto")` selects
   `"host_preprocessed"` whenever `HostStage.augment` is stochastic, else `"host_ready"`), so emitting raw strings
   before stochastic text ops (`random_window`, `random_train_first_eval`) fails under `CachePolicy(cutpoint="auto")`
   during training.
1. **Multi-worker RAM amplification on large local JSONL manifests:** Loading a `~250 MiB` JSONL corpus such as `UK-LEX`
   into an in-memory `TabularRecordSource` duplicates `~1.0 GiB` across 4 spawned Grain workers, exceeding
   `xylax.core.engine`'s `256 MiB` worker-spawn RAM warning threshold.

**Proposed Solution:** Add `xylax.text` (`xylax[text]` using standalone Rust `tokenizers` + `huggingface-hub>=1.0`) and
a thin `xylax.multimodal` package whose `VisionTextSpec` composes `VisionClassificationSpec(labeled=False)` and
`TextSpec(labeled=False)` directly—requiring zero edits to `VisionClassificationSpec` fields or pinned hashes and no new
`*.device` subpackages in v1. Unlock both modalities with six core/sources prerequisites: leaf-level text-column
metadata exclusion, lazy byte-offset JSONL + multi-label `class_to_index` in `from_manifest`, shared host
`NormalizeLabelTransform` (`multi_label_encoding="indices" | "multi_hot"`) + pure-JAX `PrepareLabelsOp` in
`xylax.jax.mixing`, typed `ResolvedArtifacts` + `PipelineSpec.compile_with_artifacts`, per-transform worker preflight
with Rayon clamping, and a `CorruptionModality` split. Build numeric-only `"host_preprocessed"` tokenization, local
release builders (`from_uk_lex`, `from_mm_imdb`), generic-loader recipes (`ArxivCap-60k`, `BIOMEDICA-15k`), and 8
built-in presets (4 tokenizer-free task templates and 4 ungated, pinned-SHA model-family presets certified against
checked-in `[golden]` token-ID parity fixtures).

## Goals

- **Standalone `xylax.text` with strict dependency isolation:** Install `xylax[text]` (`tokenizers>=0.22.2`,
  `huggingface-hub>=1.0`) and execute text pipelines with zero `PIL`, `cv2`, `soundfile`, `soxr`, `transformers`,
  `sentencepiece`, `torch`, or `tensorflow` imports—and zero `scipy` imports in `xylax.text` source modules, eager
  `import xylax.text`, `xylax.text.host`, or spawned Grain workers (JAX itself pulls `scipy` transitively in the main
  process). Run `TokenizerConfig.pretokenized` pipelines in base `xylax` with zero optional extras installed.
- **Zero-duplication `xylax.multimodal` composition and vision backward compatibility:** Compose
  `VisionClassificationSpec(labeled=False)` and `TextSpec(labeled=False)` inside `VisionTextSpec` (with a
  `VisionTextSpec.from_branches(...)` convenience constructor) while keeping all 40 existing vision `preset_hash()`
  digests (canonical SHA-256 hashes of `spec.to_dict()`), `DecodeVisionImage` cache fingerprints, and vision/acoustic
  `ExecutedConfig.sha256()` digests bit-identical.
- **Static-shape, bandwidth-compact, cache-safe execution:** Emit flat numeric batches (`input_ids: int32[B, L]`,
  `attention_mask: bool[B, L]`, optional `token_type_ids: int32[B, L]`, plus `image` and `label`) with
  1-record-to-1-slot addressing compatible with Feistel shuffling, `ReplayState`, `MetadataSidecar`,
  single-XLA-compilation (`_cache_size() == 1`), and numeric-only `"host_preprocessed"` / `"host_ready"` Arrow IPC
  caching (`HOST_CUTPOINTS`) across deterministic and stochastic (`random_window`, `random_train_first_eval`) text
  policies.
- **Cryptographic tokenizer provenance and worker safety:** Keep `TokenizerConfig` (`from_file`, `from_hf`,
  `pretokenized`) JSON-round-trippable and offline-constructible; resolve external `tokenizer.json` (+ optional sibling
  `tokenizer_config.json`) once per `load()` in the main process; pin the resolved byte SHA-256 into `ExecutedConfig`,
  `ReplayState`, host cache fingerprints, and `PipelineBundle.describe()`; clamp Rust Rayon threadpools in workers prior
  to unpickling; preflight both sources and host transforms before spawning workers; and enforce fixed host untrusted
  text/tokenizer byte caps.
- **Shared multi-label supervision and leak-free metadata defaults:** Exclude canonical and `columns`-mapped text keys
  from default `metadata_columns=None` auto-retention across all six columnar leaf builders; fix JSONL `list[str]` +
  `class_to_index` in `from_manifest`; share unambiguous host `NormalizeLabelTransform`
  (`multi_label_encoding="indices" | "multi_hot"`) in `xylax.core.labels` across `xylax.text` and `xylax.multimodal`
  (leaving vision and acoustic host normalizers untouched to keep scope focused on text and multimodal); and consolidate
  `PrepareLabelsOp` in `xylax.jax.mixing` so `xylax.text` and `xylax.multimodal` require no `*.device` subpackages in
  v1.
- **Reusable lazy JSONL indexing, reference benchmarks, and golden-verified presets:** Add memory-bounded byte-offset
  JSONL support (`~12 B/row + in-memory metadata/path columns`, `<2 MiB` for UK-LEX `train`, estimated pending
  measurement) to `xylax.sources.from_manifest` backing both a local `from_uk_lex` builder and arbitrary large user
  JSONL manifests; add local `from_mm_imdb` (1.0 & 2.0); document and test generic-loader recipes for `ArxivCap-60k` and
  `BIOMEDICA-15k`; ship 8 built-in presets (4 tokenizer-free task templates and 4 ungated, pinned-SHA model-family
  presets certified against checked-in `[golden]` token-ID parity fixtures); and document standalone recipes for gated
  `EmbeddingGemma` and SentencePiece `DeBERTa-v3`.
- **Cross-modal parity and CI verification:** Pass 4-tier acyclic import firewall tests, Ruff `TID251`, `ty check src/`,
  fresh-venv `[text]` and base packaging probes, and 4-device sharding/cache/replay/sidecar parity tests across
  `("vision", "acoustic", "text", "multimodal")`.

## Non-Goals

- **Variable-shape batching or multi-document packing:** No dynamic per-batch sequence padding
  (`DataCollatorWithPadding`), no multi-document sequence packing (which breaks 1-to-1 Feistel shuffling and `O(1)`
  `ReplayState`), no variable-patch-count vision resizing (SigLIP 2 NaFlex), no fixed-budget `[B, K, L]` multi-chunk
  evaluation, and no static length-bucket text evaluation (`load_bucketed_text_eval` is deferred as a non-breaking
  follow-up).
- **Generative LM, MLM, or prompt templating in v1:** No autoregressive causal LM / captioning next-token targets, no
  masked language modeling (`MLM`), no multi-turn interleaved VLM chat templates, no `prompt_prefix` templating, and no
  `tail` truncation mode in `TextSpec`.
- **Missing-modality placeholders and data-loader modality/token dropout in v1:** No host
  `missing_modality_policy="mask_and_zero"`, no device `ModalityDropoutConfig`, and no device `TokenDropoutConfig`
  (pipelines fail closed on missing required inputs; callers filter incomplete records via `MetadataFilter`—which
  evaluates scalar predicates over columnar metadata before indexing—and run modality dropout on post-encoder embeddings
  in model code).
- **Live Python `Tokenizer` objects inside `TokenizerConfig`:** Callers needing custom Python tokenizers
  (`sentencepiece` `.model`, `tiktoken`, etc.) tokenize via `xylax.sources.wrap(..., adapter=..., fingerprint=...)`
  (which attaches a custom per-record adapter with explicit `"user_fingerprint"` cache/replay provenance) +
  `TokenizerConfig.pretokenized(...)`.
- **Text or multimodal corruption suites:** Corruption registries remain scoped to the new
  `CorruptionModality = Literal["vision", "acoustic"]`.
- **Upstream dataset curation, scraping, or paper-specific private splits:** No 6.4M `ArxivCap` or 24M `BIOMEDICA`
  subsampling pipelines, no Zenodo/Google Drive downloaders inside `from_uk_lex` or `from_mm_imdb` (per
  [02-sources.md](./02-sources.md) §6, which reserves `from_<dataset>(root, ...)` builders for user-downloaded local
  releases), and no paper-specific sealed/holdout split generators beyond upstream release splits.
- **Forbidden runtime dependencies in base `xylax` and `xylax[text]`:** Zero `transformers`, `sentencepiece`, `torch`,
  `tensorflow`, or direct `scipy` dependencies in base `xylax` or `xylax[text]` (existing opt-in extras `[tfds-audio]`
  and `[wilds]` remain isolated, and reference packages used to regenerate `[golden]` token-ID fixtures stay confined to
  opt-in `[golden]` or offline fixture scripts).

## Open Questions (Resolved)

All architectural questions and upstream release schemas (`UK-LEX` Zenodo `6355465` JSONL keys/vocabularies,
`MM-IMDb 2.0` IDKG split files, and Hugging Face preset SHAs/configs) have been verified and resolved:

- **Question 1 — Resolved (Typed `ResolvedArtifacts` + concrete `PipelineSpec.compile_with_artifacts(...)`):** Base
  `PipelineSpec` adds a frozen `ResolvedArtifacts(provenance, runtime)` container, a concrete no-op
  `resolve_artifacts(self, *, data_dir=None) -> ResolvedArtifacts` returning `ResolvedArtifacts()`, and a concrete
  `compile_with_artifacts(self, mode, *, artifacts, start_cutpoint=None, mixing_scope="per_device", data_shards=1) -> PipelinePlan`
  defaulting to `self.compile(...)`. `xylax.jax.loader` resolves artifacts once per spec and passes them into
  `compile_with_artifacts(...)` for both full and cache-hit tail plans, keeping abstract 4-parameter
  `PipelineSpec.compile(...)` untouched for all existing and third-party specs while remaining statically typed under
  `ty`.
- **Question 2 — Resolved (Canonical upstream `DATASET_REGISTRY` names):** Register `"arxivcap"` and `"biomedica"`
  (`builder=None`, `default_preset="biomedclip_224"`) in `DATASET_REGISTRY`, matching canonical upstream names
  (`audioset`, `cifar10`). As with `audioset`, `builder=None` means `xylax.load("arxivcap", ...)` fails closed with a
  `ValueError` directing callers to pass a generic source (`from_manifest`, `from_arrow`, `from_hf`), while
  [datasets.md](../datasets.md) documents the `ArxivCap-60k` (96 classes) and `BIOMEDICA-15k` (64 classes) recipes.
- **Question 3 — Resolved (`from_uk_lex` split surface):** Match upstream Zenodo `6355465` chronological splits
  (`"train"`, `"dev"`, `"test"`, `"all"`) with an optional `years: Sequence[int] | None = None` filter and scalar `year`
  metadata, supporting both the official Chalkidis & Søgaard splits and temporal-drift protocols via `MetadataFilter`.

## Critical User Journeys (CUJs)

### CUJ 1: Long-Document Multi-Label Text Training, Caching, and Replay on UK-LEX (`xylax[text]`)

- **Given:** A user installs `xylax[text]` (zero Pillow, OpenCV, `soundfile`, `transformers`, `torch`, or `tensorflow`)
  and downloads `uk-lex69.jsonl` (Zenodo `6355465`, `~250 MiB`) to a local directory.
- **When:** The user builds `from_uk_lex(root, subset="uk_lex69", split="train")`, loads it with
  `TextSpec.from_preset("modernbert").replace(max_length=8192, label_mode="multi_label", num_classes=69, train_truncation="random_window", eval_truncation="head_tail")`,
  attaches a `MetadataFilter` on `year`, a `CachePolicy`, and `load_replay_epoch(...)`, and iterates device batches
  across `num_workers=4` spawned Grain workers.
- **Then:**
  - `from_uk_lex` uses `from_manifest(..., format="jsonl", in_memory="auto")`, keeping worker pickle size under `2 MiB`
    per worker (estimated pending measurement, below the `256 MiB` spawn-RAM warning), while raw statute text is
    excluded from `metadata.arrow` and `MetadataSidecar`.
  - Tokenizer files resolve once in the main process into `<data_dir>/tokenizers` and their SHA-256 enters
    `ExecutedConfig`, `ReplayState`, host cache fingerprints, and `bundle.describe()`.
  - `CachePolicy(cutpoint="auto")` caches variable-length `int32` token IDs at `"host_preprocessed"` while
    `HostStage.augment` slices fresh per-epoch windows under single-threaded Rayon worker clamping.
  - JAX receives `input_ids: int32[B, 8192]`, `attention_mask: bool[B, 8192]`, and `label: float32[B, 69]` (`20.0 MiB`
    `/dev/shm` at `B=64, num_workers=4, per_worker_buffer_size=2` when `emit_token_type_ids=False`) with one XLA
    compilation and deterministic mid-epoch resume.

### CUJ 2: Multimodal Multi-Label Classification on MM-IMDb 2.0 (`xylax[vision,text]`)

- **Given:** A user installs `xylax[vision,text]` and holds an extracted local MM-IMDb 2.0 (`<id>.jpg`, `<id>.json`,
  `imdb{train,dev,test}.txt`) or 1.0 (`<id>.jpeg`, `<id>.json`, `split.json`) directory.
- **When:** The user calls `from_mm_imdb(root, split="train", ...)` and loads it with
  `VisionTextSpec.from_preset("multimodal_fusion_224").replace(num_classes=23, label_mode="multi_label", ...)` (or
  composes any unimodal presets via
  `VisionTextSpec.from_branches(vision="transfer_224", text="text_multilabel_512", ...)`), optionally enabling
  `multi_text_policy="random_train_first_eval"` over each movie's `plot: list[str]` (streaming compressed JPEGs with
  `cache=None` during training, or attaching `CachePolicy(cutpoint="host_ready")` for deterministic eval caching).
- **Then:** `from_mm_imdb` indexes poster paths, plot lists, 23-genre multi-label indices, and year metadata without
  decoding JPEGs eagerly; `VisionTextSpec` reuses `xylax.vision`'s host/device image pipeline and `xylax.text`'s host
  tokenization (packing multi-plot candidates into numeric `(_flat_token_ids, _token_offsets)` at `"host_preprocessed"`
  when random selection is enabled); and batches arrive on device as flat static keys (`image: float32[B, 3, 224, 224]`,
  `input_ids: int32[B, L]`, `attention_mask: bool[B, L]`, `label: float32[B, 23]`) with zero vision code duplication.

### CUJ 3: Generic-Loader Scientific Benchmarks (`ArxivCap-60k`, `BIOMEDICA-15k`) and Contrastive Presets

- **Given:** A user has a curated multimodal dataset on disk (JSONL manifest + image folder or sharded Arrow IPC) or on
  Hugging Face Hub (`from_hf`), such as curated `ArxivCap-60k` (96 arXiv categories), `BIOMEDICA-15k` (64 MeSH
  descriptors), or an unlabeled image-caption corpus.
- **When:** The user loads the source via `from_manifest(..., class_to_index=...)`, `from_arrow(...)`, or `from_hf(...)`
  with `VisionTextSpec.from_preset("biomedclip_224")` (overriding
  `labeled=True, label_mode="multi_label", num_classes=96` or `64`), `"clip_224"`, or `"siglip2_224"`.
- **Then:** `from_manifest` maps JSONL multi-label string lists via `class_to_index` and automatically uses lazy
  byte-offset reads for large JSONL manifests (`>= 16 MiB`); canonical or `columns`-mapped text fields are excluded from
  default `metadata_columns=None` retention while scalar time/domain columns remain filterable via `MetadataFilter`; and
  companion `tokenizer_config.json` and preset normalization flags (SigLIP 2's lowercase 64-token contract and CLIP's
  77-token contract) match checked-in `[golden]` reference token IDs without installing `transformers` or `torch`.

### CUJ 4: Zero-Dependency Pre-Tokenized Pass-Through and Custom External Tokenizers (`DeBERTa-v3`, `tiktoken`)

- **Given:** A user runs base `xylax` (no `xylax[text]` or `xylax[vision]` installed) with either pre-tokenized Arrow/HF
  records (`input_ids`) or a custom tokenizer (such as `sentencepiece` reading `DeBERTa-v3`'s `spm.model`) attached via
  `xylax.sources.wrap(..., adapter=..., fingerprint=...)`.
- **When:** The user loads the source with `TextSpec(..., tokenizer=TokenizerConfig.pretokenized(pad_token_id=...))` and
  enables `CachePolicy` or `load_replay_epoch`.
- **Then:** Importing `xylax.text` never imports `tokenizers`, `huggingface_hub`, or `PIL`; `TextSpec` validates integer
  IDs, runs the shared numeric truncation/windowing/padding stage, synthesizes `attention_mask: bool[B, L]` when absent,
  and preserves full caching, replay, and pickle protocol 5 worker preflight guarantees.

### CUJ 5: Cross-Encoder Pair Classification (`text_pair`) and Offline / Gated Local Tokenizers (`EmbeddingGemma`)

- **Given:** A user holds a paired-text dataset (`text`, `text_pair`, `label`) or a local `tokenizer.json` exported from
  a gated Hub model (`google/embeddinggemma-300m`).
- **When:** The user constructs
  `TextSpec.from_preset("text_pair_512").replace(tokenizer=TokenizerConfig.from_file(local_path))` (or
  `TokenizerConfig.from_hf("google/embeddinggemma-300m", revision=...)` with `HF_TOKEN` set) and calls
  `xylax.load(..., data_dir=...)`.
- **Then:** `text_pair` encodes both segments jointly under `longest_first` truncation emitting `input_ids`,
  `attention_mask`, and optional `token_type_ids`; local and Hub tokenizers resolve once in the main process into
  `<data_dir>/tokenizers` with bounded byte-size validation; `TextSpec.from_json(spec.to_json())` round-trips
  identically; and missing auth (`401` naming `HF_TOKEN`), missing `tokenizer.json` (`404` naming `wrap` +
  `pretokenized`), or modified local files fail fast.

______________________________________________________________________

## Technical Plan (Architecture)

### 1. Four-Tier Acyclic Package Topology & Import Firewall

`xylax` extends its strict one-way package DAG from two sibling modalities to three leaf modalities plus one composite
modality tier (`multimodal -> vision, text`). Neither `xylax.text` nor `xylax.multimodal` introduces a `*.device`
subpackage in v1: text device label preparation uses `PrepareLabelsOp` promoted to `xylax.jax.mixing`, and multimodal
vision device transforms are reused directly from `xylax.vision`.

```mermaid
flowchart TD
    Core["xylax.core<br/>protocols, specs (ResolvedArtifacts + compile_with_artifacts), labels,<br/>registry (Modality + CorruptionModality), executed_config, cache,<br/>engine (Rayon clamp + preflight_worker_transforms)"]
    Sources["xylax.sources<br/>_types (excluded_text_columns + shared split literals),<br/>tabular (LazyJsonlRecordSource + multi-label class_to_index),<br/>arrow, hf, tfds, mapping (unchanged payload-only)"]
    Jax["xylax.jax<br/>loader (resolve_artifacts + compile_with_artifacts), stages, prefetch,<br/>mixing (shared PrepareLabelsOp), etl, stats"]
    Vision["xylax.vision<br/>VisionClassificationSpec, CLIP_NORM, CorruptedVisionSpec passthrough"]
    Acoustic["xylax.acoustic<br/>AudioPreset, frontends, CorruptedAudio/SpectrogramSpec passthrough"]
    Text["xylax.text (xylax[text])<br/>schema, specs (TokenizerConfig, TextSpec), presets, datasets,<br/>host (tokenizer resolver, text ops, from_uk_lex)"]
    Multimodal["xylax.multimodal (xylax[vision,text])<br/>schema, specs (VisionTextSpec + plan merger), presets (SIGLIP_NORM),<br/>datasets, host (from_mm_imdb)"]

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

Firewall and packaging invariants:

- **Zero cross-leaf coupling:** `xylax.text` never imports `xylax.vision`, `xylax.acoustic`, `xylax.multimodal`, `PIL`,
  `cv2`, `soundfile`, or `soxr`. `xylax.vision`, `xylax.acoustic`, and `xylax.text` never import `xylax.multimodal`.
  `xylax.core`, `xylax.sources`, and `xylax.jax` never import any modality package.
- **Eager import cleanliness (PEP 562):** `import xylax.text` and `import xylax.multimodal` use
  `xylax._lazy.bind_lazy_exports` to register datasets and presets eagerly while keeping `jax`, `jaxlib`, `scipy`,
  `grain`, `tokenizers`, `huggingface_hub`, `PIL`, `cv2`, `torch`, `tensorflow`, and `transformers` out of
  `sys.modules`. `xylax.jax` is imported lazily inside `TextSpec.compile_with_artifacts()` and
  `VisionTextSpec.compile_with_artifacts()` only.
- **Ruff `TID251` and `ty` typing:** Ruff `TID251` stays enforced across `src/xylax/text/host/**`,
  `src/xylax/multimodal/host/**`, and eager registration modules. Because `src/xylax/text/specs.py` and
  `src/xylax/multimodal/specs.py` import only `xylax.jax.mixing` and `xylax.jax.stages` lazily inside compilation (never
  `jax` directly, matching `src/xylax/vision/specs.py`), zero new `TID251` exemptions are needed in `pyproject.toml`.
- **Optional dependency allocation (`pyproject.toml`):**
  - Add optional extra `text = ["tokenizers>=0.22.2", "huggingface-hub>=1.0"]` (matching `uv.lock`'s
    `huggingface-hub==1.7.2`, without pulling `datasets`). No separate `[multimodal]` alias is required; multimodal
    users install `xylax[vision,text]`.
  - Add `tokenizers>=0.22.2` and `huggingface-hub>=1.0` to `[project.optional-dependencies] dev` and
    `[dependency-groups] dev`, add `"tokenizers"` and `"tokenizers.**"` to
    `[tool.ty.analysis] allowed-unresolved-imports`, and relock using the pinned `uv@0.11.16` workflow documented in
    [AGENTS.md](../../AGENTS.md) (because `devenv` ships a newer `uv` than CI's pinned `0.11.16`).
- **Worker & Rayon threadpool safety (`src/xylax/core/engine.py`, `src/xylax/text/host/tokenizer.py`):**
  - Because neither `xylax.text` nor `xylax.multimodal` creates a `*.device` subpackage in v1,
    `_FORBIDDEN_WORKER_MODULES` needs no speculative entries.
  - Grain executes `_WorkerInitFn.__call__` inside each spawned worker process immediately after worker startup and
    before unpickling record transforms or reading record 0. `_WorkerInitFn.__call__` unconditionally sets
    `os.environ["TOKENIZERS_PARALLELISM"] = "false"` and `os.environ["RAYON_NUM_THREADS"] = "1"` before
    `assert_worker_isolation()`. All `xylax.text.host` modules keep `import tokenizers` strictly function-local (never
    at module top level) so unpickling transform classes never initializes Rust Rayon before `_WorkerInitFn` completes.
  - Main-process `resolve_artifacts()` also calls `os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")` before
    importing `tokenizers` so main-process loading never triggers fork-parallelism warnings.

### 2. Core & Sources Prerequisites

Six core and sources changes support text and multimodal without breaking any existing vision or acoustic contract:

1. **Modality taxonomy & split literals (`src/xylax/core/registry.py`, `src/xylax/corruptions.py`,
   `src/xylax/core/sources.py`, `src/xylax/sources/_types.py`):**
   - Split `CorruptionModality = Literal["vision", "acoustic"]` (single-source alias for `CORRUPTION_REGISTRIES`,
     `get_corruption_registry()`, and `create_corruption_datasets()`) from
     `Modality = Literal["vision", "acoustic", "text", "multimodal"]` (used by `DatasetInfo.modality`). Both value sets
     are distinct, complying with the single-source `Literal` alias invariant verified by
     `tests/test_import_firewall.py::test_literal_alias_value_sets_are_declared_once`.
   - Relocate `TrainValSplit`, `TrainTestSplit`, and `TrainValTestSplit` from
     `src/xylax/vision/host/sources/_catalog.py` to `src/xylax/sources/_types.py` (re-exporting in `_catalog.py`) so
     `from_mm_imdb` reuses them without duplicating literal value sets.
   - Broaden the unknown-URI-prefix hint in `src/xylax/core/sources.py`'s `get_source_loader()` (which dispatches
     built-in URI prefixes such as `hf:`, `tfds:`, `zenodo:`, `wilds:`, `shift:`) to mention `xylax.text` and
     `xylax.multimodal`.
1. **Leaf-level text metadata exclusion (`src/xylax/sources/_types.py`, `src/xylax/sources/tabular.py`,
   `src/xylax/sources/arrow.py`, `src/xylax/sources/hf.py`):**
   - Declare `CANONICAL_TEXT_PAYLOAD_KEYS = frozenset({"text", "text_pair"})` and
     `excluded_text_columns(columns: Mapping[str, str] | None = None) -> frozenset[str]` in
     `src/xylax/sources/_types.py` returning `CANONICAL_TEXT_PAYLOAD_KEYS` unioned with any source column mapped to a
     canonical text key in `columns` (safely returning `CANONICAL_TEXT_PAYLOAD_KEYS` when `columns` is `None` or not a
     `Mapping`, so `maybe_project()` remains the sole validator of malformed `columns`).
   - Default-exclude `CANONICAL_TEXT_PAYLOAD_KEYS` inside `resolve_metadata_columns(...)` whenever
     `metadata_columns is None`, and pass `excluded_text_columns(columns)` (unioned with `path_columns` where
     applicable) across all six columnar leaf builders (`from_manifest`, `from_records`, `from_columns`,
     `from_arrow_table`, `from_arrow`, `from_hf`), while explicit `metadata_columns=[...]` overrides still allow opting
     a short text column back in.
   - `ArrowIPCRecordSource` (`src/xylax/sources/arrow.py`) derives `_metadata_fields` directly from `_metadata_pairs`,
     automatically avoiding disk reads of excluded prose under `mmap=False`. `ProjectedRecordSource`
     (`src/xylax/sources/mapping.py`) stays strictly payload-only with zero hot-loop metadata copying, preserving
     [02-sources.md](./02-sources.md) §3–§4's leaf-only metadata ownership and guaranteeing
     `sample["metadata"] == get_record_metadata(idx)` across all paths including `materialize_host_cache()`. (Callers
     who wrap an already-constructed leaf with post-hoc `project(from_hf(...), columns={"text": "caption"})` pass
     `columns=` on the leaf builder or explicit `metadata_columns=[...]`.)
1. **Lazy byte-offset JSONL (`LazyJsonlRecordSource`) & multi-label `class_to_index` in `from_manifest`
   (`src/xylax/sources/tabular.py`):**
   - In `from_manifest()` (`format="jsonl"`), preserve existing scalar `label_column` string pinning (`_jsonl_text` and
     `digest_header["pinned_string_columns"]`, preserving bit-identical digests for existing scalar-label manifests)
     while extending `is_list` on `label_column` when `class_to_index` is supplied: allow `pa.list_(pa.string())`,
     promote all-empty `"label": []` splits (`pa.list_(pa.null())`) to `pa.list_(pa.string())`, and reject non-string
     lists (e.g., integer lists) on `label_column` with `TypeError`. CSV/TSV parsing stays unchanged.
   - Declare `JsonlStorageMode = bool | Literal["auto"]` and add `in_memory: JsonlStorageMode = "auto"` to
     `from_manifest`:
     - `in_memory=False` with `format in ("csv", "tsv")` fails closed with `ValueError`. For `format="jsonl"`, `"auto"`
       activates lazy byte-offset mode at `>= 16 MiB` file size while keeping smaller manifests in memory as
       `TabularRecordSource` for zero-seek latency.
     - Share one `_JsonlSchemaTracker` + bounded `readline(MAX_JSONL_LINE_BYTES + 1)` (`MAX_JSONL_LINE_BYTES = 16 MiB`,
       rejecting over-long lines before `json.loads`) + inline `manifest_sha256` pass across both eager
       (`in_memory=True`, cutting eager JSONL disk I/O from two reads to one) and lazy (`in_memory=False`) paths.
     - Keep `TabularRecordSource` strictly pure in-memory and isolate lazy disk JSONL into a sibling
       `LazyJsonlRecordSource` (`RecordSource` + `ColumnarMetadataSource`) in `src/xylax/sources/tabular.py`.
       `LazyJsonlRecordSource` composes an internal `_meta: TabularRecordSource` holding **only** `_metadata_pairs`
       source columns, `example_id` (if present), and `PathGuard`-normalized `path_columns`, while keeping all remaining
       payload columns on disk in compact `(byte_offset: int64, byte_length: int32)` line spans (`12 B/row`).
     - `get_record_metadata()`, `metadata_column_paths()`, `iter_metadata_batches()`, and `_iter_stat_entries()`
       delegate directly to `_meta` without materializing `.table`. A shared `_compute_tabular_provenance(...)` helper
       emits the exact `"kind": "tabular_manifest"` digest header (never hashing `in_memory`), guaranteeing
       bit-identical `source_digest()`, `record_keys()`, and `__getitem__` values across `in_memory=True` and
       `in_memory=False`.
     - On `__getitem__(idx)`, `path_columns` read from `_meta` and remaining payload columns read once via thread-safe
       `os.pread` on POSIX (locked `seek`/`read` fallback on non-POSIX), failing closed if `len(raw) != byte_length` and
       coercing decoded JSON cells to match `arrow_cell_value` (clean numeric/bool lists via direct `np.asarray`,
       null-containing numeric/bool lists via `arrow_cell_value(pa.array([raw_list], field_type), 0)`, `int -> float`
       promotion, missing sparse keys -> `None`). Per-PID fds follow `ArrowIPCRecordSource`'s lifecycle
       (`release_handles()`, `close()` with post-close `RuntimeError`, `weakref.finalize`, `__getstate__`/`__setstate__`
       stripping, PID check). Accessing `.table` materializes lazy columns on demand without caching on `self`. Worker
       pickle size scales as `~12 B/row + in-memory metadata/path columns` (estimated pending measurement: `<2 MiB` for
       UK-LEX `train`, `~6–10 MiB` for 60k-row image-path `ArxivCap-60k`).
1. **Shared host label normalization & spec helpers (`src/xylax/core/labels.py`) & pure-JAX `PrepareLabelsOp`
   (`src/xylax/jax/mixing.py`):**
   - Declare `MultiLabelEncoding = Literal["indices", "multi_hot"]` in `src/xylax/core/protocols.py` (validating
     `label_mode` against existing `LabelMixMode` excluding `"event_frames"`, avoiding a redundant overlapping core
     label-mode alias).
   - Add a JAX-free, picklable frozen
     `NormalizeLabelTransform(label_mode, num_classes=None, multi_label_encoding="indices", label_key="label")` plus
     shared `validate_label_spec_fields(...)` and `compile_label_contract(...)` helpers in `src/xylax/core/labels.py`,
     shared by `xylax.text` and `xylax.multimodal` (existing vision `_NormalizeClassificationLabel` and acoustic
     `EncodeMultiHotLabels` stay untouched to keep scope focused on text and multimodal):
     - Missing `label_key` fails closed with `KeyError` naming `labeled=False` and `columns={'label': ...}`.
     - `single_label`: integer scalar or 0-D integer array -> `np.int64` (rejecting `None`, `bool`/`np.bool_`, floats,
       `y < 0`, `int64` overflow, `y >= num_classes` when `num_classes` is set, strings with a `class_to_index` hint,
       and 1-D sequences/arrays with a `ValueError` pointing multi-label callers to
       `.replace(label_mode="multi_label", num_classes=...)`).
     - `multi_label` + `multi_label_encoding="indices"` (default, matching `from_uk_lex`, `from_mm_imdb`, and
       `from_manifest(..., class_to_index=...)`): requires `num_classes >= 1`; rejects `str`/`bytes`/`Mapping` before
       handling empty sequences (`len == 0`) prior to NumPy array coercion (avoiding NumPy's `np.asarray([]) -> float64`
       default) -> all-zero `float32[C]`; otherwise pre-checks Python sequences for `bool`/`np.bool_` elements before
       NumPy coercion (rejecting `[0, True]`) and scatters `1.0` into `float32[C]` for a 1-D integer sequence/ndarray of
       **unique** indices `0 <= idx < num_classes`. Rejects `None`, `bool`, floating arrays, out-of-range indices,
       string lists (with `class_to_index` hint), and duplicate indices (raising `ValueError` telling callers with dense
       `0/1` indicator vectors to set `multi_label_encoding="multi_hot"`).
     - `multi_label` + `multi_label_encoding="multi_hot"`: requires `num_classes >= 1`; requires a 1-D vector of exact
       length `num_classes`, accepting integer `{0, 1}`, `bool`, or finite float targets in `[0.0, 1.0]` -> `float32[C]`
       (rejecting wrong length, non-finite values, or integers outside `{0, 1}`). Unlike heuristic encoding, this
       handles `num_classes=2` (`[1, 0]`) and HF/Arrow/scikit-learn integer binary columns without silent corruption or
       a `wrap()` adapter.
   - Promote `PrepareLabelsOp` (and `_prepare_target_labels`, inlining the `[0, 1]` probability validation in
     `src/xylax/jax/mixing.py` so `xylax.jax` has zero `xylax.vision` imports) from `src/xylax/vision/device/mixing.py`
     into `src/xylax/jax/mixing.py`, re-exporting both from `xylax.vision.device.mixing`. `PrepareLabelsOp` is a
     deterministic device op appended when `labeled=True`, `label_mode == "single_label"`, and
     `(one_hot_labels or (mode == "train" and label_smoothing > 0.0))` (converting `int64[B]` -> `float32[B, C]` and
     recording sparse `hard_label` metadata when `keep_hard_label_in_metadata=True`; `label_smoothing` is disabled in
     `mode="eval"`, matching `VisionClassificationSpec`; `multi_label` targets already arrive as `float32[B, C]` and do
     not require `PrepareLabelsOp`).
1. **Main-process artifact resolution, typed `ResolvedArtifacts`, & `ExecutedConfig` provenance
   (`src/xylax/core/specs.py`, `src/xylax/core/executed_config.py`, `src/xylax/jax/loader.py`,
   `src/xylax/vision/minic.py`, `src/xylax/acoustic/corruptions.py`):**
   - Promote `_ConfigT` and `_coerce_nested_config` from `src/xylax/vision/specs.py` into `src/xylax/core/specs.py`
     (re-imported in `vision/specs.py`, `text/specs.py`, and `multimodal/specs.py`).
   - Add frozen
     `ResolvedArtifacts(provenance: Mapping[str, Any] = MappingProxyType({}), runtime: Mapping[str, Any] = MappingProxyType({}))`
     in `src/xylax/core/specs.py`: `provenance` is validated via shared `_validate_and_freeze_json_mapping`
     (`canonical_config_json` raises `TypeError` on unserializable values or non-string keys and `ValueError` on
     non-finite floats; recursively freezes any `Mapping` into `MappingProxyType` and `list`/`tuple` elements into
     tuples), while `runtime` is validated as a `Mapping` (`TypeError`) and shallow-wrapped in
     `MappingProxyType(dict(self.runtime))` without JSON-validating opaque in-process handles.
   - Add `resolved_artifacts: Mapping[str, Any] = MappingProxyType({})` to `PipelinePlan` (reusing
     `_validate_and_freeze_json_mapping` in `__post_init__` and `_thaw_frozen_value` in `__getstate__`/`__setstate__`
     with backward-compatible empty default for pickled v2.0 plans).
   - Add concrete default methods on `PipelineSpec`:
     - `resolve_artifacts(self, *, data_dir: str | os.PathLike[str] | None = None) -> ResolvedArtifacts` returning
       `ResolvedArtifacts()`.
     - `compile_with_artifacts(self, mode, *, artifacts: ResolvedArtifacts, start_cutpoint=None, mixing_scope="per_device", data_shards=1) -> PipelinePlan`
       defaulting to
       `self.compile(mode, start_cutpoint=start_cutpoint, mixing_scope=mixing_scope, data_shards=data_shards)`.
   - On `_WrappedPipelineSpecMixin`, delegate **only** `resolve_artifacts(self, *, data_dir=None)` to
     `self.base_spec.resolve_artifacts(data_dir=data_dir)`. Override `compile_with_artifacts(...)` directly on each
     concrete wrapper (`CorruptedVisionSpec`, `CorruptedAudioSpec`, `CorruptedSpectrogramSpec`) to compile
     `base_plan = self.base_spec.compile_with_artifacts(..., artifacts=artifacts)`, apply its wrapper transforms and
     descriptors, and pass `resolved_artifacts=base_plan.resolved_artifacts` explicitly into `PipelinePlan(...)` (with
     `compile(...)` delegating to `compile_with_artifacts(..., artifacts=self.resolve_artifacts())`).
   - In `src/xylax/jax/loader.py`:
     - Resolve `artifacts = spec.resolve_artifacts(data_dir=data_dir)` once per spec in `_load_bundles_for_specs()` when
       `plans is None` (skipping resolution when `plans is not None and cache is None`, and resolving with `data_dir`
       plus failing closed with `ValueError` on `resolved_artifacts` mismatch when
       `plans is not None and cache is not None`).
     - Compile both full plans and cache-hit tail plans (`_cache_tail_plan`) via `spec.compile_with_artifacts(...)`,
       carrying `ResolvedArtifacts.provenance` into `PipelinePlan.resolved_artifacts` on both `full_plan` and
       `active_plan`.
     - Forward `full_plan.resolved_artifacts` into `ExecutedConfig.from_v2(..., resolved_artifacts=...)`, attaching
       `payload["pipeline"]["resolved_artifacts"]` only when non-empty (preserving bit-identical
       `ExecutedConfig.sha256()` and `ReplayState` digests for every existing vision and acoustic bundle).
     - Render an `[Artifacts]` block generically in `PipelineBundle.describe()` (between `[Source]` and `[Host/Grain]`)
       by recursively flattening `plan.resolved_artifacts` to sorted dot-joined key/value lines (omitting empty nested
       mappings) so `xylax.jax` stays modality-neutral.
1. **Per-transform worker preflight (`src/xylax/core/engine.py`, `src/xylax/jax/loader.py`,
   `src/xylax/vision/eval_buckets.py`):**
   - Return `est_bytes: int` (`0` when `num_workers <= 0`) from `preflight_worker_source(source, num_workers) -> int`
     using an internal `_measure_worker_pickle_bytes(obj)` Protocol 5 buffer-callback helper, keeping source preflight
     executed **once** per unique source in `_load_bundles_for_specs()` and `load_bucketed_eval()`.
   - Add sibling
     `preflight_worker_transforms(transforms: Sequence[HostTransform], num_workers: int, *, source_bytes: int = 0) -> int`
     (exported from `xylax.core.engine.__all__` alongside `preflight_worker_source`, not `xylax.core.__init__`) sharing
     `_measure_worker_pickle_bytes`: pickles each `op` individually (naming the exact offending `HostTransform` class on
     banned-module `RuntimeError` or `TypeError` pickling failures) and logs a spawn-RAM warning only when
     `transforms_bytes > 0` and either `num_workers * transforms_bytes` exceeds the threshold (`256 MiB` or `25%` of
     available RAM) or `num_workers * source_bytes` was below the threshold and
     `num_workers * (source_bytes + transforms_bytes)` crosses it (preventing duplicate warnings when `source_bytes`
     alone already triggered `preflight_worker_source`).
   - Invoke `preflight_worker_transforms(...)` across all worker-spawn sites: (1) `iter_canonical_records()` before
     cache-build workers spawn, (2) `build_host_iterator()` when `not skip_worker_preflight`, and (3)
     `_bundle_from_setup()` once per assembled bundle's final `active_plan.host` (passing the once-measured
     `source_bytes`, covering both `_load_bundles_for_specs()` and `load_bucketed_eval()` without double-preflight).

### 3. Standalone Text Pipeline (`xylax.text`)

#### 3.1 `TokenizerConfig` & Main-Process Resolver

`TokenizerConfig` (`src/xylax/text/specs.py`) is a frozen, JSON-round-trippable `_SerializableConfig` (the internal
frozen JSON-serializable dataclass base in `xylax.core.specs`) with three tagged constructors and strict validation
against mixed-mode fields:

```text
TokenizerConfig
├── kind: Literal["file", "hf", "pretokenized"]
├── path: str | None                    (required iff kind == "file")
├── repo_id: str | None                 (required iff kind == "hf")
├── revision: str | None                (optional pinned git/Hub SHA; only for kind == "hf")
├── filename: str | None = None         (required non-empty relative path for kind == "hf"; None otherwise)
├── pad_token_id: int | None = None     (explicit override; required int >= 0 for kind == "pretokenized")
├── lowercase: bool = False             (explicit pre-tokenization lowercasing; must be False on pretokenized)
└── add_special_tokens: bool = True     (must be False on pretokenized)

Constructors:
  TokenizerConfig.from_file(path, *, pad_token_id=None, lowercase=False, add_special_tokens=True)
  TokenizerConfig.from_hf(repo_id, *, revision=None, filename="tokenizer.json", pad_token_id=None, lowercase=False, add_special_tokens=True)
  TokenizerConfig.pretokenized(*, pad_token_id=0)   # sets filename=None, lowercase=False, add_special_tokens=False
```

Fixed untrusted-input safety caps live as module constants in `src/xylax/text/host/tokenizer.py` (not serialized into
`TokenizerConfig` or `preset_hash()`, matching `xylax.vision.host.decode`): `MAX_TOKENIZER_BYTES = 128 MiB` and
`MAX_TOKENIZER_CONFIG_BYTES = 1 MiB`. `TokenizerConfig.validate()` enforces `0 <= pad_token_id <= 2**31 - 1` when set
and rejects absolute paths, `..` traversal segments, backslashes (`\`), and null bytes (`\x00`) in `filename`.

Main-process resolution (`src/xylax/text/host/tokenizer.py`, invoked once by
`TextSpec.resolve_artifacts(data_dir=...)`):

1. **`kind == "pretokenized"`:** Returns empty `ResolvedArtifacts()` immediately (zero I/O, never imports `tokenizers`
   or `huggingface_hub`).
1. **`kind == "file"`:** Resolves local file path, verifies regular file and `size <= MAX_TOKENIZER_BYTES`, reads raw
   bytes once into memory, computes `tokenizer_sha256` on the buffer, and—only when
   `Path(path).name == "tokenizer.json"`—checks for a sibling `tokenizer_config.json` in the same directory (stdlib
   `json`, capped at `1 MiB`).
1. **`kind == "hf"`:** Lazily imports `huggingface_hub` (raising `ImportError` naming `xylax[text]` if absent) and
   resolves `filename` plus optional companion `tokenizer_config.json` (resolved relative to
   `PurePosixPath(filename).parent` only when `PurePosixPath(filename).name == "tokenizer.json"`, matching `"file"`)
   inside `source_cache_dir(data_dir, "tokenizers")` (`<data_dir>/tokenizers`, or `~/.cache/xylax/tokenizers` when
   `data_dir=None`). When `revision` is a pinned 40-hex commit SHA and `filename` is already cached locally
   (`try_to_load_from_cache`), probes `tokenizer_config.json` via `try_to_load_from_cache` / `local_files_only=True` and
   treats a local miss or `_CACHED_NO_EXIST` as `None` (zero network calls on air-gapped nodes even without
   `HF_HUB_OFFLINE=1`). On online downloads, downloads both files together and catches only `EntryNotFoundError` / HTTP
   `404` (and `LocalEntryNotFoundError` when `HF_HUB_OFFLINE` is active) for optional `tokenizer_config.json`—never
   swallowing `429`/5xx/network failures. Translates HTTP `401`/`403` into an error naming `HF_TOKEN` and repository
   license acceptance, and translates `404` on `tokenizer.json` into an error pointing SentencePiece-only repos to
   `wrap(..., adapter=...)` + `TokenizerConfig.pretokenized(...)`. Reads bounded bytes (`<= MAX_TOKENIZER_BYTES`) and
   computes `tokenizer_sha256` on the buffer.
1. **Special-token, truncation-reset, & frame resolution (main process, once):** Calls
   `os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")` before importing `tokenizers`, loads
   `Tokenizer.from_buffer(raw)` (zero TOCTOU race and single read), reads any baked-in `tokenizer.padding["pad_id"]`,
   and immediately calls `tokenizer.no_truncation()` and `tokenizer.no_padding()` so serialized `tokenizer.json` limits
   never interfere with `xylax`'s explicit `max_length` or windowing. Reads
   `vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)`, resolves `pad_token_id` (explicit
   `TokenizerConfig.pad_token_id` > pre-reset `tokenizer.padding["pad_id"]` > `tokenizer_config.json["pad_token"]`
   looked up in vocab > fail-fast `ValueError` naming `pad_token_id=...`, enforcing `0 <= pad_token_id < vocab_size`),
   and—for **all** single-text modes (`text_pair=False`, including `head`)—extracts
   `(prefix_ids, suffix_ids, prefix_type_ids, suffix_type_ids)`:
   - Short-circuits to empty tuples when `add_special_tokens=False`.
   - When `add_special_tokens=True`, probes three diverse non-empty strings (`"a"`, `"hello world"`,
     `"xylax probe 123"`), verifying the affine invariant
     `encode(s, add_special_tokens=True).ids == prefix + encode(s, add_special_tokens=False).ids + suffix`,
     `bare.type_ids == [0] * len(bare.ids)`, and matching `type_ids` yield identical
     `(prefix_ids, suffix_ids, prefix_type_ids, suffix_type_ids)` across all three probes (avoiding empty-string
     post-processor quirks on valid `ByteLevel`/`RobertaProcessing` tokenizers).
   - Reconciles explicit boolean `"add_bos_token"` and `"add_eos_token"` flags in `tokenizer_config.json` (accepting
     both `str` and `{"__type": "AddedToken", "content": "..."}` dicts for `pad_token`/`bos_token`/`eos_token`; raising
     `ValueError` on corrupt JSON or non-bool flags) in **both** directions using `type_id = 0` when
     `add_special_tokens=True` (no-op when `add_special_tokens=False`; `"add_bos_token": false` /
     `"add_eos_token": false` with absent or `None` `bos_token`/`eos_token` is also a no-op): `"add_bos_token": true`
     ensures `bos_token_id` leads `prefix_ids` (and `false` strips a leading `bos_token_id`); `"add_eos_token": true`
     ensures `eos_token_id` trails `suffix_ids` (and `false` strips a trailing `eos_token_id`). Fails closed with
     `ValueError` if an active `true` flag names a missing/OOV token, if a tokenizer uses a non-affine post-processor,
     if `max_length - len(prefix_ids) - len(suffix_ids) < 1`, or if `text_pair=True` fails its pair encoding probe
     (`enable_truncation(max_length, strategy="longest_first")` + `encode("a", "b", add_special_tokens=True)` verifying
     `len(ids) <= max_length` with room for content and prefix/suffix match against explicit
     `add_bos_token`/`add_eos_token`).
1. **Strict `ResolvedArtifacts` separation (`provenance` vs. `runtime`) & module-level worker cache:**
   - `ResolvedArtifacts.provenance["tokenizer"]` (copied to `PipelinePlan.resolved_artifacts` on both full and tail
     plans, `ExecutedConfig` v2, `Tokenize*Op.to_dict()` for `describe_upstream_host_plan` cache fingerprints, and
     `bundle.describe()`):
     `{kind, source, revision, sha256, config_sha256, vocab_size, pad_token_id, lowercase, add_special_tokens}` where
     `source` is `repo_id` for `"hf"` and `Path(path).name` for `"file"`, `revision` is `tokenizer.revision`, and
     `config_sha256` is `None` when absent. Omitting host absolute paths keeps cache fingerprints portable across mount
     points for both `"hf"` and `"file"` (and keeps `ReplayState` portable across mount points for `"hf"`; `"file"`
     `ReplayState` embeds `spec.to_dict()["tokenizer"]["path"]`).
   - `ResolvedArtifacts.runtime["tokenizer"]` (consumed privately by `compile_with_artifacts()`, never copied into
     `PipelinePlan.resolved_artifacts` or `to_dict()`): a private frozen, picklable dataclass
     `_ResolvedTokenizerRuntime` in `src/xylax/text/host/tokenizer.py` holding
     `(local_path, expected_sha256, provenance, pad_token_id, lowercase, add_special_tokens, prefix_ids, suffix_ids, prefix_type_ids, suffix_type_ids)`
     where `provenance: tuple[tuple[str, Any], ...]` holds sorted `(key, scalar)` pairs from
     `ResolvedArtifacts.provenance["tokenizer"]` (with `.provenance_dict() -> dict[str, Any]`). Embedding
     `runtime: _ResolvedTokenizerRuntime` directly on `TokenizeAndPackTextOp` and `TokenizeUnwindowedTextOp` avoids
     `MappingProxyType` pickling errors and eliminates field/validation duplication across ops.
   - Loaded Rust `Tokenizer` instances live in a **module-level** dict inside `src/xylax/text/host/tokenizer.py` (never
     stored as an instance attribute on `Tokenize*Op`, so `fn(0)` inside `iter_canonical_records` never attaches an
     unpicklable Rust object prior to Grain worker pickling). PID-reset and miss insertion are guarded by a
     `threading.Lock` (lock-free `.get(key)` when `_CACHE_PID == os.getpid()`), keyed immutably by
     `(pid, expected_sha256, max_length_or_none, strategy_or_none)`: all single-text ops share
     `(pid, expected_sha256, None, None)` (`no_truncation()`, `no_padding()`), while `text_pair=True` ops use
     `(pid, expected_sha256, max_length, "longest_first")` (configured once at insertion and never mutated). Each cache
     miss reads bounded bytes (`<= MAX_TOKENIZER_BYTES`), verifies `sha256(raw) == expected_sha256`, and loads via
     `Tokenizer.from_buffer(raw)`.

#### 3.2 `TextSpec`, Schema, Two-Path Numeric Compilation & Batch Contract

`src/xylax/text/schema.py` defines canonical key constants (`TEXT`, `TEXT_PAIR`, `INPUT_IDS`, `ATTENTION_MASK`,
`TOKEN_TYPE_IDS`, `LABEL`, `METADATA`) and `TextSample` TypedDict.

`TextSpec` (`src/xylax/text/specs.py`) is a flat frozen `PipelineSpec` (matching `VisionClassificationSpec`'s
`.replace(...)` ergonomics while omitting unused vision-only knobs `bce_target` and `num_repeats`; fixed host constants
`MAX_TEXT_BYTES = 4 MiB` and `MAX_TEXT_ITEMS = 64` live in `src/xylax/text/host/transforms.py`):

| Field                         | Type / Default                                                  | Contract & Validation                                                                                                                                       |
| :---------------------------- | :-------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tokenizer`                   | `TokenizerConfig \| None = None`                                | Allowed `None` on task templates; `resolve_artifacts()` / `compile()` fail fast naming `.replace(tokenizer=...)`.                                           |
| `max_length`                  | `int = 512`                                                     | Must be `>= 4`; static sequence length `L` across all batches.                                                                                              |
| `train_truncation`            | `Literal["head", "head_tail", "random_window"] = "head"`        | Must be `"head"` when `text_pair=True`.                                                                                                                     |
| `eval_truncation`             | `Literal["head", "head_tail"] = "head"`                         | Deterministic eval truncation; must be `"head"` when `text_pair=True`.                                                                                      |
| `head_ratio`                  | `float = 0.5`                                                   | Strict `(0.0, 1.0)`; `"head_tail"` keeps `head_len = int(math.floor(budget * head_ratio))` tokens at head and `budget - head_len` at tail.                  |
| `text_pair`                   | `bool = False`                                                  | Joint `(text, text_pair)` encoding under `longest_first` truncation; forbidden on `pretokenized`; `list[str]` inputs fail closed when `text_pair=True`.     |
| `multi_text_policy`           | `Literal["first", "join", "random_train_first_eval"] = "first"` | Governs `list[str]` inputs (`"join"` uses `multi_text_separator`); non-default values (`!= "first"`) are forbidden when `text_pair=True` or `pretokenized`. |
| `multi_text_separator`        | `str = "\n\n"`                                                  | Separator for `multi_text_policy="join"`.                                                                                                                   |
| `emit_token_type_ids`         | `bool = False`                                                  | Static schema switch controlling whether `token_type_ids: int32[B, L]` is emitted.                                                                          |
| `labeled`                     | `bool = True`                                                   | Includes `"label"` in accepted/required keys and batch schemas when `True`.                                                                                 |
| `label_mode`                  | `LabelMixMode = "single_label"`                                 | Accepts `"single_label"` or `"multi_label"` (rejects `"event_frames"`).                                                                                     |
| `multi_label_encoding`        | `MultiLabelEncoding = "indices"`                                | `"indices"` (unique integer index list) or `"multi_hot"` (length-`C` `0/1`/bool/float vector); must be `"indices"` when `label_mode == "single_label"`.     |
| `num_classes`                 | `int \| None = None`                                            | Enforced `>= 1` at compile when `labeled=True` and (`label_mode == "multi_label"` or `one_hot_labels` or (`mode == "train"` and `label_smoothing > 0.0`)).  |
| `one_hot_labels`              | `bool = False`                                                  | Converts sparse `single_label` `int64[B]` to dense `float32[B, C]` via `PrepareLabelsOp` (requires `num_classes >= 1` at compile).                          |
| `label_smoothing`             | `float = 0.0`                                                   | `[0.0, 1.0)`; `> 0.0` forbidden at construction for `multi_label`; disabled in `mode="eval"` (matching `VisionClassificationSpec`).                         |
| `keep_hard_label_in_metadata` | `bool = True`                                                   | Preserves sparse integer `hard_label` metadata inside `PrepareLabelsOp` when `single_label` targets are converted to one-hot / smoothed floats.             |

**Canonical host/device batch schema (flat keys, static shapes, compact wire dtypes):**

- `input_ids`: `int32[B, L]` (right-padded with `pad_token_id`)
- `attention_mask`: `bool[B, L]` (`True` on real + special tokens, `False` on right-padding)
- `token_type_ids` (only when `emit_token_type_ids=True`): `int32[B, L]`
- `label` (only when `labeled=True`): `int64[B]` (sparse single-label) or `float32[B, C]` (multi-label / one-hot /
  smoothed)

**Two-path host compilation & shared framing helper:**

All single-text truncation (`head`, `head_tail`, `random_window`), special-token framing, `token_type_ids` emission, and
right-padding share one pure-NumPy `_slice_frame_and_pad` helper across 4 cohesive op classes (`TokenizeAndPackTextOp`,
`TokenizeUnwindowedTextOp`, `PackPretokenizedTextOp`, and `SampleWindowAndFrameOp`). For all single-text modes
(`text_pair=False`, including Path A `head`), content is encoded with `add_special_tokens=False` and framed via
`_slice_frame_and_pad`, guaranteeing Path A and Path B produce bit-identical token IDs and never slice off trailing
special tokens (`[SEP]`, `<|endoftext|>`, `<eos>`). Standalone `TextSpec.compile(...)` delegates to
`self.compile_with_artifacts(..., artifacts=self.resolve_artifacts(data_dir=None))`.

```text
Path A — Deterministic Text (eval mode, OR train without random_window / random_train_first_eval)
  raw record {"text", ["text_pair"], ["label"], "metadata"}  (or {"input_ids", ["attention_mask"], ["token_type_ids"], ["label"], "metadata"})
    │
    ▼  HostStage.preprocess (is_stochastic=False; numeric-only output)
       SelectInputKeys ─► TokenizeAndPackTextOp (or PackPretokenizedTextOp) ─► NormalizeLabelTransform
       [drops raw text/pretokenized inputs; calls _slice_frame_and_pad (or pair encode for text_pair=True);
        emits static input_ids: int32[L], attention_mask: bool[L], optional token_type_ids: int32[L]]
    │
    ├── cutpoint="host_preprocessed" / "host_ready" (numeric-only Arrow IPC)
    ▼  HostStage.augment = ()
    ▼  H2D (compact int32 + bool) ─► DeviceStage(() or (PrepareLabelsOp,))

Path B — Stochastic Text (train mode with random_window OR multi_text_policy="random_train_first_eval")
  raw record {"text" (str or list[str]), ["label"], "metadata"}  (or {"input_ids", ["attention_mask"], ["token_type_ids"], ["label"], "metadata"})
    │
    ▼  HostStage.preprocess (is_stochastic=False; static key layout per compiled plan, numeric-only output)
       SelectInputKeys ─► TokenizeUnwindowedTextOp (or PackPretokenizedTextOp) ─► NormalizeLabelTransform
       [static key set determined by TextSpec:
        - multi_text_policy=="random_train_first_eval": always emits packed (_flat_token_ids, _token_offsets) (scalar str -> M=1)
        - random_window only (tokenized): always emits _token_ids: int32[T]
        - random_window (pretokenized): always emits _token_ids: int32[T] (+ _token_type_ids: int32[T] if emit_token_type_ids=True)]
    │
    ├── cutpoint="host_preprocessed" (numeric-only variable-length int32 Arrow IPC; caches tokenization once)
    ▼  HostStage.augment (is_stochastic=True; pure-NumPy slicing/padding, PCG64 host RNG)
       SampleWindowAndFrameOp (takes explicit truncation: TextTruncationMode; calls shared _slice_frame_and_pad):
         1. If _token_offsets present: draw candidate index via rng.integers(0, M)
         2. Slice window per truncation ("head", "head_tail" with tail_len == 0 guard, or "random_window" drawing
            start via rng.integers(0, len - budget + 1) only when len > budget), slicing _token_type_ids in lockstep
         3. Write prefix_ids, window, and suffix_ids directly into one pre-allocated int32[L] buffer filled with
            pad_token_id, emit attention_mask: bool[L] (and token_type_ids right-padded with 0 when enabled)
         4. Pop internal scratch keys (_flat_token_ids, _token_offsets, _token_ids, _token_type_ids)
    │
    ├── cutpoint="host_ready"
    ▼  H2D (compact int32 + bool) ─► DeviceStage(() or (PrepareLabelsOp,))
```

**Cache-hit tail compilation (`start_cutpoint`) on `TextSpec.compile_with_artifacts(...)`:**

- `start_cutpoint=None`: full Path A or Path B pipeline above. Sorted `SelectInputKeys.accepted_keys` always includes
  `"metadata"`: `{"metadata", "text"}` (+ `"text_pair"` if `text_pair`, + `"label"` if `labeled`) for tokenized specs,
  and `{"attention_mask", "input_ids", "metadata", "token_type_ids"}` (+ `"label"` if `labeled`) for `pretokenized`
  specs. `required_input_keys` requires `("text",)` (or `("input_ids",)` for `pretokenized`), plus `("text_pair",)` when
  `text_pair=True` and `("label",)` when `labeled=True`.
- `start_cutpoint="host_preprocessed"`: drops `HostStage.preprocess` (`preprocess=()`). Path A sets `augment=()`
  expecting cached static keys (`input_ids`, `attention_mask`, optional `token_type_ids`, optional `label`); Path B
  keeps `augment=(SampleWindowAndFrameOp,)` expecting cached scratch keys (`(_flat_token_ids, _token_offsets)` or
  `(_token_ids,)` + optional `_token_type_ids`, plus optional `label`) and emits the identical static `host_schema`.
- `start_cutpoint="host_ready"`: sets `HostStage(preprocess=(), augment=())` expecting final static keys and skips
  straight to H2D + `DeviceStage`.
- All three cutpoints attach `resolved_artifacts = artifacts.provenance`, `supported_cutpoints = HOST_CUTPOINTS`,
  `num_repeats = 1`, and `layout = None` (`PipelinePlan.layout` describes image and acoustic feature axes for named
  stats reductions and is unused for 1-D token sequences).

**Edge-case contracts on text ops:**

- **Missing / empty inputs & fixed caps (fail closed):** `text=None`, `text_pair=None` (when `text_pair=True`), empty
  `list[str]` `[]`, or any `None`/non-string element inside `list[str]` raises a record-attributed `ValueError` (wrapped
  as `HostWorkerError` inside Grain workers). `MAX_TEXT_BYTES` (`4 MiB`) bounds total UTF-8 bytes per record across
  `(text, text_pair)` or all `M` elements of `list[str]`, and `MAX_TEXT_ITEMS` (`64`) bounds list length; violations log
  byte length / item count, never raw prose. Valid empty string `""` frames to `prefix_ids + suffix_ids` (or all
  `pad_token_id` with `attention_mask=False` when `add_special_tokens=False`).
- **Pretokenized pass-through (`PackPretokenizedTextOp`):** Expects unpadded 1-D integer `input_ids` validating
  `0 <= id <= 2**31 - 1` (rejecting `bool`, floats, negatives, and `int32` overflow; empty `input_ids=[]` is valid and
  emits all-pad `input_ids` with `attention_mask=False`) plus optional `attention_mask` (1-D bool or `{0, 1}` ints
  matching `len(input_ids)`, uniformly rejecting pre-padded `False`/`0` entries in both Path A and Path B) and optional
  `token_type_ids` (1-D integers `0 <= v <= 2**31 - 1`, no bools, matching `len(input_ids)`). In Path A, calls
  `_slice_frame_and_pad` directly (synthesizing `attention_mask: bool[L]` and zero-filled `token_type_ids: int32[L]`
  when `emit_token_type_ids=True` and absent). In Path B (`random_window` train), emits static `_token_ids` (+
  `_token_type_ids` whenever `emit_token_type_ids=True`, synthesizing zeros if absent) and pops raw
  `input_ids`/`attention_mask`/`token_type_ids` keys so `SampleWindowAndFrameOp` slices them cleanly.
- **Backend versions:** `TextSpec.backend_versions()` (recorded in `ExecutedConfig` and cache fingerprints) reports
  `{"tokenizers": ...}` for `kind == "file"`, `{"tokenizers": ..., "huggingface_hub": ...}` for `kind == "hf"` (using
  `importlib.metadata.version` guarded against `PackageNotFoundError`, never importing Rust/HTTP libraries at metadata
  inspection time), and `{}` for `kind == "pretokenized"`.

#### 3.3 Built-In Text Presets, `from_uk_lex`, & Text Recipes

Four offline-constructible text presets (3 tokenizer-free task templates + 1 ungated model-family preset) registered in
`PRESET_REGISTRY` by `xylax.text.presets`:

| Preset                    | `tokenizer`                                                                                                   | `max_length`                                             | Truncation / Pair                                     | Target Contract / Golden Oracle                                                                     |
| :------------------------ | :------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------- | :---------------------------------------------------- | :-------------------------------------------------------------------------------------------------- |
| `text_classification_512` | `None` (caller supplies via `.replace(tokenizer=...)`)                                                        | 512                                                      | `head` / `head`                                       | Single-label (`labeled=True`); task template                                                        |
| `text_multilabel_512`     | `None` (caller supplies)                                                                                      | 512                                                      | `head_tail` / `head_tail` (`head_ratio=0.5`)          | Multi-label (`num_classes` set via `.replace(num_classes=...)`); task template                      |
| `text_pair_512`           | `None` (caller supplies)                                                                                      | 512                                                      | `head` (`text_pair=True`, `emit_token_type_ids=True`) | Single-label; task template                                                                         |
| `modernbert`              | `TokenizerConfig.from_hf("answerdotai/ModernBERT-base", revision="8949b909ec900327062f0ebf497f51aef5e6f0c8")` | 512 (override `.replace(max_length=8192)` for long docs) | `head_tail` / `head_tail`                             | Single-label (`num_classes=None`; override for UK-LEX); golden oracle: `transformers.AutoTokenizer` |

Note: `text_multilabel_512` leaves `num_classes=None` so the template preset stays dataset-agnostic at construction
time; `TextSpec.compile_with_artifacts()` enforces `num_classes >= 1` whenever `labeled=True` and
`label_mode == "multi_label"`, raising a `ValueError` naming `.replace(num_classes=...)`.

Standalone text tokenizer recipes for gated `google/embeddinggemma-300m` (`max_length=2048`, `HF_TOKEN` or local
`tokenizer.json`) and SentencePiece `DeBERTa-v3` (`wrap(..., adapter=...)` + `TokenizerConfig.pretokenized(...)`) will
be documented in [presets.md](../presets.md).

**`from_uk_lex` (`src/xylax/text/host/sources/uk_lex.py`):**

- **Signature:**
  `from_uk_lex(root: str | Path, *, split: UKLexSplit = "train", subset: UKLexSubset = "uk_lex69", years: Sequence[int] | None = None, allow_symlinks: bool = False) -> RecordSource`
  where `UKLexSplit = Literal["train", "dev", "test", "all"]` and `UKLexSubset = Literal["uk_lex69", "uk_lex18"]`.
- **Local release builder ([02-sources.md](./02-sources.md) §6):** Searches
  `(root, root / "uklex_v2.0", root / "uklex_v1.0")` for `uk-lex69.jsonl` or `uk-lex18.jsonl` (raising `ValueError` if
  multiple contain it, `FileNotFoundError` if none), enforces `PathGuard` (`allow_symlinks=False`), and delegates JSONL
  scanning, lazy byte-offset storage, `data_type` split filtering (`split=None, split_column=None` when `split="all"`),
  and canonical 69-class / 18-class `class_to_index` mapping directly to
  `xylax.sources.from_manifest(..., format="jsonl", in_memory="auto", metadata_columns=("id", "year", "data_type"), columns={"label": "labels"}, class_to_index=...)`.
  A lightweight `_UKLexRecordSource` wrapper (`RecordSource` + `ColumnarMetadataSource`) builds a compact 3-column Arrow
  metadata table (`example_id`, `year: int64`, `data_type` — failing closed on missing/empty `id` or missing/non-integer
  `year`, replacing `id` with `example_id`, and reporting `split="all"` when `split == "all"`) with a lazy per-process
  tuple cache cleared in `__getstate__` for O(1) `get_record_metadata(idx)`, constructs clean 3-key
  `{"text", "label", "metadata"}` records on `__getitem__` (joining non-empty trimmed `title`/`body` via `"\n\n"`,
  failing closed if both are blank), and implements `record_keys()`, `child_sources()`, `describe_source()`,
  `provenance()`, and `release_handles()`. When `years` is supplied, validates and canonicalizes sorted unique integers
  and slices via existing `filter_by_metadata(year_in=sorted_years).select_with_digest(source)` +
  `IndexedRecordSource(source, indices, pre_filter_digest=digest)` (zero `grain` import, zero `.table` materialization).
  Never downloads from Zenodo; `xylax.text.datasets` registers
  `DatasetInfo("uk_lex", "text", "multi_label_classification", "modernbert", builder="xylax.text.datasets.from_uk_lex")`
  so `xylax.load("uk_lex", ...)` directs callers to `from_uk_lex`.

### 4. Multimodal Vision+Text Composition (`xylax.multimodal`)

#### 4.1 `VisionTextSpec`, Schema, and Branch Plan Merger

`src/xylax/multimodal/schema.py` defines `IMAGE = "image"` and `PATH = "path"`, re-exports the text key constants
(`TEXT`, `TEXT_PAIR`, `INPUT_IDS`, `ATTENTION_MASK`, `TOKEN_TYPE_IDS`, `LABEL`, `METADATA`) from `xylax.text.schema`,
and defines `VisionTextSample` TypedDict.

`VisionTextSpec` (`src/xylax/multimodal/specs.py`) composes `VisionClassificationSpec` and `TextSpec` directly without
mirroring their fields or editing `VisionClassificationSpec`:

```text
VisionTextSpec(PipelineSpec)
├── vision: VisionClassificationSpec    (validated: labeled=False, label_mode="single_label", num_classes=None,
│                                        one_hot_labels=False, bce_target=False, mixup_alpha=0, cutmix_alpha=0,
│                                        label_smoothing=0, augment_eval=False, num_repeats=1, no multi-view eval_view_config)
├── text: TextSpec                      (validated: labeled=False, label_mode="single_label", num_classes=None,
│                                        multi_label_encoding="indices", one_hot_labels=False, label_smoothing=0)
├── labeled: bool = True
├── label_mode: LabelMixMode = "single_label"       (rejects "event_frames")
├── multi_label_encoding: MultiLabelEncoding = "indices"
├── num_classes: int | None = None
├── one_hot_labels: bool = False
├── label_smoothing: float = 0.0                    (forbidden > 0.0 for multi_label; disabled in mode="eval")
└── keep_hard_label_in_metadata: bool = True

Convenience constructor:
  VisionTextSpec.from_branches(
      vision: VisionClassificationSpec | str,
      text: TextSpec | str,
      *,
      labeled: bool = True,
      label_mode: LabelMixMode = "single_label",
      multi_label_encoding: MultiLabelEncoding = "indices",
      num_classes: int | None = None,
      one_hot_labels: bool = False,
      label_smoothing: float = 0.0,
      keep_hard_label_in_metadata: bool = True,
  ) -> VisionTextSpec
```

- `VisionTextSpec.from_branches(...)` resolves string preset names via `PRESET_REGISTRY`, resets unimodal
  label/mixing/repeat settings on both branches (on `vision`:
  `labeled=False, label_mode="single_label", num_classes=None, mixup_alpha=0.0, cutmix_alpha=0.0, label_smoothing=0.0, one_hot_labels=False, bce_target=False, augment_eval=False, num_repeats=1`;
  on `text`:
  `labeled=False, label_mode="single_label", multi_label_encoding="indices", num_classes=None, one_hot_labels=False, label_smoothing=0.0`),
  validates single-view eval, and constructs `VisionTextSpec`.
- `VisionTextSpec.with_tokenizer(tokenizer: TokenizerConfig | Mapping[str, Any] | None) -> Self` returns
  `self.replace(text=self.text.replace(tokenizer=tokenizer))` without changing dataclass fields or `preset_hash()`.
- `resolve_artifacts(data_dir=None)` checks `self.text.tokenizer is not None` (raising a `ValueError` naming
  `spec.with_tokenizer(...)` if unset) and delegates to `self.text.resolve_artifacts(data_dir=data_dir)`.
- `compile(...)` delegates to `self.compile_with_artifacts(..., artifacts=self.resolve_artifacts(data_dir=None))`.
- `backend_versions()` merges `self.vision.backend_versions()` and `self.text.backend_versions()`.

**Branch plan merging (`_merge_branch_plans` in `src/xylax/multimodal/specs.py`):**

Compiles `vision_plan = self.vision.compile(mode, start_cutpoint=start_cutpoint, ...)` and
`text_plan = self.text.compile_with_artifacts(mode, artifacts=artifacts, start_cutpoint=start_cutpoint, ...)`.

Host-stage merge by `start_cutpoint`:

- `start_cutpoint is None`: strips each branch's leading `SelectInputKeys`, unions their `accepted_keys` (plus `"label"`
  when `self.labeled`), prepends one sorted `SelectInputKeys`, sets
  `preprocess = (merged_select,) + vision_preprocess_body + text_preprocess_body + (NormalizeLabelTransform if labeled)`,
  sets `augment = vision_augment + text_augment` in fixed order (`vision` -> `text`), and concatenates
  `required_input_keys` OR-groups (e.g., `("image", "path")` for vision, `("text",)` for text, and `("label",)` when
  `self.labeled`; callers with custom column names project via `columns={"image": ..., "text": ...}`).
- `start_cutpoint == "host_preprocessed"`: sets `preprocess = ()`, sets `augment = vision_augment + text_augment`, and
  sets `required_input_keys` from `text_plan.host.required_input_keys` plus `("image",)` (note
  `VisionClassificationSpec.compile(..., start_cutpoint="host_preprocessed")` emits empty `required_input_keys=()`, so
  `_merge_branch_plans` preserves text's cached scratch-key requirements alongside optional `("label",)`).
- `start_cutpoint == "host_ready"`: sets `HostStage(preprocess=(), augment=(), required_input_keys=())`.

Cross-cutpoint merge invariants:

1. **Flat device stage:** Concatenates
   `device_ops = vision_plan.device.ops + text_plan.device.ops + (PrepareLabelsOp if needed)` into one flat
   `DeviceStage`. Sequential `op_index` assignment stays deterministic, disjoint, transparent in `bundle.describe()`,
   and compatible with `_cache_tail_plan`'s stochastic preprocess count (0 for both branches).
1. **Fail-closed leaf-level schema merge:** Merges `host_schema` and `device_schema` leaf maps across branches via
   `BatchSchema.to_leaves()` / `BatchSchema.from_leaves()` (preserving nested `view_metadata` sub-schemas from
   single-view `EvalViewConfig`), raising `ValueError` on any non-coordinate leaf key collision (top-level coordinate
   keys from `coordinate_schema_fields()` in `src/xylax/core/specs.py` are `padding_mask`, `global_record_index`,
   `epoch`, `view`, `batch_index`, and optional `repetition_index`), and adds `"label"` when `self.labeled`.
1. **Cutpoints, descriptors, & layout:** Intersects `supported_cutpoints` yielding `HOST_CUTPOINTS`, forwards
   `vision_plan.view_descriptors` (preserving single-view `EvalViewConfig` metadata tracking) and
   `text_plan.resolved_artifacts`, sets `num_repeats = 1`, and sets `layout = None` (multimodal callers invoking
   `xylax.compute_feature_stats(bundle, feature_key="image", ...)` pass integer axes rather than named feature axis
   strings).

#### 4.2 Built-In Multimodal Presets, `from_mm_imdb`, and Multimodal Registry Entries

Promote `CLIP_NORM` (currently private `_CLIP_NORM` in `src/xylax/vision/presets.py`) to `src/xylax/vision/specs.py`
without touching any existing vision preset field or hash, and define `SIGLIP_NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`
in `src/xylax/multimodal/presets.py`. `xylax.multimodal.presets` registers four presets (1 tokenizer-free task template

- 3 ungated model-family presets):

| Preset                  | Vision Branch (`labeled=False`)                                                                                                   | Text Branch (`labeled=False`)                                                                                                                                     | Default Target / Golden Oracle                                                                                                                           |
| :---------------------- | :-------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `multimodal_fusion_224` | `transfer_224` (224 px bicubic, `IMAGENET_NORM`, random resized crop + flip)                                                      | `TextSpec(max_length=512, train_truncation="head_tail", eval_truncation="head_tail", tokenizer=None)`                                                             | `labeled=True`, `single_label` (override `label_mode="multi_label", num_classes=23` for MM-IMDb); task template                                          |
| `clip_224`              | `clip_image_224` (224 px bicubic, `val_resize_size=224`, `CLIP_NORM`, NCHW)                                                       | `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), `max_length=77`, `pad_token_id=49407`, `multi_text_policy="random_train_first_eval"` | `labeled=False` (contrastive); golden oracle: `transformers.CLIPTokenizerFast` (`pad_token_id=49407`; override `pad_token_id=0` for `open_clip`)         |
| `siglip2_224`           | 224 px bilinear direct resize (`val_resize_size=None`, `crop_type="none"`), `SIGLIP_NORM`, NCHW (matching `SiglipImageProcessor`) | `google/siglip2-base-patch16-224` (`75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`), `max_length=64`, `lowercase=True`, `pad_token_id=0`                               | `labeled=False` (contrastive); golden oracle: `transformers.AutoTokenizer` (`pad_token_id=0`, trailing `<eos>` via `add_eos_token`)                      |
| `biomedclip_224`        | `clip_image_224` (224 px bicubic, `val_resize_size=224`, `CLIP_NORM`, NCHW)                                                       | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (`9f341de24bfb00180f1b847274256e9b65a3a32e`), `max_length=256`, `emit_token_type_ids=False`            | `labeled=False` (override `labeled=True, label_mode="multi_label", num_classes=96` or `64` for ArxivCap-60k / BIOMEDICA-15k); golden oracle: `open_clip` |

**`from_mm_imdb` (`src/xylax/multimodal/host/sources/mm_imdb.py`):**

- **Signature:**
  `from_mm_imdb(root: str | Path, *, split: TrainValTestSplit = "train", version: MMImdbVersion = "auto", allow_symlinks: bool = False) -> TabularRecordSource`
  where `MMImdbVersion = Literal["auto", "1.0", "2.0"]` and `TrainValTestSplit` is imported from `xylax.sources._types`.
- **Local release layout & fail-closed contract:** Reads extracted MM-IMDb 1.0 (`split.json`—mapping `split="val"` to
  upstream `"dev"` or `"val"`, failing closed if both keys exist—+ `<id>.json` and `<id>.jpeg` under `root` or
  `root/dataset/`) or MM-IMDb 2.0 (IDKG—Incorporating Domain Knowledge Graph, ACM MM '23—`imdbtrain.txt`, `imdbdev.txt`
  for `split="val"`, `imdbtest.txt` under `root` or `root/processor/` + `<id>.json` and `<id>.jpg` with `.jpeg` fallback
  under `root`, `root/dataset/`, or `root/imdb/`) under `PathGuard`, with an actionable `ValueError` hint pointing
  `split="dev"` callers to `split="val"`. `version="auto"` rejects ambiguous directories containing both layouts
  (`ValueError`) or neither (`FileNotFoundError`). Missing image or JSON files fail closed (`FileNotFoundError`); genres
  outside the canonical sorted 23-genre constant `MM_IMDB_23_GENRES` are dropped, remaining canonical genre indices are
  deduplicated and sorted, and any split entry with zero remaining canonical genres fails closed (`ValueError`). Bare
  string `plot` entries (MM-IMDb 2.0) are normalized to `[plot]`; every element of `list[str]` is whitespace-stripped,
  empty elements are dropped, and missing, non-string, or empty-after-stripping `plot` entries fail closed with
  `ValueError`.
- **Schema & memory:** Emits `"image"` (path column, never eagerly decoding JPEGs), `"text"` (`list[str]` of plot
  summaries), `"label"` (`int64` genre index list), `example_id = imdb_id`, optional integer `year` (`None` when
  absent/unparseable), and explicit scalar `metadata_columns=("year", "imdb_id")` (excluding plot text from
  `metadata.arrow`).

**Multimodal `DATASET_REGISTRY` entries (`xylax.multimodal.datasets`):**

- `DatasetInfo("mm_imdb", "multimodal", "multi_label_classification", "multimodal_fusion_224", builder="xylax.multimodal.datasets.from_mm_imdb")`
- `DatasetInfo("arxivcap", "multimodal", "multi_label_classification", "biomedclip_224")` (`builder=None`, matching
  `audioset`)
- `DatasetInfo("biomedica", "multimodal", "multi_label_classification", "biomedclip_224")` (`builder=None`, matching
  `audioset`)
- Generic-loader recipes (`from_manifest`, `from_arrow`, `from_hf`) for `ArxivCap-60k` (96 classes) and `BIOMEDICA-15k`
  (64 classes) will be documented in [datasets.md](../datasets.md).

______________________________________________________________________

## Alternatives Considered

### Alternative A: Mirrored `VisionImageConfig` and `TextBranchConfig` Dataclasses

- **Pros:** Hides classification-only fields (`labeled`, `num_classes`, `mixup_alpha`, `cutmix_alpha`,
  `label_smoothing`, `one_hot_labels`, `bce_target`, `num_repeats`) from autocomplete when inspecting
  `VisionTextSpec.vision`.
- **Cons:** Duplicates 19 image/eval fields (`18` image + `eval_view_config`, which is retained for single-view eval)
  and 8 text fields across parallel config hierarchies, requires ongoing field-parity tests and mixin plumbing to
  prevent drift, touches `xylax.vision` spec internals, and forces another mirrored branch config class for every future
  modality combination (such as `AudioTextSpec`).
- **Reason for Rejection:** `VisionClassificationSpec(labeled=False)` already exists (used by `clip_image_224` and
  `mae`) and preserves peer payload keys. Composing `VisionClassificationSpec(labeled=False)` and
  `TextSpec(labeled=False)` directly via `VisionTextSpec.from_branches(...)` requires zero edits to
  `VisionClassificationSpec` fields, `DecodeVisionImage`, or any of the 40 pinned vision `preset_hash()` digests
  (limiting `xylax.vision` changes to `CLIP_NORM` promotion, re-export shims, and
  `CorruptedVisionSpec.compile_with_artifacts` passthrough), and generalizes directly to future multimodal pairs.

### Alternative B: Embedding Live Custom Python `Tokenizer` Objects in `TokenizerConfig`

- **Pros:** Lets callers pass a live `sentencepiece` or `tiktoken` object directly into `TextSpec(tokenizer=...)`
  without a source wrapper.
- **Cons:** Breaks `TextSpec.from_json(spec.to_json())` round-tripping and `_SerializableConfig` JSON-only
  serialization, risks unpicklable C-extension handles or transitive `torch`/`transformers` references inside workers,
  and duplicates `xylax.sources.wrap(..., adapter=..., fingerprint=...)`.
- **Reason for Rejection:** `xylax.sources.wrap(..., adapter=..., fingerprint=...)` paired with
  `TokenizerConfig.pretokenized(pad_token_id=...)` already enforces pickle protocol 5 worker preflight and
  `"user_fingerprint"` cache/replay provenance while keeping `TokenizerConfig` JSON-serializable.

### Alternative C: Scoped `ContextVar` Resolution or Adding `data_dir` to Abstract `PipelineSpec.compile(...)`

- **Pros:** A load-scoped `ContextVar` leaves `PipelineSpec` signatures untouched; adding `data_dir` and
  `resolved_artifacts` directly to abstract `PipelineSpec.compile(...)` avoids adding a concrete helper method on
  `PipelineSpec`.
- **Cons:** A `ContextVar` hides `data_dir` in implicit ambient state invisible to static typing and standalone
  `spec.compile()` calls; adding new kwargs to abstract `PipelineSpec.compile(...)` requires updating all 8 existing
  built-in spec classes and breaks external third-party `PipelineSpec` subclasses written against the v2.0.0 4-parameter
  signature.
- **Reason for Rejection:** `PipelineSpec.resolve_artifacts(data_dir)` returning
  `ResolvedArtifacts(provenance, runtime)` paired with concrete `PipelineSpec.compile_with_artifacts(...)` keeps
  file/network I/O explicit, statically typed under `ty`, and backward-compatible with all 8 existing and third-party
  specs.

### Alternative D: Host `missing_modality_policy="mask_and_zero"`, Device `ModalityDropoutConfig`, and Device `TokenDropoutConfig` in v1

- **Pros:** Supports incomplete multimodal rows without pre-filtering and runs stochastic modality/token dropout inside
  the input pipeline.
- **Cons:** Introduces five cross-stage hazards: host-zeroed `uint8` images get mutated by `RandAugment` and shifted to
  `-mean / std` by `NormalizeImage`; all-zero `attention_mask` triggers `0 * NaN = NaN` gradients in standard JAX
  attention backprop and breaks CLIP `argmax` pooling; `padding_mask=False` sentinel rows require special gating; safe
  token dropout needs special-token protection masks; and ViT/Transformer encoders still spend full compute on zeroed
  inputs. Also requires creating and maintaining `xylax.text.device` and `xylax.multimodal.device` subpackages.
- **Reason for Rejection:** Filtering incomplete rows via `MetadataFilter` and applying post-encoder modality dropout in
  model code (matching `mae` and `beats` model-side masking in [presets.md](../presets.md)) avoids these numerical
  hazards, skips wasted encoder FLOPs, and eliminates both new `*.device` subpackages in v1.

### Alternative E: Explicit Per-Branch RNG `op_index` Offsets in `core/engine.py` and `jax/stages.py`

- **Pros:** Keeps text `random_window` draws bit-identical when unrelated vision augmentations are toggled during
  multimodal ablations.
- **Cons:** Requires modifying `HostStage`, `_apply_host_transforms`, `DeviceStage.__call__`, and `_cache_tail_plan`'s
  offset calculation (which currently counts `sum(op.is_stochastic for op in full_plan.host.preprocess)`), adding core
  engine complexity that vision and acoustic specs do not use.
- **Reason for Rejection:** Concatenating branch ops in fixed deterministic order (`vision` -> `text`) assigns unique
  coordinate-addressed `op_index` values and preserves `_cache_tail_plan` offset math with zero core engine changes.

### Alternative F: Shipping `deberta_v3_512`, Gated `embeddinggemma_2048`, and Single-Integer Size Variants as Built-In Presets

- **Pros:** Exposes more named model presets in `PRESET_REGISTRY` out of the box.
- **Cons:** `microsoft/deberta-v3-base` ships only SentencePiece `spm.model` on Hub (HTTP 404 under standalone Rust
  `tokenizers`); `google/embeddinggemma-300m` is gated (HTTP 401 without license acceptance and `HF_TOKEN`); and
  duplicating presets solely for `max_length` or `image_size` (`modernbert_512` vs. `8192`, `siglip2_224` vs. `384`)
  inflates permanent pinned-hash contracts instead of using `.replace(...)`.
- **Reason for Rejection:** Every model-family built-in preset must construct offline and resolve anonymously against a
  verified `tokenizer.json` with `[golden]` parity tests, and single-integer size variants belong in `.replace(...)`
  overrides rather than duplicate permanent preset hashes. `EmbeddingGemma` and `DeBERTa-v3` will be documented as
  standalone recipes in [presets.md](../presets.md).

### Alternative G: In-Memory `TabularRecordSource`, One-Off `UKLexRecordSource`, or Auto-Downloading for `UK-LEX` and `MM-IMDb`

- **Pros:** Loading `UK-LEX` directly into memory avoids random disk seeks; a dataset-specific `UKLexRecordSource`
  avoids touching `xylax.sources.tabular`; auto-downloading skips a manual fetch step.
- **Cons:** Loading `~250 MiB` of UK-LEX statutes into an in-memory `TabularRecordSource` duplicates `~1.0 GiB` across 4
  spawned Grain workers (tripping `engine.py`'s `256 MiB` spawn-RAM warning). A bespoke `UKLexRecordSource` duplicates
  `ColumnarMetadataSource`/`provenance` and leaves `from_manifest(..., format="jsonl")` unfixed for large user corpora.
  Auto-downloading inside `from_uk_lex` or `from_mm_imdb` violates [02-sources.md](./02-sources.md) §6 and would couple
  `xylax.text` to `xylax.vision`'s ImageFolder-only Zenodo downloader or unauthenticated, rate-limited Google Drive
  links.
- **Reason for Rejection:** Adding lazy byte-offset JSONL support (`in_memory="auto"`) directly to
  `xylax.sources.from_manifest` solves multi-worker JSONL RAM amplification once for every user dataset, keeps
  `from_uk_lex` a thin local builder matching all vision builders, and obeys [02-sources.md](./02-sources.md) §6.

### Alternative H: Upstream Curation Helpers and Subset-Sized Registry Keys for `ArxivCap-60k` / `BIOMEDICA-15k`

- **Pros:** Automates subsampling 6.4M `ArxivCap` and 24M `BIOMEDICA` corpora into 60k/15k splits and mirrors derived
  benchmark names in `DATASET_REGISTRY`.
- **Cons:** Multi-million-row tar/Parquet subsampling and taxonomy filtering embed paper-specific ETL logic that cannot
  run in offline CI and breaks whenever upstream Hub layouts shift; subset-sized registry keys (`arxivcap_60k`,
  `biomedica_15k`) tie global registry entries to fixed row counts instead of canonical upstream datasets.
- **Reason for Rejection:** Generic disk/Hub loaders (`from_manifest`, `from_arrow`, `from_hf`) cover curated tables
  directly (matching `AudioSet`), and canonical `"arxivcap"` / `"biomedica"` registry names match `xylax`'s dataset
  naming convention while [datasets.md](../datasets.md) will document the 60k/15k multi-label recipes.

### Alternative I: Bundling `transformers`/`sentencepiece`, Dynamic Padding, Sequence Packing, or `[B, K, L]` Multi-Chunk Eval

- **Pros:** Covers SentencePiece `.model` natively, minimizes per-batch padding waste in PyTorch-style loops, supports
  packed causal LM pretraining, or evaluates long documents across multiple fixed chunks.
- **Cons:** `transformers` pulls heavy transitive dependencies and `sentencepiece` adds a native C++ dependency outside
  standalone Rust `tokenizers`; dynamic per-batch padding triggers XLA recompilation on every new batch length;
  multi-document sequence packing breaks 1-to-1 Feistel shuffling and `O(1)` `ReplayState`; and `[B, K, L]` multi-chunk
  eval multiplies batch rank and memory in v1.
- **Reason for Rejection:** Standalone Rust `tokenizers` + stdlib `tokenizer_config.json` keeps dependencies minimal,
  and strict 1-record-to-1-slot static `[B, L]` shapes preserve `xylax`'s core engine and XLA compilation invariants.

______________________________________________________________________

## Non-Functional Requirements

- **Security & Untrusted Input Safety:**
  - Fixed host safety constants enforce `MAX_TEXT_BYTES = 4 MiB` total UTF-8 per record, `MAX_TEXT_ITEMS = 64` items for
    `list[str]`, `MAX_TOKENIZER_BYTES = 128 MiB`, `MAX_TOKENIZER_CONFIG_BYTES = 1 MiB`, and
    `MAX_JSONL_LINE_BYTES = 16 MiB` (via bounded `readline(16 MiB + 1)`) before invoking Rust `tokenizers` or
    `json.loads`. Error messages log record IDs and byte/item counts, never raw document prose.
  - Local builders (`from_uk_lex`, `from_mm_imdb`) enforce `PathGuard` (`allow_symlinks=False`, containment within
    `root`), and `TokenizerConfig.filename` rejects absolute paths, `..` traversal, `\`, and `\x00`.
  - Workers read bounded bytes, verify `sha256(raw) == expected_sha256` in memory, and load via
    `Tokenizer.from_buffer(raw)` (eliminating TOCTOU races and failing fast on tampered files).
- **Performance, Memory & `/dev/shm` Economics:**
  - Compact `int32` (`input_ids`, optional `token_type_ids`) + `bool` (`attention_mask`) keeps `/dev/shm` at `20.0 MiB`
    for `max_length=8192`, `global_batch_size=64`, `num_workers=4`, `per_worker_buffer_size=2` when
    `emit_token_type_ids=False` (below Docker's `64 MiB` default and `3.2×` smaller than two `int64` arrays; `36.0 MiB`
    and `2.67×` smaller than three `int64` arrays when `emit_token_type_ids=True`).
  - Lazy byte-offset JSONL indexing in `from_manifest(..., in_memory="auto")` scales worker pickle size at
    `~12 B/row + in-memory metadata/path columns` (estimated pending measurement: `<2 MiB` per worker for UK-LEX
    `train`, `~6–10 MiB` for 60k-row image-path `ArxivCap-60k`), with streaming split filtering keeping construction RAM
    bounded.
  - Leaf-level `excluded_text_columns(columns)` keeps `metadata.arrow` and `MetadataSidecar` free of full document prose
    with zero hot-loop dict copying.
  - Worker Rayon threadpool clamping (`TOKENIZERS_PARALLELISM=false`, `RAYON_NUM_THREADS=1` inside `_WorkerInitFn`, plus
    main-process `setdefault`) prevents Rust threadpool oversubscription across Grain workers.
- **Backward Compatibility & Rollout Safety:**
  - Zero modifications to `VisionClassificationSpec` dataclass fields, `DecodeVisionImage` dataclass fields, or any of
    the 40 pinned vision `preset_hash()` values.
  - `PipelinePlan.resolved_artifacts` is omitted from `ExecutedConfig` v2 when empty, preserving bit-identical
    `ExecutedConfig.sha256()` and `ReplayState` digests for all existing vision and acoustic pipelines.
  - `PrepareLabelsOp` remains re-exported from `xylax.vision.device.mixing`, and `TrainValSplit` / `TrainTestSplit` /
    `TrainValTestSplit` remain re-exported from `xylax.vision.host.sources._catalog`.
  - **Intentional default-metadata / `source_digest()` change for `"text"` columns:** Existing sources with a literal
    `"text"` or `"text_pair"` column loaded with `metadata_columns=None` (e.g., ASR datasets such as
    `"hf:hf-internal-testing/librispeech_asr_dummy"`) will no longer auto-retain `"text"` in `get_record_metadata()`,
    updating their `source_digest()`. Callers requiring `"text"` in metadata pass `metadata_columns=["text", ...]`.

______________________________________________________________________

## Risks & Limits

| Risk / Limit                                                                                              | Impact                                                                                                                                                                                                                                                                                                                | Mitigation                                                                                                                                                                                                                                                                     |
| :-------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Unpinned `TokenizerConfig.from_hf(..., revision=None)`, air-gapped nodes, or multi-host shared `data_dir` | Upstream Hub edits change resolved SHA-256 and invalidate caches/replays; concurrent multi-host `hf_hub_download` calls risk 429s, NFS lock contention, or cross-host SHA divergence when `revision=None`; online `hf_hub_download` does not cache 404s for absent `tokenizer_config.json`.                           | Pin 40-hex commit SHAs on built-in presets, probe local HF cache (`local_files_only=True`) first when pinned `tokenizer.json` is cached locally, catch `LocalEntryNotFoundError` under `HF_HUB_OFFLINE`, and recommend pre-staged / node-local `data_dir` for multi-host runs. |
| `VisionTextSpec` + `CachePolicy(cutpoint="auto")` in training mode                                        | Stochastic vision crops force `"host_preprocessed"`, materializing uncompressed decoded `uint8[H, W, 3]` images (~5–20× typical photographic JPEG size, higher on heavily compressed imagery) alongside compact token IDs, and changing either branch invalidates the joint store.                                    | Document `cache=None` as the default for NVMe JPEG multimodal training and `cutpoint="host_ready"` for deterministic eval caching; defer decoupled branch/overlay caching to Future Improvements.                                                                              |
| `multi_text_policy="random_train_first_eval"` on uncached training (`clip_224`, `MM-IMDb`)                | `TokenizeUnwindowedTextOp` runs in `HostStage.preprocess` and tokenizes all `M <= 64` candidates per record even though `SampleWindowAndFrameOp` selects 1 per epoch.                                                                                                                                                 | Keeps `spec.compile()` cache-independent and `"host_preprocessed"` numeric-only; callers with large `M` on text-only workloads can enable `CachePolicy(cutpoint="host_preprocessed")` to amortize Rust tokenization across epochs.                                             |
| Lazy byte-offset JSONL startup scan and random `os.pread` I/O on non-local/FUSE filesystems               | Initial indexing performs one `O(file_size)` sequential scan + SHA-256; per-record random seeks are slower than RAM reads on high-latency FUSE mounts.                                                                                                                                                                | Keep small manifests (`< 16 MiB`) in memory by default (`in_memory="auto"`), allow explicit `in_memory=True/False`, and recommend local NVMe or `from_arrow` for multi-epoch FUSE workloads.                                                                                   |
| `from_mm_imdb` in-memory plot storage and 26k–34k small-file startup I/O                                  | Holding one split's plot lists in `TabularRecordSource` duplicates across workers (estimated pending measurement: well below `preflight_worker_source`'s `num_workers * est_bytes` `256 MiB` threshold); scanning 26k–34k individual `<id>.json` files + `lstat` is slow on FUSE/NFS.                                 | `preflight_worker_source` alerts if worker spawn RAM crosses `256 MiB` / `25%` available RAM; recommend local NVMe staging or converting once to `from_arrow` on network mounts.                                                                                               |
| Silent truncation beyond `max_length`                                                                     | Long documents (`UK-LEX` statutes >8,192 tokens) lose content past `max_length` under `head` / `head_tail`.                                                                                                                                                                                                           | Expose `train_truncation="random_window"` and `head_tail` with configurable `head_ratio` and document `max_length` trade-offs in `docs/text.md`.                                                                                                                               |
| Unmapped auxiliary prose columns and post-hoc `project(leaf, ...)` under `metadata_columns=None`          | Secondary prose columns (e.g., `abstract`, `body`, `ocr_text`) and text columns renamed only via post-hoc `project()` after leaf construction remain auto-retained in `metadata.arrow` and `MetadataSidecar` (plus intentional default-metadata change for literal `"text"` columns noted in Backward Compatibility). | Pass `columns=` directly on columnar leaf builders and pass explicit `metadata_columns=[...]` on multi-prose-column scientific tables (`ArxivCap-60k`, `BIOMEDICA-15k`) as documented in [datasets.md](../datasets.md) and [sources.md](../sources.md).                        |
| Multimodal `224px` `/dev/shm` sizing in default Docker containers                                         | `VisionTextSpec` at `224px`, `B=64`, `max_length <= 512`, `num_workers=4`, `per_worker_buffer_size=2`, `dp_process_count=1` needs `73.5–74.5 MiB` `/dev/shm` (exceeding Docker's `64 MiB` default, tripping `check_dev_shm_preflight`).                                                                               | Document container `--shm-size` or lowering `per_worker_buffer_size` / `num_workers` in `docs/multimodal.md` (matching [vision.md](../vision.md)).                                                                                                                             |
| Future upstream release layout revisions (`UK-LEX`, `MM-IMDb`)                                            | Future re-packaged mirrors or releases may alter JSON keys or split filenames (current Zenodo `6355465` and IDKG layouts are verified in `## Detailed Implementation Plan`).                                                                                                                                          | Fail closed with explicit missing-file / missing-column error messages naming the expected layout; users with custom derived tables can load directly via `from_manifest` / `from_arrow`.                                                                                      |

______________________________________________________________________

## Additional Resources

- [AGENTS.md](../../AGENTS.md): Repository architecture rules, pinned `uv@0.11.16` lockfile workflow, isolated
  `artifact-staging/` oracle venv recipe, and verification commands.
- [01-architecture.md](./01-architecture.md): v2.0 Grain + NumPy host and pure-JAX device architecture, import firewall,
  PRNG, `HOST_CUTPOINTS` storage, `ExecutedConfig`, `MetadataSidecar`, and `ReplayState` invariants.
- [02-sources.md](./02-sources.md): Unified random-access `xylax.sources` architecture, `SchemaProjection` rules, and §6
  URI-vs-builder rule.
- [EGM.md](../../src/xylax/EGM.md): Package topology, global invariants, and verification commands.
- [presets.md](../presets.md) and [datasets.md](../datasets.md): Existing vision and acoustic preset/dataset
  documentation patterns.
- Upstream benchmarks: Chalkidis & Søgaard ACL 2022 UK-LEX (Zenodo `6355465`), MM-IMDb / MM-IMDb 2.0 (IDKG, ACM MM '23),
  `MMInstruction/ArxivCap`, `BIOMEDICA/biomedica_webdataset_24M`.

______________________________________________________________________

## Future Improvements

- **Static length-bucket text evaluation (`load_bucketed_text_eval`):** Mirror `xylax.vision.load_bucketed_eval`
  (`K <= 6` fixed sequence lengths such as `(256, 1024, 4096, 8192)`) to reduce padded attention compute on skewed
  long-document evaluation sets such as `UK-LEX` with bounded XLA compilations.
- **Decoupled multimodal text caching:** Add an index-aligned column-overlay `RecordSource` combinator or branch-scoped
  `CachePolicy` so multimodal users can cache compact tokenized text independently of compressed JPEGs without
  materializing decoded RGB bitmaps.
- **Additional multimodal pairs (`AudioTextSpec`):** Generalize multimodal plan merging once a second pair exists to
  compose `AudioPreset` and `TextSpec` for audio-caption retrieval and classification.
- **Dedicated generative/SSL text specs (`TextMLMSpec`, `TextCausalLMSpec`):** Follow `xylax.vision`'s separate-spec
  pattern (`VisionDINOv2Spec`, `VisionDenseSpec`) if masked language modeling or autoregressive single-example
  captioning/LM targets are needed later.
- **Opt-in missing-modality boundary guards:** If future datasets require incomplete rows without filtering, add host
  `SkipWhenInvalid` plus a post-normalization device `CanonicalizeModalityMasksOp` barrier with a NaN-safe non-empty
  text stub.

______________________________________________________________________

## Detailed Implementation Plan

Work is partitioned into five phases. Every phase leaves `ruff check .`, `ty check src/`, and its checkpoint test suite
passing.

### Phase 1: Packaging, Lockfile, Core Primitives & Corruption Taxonomy

#### 1. `pyproject.toml` (Modify)

- **Type / Scope:** Package configuration, extras, metadata, and static analysis settings.
- **Proposed Changes:**
  - Update `[project] description` to cover computer vision, acoustic, text, and multimodal recipes.
  - Add optional extra `text = ["tokenizers>=0.22.2", "huggingface-hub>=1.0"]`; add `tokenizers>=0.22.2` and
    `huggingface-hub>=1.0` to `[project.optional-dependencies] dev` and `[dependency-groups] dev`.
  - Add `"tokenizers"` and `"tokenizers.**"` to `[tool.ty.analysis] allowed-unresolved-imports`.
  - Keep `[project.optional-dependencies] golden` and `[tool.ruff.lint.per-file-ignores]` unchanged (tokenizer golden
    regeneration uses a PEP 723 script in Phase 5, keeping `transformers`, `open-clip-torch`, `sentencepiece`, and
    `torchvision` out of `uv.lock`).

#### 2. `uv.lock` (Modify)

- **Type / Scope:** Pinned dependency lockfile.
- **Proposed Changes:** Regenerate via the pinned `uv@0.11.16 lock` sequence in [AGENTS.md](../../AGENTS.md)
  (`UVX=$(devenv shell -- sh -c 'command -v uvx' | tail -1)`, `jj restore uv.lock`, `"$UVX" uv@0.11.16 lock`), verifying
  resolution succeeds across Python 3.11–3.13 with zero `torch`, `tensorflow`, or `transformers` in `[text]` resolution
  and zero direct `scipy` dependency (zero eager `scipy` import is verified by `test_package_support.sh`).

#### 3. `src/xylax/core/protocols.py` (Modify)

- **Type / Scope:** Core protocols and shared single-source `Literal` aliases.
- **Proposed Changes:** Declare `MultiLabelEncoding = Literal["indices", "multi_hot"]` and export it in `__all__`
  (matching `LabelMixMode`, not duplicated in `src/xylax/core/__init__.py`).

#### 4. `src/xylax/core/labels.py` (Create)

- **Type / Scope:** JAX-free core host label normalization and shared label-spec helpers.
- **Proposed Changes:**
  - Implement `@dataclass(frozen=True) class NormalizeLabelTransform` (`HostTransform`, with
    `@property def is_stochastic(self) -> bool: return False`) with fields `label_mode: LabelMixMode`,
    `num_classes: int | None = None`, `multi_label_encoding: MultiLabelEncoding = "indices"`,
    `label_key: str = "label"`, and `to_dict()`.
  - `__post_init__` validation (via `get_args(LabelMixMode)` / `get_args(MultiLabelEncoding)`): reject
    `label_mode == "event_frames"` (`ValueError`), non-`"indices"` `multi_label_encoding` under `"single_label"`
    (`ValueError`), `bool` (`TypeError`) or `< 1` (`ValueError`) for `num_classes`, and `num_classes is None` under
    `"multi_label"` (`ValueError`).
  - `__call__(sample, rng=None)` returns a non-mutating `sample | {self.label_key: normalized}` per §2 item 4:
    - Missing `label_key` raises `KeyError` naming `labeled=False` and `columns={'label': ...}`.
    - `single_label`: accepts integer scalar or 0-D integer array in `[0, 2**63 - 1]` (and `< num_classes` when set) ->
      `np.int64`; rejects `None`/`bool`/`np.bool_`/floats/strings (`TypeError`, with `class_to_index` hint on `str`),
      negative/overflow/out-of-range (`ValueError`), and 1-D sequences/arrays like `[3]` or `[10, 29]` with a
      `ValueError` pointing multi-label callers to `.replace(label_mode="multi_label", num_classes=...)`.
    - `multi_label` (`"indices"`): rejects `str`/`bytes`/`Mapping` before checking `len == 0` -> all-zero `float32[C]`;
      pre-checks Python sequence elements for `bool`/`np.bool_` before `np.asarray` (rejecting `[0, True]` with
      `TypeError`); rejects strings with a `class_to_index` hint, duplicates with a `multi_label_encoding="multi_hot"`
      hint (`ValueError`), and out-of-range values (`ValueError`).
    - `multi_label` (`"multi_hot"`): validates 1-D length-`C` vector of `{0, 1}` ints, `bool`, or finite floats in
      `[0.0, 1.0]` -> `float32[C]`.
  - Add JAX-free helpers `validate_label_spec_fields(...)` and `compile_label_contract(...)` (exported in
    `core/labels.py.__all__` alongside `NormalizeLabelTransform`) shared by `TextSpec` and `VisionTextSpec` to own
    7-field label validation (`labeled`, `label_mode`, `multi_label_encoding`, `num_classes`, `one_hot_labels`,
    `label_smoothing`, `keep_hard_label_in_metadata`), compile-time `num_classes >= 1` guards, `NormalizeLabelTransform`
    construction, host/device `"label"` `ArraySpec` derivation, and `PrepareLabelsOp` gating (`needs_prepare_labels`,
    `effective_smoothing`).

#### 5. `src/xylax/core/registry.py` (Modify)

- **Type / Scope:** Core modality registries and `DatasetInfo`.
- **Proposed Changes:**
  - Split `CorruptionModality = Literal["vision", "acoustic"]` from
    `Modality = Literal["vision", "acoustic", "text", "multimodal"]` and export `CorruptionModality` in
    `registry.__all__` (matching `Modality`, not re-exported in `core/__init__.py`).
  - Keep `DatasetInfo.modality` typed as `Modality` and update `DatasetInfo.__post_init__`'s error string to format
    `get_args(Modality)`.
  - Type `CORRUPTION_REGISTRIES` and `get_corruption_registry()` on `CorruptionModality`, validating against
    `get_args(CorruptionModality)` and raising a `ValueError` for any unsupported modality (including `"text"` and
    `"multimodal"`) whose message retains singular `"modality"` (e.g.,
    `f"Unsupported corruption modality {modality!r}; supported corruption modalities: {get_args(CorruptionModality)}"`)
    so `tests/test_modalities.py:75` stays green.

#### 6. `src/xylax/core/sources.py` (Modify)

- **Type / Scope:** URI loader dispatch error guidance.
- **Proposed Changes:** Broaden the unknown-prefix `ValueError` hint in `get_source_loader()` to reference `xylax.text`
  and `xylax.multimodal` alongside `xylax.vision` and `xylax.acoustic`.

#### 7. `src/xylax/core/specs.py` (Modify)

- **Type / Scope:** Core `_coerce_nested_config`, `ResolvedArtifacts`, `PipelinePlan`, `PipelineSpec`, and
  `_WrappedPipelineSpecMixin` contracts.
- **Proposed Changes:**
  - Add `import os` (for `os.PathLike[str]`), move `_ConfigT` and `_coerce_nested_config` from
    `src/xylax/vision/specs.py` into `src/xylax/core/specs.py`, and export `"ResolvedArtifacts"` and
    `"_coerce_nested_config"` in `core/specs.py.__all__`.
  - Factor shared `_validate_and_freeze_json_mapping(value, *, name)` (validates `isinstance(value, Mapping)` raising
    `TypeError`, verifies JSON-safety via `canonical_config_json` raising `TypeError` on unserializable values or
    non-string keys and `ValueError` on non-finite floats, and recursively converts any `Mapping`—including
    `MappingProxyType`—to `MappingProxyType` and `list`/`tuple` elements recursively into tuples) and
    `_thaw_frozen_value(value)` (recursively converts `MappingProxyType` to `dict` through `Mapping`, `list`, and
    `tuple`).
  - Add frozen `ResolvedArtifacts(provenance=MappingProxyType({}), runtime=MappingProxyType({}))`: validate and freeze
    `provenance` via `_validate_and_freeze_json_mapping`, and validate `isinstance(self.runtime, Mapping)` (`TypeError`)
    with shallow `MappingProxyType(dict(self.runtime))` (without JSON-validating opaque runtime handles).
  - Add `resolved_artifacts: Mapping[str, Any] = MappingProxyType({})` to `PipelinePlan`, validating/freezing via
    `_validate_and_freeze_json_mapping` in `__post_init__` and recursively thawing/re-freezing via `_thaw_frozen_value`
    in `__getstate__`/`__setstate__` with `state.get("resolved_artifacts", {})` fallback for pickled v2.0 plans.
  - Add concrete `PipelineSpec.resolve_artifacts(self, *, data_dir=None) -> ResolvedArtifacts` and concrete
    `PipelineSpec.compile_with_artifacts(self, mode, *, artifacts, start_cutpoint=None, mixing_scope="per_device", data_shards=1) -> PipelinePlan`
    (defaulting to `self.compile(...)`).
  - Delegate **only** `resolve_artifacts()` on `_WrappedPipelineSpecMixin` (never overriding `compile_with_artifacts()`
    so concrete wrapper specs are never bypassed).

#### 8. `src/xylax/core/executed_config.py` (Modify)

- **Type / Scope:** Canonical `ExecutedConfig` v2 builder.
- **Proposed Changes:** Add optional `resolved_artifacts: Mapping[str, Any] | None = None` to
  `build_executed_config_v2()` and `ExecutedConfig.from_v2()`, raising `TypeError` if `resolved_artifacts` is neither
  `None` nor a `Mapping`, and attaching `payload["pipeline"]["resolved_artifacts"]` only when non-empty.

#### 9. `src/xylax/core/engine.py` (Modify)

- **Type / Scope:** Grain host engine, Rayon thread clamping, and per-transform worker preflight.
- **Proposed Changes:**
  - At the top of `_WorkerInitFn.__call__` (before `assert_worker_isolation()`), unconditionally set
    `os.environ["TOKENIZERS_PARALLELISM"] = "false"` and `os.environ["RAYON_NUM_THREADS"] = "1"`.
  - Factor shared `_measure_worker_pickle_bytes(obj)` and return `est_bytes: int` (`0` when `num_workers <= 0`) from
    `preflight_worker_source()`.
  - Add
    `preflight_worker_transforms(transforms: Sequence[HostTransform], num_workers: int, *, source_bytes: int = 0) -> int`
    exported in `engine.__all__`:
    - Returns `transforms_bytes: int` alone (`0` when `num_workers <= 0`).
    - Pickles each `op` individually, raising `RuntimeError` on banned modules and `TypeError` on pickle errors (both
      naming `type(op).__name__`).
    - Emits the spawn-RAM warning only when `transforms_bytes > 0` and either
      `num_workers * transforms_bytes > threshold` or (`num_workers * source_bytes <= threshold` and
      `num_workers * (source_bytes + transforms_bytes) > threshold`).
  - Capture `source_bytes` from `preflight_worker_source` and call `preflight_worker_transforms` immediately after it
    (before `fn(0)` SHM estimation) whenever `num_workers > 0` in `iter_canonical_records()`, and whenever
    `num_workers > 0 and not skip_worker_preflight` in `build_host_iterator()`.

#### 10. `src/xylax/core/__init__.py` (Modify)

- **Type / Scope:** Core public re-exports.
- **Proposed Changes:** Export `NormalizeLabelTransform` and `ResolvedArtifacts` in `__all__` (keeping
  `preflight_worker_transforms` in `xylax.core.engine.__all__` alongside `preflight_worker_source` so
  `import xylax.core` never eagerly imports `engine.py` or `loguru`).

#### 11. `src/xylax/corruptions.py` (Modify)

- **Type / Scope:** Top-level corruption dispatcher.
- **Proposed Changes:** Update both `@overload` signatures and the implementation signature of
  `create_corruption_datasets()` to type `modality: CorruptionModality` (imported from `xylax.core.registry`),
  validating via `get_args(CorruptionModality)` and raising a `ValueError` naming supported corruption modalities for
  any unsupported modality (including `"text"` and `"multimodal"`).

#### 12. `tests/test_grain_engine_resources.py` (Modify) and `tests/test_core_labels_and_artifacts.py` (Create)

- **Type / Scope:** Engine worker-preflight and Phase 1 core primitive unit tests.

- **Proposed Changes:**

  - `tests/test_grain_engine_resources.py`: update the `engine.preflight_worker_source` monkeypatch in
    `test_build_host_iterator_preflights_worker_sources_before_reading_records` to return `0` (`int`), and add unit
    tests for `preflight_worker_transforms` (per-op attribution on banned modules and pickle errors, `num_workers == 0`,
    duplicate-warning suppression when `source_bytes` alone crosses threshold, and `iter_canonical_records` /
    `build_host_iterator` invocation).
  - `tests/test_core_labels_and_artifacts.py`: test `NormalizeLabelTransform` (`@property is_stochastic`, non-mutation,
    `label=""` rejection before `len == 0` under `multi_label` `"indices"`, `[0, True]` bool rejection, duplicate and
    single-label 1-D hints), `validate_label_spec_fields` / `compile_label_contract`, `ResolvedArtifacts` (`TypeError`
    on non-string keys / non-`Mapping` `runtime`, `ValueError` on non-finite floats, recursive freezing of
    dicts/lists/tuples), `PipelinePlan` (`resolved_artifacts` freezing, `replace(...)` with `MappingProxyType`,
    pickling, v2.0 unpickling fallback), `ExecutedConfig` `resolved_artifacts` validation/omission/inclusion,
    `CorruptionModality`, and `corruptions.py`.

- **Phase 1 Checkpoint:**

  - `uv run pytest tests/test_grain_engine_resources.py tests/test_core_labels_and_artifacts.py tests/test_modalities.py tests/test_registry.py tests/test_import_firewall.py`
  - `uv run ruff check . && uv run ty check src/`

### Phase 2: Sources (`LazyJsonlRecordSource`, Text Metadata Exclusion, Multi-Label JSONL) & JAX/Vision/Acoustic Plumbing

#### 13. `src/xylax/sources/_types.py` and `src/xylax/sources/__init__.py` (Modify)

- **Type / Scope:** Shared source constants, metadata-spec parsing, leaf text exclusion, and split/storage exports.
- **Proposed Changes:**
  - In `_types.py`:
    - Declare `CANONICAL_TEXT_PAYLOAD_KEYS = frozenset({"text", "text_pair"})`,
      `excluded_text_columns(columns: Mapping[str, str] | None = None) -> frozenset[str]` returning
      `CANONICAL_TEXT_PAYLOAD_KEYS | frozenset(columns[k] for k in CANONICAL_TEXT_PAYLOAD_KEYS if isinstance(columns, Mapping) and k in columns and isinstance(columns[k], str))`,
      `JsonlStorageMode = bool | Literal["auto"]`, and relocated `TrainValSplit`, `TrainTestSplit`, and
      `TrainValTestSplit`.
    - Extract
      `parse_metadata_columns_spec(metadata_columns, *, label, identity_keys) -> tuple[tuple[str, str], ...] | None`
      from `resolve_metadata_columns(...)` so both `resolve_metadata_columns` and `_index_lazy_jsonl` share upfront
      type/name/reserved-key validation without duplicating checks.
    - Default-exclude `CANONICAL_TEXT_PAYLOAD_KEYS` inside `resolve_metadata_columns(...)` when
      `metadata_columns is None` (`excluded_set = set(excluded) | CANONICAL_TEXT_PAYLOAD_KEYS`).
  - In `sources/__init__.py`: re-export `JsonlStorageMode` alongside `ManifestFormat`, `FolderLayout`, and
    `FolderExtensions`, and lazily re-export `LazyJsonlRecordSource` alongside `TabularRecordSource` (`TYPE_CHECKING`,
    `_SUBMODULE_EXPORTS`, `__all__`).

#### 14. `src/xylax/sources/tabular.py` (Modify)

- **Type / Scope:** Leaf text metadata exclusion, single-pass JSONL reader, `LazyJsonlRecordSource`, and multi-label
  `class_to_index`.
- **Proposed Changes:**
  - **Leaf text exclusion:** Add optional `excluded_metadata_columns: Collection[str] = ()` to `_make_leaf` and
    `_python_table_source`, passing `excluded_text_columns(columns)` (unioned with `path_columns`) across
    `from_manifest`, `from_records`, `from_columns`, and `from_arrow_table`.
  - **Multi-label `class_to_index` on JSONL:** Pass `list_string_allowed` separately from strictly scalar `pinned` so
    non-label pinned columns (`split_column`, `path_columns`, explicit `string_columns`) keep rejecting lists with
    `ValueError`, while `label_column` remains in `digest_header["pinned_string_columns"]` (with scalar-only precedence
    if `label_column` is also in explicit `string_columns`/`path_columns`/`split_column`). When `is_list` on
    `label_column` with `class_to_index` set, allow `pa.list_(pa.string())`, promote all-empty `[]` splits
    (`pa.list_(pa.null())`) to `pa.list_(pa.string())`, and reject non-string lists (e.g., integer lists) with
    `TypeError`.
  - **Single-pass JSONL schema tracker & hashing:** Factor one `_JsonlSchemaTracker` + bounded binary
    `readline(MAX_JSONL_LINE_BYTES + 1)` (`MAX_JSONL_LINE_BYTES = 16 MiB`) + inline `manifest_sha256` pass shared by
    both `_read_jsonl` (`in_memory=True`, eliminating the second file read for `file_sha256`) and `_index_lazy_jsonl`
    (`in_memory=False`), plus one shared `_compute_tabular_provenance(...)` helper for `TabularRecordSource` and
    `LazyJsonlRecordSource`.
  - **Sibling `LazyJsonlRecordSource` (keeping `TabularRecordSource` in-memory):**
    - Export `LazyJsonlRecordSource` in `tabular.py.__all__`. Add `in_memory: JsonlStorageMode = "auto"` to
      `from_manifest` and both `@overload` declarations, narrowing Overload 1
      (`columns=None, class_to_index=None, drop_unmapped=False`) to `TabularRecordSource | LazyJsonlRecordSource` and
      Overload 2 + implementation to `TabularRecordSource | LazyJsonlRecordSource | ProjectedRecordSource`; validate
      `bool | Literal["auto"]` (`TypeError`/`ValueError`) and reject `in_memory=False` on CSV/TSV (`ValueError`);
      `"auto"` activates lazy mode for JSONL files `>= 16 MiB`.
    - Before scanning in `_index_lazy_jsonl`, call `parse_metadata_columns_spec(...)`: when `metadata_columns` is
      explicit, buffer only `requested_sources | {"example_id"} | candidate_path_columns`; when `metadata_columns` is
      `None`, skip
      `(excluded_text_columns(columns) | RESERVED_METADATA_KEYS | {"metadata"}) - ({"example_id"} | candidate_path_columns)`
      upfront and drop any buffered column if a later row promotes it to a list (keeping `candidate_path_columns` and
      `"example_id"` intact). Run `_JsonlSchemaTracker` across all rows (preserving first-seen key order and types
      across unmatched splits), compare `_jsonl_text(row.get(split_column)) == split` with full `tabular.py:1025-1057`
      split validation parity and non-string `path_columns` `TypeError`, and record `(offset: int64, length: int32)`
      spans for matching rows.
    - At EOF, promote `resolved_paths` fields to `pa.string()` in `_schema`, run
      `resolve_metadata_columns(full_schema, metadata_columns, ...)` against the full-file schema (preserving all
      warnings/errors identically to `in_memory=True`), run `PathGuard`, slice buffered columns to
      `{src for _, src in pairs} | ({"example_id"} & present_names) | set(resolved_paths)`, and when that column set is
      empty construct `_meta`'s table via
      `pa.Table.from_batches([pa.record_batch({"_": pa.nulls(num_rows)}).select([])])` so `_meta._num_rows == num_rows`.
    - Public surface & lifecycle: expose `.kind` (`"manifest"`), `.dataset_name`, `.split`, `.schema`, `record_keys()`,
      `describe_source()` returning `{"kind": "tabular", "source_kind": "manifest", ...}` matching `TabularRecordSource`
      (preserving `ExecutedConfig.sha256()` parity across `in_memory=True/False`), `provenance()` memoized when
      `not stat_assets` and unmemoized when `stat_assets`, `.table` materialized on demand without caching on `self`,
      and post-`close()` `RuntimeError` on `__getitem__`, `get_record_metadata`, `iter_metadata_batches`, and `.table`
      (mirroring `ArrowIPCRecordSource`'s `_fd`, `_fd_pid`, `_lock`, `weakref.finalize`, `close()`, `release_handles()`,
      `__getstate__`/`__setstate__` lifecycle).
    - Delegate `get_record_metadata()`, `metadata_column_paths()`, `iter_metadata_batches()`, and `_iter_stat_entries()`
      directly to `_meta` (never materializing `.table`); emit identical `"kind": "tabular_manifest"` provenance headers
      for bit-identical `source_digest()` across `in_memory=True/False`.
    - On `__getitem__(idx)`, read `path_columns` from `_meta` and remaining payload columns via thread-safe `os.pread`
      on POSIX (locked `seek`/`read` fallback on non-POSIX), failing closed on short reads (`len(raw) != byte_length`)
      and coercing decoded cells to match `arrow_cell_value`: `"int"`/`"float"`/`"bool"` lists use fast-path
      `np.asarray(raw_list, dtype=...)` when `None not in raw_list` and fall back to
      `arrow_cell_value(pa.array([raw_list], field_type), 0)` when `None in raw_list`; `"str"`/`"null"` lists return
      `list(raw_list)`; scalars match `int -> float` promotion, missing keys -> `None`, and pinned/mixed ->
      `_jsonl_text`. Leave labels unmapped on the leaf source so `maybe_project(..., class_to_index=...)` owns label
      mapping.

#### 15. `src/xylax/sources/arrow.py` and `src/xylax/sources/hf.py` (Modify)

- **Type / Scope:** Leaf text metadata exclusion for `ArrowIPCRecordSource` and `HFRecordSource`.
- **Proposed Changes:** Add optional `excluded_metadata_columns: Collection[str] = ()` to
  `ArrowIPCRecordSource.__init__` and `HFRecordSource.__init__`, passing `excluded_text_columns(columns)` from
  `from_arrow` (updating `_metadata_fields` automatically for `mmap=False`) and `from_hf`.

#### 16. `src/xylax/jax/mixing.py` and `src/xylax/jax/__init__.py` (Modify)

- **Type / Scope:** Pure-JAX device label preparation.
- **Proposed Changes:** Promote `PrepareLabelsOp` and `_prepare_target_labels` from `xylax.vision.device.mixing` into
  `xylax.jax.mixing` (inlining the `[0, 1]` probability validation in `xylax.jax.mixing` so `xylax.jax` has zero
  `xylax.vision` imports), and export `PrepareLabelsOp` in `xylax.jax.__init__.__all__`.

#### 17. `src/xylax/jax/loader.py` (Modify)

- **Type / Scope:** Bundle orchestration, main-process artifact resolution, per-transform preflight, and `describe()`.
- **Proposed Changes:**
  - Update internal helpers with backward-compatible defaults:
    - `_compile_full_plan(spec, loader_options, topology, *, artifacts: ResolvedArtifacts | None = None) -> PipelinePlan`
      (uses `compile_with_artifacts` when `artifacts is not None` else `compile`).
    - `_cache_tail_plan(spec, full_plan, resolution, *, loader_options, topology, artifacts: ResolvedArtifacts | None = None) -> PipelinePlan`
      (uses `compile_with_artifacts` when `artifacts is not None` else `compile`).
    - `_bundle_from_setup(..., artifacts: ResolvedArtifacts | None = None, source_bytes: int = 0) -> PipelineBundle`
      (passes `artifacts` to `_cache_tail_plan`, runs
      `preflight_worker_transforms((*active_plan.host.preprocess, *active_plan.host.augment), loader_options.num_workers, source_bytes=source_bytes)`
      once per bundle's final `active_plan`—preventing double-preflight across `_load_bundles_for_specs` and
      `eval_buckets._load_buckets`—and forwards `resolved_artifacts=full_plan.resolved_artifacts`).
    - `_assemble_pipeline_bundle(..., resolved_artifacts: Mapping[str, Any] = MappingProxyType({})) -> PipelineBundle`
      (forwards `resolved_artifacts or active_plan.resolved_artifacts` into `ExecutedConfig.from_v2(...)`).
  - In `_load_bundles_for_specs()`:
    - Resolve artifacts by branch: when `plans is None`, compute
      `artifacts_list = [spec.resolve_artifacts(data_dir=data_dir) for spec in spec_list]` once and reuse for both
      `_compile_full_plan` and `_cache_tail_plan`; when `plans is not None and cache is None`, set
      `artifacts_list = [None] * len(spec_list)` (zero redundant file hashing); when
      `plans is not None and cache is not None`, resolve `artifacts_list` with `data_dir=data_dir` for
      `_cache_tail_plan` and raise `ValueError` if `dict(full_plan.resolved_artifacts) != dict(artifacts.provenance)` so
      cached upstream and cache-hit tail plans cannot diverge.
    - Capture `source_bytes = preflight_worker_source(active_source, num_workers)` once per unique source and pass
      `artifacts` and `source_bytes` into `_bundle_from_setup`.
  - In `PipelineBundle.describe()`: render an `[Artifacts]` section immediately after `[Source]` and before
    `[Host/Grain]` when `self._plan.resolved_artifacts` is non-empty, recursively flattening nested mappings to sorted
    dot-joined `  <path>: <value>` lines (omitting empty nested mappings).

#### 18. `src/xylax/vision/specs.py`, `src/xylax/vision/__init__.py`, `src/xylax/vision/presets.py`, `src/xylax/vision/device/mixing.py`, `src/xylax/vision/host/sources/_catalog.py`, `src/xylax/vision/minic.py`, `src/xylax/vision/eval_buckets.py`, and `src/xylax/acoustic/corruptions.py` (Modify)

- **Type / Scope:** Non-breaking re-exports, concrete wrapper `compile_with_artifacts` overrides, and bucketed eval
  transform preflight with zero vision or acoustic hash changes.
- **Proposed Changes:**
  - `vision/specs.py` & `vision/__init__.py`: remove local `_ConfigT` / `_coerce_nested_config` in `vision/specs.py` and
    import `_coerce_nested_config` from `xylax.core.specs`; define and export `CLIP_NORM` in `vision/specs.py.__all__`
    and re-export it in `vision/__init__.py.__all__` alongside `IMAGENET_NORM`.
  - `vision/presets.py`: remove private `_CLIP_NORM` (line 33), import `CLIP_NORM` from `xylax.vision.specs`, and update
    `clip_image_224` (line 68) to `normalization_params=CLIP_NORM`.
  - `vision/device/mixing.py`: import and re-export both `PrepareLabelsOp` and `_prepare_target_labels` (used by
    `MixupCutMixOp.__call__`) from `xylax.jax.mixing`, removing both local definitions.
  - `vision/host/sources/_catalog.py`: re-export `TrainValSplit`, `TrainTestSplit`, and `TrainValTestSplit` from
    `xylax.sources._types`.
  - `vision/minic.py` (`CorruptedVisionSpec`) & `acoustic/corruptions.py` (`CorruptedAudioSpec`,
    `CorruptedSpectrogramSpec`): override `compile_with_artifacts(...)` compiling
    `base_plan = self.base_spec.compile_with_artifacts(..., artifacts=artifacts)` and passing
    `resolved_artifacts=base_plan.resolved_artifacts` explicitly into each existing `PipelinePlan(...)` constructor
    (avoiding leaking `base_plan.device` or `supported_cutpoints` on `CorruptedSpectrogramSpec`); delegate
    `compile(...)` to `compile_with_artifacts`. Keep `_materialize_spectrogram_base()` and
    `create_audio_corruption_datasets()` scoped to artifact-free acoustic specs.
  - `vision/eval_buckets.py`: capture
    `source_bytes = preflight_worker_source(setup.raw_source, loader_options.num_workers)` once and forward
    `source_bytes` through `_load_buckets` into `_bundle_from_setup`.

#### 19. Existing Source & Loader/Wrapper Test Suites (Modify)

- **Type / Scope:** Regression and unit coverage for Phase 2 source, mixing, loader artifact, and wrapper changes.

- **Proposed Changes:**

  - `tests/sources/test_tabular_sources.py`: verify `excluded_text_columns(columns)` across `from_manifest`,
    `from_records`, `from_columns`, `from_arrow_table` (including explicit `metadata_columns=["text"]` /
    `{"snippet": "body"}` opt-in); JSONL `list[str]` + all-empty `[]` + non-string-list `TypeError` under
    `class_to_index` with unchanged scalar digests; `LazyJsonlRecordSource` under `in_memory="auto" | False`
    (bit-identical `source_digest()`, `describe_source()`, and `__getitem__` vs. `in_memory=True` including pure-text
    zero-metadata JSONL, null-containing numeric/bool lists, non-string split tags, CSV/TSV `ValueError`,
    `MAX_JSONL_LINE_BYTES` cap, short-read error, thread safety, `__getstate__`/`__setstate__`, post-`close()`
    `RuntimeError`, `release_handles()`, `stat_assets=True` without `.table` materialization, non-caching on-demand
    `.table`).
  - `tests/sources/test_arrow_sources.py`: verify `excluded_text_columns(columns)` on `from_arrow` (`mmap=True` and
    `mmap=False` `_metadata_fields` pruning) and `sample["metadata"] == get_record_metadata(idx)`.
  - `tests/sources/test_hf_source.py`: verify `excluded_text_columns(columns)` on `from_hf` and explicit
    `metadata_columns` opt-in.
  - `tests/sources/test_projection_and_preflight.py`: verify once-per-source preflight + per-bundle
    `preflight_worker_transforms` across cache-build, cache-hit tail, Mini-C, and bucketed eval paths, plus unit tests
    for loader artifact resolution (`plans=None`, `plans=` without `cache`, `plans=` + `cache` with `data_dir` and
    provenance mismatch `ValueError`), `PipelineBundle.describe()` `[Artifacts]` recursive dot-path formatting, and
    wrapper `compile_with_artifacts` (`CorruptedVisionSpec`, `CorruptedAudioSpec`, `CorruptedSpectrogramSpec`).

- **Phase 2 Checkpoint:**

  - `uv run pytest tests/sources/ tests/test_vision_preset_contracts.py tests/test_vision_mixing.py tests/test_cross_modal_parity.py tests/test_import_firewall.py`
  - `uv run ruff check . && uv run ty check src/`

### Phase 3: Standalone Text Package (`xylax.text`) & Unit/Source Tests

#### 20. `src/xylax/text/__init__.py` and `src/xylax/text/schema.py` (Create)

- **Type / Scope:** Text modality PEP 562 facade and canonical sample schema.
- **Proposed Changes:**
  - `schema.py`: define canonical key constants (`TEXT = "text"`, `TEXT_PAIR = "text_pair"`, `INPUT_IDS = "input_ids"`,
    `ATTENTION_MASK = "attention_mask"`, `TOKEN_TYPE_IDS = "token_type_ids"`, `LABEL = "label"`,
    `METADATA = "metadata"`) and `class TextSample(TypedDict, total=False)` (`text: str | list[str]`, `text_pair: str`,
    `input_ids: np.ndarray`, `attention_mask: np.ndarray`, `token_type_ids: np.ndarray`, `label: Any`,
    `metadata: Mapping[str, Any]`).
  - `__init__.py`: eagerly import JAX-free `datasets`, `presets`, `schema`, and `specs`; lazily expose `host` and
    `from_uk_lex` via `bind_lazy_exports`; export
    `__all__ = ["ATTENTION_MASK", "INPUT_IDS", "LABEL", "METADATA", "MultiTextPolicy", "TEXT", "TEXT_PAIR", "TOKEN_TYPE_IDS", "TextEvalTruncationMode", "TextSample", "TextSpec", "TextTruncationMode", "TokenizerConfig", "TokenizerSourceKind", "datasets", "from_uk_lex", "host", "presets", "schema", "specs"]`.

#### 21. `src/xylax/text/specs.py` (Create)

- **Type / Scope:** Declarative text configs (`TokenizerConfig`, `TextSpec`) and compilation.
- **Proposed Changes:**
  - Declare single-source `Literal` aliases (`TokenizerSourceKind`, `TextTruncationMode`, `TextEvalTruncationMode`,
    `MultiTextPolicy`) and validate all literal fields via `get_args(...)`.
  - Implement frozen `TokenizerConfig` (`from_file` coercing `os.PathLike` via `os.fspath`, `from_hf`, `pretokenized`)
    validating `0 <= pad_token_id <= 2**31 - 1` when set and rejecting absolute paths, `..`, `\`, or `\x00` in
    `filename` inside `TokenizerConfig.validate()`.
  - Implement frozen `TextSpec` per §§3.1–3.2, importing `_coerce_nested_config` from `xylax.core.specs` to coerce
    `self.tokenizer` in `TextSpec.validate()` and delegating 7-field label validation and compilation to
    `validate_label_spec_fields(...)` and `compile_label_contract(...)` from `xylax.core.labels`.
  - Enforce `start_cutpoint in (None, *HOST_CUTPOINTS)`, sorted `SelectInputKeys.accepted_keys` always containing
    `"metadata"` (`("metadata", "text", ...)` or `("attention_mask", "input_ids", "metadata", "token_type_ids", ...)`),
    and explicit `ValueError` in both `resolve_artifacts()` and `compile_with_artifacts()` when `tokenizer is None`
    (naming `spec.replace(tokenizer=...)`) or in `compile_with_artifacts()` when `tokenizer.kind != "pretokenized"` and
    `"tokenizer"` is missing from `artifacts.runtime`.
  - Specify `required_input_keys` per cutpoint:
    - `start_cutpoint=None`: `(("text",), *(("text_pair",) if text_pair else ()), *(("label",) if labeled else ()))` for
      tokenized, or `(("input_ids",), *(("label",) if labeled else ()))` for `pretokenized`.
    - `start_cutpoint="host_preprocessed"`: Path A
      `(("input_ids",), ("attention_mask",), *(("token_type_ids",) if emit_token_type_ids else ()), *(("label",) if labeled else ()))`;
      Path B `(("_flat_token_ids",), ("_token_offsets",), *(("label",) if labeled else ()))` (multi-text) or
      `(("_token_ids",), *(("_token_type_ids",) if pretokenized and emit_token_type_ids else ()), *(("label",) if labeled else ()))`.
    - `start_cutpoint="host_ready"`: `()`.
  - Implement `backend_versions()` (including `"huggingface_hub"` only for `kind == "hf"`), `resolve_artifacts()`,
    `compile_with_artifacts()`, and `compile()` delegating to `compile_with_artifacts()`.

#### 22. `src/xylax/text/host/__init__.py`, `src/xylax/text/host/tokenizer.py`, and `src/xylax/text/host/transforms.py` (Create)

- **Type / Scope:** JAX-free CPU tokenizer resolution, module-level per-PID buffer loading, and text host transforms.
- **Proposed Changes:**
  - `tokenizer.py` (never importing `tokenizers` or `huggingface_hub` at module top level):
    - Fixed constants: `MAX_TOKENIZER_BYTES = 128 * 1024 * 1024`, `MAX_TOKENIZER_CONFIG_BYTES = 1 * 1024 * 1024`.
    - Private frozen, picklable dataclass
      `_ResolvedTokenizerRuntime(local_path: str, expected_sha256: str, provenance: tuple[tuple[str, Any], ...], pad_token_id: int, lowercase: bool, add_special_tokens: bool, prefix_ids: tuple[int, ...], suffix_ids: tuple[int, ...], prefix_type_ids: tuple[int, ...], suffix_type_ids: tuple[int, ...])`
      stored under `ResolvedArtifacts.runtime["tokenizer"]`, normalizing `provenance` to sorted `(key, scalar)` pairs in
      `__post_init__` with `def provenance_dict(self) -> dict[str, Any]: return dict(self.provenance)`.
    - Main-process `"file"` / `"hf"` resolver: uses `source_cache_dir(data_dir, "tokenizers")`; resolves companion
      `tokenizer_config.json` relative to `PurePosixPath(filename).parent` on `"hf"` (and `Path(path).parent` on
      `"file"`) only when basename is `"tokenizer.json"`; on pinned 40-hex SHAs whose `filename` is cached locally,
      probes `tokenizer_config.json` via `try_to_load_from_cache` / `local_files_only=True` treating missing or
      `_CACHED_NO_EXIST` as `None` (zero network calls on air-gapped nodes even without `HF_HUB_OFFLINE=1`); on online
      downloads fetches both files and catches only `EntryNotFoundError`/HTTP `404` (and `LocalEntryNotFoundError` under
      `HF_HUB_OFFLINE`) for optional `tokenizer_config.json`; translates `401`/`403` into a message naming `HF_TOKEN`
      and repository license acceptance, and `404` on `tokenizer.json` into a message pointing callers to `wrap` +
      `pretokenized`. Records `config_sha256=None` when absent, `revision=tokenizer.revision`, and
      `vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)`.
    - Frame & special-token resolution: sets `os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")`, loads
      `Tokenizer.from_buffer(raw)`, captures pre-reset `padding["pad_id"]`, resets `no_truncation()`/`no_padding()`,
      enforces `0 <= pad_token_id < vocab_size`, parses `pad_token`/`bos_token`/`eos_token` from `tokenizer_config.json`
      supporting both `str` and `{"__type": "AddedToken", "content": "..."}` dicts (raising `ValueError` on corrupt JSON
      or non-bool `add_bos_token`/`add_eos_token`/`do_lower_case`), verifies the 3-probe non-empty affine invariant
      including `bare.type_ids == [0] * len(bare.ids)` for all single-text modes (`text_pair=False`, including `head`),
      reconciles bidirectional `add_bos_token`/`add_eos_token` with `type_id = 0` (no-op when `add_special_tokens=False`
      or when `false` with absent/`None` token; fails closed on `true` with missing/OOV token), and for `text_pair=True`
      probes `enable_truncation(max_length, strategy="longest_first")` + `encode("a", "b", add_special_tokens=True)`
      verifying `len(ids) <= max_length` with room for content and prefix/suffix match against explicit
      `add_bos_token`/`add_eos_token`.
    - Module-level immutable `Tokenizer` cache guarded by `threading.Lock` on PID reset and miss insertion (lock-free
      `.get(key)` when `_CACHE_PID == os.getpid()`), keyed by
      `(pid, expected_sha256, max_length_or_none, strategy_or_none)` (reads bounded bytes, verifies
      `sha256(raw) == expected_sha256`, loads via `Tokenizer.from_buffer(raw)`).
  - `transforms.py` (validating `TextTruncationMode`, `TextEvalTruncationMode`, and `MultiTextPolicy` via
    `get_args(...)`):
    - Fixed constants: `MAX_TEXT_BYTES = 4 * 1024 * 1024`, `MAX_TEXT_ITEMS = 64`.
    - Shared `_extract_and_validate_strings(...)` helper across `TokenizeAndPackTextOp` and `TokenizeUnwindowedTextOp`
      (accepting `list[str] | tuple[str, ...]` for multi-text inputs and bounding post-`join` UTF-8 bytes by
      `MAX_TEXT_BYTES` as well as per-element inputs), and one pure-NumPy `_slice_frame_and_pad(...)` helper allocating
      `out = np.empty(max_length, dtype=np.int32)` (filling only `out[used_len:] = pad_token_id`) and
      `mask = np.zeros(max_length, dtype=np.bool_); mask[:used_len] = True`
      (`head_len = int(math.floor(budget * head_ratio))`, with `tail_len == 0` guard preventing `ids[-0:]` from
      returning the full sequence).
    - Four frozen picklable op classes with path-free `to_dict()` (never serializing `local_path`):
      - `TokenizeAndPackTextOp(runtime: _ResolvedTokenizerRuntime, max_length, truncation, head_ratio, text_pair, multi_text_policy, multi_text_separator, emit_token_type_ids)`
        (`is_stochastic = False`; serializes `"tokenizer_provenance": self.runtime.provenance_dict()` and non-path
        config fields in `to_dict()`; lowercases both `text` and `text_pair` when `runtime.lowercase=True`).
      - `TokenizeUnwindowedTextOp(runtime: _ResolvedTokenizerRuntime, multi_text_policy, multi_text_separator)`
        (`is_stochastic = False`; serializes `"tokenizer_provenance": self.runtime.provenance_dict()` and non-path
        config fields in `to_dict()`; uses `tokenizer.encode_batch_fast(texts, add_special_tokens=False)` on multi-text
        inputs; always emits the key pair `_flat_token_ids: int32[sum_len]` + `_token_offsets: int64[M+1]` for
        `"random_train_first_eval"`, else `_token_ids: int32[T]`).
      - `PackPretokenizedTextOp(max_length, truncation, head_ratio, pad_token_id, emit_token_type_ids, unwindowed)`
        (`is_stochastic = False`; pre-checks Python sequences for `bool`/`np.bool_`, validates `0 <= id <= 2**31 - 1`,
        allows `input_ids=[]`, treats explicit `None` for optional `"attention_mask"` / `"token_type_ids"` as absent,
        ignores `"token_type_ids"` when `emit_token_type_ids=False`, uniformly rejects pre-padded `attention_mask`
        containing `False`/`0` in both Path A and Path B, validates optional 1-D int `token_type_ids`, and emits
        `_token_ids: int32[T]` + optional `_token_type_ids: int32[T]` when `unwindowed=True`).
      - `SampleWindowAndFrameOp(max_length, truncation, head_ratio, pad_token_id, prefix_ids=(), suffix_ids=(), prefix_type_ids=(), suffix_type_ids=(), emit_token_type_ids=False, multi_candidate=False)`
        (`is_stochastic = True`; selects candidate via `rng.integers(0, M)` when `multi_candidate=True`, then dispatches
        `"head"`, `"head_tail"`, or `"random_window"`—drawing `rng.integers(0, len - budget + 1)` only when
        `len > budget`—through `_slice_frame_and_pad` and pops internal scratch keys `_flat_token_ids`,
        `_token_offsets`, `_token_ids`, and `_token_type_ids`).
  - `host/__init__.py`: PEP 562 lazy export wrapper via
    `bind_lazy_exports(__name__, globals(), submodule_exports=_SUBMODULE_EXPORTS)` with `TYPE_CHECKING` imports, sorted
    `__all__`, and
    `_SUBMODULE_EXPORTS = {"tokenizer": ("MAX_TOKENIZER_BYTES", "MAX_TOKENIZER_CONFIG_BYTES", "resolve_tokenizer"), "transforms": ("MAX_TEXT_BYTES", "MAX_TEXT_ITEMS", "PackPretokenizedTextOp", "SampleWindowAndFrameOp", "TokenizeAndPackTextOp", "TokenizeUnwindowedTextOp"), "sources": ("UK_LEX_18_LABELS", "UK_LEX_69_LABELS", "UKLexSplit", "UKLexSubset", "from_uk_lex")}`.

#### 23. `src/xylax/text/host/sources/__init__.py` and `src/xylax/text/host/sources/uk_lex.py` (Create)

- **Type / Scope:** Local `UK-LEX` release builder over `xylax.sources.from_manifest`.
- **Proposed Changes:**
  - `host/sources/__init__.py`: PEP 562 lazy export wrapper via
    `bind_lazy_exports(__name__, globals(), submodule_exports=_SUBMODULE_EXPORTS)` with `TYPE_CHECKING` imports, sorted
    `__all__`, and
    `_SUBMODULE_EXPORTS = {"uk_lex": ("UK_LEX_18_LABELS", "UK_LEX_69_LABELS", "UKLexSplit", "UKLexSubset", "from_uk_lex")}`.
  - Declare `UKLexSplit = Literal["train", "dev", "test", "all"]`, `UKLexSubset = Literal["uk_lex69", "uk_lex18"]`
    (validated via `get_args(...)`), and canonical label vocabularies from
    `coastalcph/lw-robust/dataloaders/uklex_dataset.py` (Zenodo `6355465` schema: JSONL fields `id: str`, `year: str`,
    `labels: list[str]`, `title: str`, `body: str`, `data_type: "train" | "dev" | "test"`):
    - `UK_LEX_18_LABELS = ("LOCAL GOVERNMENT", "HEALTH CARE", "EDUCATION", "SOCIAL SECURITY", "TRANSPORTATION", "TAXATION", "AGRICULTURE & FOOD", "CRIMINAL LAW", "CHILDREN", "HOUSING", "EU", "POLITICS", "FINANCE", "TELECOMMUNICATIONS", "PLANNING & DEVELOPMENT", "PUBLIC ORDER", "IMMIGRATION & CITIZENSHIP", "ENVIRONMENT")`
    - `UK_LEX_69_LABELS = ("AGRICULTURE", "AIR TRANSPORT", "ANIMAL HEALTH", "ANIMALS", "ASYLUM", "BANKING", "BENEFITS", "BOATS", "BROADCASTING", "CANALS", "CHILDREN", "CITIZENSHIP", "COMMUNITY HEALTH SERVICES", "COUNCILS", "CRIMINAL LAW", "CUSTOMS", "DEFENCE", "DISABLED PERSONS", "EDUCATION", "ELECTIONS", "EMPLOYMENT", "ENVIRONMENT", "EU", "FINANCE", "FIRE AND RESCUE SERVICES", "FISHERIES", "FOOD", "HARBOURS", "HAZARDOUS SUBSTANCES", "HEALTH CARE", "HOSPITAL", "HOUSING", "IMMIGRATION", "INCOME SUPPORT", "INSURANCE", "LAND REGISTRATION", "LOCAL GOVERNMENT", "LONDON GOVERNMENT", "MEDICINES", "NHS", "PENSIONS", "PLANNING", "PLANT HEALTH", "POLICE", "POLITICAL PARTIES", "POLLUTION", "PORT AUTHORITIES", "PUBLIC ORDER", "PUBLIC PASSENGER TRANSPORT", "RAILWAYS", "RATING AND VALUATION", "REFERENDUMS", "ROAD TRANSPORTATION", "ROAD WORKS", "SCHOOL", "SOCIAL SECURITY", "SPEED LIMITS", "TAXATION", "TAXI AND MINICAB LICENCES", "TELECOMMUNICATIONS", "TERRORISM", "TRAFFIC", "TRANSPORT AND WORKS", "TRANSPORT FOR DISABLED PEOPLE", "UNIVERSITIES", "URBAN DEVELOPMENT", "VEHICLES", "WASTE", "WATER")`
  - Implement
    `from_uk_lex(root, *, split="train", subset="uk_lex69", years=None, allow_symlinks=False) -> RecordSource`:
    - Search `(root, root / "uklex_v2.0", root / "uklex_v1.0")` for `uk-lex69.jsonl` / `uk-lex18.jsonl` under
      `PathGuard` (raising `ValueError` if multiple candidates exist, `FileNotFoundError` if none).
    - Delegate JSONL scanning, lazy byte-offset storage, `data_type` split filtering (`split=None, split_column=None`
      when `split == "all"`), and `class_to_index` label mapping to
      `from_manifest(..., format="jsonl", in_memory="auto", allow_symlinks=allow_symlinks, dataset_name=subset, metadata_columns=("id", "year", "data_type"), columns={"label": "labels"}, class_to_index=label_to_idx)`.
    - Wrap in `_UKLexRecordSource` (`RecordSource` + `ColumnarMetadataSource`):
      - Materialize a compact 3-column `self._meta_table` (`example_id: pa.string()`, `year: pa.int64()`,
        `data_type: pa.string()`, failing closed with `ValueError` on missing/empty `"id"` or missing/non-integer
        `"year"`) from `self._source.iter_metadata_batches(("id", "year", "data_type"))` for vectorized
        `iter_metadata_batches(columns)` across `("dataset", "split", "example_id", "year", "data_type")` (`"id"`
        replaced by `"example_id"`, `"split"` equal to `self._split` including `"all"`), paired with a lazy per-process
        Python column tuple cache cleared in `__getstate__` for O(1) `get_record_metadata(idx)`.
      - `__getitem__(idx)` reads `raw = self._source[idx]`, validates `title`/`body` as `str | None`, joins
        `text = "\n\n".join(p for p in ((title or "").strip(), (body or "").strip()) if p)` (raising `ValueError` if
        empty), and returns `{"text": text, "label": raw["label"], "metadata": self.get_record_metadata(idx)}`.
      - Implement `record_keys() -> frozenset({"text", "label", "metadata"})`, `child_sources() -> (self._source,)`,
        `describe_source() -> {"kind": "uk_lex", "subset": self._subset, "split": self._split, "num_examples": len(self)}`,
        `provenance()` chaining `self._source.provenance()` mode with
        `canonical_config_sha256({"kind": "uk_lex", "subset": self._subset, "split": self._split, "source_digest": child_prov.digest})`,
        and `release_handles()`.
    - When `years is not None`, reject non-sequence, `str`, `bytes`, `bool`, non-`int` entries, or empty sequence,
      canonicalize sorted unique `int`s, and slice via lazy-imported
      `filter_by_metadata(year_in=sorted_years).select_with_digest(source)` +
      `IndexedRecordSource(source, indices, pre_filter_digest=digest)` (raising `ValueError` on empty match; zero
      `grain` import, zero `.table` materialization).

#### 24. `src/xylax/text/presets.py` and `src/xylax/text/datasets.py` (Create)

- **Type / Scope:** Text preset and dataset registrations.
- **Proposed Changes:**
  - `presets.py`: register four presets in `PRESET_REGISTRY` with exact constructors:
    - `text_classification_512 = TextSpec()`
    - `text_multilabel_512 = TextSpec(train_truncation="head_tail", eval_truncation="head_tail", head_ratio=0.5, label_mode="multi_label")`
    - `text_pair_512 = TextSpec(text_pair=True, emit_token_type_ids=True)`
    - `modernbert = TextSpec(tokenizer=TokenizerConfig.from_hf("answerdotai/ModernBERT-base", revision="8949b909ec900327062f0ebf497f51aef5e6f0c8"), max_length=512, train_truncation="head_tail", eval_truncation="head_tail")`
  - `datasets.py`: register
    `DatasetInfo("uk_lex", "text", "multi_label_classification", "modernbert", builder="xylax.text.datasets.from_uk_lex")`
    in `DATASET_REGISTRY`, invoke `register_builtin_uri_loaders()` (imported from `xylax.sources.uris`), and lazily
    export `from_uk_lex` via
    `bind_lazy_exports("xylax.text", globals(), submodule_exports={"host.sources.uk_lex": ("from_uk_lex",)})` (matching
    `vision/datasets.py` and `acoustic/datasets.py`).

#### 25. Text Unit & Source Test Suites (Create)

- **Type / Scope:** Offline text unit, provenance, worker-isolation, and `UK-LEX` source tests.

- **Proposed Changes:**

  - `tests/text/test_text_specs_and_presets.py`:
    - Validation & compile guards (`TokenizerConfig` modes + `os.PathLike` + `pad_token_id` upper bound + `filename`
      checks, single/multi-label `num_classes`, `mode="eval"` `label_smoothing`, sorted `SelectInputKeys.accepted_keys`
      including `"metadata"`, `backend_versions()` across `"file"`/`"hf"`/`"pretokenized"`).
    - JSON round-trip (`TextSpec.from_json(spec.to_json())`) and pinned `preset_hash()` for all 4 text presets.
    - Truncation & multi-text contracts (`head` trailing special-token retention, `head_tail` `floor` rounding and
      `tail_len == 0` guard, `random_window` RNG skip when `<= budget`, `SampleWindowAndFrameOp` with
      `truncation="head" | "head_tail"` under `random_train_first_eval`, scalar `str` and `tuple[str, ...]` under
      `random_train_first_eval`).
    - Pretokenized (`0 <= id <= 2**31 - 1`, empty `[]`, `bool` element rejection, explicit `None` optional keys,
      `emit_token_type_ids=False` ignoring `token_type_ids`, unified Path A/B pre-padded `attention_mask` rejection,
      `_token_type_ids` preservation under `random_window`), `text_pair` (lowercasing both segments), `start_cutpoint`
      tail compilation, `multi_label_encoding="indices" | "multi_hot"`, and fixed `MAX_TEXT_BYTES` (including
      post-`join`) / `MAX_TEXT_ITEMS` caps.
  - `tests/text/test_text_tokenizer_provenance.py`:
    - Local and mocked HF resolution into `<data_dir>/tokenizers`, pinned local cache probe (`local_files_only=True`
      with local config miss / `_CACHED_NO_EXIST` -> `None`), conditional companion `tokenizer_config.json` relative to
      `PurePosixPath(filename).parent`, `AddedToken` dict parsing, corrupt/non-bool config `ValueError`, strict
      404/`LocalEntryNotFoundError` vs. 5xx handling, `401`/tampered-buffer errors.
    - Baked-in `truncation`/`padding` stripping, `pad_token_id < vocab_size`, 3-probe affine check (including
      `bare.type_ids == [0] * len(bare.ids)`), bidirectional `add_bos_token`/`add_eos_token` reconciliation
      (`type_id = 0`, `false` with absent token no-op) + pair-mode probe, module-level immutable tokenizer cache across
      concurrent specs and `fn(0)` before worker spawn, and `pickle.loads(pickle.dumps(op))` +
      `preflight_worker_transforms` round-trips on `TokenizeAndPackTextOp` and `TokenizeUnwindowedTextOp`.
    - Single-call `resolve_artifacts()` across full + cache-hit tail compile, path-free `provenance` assertions,
      `ExecutedConfig`/`ReplayState` SHA-256 invalidation, `PipelineBundle.describe()` `[Artifacts]` output, numeric
      `"host_preprocessed"` caching for Path B, and subprocess worker `TOKENIZERS_PARALLELISM == "false"` +
      `RAYON_NUM_THREADS == "1"` verification when parent sets `"true"`.
  - `tests/text/test_uk_lex_source.py`:
    - `from_uk_lex` 69/18 subsets (`title` + `body` join including one-blank handling, `id -> example_id`, integer
      `year` metadata + fail-closed non-integer `year`, `data_type` splits including `split="all"`,
      `sample["metadata"] == get_record_metadata(idx)`, `record_keys()`, `child_sources()`, `describe_source()`,
      `provenance()`), sorted unique `years` filtering + validation without `.table` materialization or `grain` import,
      `ColumnarMetadataSource`, `release_handles()`, symlink rejection, zero raw text in `metadata.arrow` /
      `MetadataSidecar`, and lazy-mode (`in_memory=False`) comparison across two synthetic JSONL fixtures with equal row
      count and `10×` different prose lengths (`pickle_bytes` stays nearly constant while `file_bytes` scales `10×`).

- **Phase 3 Checkpoint:**

  - `uv run pytest tests/text/ tests/test_import_firewall.py tests/test_registry.py`
  - `uv run ruff check . && uv run ty check src/`

### Phase 4: Multimodal Composition (`xylax.multimodal`) & Unit/Benchmark Tests

#### 26. `src/xylax/multimodal/__init__.py`, `src/xylax/multimodal/schema.py`, and `src/xylax/multimodal/specs.py` (Create)

- **Type / Scope:** Multimodal PEP 562 facade, canonical schema, `VisionTextSpec`, and branch plan merger.
- **Proposed Changes:**
  - `schema.py`: define `IMAGE = "image"` and `PATH = "path"`, re-export text key constants (`TEXT`, `TEXT_PAIR`,
    `INPUT_IDS`, `ATTENTION_MASK`, `TOKEN_TYPE_IDS`, `LABEL`, `METADATA`) from `xylax.text.schema`, and define
    `class VisionTextSample(TypedDict, total=False)` (`image: Any`, `path: str`, `text: str | list[str]`,
    `text_pair: str`, `input_ids: np.ndarray`, `attention_mask: np.ndarray`, `token_type_ids: np.ndarray`, `label: Any`,
    `metadata: Mapping[str, Any]`).
  - `specs.py`: implement frozen `VisionTextSpec`, `from_branches(...)`, `with_tokenizer(...)`, and
    `_merge_branch_plans(...)` per §4.1:
    - Import `_coerce_nested_config` from `xylax.core.specs` to coerce `vision` (`VisionClassificationSpec`,
      `allow_none=False`) and `text` (`TextSpec`, `allow_none=False`) in `validate()`; delegate 7-field label validation
      and compilation to `validate_label_spec_fields(...)` and `compile_label_contract(...)` from `xylax.core.labels`;
      reject non-`None` `vision.num_classes` or `text.num_classes` (matching `from_branches`); validate
      `start_cutpoint in (None, *HOST_CUTPOINTS)`.
    - Implement `with_tokenizer(self, tokenizer: TokenizerConfig | Mapping[str, Any] | None) -> Self` returning
      `self.replace(text=self.text.replace(tokenizer=tokenizer))`; raise `ValueError` naming `spec.with_tokenizer(...)`
      in `resolve_artifacts()` and `compile_with_artifacts()` when `self.text.tokenizer is None`.
    - Narrow `vision_plan.device` and `text_plan.device` via `isinstance(..., DeviceStage)` before concatenating `.ops`
      in `_merge_branch_plans(...)` (satisfying `ty check src/`), merge `host_schema` and `device_schema` leaf-by-leaf
      via `BatchSchema.to_leaves()` / `BatchSchema.from_leaves()` with collision checks (preserving nested
      `view_metadata` from single-view `EvalViewConfig`), emit
      `required_input_keys = (("image",), *text_plan.host.required_input_keys, *(("label",) if self.labeled else ()))`
      for `start_cutpoint="host_preprocessed"`, and forward `view_descriptors` and `resolved_artifacts`.
  - `__init__.py`: eagerly import `datasets`, `presets`, `schema`, and `specs`; lazily expose `host` and `from_mm_imdb`
    via `bind_lazy_exports`; export
    `__all__ = ["ATTENTION_MASK", "IMAGE", "INPUT_IDS", "LABEL", "METADATA", "PATH", "SIGLIP_NORM", "TEXT", "TEXT_PAIR", "TOKEN_TYPE_IDS", "VisionTextSample", "VisionTextSpec", "datasets", "from_mm_imdb", "host", "presets", "schema", "specs"]`.

#### 27. `src/xylax/multimodal/host/__init__.py`, `src/xylax/multimodal/host/sources/__init__.py`, and `src/xylax/multimodal/host/sources/mm_imdb.py` (Create)

- **Type / Scope:** Local `MM-IMDb` 1.0 & 2.0 release builder.
- **Proposed Changes:**
  - `host/__init__.py` and `host/sources/__init__.py`: PEP 562 lazy export wrappers via
    `bind_lazy_exports(__name__, globals(), submodule_exports=_SUBMODULE_EXPORTS)` with `TYPE_CHECKING` imports and
    sorted `__all__`:
    - `host/sources/__init__.py`:
      `_SUBMODULE_EXPORTS = {"mm_imdb": ("MM_IMDB_23_GENRES", "MMImdbVersion", "from_mm_imdb")}`.
    - `host/__init__.py`: `_SUBMODULE_EXPORTS = {"sources": ("MM_IMDB_23_GENRES", "MMImdbVersion", "from_mm_imdb")}`.
  - Declare `MMImdbVersion = Literal["auto", "1.0", "2.0"]` and canonical sorted 23-genre constant:
    `MM_IMDB_23_GENRES = ("Action", "Adventure", "Animation", "Biography", "Comedy", "Crime", "Documentary", "Drama", "Family", "Fantasy", "Film-Noir", "History", "Horror", "Music", "Musical", "Mystery", "Romance", "Sci-Fi", "Short", "Sport", "Thriller", "War", "Western")`.
  - Implement
    `from_mm_imdb(root, *, split: TrainValTestSplit = "train", version: MMImdbVersion = "auto", allow_symlinks: bool = False) -> TabularRecordSource`
    (importing `TrainValTestSplit` from `xylax.sources._types`, validating `split` and `version` via `get_args(...)`,
    and adding a `ValueError` hint pointing `split="dev"` callers to `split="val"`):
    - Detect 1.0 (`split.json` as `dict[str, list[str]]` mapping `split="val"` to `"dev"` or `"val"` and failing closed
      with `ValueError` if both keys exist + `<id>.json` and `<id>.jpeg` under `root` or `root/dataset/`) vs. 2.0
      (`imdbtrain.txt`, `imdbdev.txt` for `split="val"`, `imdbtest.txt`—one stripped bare IMDb ID per non-empty
      line—under `root` or `root/processor/` + `<id>.json` and `<id>.jpg` with `.jpeg` fallback under `root`,
      `root/dataset/`, or `root/imdb/`); fail closed on ambiguity (`ValueError`) or absence (`FileNotFoundError`) under
      `version="auto"`.
    - Enforce `PathGuard(root, allow_symlinks=allow_symlinks, allow_external_paths=False)` and reject `<id>` entries
      containing `/`, `\`, or `..`; fail closed on missing image/JSON (`FileNotFoundError`); read `"genres"`, `"plot"`,
      and `"year"` from `<id>.json`.
    - Drop non-canonical genres, deduplicate and sort remaining canonical genre indices
      (`sorted({genre_to_idx[g] for g in raw_genres if g in genre_to_idx})`), and reject zero-genre records
      (`ValueError`); normalize bare `str` `plot` to `[plot]`, strip whitespace on every element of `list[str]`, drop
      empty strings, and reject missing/non-string/empty-after-stripping `plot` (`ValueError`); reject `bool` when
      parsing `year` (absent or unparseable non-bool -> `None`).
    - Construct via `from_columns(...)` with `pa.array(labels, pa.list_(pa.int64()))` for `"label"`,
      `pa.array(years, pa.int64())` for `"year"`, `"example_id": imdb_ids`, `"imdb_id": imdb_ids`,
      `path_columns=("image",)`, `base_dir=root`, `allow_symlinks=allow_symlinks`, `dataset_name="mm_imdb"`,
      `split=split`, and explicit `metadata_columns=("year", "imdb_id")`.

#### 28. `src/xylax/multimodal/presets.py` and `src/xylax/multimodal/datasets.py` (Create)

- **Type / Scope:** Multimodal preset and dataset registrations.
- **Proposed Changes:**
  - `presets.py`: define `SIGLIP_NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`, import `CLIP_NORM` from
    `xylax.vision.specs`, and register four presets in `PRESET_REGISTRY` with exact constructors:
    - `multimodal_fusion_224 = VisionTextSpec(vision=VisionClassificationSpec(augment_type="none", labeled=False), text=TextSpec(tokenizer=None, max_length=512, train_truncation="head_tail", eval_truncation="head_tail", labeled=False), labeled=True, label_mode="single_label")`
    - `clip_224 = VisionTextSpec(vision=VisionClassificationSpec(augment_type="none", labeled=False, val_resize_size=224, normalization_params=CLIP_NORM), text=TextSpec(tokenizer=TokenizerConfig.from_hf("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", pad_token_id=49407), max_length=77, train_truncation="head", eval_truncation="head", multi_text_policy="random_train_first_eval", labeled=False), labeled=False)`
    - `siglip2_224 = VisionTextSpec(vision=VisionClassificationSpec(augment_type="none", labeled=False, val_resize_size=None, crop_type="none", interpolation="bilinear", normalization_params=SIGLIP_NORM), text=TextSpec(tokenizer=TokenizerConfig.from_hf("google/siglip2-base-patch16-224", revision="75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2", pad_token_id=0, lowercase=True), max_length=64, train_truncation="head", eval_truncation="head", labeled=False), labeled=False)`
    - `biomedclip_224 = VisionTextSpec(vision=VisionClassificationSpec(augment_type="none", labeled=False, val_resize_size=224, normalization_params=CLIP_NORM), text=TextSpec(tokenizer=TokenizerConfig.from_hf("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", revision="9f341de24bfb00180f1b847274256e9b65a3a32e"), max_length=256, train_truncation="head", eval_truncation="head", labeled=False), labeled=False)`
  - `datasets.py`: register `DatasetInfo` entries for `mm_imdb`, `arxivcap`, and `biomedica` in `DATASET_REGISTRY`,
    invoke `register_builtin_uri_loaders()` (imported from `xylax.sources.uris`), and lazily export `from_mm_imdb` via
    `bind_lazy_exports("xylax.multimodal", globals(), submodule_exports={"host.sources.mm_imdb": ("from_mm_imdb",)})`.

#### 29. Multimodal & Benchmark Test Suites (Create)

- **Type / Scope:** Offline multimodal unit, composition, and benchmark tests.

- **Proposed Changes:**

  - `tests/multimodal/test_multimodal_specs_and_presets.py`: test `VisionTextSpec`, `with_tokenizer(...)` + missing
    tokenizer `ValueError`, JSON round-trip, `from_branches` (including `multi_hot` text spec reset and branch
    `num_classes` validation), cross-branch rejections, pinned `preset_hash()` completeness across all `VisionTextSpec`
    entries in `PRESET_REGISTRY`, plan merging across all `start_cutpoint` values, leaf-level `BatchSchema` merge with
    single-view `EvalViewConfig` (`view_descriptors` + `view_metadata`), `"host_preprocessed"` / `"host_ready"` caching,
    and 4-device sharding.
  - `tests/multimodal/test_mm_imdb_and_benchmarks.py`: test `from_mm_imdb` 1.0 (`"val"` -> `"dev"`, `"dev"` + `"val"`
    collision error, `.jpeg`) & 2.0 (`imdb{train,dev,test}.txt` with `split="val"` -> `imdbdev.txt`, `split="dev"` hint,
    `.jpg` + `.jpeg` fallback) layouts, ambiguity rejection, duplicate genre deduplication, bare-string & stripped
    `list[str]` plots, optional `year` (`bool` rejected), `<id>` path-character rejection, fail-closed errors, and
    symlink rejection, plus end-to-end offline generic-loader tests exercising the 96-class `ArxivCap-60k` and 64-class
    `BIOMEDICA-15k` recipes (JSONL/Arrow/HF + images) on synthetic fixtures.

- **Phase 4 Checkpoint:**

  - `uv run pytest tests/multimodal/ tests/test_import_firewall.py tests/test_registry.py`
  - `uv run ruff check . && uv run ty check src/`

### Phase 5: Golden Tokenizer Certification, CI/Doctor Probes, Cross-Modal Parity, Examples, Docs & `EGM.md` Blueprints

#### 30. Golden Tokenizer Oracle Suite & Checked-In Fixtures (Create)

- **Type / Scope:** Opt-in `@pytest.mark.golden` token-ID parity certification
  (`tests/text/golden/test_tokenizer_golden.py`, `tests/text/golden/generate_tokenizer_golden.py`,
  `tests/text/golden/fixtures/modernbert.json`, `tests/text/golden/fixtures/clip_224.json`,
  `tests/text/golden/fixtures/siglip2_224.json`, `tests/text/golden/fixtures/biomedclip_224.json`).
- **Proposed Changes:**
  - `generate_tokenizer_golden.py`: self-contained PEP 723 `# /// script` header pinning per-preset reference oracles
    (`transformers==4.57.6` for `modernbert`, `clip_224`, `siglip2_224`; `open-clip-torch==3.2.0` for `biomedclip_224`;
    `sentencepiece==0.2.1`; `protobuf==6.33.4`; CPU `torch==2.10.0` / `torchvision==0.25.0` via `pytorch-cpu`), executed
    in isolation via
    `UV_CACHE_DIR=artifact-staging/uv-cache uv run --script tests/text/golden/generate_tokenizer_golden.py` without
    mutating `.devenv` or `pyproject.toml [golden]`.
  - Per-preset case matrix & oracle algorithms:
    - `modernbert`: `ascii`, `unicode_punctuation`, `mixed_case`, `empty`, `whitespace`, `overlength_head`,
      `overlength_head_tail`, and `text_pair`. For `overlength_head_tail`, compute
      `content = tok.encode(text, add_special_tokens=False)`,
      `special_count = len(tok.build_inputs_with_special_tokens([]))`, `budget = max_length - special_count`,
      `head_len = int(math.floor(budget * head_ratio))`, `tail_len = budget - head_len`, feed
      `content[:head_len] + (content[-tail_len:] if tail_len > 0 else [])` into
      `tok.build_inputs_with_special_tokens(...)`, and right-pad to `max_length`.
    - `clip_224`, `siglip2_224`, and `biomedclip_224`: single-text `ascii`, `unicode_punctuation`, `mixed_case`,
      `empty`, `whitespace`, and `overlength_head`. For `open_clip` (`biomedclip_224`), derive
      `expected_attention_mask = [id != pad_token_id for id in input_ids]` and `expected_token_type_ids = None`
      (`emit_token_type_ids=False`).
  - Explicit fixture JSON schema (estimated ~10 KiB each, under the 2 MiB policy cap and `jj`'s 1 MiB snapshot limit; no
    `timestamp` field): `schema_version: 1`, `certification: "frontend_golden"`, `preset`,
    `source: {repository, revision, license}`, `oracle: {package, version}`, `tokenizer_sha256`,
    `tokenizer_config_sha256`, `dependency_versions`, `tolerance: {type: "exact_int32", rationale}`, and `cases` with
    exact `expected_input_ids`, `expected_attention_mask`, and `expected_token_type_ids`.
  - `test_tokenizer_golden.py`: imports both `xylax.text` and `xylax.multimodal` (extracting
    `text_spec = spec.text if isinstance(spec, VisionTextSpec) else spec`), compiling each case in `mode="eval"` and
    running 8 `@pytest.mark.golden` test cases:
    - 4 offline policy tests (`test_tokenizer_golden_fixture_policy[preset]`) checking `schema_version`, 40-hex
      `revision`, `license`, no `timestamp`, and `size <= 2 MiB`.
    - 4 parity tests (`test_tokenizer_golden_parity[preset]`) resolving pinned-SHA `tokenizer.json` +
      `tokenizer_config.json` at golden test runtime via
      `text_spec.resolve_artifacts(data_dir=os.environ.get("XYLAX_GOLDEN_TOKENIZER_CACHE"))` (avoiding checking 34.36
      MiB `siglip2_224` `tokenizer.json` into VCS), verifying exact `tokenizer_sha256` & `tokenizer_config_sha256`, and
      asserting exact `input_ids`, `attention_mask`, and `token_type_ids` equality.

#### 31. `.gitlab-ci.yml`, `tests/doctor/test_lint.sh`, and `tests/doctor/test_package_support.sh` (Modify)

- **Type / Scope:** CI jobs, static firewall probes, and clean-venv packaging probes.
- **Proposed Changes:**
  - `.gitlab-ci.yml`: update the `golden` job to run `devenv shell uv sync --extra golden --extra text` and
    `check_report.py golden.xml --expected 38` (30 existing + 8 tokenizer golden tests); in `sources-optional`, add
    `--extra text` and append `tests/text/ tests/multimodal/` to its pytest command.
  - `test_lint.sh`: add `src/xylax/text/host/_firewall_probe.py`, `src/xylax/multimodal/host/_firewall_probe.py`
    (synthetic `--stdin-filename` probe paths piped to `ruff check --select TID251`), `src/xylax/text/specs.py`, and
    `src/xylax/multimodal/specs.py` to the `TID251` rejection loop.
  - `test_package_support.sh`:
    - In the `base` branch (before the `jax`/`jaxlib`/`scipy`/`grain` leak check), assert
      `importlib.util.find_spec("tokenizers") is None`, verify `import xylax.text`, `TokenizerConfig.pretokenized()`,
      and `resolve_artifacts()` without `tokenizers`; in a post-leak-check `if extra == "base":` block (matching
      `if extra == "tfds":`), verify `TextSpec(...).compile(...)` and batch iteration succeed without `tokenizers`.
    - Add `text` to the clean-venv loop asserting zero
      `PIL`/`cv2`/`soundfile`/`soxr`/`transformers`/`torch`/`tensorflow`/`torchcodec` packages installed, zero eager
      `jax`/`jaxlib`/`scipy`/`grain`/`tokenizers`/`huggingface_hub` imports on `import xylax.text`, and post-leak-check
      verification that `tokenizers` and `huggingface_hub` are importable.

#### 32. Existing Firewall, Modality, Registry, Parity & Example Test Suites (Modify)

- **Type / Scope:** Cross-cutting regression tests (`tests/test_import_firewall.py`, `tests/test_modalities.py`,
  `tests/test_registry.py`, `tests/test_cross_modal_parity.py`, `tests/test_examples.py`).
- **Proposed Changes:**
  - `test_import_firewall.py`: extend `test_core_acyclic_from_jax_and_modalities` (4-tier DAG + zero cross-leaf
    imports), `test_static_ast_host_firewall` (adding `text/host`, `multimodal/host`, eager modality files, and zero
    top-level `tokenizers`/`huggingface_hub` imports), `HOST_IMPORTS`,
    `test_subprocess_host_imports_keep_jax_and_grain_out_of_sys_modules` (adding `'tokenizers'`, `'huggingface_hub'`,
    `'transformers'` to `leaked`), `test_sources_import_loads_no_backend_and_registers_catalog_uris` (adding
    `'xylax.text'`, `'xylax.multimodal'`, `'tokenizers'`, `'huggingface_hub'` to `leaked`), and
    `test_shared_definitions_are_imported_not_redefined` (pinning `_coerce_nested_config`, `PrepareLabelsOp`,
    `_prepare_target_labels`, `CLIP_NORM`, and `TrainValSplit`/`TrainTestSplit`/`TrainValTestSplit`).
  - `test_modalities.py` & `test_registry.py`: update `forbidden_prefixes` in `test_modalities.py`; verify `Modality`,
    `CorruptionModality`, explicit-import registration (absent on bare `import xylax`, registered on `import xylax.text`
    / `import xylax.multimodal`), and PEP 562 lazy exports; in
    `test_release_builders_resolve_and_are_named_by_the_uri_lookup_error`, import `xylax.text` and `xylax.multimodal`,
    verify `{"uk_lex", "mm_imdb"} <= set(releases)`, and assert `DATASET_REGISTRY.get("arxivcap").builder is None` and
    `DATASET_REGISTRY.get("biomedica").builder is None`.
  - `test_cross_modal_parity.py`: build a synthetic offline `tokenizers.Tokenizer` saved to
    `tmp_path / "tokenizer.json"` for text/multimodal fixtures; extend existing parameterized tests (`metadata_mode`,
    `padding_mask`, deterministic eval, `ReplayState` resume, single XLA compilation `_cache_size() == 1`) across
    `("vision", "acoustic", "text", "multimodal")`; extend `test_cross_modal_auto_gated_stage_typed_cache_cutpoints`
    with text (Path A & Path B) and multimodal cases; add 4-device sharding (`require_4_devices`) and non-corruption
    `MetadataSidecar` parity tests across all four modalities; assert empty `resolved_artifacts` is omitted from
    `ExecutedConfig`, pre-change vision `ExecutedConfig.sha256()` and `DecodeVisionImage` cache fingerprints are
    unchanged, and wrapper corruption transforms are preserved under `compile_with_artifacts`.
  - `test_examples.py`: register offline text and multimodal examples in `OFFLINE_RUNS`.

#### 33. Examples, User Documentation & Per-Directory `EGM.md` Blueprints (Create / Modify)

- **Type / Scope:** Runnable examples, user-facing docs, and architectural blueprints.
- **Proposed Changes:**
  - Create `examples/text/uk_lex_and_text_classification.py` and `examples/multimodal/vision_text_benchmarks.py`
    (offline synthetic fixture mode by default + `--root` CLI for real datasets) and register in `examples/README.md`.
  - Create `docs/text.md` and `docs/multimodal.md`; update `docs/presets.md` (82 total presets: `+4` text, `+4`
    multimodal, plus EmbeddingGemma and DeBERTa-v3 recipes), `docs/datasets.md` (`UK-LEX`, `MM-IMDb 2.0/1.0`,
    `ArxivCap-60k`, `BIOMEDICA-15k` recipes), `docs/sources.md` (`LazyJsonlRecordSource` `in_memory`, leaf text metadata
    exclusion, JSONL multi-label note), `docs/api.md`, `docs/getting_started.md`, `docs/golden_tests.md` (tokenizer
    golden fixtures and 38-test report count), `docs/extending.md`, `docs/README.md` (82 presets), and `README.md`.
  - Update existing `EGM.md` files (`src/xylax/EGM.md`, `src/xylax/core/EGM.md`, `src/xylax/sources/EGM.md`,
    `src/xylax/jax/EGM.md`, `src/xylax/vision/EGM.md`, `src/xylax/vision/host/sources/EGM.md`,
    `src/xylax/vision/device/EGM.md`, `src/xylax/acoustic/EGM.md`) and create blueprints (`src/xylax/text/EGM.md`,
    `src/xylax/text/host/EGM.md`, `src/xylax/text/host/sources/EGM.md`, `src/xylax/multimodal/EGM.md`,
    `src/xylax/multimodal/host/EGM.md`, `src/xylax/multimodal/host/sources/EGM.md`).

### Verification Plan

- **Lockfile & Packaging Build:**
  - Relock with pinned `uv@0.11.16 lock` per [AGENTS.md](../../AGENTS.md), verify zero
    `torch`/`tensorflow`/`transformers` in `[text]` resolution and zero direct `scipy` dependency, and run
    `sh tests/doctor/test_package_support.sh` (validating wheel/sdist metadata, zero eager `scipy` import, clean-venv
    `base` pretokenized text support, and clean-venv `[text]` isolation without `PIL`/`cv2`).
- **Focused Unit & Integration Tests:**
  - `uv run pytest tests/text/ tests/multimodal/`
  - `uv run pytest tests/sources/test_tabular_sources.py tests/sources/test_arrow_sources.py tests/sources/test_hf_source.py tests/sources/test_projection_and_preflight.py tests/test_grain_engine_resources.py tests/test_core_labels_and_artifacts.py`
  - `uv run pytest tests/test_import_firewall.py tests/test_modalities.py tests/test_registry.py tests/test_vision_preset_contracts.py tests/test_vision_mixing.py tests/test_examples.py`
- **4-Device Sharding & Cross-Modal Parity:**
  - `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_cross_modal_parity.py tests/test_device_prefetch_sharding.py`
- **Full Default Suite & Opt-In Golden Tokenizer Certification:**
  - `uv run pytest` (offline default suite; zero regressions on existing vision/acoustic hashes, caches, and replays)
  - `uv run pytest -o addopts= -m golden tests/text/golden/test_tokenizer_golden.py` (comparing checked-in token-ID
    parity fixtures for `modernbert`, `clip_224`, `siglip2_224`, `biomedclip_224`)
  - Full CI golden report check (restoring the torch-free `.devenv` afterward per
    [docs/golden_tests.md](../golden_tests.md)):
    `uv sync --extra golden --extra text && uv run pytest -o addopts= -m golden --junitxml=golden.xml && uv run python tests/acoustic/golden/check_report.py golden.xml --expected 38 && uv sync`
- **Static Analysis, Firewall Probes & Formatting:**
  - `sh tests/doctor/test_lint.sh` (Ruff check, `TID251` probes across core/sources/vision/acoustic/text/multimodal,
    `ruff format --check .`, `mdformat --check --wrap 120`, and `ty check src/`)

______________________________________________________________________

*Drafted with EGM*
