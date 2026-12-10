# `xylax` Blueprint

## System Overview

`xylax` (`2.0.0`) is a pure-Python Grain (CPU host) + JAX (accelerator device) multimodal data pipeline library for
vision, acoustic, text, and multimodal vision+text workloads with zero TensorFlow, PyTorch, or SciPy direct
dependencies. Every pipeline compiles a declarative, serializable `PipelineSpec` into a
`PipelinePlan(HostStage, DeviceStage)` executed as a `PipelineBundle` with deterministic record-addressed host PRNG
(`PCG64`), Threefry device PRNG, optional Arrow IPC disk caching and offline inventory snapshots at explicit cutpoints,
and SHA-256 `ExecutedConfig` provenance.

```mermaid
flowchart TD
    Root["xylax (lazy top-level API & corruptions dispatcher)"]
    Core["xylax.core (JAX-free specs, labels, registries, Arrow storage, Grain engine)"]
    Jax["xylax.jax (DeviceStage, PRNG, GSPMD sharding, zero-collective mixing, loader, ETL)"]
    Sources["xylax.sources (modality-neutral folder/manifest/lazy JSONL/Arrow/HF/TFDS sources, wrap, project)"]
    Vision["xylax.vision (specs, datasets, presets, Mini-C, eval_buckets)"]
    VisionHost["xylax.vision.host (CPU decode, crops, RA/TA, geometry, corruptions, sources)"]
    VisionDev["xylax.vision.device (pure-JAX norm, color/blur/erasing, Mixup/CutMix, targets)"]
    Acoustic["xylax.acoustic (AudioPreset, schema, 34 presets, DCASE, stats, corruptions)"]
    AcousticHost["xylax.acoustic.host (soundfile/av, soxr, segment, wf-aug, corruptions, sources)"]
    AcousticDev["xylax.acoustic.device (frontends, AST/EfficientAT compat, augment, layouts)"]
    Text["xylax.text (TokenizerConfig, TextSpec, schema, 4 presets, datasets)"]
    TextHost["xylax.text.host (tokenizer resolver, text ops, from_uk_lex)"]
    Multimodal["xylax.multimodal (VisionTextSpec, branch plan merger, 4 presets, datasets)"]
    MultimodalHost["xylax.multimodal.host (from_mm_imdb)"]
    Lazy["xylax._lazy (shared PEP 562 bind_lazy_exports helper)"]

    Root --> Core
    Root --> Jax
    Root --> Sources
    Root --> Vision
    Root --> Acoustic
    Jax --> Core
    Jax --> Sources
    Sources --> Core
    Vision --> Core
    Vision --> Jax
    Vision --> Sources
    Vision --> VisionHost
    Vision --> VisionDev
    VisionHost --> Core
    VisionHost --> Sources
    VisionHost --> Vision
    VisionDev --> Jax
    VisionDev --> Core
    VisionDev --> Vision
    Acoustic --> Core
    Acoustic --> Jax
    Acoustic --> Sources
    Acoustic --> AcousticHost
    Acoustic --> AcousticDev
    AcousticHost --> Core
    AcousticHost --> Sources
    AcousticHost --> Acoustic
    AcousticDev --> Jax
    AcousticDev --> Core
    AcousticDev --> Acoustic
    AcousticDev --> AcousticHost
    Text --> Core
    Text --> Jax
    Text --> Sources
    Text --> TextHost
    TextHost --> Core
    TextHost --> Sources
    TextHost --> Text
    Multimodal --> Core
    Multimodal --> Jax
    Multimodal --> Sources
    Multimodal --> Vision
    Multimodal --> Text
    Multimodal --> MultimodalHost
    MultimodalHost --> Core
    MultimodalHost --> Sources
    MultimodalHost --> Multimodal
    Root --> Lazy
    Core --> Lazy
    Sources --> Lazy
    Vision --> Lazy
    VisionHost --> Lazy
    Acoustic --> Lazy
    AcousticHost --> Lazy
    Text --> Lazy
    TextHost --> Lazy
    Multimodal --> Lazy
    MultimodalHost --> Lazy
```

## Local Interface & Invariants

- **Interface**:
  - `[__init__.py:__version__]` (`"2.0.0"`), plus 10 PEP 562 lazy top-level exports: `admit_inventory`,
    `open_inventory`, `load`, `load_inventory`, `load_replay_epoch`, `compute_feature_stats`, `PipelineBundle`,
    `ReplayEpoch`, `create_corruption_datasets`, and the `sources` submodule.
  - `[corruptions.py:create_corruption_datasets]`: Modality dispatcher typed to `CorruptionModality` (`"vision"` ->
    `xylax.vision.minic.create_minic_datasets`, `"acoustic"` ->
    `xylax.acoustic.corruptions.create_audio_corruption_datasets`; `"text"` and `"multimodal"` raise `ValueError`)
    returning `PipelineBundle | list[PipelineBundle]`; takes
    `(modality, source, spec, *, split=None, corruption_types, loader_options, ...)` like the other loaders, with
    `source` a URI, a `RecordSource`, or a homogeneous sequence of either.
  - `[_lazy.py:bind_lazy_exports]`: Shared internal PEP 562 `__getattr__`/`__dir__` helper backing lazy package facades
    across `xylax`, `xylax.core`, `xylax.sources`, `xylax.vision`, `xylax.vision.host`, `xylax.vision.host.sources`,
    `xylax.acoustic`, `xylax.acoustic.host`, `xylax.acoustic.host.sources`, `xylax.text`, `xylax.text.host`,
    `xylax.text.host.sources`, `xylax.multimodal`, `xylax.multimodal.host`, and `xylax.multimodal.host.sources`. Every
    resolved submodule or attribute is written back into the package globals, so later lookups skip `__getattr__`;
    `__dir__` lists the package globals plus all mapped exports, lazy submodules, and `__all__`.
  - `py.typed`: PEP 561 type-checker marker.
- **Local Invariants**:
  - Top-level `import xylax` stays strictly lazy and must never import `jax`, `jaxlib`, `scipy`, `grain`, `tensorflow`,
    `torch`, `torchcodec`, `tokenizers`, `huggingface_hub`, `xylax.vision`, `xylax.acoustic`, `xylax.text`, or
    `xylax.multimodal`.
  - Explicit modality namespaces are enforced: callers import `xylax.vision`, `xylax.acoustic`, `xylax.text`, or
    `xylax.multimodal` before resolving built-in datasets or presets.
- **Local Side Effects**:
  - Accessing lazy attributes on `xylax` imports the corresponding target submodule (`xylax.core.inventory`,
    `xylax.jax.loader`, `xylax.jax.stats`, `xylax.corruptions`, or `xylax.sources`).

## Subdirectories & System Boundaries

- `./core/EGM.md`: Modality- and JAX-free orchestration layer (protocols, specs, thread-safe registries, source URI
  routing, metadata, domain filters, Arrow IPC record storage, offline inventory admission, `ExecutedConfig` provenance,
  and lazy Grain execution engine).
- `./jax/EGM.md`: Modality-neutral JAX device execution layer (`DeviceStage` compilation, Threefry PRNG derivation,
  GSPMD `Mesh` sharding/prefetching, 0-collective Marsaglia-Tsang `sample_beta` scoped batch mixing,
  `PipelineBundle`/`ReplayEpoch`, `load`/`load_inventory`/`load_replay_epoch`, device ETL caching, and streaming feature
  stats).
- `./sources/EGM.md`: Modality-neutral `RecordSource` builders (`from_folder`, `from_manifest`, `from_records`,
  `from_columns`, `from_arrow_table`, `from_arrow`, `from_hf`, `from_tfds`), `wrap(...)`, `project(...)`, and the
  `hf:`/`tfds:` URI loader registration helper.
- `./vision/EGM.md`: Vision modality root (declarative classification, DINOv2, paired-segmentation, and
  recorded-geometry `VisionDenseSpec` specs, dataset and preset registrations, Mini-C builders, bucketed dense
  evaluation, and dense file loading).
  - `./vision/host/EGM.md`: JAX-free CPU image/mask decode, crops, Pillow RA/TA auto-augment, recorded dense geometry
    with semantic/panoptic/instance/depth/flow/camera target families, Poisson blending, compositing, filters, color
    spaces, and horizon geometry.
    - `./vision/host/corruptions/EGM.md`: 19 pure-CPU Mini-C, standard, and continuous-strength photometric corruptions
      and stack composition.
    - `./vision/host/sources/EGM.md`: Picklable Zenodo (`zenodo:`), WILDS (`wilds:`), and SHIFT (`shift:`) catalog
      `RecordSource` adapters, plus local builders for dense image releases, Real-IAD, PolypGen, ACDC, RGB MUSES, and
      Wild-Time FMoW.
  - `./vision/device/EGM.md`: Pure-JAX normalization, photometric distortion, color jitter, solarize/blur, random
    erasing, zero-collective Mixup/CutMix, late target index expansion, and logit upsampling ops.
- `./acoustic/EGM.md`: Acoustic modality root (`AudioSample` schema, `AudioPreset` specs, 34 built-in presets, dataset
  registrations, DCASE 2025 builders/metrics, split-guarded stats, and corruption bundles).
  - `./acoustic/host/EGM.md`: JAX-free CPU `soundfile`/`av` decoding, `soxr` resampling, channel selection,
    preprocessing, segmentation, eval views, metadata encoding, and 10 waveform augmentations.
    - `./acoustic/host/sources/EGM.md`: DCASE 2025 Task 1 `RecordSource`, its `from_dcase2025` builder, and
      split-leakage guards.
    - `./acoustic/host/corruptions/EGM.md`: 18 pure-NumPy waveform/spectrogram corruptions and
      `AudioCorruptionTransform`.
  - `./acoustic/device/EGM.md`: Pure-JAX `DeviceStage` compiler, feature normalization, layout/dtype conversion, and
    label preparation/mixing.
    - `./acoustic/device/frontends/EGM.md`: 11 pure-JAX STFT/Mel/log-mel/Kaldi/MFCC/PCEN/AST frontends with
      host-`float64` precomputation and `Precision.HIGHEST`.
    - `./acoustic/device/compat/EGM.md`: AST and EfficientAT/DyMN/PaSST compatibility ops (`ast.py`, `efficientat.py`).
    - `./acoustic/device/augment/EGM.md`: Per-sample spectrogram ops, static-shape PaSST `Patchout`, and zero-collective
      WavMix/Mixup/CutMix/BatchMixStyle ops.
- `./text/EGM.md`: Standalone text modality root (`TextSample` schema, `TokenizerConfig`, `TextSpec`, 4 built-in
  presets, and `uk_lex` registration; no `*.device` subpackage).
  - `./text/host/EGM.md`: JAX-free main-process tokenizer resolver, per-PID immutable Rust `Tokenizer` cache, and 4 text
    host transform ops.
    - `./text/host/sources/EGM.md`: Local `UK-LEX` release builder (`from_uk_lex`).
- `./multimodal/EGM.md`: Composite vision+text modality root (`VisionTextSample`, `VisionTextSpec`, branch plan merger,
  4 built-in presets, and `mm_imdb`/`arxivcap`/`biomedica` registrations; no `*.device` subpackage).
  - `./multimodal/host/EGM.md`: JAX-free multimodal host facade.
    - `./multimodal/host/sources/EGM.md`: Local `MM-IMDb` 1.0 & 2.0 release builder (`from_mm_imdb`).

## Global Invariants

- **Strict Import Firewall**: Zero `tensorflow`, `torch`, or `torchcodec` imports exist anywhere in `src/xylax/**`.
  `xylax.core`, `xylax.sources`, `xylax.{vision,acoustic,text,multimodal}.host/**`, and eager modality entrypoints
  enforce a zero-`jax`/`jaxlib`/`scipy` firewall (enforced statically by Ruff `TID251` and dynamically by subprocess
  import tests). `grain` is imported strictly lazily inside `core/engine.py`, `tensorflow_datasets` strictly lazily
  inside `sources/tfds.py`, and `tokenizers`/`huggingface_hub` strictly lazily inside `text/host/tokenizer.py`.
- **Static Typing of Optional Backends**: `pyproject.toml` has no `replace-imports-with-any` entries;
  `[tool.ty.analysis] allowed-unresolved-imports` tolerates only the optional backends `av`, `array_record`, `datasets`,
  `huggingface_hub`, `tensorflow_datasets`, `tokenizers`, and `wilds` (with their submodules where listed) being absent
  from the environment.
- **Acyclic Layering & Firewall Boundaries**: 4-tier strict one-way DAG: `xylax.core` never imports `xylax.jax`,
  `xylax.sources`, or any modality; `xylax.sources` imports only `xylax.core` (plus `xylax._lazy`); `xylax.jax` imports
  `xylax.core` and `xylax.sources` but never modality packages; leaf modalities (`vision`, `acoustic`, `text`) never
  import one another or `multimodal`; `multimodal` composes only `vision` and `text` (never `acoustic`); host packages
  never import device packages. Within each modality, `host` and `device` subpackages may import shared JAX-free
  config/spec/schema modules from their modality root (and `xylax.acoustic.device.compat.ast` imports
  `ast_waveform_buffer_length` from `xylax.acoustic.host.segment`; `xylax.vision.device.normalize` imports
  `xylax.vision.specs`, which transitively loads `xylax.vision.host.geometry` and the target-family modules
  `xylax.vision.host.{semantic_targets,panoptic_targets,instance_targets,field_targets}`), while modality root builders
  lazily import `xylax.jax`.
- **Deterministic Reproducibility & Provenance**: Host stochasticity uses record-addressed `PCG64` seeded by
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)` and device stochasticity uses stateless
  `Threefry` keys (`per_sample` folding `(epoch, view, op_index, global_record_index, repetition_index)` and `per_batch`
  folding `(epoch, view, batch_index, shard_id, op_index)` into the run key). Host draws and `per_sample` keys are
  bit-identical independent of worker count or mesh topology. Under the default `mixing_scope="per_device"`, batch
  mixers draw partners inside each of the `D = topology.effective_data_shards` shards, so mixed batches are reproducible
  for a fixed data-shard count (any worker count) but change with `D`; `mixing_scope="global"` folds `shard_id=0` and
  mixes across the global batch, independent of `D`. `ReplayState` records `data_shards` and `mixing_scope`. Every
  `PipelineBundle` exposes a canonical SHA-256 `ExecutedConfig` written to provenance sidecars on caches and
  inventories.
- **Zero-Collective Sharded Mixing**: All vision and acoustic batch mixers (`MixupCutMixOp`, `WavMix`,
  `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`, `BatchMixStyle`) operate via `xylax.jax.mixing`
  (`apply_scoped_batch_mix` + fixed-step Marsaglia-Tsang `sample_beta`) over `[D, B_local]` shards with zero GSPMD
  collectives under `mixing_scope="per_device"`.
- **Untrusted Input & Resource Safety**: Remote downloads validate URLs, SHA-256 checksums, byte/extraction budgets,
  archive path traversal/symlinks, and atomic cache writes; image decode enforces `256 MiB` / `32,768` dim /
  `64,000,000` pixel limits; audio decode enforces a `256 MiB` (`67,108,864` float32 samples) budget before allocation;
  text enforces `128 MiB` tokenizer / `1 MiB` tokenizer-config / `4 MiB` UTF-8 text / `64` multi-text-item caps, and
  Grain workers clamp `TOKENIZERS_PARALLELISM=false` and `RAYON_NUM_THREADS=1`.
- **Cross-Modal Parity**: Vision, acoustic, text, and multimodal pipelines share identical contracts for `metadata_mode`
  (`"full"`, `"numeric_only"`, `"none"`), `padding_mask`, deterministic eval views, replay epochs, cache cutpoints,
  4-device sharding, and `MetadataSidecar` tracking.

## Global Side Effects

- Importing `xylax.vision`, `xylax.acoustic`, `xylax.text`, or `xylax.multimodal` registers built-in datasets, presets,
  and URI source loaders in process-global `xylax.core` registries.
- Loading datasets, caches, or inventories writes dataset artifacts, Arrow IPC shards, and JSON provenance sidecars to
  local `data_dir` / `cache_dir` (default `~/.cache/xylax`) or caller-specified local paths.
- Initializing `xylax.jax` pipelines triggers JAX runtime device discovery, XLA JIT compilation of `DeviceStage`, and
  host-to-device prefetch threads.

## System Verification

- Import firewall, core/modality contracts, and cross-modal parity:
  `uv run pytest tests/test_import_firewall.py tests/test_modalities.py tests/test_cross_modal_parity.py tests/test_release_version.py`
- Full default test suite: `uv run pytest`
- CI lint: Ruff lint and formatting, `TID251` firewall probes, Markdown formatting, and ty:
  `sh tests/doctor/test_lint.sh`
