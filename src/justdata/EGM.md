# `justdata` Blueprint

## System Overview

`justdata` (`2.0.0`) is a pure-Python Grain (CPU host) + JAX (accelerator device) multimodal data pipeline library for
vision and acoustic workloads with zero TensorFlow, PyTorch, or SciPy runtime dependencies. Every pipeline compiles a
declarative, serializable `PipelineSpec` into a `PipelinePlan(HostStage, DeviceStage)` executed as a `PipelineBundle`
with deterministic record-addressed host PRNG (`PCG64`), Threefry device PRNG, optional Arrow IPC v2 disk caching and
offline inventory snapshots at explicit cutpoints, and SHA-256 `ExecutedConfig` provenance.

```mermaid
flowchart TD
    Root["justdata (lazy top-level API & corruptions dispatcher)"]
    Core["justdata.core (JAX-free specs, registries, Arrow storage, Grain engine)"]
    Jax["justdata.jax (DeviceStage, PRNG, GSPMD sharding, zero-collective mixing, loader, ETL)"]
    Sources["justdata.sources (modality-neutral folder/manifest/Arrow/HF/TFDS sources, wrap, project)"]
    Vision["justdata.vision (specs, datasets, presets, Mini-C, eval_buckets)"]
    VisionHost["justdata.vision.host (CPU decode, crops, RA/TA, geometry, corruptions, sources)"]
    VisionDev["justdata.vision.device (pure-JAX norm, color/blur/erasing, Mixup/CutMix, targets)"]
    Acoustic["justdata.acoustic (AudioPreset, schema, 27 presets, DCASE, stats, corruptions)"]
    AcousticHost["justdata.acoustic.host (soundfile/av, soxr, segment, wf-aug, corruptions, sources)"]
    AcousticDev["justdata.acoustic.device (frontends, AST/EfficientAT compat, augment, layouts)"]
    Lazy["justdata._lazy (shared PEP 562 bind_lazy_exports helper)"]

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
    Root --> Lazy
    Core --> Lazy
    Sources --> Lazy
    Vision --> Lazy
    VisionHost --> Lazy
    Acoustic --> Lazy
    AcousticHost --> Lazy
```

## Local Interface & Invariants

- **Interface**:
  - `[__init__.py:__version__]` (`"2.0.0"`), plus 10 PEP 562 lazy top-level exports: `admit_inventory`,
    `open_inventory`, `load`, `load_inventory`, `load_replay_epoch`, `compute_feature_stats`, `PipelineBundle`,
    `ReplayEpoch`, `create_corruption_datasets`, and the `sources` submodule.
  - `[corruptions.py:create_corruption_datasets]`: Modality dispatcher (`"vision"` ->
    `justdata.vision.minic.create_minic_datasets`, `"acoustic"` ->
    `justdata.acoustic.corruptions.create_audio_corruption_datasets`) returning `PipelineBundle | list[PipelineBundle]`;
    takes `(modality, source, spec, *, split=None, corruption_types, loader_options, ...)` like the other loaders, with
    `source` a URI, a `RecordSource`, or a homogeneous sequence of either.
  - `[_lazy.py:bind_lazy_exports]`: Shared internal PEP 562 `__getattr__`/`__dir__` helper backing lazy package facades
    across `justdata`, `justdata.core`, `justdata.sources`, `justdata.vision`, `justdata.vision.host`,
    `justdata.vision.host.sources`, `justdata.acoustic`, `justdata.acoustic.host`, and `justdata.acoustic.host.sources`.
    Every resolved submodule or attribute is written back into the package globals, so later lookups skip `__getattr__`;
    `__dir__` lists the package globals plus all mapped exports, lazy submodules, and `__all__`.
  - `py.typed`: PEP 561 type-checker marker.
- **Local Invariants**:
  - Top-level `import justdata` stays strictly lazy and must never import `jax`, `jaxlib`, `scipy`, `grain`,
    `tensorflow`, `torch`, `torchcodec`, `justdata.vision`, or `justdata.acoustic`.
  - Explicit modality namespaces are enforced: callers import `justdata.vision` or `justdata.acoustic` before resolving
    built-in datasets or presets (the legacy `justdata.audio` alias has been removed).
- **Local Side Effects**:
  - Accessing lazy attributes on `justdata` imports the corresponding target submodule (`justdata.core.inventory`,
    `justdata.jax.loader`, `justdata.jax.stats`, `justdata.corruptions`, or `justdata.sources`).

## Subdirectories & System Boundaries

- `./core/EGM.md`: Modality- and JAX-free orchestration layer (protocols, specs, thread-safe registries, source URI
  routing, metadata, domain filters, Arrow IPC v2 record storage, offline inventory admission, `ExecutedConfig`
  provenance, and lazy Grain execution engine).
- `./jax/EGM.md`: Modality-neutral JAX device execution layer (`DeviceStage` compilation, Threefry PRNG derivation,
  GSPMD `Mesh` sharding/prefetching, 0-collective Marsaglia-Tsang `sample_beta` scoped batch mixing,
  `PipelineBundle`/`ReplayEpoch`, `load`/`load_inventory`/`load_replay_epoch`, device ETL caching, and streaming feature
  stats).
- `./sources/EGM.md`: Modality-neutral `RecordSource` builders (`from_folder`, `from_manifest`, `from_records`,
  `from_columns`, `from_arrow_table`, `from_arrow`, `from_hf`, `from_tfds`), `wrap(...)`, `project(...)`, and the
  `hf:`/`tfds:` URI loader registration helper.
- `./vision/EGM.md`: Vision modality root (declarative classification/DINOv2/segmentation/panoptic specs, dataset and
  preset registrations, Mini-C builders, bucketed dense evaluation, and dense file loading).
  - `./vision/host/EGM.md`: JAX-free CPU image/mask decode, crops, Pillow RA/TA auto-augment, dense/panoptic recorded
    geometry and target packing, Poisson blending, compositing, filters, color spaces, and horizon geometry.
    - `./vision/host/corruptions/EGM.md`: 19 pure-CPU Mini-C, standard, and continuous-strength photometric corruptions
      and stack composition.
    - `./vision/host/sources/EGM.md`: Picklable Zenodo (`zenodo:`) and WILDS (`wilds:`) catalog `RecordSource` adapters.
  - `./vision/device/EGM.md`: Pure-JAX normalization, photometric distortion, color jitter, solarize/blur, random
    erasing, zero-collective Mixup/CutMix, late target index expansion, and logit upsampling ops.
- `./acoustic/EGM.md`: Acoustic modality root (`AudioSample` schema, `AudioPreset` specs, 27 built-in presets, dataset
  registrations, DCASE 2025 builders/metrics, split-guarded stats, and corruption bundles).
  - `./acoustic/host/EGM.md`: JAX-free CPU `soundfile`/`av` decoding, `soxr` resampling, channel selection,
    preprocessing, segmentation, eval views, metadata encoding, and 10 waveform augmentations.
    - `./acoustic/host/sources/EGM.md`: DCASE 2025 Task 1 (`dcase2025:` / `dcase2025_task1`) `RecordSource` and
      split-leakage guards.
    - `./acoustic/host/corruptions/EGM.md`: 18 pure-NumPy waveform/spectrogram corruptions and
      `AudioCorruptionTransform`.
  - `./acoustic/device/EGM.md`: Pure-JAX `DeviceStage` compiler, feature normalization, layout/dtype conversion, and
    label preparation/mixing.
    - `./acoustic/device/frontends/EGM.md`: 9 pure-JAX STFT/Mel/log-mel/Kaldi/MFCC/PCEN/AST frontends with
      host-`float64` precomputation and `Precision.HIGHEST`.
    - `./acoustic/device/compat/EGM.md`: AST and EfficientAT/DyMN/PaSST compatibility ops (`ast.py`, `efficientat.py`).
    - `./acoustic/device/augment/EGM.md`: Per-sample spectrogram ops, static-shape PaSST `Patchout`, and zero-collective
      WavMix/Mixup/CutMix/BatchMixStyle ops.

## Global Invariants

- **Strict Import Firewall**: Zero `tensorflow`, `torch`, or `torchcodec` imports exist anywhere in `src/justdata/**`.
  `justdata.core`, `justdata.sources`, `justdata.vision.host/**`, `justdata.acoustic.host/**`, and eager
  `justdata.vision`/`justdata.acoustic` entrypoints enforce a zero-`jax`/`jaxlib`/`scipy` firewall (enforced statically
  by Ruff `TID251` and dynamically by subprocess import tests). `grain` is imported strictly lazily inside
  `core/engine.py`, and `tensorflow_datasets` is imported strictly lazily inside `sources/tfds.py`.
- **Static Typing of Optional Backends**: `pyproject.toml` has no `replace-imports-with-any` entries;
  `[tool.ty.analysis] allowed-unresolved-imports` tolerates only the optional backends `av`, `array_record`, `datasets`,
  `tensorflow_datasets` (with their submodules where listed), and `wilds` being absent from the environment.
- **Acyclic Layering & Firewall Boundaries**: `justdata.core` never imports `justdata.jax`, `justdata.sources`,
  `justdata.vision`, or `justdata.acoustic`; `justdata.sources` imports only `justdata.core` (plus the root
  `justdata._lazy` helper); `justdata.jax` imports `justdata.core` and `justdata.sources` but never modality packages;
  host packages never import device packages. Within each modality, `host` and `device` subpackages may import shared
  JAX-free config/spec/schema modules from their modality root (and `justdata.acoustic.device.compat.ast` imports
  `ast_waveform_buffer_length` from `justdata.acoustic.host.segment`; `justdata.vision.device.normalize` imports
  `justdata.vision.specs`, which transitively loads
  `justdata.vision.host.{geometry,panoptic_targets,semantic_targets}`), while modality root builders lazily import
  `justdata.jax`.
- **Deterministic Reproducibility & Provenance**: Host stochasticity uses record-addressed `PCG64` seeded by
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)` and device stochasticity uses stateless
  `Threefry` keys (`per_sample` folding `(epoch, view, op_index, global_record_index, repetition_index)` and `per_batch`
  folding `(epoch, view, batch_index, shard_id, op_index)` into the run key). Host draws and `per_sample` keys are
  bit-identical independent of worker count or mesh topology. Under the default `mixing_scope="per_device"`, batch
  mixers draw partners inside each of the `D = topology.effective_data_shards` shards, so mixed batches are reproducible
  for a fixed data-shard count (any worker count) but change with `D`; `mixing_scope="global"` folds `shard_id=0` and
  mixes across the global batch, independent of `D`. `ReplayState` v2 records `data_shards` and `mixing_scope`. Every
  `PipelineBundle` exposes a canonical SHA-256 `ExecutedConfig` written to provenance sidecars on caches and
  inventories.
- **Zero-Collective Sharded Mixing**: All vision and acoustic batch mixers (`MixupCutMixOp`, `WavMix`,
  `ASTMixWaveformsOp`, `AudioMixup`, `AudioCutMix`, `BatchMixStyle`) operate via `justdata.jax.mixing`
  (`apply_scoped_batch_mix` + fixed-step Marsaglia-Tsang `sample_beta`) over `[D, B_local]` shards with zero GSPMD
  collectives under `mixing_scope="per_device"`.
- **Untrusted Input & Resource Safety**: Remote downloads validate URLs, SHA-256 checksums, byte/extraction budgets,
  archive path traversal/symlinks, and atomic cache writes; image decode enforces `256 MiB` / `32,768` dim /
  `64,000,000` pixel limits; audio decode enforces a `256 MiB` (`67,108,864` float32 samples) budget before allocation.
- **Cross-Modal Parity**: Vision and acoustic pipelines share identical contracts for `metadata_mode` (`"full"`,
  `"numeric_only"`, `"none"`), `padding_mask`, deterministic eval views, replay epochs, cache cutpoints, corruption
  views, and Arrow IPC v2 inventory admission.

## Global Side Effects

- Importing `justdata.vision` or `justdata.acoustic` registers built-in datasets, presets, and URI source loaders in
  process-global `justdata.core` registries.
- Loading datasets, caches, or inventories writes dataset artifacts, Arrow IPC v2 shards, and JSON provenance sidecars
  to local `data_dir` / `cache_dir` (default `~/.cache/justdata`) or caller-specified local paths.
- Initializing `justdata.jax` pipelines triggers JAX runtime device discovery, XLA JIT compilation of `DeviceStage`, and
  host-to-device prefetch threads.

## System Verification

- Import firewall, core/modality contracts, and cross-modal parity:
  `uv run pytest tests/test_import_firewall.py tests/test_modalities.py tests/test_cross_modal_parity.py tests/test_release_version.py`
- Full default test suite: `uv run pytest`
- CI lint: Ruff lint and formatting, `TID251` firewall probes, Markdown formatting, and ty:
  `sh tests/doctor/test_lint.sh`
