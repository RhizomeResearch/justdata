# `justdata.acoustic`

## Overview

Acoustic modality package providing the canonical acoustic sample schema, JAX-free declarative `AudioPreset`
specifications, dataset and preset registrations (27 built-in model-family and generic presets), DCASE 2025 Task 1
source/target builders and metrics, split-guarded feature statistics, waveform/spectrogram corruption bundles, and a
strict host/device split (`./host/EGM.md` and `./device/EGM.md`). Replaces the removed v1 `justdata.audio` alias.

## Interface

- **Package Entry (`__init__.py`)**: Eagerly imports JAX-free `configs`, `datasets`, `evals`, `presets`, `schema`, and
  `justdata.core.filters` (registering acoustic datasets, URI loaders, and presets). Lazily loads `corruptions`,
  `dcase2025`, `device`, `host`, `stats`, and their public callables/classes via PEP 562 `__getattr__`.
- **Canonical Schema (`schema.py`)**: `[schema.py:AudioSample]` TypedDict (`waveform`, `sample_rate`, optional
  `waveform_length`, `label`, `features`, `duration`, `metadata`) plus 21 key constants (`AUDIO`, `WAVEFORM`,
  `WAVEFORM_LENGTH`, `SAMPLE_RATE`, `ORIGINAL_SAMPLE_RATE`, `LABEL`, `FEATURES`, `DURATION`, `METADATA`, `PATH`,
  `FILENAME`, `DATASET`, `SPLIT`, `EXAMPLE_ID`, `CLIP_ID`, `SOURCE_ID`, `START_TIME`, `END_TIME`, `AST_MIX_WAVEFORM`,
  `AST_MIX_LABEL`, `AST_MIX_LAMBDA`).
- **Declarative Configs & `AudioPreset` (`configs.py`)**:
  - `[configs.py:AudioPreset]` (`PipelineSpec` subclass) compiling host preprocessing/augmentation/segmentation and lazy
    device stages with `supported_cutpoints=("host_preprocessed", "host_ready", "device_frontend")`. Full plans prepend
    `justdata.core.specs.SelectInputKeys` over the canonical audio input keys (plus AST mix keys for `ast_kaldi_fbank`)
    and require one of `waveform`, `audio`, or `path`.
  - Core config dataclasses `[configs.py:AudioPreprocessConfig]`, `[configs.py:SegmentStrategyConfig]`,
    `[configs.py:STFTConfig]`, `[configs.py:MelConfig]`, `[configs.py:LogCompressionConfig]`,
    `[configs.py:FeatureNormConfig]`, `[configs.py:FrontendConfig]`, `[configs.py:LabelTransformConfig]`. Hash-only
    fixed-value fields (e.g. `AudioPreprocessConfig.cache_after_resample`, which must stay `True`) raise `ValueError`
    when set otherwise so they cannot silently change `preset_hash()`.
  - Augmentation config dataclasses `[configs.py:RandomGainConfig]`, `[configs.py:RandomTimeShiftConfig]`,
    `[configs.py:AdditiveNoiseConfig]`, `[configs.py:RandomClippingConfig]`,
    `[configs.py:DynamicRangeCompressionConfig]`, `[configs.py:RIRConvolutionConfig]`,
    `[configs.py:SpeedPerturbConfig]`, `[configs.py:CodecSimulationConfig]`, `[configs.py:AudioMixupConfig]`,
    `[configs.py:AudioCutMixSpecConfig]`, `[configs.py:AudioWavMixConfig]`, `[configs.py:AudioBatchMixStyleConfig]`.
  - Shape & key helpers `[configs.py:compute_num_frames]`, `[configs.py:unbatched_shape_for_layout]`,
    `[configs.py:frontend_output_kind]`, `[configs.py:default_output_key]`, `[configs.py:expected_audio_static_shape]`.
  - Config field `Literal` aliases, including `[configs.py:PresetChannelStrategy]`,
    `[configs.py:WaveformNormalization]`, `[configs.py:WindowKind]`, `[configs.py:STFTPadMode]`,
    `[configs.py:MelScale]`, `[configs.py:MelNorm]`, `[configs.py:LogKind]`, and `[configs.py:FrontendName]`, which
    `validate()` checks through `typing.get_args` instead of restating their values. Wider aliases nest narrower subsets
    that host/device modules import instead of re-listing values: `[configs.py:AudioLayout]` =
    `[configs.py:WaveformLayout]` (`bt`, `btc`) + `[configs.py:FeatureLayout]` (`btf`, `bft`, `bcft`, `btfc`);
    `[configs.py:LabelTransformMode]` = `[configs.py:ArrayLabelMode]` (used by `device/labels.py`) + `"text"`;
    `[configs.py:WaveformNormalization]` = `[configs.py:WaveformNormMode]` (accepted by `host/preprocessing.py`) +
    `"lufs"`.
- **Dataset & Source Registration (`datasets.py`)**: Task-kind constants (`AUDIO_CLASSIFICATION_SINGLE_LABEL`,
  `AUDIO_CLASSIFICATION_MULTI_LABEL`, `AUDIO_EVENT_DETECTION`, `AUDIO_RETRIEVAL`, `AUDIO_TEXT_PAIR`,
  `AUDIO_SELF_SUPERVISED`), 4 `DatasetInfo` registrations (`esc50`, `speech_commands`, `audioset`, `dcase2025_task1`),
  lazy `dcase2025:` / `dcase2025_task1` URI source loaders, and a call to
  `justdata.sources.uris.register_builtin_uri_loaders()` for the shared `hf:` / `tfds:` catalog loaders. The removed
  `hf_audio:` and `local_audio:` prefixes fail in `justdata.core.sources.get_source_loader` with replacement guidance.
- **Model-Family Frontends & Presets (`presets.py`)**:
  - 5 frontend config builders (`[presets.py:ast_frontend]`, `[presets.py:ced_frontend]`,
    `[presets.py:efficientat_frontend]`, `[presets.py:panns_frontend]`, `[presets.py:passt_frontend]`), metadata & AST
    mix constants re-exported from `schema.py` (`AST_REFERENCE_COMMIT`, `AST_RECIPE_CONFIGS`, `AST_MIX_LABEL`,
    `AST_MIX_LAMBDA`, `AST_MIX_WAVEFORM`, `DCASE_CLASSES`, `PATCH_GRID`, `PATCHOUT`), and 20 preset factory functions
    (`ast_*`, `ced_*`, `dcase2025_task1_*`, `dymn_*`, `efficientat_*`, `panns_cnn14_*`, `passt_*`) re-exported from
    `justdata.acoustic`.
  - Registers 27 built-in `AudioPreset`s in `PRESET_REGISTRY` spanning generic 16k/32k, AudioSet, DCASE 2025 Task 1
    native 44k, EfficientAT/DyMN, PaSST, CED, PANNs CNN14, and AST recipes.
- **DCASE 2025 Builders, Metrics & Stats (`dcase2025.py`, `evals.py`, `stats.py`)**:
  - `[dcase2025.py:make_source_dataset]` (defaults `mode="train"`, `split="dev_train_25"`, `allow_stats=True`),
    `[dcase2025.py:make_target_dataset]` (defaults `mode="eval"`, `allow_stats=False`), plus re-exported host DCASE
    helpers.
  - Pure-NumPy metrics `[evals.py:macro_classwise_accuracy]`, `[evals.py:per_device_accuracy]`,
    `[evals.py:per_scene_accuracy]`, `[evals.py:confusion_matrix]`.
  - Split-guarded `[stats.py:compute_feature_stats]` delegating lazily to `justdata.jax.stats.compute_feature_stats`.
- **Acoustic Corruption Suites (`corruptions.py`)**: `[corruptions.py:CorruptedAudioSpec]`,
  `[corruptions.py:CorruptedSpectrogramSpec]`, and `[corruptions.py:create_audio_corruption_datasets]` supporting both
  `corruption_domain="waveform"` and cached single-host `eval`-only `corruption_domain="spectrogram"`, plus re-exported
  host corruption registry functions.
- **Subdirectories**:
  - `./host/EGM.md`: JAX-free CPU decoding, `soxr` resampling, preprocessing, segmentation, metadata encoding, waveform
    augmentations, corruptions, and record sources.
  - `./device/EGM.md`: Pure-JAX frontends, AST/EfficientAT compat ops, spectrogram/Patchout/batch augmentations,
    normalization, layouts, labels, and `DeviceStage` compiler.

## Invariants

- **Zero-JAX Eager Import Firewall**: Importing `justdata.acoustic` (including `configs`, `datasets`, `evals`,
  `presets`, `schema`) must never import `jax`, `jaxlib`, `scipy`, `grain`, `tensorflow`, `torch`, `torchcodec`,
  `justdata.acoustic.host`, or `justdata.acoustic.device`. `AudioPreset.backend_versions()` inspects `soundfile`,
  `soxr`, and `av` via `importlib.metadata` without importing C extensions or JAX.
- **Explicit Namespace**: `justdata.audio` has been removed; all acoustic imports go through `justdata.acoustic.*`.
- **Three-Cutpoint Compilation**: `AudioPreset.compile(...)` supports
  `("host_preprocessed", "host_ready", "device_frontend")`, validates
  `target_sample_rate == preprocess.target_sample_rate`, rejects `sliding`/`sliding_windows` in static batched
  pipelines, and keeps pre-STFT mixing (`WavMix`, `ASTMixWaveformsOp`) stochastic before `device_frontend` so automatic
  caching never freezes stochastic mixing.
- **DCASE Split-Safety & Spectrogram Corruption Guardrails**:
  - `compute_feature_stats` enforces `assert_stats_allowed` on DCASE splits (`dev_train_25` allowed; `dev_test`/`eval`
    raise `SplitLeakageError` unless `allow_override=True`).
  - `create_audio_corruption_datasets(..., corruption_domain="waveform")` rejects `cache_dir` and validates any `cache`
    via `justdata.core.cache._corruption_base_cache` (`cutpoint` in `{"auto", "host_preprocessed"}`).
  - `create_audio_corruption_datasets(..., corruption_domain="spectrogram")` is restricted to single-host `mode="eval"`,
    rejects `raw_waveform` frontends, requires exactly one of `cache` (with `cache.cutpoint == "auto"`) or `cache_dir`,
    raises `CacheError("unverified_source_provenance")` for sources without a digest, validates per-example spectrogram
    rank against `corruption_max_input_rank` before materialization, materializes the deterministic eval `DeviceStage`
    once via `justdata.jax.etl.materialize_device_cache` (reusing a matching store first, and raising
    `CacheError("invalid_path")` without creating directories when the cache parent is missing), and wraps the resulting
    `CorruptedSpectrogramSpec` with an empty `DeviceStage(())`. Bundles built over that feature cache carry the raw
    source's lineage (names, splits, descriptors, `pre_filter`), so `compute_feature_stats` still raises
    `SplitLeakageError` on DCASE test splits.

## Side Effects

- Importing `justdata.acoustic` mutates `DATASET_REGISTRY`, `PRESET_REGISTRY`, and `justdata.core.sources` to register
  built-in acoustic datasets, 27 presets, and URI source loaders.
- Executing `make_source_dataset`, `make_target_dataset`, `compute_feature_stats`, or `create_audio_corruption_datasets`
  lazily imports `justdata.jax` and may materialize Arrow caches on disk.

## Verification

- Configs, presets, registry, and model presets:
  `uv run pytest tests/acoustic/test_configs.py tests/acoustic/test_acoustic_presets.py tests/acoustic/test_acoustic_registry.py tests/acoustic/test_model_presets.py`
- DCASE builders, metrics, feature stats, and corruptions:
  `uv run pytest tests/acoustic/test_source_target_builders.py tests/acoustic/test_dcase_metrics.py tests/acoustic/test_feature_stats.py tests/acoustic/test_audio_corruption_datasets.py`
- Cross-modal parity and import firewall: `uv run pytest tests/test_cross_modal_parity.py tests/test_import_firewall.py`
