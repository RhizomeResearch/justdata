# `xylax.acoustic`

## Overview

Acoustic modality package providing the canonical acoustic sample schema, JAX-free declarative `AudioPreset`
specifications, dataset and preset registrations (34 built-in model-family and generic presets), DCASE 2025 Task 1
source/target builders and metrics, split-guarded feature statistics, waveform/spectrogram corruption bundles, and a
strict host/device split (`./host/EGM.md` and `./device/EGM.md`).

## Interface

- **Package Entry (`__init__.py`)**: Eagerly imports JAX-free `configs`, `datasets`, `evals`, `presets`, `schema`, and
  `xylax.core.filters` (registering acoustic datasets, URI loaders, and presets). Lazily loads `corruptions`,
  `dcase2025`, `device`, `host`, `stats`, and their public callables/classes via PEP 562 `__getattr__`.
- **Canonical Schema (`schema.py`)**: `[schema.py:AudioSample]` TypedDict (`waveform`, `sample_rate`, optional
  `waveform_length`, `label`, `features`, `duration`, `metadata`) plus 21 key constants (`AUDIO`, `WAVEFORM`,
  `WAVEFORM_LENGTH`, `SAMPLE_RATE`, `ORIGINAL_SAMPLE_RATE`, `LABEL`, `FEATURES`, `DURATION`, `METADATA`, `PATH`,
  `FILENAME`, `DATASET`, `SPLIT`, `EXAMPLE_ID`, `CLIP_ID`, `SOURCE_ID`, `START_TIME`, `END_TIME`, `AST_MIX_WAVEFORM`,
  `AST_MIX_LABEL`, `AST_MIX_LAMBDA`).
- **Declarative Configs & `AudioPreset` (`configs.py`)**:
  - `[configs.py:AudioPreset]` (`PipelineSpec` subclass) compiling host preprocessing/augmentation/segmentation and lazy
    device stages with `supported_cutpoints=("host_preprocessed", "host_ready", "device_frontend")`. Full plans prepend
    `xylax.core.specs.SelectInputKeys` over the canonical audio input keys (plus AST mix keys for `ast_kaldi_fbank`) and
    require one of `waveform`, `audio`, or `path`. Tag lists become fixed-width before host batching. The nested recipe
    mappings are immutable, picklable and reusable between `.replace()` calls. Overriding just `input_duration` also
    changes `segment.clip_duration`.
  - Core config dataclasses `[configs.py:AudioPreprocessConfig]`, `[configs.py:SegmentStrategyConfig]`,
    `[configs.py:STFTConfig]`, `[configs.py:MelConfig]`, `[configs.py:LogCompressionConfig]`,
    `[configs.py:FeatureNormConfig]`, `[configs.py:FrontendConfig]`, `[configs.py:LabelTransformConfig]`. Hash-only
    fixed-value fields (`AudioPreprocessConfig.cache_after_resample`, which must stay `True`;
    `LabelTransformConfig.num_frames` / `frame_hop_seconds` / `hop_length` / `sample_rate`, which must stay `None`; and
    `AudioPreset.eval_views`, which must stay empty) raise `ValueError` when set otherwise so they cannot silently
    change `preset_hash()`; `AudioPreprocessConfig.dtype` / `waveform_range` likewise accept only `"float32"` /
    `"[-1,1]"`. Unimplemented features raise `ValueError` instead of being ignored: `SegmentStrategyConfig.drop_short` /
    `min_duration` must stay falsy / `None` (dataset-level filtering is not implemented) and
    `RIRConvolutionConfig.rir_dataset` must stay `None` (pass an explicit `rir` array). `FrontendConfig.validate`
    rejects `name="ast_kaldi_fbank"` with `norm.kind != "none"`, since AST fbanks are normalized only by the device
    `ASTNormalizeFbankOp` with `mean` / `std` from `train_augment["ast"]` over `metadata["ast"]`. `MelConfig.validate`
    pins each `filterbank_impl` to its `mel_scale` / `mel_norm` (`slaney` requires `slaney`/`slaney`; `htk` requires
    `htk` and is the only filterbank that reads `mel_norm`; `kaldi_compatible`, `torchaudio`, and `efficientat_kaldi`
    require `htk`/`none`) and raises `ValueError` for any other combination.
  - Augmentation config dataclasses `[configs.py:RandomGainConfig]`, `[configs.py:RandomTimeShiftConfig]`,
    `[configs.py:AdditiveNoiseConfig]`, `[configs.py:RandomClippingConfig]`,
    `[configs.py:DynamicRangeCompressionConfig]`, `[configs.py:RIRConvolutionConfig]`,
    `[configs.py:SpeedPerturbConfig]`, `[configs.py:CodecSimulationConfig]`, `[configs.py:AudioMixupConfig]`,
    `[configs.py:AudioCutMixSpecConfig]`, `[configs.py:AudioWavMixConfig]`, `[configs.py:AudioBatchMixStyleConfig]`.
  - Shape & key helpers `[configs.py:compute_num_frames]`, `[configs.py:unbatched_shape_for_layout]`,
    `[configs.py:frontend_output_kind]`, `[configs.py:default_output_key]`, `[configs.py:expected_audio_static_shape]`.
  - Shared private helpers: `[configs.py:_extract_device_aug_specs]` returns `(spectrogram_specs, batch_specs)` for both
    `device.pipelines.build_acoustic_device_stage` and `AudioPreset._build_schemas` (which takes Patchout specs from
    it). `[configs.py:_normalize_aug_specs]` maps `None` / `False` to no spec, a string to `{"name": s}`, a mapping with
    `"name"` to one spec, a name-keyed mapping to one spec per key (skipping `None` / `False`, `True` meaning defaults,
    merging a mapping value, and also a dataclass value unless `expand_dataclasses=False` (used by
    `host/waveform_augment.py:normalize_waveform_augment_specs`, whose consumers expand the nested `"config"` through
    `_config_data`), storing any other value under `"config"`), and a sequence to the concatenation, raising `TypeError`
    otherwise; `[configs.py:_unwrap_spec_kwargs]` expands a nested `"config"` dataclass or mapping and overlays the
    non-`None` top-level keys. `[configs.py:_frontend_time_frequency]` computes the `(time, frequency)` extent for both
    `AudioPreset._build_schemas` and `expected_audio_static_shape`, counting `max(num_samples - 1, 0)` samples with
    `win_length=n_fft` for `efficientat_logmel` (pre-emphasis consumes one sample).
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
  `AUDIO_SELF_SUPERVISED`), 5 `DatasetInfo` registrations (`urbansound8k`, `esc50`, `speech_commands`, `audioset`,
  `dcase2025_task1`, whose `builder` names `from_dcase2025`), the lazy `from_dcase2025` export, and a call to
  `xylax.sources.uris.register_builtin_uri_loaders()` for the shared `hf:` / `tfds:` catalog loaders. No acoustic URI
  prefix is registered: DCASE is a release the user downloads, so `load("dcase2025_task1", ...)` fails in
  `xylax.core.sources.get_source_loader` with a `ValueError` naming the builder. The removed `hf_audio:` and
  `local_audio:` prefixes fail in `xylax.core.sources.get_source_loader` with replacement guidance.
- **Model-Family Frontends & Presets (`presets.py`)**:
  - 5 frontend config builders (`[presets.py:ast_frontend]`, `[presets.py:ced_frontend]`,
    `[presets.py:efficientat_frontend]`, `[presets.py:panns_frontend]`, `[presets.py:passt_frontend]`), metadata
    constants (`AST_REFERENCE_COMMIT`, `AST_RECIPE_CONFIGS`, `DCASE_CLASSES`, `PATCH_GRID`, `PATCHOUT`), AST mix keys
    re-exported from `schema.py` (`AST_MIX_LABEL`, `AST_MIX_LAMBDA`, `AST_MIX_WAVEFORM`), and 20 preset factory
    functions (`ast_*`, `ced_*`, `dcase2025_task1_*`, `dymn_*`, `efficientat_*`, `panns_cnn14_*`, `passt_*`) re-exported
    from `xylax.acoustic`.
  - Registers 34 built-in `AudioPreset`s in `PRESET_REGISTRY` spanning generic 16k/32k, AudioSet, DCASE 2025 Task 1
    native 44k, EfficientAT/DyMN, PaSST, CED, PANNs CNN14, AST, full-duration environmental and keyword datasets, BEATs,
    and Whisper recipes. For model boundaries see `docs/presets.md`.
- **DCASE 2025 Builders, Metrics & Stats (`dcase2025.py`, `evals.py`, `stats.py`)**:
  - `[dcase2025.py:make_source_dataset]` (defaults `split="dev_train_25"`, `allow_stats=True`) and
    `[dcase2025.py:make_target_dataset]` (defaults `split="dev_test"`, `allow_stats=False`), plus re-exported host DCASE
    helpers. Both take `source` first: the dataset directory (with an optional keyword `manifest`), loaded as
    `from_dcase2025(source, split=split, manifest=manifest)`, or a `RecordSource` loaded as given.
    `[dcase2025.py:_resolve_dcase_source]` requires a given source's descriptor tree to report exactly `split`
    (`xylax.core.protocols.descriptor_splits`), since the split guard checks that name, and rejects `manifest` with it
    (`ValueError`; other types raise `TypeError`). The check and `load` share one `memoize_source_provenance` scope.
    Neither takes a `mode`: with `loader_options=None` they build `LoaderOptions` in `mode="train"` only for the source
    builder on `dev_train_25` and in `mode="eval"` otherwise.
  - Pure-NumPy metrics `[evals.py:macro_classwise_accuracy]`, `[evals.py:per_device_accuracy]`,
    `[evals.py:per_scene_accuracy]`, `[evals.py:confusion_matrix]`.
  - Split-guarded `[stats.py:compute_feature_stats]` delegating lazily to `xylax.jax.stats.compute_feature_stats`.
- **Acoustic Corruption Suites (`corruptions.py`)**: `[corruptions.py:CorruptedAudioSpec]`,
  `[corruptions.py:CorruptedSpectrogramSpec]`, and `[corruptions.py:create_audio_corruption_datasets]` supporting both
  `corruption_domain="waveform"` and cached single-host `eval`-only `corruption_domain="spectrogram"`, plus re-exported
  host corruption registry functions. Both concrete wrappers override `compile_with_artifacts` to compile
  `base_spec.compile_with_artifacts(..., artifacts=artifacts)` and forward
  `resolved_artifacts=base_plan.resolved_artifacts` (with `compile` delegating to `compile_with_artifacts`).
  `CorruptedAudioSpec.validate` rejects `corruption_domain="spectrogram"`, and
  `CorruptedAudioSpec.compile_with_artifacts` skips injecting its corruption when `start_cutpoint` is `host_ready` or
  `device_frontend`. `CorruptedSpectrogramSpec.compile_with_artifacts` accepts only `mode="eval"` and a `None` /
  `"host_ready"` start cutpoint, declares `supported_cutpoints=("host_ready",)`, and emits a `HostStage` with an empty
  `preprocess` (no leading `SelectInputKeys`): it runs over the spectrogram base cache, whose full eval plan already
  applied the input-key selector. Its `augment` holds the corruption transform only when `start_cutpoint` is `None`; at
  `"host_ready"` the `HostStage` is fully empty, because a host-ready tail plan runs over records that already passed
  through the host stage (mirroring the `CorruptedAudioSpec` skip).
- **Subdirectories**:
  - `./host/EGM.md`: JAX-free CPU decoding, `soxr` resampling, preprocessing, segmentation, metadata encoding, waveform
    augmentations, corruptions, and record sources.
  - `./device/EGM.md`: Pure-JAX frontends, AST/EfficientAT compat ops, spectrogram/Patchout/batch augmentations,
    normalization, layouts, labels, and `DeviceStage` compiler.

## Invariants

- **Zero-JAX Eager Import Firewall**: Importing `xylax.acoustic` (including `configs`, `datasets`, `evals`, `presets`,
  `schema`) must never import `jax`, `jaxlib`, `scipy`, `grain`, `tensorflow`, `torch`, `torchcodec`,
  `xylax.acoustic.host`, or `xylax.acoustic.device`. `AudioPreset.backend_versions()` inspects `soundfile`, `soxr`, and
  `av` via `importlib.metadata` without importing C extensions or JAX.
- **Explicit Namespace**: All acoustic imports go through `xylax.acoustic.*`.
- **Three-Cutpoint Compilation**: `AudioPreset.compile(...)` supports
  `("host_preprocessed", "host_ready", "device_frontend")`, rejects `sliding`/`sliding_windows` in static batched
  pipelines, and keeps pre-STFT mixing (`WavMix`, `ASTMixWaveformsOp`) stochastic before `device_frontend` so automatic
  caching never freezes stochastic mixing. `AudioPreset.validate()` enforces
  `target_sample_rate == preprocess.target_sample_rate` at construction.
- **DCASE Split-Safety & Spectrogram Corruption Guardrails**:
  - `compute_feature_stats` enforces `assert_stats_allowed` on DCASE splits (`dev_train_25` allowed; `dev_test`/`eval`
    raise `SplitLeakageError` unless `allow_override=True`).
  - `create_audio_corruption_datasets(..., corruption_domain="waveform")` rejects `cache_dir` and validates any `cache`
    via `xylax.core.cache._corruption_base_cache` (`cutpoint` in `{"auto", "host_preprocessed"}`).
  - `create_audio_corruption_datasets(..., corruption_domain="spectrogram")` is restricted to single-host `mode="eval"`,
    for an `AudioPreset` rejects `raw_waveform` frontends and corrupts
    `spec.output_key or default_output_key(spec.frontend)` (for any other `PipelineSpec`, the fixed key `"features"`
    with no frontend check), requires exactly one of `cache` (with `cache.cutpoint == "auto"`) or `cache_dir` (mapped to
    a `<cache_dir>/spectrogram_base` policy with a 32 GiB / 1,000,000-example quota; `cache_dir` must already exist,
    since nothing creates it), raises `ValueError` when the base eval plan is stochastic, raises
    `CacheError("unverified_source_provenance")` for sources without a digest, requires the eval `device_schema` to
    define that key with a per-example rank within `corruption_max_input_rank` before materialization, materializes the
    deterministic eval `DeviceStage` once via `xylax.jax.etl.materialize_device_cache` (reusing a matching store first,
    and raising `CacheError("invalid_path")` without creating directories when the cache parent is missing), and wraps
    the resulting `CorruptedSpectrogramSpec` with an empty `DeviceStage(())`. Bundles built over that feature cache
    carry the raw source's lineage (names, splits, descriptors, `pre_filter`), so `compute_feature_stats` still raises
    `SplitLeakageError` on DCASE test splits.
  - `[corruptions.py:_require_spectrogram_input_rank]` (run by `create_audio_corruption_datasets` before materialization
    and by `CorruptedSpectrogramSpec.compile`) raises `ValueError` naming the feature key and the schema's field names
    when the compiled eval `device_schema` has no `ArraySpec` for that key; otherwise it compares the per-example rank
    (field rank minus the batch axis) with each operator's `corruption_max_input_rank`, raising `ValueError` naming the
    operator `name@version`, its maximum rank, the key, the example rank, and the batch shape.

## Side Effects

- Importing `xylax.acoustic` mutates `DATASET_REGISTRY`, `PRESET_REGISTRY`, and `xylax.core.sources` to register
  built-in acoustic datasets, 34 presets, and the shared `hf:` / `tfds:` URI source loaders.
- Executing `make_source_dataset`, `make_target_dataset`, `compute_feature_stats`, or `create_audio_corruption_datasets`
  lazily imports `xylax.jax` and may materialize Arrow caches on disk.

## Verification

- Configs, presets, registry, and model presets:
  `uv run pytest tests/acoustic/test_configs.py tests/acoustic/test_acoustic_presets.py tests/acoustic/test_acoustic_registry.py tests/acoustic/test_model_presets.py`
- DCASE builders, metrics, feature stats, and corruptions:
  `uv run pytest tests/acoustic/test_source_target_builders.py tests/acoustic/test_dcase_metrics.py tests/acoustic/test_feature_stats.py tests/acoustic/test_audio_corruption_datasets.py`
- Cross-modal parity and import firewall: `uv run pytest tests/test_cross_modal_parity.py tests/test_import_firewall.py`
