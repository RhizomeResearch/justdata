# `justdata.acoustic.device`

## Overview

Pure-JAX acoustic device layer compiling declarative `AudioPreset` specs into fused `DeviceStage` graphs. Owns feature
normalization, model layout permutation and dtype casting, label preparation/smoothing/mixing, and stage orchestration
over frontends (`./frontends/EGM.md`), model-family compat ops (`./compat/EGM.md`), and spectrogram/batch augmentations
(`./augment/EGM.md`).

## Interface

- **Package Re-Exports (`__init__.py`)**: Eagerly re-exports `[pipelines.py:build_acoustic_device_stage]` plus all
  public ops, functions, and types from `labels.py`, `layouts.py`, `normalization.py`, `./frontends/`, `./compat/`, and
  `./augment/`.
- **Device Stage Compiler (`pipelines.py`)**:
  - `[pipelines.py:build_acoustic_device_stage]`: Compiles a duck-typed `AudioPreset` for `mode in {"train", "eval"}`,
    `start_cutpoint in {None, "host_preprocessed", "host_ready", "device_frontend"}`, `mixing_scope`, and `data_shards`
    into a `justdata.jax.stages.DeviceStage`.
- **Feature Normalization (`normalization.py`)**:
  - `[normalization.py:FeatureNormKind]`, `[normalization.py:apply_feature_normalization]`, 7 pure-JAX normalizers
    (`[normalization.py:normalize_none]`, `[normalization.py:normalize_dataset_mean_std]`,
    `[normalization.py:normalize_checkpoint_mean_std]`, `[normalization.py:normalize_per_clip_mean_std]`,
    `[normalization.py:normalize_per_frequency_mean_std]`, `[normalization.py:normalize_kaldi_cmvn]`,
    `[normalization.py:normalize_affine]`), and `[normalization.py:FeatureNormalizationOp]`.
- **Layouts, Padding & Casting (`layouts.py`)**:
  - `[../configs.py:AudioLayout]`, `[../configs.py:OutputKind]`, `[../configs.py:AudioDtype]`,
    `[layouts.py:convert_audio_layout]`, `[layouts.py:unbatched_shape_for_layout]`, `[layouts.py:cast_audio_dtype]`,
    `[layouts.py:pad_or_crop_time]`, `[layouts.py:pad_time_to_multiple]`, `[layouts.py:pad_to_patch_multiple]`, and
    `DeviceOp`s `[layouts.py:ConvertAudioLayoutOp]`, `[layouts.py:CastAudioDtypeOp]`, `[layouts.py:PadOrCropTimeOp]`.
- **Labels & Mixing Preparation (`labels.py`)**:
  - `[labels.py:AudioLabelMode]`, `[../../core/protocols.py:LabelMixMode]`, `[labels.py:label_mode_from_transform]`,
    `[labels.py:num_classes_from_transform]`, `[labels.py:is_sparse_int_labels]`,
    `[labels.py:prepare_labels_for_mixing]`, `[labels.py:broadcast_mix_coefficient]`,
    `[labels.py:blend_prepared_labels]`, `[labels.py:mix_labels]`, `[labels.py:smooth_labels]`,
    `[labels.py:transform_audio_labels]`, and `[labels.py:PrepareAudioLabelsOp]`.
- **Subdirectories**:
  - `./frontends/EGM.md`: 9 pure-JAX STFT/Mel/log-mel/Kaldi/MFCC/PCEN/AST frontends and `AcousticFrontendOp`.
  - `./compat/EGM.md`: AST and EfficientAT/DyMN/PaSST compatibility ops (`ast.py`, `efficientat.py`).
  - `./augment/EGM.md`: Per-sample spectrogram ops, PaSST `Patchout`, and zero-collective scoped batch mixers.

## Invariants

- **Canonical `DeviceStage` Order & `device_frontend` Cutpoint**:
  - **Standard path**: optional pre-STFT `WavMix` (`is_stochastic=True`) -> `EfficientATLogMelOp` or
    `AcousticFrontendOp` (`cutpoint="device_frontend"`, `apply_norm=False`, emitting canonical `features` in
    `[B, (V,) T, F, C]` or `[B, (V,) T, C]`) -> optional `FeatureNormalizationOp` -> per-sample spectrogram
    augmentations -> `ConvertAudioLayoutOp` (remapping to `output_key` and target layout) -> optional `Patchout` ->
    post-frontend batch mixers (`AudioMixup`, `AudioCutMix`, `BatchMixStyle`) -> optional `CastAudioDtypeOp` -> optional
    `PrepareAudioLabelsOp`.
  - **AST path**: optional `ASTMixWaveformsOp` -> `ASTKaldiFbankOp` -> `ASTPadOrCropFbankOp`
    (`cutpoint="device_frontend"`) -> optional `ASTSpecAugmentOp` -> `ASTNormalizeFbankOp` -> optional
    `ASTAddNoiseAndRollOp` -> `ConvertAudioLayoutOp` -> optional `CastAudioDtypeOp` -> optional `PrepareAudioLabelsOp`.
  - Starting from `start_cutpoint="device_frontend"` returns `full_stage.suffix_after("device_frontend")` so cached
    frontend features feed directly into post-frontend normalization, augmentation, layout, and mixing without
    recomputing STFT/mel.
- **Static Batch Rejection of Sliding Views**: `build_acoustic_device_stage` rejects `sliding` / `sliding_windows`
  segmentation and disables training augmentations when multi-crop eval views (`[B, V, ...]`) are active.
- **Label Provenance & Padding Safety**: `PrepareAudioLabelsOp` records sparse integer labels into
  `metadata["hard_label"]` when `keep_hard_label_in_metadata=True`, zeros padded (`padding_mask == False`) dense label
  slots, passes `mode="text"` through untouched, and is skipped if an upstream mixer (`WavMix`, `ASTMixWaveformsOp`,
  `AudioMixup`, `AudioCutMix`) already prepared and mixed labels.
- **Inline Numeric Stats Only**: `FeatureNormalizationOp` accepts inline numeric scalars/tuples and explicitly rejects
  unresolved string path references.

## Side Effects

- Pure JAX device stage construction and execution; no filesystem or network I/O. Importing `justdata.acoustic.device`
  imports `jax` and `jax.numpy` and is therefore imported strictly lazily from `justdata.acoustic` and
  `AudioPreset.compile`.

## Verification

- Stage compiler, normalization, layouts, labels, batching, and static shapes:
  `uv run pytest tests/acoustic/test_pipeline_contracts.py tests/acoustic/test_normalization.py tests/acoustic/test_layouts.py tests/acoustic/test_labels.py tests/acoustic/test_batching.py tests/acoustic/test_static_shapes.py tests/acoustic/test_ast_pipeline.py`
