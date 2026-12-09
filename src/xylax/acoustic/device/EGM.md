# `xylax.acoustic.device`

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
    into a `xylax.jax.stages.DeviceStage`.
- **Feature Normalization (`normalization.py`)**:
  - `[../configs.py:FeatureNormKind]` (re-exported), `[normalization.py:apply_feature_normalization]`, 7 pure-JAX
    normalizers (`[normalization.py:normalize_none]`, `[normalization.py:normalize_dataset_mean_std]`,
    `[normalization.py:normalize_checkpoint_mean_std]`, `[normalization.py:normalize_per_clip_mean_std]`,
    `[normalization.py:normalize_per_frequency_mean_std]`, `[normalization.py:normalize_kaldi_cmvn]`,
    `[normalization.py:normalize_affine]`), and `[normalization.py:FeatureNormalizationOp]`.
- **Layouts, Padding & Casting (`layouts.py`)**:
  - Re-exported `[../configs.py:AudioLayout]`, `[../configs.py:OutputKind]`, `[../configs.py:AudioDtype]`,
    `[../configs.py:unbatched_shape_for_layout]`, plus `[layouts.py:convert_audio_layout]`,
    `[layouts.py:cast_audio_dtype]`, `[layouts.py:pad_or_crop_time]`, `[layouts.py:pad_time_to_multiple]`,
    `[layouts.py:pad_to_patch_multiple]`, and `DeviceOp`s `[layouts.py:ConvertAudioLayoutOp]`,
    `[layouts.py:CastAudioDtypeOp]`, `[layouts.py:PadOrCropTimeOp]`.
- **Labels & Mixing Preparation (`labels.py`)**:
  - Re-exported `[../configs.py:LabelTransformMode]` (as `AudioLabelMode`), `[../../core/protocols.py:LabelMixMode]`,
    `[../../jax/mixing.py:is_sparse_int_labels]`, `[../../jax/mixing.py:broadcast_mix_coefficient]`,
    `[../../jax/mixing.py:blend_prepared_labels]`, and `[../../jax/mixing.py:smooth_labels]`, plus
    `[labels.py:label_mode_from_transform]`, `[labels.py:num_classes_from_transform]`,
    `[labels.py:prepare_labels_for_mixing]`, `[labels.py:prepare_batch_labels_for_mixing]`, `[labels.py:mix_labels]`,
    `[labels.py:transform_audio_labels]`, and `[labels.py:PrepareAudioLabelsOp]`.
- **Subdirectories**:
  - `./frontends/EGM.md`: 11 pure-JAX frontends including AST, Whisper and BEATs and `AcousticFrontendOp`.
  - `./compat/EGM.md`: AST and EfficientAT/DyMN/PaSST compatibility ops (`ast.py`, `efficientat.py`).
  - `./augment/EGM.md`: Per-sample spectrogram ops, PaSST `Patchout`, and zero-collective scoped batch mixers.

## Invariants

- PaSST presets return full spectrograms in both modes. Raw-bin Patchout is an explicit augmentation; the reference
  model drops tokens after embedding.

- **Canonical `DeviceStage` Order & `device_frontend` Cutpoint**:

  - **Standard path**: optional pre-STFT `WavMix` (`is_stochastic=True`) -> `EfficientATLogMelOp` or
    `AcousticFrontendOp` (`cutpoint="device_frontend"`, `apply_norm=False`, emitting canonical `features` in
    `[B, (V,) T, F, C]` or `[B, (V,) T, C]`) -> optional `RandomEQOp` -> optional `FeatureNormalizationOp` -> per-sample
    spectrogram augmentations -> `ConvertAudioLayoutOp` (remapping to `output_key` and target layout) -> optional
    `Patchout` -> post-frontend batch mixers (`AudioMixup`, `AudioCutMix`, `BatchMixStyle`) -> optional
    `CastAudioDtypeOp` -> optional `PrepareAudioLabelsOp`.
  - **AST path**: optional `ASTMixWaveformsOp` -> `ASTKaldiFbankOp` -> `ASTPadOrCropFbankOp`
    (`cutpoint="device_frontend"`) -> optional `ASTSpecAugmentOp` -> `ASTNormalizeFbankOp` -> optional
    `ASTAddNoiseAndRollOp` -> `ConvertAudioLayoutOp` -> optional `CastAudioDtypeOp` -> optional `PrepareAudioLabelsOp`.
  - Starting from `start_cutpoint="device_frontend"` returns `full_stage.suffix_after("device_frontend")` so cached
    frontend features feed directly into post-frontend normalization, augmentation, layout, and mixing without
    recomputing STFT/mel.

- **Compile-Time Validation, `augment_eval`, Inert Mixers & Sliding Views**: In both `"train"` and `"eval"` modes,
  `build_acoustic_device_stage` rejects generic spectrogram/batch specs on AST presets, spectrogram/Patchout ops on
  `raw_waveform` presets, and a `layout` other than `"tfc"` or `None` (which infers `"tfc"` from the rank-3 per-sample
  features) or a `feature_key` other than `"features"` on every spectrogram op but `Patchout` (those run on the
  canonical features before `ConvertAudioLayoutOp`). It rejects `random_eq` on frontends without a fixed dB scale
  (anything but `logmel`, `kaldi_fbank`, or `efficientat_logmel` with log kind `log`/`log10`/`db`, or linear
  `stft_magnitude`/`mel_power`) and user-set `domain`/`units_per_db`, which it derives from `frontend.stft.power` and
  the log kind. Unknown spectrogram/batch augmentation names and `AudioCutMix` (unless the label transform mode is
  `"text"`, which skips `cutmix_spec` before that check) / `BatchMixStyle` on `raw_waveform` presets are rejected only
  while building the ops, i.e. when augmentation applies without a view axis. It also rejects sliding segmentation that
  is effective in `mode` (the same rule as `AudioPreset.compile`): `duration_policy="sliding_windows"` always, and a
  `"sliding"` `eval_mode` (eval) or `train_mode` (train) only when `duration_policy` is `None` / `"none"`, because any
  other duration policy overrides the segment mode. It enables training augmentations and label smoothing in `"eval"`
  mode when `preset.augment_eval=True` (disabling both whenever multi-crop eval views `[B, V, ...]` are active, so
  `PrepareAudioLabelsOp` is built with `apply_smoothing=False`), and skips emitting `WavMix` / `AudioMixup` /
  `AudioCutMix` when `prob <= 0.0` or when the label transform mode is `"text"` (and skips `ASTMixWaveformsOp` under
  `"text"`), so inert mixers do not suppress `PrepareAudioLabelsOp` or consume `label_smoothing`; `BatchMixStyle` still
  applies.

- **Multi-Crop View-Axis Detection**: Under multi-crop eval views, `[layouts.py:ConvertAudioLayoutOp]`,
  `[normalization.py:FeatureNormalizationOp]`, and `[compat/ast.py:ASTPadOrCropFbankOp]` detect the leading view axis
  from input rank (sample rank + 2), whereas the frontend ops (`AcousticFrontendOp`, `EfficientATLogMelOp`,
  `ASTKaldiFbankOp`) key on `has_view_axis` or a rank-4 waveform.

- **Label Provenance & Padding Safety**: `PrepareAudioLabelsOp` records sparse integer labels into
  `metadata["hard_label"]` when `keep_hard_label_in_metadata=True`, zeros padded (`padding_mask == False`) label slots
  when converting originally sparse integer labels (`was_sparse=True` and `mode != "index"`), passes `mode="text"`
  through untouched, and is skipped if an active upstream mixer (`WavMix`, `ASTMixWaveformsOp`, `AudioMixup`,
  `AudioCutMix`) already prepared and mixed labels.

- **Inline Numeric Stats Only**: `FeatureNormalizationOp` accepts inline numeric scalars/tuples and explicitly rejects
  unresolved string path references.

## Side Effects

- Pure JAX device stage construction and execution; no filesystem or network I/O. Importing `xylax.acoustic.device`
  imports `jax` and `jax.numpy` and is therefore imported strictly lazily from `xylax.acoustic` and
  `AudioPreset.compile`.

## Verification

- Stage compiler, normalization, layouts, labels, batching, and static shapes:
  `uv run pytest tests/acoustic/test_pipeline_contracts.py tests/acoustic/test_normalization.py tests/acoustic/test_layouts.py tests/acoustic/test_labels.py tests/acoustic/test_batching.py tests/acoustic/test_static_shapes.py tests/acoustic/test_ast_pipeline.py`
- Label smoothing off for multi-crop `augment_eval` views (standard and AST paths):
  `uv run pytest tests/acoustic/test_batch_mixup.py::test_augment_eval_label_smoothing_is_off_for_multi_crop_views`
