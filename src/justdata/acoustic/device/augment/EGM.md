# `justdata.acoustic.device.augment`

## Overview

Pure-JAX, `jit`-compilable acoustic device augmentations covering per-sample spectrogram transforms (SpecAugment,
masking, time roll, mel-bin shift, erasing, random EQ), static-shape PaSST Patchout, and mesh-agnostic zero-collective
batch mixers (WavMix, AudioMixup, AudioCutMix, BatchMixStyle).

## Interface

- **Package Re-Exports (`__init__.py`)**: Re-exports all spectrogram, Patchout, and batch augmentation classes, aliases,
  types, and functional wrappers.
- **Per-Sample Spectrogram Augmentations (`spectrogram.py`)**:
  - Layout and fill types `[spectrogram.py:SpectrogramLayout]` (`"tf"`, `"ft"`, `"tfc"`, `"cft"`),
    `[spectrogram.py:BatchSpectrogramLayout]`, `[spectrogram.py:FillValue]` (`"zero"`, `"mean"`, `"min"`).
  - Functional primitives `[spectrogram.py:frequency_mask]`, `[spectrogram.py:time_mask]`,
    `[spectrogram.py:spec_augment]`, `[spectrogram.py:spectrogram_time_roll]`, `[spectrogram.py:mel_bin_shift]`,
    `[spectrogram.py:time_frequency_erasing]`, `[spectrogram.py:random_eq]`.
  - Per-sample `DeviceOp`s `[spectrogram.py:SpecAugment]` (`[spectrogram.py:SpecAugmentOp]`),
    `[spectrogram.py:FrequencyMaskOp]`, `[spectrogram.py:TimeMaskOp]`, `[spectrogram.py:SpectrogramTimeRollOp]`,
    `[spectrogram.py:MelBinShiftOp]`, `[spectrogram.py:TimeFrequencyErasingOp]`, `[spectrogram.py:RandomEQOp]`.
- **PaSST Patchout (`patchout.py`)**:
  - Functional primitives `[patchout.py:structured_patchout_frequency]`, `[patchout.py:structured_patchout_time]`,
    `[patchout.py:unstructured_patchout]`, `[patchout.py:passt_patchout]`.
  - Per-sample `DeviceOp` `[patchout.py:Patchout]` (alias `[patchout.py:PatchoutOp]`).
- **Scoped Batch Mixers (`batch.py`)**:
  - Types `[batch.py:CutMixAxes]` (`"time"`, `"frequency"`, `"time_frequency"`) and `[batch.py:MixStyleMode]`
    (`"global"`, `"frequency"`, `"channel"`).
  - Batch `DeviceOp`s `[batch.py:WavMix]` (`[batch.py:WavMixOp]`), `[batch.py:AudioMixup]` (`[batch.py:AudioMixupOp]`),
    `[batch.py:AudioCutMix]` (`[batch.py:AudioCutMixOp]`, `[batch.py:AudioCutMixSpecOp]`), `[batch.py:BatchMixStyle]`
    (`[batch.py:BatchMixStyleOp]`).
  - Functional wrappers `[batch.py:audio_wavmix]` (`[batch.py:wavmix]`), `[batch.py:audio_mixup]` (`[batch.py:mixup]`),
    `[batch.py:audio_cutmix_spec]` (`[batch.py:cutmix_spec]`), `[batch.py:audio_batch_mixstyle]`
    (`[batch.py:batch_mixstyle]`, `[batch.py:mixstyle]`, `[batch.py:frequency_mixstyle]`).

## Invariants

- **Zero Cross-Device Collectives on Sharded Batches**: All batch mixers (`WavMix`, `AudioMixup`, `AudioCutMix`,
  `BatchMixStyle`) route through `justdata.jax.mixing` (`apply_scoped_batch_mix`, `sample_valid_partner_indices`, and
  fixed-step Marsaglia-Tsang `sample_beta`) so `mixing_scope="per_device"` executes across `[D, B_local]` shards with
  zero GSPMD collectives.
- **Padding-Mask Isolation**:
  - Per-sample spectrogram ops leave `padding_mask == False` rows unmodified; `Patchout` keeps the leading indices of
    padded rows instead of a random subset and emits sentinel `-1` dropped indices for them when `debug=True`.
  - Batch mixers select partners exclusively from `padding_mask == True` rows via `sample_valid_partner_indices` and
    zero sparse padded label slots.
- **Pre-STFT WavMix & Length Semantics**: `WavMix` executes before frontend extraction with `is_stochastic=True`
  (blocking automatic `device_frontend` caching) and updates `waveform_length = jnp.maximum(len_a, len_b)` when applied.
- **Event-Frame & Area-Exact CutMix**: `AudioCutMix` blends `event_frames` labels frame-by-frame when `axes="time"`
  (requiring label time dimension to match spectrogram time bins) and blends clip-level labels by exact unreplaced area
  ratio `1 - (time_width * freq_width) / (T * F)` otherwise.
- **Static-Shape Patchout**: `Patchout` drops fixed counts `(structured_frequency, structured_time, unstructured)` via
  `jnp.argsort` + `jnp.take` so output shapes are statically known at XLA trace time.

## Side Effects

- Pure JAX tensor operations with no host I/O or global state mutation.

## Verification

- Spectrogram & Patchout augmentations:
  `uv run pytest tests/acoustic/test_spectrogram_augmentations.py tests/acoustic/test_patchout.py tests/acoustic/test_augment_specs.py`
- Scoped batch mixers (WavMix, Mixup, CutMixSpec, BatchMixStyle):
  `uv run pytest tests/acoustic/test_wavmix.py tests/acoustic/test_batch_mixup.py tests/acoustic/test_batch_cutmix_spec.py tests/acoustic/test_batch_mixstyle.py`
