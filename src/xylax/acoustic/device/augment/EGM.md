# `xylax.acoustic.device.augment`

## Overview

Pure-JAX, `jit`-compilable acoustic device augmentations covering per-sample spectrogram transforms (SpecAugment,
masking, time roll, mel-bin shift, erasing, random EQ), static-shape PaSST Patchout, and mesh-agnostic zero-collective
batch mixers (WavMix, AudioMixup, AudioCutMix, BatchMixStyle).

## Interface

- **Package Re-Exports (`__init__.py`)**: Re-exports all spectrogram, Patchout, and batch augmentation classes, aliases,
  types, and functional wrappers.
- **Per-Sample Spectrogram Augmentations (`spectrogram.py`)**:
  - Layout and fill types `[spectrogram.py:SpectrogramLayout]` (`"tf"`, `"ft"`, `"tfc"`, `"cft"`),
    `[spectrogram.py:BatchSpectrogramLayout]`, `[spectrogram.py:FillValue]` (`"zero"`, `"mean"`, `"min"`),
    `[spectrogram.py:EqualizerDomain]` (`"log"`, `"linear"`).
  - Functional primitives `[spectrogram.py:frequency_mask]`, `[spectrogram.py:time_mask]`,
    `[spectrogram.py:spec_augment]`, `[spectrogram.py:spectrogram_time_roll]`, `[spectrogram.py:mel_bin_shift]`,
    `[spectrogram.py:time_frequency_erasing]`, `[spectrogram.py:random_eq]`.
  - Per-sample `DeviceOp`s `[spectrogram.py:SpecAugment]` (`[spectrogram.py:SpecAugmentOp]`),
    `[spectrogram.py:FrequencyMaskOp]`, `[spectrogram.py:TimeMaskOp]`, `[spectrogram.py:SpectrogramTimeRollOp]`,
    `[spectrogram.py:MelBinShiftOp]`, `[spectrogram.py:TimeFrequencyErasingOp]`, `[spectrogram.py:RandomEQOp]`.
  - `[spectrogram.py:random_eq]` gives each band a gain in dB scaled by `units_per_db` (> 0): an additive offset on
    `"log"` features, or a factor `exp(offset)` on `"linear"` ones; overlapping bands stack.
- **PaSST Patchout (`patchout.py`)**:
  - Functional primitives `[patchout.py:structured_patchout_frequency]`, `[patchout.py:structured_patchout_time]`,
    `[patchout.py:unstructured_patchout]`, `[patchout.py:passt_patchout]`.
  - Per-sample `DeviceOp` `[patchout.py:Patchout]` (alias `[patchout.py:PatchoutOp]`).
- **Scoped Batch Mixers (`batch.py`)**:
  - Re-exported types `[../../configs.py:CutMixAxes]` (`"time"`, `"frequency"`, `"time_frequency"`) and
    `[../../configs.py:MixStyleMode]` (`"global"`, `"frequency"`, `"channel"`).
  - Batch `DeviceOp`s `[batch.py:WavMix]` (`[batch.py:WavMixOp]`), `[batch.py:AudioMixup]` (`[batch.py:AudioMixupOp]`),
    `[batch.py:AudioCutMix]` (`[batch.py:AudioCutMixOp]`, `[batch.py:AudioCutMixSpecOp]`), `[batch.py:BatchMixStyle]`
    (`[batch.py:BatchMixStyleOp]`).
  - Functional wrappers `[batch.py:audio_wavmix]` (`[batch.py:wavmix]`), `[batch.py:audio_mixup]` (`[batch.py:mixup]`),
    `[batch.py:audio_cutmix_spec]` (`[batch.py:cutmix_spec]`), `[batch.py:audio_batch_mixstyle]`
    (`[batch.py:batch_mixstyle]`); `audio_wavmix`, `audio_cutmix_spec`, and `audio_batch_mixstyle` type `input_kind` as
    `[../../configs.py:AudioDomain]` (`"waveform"`, `"spectrogram"`) and reject the domain they do not support.
  - Fixed-mode wrappers `[batch.py:mixstyle]` (`mix="global"`) and `[batch.py:frequency_mixstyle]` (`mix="frequency"`)
    take no `labels`, `input_kind`, `mixing_scope`, or `data_shards`, always run with `mixing_scope="global"`, and
    return only the features.

## Invariants

- **Zero Cross-Device Collectives on Sharded Batches**: All batch mixers (`WavMix`, `AudioMixup`, `AudioCutMix`,
  `BatchMixStyle`) route through `xylax.jax.mixing` (`apply_scoped_batch_mix`, `sample_valid_partner_indices`, and
  fixed-step Marsaglia-Tsang `sample_beta`) so `mixing_scope="per_device"` executes across `[D, B_local]` shards with
  zero GSPMD collectives.
- **Padding-Mask Isolation**:
  - Per-sample spectrogram ops leave `padding_mask == False` rows unmodified; `Patchout` keeps the leading indices of
    padded rows instead of a random subset and emits sentinel `-1` dropped indices for them when `debug=True`.
  - Batch mixers select partners exclusively from `padding_mask == True` rows via `sample_valid_partner_indices` and
    prepare labels through `[../labels.py:prepare_batch_labels_for_mixing]` (`prepare_labels_for_mixing` followed by
    `xylax.jax.mixing.mask_prepared_labels`), which zeroes padded rows when labels were sparse class indices and keeps
    their raw values when preparation left shape and dtype unchanged.
- **Sampling Mechanics**:
  - Batch mixers return the batch untouched when `prob <= 0.0`; otherwise each `apply_scoped_batch_mix` shard draws one
    uniform scalar against `prob` that decides whether the whole shard mixes (no per-sample gate). Label mixers still
    emit prepared dense `float32` targets when the shard does not mix.
  - `WavMix`, `AudioMixup`, and `AudioCutMix` draw per-row `lam ~ Beta(alpha, alpha)` via `sample_beta` and, with the
    default `keep_max_lambda=True`, fold it to `max(lam, 1 - lam)`, so the dominant sample is the original row.
  - Spectrogram masks draw a width uniformly from the integers in `[0, min(max_width, size)]` (the full axis for a
    `None` width) and a start uniformly from `[0, size - width]`; `"mean"` / `"min"` fills are computed over the whole
    sample.
  - `SpectrogramTimeRollOp` / `MelBinShiftOp` use a fixed `shift` when given, else an integer offset uniform in
    `[-min(limit, size), min(limit, size)]`.
  - `RandomEQOp` multiplies `num_bands` bands, each with width uniform in `[min(min_band_width, W), W]` (`W` the
    frequency size `F`, or `min(max_band_width, F)`) and gain uniform in `[min_db, max_db]` dB applied as
    `10 ** (dB / 20)`; overlapping bands compound.
  - `AudioCutMix` widths are `round(T * (1 - lam))` time bins (`"time"`), the frequency analogue (`"frequency"`), or
    `round(size * sqrt(1 - lam))` on both axes (`"time_frequency"`), each clamped to `[1, size]` with a uniform start;
    the default `keep_max_lambda=True` caps the cut fraction `1 - lam` at 0.5.
  - `BatchMixStyle` standardizes with mean and `sqrt(var + eps)` over `(T, F, C)` (`"global"`), `(T, C)`
    (`"frequency"`), or `(T, F)` (`"channel"`), and returns a shard of `<= 1` rows unchanged.
- **Pre-STFT WavMix & Length Semantics**: `WavMix` executes before frontend extraction with `is_stochastic=True`
  (blocking automatic `device_frontend` caching) and updates `waveform_length = jnp.maximum(len_a, len_b)` when applied.
- **Event-Frame & Area-Exact CutMix**: With `label_mode="event_frames"`, `AudioCutMix` requires `[B, T_frames, C]`
  labels whose `T_frames` matches the spectrogram time bins for every `axes` value (`ValueError` otherwise). When
  `axes="time"` it splices the partner's frame labels inside the cut; otherwise it blends labels (clip-level or
  event-frame) by the exact unreplaced area ratio `1 - (time_width * freq_width) / (T * F)`.
- **Static-Shape Patchout**: `Patchout` drops fixed counts `(structured_frequency, structured_time, unstructured)` via
  `jnp.argsort` + `jnp.take` so output shapes are statically known at XLA trace time.

## Side Effects

- Pure JAX tensor operations with no host I/O or global state mutation.

## Verification

- Spectrogram & Patchout augmentations:
  `uv run pytest tests/acoustic/test_spectrogram_augmentations.py tests/acoustic/test_patchout.py tests/acoustic/test_augment_specs.py`
- Scoped batch mixers (WavMix, Mixup, CutMixSpec, BatchMixStyle):
  `uv run pytest tests/acoustic/test_wavmix.py tests/acoustic/test_batch_mixup.py tests/acoustic/test_batch_cutmix_spec.py tests/acoustic/test_batch_mixstyle.py`
- Zero-collective per-device HLO and padded-row isolation for every acoustic batch mixer (including both
  `ASTMixWaveformsOp` paths) on a 1D and a 2x2 four-device mesh, run in one forced-4-device subprocess by
  `tests/sharding_harness.py`:
  `uv run pytest tests/acoustic/test_batch_mixup.py::test_per_device_batch_mixers_have_zero_collectives_and_keep_padded_rows`
