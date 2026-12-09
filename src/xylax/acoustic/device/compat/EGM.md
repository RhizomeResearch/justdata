# `xylax.acoustic.device.compat`

## Overview

Pure-JAX model-family acoustic compatibility primitives and `DeviceOp`s for recipes whose exact preprocessing or
pre-STFT mixing differs from the generic frontend path. Contains strictly `__init__.py`, `ast.py` (Audio Spectrogram
Transformer), and `efficientat.py` (EfficientAT / DyMN / PaSST); model families that follow standard `logmel` pipelines
(such as CED and PANNs) use `../frontends/EGM.md` directly.

## Interface

- **Package Re-Exports (`__init__.py`)**: Re-exports all symbols from `ast.py` and `efficientat.py`.
- **AST Recipe Ops (`ast.py`)**:
  - Explicit partner batch keys `[ast.py:AST_MIX_WAVEFORM]`, `[ast.py:AST_MIX_LABEL]`, `[ast.py:AST_MIX_LAMBDA]`
    (defined once in the JAX-free `../../schema.py` and imported through its `xylax.acoustic.presets` re-export).
  - Functional primitives `[ast.py:ast_waveform_buffer_length]` (re-exported from `../../host/segment.py`),
    `[ast.py:ast_kaldi_fbank]` (re-exported from `../frontends/ast.py`), `[ast.py:ast_pad_or_crop_fbank]`,
    `[ast.py:ast_normalize_fbank]`, `[ast.py:ast_frequency_mask]`, `[ast.py:ast_time_mask]`, `[ast.py:ast_specaugment]`,
    `[ast.py:ast_add_noise_and_roll]`, `[ast.py:ast_mix_waveforms]`.
  - `DeviceOp`s `[ast.py:ASTMixWaveformsOp]` (`scope="per_batch"`, `is_stochastic=True`), `[ast.py:ASTKaldiFbankOp]`
    (treating rank-3 inputs as multi-view `[B, V, T]` only when `has_view_axis=True`), `[ast.py:ASTPadOrCropFbankOp]`
    (`cutpoint="device_frontend"`), `[ast.py:ASTSpecAugmentOp]`, `[ast.py:ASTNormalizeFbankOp]`,
    `[ast.py:ASTAddNoiseAndRollOp]`.
- **EfficientAT / DyMN / PaSST Frontend (`efficientat.py`)**:
  - `[efficientat.py:efficientat_logmel]`: Computes `0.97`-preemphasized STFT (`frame_length=n_fft`, honoring
    `config.stft.center`), mel projection via `mel_weight_matrix(config)` at `jax.lax.Precision.HIGHEST` (honoring
    `config.mel.filterbank_impl`, which EfficientAT/PaSST presets set to `"efficientat_kaldi"` for shared mel-space
    Kaldi triangles and otherwise defaults to `"kaldi_compatible"`), log compression, and optional feature
    normalization.
  - `[efficientat.py:EfficientATLogMelOp]`: Deterministic `per_sample` `DeviceOp` tagged with
    `cutpoint="device_frontend"` supporting single-view `[B, T]`/`[B, T, C]` and multi-view `[B, V, T]`/`[B, V, T, C]`
    inputs (treating rank-3 inputs as multi-view `[B, V, T]` only when `has_view_axis=True`).

## Invariants

- **Minimal Compatibility Surface**: Only AST and EfficientAT/DyMN/PaSST live under `xylax.acoustic.device.compat` (no
  separate `ced.py`, `panns.py`, or `passt.py` modules).
- **Exact AST Stage Semantics**:
  - `ast_mix_waveforms` subtracts valid-span means over `[0, len_a)` / `[0, len_b)` before mixing (via the private
    `[ast.py:_masked_zero_mean]`), aligns partner samples to the primary clip's valid span `len_a`, subtracts the
    post-mix valid-span mean, and keeps tail samples `>= len_a` strictly `0.0`. Without `waveform_length` /
    `partner_length`, `len_a` defaults to the buffer length and `len_b` to the partner's own length capped at the
    buffer; `ASTMixWaveformsOp`'s explicit `AST_MIX_WAVEFORM` partner path passes no partner length, so that partner is
    centered over its whole (capped) buffer.
  - `ASTMixWaveformsOp` executes before `ASTKaldiFbankOp` with `is_stochastic=True` (blocking automatic
    `device_frontend` caching when active), supports both explicit partner keys and zero-collective scoped batch mixing
    (`apply_scoped_batch_mix`, `sample_valid_partner_indices`, `sample_beta`), and leaves `padding_mask == False` slots
    untouched. The explicit `AST_MIX_WAVEFORM` partner path runs before the `mixup_prob` check and outside
    `apply_scoped_batch_mix`: it mixes every `padding_mask == True` row with its precomputed partner (blending
    `AST_MIX_LABEL` when present), using `AST_MIX_LAMBDA` when present and otherwise `[B]` lambdas from
    `sample_beta(alpha)` on the op key, and ignores `mixup_prob` (including `0.0`), `mixing_scope`, and `data_shards`.
    AST presets compile the op only when augmentation applies (train mode or `augment_eval`) without a view axis, with
    `mixup_prob > 0`, and with a non-text label mode.
  - Private helper reuse: `ast_frequency_mask` / `ast_time_mask` apply spans via `../augment/spectrogram.py`'s
    `_apply_span_mask_1d`, `ASTSpecAugmentOp` / `ASTAddNoiseAndRollOp` skip padded rows via its
    `_apply_per_sample_masked`, and `ASTKaldiFbankOp` uses `../frontends/stft.py`'s `_vmap_waveform_frontend` view
    dispatch.
  - `ast_normalize_fbank` computes `(fbank - mean) / (std * 2.0)` without epsilon, matching the upstream AST contract.
    `ASTKaldiFbankOp.__post_init__` rejects any `frontend.norm.kind != "none"` with a `ValueError` (via
    `../../configs.py`'s `_reject_ast_frontend_norm`), since AST fbanks are normalized only by `ASTNormalizeFbankOp`
    with `train_augment['ast']` `mean` / `std`.
  - `ASTPadOrCropFbankOp` marks the `device_frontend` cutpoint after Kaldi fbank extraction and before
    `ASTSpecAugmentOp`, `ASTNormalizeFbankOp`, and `ASTAddNoiseAndRollOp`.
- **EfficientAT / PaSST Golden Parity**: `efficientat_logmel` applies waveform preemphasis `x[1:] - 0.97 * x[:-1]`
  before STFT with `frame_length=n_fft` and projects through `mel_weight_matrix(config)` at `Precision.HIGHEST` (using
  `config.stft.center` and `config.mel.filterbank_impl`, which EfficientAT/PaSST presets configure as `center=True` and
  `filterbank_impl="efficientat_kaldi"`), keeping `apply_norm=False` on `EfficientATLogMelOp` when compiled into
  `DeviceStage` so `device_frontend` caches stay pre-normalization.

## Side Effects

- Pure JAX computations; no filesystem or network I/O (relies on the `@lru_cache` tables in
  `xylax.acoustic.device.frontends`).

## Verification

- AST and model-family contracts:
  `uv run pytest tests/acoustic/test_ast_frontend.py tests/acoustic/test_ast_pipeline.py tests/acoustic/test_model_presets.py tests/acoustic/test_golden_fixture_policy.py`
- `ASTMixWaveformsOp` zero-collective HLO (shard-local and explicit-partner paths, with the other batch mixers):
  `uv run pytest tests/acoustic/test_batch_mixup.py::test_per_device_batch_mixers_have_zero_collectives_and_keep_padded_rows`
- Opt-in external golden frontend parity (requires the `golden` extra):
  `uv run pytest -m golden tests/acoustic/test_golden_ast_frontend.py tests/acoustic/test_golden_efficientat_frontend.py tests/acoustic/test_golden_passt_frontend.py`
