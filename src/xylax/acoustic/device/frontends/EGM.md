# `xylax.acoustic.device.frontends`

## Overview

Pure-JAX `jit`- and `vmap`-compilable acoustic signal-processing frontends (zero TensorFlow, PyTorch, Librosa, or
SciPy). Computes STFT, Mel filterbanks, log/dB/PCEN compression, Kaldi filterbanks, MFCCs, and AST Kaldi filterbanks
with host-`float64`-precomputed windows/filterbanks/DCT bases and `jax.lax.Precision.HIGHEST` matrix projections.

## Interface

- **Frontend Registry & DeviceOp (`__init__.py`)**:
  - `[__init__.py:DEVICE_FRONTENDS]` mapping all 11 canonical frontend names (`"raw_waveform"`, `"ast_kaldi_fbank"`,
    `"stft_magnitude"`, `"mel_power"`, `"logmel"`, `"efficientat_logmel"`, `"kaldi_fbank"`, `"mfcc"`, `"pcen_mel"`,
    `"whisper_logmel"`, `"beats_fbank"`), `[__init__.py:get_device_frontend]`, and `[__init__.py:AcousticFrontendOp]`
    (`scope="per_sample"`, `is_stochastic=False`, `cutpoint="device_frontend"`).
  - Re-exports `[../compat/efficientat.py:efficientat_logmel]` alongside all frontend callables below.
- **STFT & Raw Waveform (`stft.py`)**: `[stft.py:ensure_waveform_tc]`, `[stft.py:precomputed_window]`,
  `[stft.py:reflect_or_constant_pad]`, `[stft.py:frame_signal]`, `[stft.py:stft_power_spectrogram]`,
  `[stft.py:raw_waveform]`, `[stft.py:stft_magnitude]`; re-exports the canonical
  `[../../configs.py:compute_num_frames]`.
- **Mel Filterbanks (`mel.py`)**: `[mel.py:mel_weight_matrix]`, `[mel.py:apply_mel_filterbank]`,
  `[mel.py:mel_spectrogram]`, `[mel.py:mel_power]`.
- **Log, dB & PCEN Compression (`log.py`, `pcen.py`)**: `[log.py:compress_log]`, `[log.py:pcen_compression]`,
  `[log.py:logmel]`, `[pcen.py:pcen_mel]`.
- **Kaldi, MFCC & AST Filterbanks (`kaldi.py`, `mfcc.py`, `ast.py`)**:
  - `[kaldi.py:kaldi_fbank]`: Forces `filterbank_impl="kaldi_compatible"`, `mel_scale="htk"`, `mel_norm="none"`.
  - `[mfcc.py:mfccs_from_log_mel_spectrograms]`, `[mfcc.py:mfcc]`.
  - `[ast.py:ast_kaldi_fbank]`: Pure-JAX AST subset of `torchaudio.compliance.kaldi.fbank` with `waveform_length`-masked
    DC removal and trailing-frame zero masking.

## Invariants

- BEATs shares Kaldi frame features with AST but uses 16-bit waveform scale, a Povey window and fixed affine
  normalization. Whisper drops the last centered frame before the per-clip dB clamp.

- **Host-`float64` Precomputation & `Precision.HIGHEST`**: STFT windows (`hann`, `hamming`, `povey`, `rectangular`), Mel
  filterbanks (`kaldi_compatible`, `slaney`, `htk`, `torchaudio`, `efficientat_kaldi`), AST Kaldi mel banks, and DCT-II
  bases are computed in host `np.float64`, cast to `np.float32`, and cached via `@lru_cache(maxsize=64)` in the private
  builders `[stft.py:_precomputed_window_np]`, `[mel.py:_mel_weight_matrix_np]`, `[mfcc.py:_dct_ii_basis_np]`, and
  `[mel.py:kaldi_mel_banks]`; their public callers convert the cached array with `jnp.asarray` on each call.
  `kaldi_mel_banks` owns the `efficientat_kaldi` Nyquist handling (it builds `n_fft // 2` bins and zero-pads one
  trailing row). All spectrum-to-mel and mel-to-MFCC projections enforce `jax.lax.Precision.HIGHEST` to preserve golden
  parity on TensorCore/TPU hardware, at exactly three matmul sites: `[mel.py:apply_mel_filterbank]` (also used by
  `mel_spectrogram` and `../compat/efficientat.py:efficientat_logmel`), `[mfcc.py:mfccs_from_log_mel_spectrograms]`, and
  `[ast.py:ast_kaldi_fbank]`.

- **Static-Shape Framing & Reflection Safety**: `frame_signal` uses `pad_end=False` via `jax.vmap` over
  `jax.lax.dynamic_slice_in_dim`; `reflect_or_constant_pad` falls back to constant zero padding when `T <= pad`;
  `mel_spectrogram` requires `onesided=True` and `f_max <= sample_rate / 2`.

- **Masked AST Kaldi Parity**: `ast_kaldi_fbank` requires `n_fft == next_pow2(win_length)`, selects channel 0
  (`ensure_waveform_tc(audio)[:, 0]`, always emitting `C=1`), computes waveform DC removal strictly over
  `[0, waveform_length)`, applies per-frame DC removal and `0.97` preemphasis, floors mel energies at `_KALDI_EPSILON`,
  zero-masks frames `>= valid_frames` to `0.0` instead of leaking `log(eps)`, and never applies `frontend.norm`. It
  takes the registry-wide `apply_norm` keyword: `apply_norm=True` with `norm.kind != "none"` raises `ValueError` (via
  `[../../configs.py:_reject_ast_frontend_norm]`, also run by `AcousticFrontendOp.__post_init__` when
  `apply_norm=True`), while `apply_norm=False` ignores `norm`. AST fbanks are normalized downstream by `../compat/`'s
  `ASTNormalizeFbankOp` with `train_augment["ast"]` `mean`/`std`.

- **Recurrent PCEN via `jax.lax.scan`**: `pcen_compression` computes the IIR smoother along time axis 0 via
  `jax.lax.scan` so compilation time stays `O(1)` regardless of clip duration.

- **Multi-View Support**: `AcousticFrontendOp` dispatches cleanly over both single-view `[B, T]`/`[B, T, C]` and
  multi-view `[B, V, T]`/`[B, V, T, C]` batches via single or nested `jax.vmap` (treating rank-3 inputs as multi-view
  `[B, V, T]` only when `has_view_axis=True`, and otherwise as single-view `[B, T, C]`), emitting canonical
  `[B, (V,) T_frames, F, C]` features (or `[B, (V,) T, C]` for `raw_waveform`, and `C=1` for `ast_kaldi_fbank`). The
  private `[stft.py:_vmap_waveform_frontend]` owns this dispatch (including per-clip `[B]` or per-view `[B, V]`
  `waveform_length` broadcasting) and is shared with `../compat/`'s `EfficientATLogMelOp` and `ASTKaldiFbankOp`.

## Side Effects

- Module-level `@lru_cache(maxsize=64)` caches store precomputed NumPy windows, Mel filterbanks, AST mel banks, and
  DCT-II bases in host memory.
- All frontend calls are pure JAX tensor computations with no filesystem or network I/O.

## Verification

- STFT, Mel, log-mel, Kaldi, MFCC, PCEN, and AST frontends:
  `uv run pytest tests/acoustic/test_frontend_stft.py tests/acoustic/test_frontend_mel.py tests/acoustic/test_frontend_logmel.py tests/acoustic/test_frontend_kaldi.py tests/acoustic/test_frontend_mfcc_pcen.py tests/acoustic/test_ast_frontend.py tests/acoustic/test_static_shapes.py`
- Reference slots from Whisper and BEATs: `uv run pytest -o addopts= tests/acoustic/test_encoder_inputs.py`
