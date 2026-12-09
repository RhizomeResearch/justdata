"""Pure-JAX AST Kaldi filterbank frontend with masked DC removal and valid_frames masking."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from xylax.acoustic.configs import _reject_ast_frontend_norm
from xylax.acoustic.device.frontends.mel import kaldi_mel_banks
from xylax.acoustic.device.frontends.stft import (
    ensure_waveform_tc,
    frame_signal,
    precomputed_window,
)
from xylax.acoustic.device.normalization import apply_feature_normalization
from xylax.core.specs import get_config_field as _get_field

_KALDI_EPSILON: float = 1.1920928955078125e-7


def _next_power_of_two(value: int) -> int:
    return 1 if value == 0 else 2 ** (value - 1).bit_length()


def _kaldi_frame_features(waveform: jax.Array, config: Any) -> jax.Array:
    stft = _get_field(config, "stft", None)
    mel = _get_field(config, "mel", None)
    if stft is None:
        raise ValueError("ast_kaldi_fbank frontend requires config.stft")
    if mel is None:
        raise ValueError("ast_kaldi_fbank frontend requires config.mel")

    sample_rate = int(_get_field(stft, "sample_rate"))
    n_fft = int(_get_field(stft, "n_fft"))
    win_length = int(_get_field(stft, "win_length"))
    hop_length = int(_get_field(stft, "hop_length"))
    n_mels = int(_get_field(mel, "n_mels"))
    f_min = float(_get_field(mel, "f_min", 20.0))
    f_max_raw = _get_field(mel, "f_max", None)
    # Kaldi reads f_max <= 0 as an offset below Nyquist; only a positive value
    # can place filters past the last FFT bin.
    if f_max_raw is not None and float(f_max_raw) > sample_rate / 2:
        raise ValueError(
            f"f_max must not exceed Nyquist frequency: f_max={float(f_max_raw)} > "
            f"sample_rate / 2 = {sample_rate / 2}"
        )

    padded_window_size = _next_power_of_two(win_length)
    if n_fft != padded_window_size:
        raise ValueError(
            "AST fbank expects n_fft to be the next power of two win_length"
        )

    frames = frame_signal(waveform, win_length, hop_length)
    frames = jnp.asarray(frames, dtype=jnp.float32)
    frames = frames - jnp.mean(frames, axis=1, keepdims=True)

    previous = jnp.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - jnp.float32(0.97) * previous

    window = precomputed_window(stft, frame_length=win_length)
    frames = frames * window[None, :]

    complex_spec = jnp.fft.rfft(frames, n=n_fft, axis=1)
    spectrum = jnp.square(complex_spec.real) + jnp.square(complex_spec.imag)

    weights = jnp.asarray(
        kaldi_mel_banks(
            num_mel_bins=n_mels,
            padded_window_size=n_fft,
            sample_rate=sample_rate,
            low_freq=f_min,
            high_freq=0.0 if f_max_raw is None else float(f_max_raw),
        )
    )
    mel_energies = jnp.matmul(spectrum, weights, precision=jax.lax.Precision.HIGHEST)
    return jnp.log(jnp.maximum(mel_energies, jnp.float32(_KALDI_EPSILON)))


def beats_fbank(audio: jax.Array, config: Any, *, apply_norm: bool = True) -> jax.Array:
    """Microsoft BEATs preprocessing: Kaldi fbank on signed-16-bit-scale audio."""
    waveform = ensure_waveform_tc(audio)[:, 0] * jnp.float32(32768)
    features = _kaldi_frame_features(waveform, config)[:, :, None]
    return (
        apply_feature_normalization(features, _get_field(config, "norm"))
        if apply_norm
        else features
    )


def ast_kaldi_fbank(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
    waveform_length: jax.Array | int | None = None,
) -> jax.Array:
    """Pure-JAX AST subset of ``torchaudio.compliance.kaldi.fbank``.

    Supports static waveform buffers with optional ``waveform_length``:
    - Computes waveform-level DC removal strictly over ``[0, waveform_length)``.
    - Zero-masks fbank frames at ``frame_idx >= valid_frames`` to ``0.0`` (matching
      AST's ``ZeroPad2d`` semantics instead of leaking ``log(eps)``).
    - Enforces ``jax.lax.Precision.HIGHEST`` on spectrum-by-mel matmul.
    - Rejects ``apply_norm`` with a configured ``norm``: AST normalizes after pad/crop.
    """
    if apply_norm:
        _reject_ast_frontend_norm(config)
    stft = _get_field(config, "stft")
    if stft is None:
        raise ValueError("ast_kaldi_fbank frontend requires config.stft")
    win_length = int(_get_field(stft, "win_length"))
    hop_length = int(_get_field(stft, "hop_length"))
    waveform = ensure_waveform_tc(audio)[:, 0]
    buffer_length = waveform.shape[0]

    if waveform_length is None:
        wf_len = jnp.int32(buffer_length)
        waveform = waveform - jnp.mean(waveform)
    else:
        wf_len = jnp.clip(
            jnp.asarray(waveform_length, dtype=jnp.int32),
            jnp.int32(0),
            jnp.int32(buffer_length),
        )
        sample_idx = jnp.arange(buffer_length, dtype=jnp.int32)
        sample_mask = sample_idx < wf_len
        valid_count = jnp.maximum(wf_len, jnp.int32(1)).astype(jnp.float32)
        mean = jnp.sum(jnp.where(sample_mask, waveform, jnp.float32(0.0))) / valid_count
        waveform = jnp.where(sample_mask, waveform - mean, jnp.float32(0.0))

    mel_energies = _kaldi_frame_features(waveform, config)

    valid_frames = jnp.where(
        wf_len >= jnp.int32(win_length),
        (wf_len - jnp.int32(win_length)) // jnp.int32(hop_length) + jnp.int32(1),
        jnp.int32(0),
    )
    frame_idx = jnp.arange(mel_energies.shape[0], dtype=jnp.int32)
    mel_energies = jnp.where(
        (frame_idx < valid_frames)[:, None],
        mel_energies,
        jnp.float32(0.0),
    )
    return mel_energies[:, :, None]


__all__ = [
    "ast_kaldi_fbank",
    "beats_fbank",
]
