"""Pure-NumPy shared DSP helpers for host acoustic transforms and corruptions."""

from __future__ import annotations

import math

import numpy as np

_EPS: float = 1e-8


def _fit_length(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Trim or right-zero-pad a ``[T, C]`` (or ``[T]``) float32 array to ``target_length``."""
    target = max(int(target_length), 1)
    arr = np.asarray(audio, dtype=np.float32)
    trimmed = arr[:target]
    pad = max(target - int(trimmed.shape[0]), 0)
    if pad == 0:
        return np.ascontiguousarray(trimmed, dtype=np.float32)
    if trimmed.ndim == 1:
        padded = np.pad(trimmed, (0, pad), mode="constant")
    elif trimmed.ndim == 2:
        padded = np.pad(trimmed, ((0, pad), (0, 0)), mode="constant")
    else:
        raise ValueError(
            f"_fit_length expects rank 1 or 2 audio; got shape {tuple(trimmed.shape)}."
        )
    return np.ascontiguousarray(padded, dtype=np.float32)


def _convolve_channels(
    audio: np.ndarray,
    ir: np.ndarray,
    compensate_delay: bool,
) -> np.ndarray:
    """Convolve each channel of ``[T, C]`` audio with 1-D ``ir`` using FFT."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"_convolve_channels expects rank-2 [T, C] audio; got shape {tuple(arr.shape)}."
        )
    time, channels = int(arr.shape[0]), int(arr.shape[1])
    if time == 0:
        return np.zeros((0, channels), dtype=np.float32)

    kernel = np.asarray(ir, dtype=np.float64).reshape(-1)
    if kernel.size == 0:
        kernel = np.ones((1,), dtype=np.float64)
    kernel_length = int(kernel.shape[0])
    start = (
        int(np.argmax(np.abs(kernel))) if compensate_delay else (kernel_length - 1) // 2
    )

    if kernel_length == 1:
        full = arr.astype(np.float64, copy=False) * kernel[0]
        return _fit_length(full[start:].astype(np.float32, copy=False), time)

    n_full = time + kernel_length - 1
    n_fft = 1 << (n_full - 1).bit_length()
    spec_audio = np.fft.rfft(arr.astype(np.float64, copy=False), n=n_fft, axis=0)
    spec_ir = np.fft.rfft(kernel, n=n_fft)
    full = np.fft.irfft(spec_audio * spec_ir[:, np.newaxis], n=n_fft, axis=0)[:n_full]
    return _fit_length(full[start:].astype(np.float32, copy=False), time)


def _normalize_noise(noise: np.ndarray) -> np.ndarray:
    """Center and unit-RMS normalize an arbitrary-rank float32 noise array."""
    arr = np.asarray(noise, dtype=np.float32)
    if arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    centered = arr.astype(np.float64, copy=False)
    centered = centered - np.mean(centered)
    rms = float(np.sqrt(np.mean(centered * centered)))
    denom = max(rms, _EPS)
    if denom == 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    return np.ascontiguousarray((centered / denom).astype(np.float32))


def _add_at_snr(
    audio_or_features: np.ndarray,
    noise: np.ndarray,
    snr_db: float | np.floating,
) -> np.ndarray:
    """Mix ``noise`` into ``audio_or_features`` at a target SNR in dB."""
    x = np.asarray(audio_or_features, dtype=np.float32)
    n = np.asarray(noise, dtype=np.float32)
    if x.size == 0:
        return np.ascontiguousarray(x, dtype=np.float32)
    signal_power = float(np.mean(np.square(x, dtype=np.float64)))
    noise_power = float(np.mean(np.square(n, dtype=np.float64)))
    target_ratio = 10.0 ** (float(snr_db) / 10.0)
    denom = noise_power * target_ratio
    scale = 0.0 if denom == 0.0 else math.sqrt(signal_power / denom)
    return np.ascontiguousarray(x + n * np.float32(scale), dtype=np.float32)


def _pink_noise(audio: np.ndarray) -> np.ndarray:
    """Shape white noise in ``[T, C]`` layout into unit-RMS ``1/sqrt(f)`` pink noise."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"_pink_noise expects rank-2 [T, C] noise; got shape {tuple(arr.shape)}."
        )
    time = int(arr.shape[0])
    if time == 0:
        return np.zeros_like(arr, dtype=np.float32)
    spectrum = np.fft.rfft(arr.astype(np.float64, copy=False), n=time, axis=0)
    num_bins = int(spectrum.shape[0])
    freqs = np.arange(num_bins, dtype=np.float64)
    weights = np.zeros(num_bins, dtype=np.float64)
    if num_bins > 1:
        weights[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spectrum * weights[:, np.newaxis], n=time, axis=0)
    return _normalize_noise(pink.astype(np.float32, copy=False))


def _resize_time(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Antialiased linear 1-D resampling along axis 0 for ``[T, C]`` waveforms."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"_resize_time expects rank-2 [T, C] audio; got shape {tuple(arr.shape)}."
        )
    target = max(int(target_length), 1)
    time, channels = int(arr.shape[0]), int(arr.shape[1])
    if time == target:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if time == 0:
        return np.zeros((target, channels), dtype=np.float32)
    if time == 1:
        return np.ascontiguousarray(np.repeat(arr, target, axis=0), dtype=np.float32)

    scale = float(time) / float(target)
    centers = (np.arange(target, dtype=np.float64) + 0.5) * scale - 0.5

    if scale <= 1.0:
        clamped = np.clip(centers, 0.0, float(time - 1))
        lo = np.floor(clamped).astype(np.int64)
        hi = np.minimum(lo + 1, time - 1)
        frac = (clamped - lo).astype(np.float64)[:, np.newaxis]
        out = arr[lo] * (1.0 - frac) + arr[hi] * frac
        return np.ascontiguousarray(out, dtype=np.float32)

    # Downsampling with an antialiased triangle filter (matching tf.image.resize bilinear+antialias).
    radius = scale
    inv_scale = 1.0 / scale
    half_width = int(math.ceil(radius))
    offsets = np.arange(-half_width, half_width + 1, dtype=np.int64)
    center_idx = np.floor(centers).astype(np.int64)
    sample_idx = center_idx[:, np.newaxis] + offsets[np.newaxis, :]
    valid = (sample_idx >= 0) & (sample_idx < time)
    clipped_idx = np.clip(sample_idx, 0, time - 1)

    distances = np.abs(
        (sample_idx.astype(np.float64) - centers[:, np.newaxis]) * inv_scale
    )
    weights = np.maximum(0.0, 1.0 - distances) * valid
    weight_sum = np.sum(weights, axis=1, keepdims=True)
    safe_sum = np.where(weight_sum > 0.0, weight_sum, 1.0)
    weights = weights / safe_sum

    gathered = arr[clipped_idx]  # [target, K, C]
    out = np.einsum("tk,tkc->tc", weights, gathered.astype(np.float64, copy=False))
    return np.ascontiguousarray(out, dtype=np.float32)


__all__ = [
    "_EPS",
    "_add_at_snr",
    "_convolve_channels",
    "_fit_length",
    "_normalize_noise",
    "_pink_noise",
    "_resize_time",
]
