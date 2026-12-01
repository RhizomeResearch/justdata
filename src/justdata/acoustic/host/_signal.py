"""Pure-NumPy shared DSP helpers for host acoustic transforms and corruptions."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

_EPS: float = 1e-8

SeedLike = (
    int
    | np.integer[Any]
    | Sequence[int]
    | np.ndarray
    | np.random.SeedSequence
    | np.random.Generator
)


def _resolve_rng(
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    *,
    required_for: str,
) -> np.random.Generator:
    """Resolve an explicit NumPy ``Generator`` or deterministic ``PCG64`` seed."""
    if rng is not None:
        return rng
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, np.random.SeedSequence):
        return np.random.Generator(np.random.PCG64(seed))
    if seed is not None:
        if isinstance(seed, (bool, np.bool_)):
            raise TypeError("seed must be an integer, integer sequence, or Generator.")
        if isinstance(seed, (int, np.integer)):
            return np.random.Generator(np.random.PCG64(int(seed)))
        arr = np.asarray(seed)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise TypeError("seed array must have an integer dtype.")
        entropy = [int(v) & 0xFFFFFFFF for v in arr.reshape(-1).tolist()]
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
    # A fixed fallback seed would silently repeat the same draw on every call.
    raise ValueError(f"{required_for} is stochastic and requires rng or seed.")


def _as_tc(
    audio: Any,
    *,
    dtype: Any = np.float32,
    error_message: str = "Audio input must have shape [T] or [T, C].",
) -> tuple[np.ndarray, int]:
    """Normalize a rank-1 ``[T]`` or rank-2 ``[T, C]`` waveform to ``[T, C]`` plus original rank."""
    arr = np.asarray(audio) if dtype is None else np.asarray(audio, dtype=dtype)
    if arr.ndim == 1:
        return arr[:, np.newaxis], 1
    if arr.ndim == 2:
        return arr, 2
    raise ValueError(error_message)


def _restore_rank(
    audio: np.ndarray,
    rank: int,
    *,
    dtype: Any = np.float32,
    squeeze_mono: bool = False,
) -> np.ndarray:
    """Restore ``[T, C]`` (or ``[V, T, C]``) back to original rank with optional mono squeezing."""
    out = (
        audio[..., 0]
        if (rank == 1 or (squeeze_mono and audio.shape[-1] == 1))
        else audio
    )
    return (
        np.ascontiguousarray(out)
        if dtype is None
        else np.ascontiguousarray(out, dtype=dtype)
    )


def _quantize_unit(x: np.ndarray, levels: int) -> np.ndarray:
    """Uniformly quantize ``[-1, 1]`` float32 samples into ``levels`` discrete steps."""
    lv = np.float32(max(int(levels), 2))
    steps = lv - np.float32(1.0)
    clipped = np.clip(x, np.float32(-1.0), np.float32(1.0))
    return (
        np.rint((clipped + np.float32(1.0)) * np.float32(0.5) * steps)
        / steps
        * np.float32(2.0)
        - np.float32(1.0)
    ).astype(np.float32, copy=False)


def _mulaw_roundtrip(audio: np.ndarray, levels: int = 256) -> np.ndarray:
    """Apply mu-law companding, uniform quantization to ``levels``, and expansion."""
    mu = np.float32(max(int(levels) - 1, 1))
    log_mu = np.log1p(mu)
    encoded = np.sign(audio) * np.log1p(mu * np.abs(audio)) / log_mu
    encoded = _quantize_unit(encoded, levels)
    return (np.sign(encoded) * np.expm1(np.abs(encoded) * log_mu) / mu).astype(
        np.float32, copy=False
    )


def _compress_drc_db(
    audio: np.ndarray,
    threshold_db: float | np.floating,
    ratio: float | np.floating,
    *,
    eps: float = _EPS,
) -> np.ndarray:
    """Apply memoryless dB dynamic range compression above ``threshold_db``."""
    x = np.asarray(audio, dtype=np.float32)
    thr = np.float32(threshold_db)
    rat = np.float32(ratio)
    magnitude = np.abs(x)
    level_db = np.float32(20.0) * np.log10(magnitude + np.float32(eps))
    over = level_db - thr
    gain_db = np.where(over > 0.0, over / rat - over, np.float32(0.0))
    gain = np.power(np.float32(10.0), gain_db / np.float32(20.0))
    return np.ascontiguousarray(np.sign(x) * magnitude * gain, dtype=np.float32)


def _colored_noise_from_rng(
    shape: Sequence[int],
    gen: np.random.Generator,
    kind: str,
) -> np.ndarray:
    """Generate unit-RMS white, pink, or brown float32 noise from ``gen``."""
    resolved_shape = tuple(int(dim) for dim in shape)
    noise = gen.standard_normal(size=resolved_shape, dtype=np.float32)
    if kind == "white":
        return _normalize_noise(noise)

    audio, rank = _as_tc(
        noise,
        dtype=None,
        error_message="Colored noise shape must be [T] or [T, C].",
    )
    if kind == "brown":
        brown = np.cumsum(audio.astype(np.float64), axis=0).astype(np.float32)
        return _restore_rank(_normalize_noise(brown), rank)
    if kind != "pink":
        raise ValueError("noise kind must be one of 'white', 'pink', or 'brown'")
    return _restore_rank(_pink_noise(audio), rank)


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
    "SeedLike",
    "_EPS",
    "_add_at_snr",
    "_as_tc",
    "_colored_noise_from_rng",
    "_compress_drc_db",
    "_convolve_channels",
    "_fit_length",
    "_mulaw_roundtrip",
    "_normalize_noise",
    "_pink_noise",
    "_quantize_unit",
    "_resize_time",
    "_resolve_rng",
    "_restore_rank",
]
