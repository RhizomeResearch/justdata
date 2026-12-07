"""Pure-NumPy time-stretch, pitch-shift, and packet-dropout gap corruptions.

``time_stretch`` and ``pitch_shift`` follow ``librosa.effects.time_stretch`` and
``librosa.effects.pitch_shift`` (phase vocoder over a centered, zero-padded 2048/512
periodic-Hann STFT; ``soxr`` HQ resampling for the pitch shift), so tempo and pitch
change independently and results stay comparable with the literature.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import numpy as np

from justdata.acoustic.host.corruptions.registry import (
    SeedLike,
    _as_tc,
    _fit_length,
    _restore_rank,
    _rng_from_seed,
    _sample_rate,
    _severity_value,
    _split_seed,
    register_audio_corruption,
)
from justdata.acoustic.host.resampling import _import_soxr

TIME_STRETCH_FACTOR: dict[int, float] = {1: 1.02, 2: 1.05, 3: 1.10, 4: 1.20, 5: 1.35}
PITCH_SHIFT_SEMITONES: dict[int, float] = {1: 0.5, 2: 1.0, 3: 2.0, 4: 3.0, 5: 4.0}
PACKET_DROPOUT_PROBABILITY: dict[int, float] = {
    1: 0.01,
    2: 0.025,
    3: 0.05,
    4: 0.10,
    5: 0.20,
}
PACKET_DROPOUT_GAP_MS: dict[int, int] = {1: 5, 2: 10, 3: 20, 4: 30, 5: 50}

# librosa.effects defaults: 2048-sample frames at 4x overlap, whatever the sample rate.
_STFT_N_FFT = 2048
_STFT_HOP = 512
_WINDOW = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(_STFT_N_FFT) / _STFT_N_FFT)


def _stft(signal: np.ndarray) -> np.ndarray:
    """Centered, zero-padded ``[F, frames]`` STFT of a 1-D float64 signal."""
    pad = _STFT_N_FFT // 2
    padded = np.pad(signal, (pad, pad), mode="constant")
    num_frames = 1 + (padded.shape[0] - _STFT_N_FFT) // _STFT_HOP
    starts = _STFT_HOP * np.arange(num_frames)
    frames = padded[starts[:, np.newaxis] + np.arange(_STFT_N_FFT)] * _WINDOW
    return np.fft.rfft(frames, axis=1).T


def _istft(spectrum: np.ndarray, length: int) -> np.ndarray:
    """Window-normalized overlap-add inverse of ``_stft``, fitted to ``length`` samples."""
    pad = _STFT_N_FFT // 2
    num_frames = min(spectrum.shape[1], int(math.ceil((length + 2 * pad) / _STFT_HOP)))
    frames = np.fft.irfft(spectrum[:, :num_frames].T, n=_STFT_N_FFT, axis=1)
    total = _STFT_N_FFT + _STFT_HOP * max(num_frames - 1, 0)
    signal = np.zeros(total, dtype=np.float64)
    window_power = np.zeros(total, dtype=np.float64)
    positions = (
        _STFT_HOP * np.arange(num_frames)[:, np.newaxis] + np.arange(_STFT_N_FFT)
    ).ravel()
    np.add.at(signal, positions, (frames * _WINDOW).ravel())
    np.add.at(window_power, positions, np.tile(_WINDOW**2, num_frames))
    covered = window_power > np.finfo(np.float32).tiny
    signal[covered] /= window_power[covered]
    out = signal[pad : pad + length]
    return np.pad(out, (0, length - out.shape[0]), mode="constant")


def _phase_vocoder(spectrum: np.ndarray, rate: float) -> np.ndarray:
    """Resample STFT frames at ``rate`` (> 1 speeds up) while keeping bin phases coherent.

    Matches ``librosa.phase_vocoder`` 1.0: each output frame advances the phase by the
    measured inter-frame phase difference, and magnitudes interpolate linearly between
    neighbouring frames (extrapolating past the last one).
    """
    num_frames = spectrum.shape[1]
    steps = np.arange(0.0, num_frames, rate, dtype=np.float64)
    first = np.floor(steps).astype(np.intp)
    second = np.minimum(first + 1, num_frames - 1)
    angle = np.angle(spectrum)
    phase = np.empty((spectrum.shape[0], steps.shape[0]), dtype=np.float64)
    phase[:, 0] = angle[:, first[0]]
    phase[:, 1:] = (angle[:, second] - angle[:, first])[:, :-1]
    np.cumsum(phase, axis=1, out=phase)
    magnitude = np.abs(spectrum)
    if num_frames == 1:
        interpolated = np.repeat(magnitude, steps.shape[0], axis=1)
    else:
        left = np.minimum(first, num_frames - 2)
        alpha = steps - left
        interpolated = (1.0 - alpha) * magnitude[:, left] + alpha * magnitude[
            :, left + 1
        ]
    return interpolated * np.exp(1j * phase)


def _stretch_channels(audio: np.ndarray, rate: float) -> np.ndarray:
    """Phase-vocoder non-empty ``[T, C]`` audio to ``round(T / rate)`` samples, same pitch."""
    target = max(int(round(audio.shape[0] / rate)), 1)
    channels = [
        _istft(_phase_vocoder(_stft(audio[:, c].astype(np.float64)), rate), target)
        for c in range(audio.shape[1])
    ]
    return np.stack(channels, axis=1)


def _positive(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number; got {value!r}.")
    return value


@register_audio_corruption("time_stretch", uses_randomness=False)
def time_stretch(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Slow the content down by ``factor`` at unchanged pitch, cropped to the input length."""
    del seed
    factor = float(_severity_value(TIME_STRETCH_FACTOR, severity))
    if config is not None and "factor" in config:
        factor = float(config["factor"])
    _positive(factor, "time_stretch factor")
    audio, rank = _as_tc(audio_or_features)
    length = int(audio.shape[0])
    if length == 0:
        return _restore_rank(audio, rank)
    stretched = _stretch_channels(audio, 1.0 / factor)
    return _restore_rank(_fit_length(stretched, length), rank)


@register_audio_corruption("pitch_shift", uses_randomness=False)
def pitch_shift(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Raise the pitch by ``semitones`` at unchanged tempo and length."""
    del seed
    semitones = float(_severity_value(PITCH_SHIFT_SEMITONES, severity))
    if config is not None and "semitones" in config:
        semitones = float(config["semitones"])
    if not math.isfinite(semitones):
        raise ValueError(f"pitch_shift semitones must be finite; got {semitones!r}.")
    sample_rate = _positive(_sample_rate(config), "pitch_shift sample_rate")
    audio, rank = _as_tc(audio_or_features)
    length = int(audio.shape[0])
    if length == 0:
        return _restore_rank(audio, rank)
    # Stretch by the pitch ratio, then resample back to the input length.
    rate = 2.0 ** (-semitones / 12.0)
    stretched = _stretch_channels(audio, rate)
    resampled = _import_soxr().resample(
        stretched, sample_rate / rate, sample_rate, quality="HQ"
    )
    expected = int(math.ceil(stretched.shape[0] * rate))
    shifted = _fit_length(_fit_length(resampled, expected), length)
    return _restore_rank(shifted, rank)


@register_audio_corruption("packet_dropout_gaps", uses_randomness=True)
def packet_dropout_gaps(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    sample_rate = _sample_rate(config)
    probability = float(_severity_value(PACKET_DROPOUT_PROBABILITY, severity))
    gap_ms = float(_severity_value(PACKET_DROPOUT_GAP_MS, severity))
    if config is not None:
        if "probability" in config:
            probability = float(config["probability"])
        if "gap_ms" in config:
            gap_ms = float(config["gap_ms"])

    dropout_seed, fallback_seed = _split_seed(seed, 2)
    audio, rank = _as_tc(audio_or_features)
    length = int(audio.shape[0])
    if length == 0:
        return _restore_rank(audio, rank)

    gap_length = max(int(round(sample_rate * gap_ms / 1000.0)), 1)
    num_segments = max(int(math.ceil(float(length) / float(gap_length))), 1)
    random_values = _rng_from_seed(dropout_seed).random(num_segments)
    dropped = random_values < probability
    if not np.any(dropped):
        fallback_idx = int(_rng_from_seed(fallback_seed).integers(0, num_segments))
        dropped[fallback_idx] = True

    mask = np.repeat(dropped, gap_length)[:length]
    corrupted = np.where(mask[:, np.newaxis], np.float32(0.0), audio)
    return _restore_rank(corrupted, rank)


__all__ = [
    "PACKET_DROPOUT_GAP_MS",
    "PACKET_DROPOUT_PROBABILITY",
    "PITCH_SHIFT_SEMITONES",
    "TIME_STRETCH_FACTOR",
    "packet_dropout_gaps",
    "pitch_shift",
    "time_stretch",
]
