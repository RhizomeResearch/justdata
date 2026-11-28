"""Pure-NumPy frequency-domain audio filter corruptions (zero SciPy)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from justdata.acoustic.host.corruptions.registry import (
    SeedLike,
    _frequency_bins,
    _rfft_filter,
    _sample_rate,
    _severity_value,
    register_audio_corruption,
)

BANDPASS_HZ_32K: dict[int, tuple[int, int]] = {
    1: (80, 14000),
    2: (120, 10000),
    3: (200, 7000),
    4: (400, 5000),
    5: (800, 3500),
}
LOWPASS_HZ_32K: dict[int, int] = {1: 12000, 2: 9000, 3: 6000, 4: 4000, 5: 2500}
HIGHPASS_HZ_32K: dict[int, int] = {1: 40, 2: 120, 3: 400, 4: 1000, 5: 2500}
EQUALIZATION_TILT_DB_PER_OCTAVE: dict[int, int] = {1: -1, 2: -2, 3: -4, 4: -6, 5: -9}


@register_audio_corruption("low_pass", uses_randomness=False)
def low_pass(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    sample_rate = _sample_rate(config)
    cutoff = float(_severity_value(LOWPASS_HZ_32K, severity))
    freqs = _frequency_bins(audio_or_features, sample_rate)
    response = (freqs <= cutoff).astype(np.float64)
    return _rfft_filter(audio_or_features, response)


@register_audio_corruption("high_pass", uses_randomness=False)
def high_pass(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    sample_rate = _sample_rate(config)
    cutoff = float(_severity_value(HIGHPASS_HZ_32K, severity))
    freqs = _frequency_bins(audio_or_features, sample_rate)
    response = (freqs >= cutoff).astype(np.float64)
    return _rfft_filter(audio_or_features, response)


@register_audio_corruption("band_pass", uses_randomness=False)
def band_pass(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    sample_rate = _sample_rate(config)
    low, high = _severity_value(BANDPASS_HZ_32K, severity)
    freqs = _frequency_bins(audio_or_features, sample_rate)
    response = ((freqs >= float(low)) & (freqs <= float(high))).astype(np.float64)
    return _rfft_filter(audio_or_features, response)


@register_audio_corruption("equalization_tilt", uses_randomness=False)
def equalization_tilt(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    sample_rate = _sample_rate(config)
    ref_hz = 1000.0 if config is None else float(config.get("reference_hz", 1000.0))
    tilt = float(_severity_value(EQUALIZATION_TILT_DB_PER_OCTAVE, severity))
    freqs = _frequency_bins(audio_or_features, sample_rate)
    safe_freqs = np.maximum(freqs, 20.0)
    octaves = np.log2(safe_freqs / ref_hz)
    gain_db = tilt * octaves
    response = np.clip(np.power(10.0, gain_db / 20.0), 0.125, 4.0)
    return _rfft_filter(audio_or_features, response)


__all__ = [
    "BANDPASS_HZ_32K",
    "EQUALIZATION_TILT_DB_PER_OCTAVE",
    "HIGHPASS_HZ_32K",
    "LOWPASS_HZ_32K",
    "band_pass",
    "equalization_tilt",
    "high_pass",
    "low_pass",
]
