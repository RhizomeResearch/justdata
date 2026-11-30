"""Pure-NumPy codec compression and resampling degradation corruptions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from justdata.acoustic.host.corruptions.registry import (
    SeedLike,
    _as_tc,
    _fit_length,
    _resize_time,
    _restore_rank,
    _sample_rate,
    _severity_value,
    register_audio_corruption,
)

CODEC_BITRATE_KBPS: dict[int, int] = {1: 128, 2: 96, 3: 64, 4: 32, 5: 16}
CODEC_MULAW_LEVELS: dict[int, int] = {1: 256, 2: 128, 3: 64, 4: 32, 5: 16}
RESAMPLING_INTERMEDIATE_HZ_32K: dict[int, int] = {
    1: 24000,
    2: 16000,
    3: 12000,
    4: 8000,
    5: 4000,
}


def _quantize_unit(x: np.ndarray, levels: int) -> np.ndarray:
    lv = np.float32(max(int(levels), 2))
    clipped = np.clip(x, np.float32(-1.0), np.float32(1.0))
    return (
        np.rint((clipped + np.float32(1.0)) * np.float32(0.5) * (lv - np.float32(1.0)))
        / (lv - np.float32(1.0))
        * np.float32(2.0)
        - np.float32(1.0)
    ).astype(np.float32, copy=False)


def _mulaw_roundtrip(x: np.ndarray, levels: int) -> np.ndarray:
    mu = np.float32(max(int(levels) - 1, 1))
    log_mu = np.log1p(mu)
    encoded = np.sign(x) * np.log1p(mu * np.abs(x)) / log_mu
    encoded = _quantize_unit(encoded, levels)
    return (np.sign(encoded) * np.expm1(np.abs(encoded) * log_mu) / mu).astype(
        np.float32, copy=False
    )


@register_audio_corruption(
    "codec_compression", uses_randomness=False, max_input_rank=None
)
def codec_compression(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    levels = int(_severity_value(CODEC_MULAW_LEVELS, severity))
    if config is not None and "levels" in config:
        levels = int(config["levels"])
    x = np.asarray(audio_or_features, dtype=np.float32)
    clipped = np.clip(x, np.float32(-1.0), np.float32(1.0))
    return np.ascontiguousarray(
        np.clip(_mulaw_roundtrip(clipped, levels), np.float32(-1.0), np.float32(1.0)),
        dtype=np.float32,
    )


@register_audio_corruption("resampling_degradation", uses_randomness=False)
def resampling_degradation(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    sample_rate = _sample_rate(config)
    intermediate_hz = int(_severity_value(RESAMPLING_INTERMEDIATE_HZ_32K, severity))
    if config is not None and "intermediate_sample_rate" in config:
        intermediate_hz = int(config["intermediate_sample_rate"])

    audio, rank = _as_tc(audio_or_features)
    length = int(audio.shape[0])
    intermediate_length = max(
        int(round(float(length) * float(intermediate_hz) / sample_rate)),
        1,
    )
    degraded = _resize_time(audio, intermediate_length)
    restored = _fit_length(_resize_time(degraded, length), length)
    return _restore_rank(restored, rank)


__all__ = [
    "CODEC_BITRATE_KBPS",
    "CODEC_MULAW_LEVELS",
    "RESAMPLING_INTERMEDIATE_HZ_32K",
    "codec_compression",
    "resampling_degradation",
]
