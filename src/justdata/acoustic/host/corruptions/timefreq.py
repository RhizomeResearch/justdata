"""Pure-NumPy time-stretch, pitch-shift, and packet-dropout gap corruptions."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import numpy as np

from justdata.acoustic.host.corruptions.registry import (
    SeedLike,
    _as_tc,
    _fit_length,
    _resize_time,
    _restore_rank,
    _rng_from_seed,
    _sample_rate,
    _severity_value,
    _split_seed,
    register_audio_corruption,
)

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


@register_audio_corruption("time_stretch", uses_randomness=False)
def time_stretch(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    factor = float(_severity_value(TIME_STRETCH_FACTOR, severity))
    if config is not None and "factor" in config:
        factor = float(config["factor"])
    audio, rank = _as_tc(audio_or_features)
    length = int(audio.shape[0])
    stretched_length = max(int(round(float(length) * factor)), 1)
    stretched = _resize_time(audio, stretched_length)
    return _restore_rank(_fit_length(stretched, length), rank)


@register_audio_corruption("pitch_shift", uses_randomness=False)
def pitch_shift(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    semitones = float(_severity_value(PITCH_SHIFT_SEMITONES, severity))
    if config is not None and "semitones" in config:
        semitones = float(config["semitones"])
    audio, rank = _as_tc(audio_or_features)
    length = int(audio.shape[0])
    factor = 2.0 ** (semitones / 12.0)
    shifted_length = max(int(round(float(length) / factor)), 1)
    shifted = _resize_time(audio, shifted_length)
    return _restore_rank(_fit_length(shifted, length), rank)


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
