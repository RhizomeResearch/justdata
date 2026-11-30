"""Pure-NumPy clipping and dynamic range compression corruptions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from justdata.acoustic.host.corruptions.registry import (
    _EPS,
    SeedLike,
    _severity_value,
    register_audio_corruption,
)

CLIPPING_THRESHOLD: dict[int, float] = {1: 0.95, 2: 0.8, 3: 0.6, 4: 0.4, 5: 0.25}
DRC_THRESHOLD_DB: dict[int, int] = {1: -3, 2: -6, 3: -12, 4: -18, 5: -24}
DRC_RATIO: dict[int, float] = {1: 1.5, 2: 2.0, 3: 4.0, 4: 8.0, 5: 12.0}


@register_audio_corruption("clipping", uses_randomness=False, max_input_rank=None)
def clipping(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed, config
    threshold = np.float32(_severity_value(CLIPPING_THRESHOLD, severity))
    x = np.asarray(audio_or_features, dtype=np.float32)
    return np.ascontiguousarray(np.clip(x, -threshold, threshold), dtype=np.float32)


@register_audio_corruption(
    "dynamic_range_compression", uses_randomness=False, max_input_rank=None
)
def dynamic_range_compression(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed, config
    threshold_db = np.float32(_severity_value(DRC_THRESHOLD_DB, severity))
    ratio = np.float32(_severity_value(DRC_RATIO, severity))
    x = np.asarray(audio_or_features, dtype=np.float32)
    magnitude = np.abs(x)
    level_db = np.float32(20.0) * np.log10(magnitude + np.float32(_EPS))
    over = level_db - threshold_db
    gain_db = np.where(over > 0.0, over / ratio - over, np.float32(0.0))
    gain = np.power(np.float32(10.0), gain_db / np.float32(20.0))
    return np.ascontiguousarray(np.sign(x) * magnitude * gain, dtype=np.float32)


__all__ = [
    "CLIPPING_THRESHOLD",
    "DRC_RATIO",
    "DRC_THRESHOLD_DB",
    "clipping",
    "dynamic_range_compression",
]
