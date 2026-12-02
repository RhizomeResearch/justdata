"""Pure-NumPy clipping and dynamic range compression corruptions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from justdata.acoustic.host._signal import _compress_drc_db
from justdata.acoustic.host.corruptions.registry import (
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
    return _compress_drc_db(
        audio_or_features,
        _severity_value(DRC_THRESHOLD_DB, severity),
        _severity_value(DRC_RATIO, severity),
    )


__all__ = [
    "CLIPPING_THRESHOLD",
    "DRC_RATIO",
    "DRC_THRESHOLD_DB",
    "clipping",
    "dynamic_range_compression",
]
