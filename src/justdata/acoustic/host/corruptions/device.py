"""Pure-NumPy microphone/device impulse response corruption."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from justdata.acoustic.host.corruptions.registry import (
    SeedLike,
    _convolve_waveform,
    _severity_value,
    register_audio_corruption,
)

DEVICE_IR_SET: dict[int, tuple[float, ...]] = {
    1: (0.02, 0.08, 0.80, 0.08, 0.02),
    2: (0.04, 0.12, 0.68, 0.12, 0.04),
    3: (0.08, 0.16, 0.52, 0.16, 0.08),
    4: (0.12, 0.20, 0.36, 0.20, 0.12),
    5: (0.16, 0.22, 0.24, 0.22, 0.16),
}


@register_audio_corruption("device_ir", uses_randomness=False)
def device_ir(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del seed
    if config is not None and "ir" in config:
        ir = np.asarray(config["ir"], dtype=np.float32).reshape(-1)
    else:
        ir = np.asarray(_severity_value(DEVICE_IR_SET, severity), dtype=np.float32)
    return _convolve_waveform(audio_or_features, ir, compensate_delay=False)


__all__ = [
    "DEVICE_IR_SET",
    "device_ir",
]
