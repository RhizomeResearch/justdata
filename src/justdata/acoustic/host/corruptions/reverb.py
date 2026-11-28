"""Pure-NumPy synthetic and explicit room impulse response reverberation corruption."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from justdata.acoustic.host.corruptions.registry import (
    _EPS,
    SeedLike,
    _convolve_waveform,
    _rng_from_seed,
    _sample_rate,
    _severity_value,
    _split_seed,
    register_audio_corruption,
)

REVERB_RT60_SECONDS: dict[int, float] = {1: 0.15, 2: 0.3, 3: 0.5, 4: 0.8, 5: 1.2}


@register_audio_corruption("reverb_rir", uses_randomness=True)
def reverb_rir(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    rir = None if config is None else config.get("rir")
    if rir is not None:
        ir = np.asarray(rir, dtype=np.float32).reshape(-1)
        if ir.size == 0:
            ir = np.ones((1,), dtype=np.float32)
    else:
        sample_rate = _sample_rate(config)
        rt60 = float(_severity_value(REVERB_RT60_SECONDS, severity))
        max_ir_samples = (
            4096 if config is None else int(config.get("max_ir_samples", 4096))
        )
        target_length = int(round(rt60 * sample_rate))
        length = min(max(target_length, 2), max_ir_samples)
        (noise_seed,) = _split_seed(seed, 1)
        times = np.arange(length, dtype=np.float64) / sample_rate
        decay = np.power(10.0, -3.0 * times / rt60).astype(np.float32)
        tail = (
            _rng_from_seed(noise_seed)
            .normal(0.0, 0.05, size=length - 1)
            .astype(np.float32)
        )
        ir = np.concatenate([np.ones((1,), dtype=np.float32), tail * decay[1:]], axis=0)

    energy = float(np.sqrt(np.sum(np.square(ir, dtype=np.float64))))
    ir = (ir / np.float32(max(energy, _EPS))).astype(np.float32, copy=False)
    return _convolve_waveform(audio_or_features, ir, compensate_delay=True)


__all__ = [
    "REVERB_RT60_SECONDS",
    "reverb_rir",
]
