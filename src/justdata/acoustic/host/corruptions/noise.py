"""Pure-NumPy additive colored and background noise corruptions."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import numpy as np

from justdata.acoustic.host._signal import _add_at_snr, _normalize_noise, _pink_noise
from justdata.acoustic.host.corruptions.registry import (
    SeedLike,
    _as_tc,
    _restore_rank,
    _rng_from_seed,
    _severity_value,
    _split_seed,
    register_audio_corruption,
)

WHITE_NOISE_SNR_DB: dict[int, int] = {1: 30, 2: 20, 3: 10, 4: 5, 5: 0}
PINK_NOISE_SNR_DB: dict[int, int] = {1: 30, 2: 20, 3: 10, 4: 5, 5: 0}
BROWN_NOISE_SNR_DB: dict[int, int] = {1: 30, 2: 20, 3: 10, 4: 5, 5: 0}
BACKGROUND_NOISE_SNR_DB: dict[int, int] = {1: 25, 2: 18, 3: 12, 4: 6, 5: 0}


def _colored_noise(shape: tuple[int, ...], seed: SeedLike, kind: str) -> np.ndarray:
    gen = _rng_from_seed(seed)
    noise = gen.standard_normal(size=shape, dtype=np.float32)
    if kind == "white":
        return _normalize_noise(noise)

    audio, rank = _as_tc(noise)
    if kind == "brown":
        brown = np.cumsum(audio.astype(np.float64), axis=0).astype(np.float32)
        return _restore_rank(_normalize_noise(brown), rank)
    if kind != "pink":
        raise ValueError("noise kind must be one of 'white', 'pink', or 'brown'.")
    return _restore_rank(_pink_noise(audio), rank)


def _add_colored_noise(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    *,
    kind: str,
    snr_table: Mapping[int, int],
) -> np.ndarray:
    arr = np.asarray(audio_or_features, dtype=np.float32)
    snr_db = float(_severity_value(snr_table, severity))
    noise = _colored_noise(tuple(arr.shape), seed, kind)
    return _add_at_snr(arr, noise, snr_db)


@register_audio_corruption(
    "additive_white_noise", uses_randomness=True, max_input_rank=None
)
def additive_white_noise(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del config
    return _add_colored_noise(
        audio_or_features,
        severity,
        seed,
        kind="white",
        snr_table=WHITE_NOISE_SNR_DB,
    )


@register_audio_corruption("additive_pink_noise", uses_randomness=True)
def additive_pink_noise(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del config
    return _add_colored_noise(
        audio_or_features,
        severity,
        seed,
        kind="pink",
        snr_table=PINK_NOISE_SNR_DB,
    )


@register_audio_corruption("additive_brown_noise", uses_randomness=True)
def additive_brown_noise(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    del config
    return _add_colored_noise(
        audio_or_features,
        severity,
        seed,
        kind="brown",
        snr_table=BROWN_NOISE_SNR_DB,
    )


@register_audio_corruption("background_noise", uses_randomness=True)
def background_noise(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    arr = np.asarray(audio_or_features, dtype=np.float32)
    snr_db = float(_severity_value(BACKGROUND_NOISE_SNR_DB, severity))
    noise_seed, hum_seed = _split_seed(seed, 2)

    configured = None if config is None else config.get("background")
    if configured is not None:
        background = np.asarray(configured, dtype=np.float32)
    else:
        background = _colored_noise(tuple(arr.shape), noise_seed, "pink")
        length = int(arr.shape[0])
        positions = np.arange(length, dtype=np.float64)
        cycles = float(_rng_from_seed(hum_seed).uniform(1.0, 8.0))
        hum = np.sin(
            2.0 * math.pi * cycles * positions / max(float(length), 1.0)
        ).astype(np.float32)
        if arr.ndim == 2:
            hum = hum[:, np.newaxis]
        background = (background + np.float32(0.25) * hum).astype(
            np.float32, copy=False
        )

    return _add_at_snr(arr, background, snr_db)


__all__ = [
    "BACKGROUND_NOISE_SNR_DB",
    "BROWN_NOISE_SNR_DB",
    "PINK_NOISE_SNR_DB",
    "WHITE_NOISE_SNR_DB",
    "additive_brown_noise",
    "additive_pink_noise",
    "additive_white_noise",
    "background_noise",
]
