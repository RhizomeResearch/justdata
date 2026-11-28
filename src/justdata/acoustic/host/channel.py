"""Pure-NumPy channel selection strategies and ``ChannelSelectTransform``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from justdata.acoustic.host.adapters import WAVEFORM

ChannelStrategy = Literal[
    "mono_mix",
    "mono_mean",
    "first",
    "mono_left",
    "mono_right",
    "index",
    "keep",
]
VALID_CHANNEL_STRATEGIES: frozenset[str] = frozenset(
    {
        "mono_mix",
        "mono_mean",
        "first",
        "mono_left",
        "mono_right",
        "index",
        "keep",
    }
)


def _as_tc(audio: Any) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, np.newaxis]
    if arr.ndim != 2:
        raise ValueError(
            f"Channel selection expects rank-1 [T] or rank-2 [T, C] audio; "
            f"got shape {tuple(arr.shape)}."
        )
    if arr.shape[1] <= 0:
        raise ValueError("Audio channel dimension must be positive.")
    return arr


def mono_mix(audio: Any) -> np.ndarray:
    """Average all channels into a contiguous ``[T, 1]`` float32 waveform."""
    arr = _as_tc(audio)
    if arr.shape[1] == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    mixed = np.mean(arr, axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)
    return np.ascontiguousarray(mixed, dtype=np.float32)


mono_mean = mono_mix


def first(audio: Any) -> np.ndarray:
    """Select channel 0 (left) as a contiguous ``[T, 1]`` float32 waveform."""
    arr = _as_tc(audio)
    return np.ascontiguousarray(arr[:, :1], dtype=np.float32)


mono_left = first


def mono_right(audio: Any) -> np.ndarray:
    """Select channel 1 (right), falling back to channel 0 for mono audio."""
    arr = _as_tc(audio)
    if arr.shape[1] < 2:
        return np.ascontiguousarray(arr[:, :1], dtype=np.float32)
    return np.ascontiguousarray(arr[:, 1:2], dtype=np.float32)


def index(audio: Any, channel_index: int = 0) -> np.ndarray:
    """Select a single channel by ``channel_index`` as a contiguous ``[T, 1]`` array."""
    if isinstance(channel_index, (bool, np.bool_)) or not isinstance(
        channel_index, (int, np.integer)
    ):
        raise TypeError(
            f"channel_index must be an integer; got {type(channel_index).__name__}."
        )
    arr = _as_tc(audio)
    idx = int(channel_index)
    num_channels = int(arr.shape[1])
    if idx < 0:
        idx += num_channels
    if idx < 0 or idx >= num_channels:
        raise IndexError(
            f"channel_index {channel_index} out of range for audio with {num_channels} channels."
        )
    return np.ascontiguousarray(arr[:, idx : idx + 1], dtype=np.float32)


def keep(audio: Any) -> np.ndarray:
    """Preserve all channels as a contiguous ``[T, C]`` float32 waveform."""
    arr = _as_tc(audio)
    return np.ascontiguousarray(arr, dtype=np.float32)


def apply_channel_strategy(
    audio: Any,
    strategy: str,
    *,
    channel_index: int | None = None,
) -> np.ndarray:
    """Apply a named channel selection strategy to ``[T]`` or ``[T, C]`` audio."""
    if strategy in {"mono_mix", "mono_mean"}:
        return mono_mix(audio)
    if strategy in {"first", "mono_left"}:
        return first(audio)
    if strategy == "mono_right":
        return mono_right(audio)
    if strategy == "index":
        if channel_index is None:
            raise ValueError("channel_strategy='index' requires channel_index.")
        return index(audio, channel_index)
    if strategy == "keep":
        return keep(audio)
    raise ValueError(f"Unknown channel strategy: {strategy!r}")


@dataclass(frozen=True)
class ChannelSelectTransform:
    """Picklable deterministic ``HostTransform`` applying a channel selection strategy."""

    strategy: ChannelStrategy = "mono_mean"
    channel_index: int | None = None
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        if self.strategy not in VALID_CHANNEL_STRATEGIES:
            raise ValueError(f"Unknown channel strategy: {self.strategy!r}")
        if self.strategy == "index":
            if self.channel_index is None:
                raise ValueError("channel_strategy='index' requires channel_index.")
            if isinstance(self.channel_index, bool) or not isinstance(
                self.channel_index, int
            ):
                raise TypeError("channel_index must be an integer.")
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        selected = apply_channel_strategy(
            sample[self.waveform_key],
            self.strategy,
            channel_index=self.channel_index,
        )
        return sample | {self.waveform_key: selected}


__all__ = [
    "ChannelSelectTransform",
    "ChannelStrategy",
    "VALID_CHANNEL_STRATEGIES",
    "apply_channel_strategy",
    "first",
    "index",
    "keep",
    "mono_left",
    "mono_mean",
    "mono_mix",
    "mono_right",
]
