"""Pure-JAX acoustic layout conversion, time/patch padding, and dtype cast ops."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

AudioLayout = Literal["bt", "btc", "btf", "bft", "bcft", "btfc"]
OutputKind = Literal["waveform", "features"]
AudioDtype = Literal["float32", "float16", "bfloat16"]

_WAVEFORM_LAYOUTS: frozenset[str] = frozenset({"bt", "btc"})
_FEATURE_LAYOUTS: frozenset[str] = frozenset({"btf", "bft", "bcft", "btfc"})

_DTYPE_MAP: dict[str, Any] = {
    "float32": jnp.float32,
    "float16": jnp.float16,
    "bfloat16": jnp.bfloat16,
}


def _require_rank(x: jax.Array, rank: int, output_kind: str) -> None:
    if x.ndim != rank:
        raise ValueError(
            f"{output_kind} layout conversion expects rank-{rank} input; "
            f"got shape {x.shape}."
        )


def convert_audio_layout(
    x: jax.Array,
    layout: AudioLayout,
    *,
    output_kind: OutputKind,
) -> jax.Array:
    """Convert unbatched audio waveform ``[T, C]`` or features ``[T, F, C]`` to model layout."""
    arr = jnp.asarray(x)

    if output_kind == "waveform":
        _require_rank(arr, 2, output_kind)
        if layout == "bt":
            return jnp.squeeze(arr, axis=-1)
        if layout == "btc":
            return arr
        raise ValueError(f"Layout {layout!r} is not valid for waveform output")

    if output_kind != "features":
        raise ValueError(f"Unknown acoustic output kind: {output_kind!r}")

    _require_rank(arr, 3, output_kind)
    if layout == "btf":
        return jnp.squeeze(arr, axis=-1)
    if layout == "bft":
        return jnp.swapaxes(jnp.squeeze(arr, axis=-1), 0, 1)
    if layout == "bcft":
        return jnp.transpose(arr, (2, 1, 0))
    if layout == "btfc":
        return arr
    raise ValueError(f"Layout {layout!r} is not valid for feature output")


def unbatched_shape_for_layout(
    layout: AudioLayout,
    *,
    output_kind: OutputKind,
    time: int | None,
    frequency: int | None = None,
    channels: int | None = None,
) -> tuple[int | None, ...]:
    """Return unbatched model input shape for ``layout`` and ``output_kind``."""
    if output_kind == "waveform":
        if layout == "bt":
            return (time,)
        if layout == "btc":
            return (time, channels)
        raise ValueError(f"Layout {layout!r} is not valid for waveform output")

    if output_kind != "features":
        raise ValueError(f"Unknown acoustic output kind: {output_kind!r}")

    if layout == "btf":
        return (time, frequency)
    if layout == "bft":
        return (frequency, time)
    if layout == "bcft":
        return (channels, frequency, time)
    if layout == "btfc":
        return (time, frequency, channels)
    raise ValueError(f"Layout {layout!r} is not valid for feature output")


def cast_audio_dtype(x: jax.Array, dtype: str) -> jax.Array:
    """Cast ``x`` to ``float32``, ``float16``, or ``bfloat16``."""
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported audio dtype: {dtype!r}")
    return jnp.asarray(x, dtype=_DTYPE_MAP[dtype])


def pad_or_crop_time(
    x: jax.Array,
    target_frames: int,
    *,
    time_axis: int = 0,
) -> jax.Array:
    """Right-pad with zeros or front-crop ``x`` along ``time_axis`` to ``target_frames``."""
    if isinstance(target_frames, bool) or target_frames < 0:
        raise ValueError(
            f"target_frames must be a non-negative int, got {target_frames!r}."
        )
    arr = jnp.asarray(x)
    axis = time_axis + arr.ndim if time_axis < 0 else time_axis
    if not (0 <= axis < arr.ndim):
        raise ValueError(
            f"time_axis {time_axis} out of range for tensor with ndim={arr.ndim}."
        )
    current = arr.shape[axis]
    if current >= target_frames:
        slices = [slice(None)] * arr.ndim
        slices[axis] = slice(0, target_frames)
        return arr[tuple(slices)]
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (0, target_frames - current)
    return jnp.pad(arr, pad_width, mode="constant")


def pad_time_to_multiple(
    x: jax.Array,
    multiple: int,
    *,
    time_axis: int = 0,
) -> jax.Array:
    """Right-pad ``x`` along ``time_axis`` up to the next multiple of ``multiple``."""
    if isinstance(multiple, bool) or multiple <= 0:
        raise ValueError("multiple must be positive")
    arr = jnp.asarray(x)
    axis = time_axis + arr.ndim if time_axis < 0 else time_axis
    if not (0 <= axis < arr.ndim):
        raise ValueError(
            f"time_axis {time_axis} out of range for tensor with ndim={arr.ndim}."
        )
    current = arr.shape[axis]
    target = int(math.ceil(current / multiple) * multiple)
    return pad_or_crop_time(arr, target, time_axis=axis)


def pad_to_patch_multiple(
    x: jax.Array,
    *,
    time_multiple: int = 1,
    frequency_multiple: int = 1,
    time_axis: int = 0,
    frequency_axis: int = 1,
) -> jax.Array:
    """Right-pad time and frequency axes of ``x`` to patch multiples."""
    if (
        isinstance(time_multiple, bool)
        or isinstance(frequency_multiple, bool)
        or time_multiple <= 0
        or frequency_multiple <= 0
    ):
        raise ValueError("patch multiples must be positive")
    arr = pad_time_to_multiple(x, time_multiple, time_axis=time_axis)
    return pad_time_to_multiple(arr, frequency_multiple, time_axis=frequency_axis)


@dataclass(frozen=True)
class ConvertAudioLayoutOp:
    """Deterministic ``DeviceOp`` permuting canonical audio tensors to model layout and ``output_key``."""

    layout: AudioLayout = "btf"
    output_kind: OutputKind = "features"
    input_key: str = "features"
    output_key: str | None = None
    drop_input_key: bool = True
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        if self.output_kind == "waveform":
            if self.layout not in _WAVEFORM_LAYOUTS:
                raise ValueError(
                    f"Layout {self.layout!r} is not valid for waveform output"
                )
        elif self.output_kind == "features":
            if self.layout not in _FEATURE_LAYOUTS:
                raise ValueError(
                    f"Layout {self.layout!r} is not valid for feature output"
                )
        else:
            raise ValueError(f"Unknown acoustic output kind: {self.output_kind!r}")

        if not self.input_key:
            raise ValueError("input_key must be non-empty")
        resolved_out = self.output_key or (
            "waveform" if self.output_kind == "waveform" else "features"
        )
        if not resolved_out:
            raise ValueError("output_key must be non-empty")
        object.__setattr__(self, "output_key", resolved_out)

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.input_key not in batch:
            return dict(batch)

        arr = jnp.asarray(batch[self.input_key])
        sample_rank = 2 if self.output_kind == "waveform" else 3
        layout = self.layout
        output_kind = self.output_kind

        def _convert_one(sample: jax.Array) -> jax.Array:
            return convert_audio_layout(sample, layout, output_kind=output_kind)

        if arr.ndim == sample_rank + 1:
            converted = jax.vmap(_convert_one)(arr)
        elif arr.ndim == sample_rank + 2:
            converted = jax.vmap(jax.vmap(_convert_one))(arr)
        else:
            raise ValueError(
                f"ConvertAudioLayoutOp(output_kind={output_kind!r}) expected "
                f"rank-{sample_rank + 1} [B, ...] or rank-{sample_rank + 2} [B, V, ...], "
                f"got shape {arr.shape}."
            )

        out = dict(batch)
        assert self.output_key is not None
        out[self.output_key] = converted
        if self.drop_input_key and self.output_key != self.input_key:
            out.pop(self.input_key, None)
        return out


@dataclass(frozen=True)
class CastAudioDtypeOp:
    """Deterministic ``DeviceOp`` casting selected audio keys to ``float32``/``float16``/``bfloat16``."""

    dtype: AudioDtype = "float32"
    keys: tuple[str, ...] = ("features",)
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        if self.dtype not in _DTYPE_MAP:
            raise ValueError(f"Unsupported audio dtype: {self.dtype!r}")
        if not self.keys or any(not isinstance(k, str) or not k for k in self.keys):
            raise ValueError("keys must be a non-empty tuple of non-empty strings")
        object.__setattr__(self, "keys", tuple(self.keys))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        out = dict(batch)
        for target_key in self.keys:
            if target_key in out:
                out[target_key] = cast_audio_dtype(out[target_key], self.dtype)
        return out


@dataclass(frozen=True)
class PadOrCropTimeOp:
    """Deterministic ``DeviceOp`` padding or cropping a batch tensor along a per-sample time axis."""

    target_frames: int
    time_axis: int = 0
    feature_key: str = "features"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.target_frames, bool) or self.target_frames < 0:
            raise ValueError(
                f"target_frames must be non-negative, got {self.target_frames!r}."
            )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.feature_key not in batch:
            return dict(batch)
        arr = jnp.asarray(batch[self.feature_key])
        out = dict(batch)
        out[self.feature_key] = jax.vmap(
            lambda x: pad_or_crop_time(x, self.target_frames, time_axis=self.time_axis)
        )(arr)
        return out


__all__ = [
    "AudioDtype",
    "AudioLayout",
    "CastAudioDtypeOp",
    "ConvertAudioLayoutOp",
    "OutputKind",
    "PadOrCropTimeOp",
    "cast_audio_dtype",
    "convert_audio_layout",
    "pad_or_crop_time",
    "pad_time_to_multiple",
    "pad_to_patch_multiple",
    "unbatched_shape_for_layout",
]
