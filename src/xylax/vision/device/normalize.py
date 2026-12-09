"""Pure-JAX image scaling, channel normalization, and NHWC-to-NCHW layout ops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, get_args

import jax
import jax.numpy as jnp

from xylax.core.protocols import OpScope
from xylax.vision.specs import (
    IMAGENET_MEAN,
    IMAGENET_NORM,
    IMAGENET_STD,
    NormalizationMode,
    PadMode,
)


def _validate_keys(keys: Sequence[str], *, name: str = "keys") -> tuple[str, ...]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence) or not keys:
        raise ValueError(f"`{name}` must be a non-empty sequence of strings.")
    result: list[str] = []
    for item in keys:
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"`{name}` entries must be non-empty strings, got {item!r}."
            )
        result.append(item)
    return tuple(result)


def _validate_channel_stats(
    values: Sequence[float],
    *,
    name: str,
    require_positive: bool = False,
) -> tuple[float, ...]:
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or not values
    ):
        raise ValueError(f"`{name}` must be a non-empty sequence of finite floats.")
    parsed: list[float] = []
    for item in values:
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
        ):
            raise ValueError(f"`{name}` values must be finite numbers, got {item!r}.")
        val = float(item)
        if require_positive and val <= 0.0:
            raise ValueError(f"`{name}` values must be strictly positive, got {val!r}.")
        parsed.append(val)
    return tuple(parsed)


def _validate_pad_value(
    value: tuple[float, ...] | float | None,
) -> tuple[float, ...] | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("`image_pad_value` must not be a bool.")
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or not (0.0 <= float(value) <= 255.0):
            raise ValueError(
                f"`image_pad_value` must be finite in [0, 255], got {value!r}."
            )
        return float(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        vals = _validate_channel_stats(value, name="image_pad_value")
        if any(not (0.0 <= v <= 255.0) for v in vals):
            raise ValueError(
                f"`image_pad_value` entries must lie in [0, 255], got {vals!r}."
            )
        return vals
    raise TypeError(
        "`image_pad_value` must be a float, sequence of floats, or None; "
        f"got {type(value).__name__}."
    )


def _restore_constant_pad_border(
    image: jax.Array,
    *,
    source_valid_mask: jax.Array | None,
    image_pad_mode: PadMode,
    image_pad_value: tuple[float, ...] | float | None,
    fallback: jax.Array | None = None,
) -> jax.Array:
    if source_valid_mask is None or image_pad_mode != "CONSTANT":
        return image
    if image_pad_value is None and fallback is None:
        return image
    valid = jnp.asarray(source_valid_mask, dtype=jnp.bool_)
    if valid.ndim == image.ndim - 1:
        valid = valid[..., None]
    if (
        valid.ndim != image.ndim
        or valid.shape[:-1] != image.shape[:-1]
        or valid.shape[-1] != 1
    ):
        raise ValueError(
            "`source_valid_mask` shape must match image spatial dims "
            f"(got mask shape {source_valid_mask.shape} for image shape {image.shape})."
        )
    fill = (
        jnp.asarray(image_pad_value, dtype=jnp.float32) / jnp.float32(255.0)
        if image_pad_value is not None
        else fallback
    )
    assert fill is not None
    return jnp.where(valid, image, fill)


def scale_uint8_to_float32(
    image: jax.Array,
    *,
    image_pad_value: tuple[float, ...] | float | None = None,
    source_valid_mask: jax.Array | None = None,
    image_pad_mode: PadMode = "CONSTANT",
) -> jax.Array:
    """Scale ``[0, 255]`` image tensors to ``[0, 1]`` float32.

    When ``image_pad_mode == "CONSTANT"``, ``image_pad_value`` is set (in ``[0, 255]``
    RGB units), and ``source_valid_mask`` is provided, restores the exact unquantized
    ``image_pad_value / 255.0`` on invalid border pixels (``~source_valid_mask``).
    """
    if image_pad_mode not in get_args(PadMode):
        raise ValueError(
            f"Unsupported `image_pad_mode`: {image_pad_mode!r}. "
            "Expected 'CONSTANT', 'REFLECT', or 'SYMMETRIC'."
        )
    scaled = jnp.asarray(image, dtype=jnp.float32) / jnp.float32(255.0)
    return _restore_constant_pad_border(
        scaled,
        source_valid_mask=source_valid_mask,
        image_pad_mode=image_pad_mode,
        image_pad_value=image_pad_value,
    )


def _normalize_mean_std_hwc(
    image: jax.Array,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> jax.Array:
    img = jnp.asarray(image, dtype=jnp.float32)
    if img.ndim != 3:
        raise ValueError(f"Expected 3D [H, W, C] image, got shape {img.shape}.")
    if img.shape[-1] != len(mean):
        raise ValueError(
            f"Channel count {img.shape[-1]} does not match mean/std length {len(mean)}."
        )
    mean_arr = jnp.asarray(mean, dtype=jnp.float32)
    std_arr = jnp.asarray(std, dtype=jnp.float32)
    return (img - mean_arr) / std_arr


def _normalize_per_image_hwc(
    image: jax.Array, *, sample_std: bool = False
) -> jax.Array:
    """Per-channel standardization over spatial pixels."""
    img = jnp.asarray(image, dtype=jnp.float32)
    if img.ndim != 3:
        raise ValueError(f"Expected 3D [H, W, C] image, got shape {img.shape}.")
    is_constant = jnp.max(img, axis=(0, 1), keepdims=True) == jnp.min(
        img, axis=(0, 1), keepdims=True
    )
    mean = jnp.mean(img, axis=(0, 1), keepdims=True)
    centered = img - mean
    if sample_std:
        variance = jnp.sum(centered * centered, axis=(0, 1), keepdims=True) / max(
            img.shape[0] * img.shape[1] - 1, 1
        )
        return jnp.where(
            is_constant, 0.0, centered / jnp.sqrt(jnp.where(is_constant, 1.0, variance))
        )
    variance = jnp.mean(centered * centered, axis=(0, 1), keepdims=True)
    std = jnp.sqrt(variance)
    num_pixels = jnp.maximum(jnp.float32(img.shape[0] * img.shape[1]), jnp.float32(1.0))
    min_std = jnp.float32(1.0) / jnp.sqrt(num_pixels)
    adjusted_std = jnp.maximum(std, min_std)
    return jnp.where(is_constant, jnp.float32(0.0), centered / adjusted_std)


def _apply_hwc_kernel(fn: Any, image: jax.Array) -> jax.Array:
    arr = jnp.asarray(image, dtype=jnp.float32)
    if arr.ndim == 3:
        return fn(arr)
    if arr.ndim == 4:
        return jax.vmap(fn)(arr)
    if arr.ndim == 5:
        return jax.vmap(jax.vmap(fn))(arr)
    raise ValueError(
        f"Expected 3D [H, W, C], 4D [B, H, W, C], or 5D [B, V, H, W, C] tensor; "
        f"got shape {arr.shape}."
    )


def normalize_mean_std(
    image: jax.Array,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> jax.Array:
    """Normalize ``[0, 1]`` float32 channel-last images with per-channel mean and std."""
    parsed_mean = _validate_channel_stats(mean, name="mean")
    parsed_std = _validate_channel_stats(std, name="std", require_positive=True)
    if len(parsed_mean) != len(parsed_std):
        raise ValueError(
            f"`mean` length ({len(parsed_mean)}) must match `std` length ({len(parsed_std)})."
        )
    return _apply_hwc_kernel(
        lambda x: _normalize_mean_std_hwc(x, parsed_mean, parsed_std),
        image,
    )


def normalize_per_image(image: jax.Array) -> jax.Array:
    """Standardize each image and channel independently with ``1 / sqrt(N)`` std floor."""
    return _apply_hwc_kernel(_normalize_per_image_hwc, image)


def permute_nhwc_to_nchw(image: jax.Array) -> jax.Array:
    """Permute trailing ``[..., H, W, C]`` layout to ``[..., C, H, W]``."""
    arr = jnp.asarray(image)
    if arr.ndim < 3:
        raise ValueError(
            f"Expected image tensor of rank >= 3 ([..., H, W, C]), got shape {arr.shape}."
        )
    ndim = arr.ndim
    axes = (*range(ndim - 3), ndim - 1, ndim - 3, ndim - 2)
    return jnp.transpose(arr, axes)


@dataclass(frozen=True)
class ScaleUint8ToFloat32:
    """DeviceOp scaling ``[0, 255]`` image leaves to ``[0, 1]`` float32."""

    keys: tuple[str, ...] = ("image",)
    image_pad_value: tuple[float, ...] | float | None = None
    image_pad_mode: PadMode = "CONSTANT"
    source_valid_mask_key: str = "source_valid_mask"
    cutpoint: str | None = None

    scope: OpScope = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", _validate_keys(self.keys))
        object.__setattr__(
            self, "image_pad_value", _validate_pad_value(self.image_pad_value)
        )
        if self.image_pad_mode not in get_args(PadMode):
            raise ValueError(
                f"Unsupported `image_pad_mode`: {self.image_pad_mode!r}. "
                "Expected 'CONSTANT', 'REFLECT', or 'SYMMETRIC'."
            )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        out = dict(batch)
        valid_mask = (
            batch.get(self.source_valid_mask_key)
            if self.image_pad_value is not None and self.image_pad_mode == "CONSTANT"
            else None
        )
        for img_key in self.keys:
            if img_key not in batch:
                continue
            out[img_key] = scale_uint8_to_float32(
                batch[img_key],
                image_pad_value=self.image_pad_value,
                source_valid_mask=valid_mask,
                image_pad_mode=self.image_pad_mode,
            )
        return out


@dataclass(frozen=True)
class NormalizeImage:
    """DeviceOp normalizing ``[0, 1]`` channel-last images via ``mean_std`` or ``per_image``."""

    normalization_mode: NormalizationMode = "mean_std"
    mean: tuple[float, ...] | None = IMAGENET_MEAN
    std: tuple[float, ...] | None = IMAGENET_STD
    keys: tuple[str, ...] = ("image",)
    cutpoint: str | None = None

    scope: OpScope = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", _validate_keys(self.keys))
        if self.normalization_mode not in get_args(NormalizationMode):
            raise ValueError(
                f"Unsupported `normalization_mode`: {self.normalization_mode!r}. "
                f"Expected one of {get_args(NormalizationMode)}."
            )
        if self.normalization_mode == "mean_std":
            if self.mean is None or self.std is None:
                raise ValueError(
                    "`mean` and `std` are required when `normalization_mode='mean_std'`."
                )
            parsed_mean = _validate_channel_stats(self.mean, name="mean")
            parsed_std = _validate_channel_stats(
                self.std, name="std", require_positive=True
            )
            if len(parsed_mean) != len(parsed_std):
                raise ValueError(
                    f"`mean` length ({len(parsed_mean)}) must match `std` length ({len(parsed_std)})."
                )
            object.__setattr__(self, "mean", parsed_mean)
            object.__setattr__(self, "std", parsed_std)
        else:
            if self.mean is not None:
                object.__setattr__(
                    self, "mean", _validate_channel_stats(self.mean, name="mean")
                )
            if self.std is not None:
                object.__setattr__(
                    self,
                    "std",
                    _validate_channel_stats(
                        self.std, name="std", require_positive=True
                    ),
                )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        out = dict(batch)
        for img_key in self.keys:
            if img_key not in batch:
                continue
            if self.normalization_mode == "per_image":
                out[img_key] = normalize_per_image(batch[img_key])
            elif self.normalization_mode == "sample_std":
                out[img_key] = _apply_hwc_kernel(
                    lambda x: _normalize_per_image_hwc(x, sample_std=True),
                    batch[img_key],
                )
            else:
                assert self.mean is not None and self.std is not None
                out[img_key] = normalize_mean_std(batch[img_key], self.mean, self.std)
        return out


@dataclass(frozen=True)
class PermuteNHWCToNCHW:
    """DeviceOp transposing ``[..., H, W, C]`` image leaves to ``[..., C, H, W]``."""

    keys: tuple[str, ...] = ("image",)
    cutpoint: str | None = None

    scope: OpScope = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", _validate_keys(self.keys))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        out = dict(batch)
        for img_key in self.keys:
            if img_key not in batch:
                continue
            out[img_key] = permute_nhwc_to_nchw(batch[img_key])
        return out


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_NORM",
    "IMAGENET_STD",
    "NormalizationMode",
    "NormalizeImage",
    "PadMode",
    "PermuteNHWCToNCHW",
    "ScaleUint8ToFloat32",
    "normalize_mean_std",
    "normalize_per_image",
    "permute_nhwc_to_nchw",
    "scale_uint8_to_float32",
]
