"""Pure-JAX ``[0, 1]`` float32 photometric, blur, solarize, and DINOv2 multi-crop ops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

from justdata.jax.prng import require_key
from justdata.vision.device.normalize import (
    PadMode,
    _validate_keys,
    _validate_pad_value,
)

# BT.601 luminance coefficients matching TensorFlow's rgb_to_grayscale.
_LUMA_WEIGHTS: tuple[float, float, float] = (0.2989, 0.5870, 0.1140)
_GAUSSIAN_9X9_RADIUS: int = 4


def _validate_probability(value: float, *, name: str = "probability") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 <= float(value) <= 1.0)
    ):
        raise ValueError(f"`{name}` must be a finite float in [0, 1], got {value!r}.")
    return float(value)


def _validate_nonnegative(value: float, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) < 0.0
    ):
        raise ValueError(
            f"`{name}` must be a finite non-negative number, got {value!r}."
        )
    return float(value)


def _validate_photometric_params(
    *,
    brightness: float,
    contrast: float,
    saturation: float,
    hue: float,
    probability: float,
) -> tuple[float, float, float, float, float]:
    b = _validate_nonnegative(brightness, name="brightness")
    c = _validate_nonnegative(contrast, name="contrast")
    s = _validate_nonnegative(saturation, name="saturation")
    h = _validate_nonnegative(hue, name="hue")
    if h > 0.5:
        raise ValueError(f"`hue` must be <= 0.5, got {h!r}.")
    p = _validate_probability(probability, name="probability")
    return b, c, s, h, p


def _validate_sigma_range(sigma_range: Sequence[float]) -> tuple[float, float]:
    if isinstance(sigma_range, (str, bytes)) or not isinstance(sigma_range, Sequence):
        raise ValueError("`sigma_range` must be a 2-tuple of non-negative floats.")
    if len(sigma_range) != 2:
        raise ValueError(f"`sigma_range` must have length 2, got {len(sigma_range)}.")
    lo = _validate_nonnegative(sigma_range[0], name="sigma_range[0]")
    hi = _validate_nonnegative(sigma_range[1], name="sigma_range[1]")
    if lo > hi:
        raise ValueError(
            f"`sigma_range` must be ordered (lo <= hi), got ({lo!r}, {hi!r})."
        )
    return (lo, hi)


def _validate_prob_tuple(probs: Sequence[float], *, name: str) -> tuple[float, ...]:
    if isinstance(probs, (str, bytes)) or not isinstance(probs, Sequence) or not probs:
        raise ValueError(f"`{name}` must be a non-empty sequence of probabilities.")
    return tuple(
        _validate_probability(p, name=f"{name}[{i}]") for i, p in enumerate(probs)
    )


def _resolve_sample_keys(
    key: jax.Array | None,
    batch_size: int,
    op_name: str,
) -> jax.Array:
    """Accept either ``Key[B]`` from ``DeviceStage`` or a single scalar key."""
    resolved = require_key(key, op_name)
    if jax.dtypes.issubdtype(resolved.dtype, jax.dtypes.prng_key):
        if resolved.ndim == 0:
            return jax.random.split(resolved, batch_size)
        if resolved.ndim == 1 and resolved.shape[0] == batch_size:
            return resolved
        raise ValueError(
            f"{op_name} expected a scalar PRNG key or Key[{batch_size}], "
            f"got shape {resolved.shape}."
        )
    if resolved.ndim == 1 and resolved.shape == (2,):
        return jax.random.split(resolved, batch_size)
    if resolved.ndim == 2 and resolved.shape == (batch_size, 2):
        return resolved
    raise ValueError(
        f"{op_name} expected a PRNG key of shape (2,) or ({batch_size}, 2), "
        f"got shape {resolved.shape}."
    )


def rgb_to_hsv(rgb: jax.Array) -> jax.Array:
    """Convert float32 RGB in ``[0, 1]`` (``[..., 3]``) to HSV in ``[0, 1]``."""
    arr = jnp.asarray(rgb, dtype=jnp.float32)
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]

    max_c = jnp.maximum(jnp.maximum(r, g), b)
    min_c = jnp.minimum(jnp.minimum(r, g), b)
    delta = max_c - min_c

    v = max_c
    safe_max = jnp.where(max_c > jnp.float32(0.0), max_c, jnp.float32(1.0))
    s = jnp.where(max_c > jnp.float32(0.0), delta / safe_max, jnp.float32(0.0))

    safe_delta = jnp.where(delta > jnp.float32(0.0), delta, jnp.float32(1.0))
    h_r = (g - b) / safe_delta
    h_g = jnp.float32(2.0) + (b - r) / safe_delta
    h_b = jnp.float32(4.0) + (r - g) / safe_delta
    raw_h = jnp.where(max_c == r, h_r, jnp.where(max_c == g, h_g, h_b)) / jnp.float32(
        6.0
    )
    wrapped_h = jnp.mod(raw_h, jnp.float32(1.0))
    wrapped_h = jnp.where(wrapped_h >= jnp.float32(1.0), jnp.float32(0.0), wrapped_h)
    h = jnp.where(delta > jnp.float32(0.0), wrapped_h, jnp.float32(0.0))
    return jnp.stack([h, s, v], axis=-1)


def hsv_to_rgb(hsv: jax.Array) -> jax.Array:
    """Convert float32 HSV in ``[0, 1]`` (``[..., 3]``) to RGB in ``[0, 1]``."""
    arr = jnp.asarray(hsv, dtype=jnp.float32)
    h = jnp.mod(arr[..., 0], jnp.float32(1.0))
    h = jnp.where(h >= jnp.float32(1.0), jnp.float32(0.0), h)
    s = arr[..., 1]
    v = arr[..., 2]

    h6 = h * jnp.float32(6.0)
    sector = jnp.floor(h6).astype(jnp.int32) % jnp.int32(6)
    frac = h6 - jnp.floor(h6)

    p = v * (jnp.float32(1.0) - s)
    q = v * (jnp.float32(1.0) - s * frac)
    t = v * (jnp.float32(1.0) - s * (jnp.float32(1.0) - frac))

    r = jnp.where(
        sector == 0,
        v,
        jnp.where(
            sector == 1,
            q,
            jnp.where(
                sector == 2,
                p,
                jnp.where(sector == 3, p, jnp.where(sector == 4, t, v)),
            ),
        ),
    )
    g = jnp.where(
        sector == 0,
        t,
        jnp.where(
            sector == 1,
            v,
            jnp.where(
                sector == 2,
                v,
                jnp.where(sector == 3, q, jnp.where(sector == 4, p, p)),
            ),
        ),
    )
    b = jnp.where(
        sector == 0,
        p,
        jnp.where(
            sector == 1,
            p,
            jnp.where(
                sector == 2,
                t,
                jnp.where(sector == 3, v, jnp.where(sector == 4, v, q)),
            ),
        ),
    )
    return jnp.stack([r, g, b], axis=-1)


def rgb_to_grayscale_3ch(image: jax.Array) -> jax.Array:
    """Convert ``[..., 3]`` RGB image to 3-channel BT.601 grayscale."""
    img = jnp.asarray(image, dtype=jnp.float32)
    luma = jnp.asarray(_LUMA_WEIGHTS, dtype=jnp.float32)
    gray = jnp.sum(img * luma, axis=-1, keepdims=True)
    return jnp.broadcast_to(gray, img.shape)


def adjust_brightness(image: jax.Array, factor: float | jax.Array) -> jax.Array:
    """Scale ``[0, 1]`` float32 RGB image brightness and clip to ``[0, 1]``."""
    img = jnp.asarray(image, dtype=jnp.float32)
    return jnp.clip(img * jnp.asarray(factor, dtype=jnp.float32), 0.0, 1.0)


def adjust_contrast(
    image: jax.Array,
    factor: float | jax.Array,
    *,
    source_valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Adjust ``[0, 1]`` float32 RGB contrast around grayscale luminance mean.

    When ``source_valid_mask`` (shape ``[H, W]``) is supplied, computes the luminance mean
    strictly over valid pixels with an empty-mask guard (leaving the image unchanged if
    zero pixels are valid).
    """
    img = jnp.asarray(image, dtype=jnp.float32)
    luma = jnp.asarray(_LUMA_WEIGHTS, dtype=jnp.float32)
    gray = jnp.sum(img * luma, axis=-1)
    factor_f = jnp.asarray(factor, dtype=jnp.float32)

    if source_valid_mask is None:
        mean = jnp.mean(gray)
        return jnp.clip(mean + factor_f * (img - mean), 0.0, 1.0)

    mask = jnp.asarray(source_valid_mask, dtype=jnp.bool_)
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if mask.shape != gray.shape:
        raise ValueError(
            f"`source_valid_mask` shape {mask.shape} must match image spatial shape {gray.shape}."
        )
    valid_count = jnp.sum(mask, dtype=jnp.float32)
    safe_count = jnp.maximum(valid_count, jnp.float32(1.0))
    mean = jnp.sum(jnp.where(mask, gray, jnp.float32(0.0))) / safe_count
    adjusted = jnp.clip(mean + factor_f * (img - mean), 0.0, 1.0)
    return jnp.where(valid_count > jnp.float32(0.0), adjusted, img)


def adjust_saturation(image: jax.Array, factor: float | jax.Array) -> jax.Array:
    """Blend ``[0, 1]`` float32 RGB image with its BT.601 grayscale representation."""
    img = jnp.asarray(image, dtype=jnp.float32)
    luma = jnp.asarray(_LUMA_WEIGHTS, dtype=jnp.float32)
    gray = jnp.sum(img * luma, axis=-1, keepdims=True)
    factor_f = jnp.asarray(factor, dtype=jnp.float32)
    return jnp.clip(gray + factor_f * (img - gray), 0.0, 1.0)


def adjust_hue(image: jax.Array, delta: float | jax.Array) -> jax.Array:
    """Shift HSV hue of a ``[0, 1]`` float32 RGB image by ``delta`` in ``[-0.5, 0.5]``."""
    img = jnp.clip(jnp.asarray(image, dtype=jnp.float32), 0.0, 1.0)
    hsv = rgb_to_hsv(img)
    hue = jnp.mod(hsv[..., 0] + jnp.asarray(delta, dtype=jnp.float32), jnp.float32(1.0))
    hue = jnp.where(hue >= jnp.float32(1.0), jnp.float32(0.0), hue)
    shifted = jnp.stack([hue, hsv[..., 1], hsv[..., 2]], axis=-1)
    return jnp.clip(hsv_to_rgb(shifted), 0.0, 1.0)


def solarize_image(
    image: jax.Array,
    threshold: float | jax.Array = 0.5,
) -> jax.Array:
    """Invert pixels ``>= threshold`` in the ``[0, 1]`` float32 domain."""
    img = jnp.asarray(image, dtype=jnp.float32)
    thresh = jnp.asarray(threshold, dtype=jnp.float32)
    return jnp.where(img < thresh, img, jnp.float32(1.0) - img)


def _reflect_indices(length: int, radius: int) -> jax.Array:
    if length <= 1:
        return jnp.zeros((length + 2 * radius,), dtype=jnp.int32)
    positions = jnp.arange(-radius, length + radius, dtype=jnp.int32)
    period = 2 * (length - 1)
    reflected = jnp.mod(positions, period)
    return jnp.where(reflected < length, reflected, period - reflected)


def _symmetric_indices(length: int, radius: int) -> jax.Array:
    if length <= 1:
        return jnp.zeros((length + 2 * radius,), dtype=jnp.int32)
    positions = jnp.arange(-radius, length + radius, dtype=jnp.int32)
    period = 2 * length
    reflected = jnp.mod(positions, period)
    return jnp.where(reflected < length, reflected, period - 1 - reflected)


def _gaussian_kernel_9(sigma: float | jax.Array) -> jax.Array:
    if isinstance(sigma, bool):
        raise ValueError("`sigma` must be a non-negative float, got bool.")
    if isinstance(sigma, (int, float)):
        if not math.isfinite(sigma) or float(sigma) < 0.0:
            raise ValueError(
                f"`sigma` must be a finite non-negative number, got {sigma!r}."
            )
    sigma_f = jnp.asarray(sigma, dtype=jnp.float32)
    is_zero = sigma_f <= jnp.float32(0.0)
    safe_sigma = jnp.where(is_zero, jnp.float32(1.0), sigma_f)
    x = jnp.arange(-_GAUSSIAN_9X9_RADIUS, _GAUSSIAN_9X9_RADIUS + 1, dtype=jnp.float32)
    raw = jax.nn.softmax(-(x * x) / (jnp.float32(2.0) * safe_sigma * safe_sigma))
    delta = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    return jnp.where(is_zero, delta, raw)


def _gaussian_blur_9x9_hwc(
    image: jax.Array,
    sigma: float | jax.Array,
    *,
    padding: PadMode = "REFLECT",
    constant_values: float = 0.0,
) -> jax.Array:
    img = jnp.asarray(image, dtype=jnp.float32)
    h, w, _ = img.shape
    kernel = _gaussian_kernel_9(sigma)
    radius = _GAUSSIAN_9X9_RADIUS

    if padding == "REFLECT":
        y_idx = _reflect_indices(h, radius)
        x_idx = _reflect_indices(w, radius)
        padded_y = img[y_idx, :, :]
    elif padding == "SYMMETRIC":
        y_idx = _symmetric_indices(h, radius)
        x_idx = _symmetric_indices(w, radius)
        padded_y = img[y_idx, :, :]
    elif padding == "CONSTANT":
        padded_y = jnp.pad(
            img,
            ((radius, radius), (0, 0), (0, 0)),
            mode="constant",
            constant_values=jnp.float32(constant_values),
        )
    else:
        raise ValueError(
            f"Unsupported `padding`: {padding!r}. "
            "Expected 'REFLECT', 'SYMMETRIC', or 'CONSTANT'."
        )

    # Unconditional dense 2-pass separable 9-tap convolution (zero dynamic branches).
    vertical = kernel[0] * padded_y[0:h, :, :]
    for tap in range(1, 2 * radius + 1):
        vertical = vertical + kernel[tap] * padded_y[tap : tap + h, :, :]

    if padding == "REFLECT":
        padded_x = vertical[:, x_idx, :]
    elif padding == "SYMMETRIC":
        padded_x = vertical[:, x_idx, :]
    else:
        padded_x = jnp.pad(
            vertical,
            ((0, 0), (radius, radius), (0, 0)),
            mode="constant",
            constant_values=jnp.float32(constant_values),
        )

    out = kernel[0] * padded_x[:, 0:w, :]
    for tap in range(1, 2 * radius + 1):
        out = out + kernel[tap] * padded_x[:, tap : tap + w, :]
    return out


def gaussian_blur_9x9(
    image: jax.Array,
    sigma: float | jax.Array,
    *,
    padding: PadMode = "REFLECT",
    constant_values: float = 0.0,
) -> jax.Array:
    """Apply an unconditional dense 2-pass separable 9x9 Gaussian blur in pure JAX.

    Supports 2D ``[H, W]``, 3D ``[H, W, C]``, and 4D ``[B, H, W, C]`` float32 inputs.
    ``sigma == 0.0`` reduces cleanly to the exact identity Dirac kernel.
    """
    if padding not in ("REFLECT", "SYMMETRIC", "CONSTANT"):
        raise ValueError(
            f"Unsupported `padding`: {padding!r}. "
            "Expected 'REFLECT', 'SYMMETRIC', or 'CONSTANT'."
        )
    arr = jnp.asarray(image, dtype=jnp.float32)
    if arr.ndim == 2:
        blurred = _gaussian_blur_9x9_hwc(
            arr[..., None], sigma, padding=padding, constant_values=constant_values
        )
        return blurred[..., 0]
    if arr.ndim == 3:
        return _gaussian_blur_9x9_hwc(
            arr, sigma, padding=padding, constant_values=constant_values
        )
    if arr.ndim == 4:
        sigma_arr = jnp.asarray(sigma, dtype=jnp.float32)
        if sigma_arr.ndim == 0:
            return jax.vmap(
                lambda x: _gaussian_blur_9x9_hwc(
                    x, sigma_arr, padding=padding, constant_values=constant_values
                )
            )(arr)
        if sigma_arr.ndim == 1 and sigma_arr.shape[0] == arr.shape[0]:
            return jax.vmap(
                lambda x, s: _gaussian_blur_9x9_hwc(
                    x, s, padding=padding, constant_values=constant_values
                )
            )(arr, sigma_arr)
        raise ValueError(
            f"`sigma` for 4D input must be scalar or shape ({arr.shape[0]},), "
            f"got shape {sigma_arr.shape}."
        )
    raise ValueError(
        f"Expected 2D [H, W], 3D [H, W, C], or 4D [B, H, W, C] image; got shape {arr.shape}."
    )


def _color_jitter_single(
    image: jax.Array,
    sample_key: jax.Array,
    *,
    brightness: float,
    contrast: float,
    saturation: float,
    hue: float,
    probability: float,
) -> jax.Array:
    img = jnp.asarray(image, dtype=jnp.float32)
    if probability <= 0.0 or (
        brightness <= 0.0 and contrast <= 0.0 and saturation <= 0.0 and hue <= 0.0
    ):
        return img

    k_gate, k_b, k_c, k_s, k_h = jax.random.split(sample_key, 5)
    should_apply = jax.random.uniform(k_gate, (), dtype=jnp.float32) < jnp.float32(
        probability
    )

    out = img
    if brightness > 0.0:
        b_factor = jax.random.uniform(
            k_b,
            (),
            dtype=jnp.float32,
            minval=max(0.0, 1.0 - brightness),
            maxval=1.0 + brightness,
        )
        out = adjust_brightness(out, b_factor)
    if contrast > 0.0:
        c_factor = jax.random.uniform(
            k_c,
            (),
            dtype=jnp.float32,
            minval=max(0.0, 1.0 - contrast),
            maxval=1.0 + contrast,
        )
        out = adjust_contrast(out, c_factor)
    if saturation > 0.0:
        s_factor = jax.random.uniform(
            k_s,
            (),
            dtype=jnp.float32,
            minval=max(0.0, 1.0 - saturation),
            maxval=1.0 + saturation,
        )
        out = adjust_saturation(out, s_factor)
    if hue > 0.0:
        h_delta = jax.random.uniform(
            k_h, (), dtype=jnp.float32, minval=-hue, maxval=hue
        )
        out = adjust_hue(out, h_delta)

    return jnp.where(should_apply, out, img)


def _apply_per_sample_images(
    images: jax.Array,
    sample_keys: jax.Array,
    fn_hwc: Any,
) -> jax.Array:
    arr = jnp.asarray(images, dtype=jnp.float32)
    if arr.ndim == 4:
        return jax.vmap(fn_hwc)(arr, sample_keys)
    if arr.ndim == 5:
        num_views = arr.shape[1]

        def _per_sample_views(views: jax.Array, k: jax.Array) -> jax.Array:
            view_keys = jax.random.split(k, num_views)
            return jax.vmap(fn_hwc)(views, view_keys)

        return jax.vmap(_per_sample_views)(arr, sample_keys)
    raise ValueError(
        f"Expected 4D [B, H, W, 3] or 5D [B, K, H, W, 3] image batch, got shape {arr.shape}."
    )


@dataclass(frozen=True)
class ColorJitterOp:
    """Per-sample ``[0, 1]`` float32 ColorJitter ``DeviceOp``."""

    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    hue: float = 0.0
    probability: float = 1.0
    keys: tuple[str, ...] = ("image",)
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        b, c, s, h, p = _validate_photometric_params(
            brightness=self.brightness,
            contrast=self.contrast,
            saturation=self.saturation,
            hue=self.hue,
            probability=self.probability,
        )
        object.__setattr__(self, "brightness", b)
        object.__setattr__(self, "contrast", c)
        object.__setattr__(self, "saturation", s)
        object.__setattr__(self, "hue", h)
        object.__setattr__(self, "probability", p)
        object.__setattr__(self, "keys", _validate_keys(self.keys))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        present = [k for k in self.keys if k in batch]
        if not present:
            return dict(batch)

        batch_size = jnp.asarray(batch[present[0]]).shape[0]
        sample_keys = _resolve_sample_keys(key, batch_size, type(self).__name__)
        out = dict(batch)
        for idx, img_key in enumerate(present):
            key_stream = (
                sample_keys
                if len(present) == 1
                else jax.vmap(lambda k: jax.random.fold_in(k, jnp.uint32(idx)))(
                    sample_keys
                )
            )
            out[img_key] = _apply_per_sample_images(
                batch[img_key],
                key_stream,
                lambda x, k: _color_jitter_single(
                    x,
                    k,
                    brightness=self.brightness,
                    contrast=self.contrast,
                    saturation=self.saturation,
                    hue=self.hue,
                    probability=self.probability,
                ),
            )
        return out


@dataclass(frozen=True)
class RandomGrayscaleOp:
    """Per-sample ``[0, 1]`` float32 RandomGrayscale ``DeviceOp``."""

    probability: float = 0.2
    keys: tuple[str, ...] = ("image",)
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "probability", _validate_probability(self.probability))
        object.__setattr__(self, "keys", _validate_keys(self.keys))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        present = [k for k in self.keys if k in batch]
        if not present:
            return dict(batch)

        batch_size = jnp.asarray(batch[present[0]]).shape[0]
        sample_keys = _resolve_sample_keys(key, batch_size, type(self).__name__)
        prob = jnp.float32(self.probability)

        def _single(img: jax.Array, k: jax.Array) -> jax.Array:
            apply_gray = jax.random.uniform(k, (), dtype=jnp.float32) < prob
            return jnp.where(apply_gray, rgb_to_grayscale_3ch(img), img)

        out = dict(batch)
        for idx, img_key in enumerate(present):
            key_stream = (
                sample_keys
                if len(present) == 1
                else jax.vmap(lambda k: jax.random.fold_in(k, jnp.uint32(idx)))(
                    sample_keys
                )
            )
            out[img_key] = _apply_per_sample_images(batch[img_key], key_stream, _single)
        return out


@dataclass(frozen=True)
class SolarizeOp:
    """Per-sample ``[0, 1]`` float32 Solarize ``DeviceOp``."""

    threshold: float = 0.5
    probability: float = 0.2
    keys: tuple[str, ...] = ("image",)
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not math.isfinite(self.threshold)
            or not (0.0 <= float(self.threshold) <= 1.0)
        ):
            raise ValueError(
                f"`threshold` must be a finite float in [0, 1], got {self.threshold!r}."
            )
        object.__setattr__(self, "threshold", float(self.threshold))
        object.__setattr__(self, "probability", _validate_probability(self.probability))
        object.__setattr__(self, "keys", _validate_keys(self.keys))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        present = [k for k in self.keys if k in batch]
        if not present:
            return dict(batch)

        batch_size = jnp.asarray(batch[present[0]]).shape[0]
        sample_keys = _resolve_sample_keys(key, batch_size, type(self).__name__)
        prob = jnp.float32(self.probability)
        thresh = jnp.float32(self.threshold)

        def _single(img: jax.Array, k: jax.Array) -> jax.Array:
            apply_sol = jax.random.uniform(k, (), dtype=jnp.float32) < prob
            return jnp.where(apply_sol, solarize_image(img, thresh), img)

        out = dict(batch)
        for idx, img_key in enumerate(present):
            key_stream = (
                sample_keys
                if len(present) == 1
                else jax.vmap(lambda k: jax.random.fold_in(k, jnp.uint32(idx)))(
                    sample_keys
                )
            )
            out[img_key] = _apply_per_sample_images(batch[img_key], key_stream, _single)
        return out


@dataclass(frozen=True)
class GaussianBlur9x9Op:
    """Per-sample unconditional dense 2-pass separable 9x9 Gaussian blur ``DeviceOp``."""

    sigma_range: tuple[float, float] = (0.1, 2.0)
    probability: float = 0.5
    padding: PadMode = "REFLECT"
    keys: tuple[str, ...] = ("image",)
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigma_range", _validate_sigma_range(self.sigma_range))
        object.__setattr__(self, "probability", _validate_probability(self.probability))
        if self.padding not in ("REFLECT", "SYMMETRIC", "CONSTANT"):
            raise ValueError(
                f"Unsupported `padding`: {self.padding!r}. "
                "Expected 'REFLECT', 'SYMMETRIC', or 'CONSTANT'."
            )
        object.__setattr__(self, "keys", _validate_keys(self.keys))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        present = [k for k in self.keys if k in batch]
        if not present:
            return dict(batch)

        batch_size = jnp.asarray(batch[present[0]]).shape[0]
        sample_keys = _resolve_sample_keys(key, batch_size, type(self).__name__)
        prob = jnp.float32(self.probability)
        lo, hi = self.sigma_range

        def _single(img: jax.Array, k: jax.Array) -> jax.Array:
            k_gate, k_sigma = jax.random.split(k)
            should_blur = jax.random.uniform(k_gate, (), dtype=jnp.float32) < prob
            sigma = (
                jnp.float32(lo)
                if lo == hi
                else jax.random.uniform(
                    k_sigma, (), dtype=jnp.float32, minval=lo, maxval=hi
                )
            )
            blurred = _gaussian_blur_9x9_hwc(img, sigma, padding=self.padding)
            return jnp.where(should_blur, blurred, img)

        out = dict(batch)
        for idx, img_key in enumerate(present):
            key_stream = (
                sample_keys
                if len(present) == 1
                else jax.vmap(lambda k: jax.random.fold_in(k, jnp.uint32(idx)))(
                    sample_keys
                )
            )
            out[img_key] = _apply_per_sample_images(batch[img_key], key_stream, _single)
        return out


@dataclass(frozen=True)
class DINOv2PhotometricOp:
    """Asymmetric multi-crop ``[0, 1]`` float32 DINOv2 photometric ``DeviceOp``.

    Applies ``ColorJitter -> RandomGrayscale -> 9x9 GaussianBlur -> Solarize``
    independently to each crop of ``global_crops: [B, n_global, H, W, 3]`` (using
    per-crop ``global_blur_probs`` / ``global_solarize_probs``) and optionally
    ``local_crops: [B, n_local, h, w, 3]``.
    """

    brightness: float = 0.4
    contrast: float = 0.4
    saturation: float = 0.2
    hue: float = 0.1
    color_jitter_prob: float = 0.8
    grayscale_prob: float = 0.2
    global_blur_probs: tuple[float, ...] = (1.0, 0.1)
    local_blur_prob: float = 0.5
    global_solarize_probs: tuple[float, ...] = (0.0, 0.2)
    local_solarize_prob: float = 0.0
    blur_sigma_range: tuple[float, float] = (0.1, 2.0)
    solarize_threshold: float = 0.5
    global_key: str = "global_crops"
    local_key: str = "local_crops"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        b, c, s, h, p_cj = _validate_photometric_params(
            brightness=self.brightness,
            contrast=self.contrast,
            saturation=self.saturation,
            hue=self.hue,
            probability=self.color_jitter_prob,
        )
        object.__setattr__(self, "brightness", b)
        object.__setattr__(self, "contrast", c)
        object.__setattr__(self, "saturation", s)
        object.__setattr__(self, "hue", h)
        object.__setattr__(self, "color_jitter_prob", p_cj)
        object.__setattr__(
            self,
            "grayscale_prob",
            _validate_probability(self.grayscale_prob, name="grayscale_prob"),
        )
        object.__setattr__(
            self,
            "global_blur_probs",
            _validate_prob_tuple(self.global_blur_probs, name="global_blur_probs"),
        )
        object.__setattr__(
            self,
            "local_blur_prob",
            _validate_probability(self.local_blur_prob, name="local_blur_prob"),
        )
        object.__setattr__(
            self,
            "global_solarize_probs",
            _validate_prob_tuple(
                self.global_solarize_probs, name="global_solarize_probs"
            ),
        )
        object.__setattr__(
            self,
            "local_solarize_prob",
            _validate_probability(self.local_solarize_prob, name="local_solarize_prob"),
        )
        object.__setattr__(
            self, "blur_sigma_range", _validate_sigma_range(self.blur_sigma_range)
        )
        if (
            isinstance(self.solarize_threshold, bool)
            or not isinstance(self.solarize_threshold, (int, float))
            or not math.isfinite(self.solarize_threshold)
            or not (0.0 <= float(self.solarize_threshold) <= 1.0)
        ):
            raise ValueError(
                f"`solarize_threshold` must be in [0, 1], got {self.solarize_threshold!r}."
            )
        object.__setattr__(self, "solarize_threshold", float(self.solarize_threshold))

    def _transform_crop(
        self,
        crop: jax.Array,
        crop_key: jax.Array,
        blur_prob: jax.Array,
        solarize_prob: jax.Array,
    ) -> jax.Array:
        k_cj, k_gray, k_blur_gate, k_sigma, k_sol = jax.random.split(crop_key, 5)
        img = _color_jitter_single(
            crop,
            k_cj,
            brightness=self.brightness,
            contrast=self.contrast,
            saturation=self.saturation,
            hue=self.hue,
            probability=self.color_jitter_prob,
        )

        should_gray = jax.random.uniform(k_gray, (), dtype=jnp.float32) < jnp.float32(
            self.grayscale_prob
        )
        img = jnp.where(should_gray, rgb_to_grayscale_3ch(img), img)

        should_blur = jax.random.uniform(k_blur_gate, (), dtype=jnp.float32) < blur_prob
        lo, hi = self.blur_sigma_range
        sigma = (
            jnp.float32(lo)
            if lo == hi
            else jax.random.uniform(
                k_sigma, (), dtype=jnp.float32, minval=lo, maxval=hi
            )
        )
        blurred = _gaussian_blur_9x9_hwc(img, sigma, padding="REFLECT")
        img = jnp.where(should_blur, blurred, img)

        should_sol = jax.random.uniform(k_sol, (), dtype=jnp.float32) < solarize_prob
        solarized = solarize_image(img, jnp.float32(self.solarize_threshold))
        return jnp.where(should_sol, solarized, img)

    def _resolve_crop_probs(
        self,
        probs: tuple[float, ...],
        n_crops: int,
        name: str,
    ) -> jax.Array:
        if len(probs) == n_crops:
            return jnp.asarray(probs, dtype=jnp.float32)
        if len(probs) == 1:
            return jnp.full((n_crops,), probs[0], dtype=jnp.float32)
        raise ValueError(
            f"`{name}` length ({len(probs)}) must be 1 or match crop count ({n_crops})."
        )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        has_global = self.global_key in batch
        has_local = self.local_key in batch
        if not has_global and not has_local:
            return dict(batch)

        ref = batch[self.global_key] if has_global else batch[self.local_key]
        batch_size = jnp.asarray(ref).shape[0]
        sample_keys = _resolve_sample_keys(key, batch_size, type(self).__name__)
        split_keys = jax.vmap(lambda k: jax.random.split(k, 2))(sample_keys)
        global_keys = split_keys[:, 0]
        local_keys = split_keys[:, 1]

        out = dict(batch)

        if has_global:
            g_crops = jnp.asarray(batch[self.global_key], dtype=jnp.float32)
            if g_crops.ndim != 5:
                raise ValueError(
                    f"`{self.global_key}` must have shape [B, n_global, H, W, 3], "
                    f"got {g_crops.shape}."
                )
            n_global = g_crops.shape[1]
            g_blur = self._resolve_crop_probs(
                self.global_blur_probs, n_global, "global_blur_probs"
            )
            g_sol = self._resolve_crop_probs(
                self.global_solarize_probs, n_global, "global_solarize_probs"
            )

            def _apply_global(crops: jax.Array, k: jax.Array) -> jax.Array:
                crop_keys = jax.random.split(k, n_global)
                return jax.vmap(self._transform_crop)(crops, crop_keys, g_blur, g_sol)

            out[self.global_key] = jax.vmap(_apply_global)(g_crops, global_keys)

        if has_local:
            l_crops = jnp.asarray(batch[self.local_key], dtype=jnp.float32)
            if l_crops.ndim != 5:
                raise ValueError(
                    f"`{self.local_key}` must have shape [B, n_local, H, W, 3], "
                    f"got {l_crops.shape}."
                )
            n_local = l_crops.shape[1]
            l_blur = jnp.full((n_local,), self.local_blur_prob, dtype=jnp.float32)
            l_sol = jnp.full((n_local,), self.local_solarize_prob, dtype=jnp.float32)

            def _apply_local(crops: jax.Array, k: jax.Array) -> jax.Array:
                crop_keys = jax.random.split(k, n_local)
                return jax.vmap(self._transform_crop)(crops, crop_keys, l_blur, l_sol)

            out[self.local_key] = jax.vmap(_apply_local)(l_crops, local_keys)

        return out


@dataclass(frozen=True)
class PhotometricDistortionOp:
    """Per-sample ``[0, 1]`` float32 photometric distortion with optional valid-mask support.

    Independently gates brightness, contrast, saturation, and hue with ``probability`` and
    randomizes whether contrast runs before or after saturation+hue. When
    ``source_valid_mask`` is present in the batch, contrast computes luminance mean solely
    over valid pixels and restores exact ``image_pad_value / 255.0`` (or original border
    pixels) on invalid pixels under ``image_pad_mode == "CONSTANT"``.
    """

    brightness: float = 32.0 / 255.0
    contrast: float = 0.5
    saturation: float = 0.5
    hue: float = 0.05
    probability: float = 0.5
    image_pad_mode: PadMode = "CONSTANT"
    image_pad_value: tuple[float, ...] | float | None = None
    source_valid_mask_key: str = "source_valid_mask"
    keys: tuple[str, ...] = ("image",)
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        b, c, s, h, p = _validate_photometric_params(
            brightness=self.brightness,
            contrast=self.contrast,
            saturation=self.saturation,
            hue=self.hue,
            probability=self.probability,
        )
        object.__setattr__(self, "brightness", b)
        object.__setattr__(self, "contrast", c)
        object.__setattr__(self, "saturation", s)
        object.__setattr__(self, "hue", h)
        object.__setattr__(self, "probability", p)
        if self.image_pad_mode not in ("CONSTANT", "REFLECT", "SYMMETRIC"):
            raise ValueError(
                f"Unsupported `image_pad_mode`: {self.image_pad_mode!r}. "
                "Expected 'CONSTANT', 'REFLECT', or 'SYMMETRIC'."
            )
        object.__setattr__(
            self, "image_pad_value", _validate_pad_value(self.image_pad_value)
        )
        object.__setattr__(self, "keys", _validate_keys(self.keys))

    def _restore_constant_padding(
        self,
        out: jax.Array,
        orig: jax.Array,
        source_valid_mask: jax.Array | None,
    ) -> jax.Array:
        if source_valid_mask is not None and self.image_pad_mode == "CONSTANT":
            valid = jnp.asarray(source_valid_mask, dtype=jnp.bool_)
            if valid.ndim == 2:
                valid = valid[..., None]
            elif valid.ndim != 3 or valid.shape[-1] != 1:
                raise ValueError(
                    "`source_valid_mask` must have shape [H, W] or [H, W, 1]; "
                    f"got {valid.shape}."
                )
            if self.image_pad_value is not None:
                pad_fill = jnp.asarray(
                    self.image_pad_value, dtype=jnp.float32
                ) / jnp.float32(255.0)
                return jnp.where(valid, out, pad_fill)
            return jnp.where(valid, out, orig)
        return out

    def _distort_single(
        self,
        image: jax.Array,
        sample_key: jax.Array,
        source_valid_mask: jax.Array | None,
    ) -> jax.Array:
        orig = jnp.asarray(image, dtype=jnp.float32)
        if self.probability <= 0.0:
            return self._restore_constant_padding(orig, orig, source_valid_mask)

        subkeys = jax.random.split(sample_key, 9)
        prob = jnp.float32(self.probability)
        gate_b = jax.random.uniform(subkeys[0], (), dtype=jnp.float32) < prob
        gate_c = jax.random.uniform(subkeys[1], (), dtype=jnp.float32) < prob
        gate_s = jax.random.uniform(subkeys[2], (), dtype=jnp.float32) < prob
        gate_h = jax.random.uniform(subkeys[3], (), dtype=jnp.float32) < prob

        f_b = (
            jax.random.uniform(
                subkeys[4],
                (),
                dtype=jnp.float32,
                minval=max(0.0, 1.0 - self.brightness),
                maxval=1.0 + self.brightness,
            )
            if self.brightness > 0.0
            else jnp.float32(1.0)
        )
        f_c = (
            jax.random.uniform(
                subkeys[5],
                (),
                dtype=jnp.float32,
                minval=max(0.0, 1.0 - self.contrast),
                maxval=1.0 + self.contrast,
            )
            if self.contrast > 0.0
            else jnp.float32(1.0)
        )
        f_s = (
            jax.random.uniform(
                subkeys[6],
                (),
                dtype=jnp.float32,
                minval=max(0.0, 1.0 - self.saturation),
                maxval=1.0 + self.saturation,
            )
            if self.saturation > 0.0
            else jnp.float32(1.0)
        )
        h_delta = (
            jax.random.uniform(
                subkeys[7], (), dtype=jnp.float32, minval=-self.hue, maxval=self.hue
            )
            if self.hue > 0.0
            else jnp.float32(0.0)
        )
        contrast_first = jax.random.uniform(
            subkeys[8], (), dtype=jnp.float32
        ) < jnp.float32(0.5)

        img = jnp.where(gate_b, adjust_brightness(orig, f_b), orig)

        def _apply_contrast(x: jax.Array) -> jax.Array:
            return jnp.where(
                gate_c,
                adjust_contrast(x, f_c, source_valid_mask=source_valid_mask),
                x,
            )

        def _apply_sat_hue(x: jax.Array) -> jax.Array:
            x = jnp.where(gate_s, adjust_saturation(x, f_s), x)
            return jnp.where(gate_h, adjust_hue(x, h_delta), x)

        branch_c_first = _apply_sat_hue(_apply_contrast(img))
        branch_color_first = _apply_contrast(_apply_sat_hue(img))
        out = jnp.where(contrast_first, branch_c_first, branch_color_first)

        return self._restore_constant_padding(out, orig, source_valid_mask)

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        present = [k for k in self.keys if k in batch]
        if not present:
            return dict(batch)

        batch_size = jnp.asarray(batch[present[0]]).shape[0]
        sample_keys = _resolve_sample_keys(key, batch_size, type(self).__name__)
        valid_mask = batch.get(self.source_valid_mask_key)

        out = dict(batch)
        for idx, img_key in enumerate(present):
            key_stream = (
                sample_keys
                if len(present) == 1
                else jax.vmap(lambda k: jax.random.fold_in(k, jnp.uint32(idx)))(
                    sample_keys
                )
            )
            arr = jnp.asarray(batch[img_key], dtype=jnp.float32)
            if arr.ndim != 4:
                raise ValueError(
                    f"PhotometricDistortionOp expects 4D [B, H, W, 3] input, got shape {arr.shape}."
                )
            if valid_mask is None:
                out[img_key] = jax.vmap(lambda x, k: self._distort_single(x, k, None))(
                    arr, key_stream
                )
            else:
                mask_arr = jnp.asarray(valid_mask, dtype=jnp.bool_)
                out[img_key] = jax.vmap(self._distort_single)(arr, key_stream, mask_arr)
        return out


__all__ = [
    "ColorJitterOp",
    "DINOv2PhotometricOp",
    "GaussianBlur9x9Op",
    "PhotometricDistortionOp",
    "RandomGrayscaleOp",
    "SolarizeOp",
    "adjust_brightness",
    "adjust_contrast",
    "adjust_hue",
    "adjust_saturation",
    "gaussian_blur_9x9",
    "hsv_to_rgb",
    "rgb_to_grayscale_3ch",
    "rgb_to_hsv",
    "solarize_image",
]
