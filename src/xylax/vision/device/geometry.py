"""Pure-JAX static-shape dense geometry helpers."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp


def _validate_canvas_size(canvas_size: Sequence[int]) -> tuple[int, int]:
    if (
        isinstance(canvas_size, (str, bytes))
        or not isinstance(canvas_size, Sequence)
        or len(canvas_size) != 2
    ):
        raise ValueError(
            f"`canvas_size` must be a (height, width) pair of positive integers, got {canvas_size!r}."
        )
    height, width = canvas_size[0], canvas_size[1]
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height <= 0
        or width <= 0
    ):
        raise ValueError(
            f"`canvas_size` dimensions must be positive integers, got {canvas_size!r}."
        )
    return int(height), int(width)


def upsample_logits_to_canvas(
    logits: jax.Array,
    canvas_size: tuple[int, int],
    *,
    channels_first: bool = False,
    method: str = "bilinear",
    antialias: bool = False,
) -> jax.Array:
    """Bilinearly upsample dense logits to a static ``(canvas_h, canvas_w)`` canvas.

    Supports 3D (``[H, W, C]`` or ``[C, H, W]``) and 4D (``[B, H, W, C]`` or
    ``[B, C, H, W]``) floating-point tensors. Using static Python-integer ``canvas_size``
    keeps XLA shapes fixed across batches with zero recompilations and zero cross-device
    collectives. Defaults to ``method="bilinear"``, ``antialias=False`` to match
    half-pixel-center bilinear resampling (OpenCV ``INTER_LINEAR`` / TF ``ResizeBilinear``).
    """
    canvas_h, canvas_w = _validate_canvas_size(canvas_size)
    if not isinstance(channels_first, bool):
        raise TypeError("`channels_first` must be a bool.")
    if not isinstance(antialias, bool):
        raise TypeError("`antialias` must be a bool.")
    if not isinstance(method, str) or not method:
        raise ValueError(f"`method` must be a non-empty string, got {method!r}.")

    arr = jnp.asarray(logits)
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        raise TypeError(
            f"`logits` must have a floating-point dtype; upsample before argmax (got {arr.dtype})."
        )
    if arr.ndim not in (3, 4):
        raise ValueError(
            "`logits` must be 3D ([H, W, C] / [C, H, W]) or 4D ([B, H, W, C] / [B, C, H, W]); "
            f"got shape {arr.shape}."
        )
    if any(dim <= 0 for dim in arr.shape):
        raise ValueError(
            f"`logits` dimensions must all be positive, got shape {arr.shape}."
        )

    if arr.ndim == 3:
        target_shape: tuple[int, ...] = (
            (arr.shape[0], canvas_h, canvas_w)
            if channels_first
            else (canvas_h, canvas_w, arr.shape[2])
        )
    else:
        target_shape = (
            (arr.shape[0], arr.shape[1], canvas_h, canvas_w)
            if channels_first
            else (arr.shape[0], canvas_h, canvas_w, arr.shape[3])
        )

    if arr.shape == target_shape:
        return arr
    return jax.image.resize(arr, target_shape, method=method, antialias=antialias)


__all__ = [
    "upsample_logits_to_canvas",
]
