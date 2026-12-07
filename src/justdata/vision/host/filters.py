"""Pure NumPy + OpenCV 2D spatial filters (JAX-, TensorFlow-, and SciPy-free).

``gaussian_blur_hwc`` and ``correlate_hwc`` keep the spatial size of their input
and pad with reflect-101 borders, matching v1 ``justdata.vision.filters`` semantics
without TensorFlow. ``depthwise_hwc`` is a VALID correlation: callers pre-pad
(``reflect_pad_hwc`` or a constant ``np.pad``) to choose the border.
``gaussian_filter2d`` keeps shape and dtype and takes its padding mode explicitly.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any, get_args

import cv2
import numpy as np

from justdata.vision.specs import PadMode


def reflect_indices(length: int, radius: int) -> np.ndarray:
    """Return ``int32`` gather indices padding an axis by ``radius`` with reflect-101 borders.

    Radii larger than the axis keep reflecting, and a single-pixel axis repeats
    its only pixel.
    """
    length = int(length)
    radius = int(radius)
    if length <= 0:
        raise ValueError(f"length must be positive; got {length}.")
    if radius < 0:
        raise ValueError(f"radius must be non-negative; got {radius}.")
    if length == 1:
        return np.zeros((length + 2 * radius,), dtype=np.int32)
    positions = np.arange(-radius, length + radius, dtype=np.int32)
    period = 2 * (length - 1)
    reflected = np.mod(positions, period)
    return np.where(reflected < length, reflected, period - reflected).astype(
        np.int32, copy=False
    )


def reflect_pad_hwc(
    image: np.ndarray,
    radius_y: int,
    radius_x: int,
) -> np.ndarray:
    """Pad an ``[H, W, C]`` array with reflect-101 borders along spatial axes."""
    arr = np.asarray(image)
    if arr.ndim != 3:
        raise ValueError(
            f"reflect_pad_hwc expects a 3D [H, W, C] array; got {arr.shape}."
        )
    y_indices = reflect_indices(int(arr.shape[0]), radius_y)
    x_indices = reflect_indices(int(arr.shape[1]), radius_x)
    return np.ascontiguousarray(arr[y_indices][:, x_indices])


def gaussian_kernel_1d(sigma: float) -> tuple[np.ndarray, int]:
    """Return a float32 Gaussian kernel of radius ``ceil(3 * sigma)`` summing to one."""
    sigma_f = float(sigma)
    if sigma_f <= 0.0:
        raise ValueError(f"sigma must be positive; got {sigma_f}.")
    radius = int(math.ceil(3.0 * sigma_f))
    positions = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-np.square(positions) / (2.0 * (sigma_f**2))).astype(np.float32)
    kernel /= float(np.sum(kernel))
    return kernel, radius


def _valid_filter2d_hwc(image: np.ndarray, kernel_2d: np.ndarray) -> np.ndarray:
    """Correlate ``[H, W, C]`` float32/float64 array with ``[kh, kw]`` kernel (VALID)."""
    arr = np.ascontiguousarray(image)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D [H, W, C] array; got shape {arr.shape}.")
    k = np.ascontiguousarray(kernel_2d, dtype=arr.dtype)
    if k.ndim != 2:
        raise ValueError(f"Expected 2D [kh, kw] kernel; got shape {k.shape}.")

    h, w, c = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    kh, kw = int(k.shape[0]), int(k.shape[1])
    out_h = h - kh + 1
    out_w = w - kw + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError(
            f"Kernel shape {(kh, kw)} exceeds input spatial shape {(h, w)}."
        )

    # cv2.filter2D computes correlation: out[y, x] = sum_{i,j} k[i, j] * arr[y + i, x + j]
    # when anchor=(0, 0). Preserve trailing channel axis when C == 1.
    full = cv2.filter2D(
        arr,
        ddepth=-1,
        kernel=k,
        anchor=(0, 0),
        borderType=cv2.BORDER_CONSTANT,
    )
    if full.ndim == 2:
        full = full[..., np.newaxis]
    return np.ascontiguousarray(full[:out_h, :out_w, :c])


def depthwise_hwc(image: np.ndarray, kernel_2d: np.ndarray) -> np.ndarray:
    """Apply one 2D kernel to every channel of ``[H, W, C]`` without padding (VALID)."""
    arr = np.asarray(image, dtype=np.float32)
    k = np.asarray(kernel_2d, dtype=np.float32)
    return _valid_filter2d_hwc(arr, k)


def gaussian_blur_hwc(
    image: np.ndarray,
    sigma_y: float,
    sigma_x: float,
) -> np.ndarray:
    """Separable, possibly anisotropic Gaussian blur; a zero sigma leaves that axis."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(
            f"gaussian_blur_hwc expects a 3D [H, W, C] array; got shape {arr.shape}."
        )
    sy = float(sigma_y)
    sx = float(sigma_x)
    out = arr
    if sy > 0.0:
        ky, ry = gaussian_kernel_1d(sy)
        padded = reflect_pad_hwc(out, ry, 0)
        out = _valid_filter2d_hwc(padded, ky[:, np.newaxis])
    if sx > 0.0:
        kx, rx = gaussian_kernel_1d(sx)
        padded = reflect_pad_hwc(out, 0, rx)
        out = _valid_filter2d_hwc(padded, kx[np.newaxis, :])
    return np.ascontiguousarray(out, dtype=np.float32)


def correlate_hwc(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlate each channel with an odd-sized ``[kh, kw]`` kernel via 2D real FFT.

    ``out[y, x] = sum(kernel[i, j] * image[y + i - kh // 2, x + j - kw // 2])``.
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(
            f"correlate_hwc expects a 3D [H, W, C] array; got shape {arr.shape}."
        )
    k = np.asarray(kernel, dtype=np.float32)
    if k.ndim != 2:
        raise ValueError(
            f"correlate_hwc expects a 2D [kh, kw] kernel; got shape {k.shape}."
        )
    height, width = int(arr.shape[0]), int(arr.shape[1])
    kh, kw = int(k.shape[0]), int(k.shape[1])
    padded = reflect_pad_hwc(arr, kh // 2, kw // 2)
    pad_h, pad_w = int(padded.shape[0]), int(padded.shape[1])

    channels_first = np.transpose(padded, (2, 0, 1))
    image_spectrum = np.fft.rfft2(channels_first, s=(pad_h, pad_w))
    flipped = k[::-1, ::-1]
    kernel_spectrum = np.fft.rfft2(flipped, s=(pad_h, pad_w))
    full = np.fft.irfft2(image_spectrum * kernel_spectrum, s=(pad_h, pad_w))
    valid = full[:, kh - 1 : kh - 1 + height, kw - 1 : kw - 1 + width]
    return np.ascontiguousarray(np.transpose(valid, (1, 2, 0)), dtype=np.float32)


def splat_points(
    points_yx: np.ndarray,
    weights: np.ndarray,
    size: tuple[int, int] | Sequence[int],
) -> np.ndarray:
    """Bilinearly splat weighted points into an ``[H, W]`` float32 pixel-center grid.

    Contributions that fall outside the grid are dropped.
    """
    pts = np.asarray(points_yx, dtype=np.float32)
    wts = np.asarray(weights, dtype=np.float32)
    if len(size) != 2:
        raise ValueError(f"size must have length 2; got {size!r}.")
    height, width = int(size[0]), int(size[1])
    grid = np.zeros((height, width), dtype=np.float32)
    if pts.size == 0:
        return grid

    top_left = np.floor(pts)
    fraction = pts - top_left
    base = top_left.astype(np.int32)
    for dy in (0, 1):
        wy = fraction[:, 0] if dy else 1.0 - fraction[:, 0]
        ys = base[:, 0] + dy
        for dx in (0, 1):
            wx = fraction[:, 1] if dx else 1.0 - fraction[:, 1]
            xs = base[:, 1] + dx
            inside = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
            if np.any(inside):
                np.add.at(
                    grid,
                    (ys[inside], xs[inside]),
                    wts[inside] * wy[inside] * wx[inside],
                )
    return grid


def _softmax_gaussian_kernel_1d(
    size: int, sigma: float, dtype: np.dtype[Any]
) -> np.ndarray:
    """Compute a 1D softmax-normalized Gaussian kernel matching v1 ``gaussian_filter2d``."""
    x = np.arange(-size // 2 + 1, size // 2 + 1, dtype=dtype)
    if sigma == 0.0:
        return np.full_like(x, np.nan)
    logits = -(x**2) / (2.0 * (sigma**2))
    logits = logits - np.max(logits)
    weights = np.exp(logits)
    return (weights / np.sum(weights)).astype(dtype, copy=False)


def _pad_4d(
    image: np.ndarray,
    filter_shape: tuple[int, int],
    pad_mode: str,
    constant_values: int | float,
) -> np.ndarray:
    mode_upper = pad_mode.upper()
    if mode_upper not in get_args(PadMode):
        raise ValueError(
            'padding should be one of "REFLECT", "CONSTANT", or "SYMMETRIC".'
        )
    fh, fw = filter_shape
    pad_top = (fh - 1) // 2
    pad_bottom = fh - 1 - pad_top
    pad_left = (fw - 1) // 2
    pad_right = fw - 1 - pad_left
    paddings = ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
    if mode_upper == "CONSTANT":
        return np.pad(image, paddings, mode="constant", constant_values=constant_values)
    if mode_upper == "REFLECT":
        return np.pad(image, paddings, mode="reflect")
    return np.pad(image, paddings, mode="symmetric")


def gaussian_filter2d(
    image: np.ndarray,
    filter_shape: int | tuple[int, int] = 3,
    sigma: float | tuple[float, float] = 1.0,
    padding: PadMode = "REFLECT",
    constant_values: int | float = 0,
) -> np.ndarray:
    """Apply 2D Gaussian filtering to 2D ``[H, W]``, 3D ``[H, W, C]``, or 4D ``[N, H, W, C]`` arrays.

    Preserves input shape and dtype (including float64 precision and uint8 truncation)
    and supports ``REFLECT``, ``SYMMETRIC``, and ``CONSTANT`` padding modes.
    """
    arr = np.asarray(image)
    if arr.ndim not in (2, 3, 4):
        raise ValueError(
            f"gaussian_filter2d expects a 2D, 3D, or 4D array; got shape {arr.shape}."
        )

    if isinstance(filter_shape, int):
        fh = fw = int(filter_shape)
    else:
        fh, fw = int(filter_shape[0]), int(filter_shape[1])
    if fh <= 0 or fw <= 0:
        raise ValueError(f"filter_shape must be positive; got {(fh, fw)}.")

    if isinstance(sigma, (int, float)):
        sigma_h = sigma_w = float(sigma)
    else:
        sigma_h, sigma_w = float(sigma[0]), float(sigma[1])
    if sigma_h < 0.0:
        raise ValueError(f"sigma_h must be >= 0; got {sigma_h}.")
    if sigma_w < 0.0:
        raise ValueError(f"sigma_w must be >= 0; got {sigma_w}.")

    orig_ndim = arr.ndim
    orig_dtype = arr.dtype

    if orig_ndim == 2:
        work = arr[np.newaxis, :, :, np.newaxis]
    elif orig_ndim == 3:
        work = arr[np.newaxis, :, :, :]
    else:
        work = arr

    work_dtype = (
        orig_dtype if np.issubdtype(orig_dtype, np.floating) else np.dtype(np.float32)
    )
    work = work.astype(work_dtype, copy=False)

    kh = _softmax_gaussian_kernel_1d(fh, sigma_h, work_dtype)
    kw = _softmax_gaussian_kernel_1d(fw, sigma_w, work_dtype)
    if not (np.all(np.isfinite(kh)) and np.all(np.isfinite(kw))):
        out = np.full_like(work, np.nan)
    else:
        padded = _pad_4d(work, (fh, fw), padding, constant_values)
        kernel_2d = np.outer(kh, kw).astype(work_dtype, copy=False)
        out = np.empty_like(work)
        for batch_idx in range(int(padded.shape[0])):
            out[batch_idx] = _valid_filter2d_hwc(padded[batch_idx], kernel_2d)

    if orig_ndim == 2:
        out = out[0, :, :, 0]
    elif orig_ndim == 3:
        out = out[0]
    return np.ascontiguousarray(out.astype(orig_dtype, copy=False))


__all__ = [
    "correlate_hwc",
    "depthwise_hwc",
    "gaussian_blur_hwc",
    "gaussian_filter2d",
    "gaussian_kernel_1d",
    "reflect_indices",
    "reflect_pad_hwc",
    "splat_points",
]
