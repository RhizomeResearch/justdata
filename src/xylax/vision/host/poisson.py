"""Gradient-domain (Poisson) cloning that follows OpenCV's ``seamlessClone``.

Pure NumPy ``np.float64`` implementation using a type-I discrete sine transform
built on ``np.fft.rfft``: the mask's outer one-pixel ring is cleared and its
tight bounding box becomes the region of interest; the mask is eroded three
times by a 3 x 3 square; forward-difference gradients come from the masked
source inside the eroded mask and from the destination elsewhere; and the
Poisson equation is solved with the destination on the region's outer ring as
the Dirichlet boundary. The result is clipped to ``[0, 255]`` and truncated
toward zero, matching OpenCV's ``NORMAL_CLONE``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

ERODE_ITERATIONS = 3


def _dst1(values: np.ndarray) -> np.ndarray:
    """Type-I DST along the last axis: ``y_k = sum_n x_n sin(pi k n / (N + 1))``."""
    zeros = np.zeros_like(values[..., :1])
    extended = np.concatenate([zeros, values, zeros, -values[..., ::-1]], axis=-1)
    spectrum = np.fft.rfft(extended, axis=-1)
    count = values.shape[-1]
    return -np.imag(spectrum[..., 1 : count + 1]) / 2.0


def _dst1_2d(values: np.ndarray) -> np.ndarray:
    """DST-I over the last two axes of ``[C, H, W]``."""
    rows = _dst1(values)
    return np.swapaxes(_dst1(np.swapaxes(rows, -1, -2)), -1, -2)


def solve_poisson_dirichlet(
    boundary: Any,
    laplacian: Any,
) -> np.ndarray:
    """Solve ``4-neighbour Laplacian(u) = laplacian`` inside ``[C, H, W]``.

    ``boundary`` supplies the values on the outer one-pixel ring, which the
    solution keeps; ``laplacian`` is read on the interior only.
    """
    boundary_arr = np.asarray(boundary, dtype=np.float64)
    laplacian_arr = np.asarray(laplacian, dtype=np.float64)
    if boundary_arr.ndim != 3 or laplacian_arr.shape != boundary_arr.shape:
        raise ValueError(
            "boundary and laplacian must be 3D [C, H, W] arrays with matching shapes."
        )
    height, width = int(boundary_arr.shape[1]), int(boundary_arr.shape[2])
    if height < 3 or width < 3:
        return boundary_arr.copy()

    ring = np.pad(
        np.zeros((height - 2, width - 2), dtype=np.float64),
        ((1, 1), (1, 1)),
        mode="constant",
        constant_values=1.0,
    )
    ring_only = boundary_arr * ring
    ring_neighbours = (
        ring_only[:, :-2, 1:-1]
        + ring_only[:, 2:, 1:-1]
        + ring_only[:, 1:-1, :-2]
        + ring_only[:, 1:-1, 2:]
    )
    right_hand_side = laplacian_arr[:, 1:-1, 1:-1] - ring_neighbours

    inner_height = float(height - 2)
    inner_width = float(width - 2)
    ky = np.arange(1, height - 1, dtype=np.float64)
    kx = np.arange(1, width - 1, dtype=np.float64)
    eigen_y = 2.0 * np.cos(np.pi * ky / (inner_height + 1.0)) - 2.0
    eigen_x = 2.0 * np.cos(np.pi * kx / (inner_width + 1.0)) - 2.0
    eigenvalues = eigen_y[:, np.newaxis] + eigen_x[np.newaxis, :]
    spectrum = _dst1_2d(right_hand_side) / eigenvalues
    scale = 4.0 / ((inner_height + 1.0) * (inner_width + 1.0))
    interior = _dst1_2d(spectrum) * scale
    return np.ascontiguousarray(
        np.pad(interior, ((0, 0), (1, 1), (1, 1)), mode="constant") + ring_only
    )


def _forward_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``I(x + 1) - I(x)`` and ``I(y + 1) - I(y)``, zero on the last column or row."""
    gradient_x = np.pad(
        image[:, :, 1:] - image[:, :, :-1], ((0, 0), (0, 0), (0, 1)), mode="constant"
    )
    gradient_y = np.pad(
        image[:, 1:, :] - image[:, :-1, :], ((0, 0), (0, 1), (0, 0)), mode="constant"
    )
    return gradient_x, gradient_y


def _backward_divergence(
    gradient_x: np.ndarray,
    gradient_y: np.ndarray,
) -> np.ndarray:
    """``g(x) - g(x - 1)`` summed over both axes, valid on the interior."""
    divergence_x = np.pad(
        gradient_x[:, :, 1:] - gradient_x[:, :, :-1],
        ((0, 0), (0, 0), (1, 0)),
        mode="constant",
    )
    divergence_y = np.pad(
        gradient_y[:, 1:, :] - gradient_y[:, :-1, :],
        ((0, 0), (1, 0), (0, 0)),
        mode="constant",
    )
    return divergence_x + divergence_y


def _erode(mask: np.ndarray) -> np.ndarray:
    """3 x 3 erosion repeated ``ERODE_ITERATIONS`` times, zero outside the region."""
    values = np.asarray(mask, dtype=np.float64)
    height, width = int(values.shape[0]), int(values.shape[1])
    for _ in range(ERODE_ITERATIONS):
        padded = np.pad(values, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
        values = np.minimum.reduce(
            [
                padded[dy : dy + height, dx : dx + width]
                for dy in range(3)
                for dx in range(3)
            ]
        )
    return values


def clone_bounds(mask: Any) -> tuple[int, int, int, int] | None:
    """``(top, left, bottom, right)`` of the mask after clearing its outer ring."""
    mask_arr = np.asarray(mask, dtype=bool)
    inner = np.zeros_like(mask_arr, dtype=bool)
    inner[1:-1, 1:-1] = mask_arr[1:-1, 1:-1]
    inside = np.argwhere(inner)
    if inside.size == 0:
        return None
    top, left = inside.min(axis=0)
    bottom, right = inside.max(axis=0) + 1
    return int(top), int(left), int(bottom), int(right)


def clone_region(
    destination: Any,
    source: Any,
    mask: Any,
) -> np.ndarray:
    """Float64 ``[h, w, 3]`` solution over one region, before quantization.

    Regions thinner than three pixels have no interior and keep the destination.
    """
    dest_hwc = np.asarray(destination, dtype=np.float64)
    if dest_hwc.shape[0] < 3 or dest_hwc.shape[1] < 3:
        return dest_hwc.copy()
    dest_chw = np.transpose(dest_hwc, (2, 0, 1))
    mask_f64 = np.asarray(mask, dtype=np.float64)
    src_chw = np.transpose(np.asarray(source, dtype=np.float64), (2, 0, 1)) * mask_f64
    eroded = _erode(mask_f64)
    destination_x, destination_y = _forward_gradients(dest_chw)
    source_x, source_y = _forward_gradients(src_chw)
    guidance_x = destination_x * (1.0 - eroded) + source_x * eroded
    guidance_y = destination_y * (1.0 - eroded) + source_y * eroded
    laplacian = _backward_divergence(guidance_x, guidance_y)
    solution = solve_poisson_dirichlet(dest_chw, laplacian)
    return np.ascontiguousarray(np.transpose(solution, (1, 2, 0)))


def seamless_clone(
    destination: Any,
    source: Any,
    mask: Any,
    offset: tuple[int, int],
) -> np.ndarray:
    """Clone ``source`` into ``destination`` like OpenCV ``NORMAL_CLONE``.

    ``source`` (``[h, w, 3]``) and ``mask`` (``[h, w]``, non-zero = inside) share a
    frame whose pixel ``(0, 0)`` lands on ``destination`` pixel ``offset``
    ``(row, column)``. Only the bounding box of the mask, after clearing its
    outer ring, changes; it must lie inside ``destination``. Returns ``uint8``.
    """
    output = np.array(destination, dtype=np.uint8, copy=True)
    mask_bool = np.asarray(mask).astype(bool)
    bounds = clone_bounds(mask_bool)
    if bounds is None:
        return output
    top, left, bottom, right = bounds
    row, column = int(offset[0]) + top, int(offset[1]) + left
    height, width = bottom - top, right - left
    if (
        row < 0
        or column < 0
        or row + height > output.shape[0]
        or column + width > output.shape[1]
    ):
        raise ValueError("The cloned region must lie inside the destination image.")

    solution = clone_region(
        output[row : row + height, column : column + width],
        np.asarray(source)[top:bottom, left:right],
        mask_bool[top:bottom, left:right],
    )
    output[row : row + height, column : column + width] = np.clip(
        solution, 0.0, 255.0
    ).astype(np.uint8)
    return np.ascontiguousarray(output)


__all__ = [
    "ERODE_ITERATIONS",
    "clone_bounds",
    "clone_region",
    "seamless_clone",
    "solve_poisson_dirichlet",
]
