"""Float32 RGB colour-space conversions on values in ``[0, 1]`` (pure NumPy).

sRGB follows IEC 61966-2-1 with the D65 white point; CIELAB uses the same
white, so ``lab_to_rgb(rgb_to_lab(x))`` returns ``x`` up to float32 rounding.
``estimate_illuminant`` gives a frame's illuminant colour for chromatic
adaptation between frames.
"""

from __future__ import annotations

import numpy as np

from justdata.vision.host.filters import gaussian_blur_hwc

_RGB_TO_XYZ_TUPLE = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
_RGB_TO_XYZ = np.asarray(_RGB_TO_XYZ_TUPLE, dtype=np.float32)
_XYZ_TO_RGB = np.linalg.inv(np.asarray(_RGB_TO_XYZ_TUPLE, dtype=np.float64)).astype(
    np.float32
)
_D65_WHITE_XYZ = np.asarray((0.95047, 1.0, 1.08883), dtype=np.float32)
_LAB_EPSILON = np.float32(216.0 / 24389.0)
_LAB_KAPPA = np.float32(24389.0 / 27.0)
MINKOWSKI_ORDER = 6
# Grey-Edge smoothing in pixels per 1024 pixels of image width.
GREY_EDGE_SIGMA_PER_1024_PX = 1.0
_CLIPPED_LEVEL = np.float32(254.0 / 255.0)


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    """Convert sRGB values in ``[0, 1]`` to linear light float32."""
    arr = np.asarray(image, dtype=np.float32)
    threshold = np.float32(0.04045)
    return np.where(
        arr <= threshold,
        arr / np.float32(12.92),
        np.power(
            (np.maximum(arr, threshold) + np.float32(0.055)) / np.float32(1.055),
            np.float32(2.4),
        ),
    ).astype(np.float32, copy=False)


def linear_to_srgb(image: np.ndarray) -> np.ndarray:
    """Convert linear-light values to sRGB float32."""
    arr = np.maximum(np.asarray(image, dtype=np.float32), np.float32(0.0))
    threshold = np.float32(0.0031308)
    return np.where(
        arr <= threshold,
        arr * np.float32(12.92),
        np.float32(1.055) * np.power(np.maximum(arr, threshold), np.float32(1.0 / 2.4))
        - np.float32(0.055),
    ).astype(np.float32, copy=False)


def rgb_to_lab(image: np.ndarray) -> np.ndarray:
    """Convert sRGB ``[..., 3]`` to CIELAB with L in ``[0, 100]``."""
    linear = srgb_to_linear(image)
    xyz = linear @ _RGB_TO_XYZ.T
    ratio = xyz / _D65_WHITE_XYZ
    f = np.where(
        ratio > _LAB_EPSILON,
        np.power(np.maximum(ratio, _LAB_EPSILON), np.float32(1.0 / 3.0)),
        (_LAB_KAPPA * ratio + np.float32(16.0)) / np.float32(116.0),
    )
    lightness = np.float32(116.0) * f[..., 1] - np.float32(16.0)
    a = np.float32(500.0) * (f[..., 0] - f[..., 1])
    b = np.float32(200.0) * (f[..., 1] - f[..., 2])
    return np.stack([lightness, a, b], axis=-1).astype(np.float32, copy=False)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIELAB ``[..., 3]`` to sRGB, clipped to ``[0, 1]``."""
    arr = np.asarray(lab, dtype=np.float32)
    fy = (arr[..., 0] + np.float32(16.0)) / np.float32(116.0)
    fx = fy + arr[..., 1] / np.float32(500.0)
    fz = fy - arr[..., 2] / np.float32(200.0)
    f = np.stack([fx, fy, fz], axis=-1)
    f3 = np.power(f, np.float32(3.0))
    ratio = np.where(
        f3 > _LAB_EPSILON,
        f3,
        (np.float32(116.0) * f - np.float32(16.0)) / _LAB_KAPPA,
    )
    xyz = ratio * _D65_WHITE_XYZ
    linear = xyz @ _XYZ_TO_RGB.T
    return np.clip(linear_to_srgb(linear), np.float32(0.0), np.float32(1.0)).astype(
        np.float32, copy=False
    )


def estimate_illuminant(
    image: np.ndarray,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Linear-RGB illuminant of an sRGB image in ``[0, 1]``, colour and level.

    First-order Grey-Edge with Minkowski order 6 (van de Weijer, Gevers and
    Gijsenij, "Edge-Based Color Constancy", IEEE TIP 2007): the Minkowski mean
    of gradient magnitudes of the image smoothed by a Gaussian of
    ``width / 1024`` pixels, with gradients per ``width / 1024`` pixels so the
    level does not depend on resolution. Clipped pixels (a channel at or above
    254/255) and their 3 x 3 neighbours, border pixels, and pixels outside the
    optional bool ``valid`` map are excluded.
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"estimate_illuminant needs an HWC RGB image; got shape {arr.shape}."
        )
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError("estimate_illuminant needs unclipped valid pixels.")

    pixels_per_reference = float(arr.shape[1]) / 1024.0
    sigma = GREY_EDGE_SIGMA_PER_1024_PX * pixels_per_reference
    smooth = gaussian_blur_hwc(srgb_to_linear(arr), sigma, sigma)
    half_step = np.float32(0.5 * pixels_per_reference)
    gradient_y = half_step * (smooth[2:, 1:-1] - smooth[:-2, 1:-1])
    gradient_x = half_step * (smooth[1:-1, 2:] - smooth[1:-1, :-2])
    magnitude = np.sqrt(np.square(gradient_x) + np.square(gradient_y))

    clipped = np.max(arr, axis=-1) >= _CLIPPED_LEVEL
    near_clipped = (
        clipped[:-2, :-2]
        | clipped[:-2, 1:-1]
        | clipped[:-2, 2:]
        | clipped[1:-1, :-2]
        | clipped[1:-1, 1:-1]
        | clipped[1:-1, 2:]
        | clipped[2:, :-2]
        | clipped[2:, 1:-1]
        | clipped[2:, 2:]
    )
    keep = ~near_clipped
    if valid is not None:
        valid_arr = np.asarray(valid, dtype=bool)
        if valid_arr.shape != arr.shape[:2]:
            raise ValueError(
                f"valid mask shape {valid_arr.shape} must match image spatial shape {arr.shape[:2]}."
            )
        keep = keep & valid_arr[1:-1, 1:-1]

    edges = magnitude[keep]
    if edges.size == 0:
        raise ValueError("estimate_illuminant needs unclipped valid pixels.")

    order = float(MINKOWSKI_ORDER)
    estimate = np.power(
        np.mean(np.power(edges.astype(np.float64), order), axis=0),
        1.0 / order,
    ).astype(np.float32)
    if not np.all(estimate > 0.0):
        raise ValueError("estimate_illuminant needs edges in every channel.")
    return estimate


__all__ = [
    "GREY_EDGE_SIGMA_PER_1024_PX",
    "MINKOWSKI_ORDER",
    "estimate_illuminant",
    "lab_to_rgb",
    "linear_to_srgb",
    "rgb_to_lab",
    "srgb_to_linear",
]
