"""Mini-C synthetic snow weather corruption (NumPy + OpenCV, version 2.0.0)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from justdata.vision.host.corruptions.digital import _nearest_resize_hwc
from justdata.vision.host.corruptions.registry import (
    CorruptionDescriptor,
    SeedKey,
    _get_severity_index,
    draw_seed,
    register_corruption,
    rng_from_seed,
)
from justdata.vision.host.filters import depthwise_hwc

SNOW_PARAMS = (
    (0.1, 0.3),
    (0.2, 0.3),
    (0.55, 0.3),
    (0.55, 0.45),
    (0.85, 0.55),
)
SNOW_LAYER_SCALE = 0.25
SNOW_THRESHOLD_BASE = 2.5
SNOW_THRESHOLD_SLOPE = 0.5
SNOW_MOTION_KERNEL_VERTICAL = 17
SNOW_MOTION_KERNEL_HORIZONTAL = 3
SNOW_MOTION_SIGMA_VERTICAL = 4.0
SNOW_MOTION_SIGMA_HORIZONTAL = 0.5
SNOW_ROTATION_DEGREES = -15.0

WEATHER_DESCRIPTOR = CorruptionDescriptor(
    name="weather",
    version="2.0.0",
    input_domain="decoded_rgb_hwc_0_255",
    input_dtypes=("uint8", "float32"),
    output_domain="decoded_rgb_hwc_0_255",
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=(1, 2, 3, 4, 5),
    severity_parameters=tuple(
        (
            level,
            (
                ("snow_intensity", snow_intensity),
                ("brightness_factor", brightness_factor),
            ),
        )
        for level, (snow_intensity, brightness_factor) in enumerate(
            SNOW_PARAMS,
            start=1,
        )
    ),
    uses_randomness=True,
    seed_contract="caller_supplied_stateless_seed; numpy_seedsequence_pcg64",
    clipping_policy="clip_float32_to_closed_interval_0_255_after_compositing",
    rounding_policy="clip_then_truncate_toward_zero",
    implementation="justdata_minic_snow_numpy_v2",
    implementation_parameters=(
        ("snow_layer_scale", SNOW_LAYER_SCALE),
        (
            "snow_threshold_formula",
            f"{SNOW_THRESHOLD_BASE}_minus_{SNOW_THRESHOLD_SLOPE}_times_snow_intensity",
        ),
        ("resize_interpolation", "nearest"),
        ("motion_sigma_vertical", SNOW_MOTION_SIGMA_VERTICAL),
        ("motion_sigma_horizontal", SNOW_MOTION_SIGMA_HORIZONTAL),
        ("motion_kernel_vertical", SNOW_MOTION_KERNEL_VERTICAL),
        ("motion_kernel_horizontal", SNOW_MOTION_KERNEL_HORIZONTAL),
        ("motion_padding", "constant_zero"),
        ("rotation_degrees", SNOW_ROTATION_DEGREES),
        ("rotation_fill", 0),
        ("compute_dtype", "float32"),
    ),
)


def _get_gaussian_kernel(sigma: float, filter_size: int) -> np.ndarray:
    """Compute a softmax-normalized 1D Gaussian kernel matching v1."""
    x = np.arange(-filter_size // 2 + 1, filter_size // 2 + 1, dtype=np.float32)
    logits = -(x * x) / np.float32(2.0 * (sigma * sigma))
    logits = logits - np.max(logits)
    weights = np.exp(logits).astype(np.float32)
    return (weights / np.sum(weights, dtype=np.float32)).astype(np.float32)


def _rotate_nearest_constant(
    image: np.ndarray,
    *,
    degrees: float,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Rotate an ``[H, W, C]`` float32 image with nearest sampling and constant border."""
    h, w = int(image.shape[0]), int(image.shape[1])
    radians = degrees * (math.pi / 180.0)
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)
    x_offset = ((w - 1) - (cos_a * (w - 1) - sin_a * (h - 1))) / 2.0
    y_offset = ((h - 1) - (sin_a * (w - 1) + cos_a * (h - 1))) / 2.0
    matrix = np.array(
        [[cos_a, -sin_a, x_offset], [sin_a, cos_a, y_offset]],
        dtype=np.float32,
    )
    rotated = cv2.warpAffine(
        np.ascontiguousarray(image, dtype=np.float32),
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float(fill_value),
    )
    if rotated.ndim == 2:
        rotated = rotated[..., np.newaxis]
    return np.ascontiguousarray(rotated, dtype=np.float32)


@register_corruption("weather", descriptor=WEATHER_DESCRIPTOR)
def snow(image: np.ndarray, severity: int, seed: SeedKey) -> np.ndarray:
    """Simulate falling snow via thresholded streaks and atmospheric whitening."""
    idx = _get_severity_index(severity)
    snow_intensity, brightness_factor = SNOW_PARAMS[idx]
    image_f = np.asarray(image, dtype=np.float32)
    h, w = int(image_f.shape[0]), int(image_f.shape[1])

    h_snow = max(1, int(h * SNOW_LAYER_SCALE))
    w_snow = max(1, int(w * SNOW_LAYER_SCALE))

    rng = rng_from_seed(draw_seed(seed, 0))
    snow_noise = rng.standard_normal((h_snow, w_snow, 1)).astype(np.float32)
    snow_threshold = np.float32(
        SNOW_THRESHOLD_BASE - snow_intensity * SNOW_THRESHOLD_SLOPE
    )
    snow_layer = (snow_noise > snow_threshold).astype(np.float32)
    snow_layer = _nearest_resize_hwc(snow_layer, h, w)

    k_motion = SNOW_MOTION_KERNEL_VERTICAL
    k_width = SNOW_MOTION_KERNEL_HORIZONTAL
    ky = _get_gaussian_kernel(SNOW_MOTION_SIGMA_VERTICAL, k_motion)
    kx = _get_gaussian_kernel(SNOW_MOTION_SIGMA_HORIZONTAL, k_width)
    kernel_2d = np.outer(ky, kx).astype(np.float32)

    pad_y = (k_motion - 1) // 2
    pad_x = (k_width - 1) // 2
    snow_padded = np.pad(
        snow_layer,
        ((pad_y, k_motion - 1 - pad_y), (pad_x, k_width - 1 - pad_x), (0, 0)),
        mode="constant",
        constant_values=0.0,
    )
    snow_blur = depthwise_hwc(snow_padded, kernel_2d)
    snow_final = _rotate_nearest_constant(
        snow_blur, degrees=SNOW_ROTATION_DEGREES, fill_value=0.0
    )
    snow_final = snow_final * np.float32(255.0 * snow_intensity)

    image_whitened = image_f * np.float32(1.0 - brightness_factor) + np.float32(
        255.0 * brightness_factor
    )
    return np.clip(image_whitened + snow_final, 0.0, 255.0)


__all__ = [
    "SNOW_LAYER_SCALE",
    "SNOW_MOTION_KERNEL_HORIZONTAL",
    "SNOW_MOTION_KERNEL_VERTICAL",
    "SNOW_MOTION_SIGMA_HORIZONTAL",
    "SNOW_MOTION_SIGMA_VERTICAL",
    "SNOW_PARAMS",
    "SNOW_ROTATION_DEGREES",
    "SNOW_THRESHOLD_BASE",
    "SNOW_THRESHOLD_SLOPE",
    "WEATHER_DESCRIPTOR",
    "snow",
]
