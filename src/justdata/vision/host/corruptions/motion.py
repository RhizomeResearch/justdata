"""Linear motion blur with ImageNet-C's ImageMagick kernel and severity table (v2.0.0)."""

from __future__ import annotations

import math

import numpy as np

from justdata.vision.host.corruptions._conditions import photometric_condition
from justdata.vision.host.corruptions.registry import (
    SeedKey,
    draw_seed,
    register_corruption,
    rng_from_seed,
)
from justdata.vision.host.filters import correlate_hwc, splat_points

MOTION_RADIUS_PX = (10.0, 15.0, 15.0, 15.0, 20.0)
MOTION_SIGMA_PX = (3.0, 5.0, 8.0, 12.0, 15.0)
MOTION_ANGLE_RANGE_DEGREES = 45.0
MOTION_ANGLE_JITTER_DEGREES = 2.0

MOTION_BLUR_DESCRIPTOR = photometric_condition(
    "motion_blur",
    severity={"radius_px": MOTION_RADIUS_PX, "sigma_px": MOTION_SIGMA_PX},
    identity={"radius_px": 0.0, "sigma_px": MOTION_SIGMA_PX[0]},
    interpolation={"radius_px": "linear", "sigma_px": "linear"},
    implementation="justdata_numpy_imagemagick_motion_blur_v2",
    implementation_parameters=(
        ("signal_domain", "display_srgb"),
        ("kernel", "one_sided_gaussian_ray_samples_0_to_2_radius"),
        ("last_sample_weight", "clip_2_radius_plus_1_minus_index_0_1"),
        ("sample_placement", "bilinear_splat"),
        ("direction", "x_cos_angle_y_sin_angle_image_coordinates"),
        ("angle_range_degrees", MOTION_ANGLE_RANGE_DEGREES),
        ("frame_jitter_degrees", MOTION_ANGLE_JITTER_DEGREES),
        ("convolution", "fft_correlation_reflect_101"),
    ),
    spatial_parameters=("radius_px", "sigma_px"),
    reference_width=224,
    episode_draws=("angle",),
    frame_draws=("angle_jitter",),
)


def motion_kernel(radius: float, sigma: float, angle: float) -> np.ndarray:
    """Correlation kernel whose centre is the blurred pixel itself."""
    span = float(2.0 * radius)
    last_tap = int(math.ceil(span))
    taps = np.arange(last_tap + 1, dtype=np.float32)
    sigma_f = np.float32(sigma)
    weights = np.exp(-np.square(taps) / (np.float32(2.0) * np.square(sigma_f))).astype(
        np.float32
    )
    weights *= np.clip(
        np.float32(span + 1.0) - taps,
        np.float32(0.0),
        np.float32(1.0),
    )
    half = last_tap + 1
    centre = np.float32(half)
    points = np.stack(
        [
            centre + taps * np.float32(math.sin(angle)),
            centre + taps * np.float32(math.cos(angle)),
        ],
        axis=1,
    )
    kernel = splat_points(points, weights, (2 * half + 1, 2 * half + 1))
    return (kernel / np.sum(kernel, dtype=np.float32)).astype(np.float32)


@register_corruption("motion_blur", descriptor=MOTION_BLUR_DESCRIPTOR)
def motion_blur(
    image: np.ndarray,
    parameters: dict[str, float],
    *,
    frame_seed: SeedKey,
    episode_seed: SeedKey,
    mode: str | None,
) -> np.ndarray:
    del mode
    episode_rng = rng_from_seed(draw_seed(episode_seed, 0))
    frame_rng = rng_from_seed(draw_seed(frame_seed, 0))
    angle = float(
        episode_rng.uniform(-MOTION_ANGLE_RANGE_DEGREES, MOTION_ANGLE_RANGE_DEGREES)
    )
    angle += float(
        frame_rng.uniform(-MOTION_ANGLE_JITTER_DEGREES, MOTION_ANGLE_JITTER_DEGREES)
    )
    kernel = motion_kernel(
        float(parameters["radius_px"]),
        float(parameters["sigma_px"]),
        angle * (math.pi / 180.0),
    )
    return correlate_hwc(np.asarray(image, dtype=np.float32), kernel)


__all__ = ["MOTION_BLUR_DESCRIPTOR", "motion_blur", "motion_kernel"]
