"""Falling rain streaks after Albumentations ``RandomRain`` (version 2.0.0)."""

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
from justdata.vision.host.filters import (
    correlate_hwc,
    depthwise_hwc,
    reflect_pad_hwc,
    splat_points,
)

RAIN_DROPS_PER_ROW = (0.25, 1.0 / 3.0, 1.0, 2.0, 4.0)
RAIN_BRIGHTNESS = 0.7
RAIN_DROP_LENGTH_FRACTION_OF_HEIGHT = 0.125
RAIN_SLANT_LIMIT_PX = 10.0
RAIN_DROP_WIDTH_PX = 1.0
RAIN_BLUR_SIZE_PX = 7.0
RAIN_DROP_VALUE = 200.0 / 255.0
RAIN_REFERENCE_WIDTH = 1024
_SAMPLE_SPACING_PX = 0.5

RAIN_DESCRIPTOR = photometric_condition(
    "rain",
    severity={
        "drops_per_row": RAIN_DROPS_PER_ROW,
        "brightness_coefficient": (RAIN_BRIGHTNESS,) * 5,
        "drop_length_fraction_of_height": (RAIN_DROP_LENGTH_FRACTION_OF_HEIGHT,) * 5,
        "slant_limit_px": (RAIN_SLANT_LIMIT_PX,) * 5,
        "drop_width_px": (RAIN_DROP_WIDTH_PX,) * 5,
        "blur_size_px": (RAIN_BLUR_SIZE_PX,) * 5,
    },
    identity={
        "drops_per_row": 0.0,
        "brightness_coefficient": 1.0,
        "drop_length_fraction_of_height": RAIN_DROP_LENGTH_FRACTION_OF_HEIGHT,
        "slant_limit_px": RAIN_SLANT_LIMIT_PX,
        "drop_width_px": RAIN_DROP_WIDTH_PX,
        "blur_size_px": RAIN_BLUR_SIZE_PX,
    },
    interpolation={
        "drops_per_row": "linear",
        "brightness_coefficient": "linear",
        "drop_length_fraction_of_height": "linear",
        "slant_limit_px": "linear",
        "drop_width_px": "linear",
        "blur_size_px": "linear",
    },
    implementation="justdata_numpy_albumentations_rain_v2",
    implementation_parameters=(
        ("signal_domain", "display_srgb"),
        ("drop_count", "drops_per_row_times_height_times_reference_width_over_width"),
        ("drop_weight", "clip_count_minus_index_0_1"),
        ("drop_start", "uniform_x_in_0_width_y_in_0_height_minus_length"),
        ("drop_value", RAIN_DROP_VALUE),
        ("streak", "antialiased_segment_coverage_clipped_0_1"),
        ("blur", "box_odd_rounded_size_reflect_101"),
        ("blend", "clip_input_plus_value_times_layer_then_times_brightness"),
    ),
    spatial_parameters=("slant_limit_px", "drop_width_px", "blur_size_px"),
    reference_width=RAIN_REFERENCE_WIDTH,
    episode_draws=("slant",),
    frame_draws=("drop_positions",),
)


def _streak_kernel(vector: np.ndarray, width: float) -> np.ndarray:
    """Correlation kernel that draws a streak from each impulse along ``vector``."""
    vec = np.asarray(vector, dtype=np.float32)
    length = float(np.linalg.norm(vec))
    along_count = max(1, int(math.ceil(length / _SAMPLE_SPACING_PX)))
    across_count = max(1, int(math.ceil(width / _SAMPLE_SPACING_PX)))
    along = (np.arange(along_count, dtype=np.float32) + np.float32(0.5)) / np.float32(
        along_count
    )
    across = (
        (np.arange(across_count, dtype=np.float32) + np.float32(0.5))
        / np.float32(across_count)
        - np.float32(0.5)
    ) * np.float32(width)
    normal = np.array([-vec[1], vec[0]], dtype=np.float32) / np.float32(
        max(length, 1e-6)
    )
    offsets = (
        along[:, np.newaxis, np.newaxis] * vec
        + across[np.newaxis, :, np.newaxis] * normal
    ).reshape(-1, 2)
    weight = np.float32((length / along_count) * (width / across_count))
    half = int(math.ceil(float(np.max(np.abs(vec))) + width)) + 1
    centre = np.float32(half)
    return splat_points(
        centre - offsets,
        np.full((offsets.shape[0],), weight, dtype=np.float32),
        (2 * half + 1, 2 * half + 1),
    )


def _box_blur(layer: np.ndarray, size_px: float) -> np.ndarray:
    radius = max(0, int(np.rint((size_px - 1.0) / 2.0)))
    size = 2 * radius + 1
    kernel = np.full((size, size), 1.0 / float(size * size), dtype=np.float32)
    return depthwise_hwc(reflect_pad_hwc(layer, radius, radius), kernel)


@register_corruption("rain", descriptor=RAIN_DESCRIPTOR)
def rain(
    image: np.ndarray,
    parameters: dict[str, float],
    *,
    frame_seed: SeedKey,
    episode_seed: SeedKey,
    mode: str | None,
) -> np.ndarray:
    del mode
    img = np.asarray(image, dtype=np.float32)
    height, width = int(img.shape[0]), int(img.shape[1])
    height_f = float(height)
    width_f = float(width)
    reference_rows = height_f * RAIN_REFERENCE_WIDTH / width_f
    count = float(parameters["drops_per_row"]) * reference_rows
    pool = max(1, int(math.ceil(max(RAIN_DROPS_PER_ROW) * reference_rows)))
    length = float(parameters["drop_length_fraction_of_height"]) * height_f

    frame_rng = rng_from_seed(draw_seed(frame_seed, 0))
    starts = frame_rng.uniform(0.0, 1.0, size=(pool, 2)).astype(np.float32) * np.array(
        [max(height_f - length, 0.0), width_f], dtype=np.float32
    )
    weights = np.clip(
        np.float32(count) - np.arange(pool, dtype=np.float32),
        np.float32(0.0),
        np.float32(1.0),
    )
    impulses = splat_points(starts, weights, (height, width))

    slant_limit = float(parameters["slant_limit_px"])
    episode_rng = rng_from_seed(draw_seed(episode_seed, 0))
    slant = float(episode_rng.uniform(-slant_limit, slant_limit))
    kernel = _streak_kernel(
        np.array([length, slant], dtype=np.float32),
        float(parameters["drop_width_px"]),
    )
    layer = np.clip(
        correlate_hwc(impulses[..., np.newaxis], kernel),
        np.float32(0.0),
        np.float32(1.0),
    )
    layer = _box_blur(layer, float(parameters["blur_size_px"]))
    rained = np.clip(
        img + np.float32(RAIN_DROP_VALUE) * layer,
        np.float32(0.0),
        np.float32(1.0),
    )
    return rained * np.float32(parameters["brightness_coefficient"])


__all__ = ["RAIN_DESCRIPTOR", "rain"]
