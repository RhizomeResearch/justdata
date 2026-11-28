"""Sun glitter on water: bright, horizontally elongated highlights under the sun (v2.0.0)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from justdata.vision.host.corruptions._conditions import photometric_condition
from justdata.vision.host.corruptions.atmosphere import estimate_airlight
from justdata.vision.host.corruptions.registry import (
    SeedKey,
    draw_seed,
    register_corruption,
    rng_from_seed,
)
from justdata.vision.host.filters import gaussian_blur_hwc
from justdata.vision.host.horizon import horizon_pixel_coordinates

GLITTER_BAND_SIGMA = (0.08, 0.10, 0.14, 0.18, 0.25)
GLITTER_LIT_SHARE = (0.02, 0.04, 0.08, 0.14, 0.22)
GLITTER_BLOOM_GAIN = (0.1, 0.2, 0.3, 0.4, 0.5)
GLITTER_VEILING = (1.0, 0.97, 0.93, 0.87, 0.80)
GLITTER_HIGHLIGHT_SIGMA_X_PX = 3.0
GLITTER_HIGHLIGHT_SIGMA_Y_PX = 1.0
GLITTER_BLOOM_SIGMA_PX = 6.0
GLITTER_BOTTOM_ENVELOPE = 0.3
GLITTER_COLOR = (1.0, 0.98, 0.92)
GLITTER_COLUMN_RANGE = (0.2, 0.8)
GLITTER_CALIBRATION_ENVELOPE = 0.5
_GLITTER_COLOR_ARR = np.asarray(GLITTER_COLOR, dtype=np.float32)

SUN_GLITTER_DESCRIPTOR = photometric_condition(
    "sun_glitter",
    severity={
        "band_sigma_fraction_of_width": GLITTER_BAND_SIGMA,
        "lit_share": GLITTER_LIT_SHARE,
        "bloom_gain": GLITTER_BLOOM_GAIN,
        "veiling": GLITTER_VEILING,
        "highlight_sigma_x_px": (GLITTER_HIGHLIGHT_SIGMA_X_PX,) * 5,
        "highlight_sigma_y_px": (GLITTER_HIGHLIGHT_SIGMA_Y_PX,) * 5,
        "bloom_sigma_px": (GLITTER_BLOOM_SIGMA_PX,) * 5,
    },
    identity={
        "band_sigma_fraction_of_width": GLITTER_BAND_SIGMA[0],
        "lit_share": 0.0,
        "bloom_gain": 0.0,
        "veiling": 1.0,
        "highlight_sigma_x_px": GLITTER_HIGHLIGHT_SIGMA_X_PX,
        "highlight_sigma_y_px": GLITTER_HIGHLIGHT_SIGMA_Y_PX,
        "bloom_sigma_px": GLITTER_BLOOM_SIGMA_PX,
    },
    interpolation={
        "band_sigma_fraction_of_width": "linear",
        "lit_share": "linear",
        "bloom_gain": "linear",
        "veiling": "linear",
        "highlight_sigma_x_px": "linear",
        "highlight_sigma_y_px": "linear",
        "bloom_sigma_px": "linear",
    },
    implementation="justdata_numpy_sun_glitter_v2",
    implementation_parameters=(
        ("signal_domain", "display_srgb"),
        ("envelope", "column_gaussian_times_ramp_1_at_boundary_to_bottom_value"),
        ("bottom_envelope", GLITTER_BOTTOM_ENVELOPE),
        ("column_range_fraction_of_width", GLITTER_COLUMN_RANGE),
        ("boundary_row", "horizon_line_else_middle_row"),
        ("highlight_noise", "standard_normal_blurred_anisotropic_gaussian"),
        (
            "threshold",
            "top_lit_share_of_noise_where_envelope_above_calibration_in_region",
        ),
        ("calibration_envelope", GLITTER_CALIBRATION_ENVELOPE),
        ("highlights", "lit_times_envelope_times_region"),
        ("bloom", "highlights_plus_gain_times_gaussian_blur_clipped_0_1"),
        ("blend", "screen_with_color"),
        ("color", GLITTER_COLOR),
        ("veiling_toward", "haze_airlight_estimate"),
    ),
    spatial_parameters=(
        "highlight_sigma_x_px",
        "highlight_sigma_y_px",
        "bloom_sigma_px",
    ),
    reference_width=1024,
    episode_draws=("sun_column",),
    frame_draws=("highlight_noise",),
    auxiliary_inputs=("region", "horizon"),
    modes=(
        ("region", ("region",)),
        ("horizon", ("horizon",)),
        ("lower_half", ()),
    ),
)


def _lit_mask(
    noise: np.ndarray,
    calibration: np.ndarray,
    share: float,
) -> np.ndarray:
    """Noise at or above the value that lights ``share`` of the calibration pixels."""
    values = noise[calibration]
    count = int(math.floor(float(share) * float(values.size)))
    if count <= 0:
        return np.zeros_like(calibration, dtype=bool)
    kth = values.size - count
    threshold = float(np.partition(values, kth)[kth])
    return noise >= np.float32(threshold)


@register_corruption("sun_glitter", descriptor=SUN_GLITTER_DESCRIPTOR)
def sun_glitter(
    image: np.ndarray,
    parameters: dict[str, float],
    *,
    frame_seed: SeedKey,
    episode_seed: SeedKey,
    mode: str | None,
    region: np.ndarray | None,
    horizon: dict[str, Any] | None,
) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    height, width = int(img.shape[0]), int(img.shape[1])
    height_f = np.float32(height)
    width_f = np.float32(width)
    rows = np.arange(height, dtype=np.float32)[:, np.newaxis] + np.float32(0.5)
    columns = np.arange(width, dtype=np.float32)[np.newaxis, :] + np.float32(0.5)

    if horizon is not None:
        line = horizon["rows"]
        boundary = line[0] + (line[1] - line[0]) * columns / width_f
    else:
        boundary = np.full((1, width), np.float32(0.5) * height_f, dtype=np.float32)

    if mode == "region":
        assert region is not None
        water = np.asarray(region, dtype=bool)
    elif mode == "horizon":
        assert horizon is not None
        below, _along = horizon_pixel_coordinates(horizon["rows"], height, width)
        water = below > np.float32(0.0)
    else:
        water = np.broadcast_to(rows > np.float32(0.5) * height_f, (height, width))

    denom = height_f - boundary
    safe_denom = np.where(denom != np.float32(0.0), denom, np.float32(1.0))
    depth = np.where(
        denom != np.float32(0.0), (rows - boundary) / safe_denom, np.float32(0.0)
    )
    ramp = np.float32(1.0) - np.float32(1.0 - GLITTER_BOTTOM_ENVELOPE) * np.clip(
        depth, np.float32(0.0), np.float32(1.0)
    )

    episode_rng = rng_from_seed(draw_seed(episode_seed, 0))
    sun_column = np.float32(
        episode_rng.uniform(GLITTER_COLUMN_RANGE[0], GLITTER_COLUMN_RANGE[1])
    )
    band = np.exp(
        np.float32(-0.5)
        * np.square(
            (columns / width_f - sun_column)
            / np.float32(parameters["band_sigma_fraction_of_width"])
        )
    ).astype(np.float32)
    envelope = (band * ramp).astype(np.float32)

    frame_rng = rng_from_seed(draw_seed(frame_seed, 0))
    noise = frame_rng.standard_normal((height, width, 1)).astype(np.float32)
    noise = gaussian_blur_hwc(
        noise,
        float(parameters["highlight_sigma_y_px"]),
        float(parameters["highlight_sigma_x_px"]),
    )[..., 0]
    calibration = water & (envelope > np.float32(GLITTER_CALIBRATION_ENVELOPE))
    lit = _lit_mask(noise, calibration, float(parameters["lit_share"]))
    highlights = ((lit & water).astype(np.float32) * envelope)[..., np.newaxis]
    bloom_sigma = float(parameters["bloom_sigma_px"])
    bloom = gaussian_blur_hwc(highlights, bloom_sigma, bloom_sigma)
    highlights = np.clip(
        highlights + np.float32(parameters["bloom_gain"]) * bloom,
        np.float32(0.0),
        np.float32(1.0),
    )

    screened = np.float32(1.0) - (np.float32(1.0) - img) * (
        np.float32(1.0) - _GLITTER_COLOR_ARR * highlights
    )
    veiling = np.float32(parameters["veiling"])
    return veiling * screened + (np.float32(1.0) - veiling) * estimate_airlight(img)


__all__ = ["SUN_GLITTER_DESCRIPTOR", "sun_glitter"]
