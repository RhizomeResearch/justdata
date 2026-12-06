"""Scattering haze: ``I = J * t + A * (1 - t)`` with ``t = exp(-beta * d)`` (v2.0.0).

The model, the display-space application, and the atmospheric light estimate
follow Sakaridis, Dai and Van Gool, "Semantic Foggy Scene Understanding with
Synthetic Data" (IJCV 2018), whose Foggy Cityscapes levels are severities 2-4.
Patchiness scales ``beta`` by a diamond-square plasma field, ImageNet-C's
``plasma_fractal``, drawn once per episode.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from justdata.vision.host.corruptions._conditions import photometric_condition
from justdata.vision.host.corruptions.registry import (
    SeedKey,
    draw_seed,
    register_corruption,
    rng_from_seed,
)
from justdata.vision.host.horizon import horizon_pixel_coordinates

HAZE_ATTENUATION_PER_M = (0.003, 0.005, 0.01, 0.02, 0.04)
HAZE_HOMOGENEOUS_TRANSMISSION = (0.85, 0.70, 0.55, 0.40, 0.25)
HAZE_PATCHINESS = 0.3
HAZE_FAR_DISTANCE_M = 2000.0
DARK_CHANNEL_WINDOW_PX = 15
BRIGHTEST_DARK_CHANNEL_FRACTION = 1.0 / 1000.0
PLASMA_MAP_SIZE = 256
PLASMA_INITIAL_WIBBLE = 100.0
PLASMA_WIBBLE_DECAY = 3.0
_GRAY_WEIGHTS = (0.2989, 0.5870, 0.1140)
_DARK_CHANNEL_KERNEL = np.ones(
    (DARK_CHANNEL_WINDOW_PX, DARK_CHANNEL_WINDOW_PX), dtype=np.uint8
)
_GRAY_WEIGHTS_ARR = np.asarray(_GRAY_WEIGHTS, dtype=np.float32)

HAZE_DESCRIPTOR = photometric_condition(
    "haze",
    severity={
        "attenuation_per_m": HAZE_ATTENUATION_PER_M,
        "homogeneous_transmission": HAZE_HOMOGENEOUS_TRANSMISSION,
        "patchiness": (HAZE_PATCHINESS,) * 5,
    },
    identity={
        "attenuation_per_m": 0.0,
        "homogeneous_transmission": 1.0,
        "patchiness": HAZE_PATCHINESS,
    },
    interpolation={
        "attenuation_per_m": "linear",
        "homogeneous_transmission": "linear",
        "patchiness": "linear",
    },
    implementation="justdata_numpy_scattering_haze_v2",
    implementation_parameters=(
        ("signal_domain", "display_srgb"),
        ("far_distance_m", HAZE_FAR_DISTANCE_M),
        (
            "horizon_distance",
            "min(h_sqrt(f2_plus_below2_plus_along2)_over_below_far)_below_line_"
            "else_far; along_measured_from_image_centre_column; tall_objects_get_"
            "the_distance_of_the_water_behind_them",
        ),
        ("homogeneous_transmission", "transmission_power_patch_factor"),
        ("patch_factor", "1_plus_patchiness_times_plasma_minus_0.5"),
        ("plasma", f"imagenet_c_diamond_square_wibble_{PLASMA_INITIAL_WIBBLE:g}"),
        ("plasma_map_size", PLASMA_MAP_SIZE),
        ("plasma_wibble_decay", PLASMA_WIBBLE_DECAY),
        ("plasma_to_image", "crop_longer_side_to_aspect_then_bilinear_resize"),
        ("airlight", "sakaridis_dark_channel_median_gray_of_brightest"),
        ("dark_channel_window_px", DARK_CHANNEL_WINDOW_PX),
        ("brightest_fraction", BRIGHTEST_DARK_CHANNEL_FRACTION),
        ("gray_weights", _GRAY_WEIGHTS),
    ),
    episode_draws=("patchiness_field",),
    auxiliary_inputs=("depth_m", "horizon"),
    modes=(
        ("depth", ("depth_m",)),
        ("horizon", ("horizon",)),
        ("homogeneous", ()),
    ),
)


def estimate_airlight(image: np.ndarray) -> np.ndarray:
    """Atmospheric light as in Sakaridis et al.: an input pixel, ``[3]``.

    Take the odd count ``floor(N / 1000)`` (rounded up to odd) of pixels with
    the brightest 15 x 15 dark channel, then the first of them, in descending
    dark-channel order, whose grey value equals their median grey value.
    """
    img = np.asarray(image, dtype=np.float32)
    # Chained minimum is much faster than a reduction over a length-3 axis.
    dark = np.minimum(np.minimum(img[..., 0], img[..., 1]), img[..., 2])
    eroded = cv2.erode(
        dark,
        _DARK_CHANNEL_KERNEL,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=float(np.finfo(np.float32).max),
    )
    flat_eroded = eroded.reshape(-1)
    pixels = img.reshape(-1, 3)
    count = int(math.floor(float(flat_eroded.size) * BRIGHTEST_DARK_CHANNEL_FRACTION))
    count = count + ((count + 1) % 2)
    count = min(max(count, 1), flat_eroded.size)
    negated = -flat_eroded
    # Stable-sorting only the values up to the count-th smallest yields the
    # same prefix as a full stable argsort: every tie with that value sorts
    # after all strictly smaller ones, still by ascending index. A NaN there
    # means fewer than count non-NaN values, so fall back to the full sort.
    kth = np.partition(negated, count - 1)[count - 1]
    if np.isnan(kth):
        order = np.argsort(negated, kind="stable")[:count]
    else:
        candidates = np.flatnonzero(negated <= kth)
        order = candidates[np.argsort(negated[candidates], kind="stable")[:count]]
    gray = pixels[order] @ _GRAY_WEIGHTS_ARR
    median = np.sort(gray)[count // 2]
    first = int(np.argmax(gray == median))
    return pixels[order[first]].astype(np.float32, copy=False)


def _wibbled_mean(total: np.ndarray, seed: SeedKey, wibble: float) -> np.ndarray:
    rng = rng_from_seed(seed)
    noise = rng.uniform(-wibble, wibble, size=total.shape).astype(np.float32)
    return (total / np.float32(4.0) + np.float32(wibble) * noise).astype(np.float32)


def plasma_field(seed: SeedKey, height: int, width: int) -> np.ndarray:
    """ImageNet-C diamond-square heightmap in ``[0, 1]``, fitted to ``[H, W]``."""
    grid = np.zeros((1, 1), dtype=np.float32)
    wibble = PLASMA_INITIAL_WIBBLE
    level = 0
    stepsize = PLASMA_MAP_SIZE
    while stepsize >= 2:
        n = int(grid.shape[0])
        draws = [draw_seed(seed, 3 * level + index) for index in range(3)]
        corners = grid + np.roll(grid, shift=-1, axis=0)
        corners = corners + np.roll(corners, shift=-1, axis=1)
        centres = _wibbled_mean(corners, draws[0], wibble)
        top = _wibbled_mean(
            centres + np.roll(centres, 1, axis=0) + grid + np.roll(grid, -1, axis=1),
            draws[1],
            wibble,
        )
        left = _wibbled_mean(
            centres + np.roll(centres, 1, axis=1) + grid + np.roll(grid, -1, axis=0),
            draws[2],
            wibble,
        )
        even_rows = np.stack([grid, top], axis=-1).reshape(n, 2 * n)
        odd_rows = np.stack([left, centres], axis=-1).reshape(n, 2 * n)
        grid = np.stack([even_rows, odd_rows], axis=1).reshape(2 * n, 2 * n)
        stepsize //= 2
        wibble /= PLASMA_WIBBLE_DECAY
        level += 1

    grid = grid - np.min(grid)
    max_val = float(np.max(grid))
    if max_val > 0.0:
        grid = grid / np.float32(max_val)

    height_f = float(height)
    width_f = float(width)
    longer = max(height_f, width_f)
    crop_h = max(1, int(math.ceil(PLASMA_MAP_SIZE * height_f / longer)))
    crop_w = max(1, int(math.ceil(PLASMA_MAP_SIZE * width_f / longer)))
    cropped = np.ascontiguousarray(grid[:crop_h, :crop_w], dtype=np.float32)
    resized = cv2.resize(
        cropped, (int(width), int(height)), interpolation=cv2.INTER_LINEAR
    )
    return np.asarray(resized, dtype=np.float32)


def _flat_water_distance(
    horizon: dict[str, Any],
    height: int,
    width: int,
) -> np.ndarray:
    camera_height = horizon["camera_height_m"]
    focal = horizon["focal_length_px"]
    if camera_height is None or focal is None:
        raise ValueError(
            "haze horizon mode needs Horizon.camera_height_m and focal_length_px."
        )
    below, along = horizon_pixel_coordinates(horizon["rows"], height, width)
    safe_below = np.where(below > np.float32(0.0), below, np.float32(1.0))
    focal_f = np.float32(focal)
    camera_h_f = np.float32(camera_height)
    distance = (
        camera_h_f
        * np.sqrt(np.square(focal_f) + np.square(below) + np.square(along))
        / safe_below
    )
    far = np.float32(HAZE_FAR_DISTANCE_M)
    return np.where(below > np.float32(0.0), np.minimum(distance, far), far).astype(
        np.float32, copy=False
    )


@register_corruption("haze", descriptor=HAZE_DESCRIPTOR)
def haze(
    image: np.ndarray,
    parameters: dict[str, float],
    *,
    frame_seed: SeedKey,
    episode_seed: SeedKey,
    mode: str | None,
    depth_m: np.ndarray | None,
    horizon: dict[str, Any] | None,
) -> np.ndarray:
    del frame_seed
    img = np.asarray(image, dtype=np.float32)
    height, width = int(img.shape[0]), int(img.shape[1])
    field = plasma_field(draw_seed(episode_seed, 0), height, width)
    patch_factor = np.float32(1.0) + np.float32(parameters["patchiness"]) * (
        field - np.float32(0.5)
    )
    beta = np.float32(parameters["attenuation_per_m"]) * patch_factor
    if mode == "depth":
        assert depth_m is not None
        is_inf = np.isinf(depth_m)
        safe_depth = np.where(is_inf, np.float32(0.0), depth_m)
        transmission = np.where(is_inf, np.float32(0.0), np.exp(-beta * safe_depth))
    elif mode == "horizon":
        assert horizon is not None
        transmission = np.exp(-beta * _flat_water_distance(horizon, height, width))
    else:
        transmission = np.power(
            np.float32(parameters["homogeneous_transmission"]),
            patch_factor,
        )
    transmission_3d = transmission[..., np.newaxis].astype(np.float32, copy=False)
    airlight = estimate_airlight(img)
    return img * transmission_3d + airlight * (np.float32(1.0) - transmission_3d)


__all__ = [
    "HAZE_DESCRIPTOR",
    "estimate_airlight",
    "haze",
    "plasma_field",
]
