"""Water droplets on the lens, after the refraction model of Halimeh and Roser (v2.0.0)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from justdata.vision.host.corruptions._conditions import photometric_condition
from justdata.vision.host.corruptions.registry import (
    SeedKey,
    draw_seed,
    register_corruption,
    rng_from_seed,
)
from justdata.vision.host.filters import gaussian_blur_hwc, reflect_pad_hwc

DROPLET_COUNT = (4, 8, 16, 28, 45)
DROPLET_MAX_RADIUS_PX = (14.0, 18.0, 24.0, 30.0, 38.0)
DROPLET_OPACITY = (0.7, 0.8, 0.85, 0.9, 0.9)
DROPLET_MIN_RADIUS_PX = 6.0
DROPLET_FEATHER_PX = 2.0
DROPLET_MINIFICATION = 3.0
DROPLET_RIM_DARKENING = 0.25
DROPLET_ASPECT_RANGE = (0.8, 1.25)
DROPLET_BLUR_FRACTION_OF_RADIUS = 0.25
DROPLET_POOL = max(DROPLET_COUNT)

LENS_DROPLETS_DESCRIPTOR = photometric_condition(
    "lens_droplets",
    severity={
        "droplet_count": DROPLET_COUNT,
        "max_radius_px": DROPLET_MAX_RADIUS_PX,
        "opacity": DROPLET_OPACITY,
        "min_radius_px": (DROPLET_MIN_RADIUS_PX,) * 5,
        "feather_px": (DROPLET_FEATHER_PX,) * 5,
    },
    identity={
        "droplet_count": 0,
        "max_radius_px": DROPLET_MAX_RADIUS_PX[0],
        "opacity": DROPLET_OPACITY[0],
        "min_radius_px": DROPLET_MIN_RADIUS_PX,
        "feather_px": DROPLET_FEATHER_PX,
    },
    interpolation={
        "droplet_count": "linear",
        "max_radius_px": "linear",
        "opacity": "linear",
        "min_radius_px": "linear",
        "feather_px": "linear",
    },
    implementation="justdata_numpy_lens_droplets_v2",
    implementation_parameters=(
        ("signal_domain", "display_srgb"),
        ("droplet_pool", DROPLET_POOL),
        ("droplet_weight", "clip_count_minus_index_0_1"),
        ("centre", "uniform_fraction_of_height_and_width"),
        ("radius", "log_uniform_min_to_max"),
        ("aspect", "log_uniform"),
        ("aspect_range", DROPLET_ASPECT_RANGE),
        ("alpha", "clip_0.5_minus_(rho_minus_1)_radius_over_feather"),
        ("content", "mirror_minify_about_centre_bilinear_reflect"),
        ("minification", DROPLET_MINIFICATION),
        ("content_blur_sigma_fraction_of_radius", DROPLET_BLUR_FRACTION_OF_RADIUS),
        ("compositing", "over_in_index_order"),
        ("blend", "one_minus_opacity_alpha_input_plus_opacity_alpha_content"),
        ("rim", "central_difference_alpha_gradient_times_feather_clipped"),
        ("rim_darkening", DROPLET_RIM_DARKENING),
    ),
    spatial_parameters=("max_radius_px", "min_radius_px", "feather_px"),
    reference_width=1024,
    episode_draws=("droplet_layout",),
)


def _droplet_patch(
    image: np.ndarray,
    centre: np.ndarray,
    radii: np.ndarray,
    feather: float,
    weight: float,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray] | None:
    """Compute bounding box, alpha ``[h, w, 1]``, and premultiplied content ``[h, w, 3]``."""
    height, width = int(image.shape[0]), int(image.shape[1])
    ry = float(radii[0])
    rx = float(radii[1])
    radius = math.sqrt(ry * rx)
    sigma = DROPLET_BLUR_FRACTION_OF_RADIUS * radius
    margin = feather + 3.0 * sigma + 1.0

    top = max(0, min(height, int(math.floor(float(centre[0]) - ry - margin))))
    bottom = max(0, min(height, int(math.ceil(float(centre[0]) + ry + margin))))
    left = max(0, min(width, int(math.floor(float(centre[1]) - rx - margin))))
    right = max(0, min(width, int(math.ceil(float(centre[1]) + rx + margin))))
    if bottom <= top or right <= left:
        return None

    z = DROPLET_MINIFICATION
    centre_y_idx = float(centre[0]) - 0.5
    centre_x_idx = float(centre[1]) - 0.5
    matrix = np.array(
        [
            [-z, 0.0, (1.0 + z) * centre_x_idx - z * float(left)],
            [0.0, -z, (1.0 + z) * centre_y_idx - z * float(top)],
        ],
        dtype=np.float32,
    )
    border_mode = (
        cv2.BORDER_REFLECT_101 if (height > 1 and width > 1) else cv2.BORDER_REPLICATE
    )
    content = cv2.warpAffine(
        np.ascontiguousarray(image, dtype=np.float32),
        matrix,
        (right - left, bottom - top),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=border_mode,
    )
    if content.ndim == 2:
        content = content[..., np.newaxis]
    content = gaussian_blur_hwc(content, sigma, sigma)

    ys = np.arange(top, bottom, dtype=np.float32)[:, np.newaxis] + np.float32(0.5)
    xs = np.arange(left, right, dtype=np.float32)[np.newaxis, :] + np.float32(0.5)
    rho = np.sqrt(
        np.square((ys - np.float32(centre[0])) / np.float32(ry))
        + np.square((xs - np.float32(centre[1])) / np.float32(rx))
    )
    alpha = (
        np.clip(
            np.float32(0.5) - (rho - np.float32(1.0)) * np.float32(radius / feather),
            np.float32(0.0),
            np.float32(1.0),
        )
        * np.float32(weight)
    )[..., np.newaxis]
    return top, bottom, left, right, alpha, alpha * content


def _rim(alpha: np.ndarray, feather: float) -> np.ndarray:
    padded = reflect_pad_hwc(alpha, 1, 1)
    gradient_y = np.float32(0.5) * (padded[2:, 1:-1] - padded[:-2, 1:-1])
    gradient_x = np.float32(0.5) * (padded[1:-1, 2:] - padded[1:-1, :-2])
    magnitude = np.sqrt(np.square(gradient_y) + np.square(gradient_x))
    return np.clip(magnitude * np.float32(feather), np.float32(0.0), np.float32(1.0))


@register_corruption("lens_droplets", descriptor=LENS_DROPLETS_DESCRIPTOR)
def lens_droplets(
    image: np.ndarray,
    parameters: dict[str, float],
    *,
    frame_seed: SeedKey,
    episode_seed: SeedKey,
    mode: str | None,
) -> np.ndarray:
    del frame_seed, mode
    img = np.asarray(image, dtype=np.float32)
    height, width = int(img.shape[0]), int(img.shape[1])

    rng = rng_from_seed(draw_seed(episode_seed, 0))
    layout = rng.uniform(0.0, 1.0, size=(DROPLET_POOL, 4)).astype(np.float32)
    centres = layout[:, :2] * np.array([float(height), float(width)], dtype=np.float32)
    min_radius = float(parameters["min_radius_px"])
    max_radius = float(parameters["max_radius_px"])
    radius = np.float32(min_radius) * np.power(
        np.float32(max_radius / min_radius), layout[:, 2]
    )
    log_low, log_high = (math.log(value) for value in DROPLET_ASPECT_RANGE)
    aspect = np.exp(
        np.float32(log_low) + layout[:, 3] * np.float32(log_high - log_low)
    ).astype(np.float32)
    sqrt_aspect = np.sqrt(aspect)
    radii = np.stack([radius / sqrt_aspect, radius * sqrt_aspect], axis=1)

    count = float(parameters["droplet_count"])
    weights = np.clip(
        np.float32(count) - np.arange(DROPLET_POOL, dtype=np.float32),
        np.float32(0.0),
        np.float32(1.0),
    )
    active = min(int(math.ceil(count)), DROPLET_POOL)
    feather = float(parameters["feather_px"])

    alpha_total = np.zeros((height, width, 1), dtype=np.float32)
    content_total = np.zeros_like(img, dtype=np.float32)
    for index in range(active):
        w = float(weights[index])
        if w <= 0.0:
            continue
        patch = _droplet_patch(img, centres[index], radii[index], feather, w)
        if patch is None:
            continue
        top, bottom, left, right, alpha, content = patch
        inv = np.float32(1.0) - alpha
        alpha_total[top:bottom, left:right] = (
            alpha_total[top:bottom, left:right] * inv + alpha
        )
        content_total[top:bottom, left:right] = (
            content_total[top:bottom, left:right] * inv + content
        )

    opacity = np.float32(parameters["opacity"])
    output = img * (np.float32(1.0) - opacity * alpha_total) + opacity * content_total
    return output * (
        np.float32(1.0) - np.float32(DROPLET_RIM_DARKENING) * _rim(alpha_total, feather)
    )


__all__ = ["LENS_DROPLETS_DESCRIPTOR", "lens_droplets"]
