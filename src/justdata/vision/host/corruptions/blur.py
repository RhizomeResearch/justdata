"""Mini-C disk defocus blur corruption (NumPy + OpenCV, version 2.0.0)."""

from __future__ import annotations

import math

import numpy as np

from justdata.vision.host.corruptions.registry import (
    _DECODED_RGB_DOMAIN,
    CorruptionDescriptor,
    SeedKey,
    _get_severity_index,
    register_corruption,
)
from justdata.vision.host.filters import (
    depthwise_hwc,
    gaussian_filter2d,
    reflect_pad_hwc,
)

DEFOCUS_RADIUS = (3.0, 4.0, 6.0, 8.0, 10.0)
DEFOCUS_ALIAS = (0.1, 0.5, 0.5, 0.5, 0.5)
DEFOCUS_ALIAS_KERNEL_SIZE = 5

BLUR_DESCRIPTOR = CorruptionDescriptor(
    name="blur",
    version="2.0.0",
    input_domain=_DECODED_RGB_DOMAIN,
    input_dtypes=("uint8", "float32"),
    output_domain=_DECODED_RGB_DOMAIN,
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=(1, 2, 3, 4, 5),
    severity_parameters=tuple(
        (
            level,
            (
                ("disk_radius_pixels", radius),
                ("alias_gaussian_sigma", alias),
            ),
        )
        for level, (radius, alias) in enumerate(
            zip(DEFOCUS_RADIUS, DEFOCUS_ALIAS, strict=True),
            start=1,
        )
    ),
    uses_randomness=False,
    seed_contract="caller_supplied_stateless_seed; accepted_and_ignored",
    clipping_policy="clip_float32_to_closed_interval_0_255_after_filtering",
    rounding_policy="clip_then_truncate_toward_zero",
    implementation="justdata_minic_disk_defocus_numpy_v2",
    implementation_parameters=(
        ("disk_kernel_size", "next_odd_integer_at_least_2_radius_plus_1"),
        ("disk_border_mode", "reflect"),
        ("alias_kernel_size", DEFOCUS_ALIAS_KERNEL_SIZE),
        ("alias_border_mode", "reflect"),
        ("compute_dtype", "float32"),
    ),
)


@register_corruption("blur", descriptor=BLUR_DESCRIPTOR)
def defocus_blur(image: np.ndarray, severity: int, seed: SeedKey) -> np.ndarray:
    """Apply disk-aperture defocus blur followed by a 5x5 Gaussian antialiasing filter."""
    del seed
    idx = _get_severity_index(severity)
    radius = float(DEFOCUS_RADIUS[idx])
    alias_blur = float(DEFOCUS_ALIAS[idx])

    k_size = int(math.ceil(radius * 2.0)) + 1
    if k_size % 2 == 0:
        k_size += 1

    coords = np.arange(k_size, dtype=np.float32) - np.float32((k_size - 1.0) / 2.0)
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    mask = ((xx * xx + yy * yy) <= np.float32(radius * radius)).astype(np.float32)
    kernel = mask / (np.sum(mask, dtype=np.float32) + np.float32(1e-8))

    image_f = np.asarray(image, dtype=np.float32)
    pad = k_size // 2
    padded = reflect_pad_hwc(image_f, pad, pad)
    blurred = depthwise_hwc(padded, kernel)
    return gaussian_filter2d(
        blurred,
        filter_shape=DEFOCUS_ALIAS_KERNEL_SIZE,
        sigma=alias_blur,
        padding="REFLECT",
    )


__all__ = [
    "BLUR_DESCRIPTOR",
    "DEFOCUS_ALIAS",
    "DEFOCUS_ALIAS_KERNEL_SIZE",
    "DEFOCUS_RADIUS",
    "defocus_blur",
]
