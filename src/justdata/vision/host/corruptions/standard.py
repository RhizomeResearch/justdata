"""Versioned NumPy/OpenCV/Pillow decoded-image standard corruptions (version 2.0.0)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from justdata.vision.host.corruptions.registry import (
    CorruptionDescriptor,
    SeedKey,
    _validate_descriptor_severity,
    register_corruption,
    rng_from_seed,
)
from justdata.vision.host.filters import (
    depthwise_hwc,
    gaussian_kernel_1d,
    reflect_pad_hwc,
)

GAUSSIAN_BLUR_SIGMA = (0.5, 1.0, 2.0, 3.0, 4.0)
GAUSSIAN_NOISE_STD_UNIT = (0.01, 0.02, 0.04, 0.08, 0.16)
JPEG_QUALITY = (90, 75, 55, 35, 15)
CONTRAST_FACTOR = (0.9, 0.75, 0.6, 0.45, 0.3)
CONTRAST_CENTER = 127.5
BRIGHTNESS_FACTOR = (0.9, 0.8, 0.7, 0.6, 0.5)

_SEVERITIES = (1, 2, 3, 4, 5)
_UINT8_INPUT = "decoded_srgb_rgb_uint8_hwc_0_255"
_UINT8_OUTPUT = "decoded_srgb_rgb_uint8_hwc_0_255"
_STATELESS_SEED = (
    "caller_supplied_stateless_seed; no_global_rng; numpy_seedsequence_pcg64"
)
_DETERMINISTIC_SEED = "caller_supplied_stateless_seed; accepted_validated_and_ignored"

GAUSSIAN_BLUR_DESCRIPTOR = CorruptionDescriptor(
    name="gaussian_blur",
    version="2.0.0",
    input_domain=_UINT8_INPUT,
    input_dtypes=("uint8",),
    output_domain=_UINT8_OUTPUT,
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=_SEVERITIES,
    severity_parameters=tuple(
        (level, (("sigma_pixels", sigma),))
        for level, sigma in enumerate(GAUSSIAN_BLUR_SIGMA, start=1)
    ),
    uses_randomness=False,
    seed_contract=_DETERMINISTIC_SEED,
    clipping_policy="clip_float32_to_closed_interval_0_255",
    rounding_policy="clip_then_round_half_to_even",
    implementation="justdata_numpy_gaussian_blur_v2",
    implementation_parameters=(
        ("kernel_radius_formula", "ceil_3_times_sigma"),
        ("kernel_size_formula", "2_times_radius_plus_1"),
        ("kernel_normalization", "float32_sum_to_one"),
        ("convolution", "opencv_depthwise_filter2d"),
        ("border_mode", "reflect_101_without_repeating_edge"),
        ("single_pixel_axis_border_mode", "repeat_only_pixel"),
        ("compute_dtype", "float32"),
    ),
)

GAUSSIAN_NOISE_DESCRIPTOR = CorruptionDescriptor(
    name="gaussian_noise",
    version="2.0.0",
    input_domain=_UINT8_INPUT,
    input_dtypes=("uint8",),
    output_domain=_UINT8_OUTPUT,
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=_SEVERITIES,
    severity_parameters=tuple(
        (level, (("standard_deviation_unit_range", std),))
        for level, std in enumerate(GAUSSIAN_NOISE_STD_UNIT, start=1)
    ),
    uses_randomness=True,
    seed_contract=_STATELESS_SEED,
    clipping_policy="clip_float32_to_closed_interval_0_255",
    rounding_policy="clip_then_round_half_to_even",
    implementation="justdata_numpy_stateless_gaussian_noise_v2",
    implementation_parameters=(
        ("random_distribution", "normal"),
        ("random_algorithm", "pcg64"),
        ("mean_unit_range", 0.0),
        ("noise_scale_to_uint8", 255.0),
        ("compute_dtype", "float32"),
        (
            "version_guarantee",
            "fixed_numpy_pcg64_stream",
        ),
    ),
)

JPEG_COMPRESSION_DESCRIPTOR = CorruptionDescriptor(
    name="jpeg_compression",
    version="2.0.0",
    input_domain=_UINT8_INPUT,
    input_dtypes=("uint8",),
    output_domain=_UINT8_OUTPUT,
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=_SEVERITIES,
    severity_parameters=tuple(
        (level, (("quality", quality),))
        for level, quality in enumerate(JPEG_QUALITY, start=1)
    ),
    uses_randomness=False,
    seed_contract=_DETERMINISTIC_SEED,
    clipping_policy="codec_native_uint8_closed_interval_0_255",
    rounding_policy="codec_native_uint8_decode",
    implementation="justdata_pillow_jpeg_roundtrip_v2",
    implementation_parameters=(
        ("encode_color_mode", "rgb"),
        ("chroma_downsampling", True),
        ("subsampling", "4:2:0"),
        ("optimize_size", False),
        ("progressive", False),
        ("decode_channels", 3),
        (
            "byte_guarantee",
            "repeatable_for_fixed_pillow_and_codec_build_not_cross_version",
        ),
    ),
)

CONTRAST_REDUCTION_DESCRIPTOR = CorruptionDescriptor(
    name="contrast_reduction",
    version="2.0.0",
    input_domain=_UINT8_INPUT,
    input_dtypes=("uint8",),
    output_domain=_UINT8_OUTPUT,
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=_SEVERITIES,
    severity_parameters=tuple(
        (level, (("factor", factor), ("center_0_255", CONTRAST_CENTER)))
        for level, factor in enumerate(CONTRAST_FACTOR, start=1)
    ),
    uses_randomness=False,
    seed_contract=_DETERMINISTIC_SEED,
    clipping_policy="clip_float32_to_closed_interval_0_255",
    rounding_policy="clip_then_round_half_to_even",
    implementation="justdata_numpy_contrast_reduction_v2",
    implementation_parameters=(("compute_dtype", "float32"),),
)

BRIGHTNESS_REDUCTION_DESCRIPTOR = CorruptionDescriptor(
    name="brightness_reduction",
    version="2.0.0",
    input_domain=_UINT8_INPUT,
    input_dtypes=("uint8",),
    output_domain=_UINT8_OUTPUT,
    output_shape="same_as_input_hwc",
    output_dtype="uint8",
    severity_values=_SEVERITIES,
    severity_parameters=tuple(
        (level, (("factor", factor),))
        for level, factor in enumerate(BRIGHTNESS_FACTOR, start=1)
    ),
    uses_randomness=False,
    seed_contract=_DETERMINISTIC_SEED,
    clipping_policy="clip_float32_to_closed_interval_0_255",
    rounding_policy="clip_then_round_half_to_even",
    implementation="justdata_numpy_brightness_reduction_v2",
    implementation_parameters=(("compute_dtype", "float32"),),
)


def _severity_index(severity: int, descriptor: CorruptionDescriptor) -> int:
    # Direct calls bypass the registry's validation, and a raw table lookup would
    # wrap severity 0 or negatives to the strongest levels instead of failing.
    return _validate_descriptor_severity(severity, descriptor) - 1


@register_corruption("gaussian_blur", descriptor=GAUSSIAN_BLUR_DESCRIPTOR)
def gaussian_blur(
    image: np.ndarray,
    severity: int,
    seed: SeedKey,
) -> np.ndarray:
    del seed
    sigma = float(
        GAUSSIAN_BLUR_SIGMA[_severity_index(severity, GAUSSIAN_BLUR_DESCRIPTOR)]
    )
    kernel_1d, radius = gaussian_kernel_1d(sigma)
    kernel_2d = np.outer(kernel_1d, kernel_1d).astype(np.float32)
    padded = reflect_pad_hwc(np.asarray(image, dtype=np.float32), radius, radius)
    return depthwise_hwc(padded, kernel_2d)


@register_corruption("gaussian_noise", descriptor=GAUSSIAN_NOISE_DESCRIPTOR)
def gaussian_noise(
    image: np.ndarray,
    severity: int,
    seed: SeedKey,
) -> np.ndarray:
    std_unit = float(
        GAUSSIAN_NOISE_STD_UNIT[_severity_index(severity, GAUSSIAN_NOISE_DESCRIPTOR)]
    )
    rng = rng_from_seed(seed)
    noise = rng.normal(
        loc=0.0,
        scale=std_unit * 255.0,
        size=image.shape,
    ).astype(np.float32)
    return np.asarray(image, dtype=np.float32) + noise


def _jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    pil_img = Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8), mode="RGB")
    pil_img.save(
        buf,
        format="JPEG",
        quality=quality,
        subsampling="4:2:0",
        optimize=False,
        progressive=False,
    )
    buf.seek(0)
    with Image.open(buf) as decoded:
        return np.array(decoded.convert("RGB"), dtype=np.uint8, copy=True)


@register_corruption("jpeg_compression", descriptor=JPEG_COMPRESSION_DESCRIPTOR)
def jpeg_compression(
    image: np.ndarray,
    severity: int,
    seed: SeedKey,
) -> np.ndarray:
    del seed
    quality = int(JPEG_QUALITY[_severity_index(severity, JPEG_COMPRESSION_DESCRIPTOR)])
    return _jpeg_roundtrip(image, quality)


@register_corruption(
    "contrast_reduction",
    descriptor=CONTRAST_REDUCTION_DESCRIPTOR,
)
def contrast_reduction(
    image: np.ndarray,
    severity: int,
    seed: SeedKey,
) -> np.ndarray:
    del seed
    factor = np.float32(
        CONTRAST_FACTOR[_severity_index(severity, CONTRAST_REDUCTION_DESCRIPTOR)]
    )
    image_f = np.asarray(image, dtype=np.float32)
    center = np.float32(CONTRAST_CENTER)
    return (image_f - center) * factor + center


@register_corruption(
    "brightness_reduction",
    descriptor=BRIGHTNESS_REDUCTION_DESCRIPTOR,
)
def brightness_reduction(
    image: np.ndarray,
    severity: int,
    seed: SeedKey,
) -> np.ndarray:
    del seed
    factor = np.float32(
        BRIGHTNESS_FACTOR[_severity_index(severity, BRIGHTNESS_REDUCTION_DESCRIPTOR)]
    )
    return np.asarray(image, dtype=np.float32) * factor


__all__ = [
    "BRIGHTNESS_FACTOR",
    "BRIGHTNESS_REDUCTION_DESCRIPTOR",
    "CONTRAST_CENTER",
    "CONTRAST_FACTOR",
    "CONTRAST_REDUCTION_DESCRIPTOR",
    "GAUSSIAN_BLUR_DESCRIPTOR",
    "GAUSSIAN_BLUR_SIGMA",
    "GAUSSIAN_NOISE_DESCRIPTOR",
    "GAUSSIAN_NOISE_STD_UNIT",
    "JPEG_COMPRESSION_DESCRIPTOR",
    "JPEG_QUALITY",
    "brightness_reduction",
    "contrast_reduction",
    "gaussian_blur",
    "gaussian_noise",
    "jpeg_compression",
]
