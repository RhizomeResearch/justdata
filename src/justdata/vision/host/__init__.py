"""JAX-, TensorFlow-, and SciPy-free host vision transforms, filters, and sources.

Uses PEP 562 lazy attribute loading so importing submodules such as
``justdata.vision.host.sources.hf`` in an ``[hf]``-only environment does not
require Pillow or OpenCV at package import time.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from justdata.vision.host.auto_augment import (
        RAND_AUGMENT_OPS,
        RAND_AUGMENT_SPATIAL_OPS,
        RandAugment,
        TrivialAugment,
        TrivialAugmentWide,
        apply_pil_op,
        apply_rand_augment,
        apply_trivial_augment,
    )
    from justdata.vision.host.crops import (
        ClassificationCropTransform,
        DINOv2MultiCropTransform,
        EvalCropTransform,
        EvalViewTransform,
        center_crop_uint8,
        eval_view_count,
        eval_view_descriptors,
        random_crop_with_pad_uint8,
        random_resized_crop_uint8,
        resize_rgb_uint8,
        resize_short_side_uint8,
        resolve_eval_resize_size,
        sample_random_resized_crop_box,
    )
    from justdata.vision.host.decode import (
        DecodeVisionImage,
        MAX_IMAGE_BYTES,
        MAX_IMAGE_DIM,
        MAX_IMAGE_PIXELS,
        NormalizeVisionRecord,
        decode_mask_payload,
        decode_mask_png,
        decode_rgb_bytes,
        decode_rgb_file,
        decode_rgb_payload,
        normalize_rgb_array,
        validate_image_bytes,
        validate_image_dimensions,
        validate_image_file,
    )
    from justdata.vision.host.filters import (
        correlate_hwc,
        depthwise_hwc,
        gaussian_blur_hwc,
        gaussian_filter2d,
        gaussian_kernel_1d,
        reflect_indices,
        reflect_pad_hwc,
        splat_points,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # decode
    "DecodeVisionImage": ("justdata.vision.host.decode", "DecodeVisionImage"),
    "MAX_IMAGE_BYTES": ("justdata.vision.host.decode", "MAX_IMAGE_BYTES"),
    "MAX_IMAGE_DIM": ("justdata.vision.host.decode", "MAX_IMAGE_DIM"),
    "MAX_IMAGE_PIXELS": ("justdata.vision.host.decode", "MAX_IMAGE_PIXELS"),
    "NormalizeVisionRecord": ("justdata.vision.host.decode", "NormalizeVisionRecord"),
    "decode_mask_payload": ("justdata.vision.host.decode", "decode_mask_payload"),
    "decode_mask_png": ("justdata.vision.host.decode", "decode_mask_png"),
    "decode_rgb_bytes": ("justdata.vision.host.decode", "decode_rgb_bytes"),
    "decode_rgb_file": ("justdata.vision.host.decode", "decode_rgb_file"),
    "decode_rgb_payload": ("justdata.vision.host.decode", "decode_rgb_payload"),
    "normalize_rgb_array": ("justdata.vision.host.decode", "normalize_rgb_array"),
    "validate_image_bytes": ("justdata.vision.host.decode", "validate_image_bytes"),
    "validate_image_dimensions": (
        "justdata.vision.host.decode",
        "validate_image_dimensions",
    ),
    "validate_image_file": ("justdata.vision.host.decode", "validate_image_file"),
    # crops
    "ClassificationCropTransform": (
        "justdata.vision.host.crops",
        "ClassificationCropTransform",
    ),
    "DINOv2MultiCropTransform": (
        "justdata.vision.host.crops",
        "DINOv2MultiCropTransform",
    ),
    "EvalCropTransform": ("justdata.vision.host.crops", "EvalCropTransform"),
    "EvalViewTransform": ("justdata.vision.host.crops", "EvalViewTransform"),
    "center_crop_uint8": ("justdata.vision.host.crops", "center_crop_uint8"),
    "eval_view_count": ("justdata.vision.host.crops", "eval_view_count"),
    "eval_view_descriptors": ("justdata.vision.host.crops", "eval_view_descriptors"),
    "random_crop_with_pad_uint8": (
        "justdata.vision.host.crops",
        "random_crop_with_pad_uint8",
    ),
    "random_resized_crop_uint8": (
        "justdata.vision.host.crops",
        "random_resized_crop_uint8",
    ),
    "resize_rgb_uint8": ("justdata.vision.host.crops", "resize_rgb_uint8"),
    "resize_short_side_uint8": (
        "justdata.vision.host.crops",
        "resize_short_side_uint8",
    ),
    "resolve_eval_resize_size": (
        "justdata.vision.host.crops",
        "resolve_eval_resize_size",
    ),
    "sample_random_resized_crop_box": (
        "justdata.vision.host.crops",
        "sample_random_resized_crop_box",
    ),
    # filters
    "correlate_hwc": ("justdata.vision.host.filters", "correlate_hwc"),
    "depthwise_hwc": ("justdata.vision.host.filters", "depthwise_hwc"),
    "gaussian_blur_hwc": ("justdata.vision.host.filters", "gaussian_blur_hwc"),
    "gaussian_filter2d": ("justdata.vision.host.filters", "gaussian_filter2d"),
    "gaussian_kernel_1d": ("justdata.vision.host.filters", "gaussian_kernel_1d"),
    "reflect_indices": ("justdata.vision.host.filters", "reflect_indices"),
    "reflect_pad_hwc": ("justdata.vision.host.filters", "reflect_pad_hwc"),
    "splat_points": ("justdata.vision.host.filters", "splat_points"),
    # auto_augment
    "RAND_AUGMENT_OPS": ("justdata.vision.host.auto_augment", "RAND_AUGMENT_OPS"),
    "RAND_AUGMENT_SPATIAL_OPS": (
        "justdata.vision.host.auto_augment",
        "RAND_AUGMENT_SPATIAL_OPS",
    ),
    "RandAugment": ("justdata.vision.host.auto_augment", "RandAugment"),
    "TrivialAugment": ("justdata.vision.host.auto_augment", "TrivialAugment"),
    "TrivialAugmentWide": ("justdata.vision.host.auto_augment", "TrivialAugmentWide"),
    "apply_pil_op": ("justdata.vision.host.auto_augment", "apply_pil_op"),
    "apply_rand_augment": ("justdata.vision.host.auto_augment", "apply_rand_augment"),
    "apply_trivial_augment": (
        "justdata.vision.host.auto_augment",
        "apply_trivial_augment",
    ),
}

__all__ = [
    "ClassificationCropTransform",
    "DINOv2MultiCropTransform",
    "DecodeVisionImage",
    "EvalCropTransform",
    "EvalViewTransform",
    "MAX_IMAGE_BYTES",
    "MAX_IMAGE_DIM",
    "MAX_IMAGE_PIXELS",
    "NormalizeVisionRecord",
    "RAND_AUGMENT_OPS",
    "RAND_AUGMENT_SPATIAL_OPS",
    "RandAugment",
    "TrivialAugment",
    "TrivialAugmentWide",
    "apply_pil_op",
    "apply_rand_augment",
    "apply_trivial_augment",
    "center_crop_uint8",
    "correlate_hwc",
    "decode_mask_payload",
    "decode_mask_png",
    "decode_rgb_bytes",
    "decode_rgb_file",
    "decode_rgb_payload",
    "depthwise_hwc",
    "eval_view_count",
    "eval_view_descriptors",
    "gaussian_blur_hwc",
    "gaussian_filter2d",
    "gaussian_kernel_1d",
    "normalize_rgb_array",
    "random_crop_with_pad_uint8",
    "random_resized_crop_uint8",
    "reflect_indices",
    "reflect_pad_hwc",
    "resize_rgb_uint8",
    "resize_short_side_uint8",
    "resolve_eval_resize_size",
    "sample_random_resized_crop_box",
    "splat_points",
    "validate_image_bytes",
    "validate_image_dimensions",
    "validate_image_file",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
