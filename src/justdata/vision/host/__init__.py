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
    from justdata.vision.host.colorspace import (
        GREY_EDGE_SIGMA_PER_1024_PX,
        MINKOWSKI_ORDER,
        estimate_illuminant,
        lab_to_rgb,
        linear_to_srgb,
        rgb_to_lab,
        srgb_to_linear,
    )
    from justdata.vision.host.compositing import (
        BLENDING_MODES,
        COMPOSITE_VERSION,
        LABEL_ALPHA_THRESHOLD,
        PLACEMENT_SCALES,
        REFERENCE_WIDTH,
        BlendingRule,
        CompositeDescriptor,
        CompositeResult,
        Instance,
        PasteRecord,
        PlacementRule,
        composite_instances,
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
    from justdata.vision.host.geometry import (
        DenseGeometryConfig,
        DenseGeometryTransform,
        PairedSegmentationCropTransform,
        PairedSegmentationEvalTransform,
        PanopticGeometryConfig,
        PanopticGeometryTransform,
        ValidateDenseSample,
        ValidatePanopticSample,
        center_dense_crop,
        dense_views_from_files,
        read_original_mask,
        replay_dense_geometry,
        replay_panoptic_geometry,
        resolve_eval_canvas,
        restore_dense_predictions,
        restore_dense_scores,
        sample_dense_geometry,
        sample_panoptic_geometry,
        train_input_size,
        validate_dense_sample,
    )
    from justdata.vision.host.heatmaps import (
        bboxes_to_gaussian_heatmaps,
        bboxes_to_heatmaps,
    )
    from justdata.vision.host.horizon import (
        Horizon,
        horizon_coordinates,
        horizon_pixel_coordinates,
    )
    from justdata.vision.host.panoptic_targets import (
        PanopticTargetsTransform,
        decode_panoptic_rgb,
        panoptic_map_to_semantic,
        panoptic_map_to_targets,
        validate_panoptic_sample,
        with_panoptic_targets,
    )
    from justdata.vision.host.poisson import (
        ERODE_ITERATIONS,
        clone_bounds,
        clone_region,
        seamless_clone,
        solve_poisson_dirichlet,
    )
    from justdata.vision.host.semantic_targets import (
        SemanticTargetsTransform,
        expand_target_index_map,
        semantic_map_to_targets,
        with_semantic_targets,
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
    # colorspace
    "GREY_EDGE_SIGMA_PER_1024_PX": (
        "justdata.vision.host.colorspace",
        "GREY_EDGE_SIGMA_PER_1024_PX",
    ),
    "MINKOWSKI_ORDER": ("justdata.vision.host.colorspace", "MINKOWSKI_ORDER"),
    "estimate_illuminant": ("justdata.vision.host.colorspace", "estimate_illuminant"),
    "lab_to_rgb": ("justdata.vision.host.colorspace", "lab_to_rgb"),
    "linear_to_srgb": ("justdata.vision.host.colorspace", "linear_to_srgb"),
    "rgb_to_lab": ("justdata.vision.host.colorspace", "rgb_to_lab"),
    "srgb_to_linear": ("justdata.vision.host.colorspace", "srgb_to_linear"),
    # horizon
    "Horizon": ("justdata.vision.host.horizon", "Horizon"),
    "horizon_coordinates": ("justdata.vision.host.horizon", "horizon_coordinates"),
    "horizon_pixel_coordinates": (
        "justdata.vision.host.horizon",
        "horizon_pixel_coordinates",
    ),
    # compositing
    "BLENDING_MODES": ("justdata.vision.host.compositing", "BLENDING_MODES"),
    "COMPOSITE_VERSION": ("justdata.vision.host.compositing", "COMPOSITE_VERSION"),
    "LABEL_ALPHA_THRESHOLD": (
        "justdata.vision.host.compositing",
        "LABEL_ALPHA_THRESHOLD",
    ),
    "PLACEMENT_SCALES": ("justdata.vision.host.compositing", "PLACEMENT_SCALES"),
    "REFERENCE_WIDTH": ("justdata.vision.host.compositing", "REFERENCE_WIDTH"),
    "BlendingRule": ("justdata.vision.host.compositing", "BlendingRule"),
    "CompositeDescriptor": ("justdata.vision.host.compositing", "CompositeDescriptor"),
    "CompositeResult": ("justdata.vision.host.compositing", "CompositeResult"),
    "Instance": ("justdata.vision.host.compositing", "Instance"),
    "PasteRecord": ("justdata.vision.host.compositing", "PasteRecord"),
    "PlacementRule": ("justdata.vision.host.compositing", "PlacementRule"),
    "composite_instances": ("justdata.vision.host.compositing", "composite_instances"),
    # poisson
    "ERODE_ITERATIONS": ("justdata.vision.host.poisson", "ERODE_ITERATIONS"),
    "clone_bounds": ("justdata.vision.host.poisson", "clone_bounds"),
    "clone_region": ("justdata.vision.host.poisson", "clone_region"),
    "seamless_clone": ("justdata.vision.host.poisson", "seamless_clone"),
    "solve_poisson_dirichlet": (
        "justdata.vision.host.poisson",
        "solve_poisson_dirichlet",
    ),
    # heatmaps
    "bboxes_to_gaussian_heatmaps": (
        "justdata.vision.host.heatmaps",
        "bboxes_to_gaussian_heatmaps",
    ),
    "bboxes_to_heatmaps": ("justdata.vision.host.heatmaps", "bboxes_to_heatmaps"),
    # geometry
    "DenseGeometryConfig": ("justdata.vision.host.geometry", "DenseGeometryConfig"),
    "DenseGeometryTransform": (
        "justdata.vision.host.geometry",
        "DenseGeometryTransform",
    ),
    "PairedSegmentationCropTransform": (
        "justdata.vision.host.geometry",
        "PairedSegmentationCropTransform",
    ),
    "PairedSegmentationEvalTransform": (
        "justdata.vision.host.geometry",
        "PairedSegmentationEvalTransform",
    ),
    "PanopticGeometryConfig": (
        "justdata.vision.host.geometry",
        "PanopticGeometryConfig",
    ),
    "PanopticGeometryTransform": (
        "justdata.vision.host.geometry",
        "PanopticGeometryTransform",
    ),
    "ValidateDenseSample": ("justdata.vision.host.geometry", "ValidateDenseSample"),
    "ValidatePanopticSample": (
        "justdata.vision.host.geometry",
        "ValidatePanopticSample",
    ),
    "center_dense_crop": ("justdata.vision.host.geometry", "center_dense_crop"),
    "dense_views_from_files": (
        "justdata.vision.host.geometry",
        "dense_views_from_files",
    ),
    "read_original_mask": ("justdata.vision.host.geometry", "read_original_mask"),
    "replay_dense_geometry": ("justdata.vision.host.geometry", "replay_dense_geometry"),
    "replay_panoptic_geometry": (
        "justdata.vision.host.geometry",
        "replay_panoptic_geometry",
    ),
    "resolve_eval_canvas": ("justdata.vision.host.geometry", "resolve_eval_canvas"),
    "restore_dense_predictions": (
        "justdata.vision.host.geometry",
        "restore_dense_predictions",
    ),
    "restore_dense_scores": ("justdata.vision.host.geometry", "restore_dense_scores"),
    "sample_dense_geometry": ("justdata.vision.host.geometry", "sample_dense_geometry"),
    "sample_panoptic_geometry": (
        "justdata.vision.host.geometry",
        "sample_panoptic_geometry",
    ),
    "train_input_size": ("justdata.vision.host.geometry", "train_input_size"),
    "validate_dense_sample": ("justdata.vision.host.geometry", "validate_dense_sample"),
    # semantic_targets
    "SemanticTargetsTransform": (
        "justdata.vision.host.semantic_targets",
        "SemanticTargetsTransform",
    ),
    "expand_target_index_map": (
        "justdata.vision.host.semantic_targets",
        "expand_target_index_map",
    ),
    "semantic_map_to_targets": (
        "justdata.vision.host.semantic_targets",
        "semantic_map_to_targets",
    ),
    "with_semantic_targets": (
        "justdata.vision.host.semantic_targets",
        "with_semantic_targets",
    ),
    # panoptic_targets
    "PanopticTargetsTransform": (
        "justdata.vision.host.panoptic_targets",
        "PanopticTargetsTransform",
    ),
    "decode_panoptic_rgb": (
        "justdata.vision.host.panoptic_targets",
        "decode_panoptic_rgb",
    ),
    "panoptic_map_to_semantic": (
        "justdata.vision.host.panoptic_targets",
        "panoptic_map_to_semantic",
    ),
    "panoptic_map_to_targets": (
        "justdata.vision.host.panoptic_targets",
        "panoptic_map_to_targets",
    ),
    "validate_panoptic_sample": (
        "justdata.vision.host.panoptic_targets",
        "validate_panoptic_sample",
    ),
    "with_panoptic_targets": (
        "justdata.vision.host.panoptic_targets",
        "with_panoptic_targets",
    ),
}

__all__ = [
    "BLENDING_MODES",
    "BlendingRule",
    "COMPOSITE_VERSION",
    "ClassificationCropTransform",
    "CompositeDescriptor",
    "CompositeResult",
    "DINOv2MultiCropTransform",
    "DecodeVisionImage",
    "DenseGeometryConfig",
    "DenseGeometryTransform",
    "ERODE_ITERATIONS",
    "EvalCropTransform",
    "EvalViewTransform",
    "GREY_EDGE_SIGMA_PER_1024_PX",
    "Horizon",
    "Instance",
    "LABEL_ALPHA_THRESHOLD",
    "MAX_IMAGE_BYTES",
    "MAX_IMAGE_DIM",
    "MAX_IMAGE_PIXELS",
    "MINKOWSKI_ORDER",
    "NormalizeVisionRecord",
    "PLACEMENT_SCALES",
    "PairedSegmentationCropTransform",
    "PairedSegmentationEvalTransform",
    "PanopticGeometryConfig",
    "PanopticGeometryTransform",
    "PanopticTargetsTransform",
    "PasteRecord",
    "PlacementRule",
    "RAND_AUGMENT_OPS",
    "RAND_AUGMENT_SPATIAL_OPS",
    "REFERENCE_WIDTH",
    "RandAugment",
    "SemanticTargetsTransform",
    "TrivialAugment",
    "TrivialAugmentWide",
    "ValidateDenseSample",
    "ValidatePanopticSample",
    "apply_pil_op",
    "apply_rand_augment",
    "apply_trivial_augment",
    "bboxes_to_gaussian_heatmaps",
    "bboxes_to_heatmaps",
    "center_crop_uint8",
    "center_dense_crop",
    "clone_bounds",
    "clone_region",
    "composite_instances",
    "correlate_hwc",
    "decode_mask_payload",
    "decode_mask_png",
    "decode_panoptic_rgb",
    "decode_rgb_bytes",
    "decode_rgb_file",
    "decode_rgb_payload",
    "dense_views_from_files",
    "depthwise_hwc",
    "estimate_illuminant",
    "eval_view_count",
    "eval_view_descriptors",
    "expand_target_index_map",
    "gaussian_blur_hwc",
    "gaussian_filter2d",
    "gaussian_kernel_1d",
    "horizon_coordinates",
    "horizon_pixel_coordinates",
    "lab_to_rgb",
    "linear_to_srgb",
    "normalize_rgb_array",
    "panoptic_map_to_semantic",
    "panoptic_map_to_targets",
    "random_crop_with_pad_uint8",
    "random_resized_crop_uint8",
    "read_original_mask",
    "reflect_indices",
    "reflect_pad_hwc",
    "replay_dense_geometry",
    "replay_panoptic_geometry",
    "resize_rgb_uint8",
    "resize_short_side_uint8",
    "resolve_eval_canvas",
    "resolve_eval_resize_size",
    "restore_dense_predictions",
    "restore_dense_scores",
    "rgb_to_lab",
    "sample_dense_geometry",
    "sample_panoptic_geometry",
    "sample_random_resized_crop_box",
    "seamless_clone",
    "semantic_map_to_targets",
    "solve_poisson_dirichlet",
    "splat_points",
    "srgb_to_linear",
    "train_input_size",
    "validate_dense_sample",
    "validate_image_bytes",
    "validate_image_dimensions",
    "validate_image_file",
    "validate_panoptic_sample",
    "with_panoptic_targets",
    "with_semantic_targets",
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
