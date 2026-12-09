"""JAX-, TensorFlow-, and SciPy-free host vision transforms, filters, and sources.

Uses PEP 562 lazy attribute loading so importing submodules such as
``xylax.vision.host.sources.zenodo`` does not require Pillow or OpenCV at
package import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports

if TYPE_CHECKING:
    from xylax.vision.host.auto_augment import (
        RAND_AUGMENT_OPS as RAND_AUGMENT_OPS,
        RAND_AUGMENT_SPATIAL_OPS as RAND_AUGMENT_SPATIAL_OPS,
        RandAugment as RandAugment,
        TrivialAugment as TrivialAugment,
        TrivialAugmentWide as TrivialAugmentWide,
        apply_pil_op as apply_pil_op,
        apply_rand_augment as apply_rand_augment,
        apply_trivial_augment as apply_trivial_augment,
    )
    from xylax.vision.host.colorspace import (
        GREY_EDGE_SIGMA_PER_1024_PX as GREY_EDGE_SIGMA_PER_1024_PX,
        MINKOWSKI_ORDER as MINKOWSKI_ORDER,
        estimate_illuminant as estimate_illuminant,
        lab_to_rgb as lab_to_rgb,
        linear_to_srgb as linear_to_srgb,
        rgb_to_lab as rgb_to_lab,
        srgb_to_linear as srgb_to_linear,
    )
    from xylax.vision.host.compositing import (
        BLENDING_MODES as BLENDING_MODES,
        COMPOSITE_VERSION as COMPOSITE_VERSION,
        LABEL_ALPHA_THRESHOLD as LABEL_ALPHA_THRESHOLD,
        PLACEMENT_SCALES as PLACEMENT_SCALES,
        REFERENCE_WIDTH as REFERENCE_WIDTH,
        BlendingRule as BlendingRule,
        CompositeDescriptor as CompositeDescriptor,
        CompositeResult as CompositeResult,
        Instance as Instance,
        PasteRecord as PasteRecord,
        PlacementRule as PlacementRule,
        composite_instances as composite_instances,
    )
    from xylax.vision.host.crops import (
        ClassificationCropTransform as ClassificationCropTransform,
        DINOv2MultiCropTransform as DINOv2MultiCropTransform,
        EvalCropTransform as EvalCropTransform,
        EvalViewTransform as EvalViewTransform,
        center_crop_uint8 as center_crop_uint8,
        eval_view_count as eval_view_count,
        eval_view_descriptors as eval_view_descriptors,
        random_crop_with_pad_uint8 as random_crop_with_pad_uint8,
        random_resized_crop_uint8 as random_resized_crop_uint8,
        resize_rgb_uint8 as resize_rgb_uint8,
        resize_short_side_uint8 as resize_short_side_uint8,
        resolve_eval_resize_size as resolve_eval_resize_size,
        sample_random_resized_crop_box as sample_random_resized_crop_box,
    )
    from xylax.vision.host.decode import (
        MAX_IMAGE_BYTES as MAX_IMAGE_BYTES,
        MAX_IMAGE_DIM as MAX_IMAGE_DIM,
        MAX_IMAGE_PIXELS as MAX_IMAGE_PIXELS,
        DecodeVisionImage as DecodeVisionImage,
        MaskDecodeMode as MaskDecodeMode,
        PngMaskDecodeMode as PngMaskDecodeMode,
        decode_mask_payload as decode_mask_payload,
        decode_mask_png as decode_mask_png,
        decode_panoptic_mask_payload as decode_panoptic_mask_payload,
        decode_rgb_bytes as decode_rgb_bytes,
        decode_rgb_file as decode_rgb_file,
        decode_rgb_payload as decode_rgb_payload,
        normalize_rgb_array as normalize_rgb_array,
        validate_image_bytes as validate_image_bytes,
        validate_image_dimensions as validate_image_dimensions,
        validate_image_file as validate_image_file,
    )
    from xylax.vision.host.field_targets import (
        CameraTargetConfig as CameraTargetConfig,
        DepthTargetConfig as DepthTargetConfig,
        FlowTargetConfig as FlowTargetConfig,
        UncertaintyTargetConfig as UncertaintyTargetConfig,
    )
    from xylax.vision.host.filters import (
        correlate_hwc as correlate_hwc,
        depthwise_hwc as depthwise_hwc,
        gaussian_blur_hwc as gaussian_blur_hwc,
        gaussian_filter2d as gaussian_filter2d,
        gaussian_kernel_1d as gaussian_kernel_1d,
        reflect_indices as reflect_indices,
        reflect_pad_hwc as reflect_pad_hwc,
        splat_points as splat_points,
    )
    from xylax.vision.host.geometry import (
        DecodeAndDenseGeometryTransform as DecodeAndDenseGeometryTransform,
        DenseGeometryConfig as DenseGeometryConfig,
        DenseGeometryTransform as DenseGeometryTransform,
        PairedSegmentationCropTransform as PairedSegmentationCropTransform,
        PairedSegmentationEvalTransform as PairedSegmentationEvalTransform,
        SpatialView as SpatialView,
        ValidateDenseSample as ValidateDenseSample,
        center_dense_crop as center_dense_crop,
        dense_views_from_files as dense_views_from_files,
        read_original_mask as read_original_mask,
        replay_dense_geometry as replay_dense_geometry,
        resolve_eval_canvas as resolve_eval_canvas,
        restore_boxes as restore_boxes,
        restore_boxes_3d as restore_boxes_3d,
        restore_dense_ids as restore_dense_ids,
        restore_dense_predictions as restore_dense_predictions,
        restore_dense_scores as restore_dense_scores,
        restore_flow as restore_flow,
        restore_intrinsics as restore_intrinsics,
        sample_dense_geometry as sample_dense_geometry,
        train_input_size as train_input_size,
        validate_dense_sample as validate_dense_sample,
    )
    from xylax.vision.host.heatmaps import (
        bboxes_to_gaussian_heatmaps as bboxes_to_gaussian_heatmaps,
        bboxes_to_heatmaps as bboxes_to_heatmaps,
    )
    from xylax.vision.host.horizon import (
        Horizon as Horizon,
        horizon_coordinates as horizon_coordinates,
        horizon_pixel_coordinates as horizon_pixel_coordinates,
    )
    from xylax.vision.host.instance_targets import (
        InstanceTargetConfig as InstanceTargetConfig,
    )
    from xylax.vision.host.panoptic_targets import (
        PanopticTargetConfig as PanopticTargetConfig,
        decode_panoptic_rgb as decode_panoptic_rgb,
        panoptic_map_to_semantic as panoptic_map_to_semantic,
        panoptic_map_to_targets as panoptic_map_to_targets,
        validate_panoptic_sample as validate_panoptic_sample,
    )
    from xylax.vision.host.poisson import (
        ERODE_ITERATIONS as ERODE_ITERATIONS,
        clone_bounds as clone_bounds,
        clone_region as clone_region,
        seamless_clone as seamless_clone,
        solve_poisson_dirichlet as solve_poisson_dirichlet,
    )
    from xylax.vision.host.semantic_targets import (
        SemanticTargetConfig as SemanticTargetConfig,
        expand_target_index_map as expand_target_index_map,
        semantic_class_map as semantic_class_map,
        semantic_map_to_targets as semantic_map_to_targets,
    )

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "decode": (
        "DecodeVisionImage",
        "MAX_IMAGE_BYTES",
        "MAX_IMAGE_DIM",
        "MAX_IMAGE_PIXELS",
        "MaskDecodeMode",
        "PngMaskDecodeMode",
        "decode_mask_payload",
        "decode_mask_png",
        "decode_panoptic_mask_payload",
        "decode_rgb_bytes",
        "decode_rgb_file",
        "decode_rgb_payload",
        "normalize_rgb_array",
        "validate_image_bytes",
        "validate_image_dimensions",
        "validate_image_file",
    ),
    "crops": (
        "ClassificationCropTransform",
        "DINOv2MultiCropTransform",
        "EvalCropTransform",
        "EvalViewTransform",
        "center_crop_uint8",
        "eval_view_count",
        "eval_view_descriptors",
        "random_crop_with_pad_uint8",
        "random_resized_crop_uint8",
        "resize_rgb_uint8",
        "resize_short_side_uint8",
        "resolve_eval_resize_size",
        "sample_random_resized_crop_box",
    ),
    "filters": (
        "correlate_hwc",
        "depthwise_hwc",
        "gaussian_blur_hwc",
        "gaussian_filter2d",
        "gaussian_kernel_1d",
        "reflect_indices",
        "reflect_pad_hwc",
        "splat_points",
    ),
    "auto_augment": (
        "RAND_AUGMENT_OPS",
        "RAND_AUGMENT_SPATIAL_OPS",
        "RandAugment",
        "TrivialAugment",
        "TrivialAugmentWide",
        "apply_pil_op",
        "apply_rand_augment",
        "apply_trivial_augment",
    ),
    "colorspace": (
        "GREY_EDGE_SIGMA_PER_1024_PX",
        "MINKOWSKI_ORDER",
        "estimate_illuminant",
        "lab_to_rgb",
        "linear_to_srgb",
        "rgb_to_lab",
        "srgb_to_linear",
    ),
    "horizon": (
        "Horizon",
        "horizon_coordinates",
        "horizon_pixel_coordinates",
    ),
    "compositing": (
        "BLENDING_MODES",
        "COMPOSITE_VERSION",
        "LABEL_ALPHA_THRESHOLD",
        "PLACEMENT_SCALES",
        "REFERENCE_WIDTH",
        "BlendingRule",
        "CompositeDescriptor",
        "CompositeResult",
        "Instance",
        "PasteRecord",
        "PlacementRule",
        "composite_instances",
    ),
    "poisson": (
        "ERODE_ITERATIONS",
        "clone_bounds",
        "clone_region",
        "seamless_clone",
        "solve_poisson_dirichlet",
    ),
    "heatmaps": (
        "bboxes_to_gaussian_heatmaps",
        "bboxes_to_heatmaps",
    ),
    "geometry": (
        "DecodeAndDenseGeometryTransform",
        "DenseGeometryConfig",
        "DenseGeometryTransform",
        "PairedSegmentationCropTransform",
        "PairedSegmentationEvalTransform",
        "SpatialView",
        "ValidateDenseSample",
        "center_dense_crop",
        "dense_views_from_files",
        "read_original_mask",
        "replay_dense_geometry",
        "resolve_eval_canvas",
        "restore_boxes",
        "restore_boxes_3d",
        "restore_dense_predictions",
        "restore_dense_ids",
        "restore_dense_scores",
        "restore_flow",
        "restore_intrinsics",
        "sample_dense_geometry",
        "train_input_size",
        "validate_dense_sample",
    ),
    "semantic_targets": (
        "SemanticTargetConfig",
        "expand_target_index_map",
        "semantic_class_map",
        "semantic_map_to_targets",
    ),
    "instance_targets": ("InstanceTargetConfig",),
    "field_targets": (
        "CameraTargetConfig",
        "DepthTargetConfig",
        "FlowTargetConfig",
        "UncertaintyTargetConfig",
    ),
    "panoptic_targets": (
        "PanopticTargetConfig",
        "decode_panoptic_rgb",
        "panoptic_map_to_semantic",
        "panoptic_map_to_targets",
        "validate_panoptic_sample",
    ),
}

__all__ = sorted(name for names in _SUBMODULE_EXPORTS.values() for name in names)

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
