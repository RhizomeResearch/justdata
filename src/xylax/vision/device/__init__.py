"""Pure-JAX device operations and stage builders for vision pipelines."""

from __future__ import annotations

from xylax.vision.device.geometry import upsample_logits_to_canvas
from xylax.vision.device.masking import (
    IBOTBlockMaskOp,
    compute_ibot_mask_weights,
    sample_ibot_block_mask,
    sample_ibot_block_masks_batch,
)
from xylax.vision.device.mixing import (
    LabelMixMode,
    MixupCutMixOp,
    PrepareLabelsOp,
    RandomErasingOp,
    random_erasing_batch,
)
from xylax.vision.device.normalize import (
    IMAGENET_MEAN,
    IMAGENET_NORM,
    IMAGENET_STD,
    NormalizationMode,
    NormalizeImage,
    PadMode,
    PermuteNHWCToNCHW,
    ScaleUint8ToFloat32,
    normalize_mean_std,
    normalize_per_image,
    permute_nhwc_to_nchw,
    scale_uint8_to_float32,
)
from xylax.vision.device.photometric import (
    ColorJitterOp,
    DINOv2PhotometricOp,
    GaussianBlur9x9Op,
    PhotometricDistortionOp,
    RandomGrayscaleOp,
    SolarizeOp,
    adjust_brightness,
    adjust_contrast,
    adjust_hue,
    adjust_saturation,
    gaussian_blur_9x9,
    hsv_to_rgb,
    rgb_to_grayscale_3ch,
    rgb_to_hsv,
    solarize_image,
)
from xylax.vision.device.pipelines import (
    build_classification_device_stage,
    build_dense_device_stage,
    build_dinov2_device_stage,
)
from xylax.vision.device.targets import (
    ExpandTargetIndexMapOp,
    expand_target_index_map,
)

__all__ = [
    "ColorJitterOp",
    "DINOv2PhotometricOp",
    "ExpandTargetIndexMapOp",
    "GaussianBlur9x9Op",
    "IBOTBlockMaskOp",
    "IMAGENET_MEAN",
    "IMAGENET_NORM",
    "IMAGENET_STD",
    "LabelMixMode",
    "MixupCutMixOp",
    "NormalizationMode",
    "NormalizeImage",
    "PadMode",
    "PermuteNHWCToNCHW",
    "PhotometricDistortionOp",
    "PrepareLabelsOp",
    "RandomErasingOp",
    "RandomGrayscaleOp",
    "ScaleUint8ToFloat32",
    "SolarizeOp",
    "adjust_brightness",
    "adjust_contrast",
    "adjust_hue",
    "adjust_saturation",
    "build_classification_device_stage",
    "build_dense_device_stage",
    "build_dinov2_device_stage",
    "compute_ibot_mask_weights",
    "expand_target_index_map",
    "gaussian_blur_9x9",
    "hsv_to_rgb",
    "normalize_mean_std",
    "normalize_per_image",
    "permute_nhwc_to_nchw",
    "random_erasing_batch",
    "rgb_to_grayscale_3ch",
    "rgb_to_hsv",
    "sample_ibot_block_mask",
    "sample_ibot_block_masks_batch",
    "scale_uint8_to_float32",
    "solarize_image",
    "upsample_logits_to_canvas",
]
