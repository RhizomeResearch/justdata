"""Vision modality package with eager JAX-free registration and lazy PEP 562 exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports

# Eagerly import JAX-free registration and spec modules.
from xylax.vision import datasets, presets, specs
from xylax.vision.specs import (
    CLIP_NORM,
    IMAGENET_MEAN,
    IMAGENET_NORM,
    IMAGENET_STD,
    CameraTargetConfig,
    ColorJitterConfig,
    DenseGeometryConfig,
    DepthTargetConfig,
    EvalViewConfig,
    FlowTargetConfig,
    IBOTMaskingConfig,
    InstanceTargetConfig,
    PanopticTargetConfig,
    PhotometricDistortionConfig,
    RandAugmentConfig,
    SemanticTargetConfig,
    TrivialAugmentConfig,
    UncertaintyTargetConfig,
    VisionClassificationSpec,
    VisionDenseSpec,
    VisionDINOv2Spec,
    VisionPairedSegmentationSpec,
)

if TYPE_CHECKING:
    from xylax.vision import (
        device,
        eval_buckets,
        host,
        minic,
        pipelines,
    )
    from xylax.vision.eval_buckets import load_bucketed_eval

__all__ = [
    "CLIP_NORM",
    "CameraTargetConfig",
    "ColorJitterConfig",
    "DenseGeometryConfig",
    "DepthTargetConfig",
    "EvalViewConfig",
    "FlowTargetConfig",
    "IBOTMaskingConfig",
    "IMAGENET_MEAN",
    "IMAGENET_NORM",
    "IMAGENET_STD",
    "InstanceTargetConfig",
    "PanopticTargetConfig",
    "PhotometricDistortionConfig",
    "RandAugmentConfig",
    "SemanticTargetConfig",
    "TrivialAugmentConfig",
    "UncertaintyTargetConfig",
    "VisionClassificationSpec",
    "VisionDINOv2Spec",
    "VisionDenseSpec",
    "VisionPairedSegmentationSpec",
    "datasets",
    "device",
    "eval_buckets",
    "host",
    "load_bucketed_eval",
    "minic",
    "pipelines",
    "presets",
    "specs",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodules=("device", "eval_buckets", "host", "minic", "pipelines"),
    submodule_exports={"eval_buckets": ("load_bucketed_eval",)},
)
