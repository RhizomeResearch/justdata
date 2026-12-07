"""Vision modality package with eager JAX-free registration and lazy PEP 562 exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from justdata._lazy import bind_lazy_exports

# Eagerly import JAX-free registration and spec modules.
from justdata.vision import datasets, presets, specs
from justdata.vision.specs import (
    IMAGENET_MEAN,
    IMAGENET_NORM,
    IMAGENET_STD,
    ColorJitterConfig,
    DenseGeometryConfig,
    EvalViewConfig,
    IBOTMaskingConfig,
    PanopticGeometryConfig,
    PhotometricDistortionConfig,
    RandAugmentConfig,
    TrivialAugmentConfig,
    VisionClassificationSpec,
    VisionDINOv2Spec,
    VisionPanopticSpec,
    VisionSegmentationSpec,
)

if TYPE_CHECKING:
    from justdata.vision import (
        device,
        eval_buckets,
        host,
        minic,
        pipelines,
    )
    from justdata.vision.eval_buckets import load_bucketed_eval

__all__ = [
    "ColorJitterConfig",
    "DenseGeometryConfig",
    "EvalViewConfig",
    "IBOTMaskingConfig",
    "IMAGENET_MEAN",
    "IMAGENET_NORM",
    "IMAGENET_STD",
    "PanopticGeometryConfig",
    "PhotometricDistortionConfig",
    "RandAugmentConfig",
    "TrivialAugmentConfig",
    "VisionClassificationSpec",
    "VisionDINOv2Spec",
    "VisionPanopticSpec",
    "VisionSegmentationSpec",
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
