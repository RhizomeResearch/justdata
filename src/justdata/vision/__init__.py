"""Vision modality package with eager JAX-free registration and lazy PEP 562 exports."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Eagerly import JAX/TF/SciPy-free registration and spec modules.
# `pipelines` remains eagerly imported while legacy v1 pipeline callers coexist
# (it has zero top-level TF/JAX/SciPy imports).
from justdata.vision import datasets, pipelines, presets, specs
from justdata.vision.specs import (
    IMAGENET_MEAN,
    IMAGENET_NORM,
    IMAGENET_STD,
    ColorJitterConfig,
    DenseGeometryConfig,
    EvalViewConfig,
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
        augmentations,
        corruptions,
        device,
        eval_buckets,
        host,
        minic,
        sources,
    )
    from justdata.vision.eval_buckets import load_bucketed_eval

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "augmentations",
        "corruptions",
        "device",
        "eval_buckets",
        "host",
        "minic",
        "sources",
    }
)

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "load_bucketed_eval": ("justdata.vision.eval_buckets", "load_bucketed_eval"),
}

__all__ = [
    "ColorJitterConfig",
    "DenseGeometryConfig",
    "EvalViewConfig",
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
    "augmentations",
    "corruptions",
    "datasets",
    "device",
    "eval_buckets",
    "host",
    "load_bucketed_eval",
    "minic",
    "pipelines",
    "presets",
    "sources",
    "specs",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f"justdata.vision.{name}")
        globals()[name] = module
        return module
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
