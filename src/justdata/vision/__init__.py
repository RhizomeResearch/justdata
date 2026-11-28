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
    EvalViewConfig,
    PhotometricDistortionConfig,
    RandAugmentConfig,
    TrivialAugmentConfig,
    VisionClassificationSpec,
    VisionDINOv2Spec,
)

if TYPE_CHECKING:
    from justdata.vision import (
        augmentations,
        corruptions,
        device,
        host,
        minic,
        sources,
    )

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "augmentations",
        "corruptions",
        "device",
        "host",
        "minic",
        "sources",
    }
)

__all__ = [
    "ColorJitterConfig",
    "EvalViewConfig",
    "IMAGENET_MEAN",
    "IMAGENET_NORM",
    "IMAGENET_STD",
    "PhotometricDistortionConfig",
    "RandAugmentConfig",
    "TrivialAugmentConfig",
    "VisionClassificationSpec",
    "VisionDINOv2Spec",
    "augmentations",
    "corruptions",
    "datasets",
    "device",
    "host",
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
