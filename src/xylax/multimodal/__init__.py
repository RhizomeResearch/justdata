"""Multimodal vision+text package with eager JAX-free registration and lazy PEP 562 exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports
from xylax.multimodal import datasets, presets, schema, specs
from xylax.multimodal.presets import SIGLIP_NORM
from xylax.multimodal.schema import (
    ATTENTION_MASK,
    IMAGE,
    INPUT_IDS,
    LABEL,
    METADATA,
    PATH,
    TEXT,
    TEXT_PAIR,
    TOKEN_TYPE_IDS,
    VisionTextSample,
)
from xylax.multimodal.specs import VisionTextSpec

if TYPE_CHECKING:
    from xylax.multimodal import host
    from xylax.multimodal.host.sources.mm_imdb import from_mm_imdb

__all__ = [
    "ATTENTION_MASK",
    "IMAGE",
    "INPUT_IDS",
    "LABEL",
    "METADATA",
    "PATH",
    "SIGLIP_NORM",
    "TEXT",
    "TEXT_PAIR",
    "TOKEN_TYPE_IDS",
    "VisionTextSample",
    "VisionTextSpec",
    "datasets",
    "from_mm_imdb",
    "host",
    "presets",
    "schema",
    "specs",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodules=("host",),
    submodule_exports={"host.sources.mm_imdb": ("from_mm_imdb",)},
)
