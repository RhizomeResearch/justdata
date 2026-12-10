"""Canonical multimodal vision+text sample key constants and TypedDict (JAX-free)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypedDict

from xylax.text.schema import (
    ATTENTION_MASK,
    INPUT_IDS,
    LABEL,
    METADATA,
    TEXT,
    TEXT_PAIR,
    TOKEN_TYPE_IDS,
)

if TYPE_CHECKING:
    import numpy as np

IMAGE = "image"
PATH = "path"


class VisionTextSample(TypedDict, total=False):
    """Canonical host/device vision+text sample mapping."""

    image: Any
    path: str
    text: str | list[str]
    text_pair: str
    input_ids: np.ndarray
    attention_mask: np.ndarray
    token_type_ids: np.ndarray
    label: Any
    metadata: Mapping[str, Any]


__all__ = [
    "ATTENTION_MASK",
    "IMAGE",
    "INPUT_IDS",
    "LABEL",
    "METADATA",
    "PATH",
    "TEXT",
    "TEXT_PAIR",
    "TOKEN_TYPE_IDS",
    "VisionTextSample",
]
