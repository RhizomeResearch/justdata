"""Canonical text sample schema constants and TypedDict (JAX-free)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    import numpy as np

TEXT = "text"
TEXT_PAIR = "text_pair"
INPUT_IDS = "input_ids"
ATTENTION_MASK = "attention_mask"
TOKEN_TYPE_IDS = "token_type_ids"
LABEL = "label"
METADATA = "metadata"


class TextSample(TypedDict, total=False):
    """Canonical text record/batch keys before and after host tokenization."""

    text: str | list[str]
    text_pair: str
    input_ids: np.ndarray
    attention_mask: np.ndarray
    token_type_ids: np.ndarray
    label: Any
    metadata: Mapping[str, Any]


__all__ = [
    "ATTENTION_MASK",
    "INPUT_IDS",
    "LABEL",
    "METADATA",
    "TEXT",
    "TEXT_PAIR",
    "TOKEN_TYPE_IDS",
    "TextSample",
]
