"""Text modality package with eager JAX-free registration and lazy PEP 562 exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports
from xylax.text import datasets, presets, schema, specs
from xylax.text.schema import (
    ATTENTION_MASK,
    INPUT_IDS,
    LABEL,
    METADATA,
    TEXT,
    TEXT_PAIR,
    TOKEN_TYPE_IDS,
    TextSample,
)
from xylax.text.specs import (
    MultiTextPolicy,
    TextEvalTruncationMode,
    TextSpec,
    TextTruncationMode,
    TokenizerConfig,
    TokenizerSourceKind,
)

if TYPE_CHECKING:
    from xylax.text import host
    from xylax.text.host.sources.uk_lex import from_uk_lex

__all__ = [
    "ATTENTION_MASK",
    "INPUT_IDS",
    "LABEL",
    "METADATA",
    "MultiTextPolicy",
    "TEXT",
    "TEXT_PAIR",
    "TOKEN_TYPE_IDS",
    "TextEvalTruncationMode",
    "TextSample",
    "TextSpec",
    "TextTruncationMode",
    "TokenizerConfig",
    "TokenizerSourceKind",
    "datasets",
    "from_uk_lex",
    "host",
    "presets",
    "schema",
    "specs",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodules=("host",),
    submodule_exports={"host.sources.uk_lex": ("from_uk_lex",)},
)
