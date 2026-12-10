"""JAX-free CPU host text tokenization, transforms, and release builders (PEP 562)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports

if TYPE_CHECKING:
    from xylax.text.host import sources, tokenizer, transforms
    from xylax.text.host.sources import (
        UK_LEX_18_LABELS,
        UK_LEX_69_LABELS,
        UKLexSplit,
        UKLexSubset,
        from_uk_lex,
    )
    from xylax.text.host.tokenizer import (
        MAX_TOKENIZER_BYTES,
        MAX_TOKENIZER_CONFIG_BYTES,
        resolve_tokenizer,
    )
    from xylax.text.host.transforms import (
        MAX_TEXT_BYTES,
        MAX_TEXT_ITEMS,
        PackPretokenizedTextOp,
        SampleWindowAndFrameOp,
        TokenizeAndPackTextOp,
        TokenizeUnwindowedTextOp,
    )

_SUBMODULES: tuple[str, ...] = ("sources", "tokenizer", "transforms")

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "tokenizer": (
        "MAX_TOKENIZER_BYTES",
        "MAX_TOKENIZER_CONFIG_BYTES",
        "resolve_tokenizer",
    ),
    "transforms": (
        "MAX_TEXT_BYTES",
        "MAX_TEXT_ITEMS",
        "PackPretokenizedTextOp",
        "SampleWindowAndFrameOp",
        "TokenizeAndPackTextOp",
        "TokenizeUnwindowedTextOp",
    ),
    "sources": (
        "UK_LEX_18_LABELS",
        "UK_LEX_69_LABELS",
        "UKLexSplit",
        "UKLexSubset",
        "from_uk_lex",
    ),
}

__all__ = [
    "MAX_TEXT_BYTES",
    "MAX_TEXT_ITEMS",
    "MAX_TOKENIZER_BYTES",
    "MAX_TOKENIZER_CONFIG_BYTES",
    "PackPretokenizedTextOp",
    "SampleWindowAndFrameOp",
    "TokenizeAndPackTextOp",
    "TokenizeUnwindowedTextOp",
    "UKLexSplit",
    "UKLexSubset",
    "UK_LEX_18_LABELS",
    "UK_LEX_69_LABELS",
    "from_uk_lex",
    "resolve_tokenizer",
    "sources",
    "tokenizer",
    "transforms",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodules=_SUBMODULES,
    submodule_exports=_SUBMODULE_EXPORTS,
)
