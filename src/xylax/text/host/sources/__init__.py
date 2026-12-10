"""JAX-free text local release builders with PEP 562 lazy exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports

if TYPE_CHECKING:
    from xylax.text.host.sources.uk_lex import (
        UK_LEX_18_LABELS,
        UK_LEX_69_LABELS,
        UKLexSplit,
        UKLexSubset,
        from_uk_lex,
    )

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "uk_lex": (
        "UK_LEX_18_LABELS",
        "UK_LEX_69_LABELS",
        "UKLexSplit",
        "UKLexSubset",
        "from_uk_lex",
    ),
}

__all__ = [
    "UKLexSplit",
    "UKLexSubset",
    "UK_LEX_18_LABELS",
    "UK_LEX_69_LABELS",
    "from_uk_lex",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
