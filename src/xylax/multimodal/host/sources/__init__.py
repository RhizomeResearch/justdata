"""JAX-free multimodal release builders (PEP 562 lazy exports)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports

if TYPE_CHECKING:
    from xylax.multimodal.host.sources.mm_imdb import (
        MM_IMDB_23_GENRES,
        MMImdbVersion,
        from_mm_imdb,
    )

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "mm_imdb": (
        "MM_IMDB_23_GENRES",
        "MMImdbVersion",
        "from_mm_imdb",
    ),
}

__all__ = [
    "MMImdbVersion",
    "MM_IMDB_23_GENRES",
    "from_mm_imdb",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_SUBMODULE_EXPORTS,
)
