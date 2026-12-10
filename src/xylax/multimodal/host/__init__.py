"""JAX-free multimodal CPU host helpers and release builders (PEP 562 lazy exports)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports

if TYPE_CHECKING:
    from xylax.multimodal.host import sources
    from xylax.multimodal.host.sources import (
        MM_IMDB_23_GENRES,
        MMImdbVersion,
        from_mm_imdb,
    )

_SUBMODULES: tuple[str, ...] = ("sources",)

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "sources": (
        "MM_IMDB_23_GENRES",
        "MMImdbVersion",
        "from_mm_imdb",
    ),
}

__all__ = [
    "MMImdbVersion",
    "MM_IMDB_23_GENRES",
    "from_mm_imdb",
    "sources",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodules=_SUBMODULES,
    submodule_exports=_SUBMODULE_EXPORTS,
)
