"""Text dataset metadata and release-builder lazy exports (JAX-free)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports
from xylax.core.registry import DATASET_REGISTRY, DatasetInfo
from xylax.sources.uris import register_builtin_uri_loaders

if TYPE_CHECKING:
    from xylax.text.host.sources.uk_lex import from_uk_lex

_BUILDERS: dict[str, tuple[str, ...]] = {
    "host.sources.uk_lex": ("from_uk_lex",),
}

__all__ = ["from_uk_lex"]

__getattr__, __dir__ = bind_lazy_exports(
    "xylax.text",
    globals(),
    submodule_exports=_BUILDERS,
)

_TEXT_DATASETS: tuple[DatasetInfo, ...] = (
    DatasetInfo(
        "uk_lex",
        "text",
        "multi_label_classification",
        "modernbert",
        builder=f"{__name__}.from_uk_lex",
    ),
)

for _info in _TEXT_DATASETS:
    DATASET_REGISTRY.register(_info.name, _info)

register_builtin_uri_loaders()
