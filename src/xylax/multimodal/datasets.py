"""Multimodal dataset metadata and release-builder lazy exports (JAX-free)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports
from xylax.core.registry import DATASET_REGISTRY, DatasetInfo
from xylax.sources.uris import register_builtin_uri_loaders

if TYPE_CHECKING:
    from xylax.multimodal.host.sources.mm_imdb import from_mm_imdb

_BUILDERS: dict[str, tuple[str, ...]] = {
    "host.sources.mm_imdb": ("from_mm_imdb",),
}

__all__ = ["from_mm_imdb"]

__getattr__, __dir__ = bind_lazy_exports(
    "xylax.multimodal",
    globals(),
    submodule_exports=_BUILDERS,
)

_MULTIMODAL_DATASETS: tuple[DatasetInfo, ...] = (
    DatasetInfo(
        "mm_imdb",
        "multimodal",
        "multi_label_classification",
        "multimodal_fusion_224",
        builder=f"{__name__}.from_mm_imdb",
    ),
    DatasetInfo(
        "arxivcap",
        "multimodal",
        "multi_label_classification",
        "biomedclip_224",
    ),
    DatasetInfo(
        "biomedica",
        "multimodal",
        "multi_label_classification",
        "biomedclip_224",
    ),
)

for _info in _MULTIMODAL_DATASETS:
    DATASET_REGISTRY.register(_info.name, _info)

register_builtin_uri_loaders()
