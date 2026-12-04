"""Top-level justdata package with PEP 562 lazy exports preserving host isolation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from justdata._lazy import bind_lazy_exports

if TYPE_CHECKING:
    from justdata import sources
    from justdata.core.inventory import admit_inventory, open_inventory
    from justdata.corruptions import create_corruption_datasets
    from justdata.jax.loader import (
        PipelineBundle,
        ReplayEpoch,
        load,
        load_inventory,
        load_replay_epoch,
    )
    from justdata.jax.stats import compute_feature_stats

__version__ = "2.0.0"

_LAZY_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "justdata.core.inventory": ("admit_inventory", "open_inventory"),
    "justdata.jax.loader": (
        "PipelineBundle",
        "ReplayEpoch",
        "load",
        "load_inventory",
        "load_replay_epoch",
    ),
    "justdata.jax.stats": ("compute_feature_stats",),
    "justdata.corruptions": ("create_corruption_datasets",),
}

__all__ = [
    "PipelineBundle",
    "ReplayEpoch",
    "__version__",
    "admit_inventory",
    "compute_feature_stats",
    "create_corruption_datasets",
    "load",
    "load_inventory",
    "load_replay_epoch",
    "open_inventory",
    "sources",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_LAZY_SUBMODULE_EXPORTS,
    submodules=("sources",),
)
