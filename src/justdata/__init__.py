"""Top-level justdata package with PEP 562 lazy exports preserving host isolation."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "2.0.0.dev0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "admit_inventory": ("justdata.core._inventory_v2", "admit_inventory"),
    "open_inventory": ("justdata.core._inventory_v2", "open_inventory"),
    "load": ("justdata.jax.loader", "load"),
    "load_inventory": ("justdata.jax.loader", "load_inventory"),
    "load_replay_epoch": ("justdata.jax.loader", "load_replay_epoch"),
    "compute_feature_stats": ("justdata.jax.stats", "compute_feature_stats"),
    "PipelineBundle": ("justdata.jax.loader", "PipelineBundle"),
    "ReplayEpoch": ("justdata.jax.loader", "ReplayEpoch"),
    "create_corruption_datasets": (
        "justdata.corruptions",
        "create_corruption_datasets",
    ),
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
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
