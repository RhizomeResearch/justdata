"""Modality-neutral JAX- and Grain-free core package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from justdata.core.executed_config import ExecutedConfig, canonical_config_json
from justdata.core.filters import (
    MetadataFilter,
    filter_by_metadata,
    groupby_metadata,
)
from justdata.core.metadata import (
    MetadataSidecar,
    apply_metadata_mode,
    numeric_metadata,
    stable_int64_hash,
)
from justdata.core.protocols import (
    ArraySpec,
    BatchSchema,
    DeviceOp,
    DeviceTransform,
    HostTransform,
    RecordSource,
)
from justdata.core.registry import (
    ACOUSTIC_CORRUPTION_REGISTRY,
    CORRUPTION_REGISTRIES,
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    VISION_CORRUPTION_REGISTRY,
    DatasetInfo,
    Registry,
    get_corruption_registry,
)
from justdata.core.replay import (
    ReplayError,
    ReplayState,
    count_real_examples,
)
from justdata.core.sources import (
    get_source_loader,
    register_source_loader,
    source_cache_dir,
)
from justdata.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    TopologySpec,
    _SerializableConfig,
)
from justdata.core.stats import (
    WelfordAccumulator,
    accumulate_batch_stats,
)

if TYPE_CHECKING:
    from justdata.core.cache import CacheError, CachePolicy, inspect_cache
    from justdata.core.inventory import (
        AdmittedInventory,
        InventoryAsset,
        InventoryFilter,
        InventoryLoadError,
        InventoryRecord,
        InventorySource,
        admit_inventory,
        open_inventory,
    )

# Keep Arrow-backed storage modules lazy on top-level `justdata.core` import.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AdmittedInventory": ("justdata.core.inventory", "AdmittedInventory"),
    "CacheError": ("justdata.core.cache", "CacheError"),
    "CachePolicy": ("justdata.core.cache", "CachePolicy"),
    "InventoryAsset": ("justdata.core.inventory", "InventoryAsset"),
    "InventoryFilter": ("justdata.core.inventory", "InventoryFilter"),
    "InventoryLoadError": ("justdata.core.inventory", "InventoryLoadError"),
    "InventoryRecord": ("justdata.core.inventory", "InventoryRecord"),
    "InventorySource": ("justdata.core.inventory", "InventorySource"),
    "admit_inventory": ("justdata.core.inventory", "admit_inventory"),
    "inspect_cache": ("justdata.core.cache", "inspect_cache"),
    "open_inventory": ("justdata.core.inventory", "open_inventory"),
}

__all__ = [
    "ACOUSTIC_CORRUPTION_REGISTRY",
    "AdmittedInventory",
    "ArraySpec",
    "BatchSchema",
    "CORRUPTION_REGISTRIES",
    "CacheError",
    "CachePolicy",
    "DATASET_REGISTRY",
    "DatasetInfo",
    "DeviceOp",
    "DeviceTransform",
    "ExecutedConfig",
    "HostStage",
    "HostTransform",
    "InventoryAsset",
    "InventoryFilter",
    "InventoryLoadError",
    "InventoryRecord",
    "InventorySource",
    "LoaderOptions",
    "MetadataFilter",
    "MetadataSidecar",
    "PRESET_REGISTRY",
    "PipelinePlan",
    "PipelineSpec",
    "RecordSource",
    "Registry",
    "ReplayError",
    "ReplayState",
    "TopologySpec",
    "VISION_CORRUPTION_REGISTRY",
    "WelfordAccumulator",
    "_SerializableConfig",
    "accumulate_batch_stats",
    "admit_inventory",
    "apply_metadata_mode",
    "canonical_config_json",
    "count_real_examples",
    "filter_by_metadata",
    "get_corruption_registry",
    "get_source_loader",
    "groupby_metadata",
    "inspect_cache",
    "numeric_metadata",
    "open_inventory",
    "register_source_loader",
    "source_cache_dir",
    "stable_int64_hash",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
