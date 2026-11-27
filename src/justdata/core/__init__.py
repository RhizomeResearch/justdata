"""Modality-neutral core package (lazy legacy TF/TFDS exports keep host imports isolated)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from justdata.core.executed_config import ExecutedConfig, canonical_config_json
from justdata.core.protocols import (
    ArraySpec,
    BatchSchema,
    DeviceOp,
    DeviceTransform,
    HostTransform,
    RecordSource,
)
from justdata.core.registry import (
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    DataPipeline,
    DatasetInfo,
    Registry,
    get_dataset_info,
    get_pipeline,
    get_pipeline_for_dataset,
    get_task_for_dataset,
    has_pipeline,
    list_pipelines,
    register_dataset,
    register_pipeline,
)
from justdata.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    TopologySpec,
    _SerializableConfig,
)

if TYPE_CHECKING:
    from justdata.core.adapters import get_adapter, register_adapter
    from justdata.core.cache import CacheError, CachePolicy, inspect_cache
    from justdata.core.execution import configure_tensorflow_cpu
    from justdata.core.filters import (
        MetadataFilter,
        filter_by_metadata,
        groupby_metadata,
        metadata_filter_predicate,
    )
    from justdata.core.finalization import finalize_dataset
    from justdata.core.inventory import (
        AdmittedInventory,
        InventoryAsset,
        InventoryFilter,
        InventoryLoadError,
        InventoryRecord,
        InventorySource,
        admit_inventory,
        load_inventory,
        open_inventory,
    )
    from justdata.core.loader import fetch_ds, load_ds
    from justdata.core.metadata import (
        MetadataSidecar,
        apply_metadata_mode,
        numeric_metadata,
        stable_int64_hash,
    )
    from justdata.core.presets import (
        ResolvedPreset,
        get_dataset_presets,
        get_resolved_preset,
        merge_with_presets,
        register_preset,
    )
    from justdata.core.replay import (
        ReplayEpoch,
        ReplayError,
        ReplayState,
        count_real_examples,
        load_replay_epoch,
    )
    from justdata.core.sources import (
        get_source_loader,
        register_default_source_loader,
        register_source_loader,
        source_cache_dir,
    )
    from justdata.core.stats import (
        WelfordAccumulator,
        accumulate_batch_stats,
        compute_feature_stats,
        make_stats_iterator,
    )

# Transitional TF/TFDS-bearing modules stay lazy so importing `justdata.core` or pure v2
# submodules never drags `tensorflow`, `tensorflow_datasets`, `jax`, or `scipy` into host processes.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AdmittedInventory": ("justdata.core.inventory", "AdmittedInventory"),
    "CacheError": ("justdata.core.cache", "CacheError"),
    "CachePolicy": ("justdata.core.cache", "CachePolicy"),
    "InventoryAsset": ("justdata.core.inventory", "InventoryAsset"),
    "InventoryFilter": ("justdata.core.inventory", "InventoryFilter"),
    "InventoryLoadError": ("justdata.core.inventory", "InventoryLoadError"),
    "InventoryRecord": ("justdata.core.inventory", "InventoryRecord"),
    "InventorySource": ("justdata.core.inventory", "InventorySource"),
    "MetadataFilter": ("justdata.core.filters", "MetadataFilter"),
    "MetadataSidecar": ("justdata.core.metadata", "MetadataSidecar"),
    "ReplayEpoch": ("justdata.core.replay", "ReplayEpoch"),
    "ReplayError": ("justdata.core.replay", "ReplayError"),
    "ReplayState": ("justdata.core.replay", "ReplayState"),
    "ResolvedPreset": ("justdata.core.presets", "ResolvedPreset"),
    "WelfordAccumulator": ("justdata.core.stats", "WelfordAccumulator"),
    "accumulate_batch_stats": ("justdata.core.stats", "accumulate_batch_stats"),
    "admit_inventory": ("justdata.core.inventory", "admit_inventory"),
    "apply_metadata_mode": ("justdata.core.metadata", "apply_metadata_mode"),
    "compute_feature_stats": ("justdata.core.stats", "compute_feature_stats"),
    "configure_tensorflow_cpu": (
        "justdata.core.execution",
        "configure_tensorflow_cpu",
    ),
    "count_real_examples": ("justdata.core.replay", "count_real_examples"),
    "fetch_ds": ("justdata.core.loader", "fetch_ds"),
    "filter_by_metadata": ("justdata.core.filters", "filter_by_metadata"),
    "finalize_dataset": ("justdata.core.finalization", "finalize_dataset"),
    "get_adapter": ("justdata.core.adapters", "get_adapter"),
    "get_dataset_presets": ("justdata.core.presets", "get_dataset_presets"),
    "get_resolved_preset": ("justdata.core.presets", "get_resolved_preset"),
    "get_source_loader": ("justdata.core.sources", "get_source_loader"),
    "groupby_metadata": ("justdata.core.filters", "groupby_metadata"),
    "inspect_cache": ("justdata.core.cache", "inspect_cache"),
    "load_ds": ("justdata.core.loader", "load_ds"),
    "load_inventory": ("justdata.core.inventory", "load_inventory"),
    "load_replay_epoch": ("justdata.core.replay", "load_replay_epoch"),
    "make_stats_iterator": ("justdata.core.stats", "make_stats_iterator"),
    "merge_with_presets": ("justdata.core.presets", "merge_with_presets"),
    "metadata_filter_predicate": (
        "justdata.core.filters",
        "metadata_filter_predicate",
    ),
    "numeric_metadata": ("justdata.core.metadata", "numeric_metadata"),
    "open_inventory": ("justdata.core.inventory", "open_inventory"),
    "register_adapter": ("justdata.core.adapters", "register_adapter"),
    "register_default_source_loader": (
        "justdata.core.sources",
        "register_default_source_loader",
    ),
    "register_preset": ("justdata.core.presets", "register_preset"),
    "register_source_loader": ("justdata.core.sources", "register_source_loader"),
    "source_cache_dir": ("justdata.core.sources", "source_cache_dir"),
    "stable_int64_hash": ("justdata.core.metadata", "stable_int64_hash"),
}

__all__ = [
    "AdmittedInventory",
    "ArraySpec",
    "BatchSchema",
    "CacheError",
    "CachePolicy",
    "DATASET_REGISTRY",
    "DataPipeline",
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
    "ReplayEpoch",
    "ReplayError",
    "ReplayState",
    "ResolvedPreset",
    "TopologySpec",
    "WelfordAccumulator",
    "_SerializableConfig",
    "accumulate_batch_stats",
    "admit_inventory",
    "apply_metadata_mode",
    "canonical_config_json",
    "compute_feature_stats",
    "configure_tensorflow_cpu",
    "count_real_examples",
    "fetch_ds",
    "filter_by_metadata",
    "finalize_dataset",
    "get_adapter",
    "get_dataset_info",
    "get_dataset_presets",
    "get_pipeline",
    "get_pipeline_for_dataset",
    "get_resolved_preset",
    "get_source_loader",
    "get_task_for_dataset",
    "groupby_metadata",
    "has_pipeline",
    "inspect_cache",
    "list_pipelines",
    "load_ds",
    "load_inventory",
    "load_replay_epoch",
    "make_stats_iterator",
    "merge_with_presets",
    "metadata_filter_predicate",
    "numeric_metadata",
    "open_inventory",
    "register_adapter",
    "register_dataset",
    "register_default_source_loader",
    "register_pipeline",
    "register_preset",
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
