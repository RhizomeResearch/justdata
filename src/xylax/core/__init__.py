"""Modality-neutral JAX- and Grain-free core package."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xylax._lazy import bind_lazy_exports
from xylax.core.executed_config import ExecutedConfig, canonical_config_json
from xylax.core.filters import (
    MetadataFilter,
    filter_by_metadata,
    groupby_metadata,
)
from xylax.core.labels import NormalizeLabelTransform
from xylax.core.metadata import (
    RESERVED_METADATA_KEYS,
    MetadataSidecar,
    apply_metadata_mode,
    numeric_metadata,
    stable_int64_hash,
)
from xylax.core.protocols import (
    ArraySpec,
    BatchSchema,
    ColumnarMetadataSource,
    DeviceOp,
    DeviceTransform,
    HostTransform,
    ProvenanceMode,
    RecordSource,
    SourceProvenance,
    describe_source_tree,
    get_record_keys,
    get_source_provenance,
    release_source_handles,
    walk_record_sources,
)
from xylax.core.registry import (
    ACOUSTIC_CORRUPTION_REGISTRY,
    CORRUPTION_REGISTRIES,
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    VISION_CORRUPTION_REGISTRY,
    DatasetInfo,
    Registry,
    get_corruption_registry,
)
from xylax.core.replay import (
    ReplayError,
    ReplayState,
    count_real_examples,
)
from xylax.core.sources import (
    get_source_loader,
    register_source_loader,
    source_cache_dir,
)
from xylax.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    ResolvedArtifacts,
    SelectInputKeys,
    TopologySpec,
    _SerializableConfig,
)
from xylax.core.stats import (
    WelfordAccumulator,
    accumulate_batch_stats,
)

if TYPE_CHECKING:
    from xylax.core.cache import CacheError, CachePolicy, inspect_cache
    from xylax.core.inventory import (
        AdmittedInventory,
        InventoryAsset,
        InventoryFilter,
        InventoryLoadError,
        InventoryRecord,
        InventorySource,
        admit_inventory,
        open_inventory,
    )

# Keep Arrow-backed storage modules lazy on top-level `xylax.core` import.
_LAZY_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "cache": ("CacheError", "CachePolicy", "inspect_cache"),
    "inventory": (
        "AdmittedInventory",
        "InventoryAsset",
        "InventoryFilter",
        "InventoryLoadError",
        "InventoryRecord",
        "InventorySource",
        "admit_inventory",
        "open_inventory",
    ),
}

__all__ = [
    "ACOUSTIC_CORRUPTION_REGISTRY",
    "AdmittedInventory",
    "ArraySpec",
    "BatchSchema",
    "CORRUPTION_REGISTRIES",
    "CacheError",
    "CachePolicy",
    "ColumnarMetadataSource",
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
    "NormalizeLabelTransform",
    "PRESET_REGISTRY",
    "PipelinePlan",
    "PipelineSpec",
    "ProvenanceMode",
    "RESERVED_METADATA_KEYS",
    "RecordSource",
    "Registry",
    "ReplayError",
    "ReplayState",
    "ResolvedArtifacts",
    "SelectInputKeys",
    "SourceProvenance",
    "TopologySpec",
    "VISION_CORRUPTION_REGISTRY",
    "WelfordAccumulator",
    "_SerializableConfig",
    "accumulate_batch_stats",
    "admit_inventory",
    "apply_metadata_mode",
    "canonical_config_json",
    "count_real_examples",
    "describe_source_tree",
    "filter_by_metadata",
    "get_corruption_registry",
    "get_record_keys",
    "get_source_loader",
    "get_source_provenance",
    "groupby_metadata",
    "inspect_cache",
    "numeric_metadata",
    "open_inventory",
    "register_source_loader",
    "release_source_handles",
    "source_cache_dir",
    "stable_int64_hash",
    "walk_record_sources",
]

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    submodule_exports=_LAZY_SUBMODULE_EXPORTS,
)
