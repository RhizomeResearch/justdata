"""Pure-JAX runtime and pipeline orchestration layer for xylax."""

from __future__ import annotations

from xylax.jax import etl
from xylax.jax.loader import (
    PipelineBundle,
    ReplayEpoch,
    load,
    load_inventory,
    load_replay_epoch,
)
from xylax.jax.mixing import (
    MixingScope,
    PrepareLabelsOp,
    apply_scoped_batch_mix,
    sample_beta,
    sample_valid_partner_indices,
    smooth_labels,
)
from xylax.jax.prefetch import (
    DeviceBatchIterator,
    DevicePrefetcher,
    ReadyBatchIterator,
    build_leaf_shardings,
    resolve_device_sharding,
    validate_host_batch_for_device,
)
from xylax.jax.prng import fold_batch_key, fold_sample_keys, require_key
from xylax.jax.stages import DeviceStage
from xylax.jax.stats import compute_feature_stats
from xylax.jax.topology import (
    batch_axis_shard_count,
    topology_from_jax,
    validate_sharding_for_topology,
)

__all__ = [
    "DeviceBatchIterator",
    "DevicePrefetcher",
    "DeviceStage",
    "MixingScope",
    "PipelineBundle",
    "PrepareLabelsOp",
    "ReadyBatchIterator",
    "ReplayEpoch",
    "apply_scoped_batch_mix",
    "batch_axis_shard_count",
    "build_leaf_shardings",
    "compute_feature_stats",
    "etl",
    "fold_batch_key",
    "fold_sample_keys",
    "load",
    "load_inventory",
    "load_replay_epoch",
    "require_key",
    "resolve_device_sharding",
    "sample_beta",
    "sample_valid_partner_indices",
    "smooth_labels",
    "topology_from_jax",
    "validate_host_batch_for_device",
    "validate_sharding_for_topology",
]
