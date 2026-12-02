"""Pure-JAX runtime and pipeline orchestration layer for justdata."""

from __future__ import annotations

from justdata.jax import etl
from justdata.jax.loader import (
    PipelineBundle,
    ReplayEpoch,
    load,
    load_inventory,
    load_replay_epoch,
)
from justdata.jax.mixing import (
    MixingScope,
    apply_scoped_batch_mix,
    sample_beta,
    sample_valid_partner_indices,
    smooth_labels,
)
from justdata.jax.prefetch import (
    DeviceBatchIterator,
    DevicePrefetcher,
    ReadyBatchIterator,
    build_leaf_shardings,
    resolve_device_sharding,
    validate_host_batch_for_device,
)
from justdata.jax.prng import fold_batch_key, fold_sample_keys, require_key
from justdata.jax.stages import DeviceStage
from justdata.jax.stats import compute_feature_stats
from justdata.jax.topology import (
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
