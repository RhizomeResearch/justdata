"""Derive JAX-free ``TopologySpec`` descriptors from live JAX meshes and devices."""

from __future__ import annotations

import math
from typing import Any

import jax
from jax.sharding import Mesh, NamedSharding, Sharding
import numpy as np

from justdata.core.specs import TopologySpec


def make_single_device_sharding(device: Any) -> Sharding:
    """Create a single-device JAX sharding without triggering JAX 0.12+ deprecations."""
    factory = getattr(jax.sharding, "make_single_device_sharding", None)
    if callable(factory):
        return factory(device)
    return jax.sharding.SingleDeviceSharding(device)


def is_single_device_sharding(sharding: Sharding) -> bool:
    """Return True if ``sharding`` targets a single JAX device."""
    predicate = getattr(jax.sharding, "is_single_device_sharding", None)
    if callable(predicate):
        return bool(predicate(sharding))
    return isinstance(sharding, jax.sharding.SingleDeviceSharding)


def _resolve_mesh_data_axis(mesh: Mesh, data_axis: str | None) -> str:
    if data_axis is not None:
        if data_axis not in mesh.axis_names:
            raise ValueError(
                f"`data_axis` {data_axis!r} not found in mesh axes {mesh.axis_names!r}."
            )
        return data_axis
    if len(mesh.axis_names) == 1:
        return mesh.axis_names[0]
    if "data" in mesh.axis_names:
        return "data"
    raise ValueError(
        "`data_axis` must be specified explicitly for a multi-axis mesh without a "
        f"'data' axis; got axes {mesh.axis_names!r}."
    )


def topology_from_jax(
    mesh: Mesh | None = None,
    data_axis: str | None = None,
    *,
    global_batch_size: int | None = None,
) -> TopologySpec:
    """Inspect active JAX devices (and optional 1D/2D ``Mesh``) into a ``TopologySpec``.

    For explicit meshes, derives ``(dp_process_index, dp_process_count)`` from each host's
    device coordinates along ``data_axis`` and rejects non-contiguous, uneven, or partially
    overlapping host shard ranges.
    """
    process_index = int(jax.process_index())
    process_count = int(jax.process_count())
    local_device_count = int(jax.local_device_count())

    if mesh is None:
        if data_axis is not None:
            raise ValueError("`data_axis` cannot be set when `mesh` is None.")
        topo = TopologySpec(
            process_index=process_index,
            process_count=process_count,
            local_device_count=local_device_count,
        )
        if global_batch_size is not None:
            topo.validate_global_batch_size(global_batch_size)
        return topo

    if not isinstance(mesh, Mesh):
        raise TypeError(
            f"`mesh` must be a jax.sharding.Mesh or None, got {type(mesh).__name__}."
        )

    axis_name = _resolve_mesh_data_axis(mesh, data_axis)
    axis_idx = mesh.axis_names.index(axis_name)
    data_shards = int(mesh.shape[axis_name])

    coords_by_process: dict[int, set[int]] = {}
    for multi_idx, dev in np.ndenumerate(mesh.devices):
        p_idx = int(dev.process_index)
        coords_by_process.setdefault(p_idx, set()).add(int(multi_idx[axis_idx]))

    if process_index not in coords_by_process:
        raise ValueError(
            f"Current process {process_index} has no devices in the provided mesh."
        )

    intervals_by_process: dict[int, tuple[int, int]] = {}
    spans: set[int] = set()
    for p_idx, coord_set in sorted(coords_by_process.items()):
        sorted_coords = sorted(coord_set)
        expected_range = list(range(sorted_coords[0], sorted_coords[-1] + 1))
        if sorted_coords != expected_range:
            raise ValueError(
                f"Process {p_idx} has non-contiguous {axis_name!r} coordinates "
                f"{sorted_coords} in mesh."
            )
        spans.add(len(sorted_coords))
        intervals_by_process[p_idx] = (sorted_coords[0], sorted_coords[-1])

    if len(spans) != 1:
        raise ValueError(
            f"Hosts hold uneven shard counts along mesh axis {axis_name!r}: "
            f"{ {p: len(c) for p, c in sorted(coords_by_process.items())} }."
        )

    span = next(iter(spans))
    unique_intervals = sorted(set(intervals_by_process.values()))
    expected_intervals = [
        (start, start + span - 1) for start in range(0, data_shards, span)
    ]
    if unique_intervals != expected_intervals:
        raise ValueError(
            f"Host shard intervals along mesh axis {axis_name!r} must partition "
            f"0..{data_shards - 1} evenly without overlap; got {unique_intervals}."
        )

    dp_process_count = len(unique_intervals)
    dp_process_index = unique_intervals.index(intervals_by_process[process_index])

    topo = TopologySpec(
        process_index=process_index,
        process_count=process_count,
        local_device_count=local_device_count,
        data_shards=data_shards,
        dp_process_index=dp_process_index,
        dp_process_count=dp_process_count,
    )
    if global_batch_size is not None:
        topo.validate_global_batch_size(global_batch_size)
    return topo


def batch_axis_shard_count(sharding: Sharding) -> int:
    """Return the number of shards along batch axis 0 for a JAX ``Sharding``."""
    if is_single_device_sharding(sharding):
        return 1
    if isinstance(sharding, NamedSharding):
        spec = sharding.spec
        if len(spec) == 0 or spec[0] is None:
            return 1
        axis_spec = spec[0]
        if isinstance(axis_spec, str):
            return int(sharding.mesh.shape[axis_spec])
        if isinstance(axis_spec, tuple):
            return math.prod(int(sharding.mesh.shape[axis]) for axis in axis_spec)
        raise ValueError(f"Unsupported PartitionSpec batch axis entry: {axis_spec!r}.")
    # Generic fallback for custom Sharding subclasses.
    probe_size = max(1, len(sharding.device_set))
    local_shape = sharding.shard_shape((probe_size,))
    if local_shape[0] <= 0 or probe_size % local_shape[0] != 0:
        raise ValueError(
            f"Cannot infer batch-axis shard count for sharding {sharding!r}."
        )
    return probe_size // local_shape[0]


def validate_sharding_for_topology(
    sharding: Sharding,
    topology: TopologySpec,
) -> int:
    """Assert that ``sharding`` shards batch axis 0 into ``topology.effective_data_shards``."""
    shards = batch_axis_shard_count(sharding)
    if shards != topology.effective_data_shards:
        raise ValueError(
            f"Supplied sharding partitions batch axis 0 into {shards} shard(s), "
            f"which does not match topology.effective_data_shards "
            f"({topology.effective_data_shards})."
        )
    return shards


__all__ = [
    "batch_axis_shard_count",
    "is_single_device_sharding",
    "make_single_device_sharding",
    "topology_from_jax",
    "validate_sharding_for_topology",
]
