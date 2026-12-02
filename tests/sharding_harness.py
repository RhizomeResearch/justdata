"""Four-device CPU harness for sharded compilation and zero-collective HLO checks."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
COLLECTIVE_HLO_OPS = (
    "all-gather",
    "all-reduce",
    "collective-permute",
    "all-to-all",
    "reduce-scatter",
)


def assert_zero_collectives(hlo_text: str, label: str) -> None:
    found = [op for op in COLLECTIVE_HLO_OPS if op in hlo_text]
    assert not found, f"{label} emitted cross-device collectives: {found}"


def require_4_devices(test_file: str, test_name: str) -> bool:
    """Return True if 4+ JAX devices are live; otherwise re-run the test in a 4-device subprocess.

    The default suite runs on one CPU device, where a sharded HLO check would pass
    without any partitioning, so the test re-runs itself with forced host devices.
    """
    if len(jax.devices()) >= 4:
        return True
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", f"{test_file}::{test_name}"],
        cwd=os.fspath(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return False


def data_parallel_shardings() -> tuple[tuple[str, NamedSharding, int], ...]:
    """Return ``(label, batch_sharding, data_shards)`` for a 1D and a 2x2 four-device mesh."""
    devices = np.asarray(jax.devices()[:4])
    mesh_1d = Mesh(devices, ("data",))
    mesh_2d = Mesh(devices.reshape(2, 2), ("dp", "mp"))
    return (
        ("1D (data=4) mesh", NamedSharding(mesh_1d, P("data")), 4),
        ("2D (dp=2, mp=2) mesh", NamedSharding(mesh_2d, P("dp")), 2),
    )
