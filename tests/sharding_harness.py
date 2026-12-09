"""Four-device CPU harness for sharded compilation and zero-collective HLO checks."""

from __future__ import annotations

import functools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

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


def _junit_key(item: pytest.Item) -> tuple[str, str]:
    classname = ".".join(item.path.relative_to(REPO_ROOT).with_suffix("").parts)
    return classname, item.name


@functools.cache
def _four_device_results(
    node_ids: tuple[str, ...],
) -> tuple[dict[tuple[str, str], ET.Element], str]:
    """Run the given 4-device tests in one subprocess.

    Starting a 4-device interpreter costs seconds, so the first 4-device test of a
    session runs every selected one and later ones only read their result. Returns the
    JUnit test cases keyed by ``(classname, name)`` and the subprocess output; a run
    that crashed before writing JUnit is cached as no cases, so it is not repeated.
    """
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env["JAX_PLATFORMS"] = "cpu"
    with tempfile.TemporaryDirectory(prefix="xylax-4-device-") as tmp:
        junit_path = Path(tmp) / "junit.xml"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                f"--junitxml={junit_path}",
                *node_ids,
            ],
            cwd=os.fspath(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        output = proc.stdout + proc.stderr
        cases = (
            {
                (case.get("classname", ""), case.get("name", "")): case
                for case in ET.parse(junit_path).iter("testcase")
            }
            if junit_path.is_file()
            else {}
        )
    return cases, output


def require_4_devices(request: pytest.FixtureRequest) -> bool:
    """Return True if 4+ JAX devices are live; otherwise report the test's 4-device run.

    The default suite runs on one CPU device, where a sharded HLO check would pass
    without any partitioning, so the session's selected tests that call this function
    run together in a subprocess with forced host devices.
    """
    if len(jax.devices()) >= 4:
        return True
    four_device_items = [
        item
        for item in request.session.items
        if isinstance(item, pytest.Function)
        and require_4_devices.__name__ in item.function.__code__.co_names
    ]
    node_ids = tuple(
        f"{item.path.relative_to(REPO_ROOT)}::{item.name}" for item in four_device_items
    )
    cases, output = _four_device_results(node_ids)
    key = _junit_key(request.node)
    assert key in cases, f"4-device run did not report {key}:\n{output}"
    case = cases[key]
    problems = [*case.iter("failure"), *case.iter("error")]
    assert not problems, "\n\n".join(
        problem.text or problem.get("message", "") for problem in problems
    )
    skipped = next(case.iter("skipped"), None)
    if skipped is not None:
        pytest.skip(skipped.get("message", "skipped on 4 devices"))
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
