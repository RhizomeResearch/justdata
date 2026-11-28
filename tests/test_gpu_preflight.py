"""Host-safety and worker-isolation contract of the JAX GPU preflight benchmark."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

PREFLIGHT = Path(__file__).resolve().parents[1] / "benchmarks" / "gpu_preflight.py"


def test_gpu_preflight_top_level_imports_are_host_safe() -> None:
    """Spawned Grain workers unpickle __mp_main__, so top-level imports must omit JAX/device modules."""
    tree = ast.parse(PREFLIGHT.read_text(encoding="utf-8"), filename=str(PREFLIGHT))
    top_level_modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_modules.add(alias.name)
                top_level_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            top_level_modules.add(node.module)
            top_level_modules.add(node.module.split(".")[0])

    forbidden = {
        "jax",
        "jaxlib",
        "justdata.jax",
        "justdata.vision.device",
        "justdata.acoustic.device",
        "tensorflow",
        "torch",
        "torchcodec",
    }
    leaked = sorted(top_level_modules & forbidden)
    assert not leaked, f"gpu_preflight.py has non-host-safe top-level imports: {leaked}"


def test_gpu_preflight_runs_cleanly_with_isolated_grain_workers() -> None:
    """Running benchmarks/gpu_preflight.py verifies worker isolation and CPU parity."""
    result = subprocess.run(
        [sys.executable, str(PREFLIGHT)],
        cwd=os.fspath(PREFLIGHT.parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["batches_checked"] == 2
    assert report["worker_non_cpu_backends"] == 0
    assert report["worker_justdata_jax_loaded"] is False
    assert report["spawned_worker_pids"]
    assert report["main_pid"] not in report["spawned_worker_pids"]
    assert report["max_abs_diff_vs_cpu"] <= 1e-4
