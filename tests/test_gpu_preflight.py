"""Host-safety and worker-isolation contract of the JAX GPU preflight benchmark."""

from __future__ import annotations

import ast
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = REPO_ROOT / "benchmarks" / "gpu_preflight.py"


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


_LOAD_PROBE_AFTER_GRAIN = (
    "import importlib.util\n"
    "import sys\n"
    "import grain\n"
    "assert 'jax' in sys.modules and 'jax._src.xla_bridge' in sys.modules\n"
    "assert not hasattr(sys.modules['jax'], 'extend')\n"
    "spec = importlib.util.spec_from_file_location(\n"
    "    '_preflight_under_test', 'benchmarks/gpu_preflight.py'\n"
    ")\n"
    "mod = importlib.util.module_from_spec(spec)\n"
    "sys.modules[spec.name] = mod\n"
    "spec.loader.exec_module(mod)\n"
    "probe = mod._WorkerIsolationProbe()\n"
)


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            "sys.modules['jax._src.xla_bridge']._backends['gpu'] = object()\n"
            "out = probe({'x': 0})\n"
            "assert int(out['non_cpu_backends']) == 1, out\n"
            "assert 'jax.extend.backend' not in sys.modules\n",
            id="counts_non_cpu_cache_entries",
        ),
        pytest.param(
            "del sys.modules['jax._src.xla_bridge']\n"
            "try:\n"
            "    probe({'x': 0})\n"
            "except RuntimeError as exc:\n"
            "    assert 'jax._src.xla_bridge' in str(exc), exc\n"
            "else:\n"
            "    raise AssertionError('probe reported backends without the cache')\n",
            id="raises_when_backend_cache_is_unreadable",
        ),
    ],
)
def test_gpu_preflight_worker_probe_reads_backend_cache_after_grain_import(
    scenario: str,
) -> None:
    """Grain loads jax without jax.extend in workers, so the probe reads the XLA backend cache."""
    result = subprocess.run(
        [sys.executable, "-c", _LOAD_PROBE_AFTER_GRAIN + scenario],
        cwd=os.fspath(REPO_ROOT),
        env=os.environ | {"JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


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
    assert report["cpu_device"]


def test_gpu_preflight_cpu_reference_uses_explicit_cpu_sharding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The num_workers=0 reference pass must explicitly shard onto cpu:0 (never sharding=None)."""
    import jax

    from justdata.jax.loader import PipelineBundle
    from justdata.jax.topology import is_single_device_sharding

    if str(REPO_ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(REPO_ROOT))
    preflight_mod = importlib.import_module("benchmarks.gpu_preflight")

    cpu_device = jax.devices("cpu")[0]
    gpu_devices = [d for d in jax.devices() if d.platform == "gpu"]
    expected_gpu = gpu_devices[0] if gpu_devices else None

    collect_calls: list[dict[str, Any]] = []
    orig_collect = preflight_mod._collect_batches

    def spy_collect(*args: Any, **kwargs: Any) -> Any:
        collect_calls.append(dict(kwargs))
        return orig_collect(*args, **kwargs)

    iter_device_calls: list[tuple[int, Any]] = []
    orig_iter_device = PipelineBundle.iter_device

    def spy_iter_device(self: PipelineBundle, *args: Any, **kwargs: Any) -> Any:
        iter_device_calls.append(
            (self._loader_options.num_workers, kwargs.get("sharding"))
        )
        return orig_iter_device(self, *args, **kwargs)

    monkeypatch.setattr(preflight_mod, "_collect_batches", spy_collect)
    monkeypatch.setattr(PipelineBundle, "iter_device", spy_iter_device)

    report = preflight_mod.run_preflight()
    assert report["cpu_device"] == str(cpu_device)

    assert len(collect_calls) == 2
    assert collect_calls[0]["num_workers"] == 2
    assert collect_calls[0]["expected_device"] == expected_gpu

    cpu_call = collect_calls[1]
    assert cpu_call["num_workers"] == 0
    assert cpu_call["expected_device"] == cpu_device
    assert cpu_call["sharding"] is not None
    assert is_single_device_sharding(cpu_call["sharding"])
    assert cpu_call["sharding"].device_set == {cpu_device}

    cpu_iter_calls = [
        sharding for workers, sharding in iter_device_calls if workers == 0
    ]
    assert len(cpu_iter_calls) == 1
    assert cpu_iter_calls[0] is not None
    assert is_single_device_sharding(cpu_iter_calls[0])
    assert cpu_iter_calls[0].device_set == {cpu_device}


def test_gpu_preflight_collect_batches_rejects_mismatched_expected_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Device placement checks fail loudly when batches land on an unexpected device."""
    import jax

    from justdata.jax.topology import make_single_device_sharding

    if str(REPO_ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(REPO_ROOT))
    preflight_mod = importlib.import_module("benchmarks.gpu_preflight")

    cpu_device = jax.devices("cpu")[0]
    source = preflight_mod._PreflightRecordSource(num_examples=4, height=16, width=16)
    spec = preflight_mod._PreflightSpec(height=16, width=16)

    with pytest.raises(RuntimeError, match="Expected (prefetched|transformed) batch"):
        preflight_mod._collect_batches(
            source,
            spec,
            num_workers=0,
            num_batches=1,
            sharding=make_single_device_sharding(cpu_device),
            expected_device="unexpected:0",
        )
