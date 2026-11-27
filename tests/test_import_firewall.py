"""Host/device import firewall tests (static TID251, subprocess host isolation, worker guards)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from justdata.core.protocols import ArraySpec, BatchSchema
from justdata.core.specs import HostStage, LoaderOptions, PipelinePlan, TopologySpec
from loader_harness import make_synthetic_record_source

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "src" / "justdata" / "core"

BANNED_HOST_IMPORTS = {"jax", "jaxlib", "scipy"}
FORBIDDEN_WORKER_MODULES = (
    "justdata.jax",
    "justdata.vision.device",
    "justdata.acoustic.device",
)


def _run_python_subprocess(
    code: str, *, env_extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=os.fspath(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _iter_imported_roots(tree: ast.AST, *, top_level_only: bool = False) -> set[str]:
    nodes = (
        tree.body
        if (top_level_only and isinstance(tree, ast.Module))
        else ast.walk(tree)
    )
    roots: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_static_ast_and_ruff_tid251_host_firewall() -> None:
    """Host packages never import jax/jaxlib/scipy, and only engine.py imports grain lazily."""
    host_dirs = [CORE_DIR]
    for candidate in (
        REPO_ROOT / "src" / "justdata" / "vision" / "host",
        REPO_ROOT / "src" / "justdata" / "acoustic" / "host",
    ):
        if candidate.is_dir():
            host_dirs.append(candidate)

    for directory in host_dirs:
        for path in sorted(directory.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=os.fspath(path))
            all_roots = _iter_imported_roots(tree, top_level_only=False)
            forbidden = all_roots & BANNED_HOST_IMPORTS
            assert not forbidden, (
                f"{path} imports banned host modules: {sorted(forbidden)}"
            )
            if path.name == "engine.py":
                top_roots = _iter_imported_roots(tree, top_level_only=True)
                assert "grain" not in top_roots, (
                    "src/justdata/core/engine.py must keep `import grain` lazy inside functions."
                )
            else:
                assert "grain" not in all_roots, (
                    f"{path} must not import grain; only justdata.core.engine may import grain."
                )

    # Verify Ruff TID251 passes on src/justdata/core and rejects banned imports on host paths.
    ruff_ok = subprocess.run(
        ["ruff", "check", "--select", "TID251", "src/justdata/core/"],
        cwd=os.fspath(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ruff_ok.returncode == 0, ruff_ok.stdout + ruff_ok.stderr

    for host_probe in (
        "src/justdata/core/_firewall_probe.py",
        "src/justdata/vision/host/_firewall_probe.py",
        "src/justdata/acoustic/host/_firewall_probe.py",
    ):
        rejected = subprocess.run(
            [
                "ruff",
                "check",
                "--select",
                "TID251",
                "--stdin-filename",
                host_probe,
                "-",
            ],
            input="import jax\nimport jaxlib\nimport scipy\n",
            cwd=os.fspath(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert rejected.returncode == 1, f"Expected TID251 rejection for {host_probe}"
        assert "TID251" in rejected.stdout

    for device_probe in (
        "src/justdata/jax/_firewall_probe.py",
        "src/justdata/vision/device/_firewall_probe.py",
        "src/justdata/acoustic/device/_firewall_probe.py",
    ):
        allowed = subprocess.run(
            [
                "ruff",
                "check",
                "--select",
                "TID251",
                "--stdin-filename",
                device_probe,
                "-",
            ],
            input="import jax\n",
            cwd=os.fspath(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert allowed.returncode == 0, (
            f"Expected TID251 exemption for {device_probe}: {allowed.stdout}"
        )


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import justdata; assert justdata.__version__ == '2.0.0.dev0'",
        "from justdata import admit_inventory, open_inventory; assert callable(admit_inventory) and callable(open_inventory)",
        (
            "import justdata.core, justdata.core.protocols, justdata.core.specs, "
            "justdata.core._storage, justdata.core._replay_v2, justdata.core.engine"
        ),
    ],
)
def test_subprocess_host_imports_keep_jax_and_grain_out_of_sys_modules(
    import_stmt: str,
) -> None:
    """Importing top-level justdata, inventories, or core never loads jax/jaxlib/scipy/grain."""
    code = (
        "import sys\n"
        f"{import_stmt}\n"
        "leaked = [m for m in ('jax', 'jaxlib', 'scipy', 'grain', 'justdata.jax') if m in sys.modules]\n"
        "assert not leaked, f'Leaked modules into host process: {leaked}'\n"
    )
    proc = _run_python_subprocess(code)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_top_level_lazy_exports_resolve_cleanly() -> None:
    """Top-level PEP 562 lazy exports expose all v2 entrypoints."""
    code = (
        "import justdata\n"
        "for name in ('admit_inventory', 'open_inventory', 'load', 'load_inventory', "
        "'load_replay_epoch', 'compute_feature_stats', 'PipelineBundle', 'ReplayEpoch', "
        "'create_corruption_datasets'):\n"
        "    assert getattr(justdata, name) is not None, name\n"
    )
    proc = _run_python_subprocess(code)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@dataclass(frozen=True)
class _WorkerFirewallAuditTransform:
    """Picklable host transform verifying worker sys.modules and CPU-only backend invariants."""

    is_stochastic: bool = False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None,
    ) -> dict[str, Any]:
        del rng
        leaked_device = [m for m in FORBIDDEN_WORKER_MODULES if m in sys.modules]
        assert not leaked_device, (
            f"Device package leaked into Grain worker: {leaked_device}"
        )

        jax_mod = sys.modules.get("jax")
        non_cpu_backends = 0
        if jax_mod is not None:
            assert os.environ.get("JAX_PLATFORMS") == "cpu", (
                f"Expected JAX_PLATFORMS='cpu' inside worker, got {os.environ.get('JAX_PLATFORMS')!r}"
            )
            extend_mod = getattr(jax_mod, "extend", None)
            backend_mod = getattr(extend_mod, "backend", None)
            if backend_mod is not None and hasattr(backend_mod, "backends"):
                non_cpu = [k for k in backend_mod.backends() if k != "cpu"]
                non_cpu_backends = len(non_cpu)

        out = dict(sample)
        out["worker_pid"] = np.int64(os.getpid())
        out["non_cpu_backends"] = np.int32(non_cpu_backends)
        return out


@dataclass(frozen=True)
class _NoopDeviceTransform:
    is_stochastic: bool = False

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        return batch


def test_spawned_grain_workers_isolate_device_packages_and_gpu_backends() -> None:
    """Spawned Grain workers forbid device packages and never initialize GPU/TPU backends."""
    from justdata.core.engine import build_host_iterator

    source = make_synthetic_record_source(num_examples=8, feature_shape=(4, 4))
    schema = BatchSchema(
        {
            "features": ArraySpec((None, 4, 4), "float32"),
            "label": ArraySpec((None,), "int32"),
            "worker_pid": ArraySpec((None,), "int64"),
            "non_cpu_backends": ArraySpec((None,), "int32"),
        }
    )
    plan = PipelinePlan(
        host=HostStage(preprocess=(_WorkerFirewallAuditTransform(),)),
        device=_NoopDeviceTransform(),
        host_schema=schema,
        device_schema=schema,
    )
    options = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=2,
        per_worker_buffer_size=1,
    )
    topo = TopologySpec()
    main_pid = os.getpid()

    worker_pids: set[int] = set()
    with build_host_iterator(
        source,
        plan,
        loader_options=options,
        topology=topo,
        epoch=0,
    ) as host_iter:
        for batch in host_iter:
            assert np.all(np.asarray(batch["non_cpu_backends"]) == 0)
            worker_pids.update(int(p) for p in np.asarray(batch["worker_pid"]).tolist())

    assert worker_pids and any(pid != main_pid for pid in worker_pids), (
        f"Expected spawned worker processes distinct from main pid {main_pid}, got {worker_pids}"
    )
