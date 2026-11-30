"""Measure v2.0 Grain + NumPy + JAX input resource bounds, /dev/shm, and multi-host scaling.

Run from the repository root:

    uv run python benchmarks/benchmark_input_resources.py --json-out resources.json

Keep top-level imports strictly host-safe so spawned Grain workers unpickling
``__mp_main__`` never load ``jax``, ``justdata.jax``, or device modules.

Measures:
- Bounded dense-input profiles (512x512, 1024x1024, 576x1024, 1024x576) in fresh
  subprocesses: input throughput (samples/sec), host-wait latency, H2D-wait latency,
  native peak RSS (enforcing <= 1 GiB additional RSS), peak /dev/shm usage within its
  recorded budget, and zero leaked /dev/shm segments.
- v2 Arrow IPC eager cache materialization and 1-byte ``quota_exceeded`` probe.
- Simulated multi-host per-host input scaling efficiency (``P=1`` vs ``P=2``/``4``
  processes at constant ``host_batch_size`` with isolated per-host CPU budgets),
  verifying ``>= 90%`` per-host scaling efficiency, peak /dev/shm usage within its
  recorded budget, and zero leaked /dev/shm segments.

Each cell and multi-host run records ``dev_shm_budget_mib``: the ``/dev/shm`` bytes
present at its start plus, per host, ``2 * (num_workers * (per_worker_buffer_size + 1)
+ prefetch + 1) * estimate_shm_batch_bytes(host_schema, host_batch_size)``; a leaf
with a dynamic inner dimension is sized from one measured host sample.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import gc
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Literal

import numpy as np

from justdata.core.cache import CacheError, CachePolicy, inspect_cache
from justdata.core.engine import estimate_shm_batch_bytes
from justdata.core.protocols import ArraySpec, BatchSchema
from justdata.core.specs import HostStage, LoaderOptions, PipelinePlan, PipelineSpec

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

SHAPES: dict[str, tuple[int, int]] = {
    "training": (512, 512),
    "square": (1024, 1024),
    "landscape": (576, 1024),
    "portrait": (1024, 576),
}
MAX_ADDITIONAL_RSS = 1 << 30
CACHE_BUDGET = 1 << 30
MIN_MULTIHOST_SCALING_EFFICIENCY = 0.90
# Consumed batches stay in /dev/shm until Grain's single background thread unlinks
# them, so the peak can exceed the in-flight batches by up to this factor.
DEV_SHM_UNLINK_SLACK = 2
_JSON_MARKER = "__JUSTDATA_RESOURCE_JSON__:"


def _rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * 1024 if sys.platform != "darwin" else peak


def _snapshot_dev_shm() -> tuple[int, set[str]]:
    shm_dir = Path("/dev/shm")
    if not shm_dir.is_dir():
        return 0, set()
    total = 0
    names: set[str] = set()
    for entry in shm_dir.iterdir():
        if entry.name.startswith("psm_"):
            try:
                total += entry.stat().st_size
                names.add(entry.name)
            except FileNotFoundError:
                pass
    return total, names


def _wait_shm_clean(before_names: set[str], timeout_s: float = 3.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        gc.collect()
        _, cur = _snapshot_dev_shm()
        if not (cur - before_names):
            return 0
        time.sleep(0.05)
    _, cur = _snapshot_dev_shm()
    return len(cur - before_names)


def _stats(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def _dev_shm_budget_bytes(
    host_schema: BatchSchema,
    host_batch_size: int,
    *,
    num_workers: int,
    per_worker_buffer_size: int,
    prefetch: int,
    record: Mapping[str, Any] | None = None,
) -> int:
    """Bound the /dev/shm bytes one host's input pipeline may hold at once.

    ``record`` is one measured host sample, required when ``host_schema`` has a
    dynamic inner dimension (see ``estimate_shm_batch_bytes``).
    """
    if num_workers <= 0:
        return 0
    # Beyond the engine preflight's worker output buffers, each worker holds the
    # batch it wrote while waiting on its full queue, and the main process keeps
    # SharedMemoryArray-backed batches alive in the device prefetch queue and in the
    # batch being transferred.
    in_flight = num_workers * (per_worker_buffer_size + 1) + prefetch + 1
    return (
        DEV_SHM_UNLINK_SLACK
        * in_flight
        * estimate_shm_batch_bytes(host_schema, host_batch_size, record=record)
    )


def _available_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def _physical_core_groups(avail_cpus: list[int]) -> list[list[int]]:
    """Group logical CPUs by (physical_package_id, core_id) so simulated hosts don't share physical cores."""
    groups: dict[tuple[int, int], list[int]] = {}
    for cpu in avail_cpus:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            pkg = int((topo / "physical_package_id").read_text().strip())
            core = int((topo / "core_id").read_text().strip())
            key = (pkg, core)
        except OSError:
            key = (0, cpu)
        groups.setdefault(key, []).append(cpu)
    return [sorted(cpus) for _, cpus in sorted(groups.items())]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ShmPeakMonitor:
    """Background poller tracking peak /dev/shm bytes across sibling processes."""

    def __init__(self, interval_s: float = 0.01) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self.peak_bytes = 0
        self._thread = threading.Thread(
            target=self._run, name="justdata-shm-monitor", daemon=True
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            used, _ = _snapshot_dev_shm()
            if used > self.peak_bytes:
                self.peak_bytes = used
            self._stop.wait(self._interval_s)

    def __enter__(self) -> _ShmPeakMonitor:
        used, _ = _snapshot_dev_shm()
        self.peak_bytes = used
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self._stop.set()
        self._thread.join(timeout=2.0)


class _DenseFixtureSource:
    """Picklable synthetic dense RGB + mask RecordSource (uint8 host transport)."""

    def __init__(self, profile: str, count: int) -> None:
        self._profile = profile
        self._count = int(count)
        self._height, self._width = SHAPES[profile]

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self._count:
            raise IndexError(index)
        return {
            "image": np.full(
                (self._height, self._width, 3), index % 255, dtype=np.uint8
            ),
            "mask": np.full((self._height, self._width), index % 3, dtype=np.int32),
            "pixel_valid_mask": np.ones((self._height, self._width), dtype=np.bool_),
            "metadata": {"example_id": int(index)},
        }

    def get_record_metadata(self, index: int) -> dict[str, Any]:
        return {"example_id": int(index)}

    def source_digest(self) -> str:
        return f"dense-resource:{self._profile}:{self._count}"


@dataclass(frozen=True)
class _IdentityDenseHostOp:
    is_stochastic: bool = False

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None = None
    ) -> dict[str, Any]:
        del rng
        return sample


@dataclass(frozen=True)
class _DenseResourceSpec(PipelineSpec):
    profile: str = "training"

    def compile(
        self,
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        del mode, mixing_scope, data_shards
        from justdata.jax.stages import DeviceStage
        from justdata.vision.device.normalize import ScaleUint8ToFloat32

        height, width = SHAPES[self.profile]
        coords = {
            "padding_mask": ArraySpec((None,), "bool"),
            "global_record_index": ArraySpec((None,), "int64"),
            "epoch": ArraySpec((), "int32"),
            "view": ArraySpec((), "int32"),
            "batch_index": ArraySpec((), "int64"),
        }
        host_schema = BatchSchema(
            {
                "image": ArraySpec((None, height, width, 3), "uint8"),
                "mask": ArraySpec((None, height, width), "int32"),
                "pixel_valid_mask": ArraySpec((None, height, width), "bool"),
                **coords,
            }
        )
        device_schema = BatchSchema(
            {
                "image": ArraySpec((None, height, width, 3), "float32"),
                "mask": ArraySpec((None, height, width), "int32"),
                "pixel_valid_mask": ArraySpec((None, height, width), "bool"),
                **coords,
            }
        )
        preprocess = () if start_cutpoint is not None else (_IdentityDenseHostOp(),)
        return PipelinePlan(
            host=HostStage(preprocess=preprocess, augment=()),
            device=DeviceStage((ScaleUint8ToFloat32(keys=("image",)),)),
            host_schema=host_schema,
            device_schema=device_schema,
            supported_cutpoints=("host_preprocessed", "host_ready"),
            layout="bhwc",
        )


def _run_dense_case(
    profile: str,
    records: int,
    prefetch: int,
    *,
    num_workers: int,
    cache: bool = False,
) -> dict[str, Any]:
    import jax

    from benchmark_performance import open_timed_prefetcher
    from justdata.jax.loader import load

    _ = jax.devices()
    baseline_rss = _rss_bytes()
    shm_start_bytes, shm_before = _snapshot_dev_shm()
    source = _DenseFixtureSource(profile, records)
    spec = _DenseResourceSpec(profile=profile)

    with tempfile.TemporaryDirectory(prefix="justdata-res-") as directory:
        cache_dir = Path(directory) / "prepared"
        policy = (
            CachePolicy(
                path=cache_dir,
                cutpoint="host_preprocessed",
                max_bytes=CACHE_BUDGET,
                max_examples=records,
                mmap=True,
            )
            if cache
            else None
        )
        options = LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=0,
            num_workers=num_workers,
            per_worker_buffer_size=1,
            intra_op_threads=1,
            drop_remainder=False,
            metadata_mode="numeric_only",
        )
        start = time.perf_counter()
        bundle = load(source, None, spec, loader_options=options, cache=policy)
        jit_dt = jax.jit(bundle.device_transform)
        shm_budget_bytes = shm_start_bytes + _dev_shm_budget_bytes(
            bundle.host_schema,
            options.global_batch_size,
            num_workers=options.num_workers,
            per_worker_buffer_size=options.per_worker_buffer_size,
            prefetch=prefetch,
        )

        real_rows = 0
        with _ShmPeakMonitor() as shm_mon:
            with open_timed_prefetcher(bundle, prefetch=prefetch, epoch=0) as pref:
                for batch in pref:
                    out_batch = jit_dt(batch, None)
                    jax.block_until_ready(out_batch)
                    real_rows += int(
                        np.sum(np.asarray(out_batch["padding_mask"], dtype=np.int32))
                    )
            host_stats = _stats(pref.producer_host_wait_ms)
            h2d_put_stats = _stats(pref.h2d_dma_ms)
            h2d_wait_stats = _stats(pref.exposed_h2d_wait_ms)
            peak_shm_bytes = max(shm_mon.peak_bytes, pref.peak_shm_bytes)
        elapsed = max(time.perf_counter() - start, 1e-9)
        cache_status = inspect_cache(cache_dir) if cache else None
        del bundle, jit_dt

    leaked_shm = _wait_shm_clean(shm_before)
    peak_rss = _rss_bytes()
    additional_rss = max(0, peak_rss - baseline_rss)
    result = {
        "profile": profile,
        "shape": list(SHAPES[profile]),
        "records": records,
        "real_rows": real_rows,
        "prefetch": prefetch,
        "num_workers": num_workers,
        "seconds": round(elapsed, 4),
        "input_samples_per_sec": round(real_rows / elapsed, 2),
        "host_wait": host_stats,
        "h2d_put": h2d_put_stats,
        "h2d_wait": h2d_wait_stats,
        "peak_rss_mib": round(peak_rss / (1024 * 1024), 2),
        "additional_peak_rss_bytes": additional_rss,
        "additional_peak_rss_mib": round(additional_rss / (1024 * 1024), 2),
        "additional_rss_limit_bytes": MAX_ADDITIONAL_RSS,
        "peak_dev_shm_mib": round(peak_shm_bytes / (1024 * 1024), 2),
        "dev_shm_budget_mib": round(shm_budget_bytes / (1024 * 1024), 2),
        "leaked_shm_segments": leaked_shm,
        "cache": cache_status,
        "jax_backend": jax.default_backend(),
    }
    if (
        real_rows != records
        or additional_rss > MAX_ADDITIONAL_RSS
        or peak_shm_bytes > shm_budget_bytes
        or leaked_shm != 0
    ):
        raise RuntimeError(json.dumps(result))
    return result


def _run_quota_probe(num_workers: int) -> dict[str, Any]:
    import jax

    from justdata.jax.loader import load

    _ = jax.devices()
    _, shm_before = _snapshot_dev_shm()
    source = _DenseFixtureSource("training", 32)
    spec = _DenseResourceSpec(profile="training")

    with tempfile.TemporaryDirectory(prefix="justdata-quota-") as directory:
        cache_dir = Path(directory) / "limited"
        policy = CachePolicy(
            path=cache_dir,
            cutpoint="host_preprocessed",
            max_bytes=1,
            max_examples=32,
            mmap=True,
        )
        options = LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=0,
            num_workers=num_workers,
            per_worker_buffer_size=1,
            intra_op_threads=1,
            drop_remainder=False,
            metadata_mode="numeric_only",
        )
        try:
            load(source, None, spec, loader_options=options, cache=policy)
        except CacheError as error:
            if error.code != "quota_exceeded":
                raise
            leaked_shm = _wait_shm_clean(shm_before)
            status = inspect_cache(cache_dir)
            if leaked_shm != 0 or status["state"] == "complete":
                raise RuntimeError(
                    f"Quota probe failed cleanup: leaked={leaked_shm}, status={status}"
                )
            return {
                "profile": "quota_probe",
                "failure_code": error.code,
                "cache": status,
                "leaked_shm_segments": leaked_shm,
            }
    raise RuntimeError("Quota probe unexpectedly completed.")


def _run_multihost_worker(
    *,
    fixture_dir: Path,
    process_id: int,
    num_processes: int,
    coordinator_port: int,
    host_batch_size: int,
    num_workers: int,
    warmup: int,
    steps: int,
    cpu_cores: list[int],
    use_distributed: bool,
) -> dict[str, Any]:
    # Pin this simulated host to its isolated CPU slice before spawning Grain workers.
    if cpu_cores and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(cpu_cores))
        except OSError:
            pass

    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"

    import jax
    from jax.experimental import multihost_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from benchmark_performance import (
        CyclicImageFileSource,
        build_workload_spec,
        open_timed_prefetcher,
    )
    from justdata.core.specs import TopologySpec
    from justdata.jax.loader import load
    from justdata.jax.topology import topology_from_jax

    if use_distributed and num_processes > 1:
        jax.distributed.initialize(
            coordinator_address=f"127.0.0.1:{coordinator_port}",
            num_processes=num_processes,
            process_id=process_id,
        )

    try:
        jpeg_paths = sorted(str(p) for p in (fixture_dir / "images").glob("*.jpg"))
        total_batches = warmup + steps
        global_batch_size = num_processes * host_batch_size
        total_items = total_batches * global_batch_size

        source = CyclicImageFileSource(
            jpeg_paths, num_classes=1000, total_items=total_items
        )
        spec = build_workload_spec("imagenet_rsb_a2")

        if use_distributed and num_processes > 1:
            mesh = Mesh(np.array(jax.devices()), ("data",))
            topo = topology_from_jax(
                mesh, data_axis="data", global_batch_size=global_batch_size
            )
            sharding: Any = NamedSharding(mesh, P("data"))
        else:
            topo = TopologySpec(
                process_index=process_id,
                process_count=num_processes,
                local_device_count=1,
            )
            sharding = None

        options = LoaderOptions(
            global_batch_size=global_batch_size,
            mode="train",
            seed=42,
            num_workers=num_workers,
            per_worker_buffer_size=2,
            intra_op_threads=1,
            drop_remainder=True,
            metadata_mode="none",
        )
        bundle = load(source, None, spec, loader_options=options, topology=topo)
        jit_dt = jax.jit(bundle.device_transform)
        prefetch = 2
        shm_budget_bytes = _dev_shm_budget_bytes(
            bundle.host_schema,
            host_batch_size,
            num_workers=options.num_workers,
            per_worker_buffer_size=options.per_worker_buffer_size,
            prefetch=prefetch,
        )

        t_start = 0.0
        with open_timed_prefetcher(
            bundle, sharding=sharding, prefetch=prefetch, epoch=0
        ) as pref:
            for step_idx in range(total_batches):
                if step_idx == warmup:
                    if use_distributed and num_processes > 1:
                        multihost_utils.sync_global_devices("multihost_bench_start")
                    t_start = time.perf_counter()
                dev_batch = next(pref)
                if step_idx == 0:
                    # Verify sharded device_transform compiles and executes cleanly once in warmup.
                    out = jit_dt(dev_batch, bundle.run_key)
                    jax.block_until_ready(out)
                else:
                    jax.block_until_ready(dev_batch)
            if use_distributed and num_processes > 1:
                multihost_utils.sync_global_devices("multihost_bench_end")
            t_end = time.perf_counter()
            host_wait = _stats(pref.producer_host_wait_ms[warmup : warmup + steps])
            h2d_put = _stats(pref.h2d_dma_ms[warmup : warmup + steps])
            h2d_wait = _stats(pref.exposed_h2d_wait_ms[warmup : warmup + steps])
            peak_shm_mib = round(pref.peak_shm_bytes / (1024 * 1024), 2)

        elapsed = max(t_end - t_start, 1e-9)
        per_host_sps = (steps * host_batch_size) / elapsed
        return {
            "process_id": process_id,
            "num_processes": num_processes,
            "host_batch_size": host_batch_size,
            "global_batch_size": global_batch_size,
            "num_workers": num_workers,
            "cpu_cores": cpu_cores,
            "steps": steps,
            "elapsed_s": round(elapsed, 4),
            "per_host_samples_per_sec": round(per_host_sps, 2),
            "host_wait": host_wait,
            "h2d_put": h2d_put,
            "h2d_wait": h2d_wait,
            "peak_dev_shm_mib": peak_shm_mib,
            "dev_shm_budget_bytes": shm_budget_bytes,
            "peak_rss_mib": round(_rss_bytes() / (1024 * 1024), 2),
        }
    finally:
        if use_distributed and num_processes > 1:
            jax.distributed.shutdown()


def _parse_marked_json(stdout: str, label: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_JSON_MARKER):
            return json.loads(line[len(_JSON_MARKER) :])
    raise RuntimeError(f"Subprocess {label!r} produced no JSON payload:\n{stdout}")


def _run_subprocess_json(cmd: list[str], label: str) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess {label!r} exited {proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return _parse_marked_json(proc.stdout, label)


def _run_multihost_scaling_suite(
    *,
    process_counts: list[int],
    host_batch_size: int,
    workers_per_host: int,
    warmup: int,
    steps: int,
    num_images: int,
    fixture_dir: Path | None,
) -> dict[str, Any]:
    from benchmark_performance import generate_jpeg_fixtures

    avail_cpus = _available_cpus()
    phys_groups = _physical_core_groups(avail_cpus)
    max_p = max(process_counts)
    phys_per_host = max(1, len(phys_groups) // max_p)
    can_pin_disjoint = len(phys_groups) >= max_p
    cores_per_host = (
        sum(len(g) for g in phys_groups[:phys_per_host])
        if can_pin_disjoint
        else max(1, len(avail_cpus) // max_p)
    )
    # Reserve 1 physical core per simulated host for main/prefetcher when splitting
    # a single machine across multiple hosts to avoid worker-vs-main oversubscription.
    max_host_workers = (
        max(1, phys_per_host - 1)
        if (max_p > 1 and phys_per_host >= 2)
        else phys_per_host
    )
    effective_workers = min(workers_per_host, max_host_workers)

    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="justdata-mh-")
        if fixture_dir is None
        else None
    )
    active_dir = Path(tmp_ctx.name) if tmp_ctx is not None else fixture_dir
    assert active_dir is not None

    try:
        generate_jpeg_fixtures(active_dir, num_images=num_images, size=256)
        runs: list[dict[str, Any]] = []
        baseline_per_host_sps: float | None = None

        for p_count in sorted(set(process_counts)):
            shm_start_bytes, shm_before = _snapshot_dev_shm()
            port = _find_free_port()
            procs: list[subprocess.Popen[str]] = []
            with _ShmPeakMonitor() as shm_mon:
                for pid in range(p_count):
                    if can_pin_disjoint:
                        start_idx = pid * phys_per_host
                        core_slice = [
                            cpu
                            for grp in phys_groups[
                                start_idx : start_idx + phys_per_host
                            ]
                            for cpu in grp
                        ]
                    else:
                        core_slice = []
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--multihost-worker",
                        "--fixture-dir",
                        str(active_dir),
                        "--process-id",
                        str(pid),
                        "--num-processes",
                        str(p_count),
                        "--coordinator-port",
                        str(port),
                        "--host-batch-size",
                        str(host_batch_size),
                        "--workers",
                        str(effective_workers),
                        "--multihost-warmup",
                        str(warmup),
                        "--multihost-steps",
                        str(steps),
                        "--cpu-cores",
                        ",".join(str(c) for c in core_slice),
                    ]
                    procs.append(
                        subprocess.Popen(
                            cmd,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                        )
                    )

                host_results: list[dict[str, Any]] = []
                errors: list[str] = []
                for pid, proc in enumerate(procs):
                    out, err = proc.communicate(timeout=300)
                    if proc.returncode != 0:
                        errors.append(
                            f"P={p_count} pid={pid} rc={proc.returncode}: {err[-600:]}"
                        )
                    else:
                        host_results.append(
                            _parse_marked_json(out, f"multihost-P{p_count}-pid{pid}")
                        )
                if errors:
                    raise RuntimeError("\n".join(errors))

            leaked_shm = _wait_shm_clean(shm_before)
            shm_budget_bytes = shm_start_bytes + sum(
                int(h["dev_shm_budget_bytes"]) for h in host_results
            )
            per_host_values = [h["per_host_samples_per_sec"] for h in host_results]
            mean_per_host = statistics.mean(per_host_values)
            agg_sps = sum(per_host_values)
            if p_count == 1 or baseline_per_host_sps is None:
                baseline_per_host_sps = mean_per_host
            efficiency = (
                mean_per_host / baseline_per_host_sps
                if baseline_per_host_sps > 0
                else 0.0
            )
            entry = {
                "num_processes": p_count,
                "host_batch_size": host_batch_size,
                "global_batch_size": p_count * host_batch_size,
                "workers_per_host": effective_workers,
                "cores_per_host": cores_per_host
                if len(avail_cpus) >= p_count * cores_per_host
                else None,
                "per_host_samples_per_sec": round(mean_per_host, 2),
                "min_host_samples_per_sec": round(min(per_host_values), 2),
                "max_host_samples_per_sec": round(max(per_host_values), 2),
                "aggregate_samples_per_sec": round(agg_sps, 2),
                "per_host_scaling_efficiency": round(efficiency, 4),
                "passed_efficiency_gate": (
                    efficiency >= MIN_MULTIHOST_SCALING_EFFICIENCY
                    if p_count > 1
                    else True
                ),
                "peak_dev_shm_mib": round(shm_mon.peak_bytes / (1024 * 1024), 2),
                "dev_shm_budget_mib": round(shm_budget_bytes / (1024 * 1024), 2),
                "within_dev_shm_budget": shm_mon.peak_bytes <= shm_budget_bytes,
                "leaked_shm_segments": leaked_shm,
                "hosts": host_results,
            }
            runs.append(entry)
            print(
                f"[multihost] P={p_count} (B_host={host_batch_size}, B_global={p_count * host_batch_size}): "
                f"{entry['per_host_samples_per_sec']:.1f} samp/s/host "
                f"(agg={entry['aggregate_samples_per_sec']:.1f} samp/s, "
                f"eff={entry['per_host_scaling_efficiency'] * 100:.1f}%, "
                f"peak_shm={entry['peak_dev_shm_mib']:.1f}/{entry['dev_shm_budget_mib']:.1f} MiB, "
                f"leaked={leaked_shm})",
                flush=True,
            )

        all_passed = all(
            r["passed_efficiency_gate"]
            and r["within_dev_shm_budget"]
            and r["leaked_shm_segments"] == 0
            for r in runs
        )
        return {
            "workload": "imagenet_rsb_a2",
            "host_batch_size": host_batch_size,
            "workers_per_host": effective_workers,
            "cores_per_host": cores_per_host,
            "min_efficiency_threshold": MIN_MULTIHOST_SCALING_EFFICIENCY,
            "passed": all_passed,
            "runs": runs,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _parse_int_list(raw: list[str]) -> list[int]:
    values: list[int] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                values.append(int(tok))
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", nargs=4, metavar=("PROFILE", "RECORDS", "PREFETCH", "CACHE")
    )
    parser.add_argument("--quota-probe", action="store_true")
    parser.add_argument("--multihost-worker", action="store_true")
    parser.add_argument("--fixture-dir", type=Path, default=None)
    parser.add_argument("--process-id", type=int, default=0)
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--coordinator-port", type=int, default=0)
    parser.add_argument("--cpu-cores", type=str, default="")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dense-records", nargs="+", default=["32", "256"])
    parser.add_argument("--dense-prefetch", nargs="+", default=["1", "2"])
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--skip-multihost", action="store_true")
    parser.add_argument("--multihost-counts", nargs="+", default=None)
    parser.add_argument("--host-batch-size", type=int, default=32)
    parser.add_argument("--multihost-warmup", type=int, default=5)
    parser.add_argument("--multihost-steps", type=int, default=20)
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.case:
        profile, records, prefetch, cache = args.case
        res = _run_dense_case(
            profile,
            int(records),
            int(prefetch),
            num_workers=args.workers,
            cache=(cache == "cache"),
        )
        print(_JSON_MARKER + json.dumps(res), flush=True)
        return

    if args.quota_probe:
        res = _run_quota_probe(num_workers=args.workers)
        print(_JSON_MARKER + json.dumps(res), flush=True)
        return

    if args.multihost_worker:
        assert args.fixture_dir is not None
        cores = [int(c) for c in args.cpu_cores.split(",") if c.strip()]
        res = _run_multihost_worker(
            fixture_dir=args.fixture_dir,
            process_id=args.process_id,
            num_processes=args.num_processes,
            coordinator_port=args.coordinator_port,
            host_batch_size=args.host_batch_size,
            num_workers=args.workers,
            warmup=args.multihost_warmup,
            steps=args.multihost_steps,
            cpu_cores=cores,
            use_distributed=True,
        )
        print(_JSON_MARKER + json.dumps(res), flush=True)
        return

    avail_cpus = _available_cpus()
    if args.multihost_counts is None:
        mh_counts = [1, 2, 4] if len(avail_cpus) >= 4 else [1, 2]
    else:
        mh_counts = _parse_int_list(args.multihost_counts)
        if 1 not in mh_counts:
            mh_counts = [1, *mh_counts]

    dense_profiles: list[dict[str, Any]] = []
    cache_check: dict[str, Any] | None = None
    quota_probe: dict[str, Any] | None = None

    if not args.skip_dense:
        record_counts = _parse_int_list(args.dense_records)
        prefetch_levels = _parse_int_list(args.dense_prefetch)
        for profile in SHAPES:
            for records in record_counts:
                for prefetch in prefetch_levels:
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--case",
                        profile,
                        str(records),
                        str(prefetch),
                        "stream",
                        "--workers",
                        str(args.workers),
                    ]
                    res = _run_subprocess_json(
                        cmd, f"dense-{profile}-{records}-p{prefetch}"
                    )
                    dense_profiles.append(res)
                    print(json.dumps(res), flush=True)

        cache_check = _run_subprocess_json(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--case",
                "training",
                "32",
                "1",
                "cache",
                "--workers",
                str(args.workers),
            ],
            "dense-cache-32",
        )
        print(json.dumps(cache_check), flush=True)

        quota_probe = _run_subprocess_json(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--quota-probe",
                "--workers",
                str(args.workers),
            ],
            "dense-quota-probe",
        )
        print(json.dumps(quota_probe), flush=True)

    multihost_scaling: dict[str, Any] | None = None
    if not args.skip_multihost:
        multihost_scaling = _run_multihost_scaling_suite(
            process_counts=mh_counts,
            host_batch_size=args.host_batch_size,
            workers_per_host=args.workers,
            warmup=args.multihost_warmup,
            steps=args.multihost_steps,
            num_images=args.num_images,
            fixture_dir=args.fixture_dir,
        )

    all_leaked = (
        sum(int(r.get("leaked_shm_segments", 0)) for r in dense_profiles)
        + (int(cache_check.get("leaked_shm_segments", 0)) if cache_check else 0)
        + (int(quota_probe.get("leaked_shm_segments", 0)) if quota_probe else 0)
        + (
            sum(
                int(r.get("leaked_shm_segments", 0))
                for r in multihost_scaling.get("runs", [])
            )
            if multihost_scaling
            else 0
        )
    )
    peak_shm_candidates = (
        [float(r.get("peak_dev_shm_mib", 0.0)) for r in dense_profiles]
        + ([float(cache_check.get("peak_dev_shm_mib", 0.0))] if cache_check else [])
        + (
            [
                float(r.get("peak_dev_shm_mib", 0.0))
                for r in multihost_scaling.get("runs", [])
            ]
            if multihost_scaling
            else []
        )
    )

    from importlib.metadata import version as pkg_version

    report: dict[str, Any] = {
        "schema_version": 2,
        "benchmark": "input_resources",
        "justdata_version": pkg_version("justdata"),
        "tensorflow_installed": importlib.util.find_spec("tensorflow") is not None,
        "hardware": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": len(avail_cpus),
        },
        "dense_profiles": dense_profiles,
        "cache_check": cache_check,
        "quota_probe": quota_probe,
        "multihost_scaling": multihost_scaling,
        "shm_audit": {
            "total_leaked_segments": all_leaked,
            "peak_dev_shm_mib": round(max(peak_shm_candidates, default=0.0), 2),
        },
        "passed": (
            all_leaked == 0
            and (multihost_scaling is None or bool(multihost_scaling["passed"]))
        ),
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote resource benchmark report to {args.json_out}", flush=True)

    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
