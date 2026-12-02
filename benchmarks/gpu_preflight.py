"""Verify JAX main-process execution beside spawned CPU-only Grain input workers.

uv run python benchmarks/gpu_preflight.py

Keep top-level imports strictly host-safe so spawned Grain workers unpickling
``__mp_main__`` never load ``jax``, ``justdata.jax``, or device modules. Initializes
JAX in the main process, iterates 2 batches through a ``num_workers=2``
``DevicePrefetcher`` + ``jax.jit(bundle.device_transform)``, confirms spawned worker
PIDs report zero non-CPU XLA backends and zero ``justdata.jax`` imports, and verifies
finite output parity against ``num_workers=0`` CPU execution. GPU placement assertions
are enforced whenever a GPU device is present and skipped on CPU-only hosts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
import sys
from typing import Any, Literal

import numpy as np

from justdata.core.protocols import ArraySpec, BatchSchema
from justdata.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    TopologySpec,
)


class _PreflightRecordSource:
    """Deterministic picklable synthetic RGB RecordSource for preflight checks."""

    def __init__(
        self, num_examples: int = 8, height: int = 32, width: int = 32
    ) -> None:
        self._num_examples = num_examples
        self._height = height
        self._width = width

    def __len__(self) -> int:
        return self._num_examples

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = np.random.default_rng(index)
        image = rng.integers(
            0, 256, size=(self._height, self._width, 3), dtype=np.uint8
        )
        return {
            "image": image,
            "label": np.int32(index % 4),
            "metadata": {"example_id": int(index)},
        }

    def source_digest(self) -> str:
        return f"preflight-{self._num_examples}x{self._height}x{self._width}"

    def get_record_metadata(self, index: int) -> dict[str, Any]:
        return {"example_id": int(index)}


@dataclass(frozen=True)
class _WorkerIsolationProbe:
    """Picklable HostTransform auditing spawned worker PID, backends, and imports."""

    is_stochastic: bool = False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        justdata_jax_loaded = int("justdata.jax" in sys.modules)
        non_cpu_backends = 0
        if "jax" in sys.modules:
            # Read the backend cache directly: the public `jax.extend.backend.backends()`
            # initializes XLA clients when none exist, and `import grain` loads `jax`
            # without `jax.extend`.
            xla_bridge = sys.modules.get("jax._src.xla_bridge")
            if xla_bridge is None:
                raise RuntimeError(
                    "jax is loaded in the worker but jax._src.xla_bridge is not; "
                    "cannot read initialized XLA backends."
                )
            initialized = getattr(xla_bridge, "_backends", None)
            if not isinstance(initialized, Mapping):
                raise RuntimeError(
                    "jax._src.xla_bridge._backends is not a Mapping "
                    f"(got {type(initialized).__name__}); cannot read initialized "
                    "XLA backends."
                )
            non_cpu_backends = sum(1 for name in initialized if name != "cpu")
        return dict(sample) | {
            "worker_pid": np.int64(os.getpid()),
            "non_cpu_backends": np.int32(non_cpu_backends),
            "justdata_jax_loaded": np.int32(justdata_jax_loaded),
        }


@dataclass(frozen=True)
class _PreflightSpec(PipelineSpec):
    height: int = 32
    width: int = 32

    def compile(
        self,
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        del mode, start_cutpoint, mixing_scope, data_shards
        from justdata.jax.stages import DeviceStage
        from justdata.vision.device.normalize import (
            IMAGENET_MEAN,
            IMAGENET_STD,
            NormalizeImage,
            PermuteNHWCToNCHW,
            ScaleUint8ToFloat32,
        )

        host_schema = BatchSchema(
            {
                "image": ArraySpec((None, self.height, self.width, 3), "uint8"),
                "label": ArraySpec((None,), "int32"),
                "worker_pid": ArraySpec((None,), "int64"),
                "non_cpu_backends": ArraySpec((None,), "int32"),
                "justdata_jax_loaded": ArraySpec((None,), "int32"),
            }
        )
        device_schema = BatchSchema(
            {
                "image": ArraySpec((None, 3, self.height, self.width), "float32"),
                "label": ArraySpec((None,), "int32"),
                "worker_pid": ArraySpec((None,), "int64"),
                "non_cpu_backends": ArraySpec((None,), "int32"),
                "justdata_jax_loaded": ArraySpec((None,), "int32"),
            }
        )
        device = DeviceStage(
            (
                ScaleUint8ToFloat32(),
                NormalizeImage(
                    normalization_mode="mean_std",
                    mean=IMAGENET_MEAN,
                    std=IMAGENET_STD,
                ),
                PermuteNHWCToNCHW(),
            )
        )
        return PipelinePlan(
            host=HostStage(preprocess=(_WorkerIsolationProbe(),)),
            device=device,
            host_schema=host_schema,
            device_schema=device_schema,
            layout="bchw",
        )


def _collect_batches(
    source: _PreflightRecordSource,
    spec: _PreflightSpec,
    *,
    num_workers: int,
    num_batches: int = 2,
    sharding: Any | None = None,
    expected_device: Any | None = None,
) -> tuple[list[np.ndarray], set[int], int, int]:
    import jax

    from justdata.jax.loader import load
    from justdata.jax.topology import is_single_device_sharding

    options = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=num_workers,
        per_worker_buffer_size=1,
        metadata_mode="numeric_only",
    )
    is_single_device = sharding is not None and is_single_device_sharding(sharding)
    topology = TopologySpec() if is_single_device else None
    bundle = load(source, None, spec, loader_options=options, topology=topology)
    transform = jax.jit(bundle.device_transform)
    run_key = (
        jax.device_put(bundle.run_key, sharding) if is_single_device else bundle.run_key
    )

    outputs: list[np.ndarray] = []
    worker_pids: set[int] = set()
    max_non_cpu_backends = 0
    max_jax_loaded = 0

    with bundle.iter_device(sharding=sharding, prefetch=2, epoch=0) as device_iter:
        for batch in device_iter:
            if expected_device is not None:
                input_devices = batch["image"].devices()
                if expected_device not in input_devices:
                    raise RuntimeError(
                        f"Expected prefetched batch on {expected_device}, got {input_devices}."
                    )
            transformed = transform(batch, run_key)
            images = transformed["image"]
            if expected_device is not None:
                devices = images.devices()
                if expected_device not in devices:
                    raise RuntimeError(
                        f"Expected transformed batch on {expected_device}, got {devices}."
                    )
            img_np = np.asarray(images)
            if not np.all(np.isfinite(img_np)):
                raise RuntimeError("Non-finite output detected during preflight.")
            outputs.append(img_np)

            pids = np.asarray(transformed["worker_pid"]).tolist()
            worker_pids.update(int(pid) for pid in pids)
            max_non_cpu_backends = max(
                max_non_cpu_backends,
                int(np.max(np.asarray(transformed["non_cpu_backends"]))),
            )
            max_jax_loaded = max(
                max_jax_loaded,
                int(np.max(np.asarray(transformed["justdata_jax_loaded"]))),
            )
            if len(outputs) >= num_batches:
                break

    if len(outputs) != num_batches:
        raise RuntimeError(
            f"Expected {num_batches} preflight batches, got {len(outputs)}."
        )
    return outputs, worker_pids, max_non_cpu_backends, max_jax_loaded


def run_preflight() -> dict[str, Any]:
    """Execute the multi-worker DevicePrefetcher + JAX JIT preflight check."""
    import jax

    from justdata.jax.topology import make_single_device_sharding

    # Initialize JAX in the main process before spawning Grain workers.
    all_devices = jax.devices()
    gpu_devices = [d for d in all_devices if d.platform == "gpu"]
    cpu_device = jax.devices("cpu")[0]
    active_gpu = gpu_devices[0] if gpu_devices else None

    source = _PreflightRecordSource(num_examples=8, height=32, width=32)
    spec = _PreflightSpec(height=32, width=32)
    main_pid = os.getpid()

    mp_outputs, worker_pids, max_non_cpu, max_jax_loaded = _collect_batches(
        source,
        spec,
        num_workers=2,
        num_batches=2,
        expected_device=active_gpu,
    )

    spawned_pids = sorted(pid for pid in worker_pids if pid != main_pid)
    if not spawned_pids:
        raise RuntimeError(
            f"Expected spawned Grain worker PIDs distinct from main pid {main_pid}; "
            f"observed {sorted(worker_pids)}."
        )
    if max_non_cpu != 0:
        raise RuntimeError(
            f"Spawned Grain worker initialized non-CPU XLA backends ({max_non_cpu})."
        )
    if max_jax_loaded != 0:
        raise RuntimeError("Spawned Grain worker imported `justdata.jax`.")

    cpu_sharding = make_single_device_sharding(cpu_device)
    with jax.default_device(cpu_device):
        cpu_outputs, _cpu_pids, _cpu_non_cpu, _cpu_jax_loaded = _collect_batches(
            source,
            spec,
            num_workers=0,
            num_batches=2,
            sharding=cpu_sharding,
            expected_device=cpu_device,
        )

    max_abs_diff = 0.0
    for mp_arr, cpu_arr in zip(mp_outputs, cpu_outputs, strict=True):
        diff = float(np.max(np.abs(mp_arr - cpu_arr)))
        max_abs_diff = max(max_abs_diff, diff)
        if diff > 1e-4:
            raise RuntimeError(
                f"Multi-worker output differs from num_workers=0 CPU reference by {diff}."
            )

    return {
        "main_pid": main_pid,
        "spawned_worker_pids": spawned_pids,
        "worker_non_cpu_backends": max_non_cpu,
        "worker_justdata_jax_loaded": bool(max_jax_loaded),
        "gpu_device": str(active_gpu) if active_gpu is not None else None,
        "cpu_device": str(cpu_device),
        "batches_checked": len(mp_outputs),
        "max_abs_diff_vs_cpu": max_abs_diff,
    }


def main() -> None:
    report = run_preflight()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
