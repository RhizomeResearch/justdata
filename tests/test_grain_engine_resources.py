"""Tests for xylax.core.engine resource isolation, SHM caps, RNG parity, and sidecars."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from xylax.core._storage import CACHE_SCHEMA, ArrowRecordStore, write_arrow_store
from xylax.core.cache import CachePolicy, materialize_host_cache
from xylax.core.engine import (
    SHM_MIN_NBYTES,
    ConcatRecordSource,
    HostWorkerError,
    IndexedRecordSource,
    assert_worker_isolation,
    build_host_iterator,
    check_dev_shm_preflight,
    compute_epoch_cardinality,
    compute_worker_intra_op_threads,
    estimate_shm_batch_bytes,
    iter_canonical_records,
    make_host_rng,
    preflight_worker_source,
    preflight_worker_transforms,
)
from xylax.core.executed_config import canonical_config_sha256
from xylax.core.protocols import (
    ArraySpec,
    BatchSchema,
    RecordSource,
    SourceProvenance,
    describe_source_tree,
    get_source_provenance,
    release_source_handles,
    walk_record_sources,
)
from xylax.core.specs import HostStage, LoaderOptions, PipelinePlan, TopologySpec


class _DummyDeviceTransform:
    is_stochastic: bool = False

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        del key
        return batch


class _InMemorySource:
    """Picklable minimal RecordSource for engine unit tests."""

    def __init__(
        self,
        n: int,
        *,
        value_shape: tuple[int, ...] = (4,),
        dtype: str = "float32",
        prefix: str = "rec",
        extra_small_leaves: int = 0,
        include_supervision_valid: bool = False,
        fail_index: int | None = None,
    ) -> None:
        self._n = n
        self._value_shape = value_shape
        self._dtype = dtype
        self._prefix = prefix
        self._extra_small_leaves = extra_small_leaves
        self._include_supervision_valid = include_supervision_valid
        self._fail_index = fail_index

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self._n:
            raise IndexError(index)
        if self._fail_index is not None and index == self._fail_index:
            raise ValueError(f"boom on record {index}")
        sample: dict[str, Any] = {
            "x": np.full(self._value_shape, index + 1, dtype=np.dtype(self._dtype)),
            "label": np.int32(index % 7),
            "metadata": {
                "example_id": f"{self._prefix}_{index:04d}",
                "split": "train",
                "rank": np.int64(index * 10),
            },
        }
        if self._include_supervision_valid:
            sample["supervision_valid"] = np.bool_(True)
        for k in range(self._extra_small_leaves):
            sample[f"small_{k}"] = np.full((4,), index + k, dtype=np.int32)
        return sample

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        if index < 0 or index >= self._n:
            raise IndexError(index)
        return {
            "example_id": f"{self._prefix}_{index:04d}",
            "split": "train",
            "rank": index * 10,
        }

    def source_digest(self) -> str:
        return f"mem:{self._prefix}:{self._n}:{self._value_shape}:{self._dtype}"


class _StochasticNoiseTransform:
    is_stochastic: bool = True

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None
    ) -> dict[str, Any]:
        assert rng is not None
        out = dict(sample)
        noise = rng.integers(0, 1000, size=sample["x"].shape, dtype=np.int32)
        out["x"] = sample["x"].astype(np.float32) + noise.astype(np.float32)
        return out


class _WorkerProbeTransform:
    """Inspects worker isolation and C-library threadpool clamping inside Grain workers."""

    is_stochastic: bool = False

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None
    ) -> dict[str, Any]:
        del rng
        import pyarrow as pa
        import threadpoolctl

        blas_threads = [
            int(info["num_threads"])
            for info in threadpoolctl.threadpool_info()
            if info.get("num_threads") is not None
        ]
        max_blas = max(blas_threads) if blas_threads else 0

        try:
            import cv2
        except ImportError:
            cv2_threads = -1
        else:
            cv2_threads = int(cv2.getNumThreads())

        jax_mod = sys.modules.get("jax")
        jax_platforms_val = (
            getattr(getattr(jax_mod, "config", None), "jax_platforms", None)
            if jax_mod is not None
            else None
        )
        jax_cpu_ok = (jax_platforms_val == "cpu") and (
            os.environ.get("JAX_PLATFORMS") == "cpu"
        )
        leaked_device = any(
            mod in sys.modules
            for mod in (
                "xylax.jax",
                "xylax.vision.device",
                "xylax.acoustic.device",
            )
        )

        out = dict(sample)
        out["worker_pid"] = np.int64(os.getpid())
        out["max_blas_threads"] = np.int32(max_blas)
        out["pa_cpu_count"] = np.int32(pa.cpu_count())
        out["pa_io_threads"] = np.int32(pa.io_thread_count())
        out["cv2_threads"] = np.int32(cv2_threads)
        out["jax_cpu_ok"] = np.bool_(jax_cpu_ok)
        out["leaked_device"] = np.bool_(leaked_device)
        return out


class _FailingTransform:
    is_stochastic: bool = False

    def __init__(self, fail_label: int) -> None:
        self._fail_label = fail_label

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None
    ) -> dict[str, Any]:
        del rng
        if int(sample["label"]) == self._fail_label:
            raise ValueError("bad sample in transform")
        return sample


def _make_plan(
    batch_size: int,
    *,
    value_shape: tuple[int, ...] = (4,),
    dtype: str = "float32",
    preprocess: tuple[Any, ...] = (),
    augment: tuple[Any, ...] = (),
    num_repeats: int = 1,
    extra_small_leaves: int = 0,
    include_supervision_valid: bool = False,
    include_metadata: bool = True,
    extra_fields: Mapping[str, ArraySpec] | None = None,
    view_descriptors: tuple[Mapping[str, Any], ...] = (),
) -> PipelinePlan:
    fields: dict[str, ArraySpec | BatchSchema] = {
        "x": ArraySpec((batch_size, *value_shape), dtype),
        "label": ArraySpec((batch_size,), "int32"),
        "padding_mask": ArraySpec((batch_size,), "bool"),
        "global_record_index": ArraySpec((batch_size,), "int64"),
        "epoch": ArraySpec((), "int32"),
        "view": ArraySpec((), "int32"),
        "batch_index": ArraySpec((), "int64"),
    }
    if num_repeats > 1:
        fields["repetition_index"] = ArraySpec((batch_size,), "int32")
    if include_supervision_valid:
        fields["supervision_valid"] = ArraySpec((batch_size,), "bool")
    if include_metadata:
        fields["metadata"] = BatchSchema(
            {
                "rank": ArraySpec((batch_size,), "int64"),
                "row_id": ArraySpec((batch_size,), "int64"),
                "view_id": ArraySpec((batch_size,), "int64"),
            }
        )
    for k in range(extra_small_leaves):
        fields[f"small_{k}"] = ArraySpec((batch_size, 4), "int32")
    if extra_fields:
        fields.update(extra_fields)
    schema = BatchSchema(fields)
    return PipelinePlan(
        host=HostStage(preprocess=preprocess, augment=augment),
        device=_DummyDeviceTransform(),
        host_schema=schema,
        device_schema=schema,
        num_repeats=num_repeats,
        view_descriptors=view_descriptors,
    )


def _list_shm_entries() -> set[str]:
    if not os.path.isdir("/dev/shm"):
        return set()
    return set(os.listdir("/dev/shm"))


def test_engine_lazy_grain_import_firewall() -> None:
    """Importing xylax.core.engine and running pure helpers keeps grain/jax/scipy/tf out of sys.modules."""
    code = (
        "import sys; "
        "import xylax.core.engine as eng; "
        "banned = [m for m in ('grain', 'jax', 'jaxlib', 'scipy', 'tensorflow') if m in sys.modules]; "
        "assert not banned, f'Banned modules imported on engine import: {banned}'; "
        "assert eng.compute_epoch_cardinality(10, global_batch_size=4, drop_remainder=False) == 3; "
        "assert 'grain' not in sys.modules, 'grain imported during pure cardinality check'; "
        "print('ENGINE_FIREWALL_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "ENGINE_FIREWALL_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


_PROBE_FIELDS = {
    "worker_pid": ArraySpec((4,), "int64"),
    "max_blas_threads": ArraySpec((4,), "int32"),
    "pa_cpu_count": ArraySpec((4,), "int32"),
    "pa_io_threads": ArraySpec((4,), "int32"),
    "cv2_threads": ArraySpec((4,), "int32"),
    "jax_cpu_ok": ArraySpec((4,), "bool"),
    "leaked_device": ArraySpec((4,), "bool"),
}


def _assert_isolated_worker_batch(batch: Mapping[str, Any], intra: int) -> None:
    """Assert one probed batch ran in a CPU-only worker clamped to ``intra`` threads."""
    assert np.all(batch["worker_pid"] != os.getpid())
    assert np.all(batch["pa_cpu_count"] == intra)
    assert np.all(batch["pa_io_threads"] == 1)
    assert np.all(batch["max_blas_threads"] <= intra)
    assert np.all(batch["jax_cpu_ok"])
    assert not np.any(batch["leaked_device"])
    if int(batch["cv2_threads"][0]) != -1:
        assert np.all(batch["cv2_threads"] == intra)


def test_worker_threadpool_auto_budget_and_isolation() -> None:
    """Auto intra_op_threads clamps each worker to cpu_budget // num_workers, CPU-only.

    The explicit ``intra_op_threads`` override is probed by the ArrowRecordStore worker test.
    """
    plan = _make_plan(
        4, preprocess=(_WorkerProbeTransform(),), extra_fields=_PROBE_FIELDS
    )
    orig_env_jax = os.environ.get("JAX_PLATFORMS")
    opts = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=2,
        per_worker_buffer_size=1,
        intra_op_threads=None,
    )
    with build_host_iterator(
        _InMemorySource(8), plan, loader_options=opts, topology=TopologySpec()
    ) as it:
        batches = list(it)

    assert len(batches) == 2
    # Main-process os.environ must NOT be mutated by worker clamping.
    assert os.environ.get("JAX_PLATFORMS") == orig_env_jax
    expected_auto = compute_worker_intra_op_threads(
        num_workers=2, intra_op_threads=None
    )
    for batch in batches:
        _assert_isolated_worker_batch(batch, expected_auto)


def test_linux_dev_shm_preflight_fails_fast() -> None:
    """Verify Linux /dev/shm preflight fails fast with actionable remediation guidance."""
    # Single large leaf: batch=8, shape=(64, 64, 4), float32 => 512 KiB/batch (>= 64 KiB)
    plan = _make_plan(
        8, value_shape=(64, 64, 4), dtype="float32", extra_small_leaves=10
    )
    est = estimate_shm_batch_bytes(plan.host_schema, host_batch_size=8)
    assert est == 8 * 64 * 64 * 4 * 4  # Small leaves excluded from SHM estimate!

    tiny_stat = SimpleNamespace(f_bavail=1, f_frsize=4096)  # 4 KiB available
    with patch("xylax.core.engine.sys.platform", "linux"):
        with patch("xylax.core.engine.os.path.exists", return_value=True):
            with patch("xylax.core.engine.os.statvfs", return_value=tiny_stat):
                with pytest.raises(RuntimeError, match=r"/dev/shm.*--shm-size"):
                    check_dev_shm_preflight(
                        num_workers=4,
                        per_worker_buffer_size=2,
                        estimated_shm_batch_bytes=est,
                    )

                # Also enforced automatically by build_host_iterator before spawning workers!
                opts = LoaderOptions(
                    global_batch_size=8,
                    mode="eval",
                    num_workers=2,
                    per_worker_buffer_size=2,
                )
                with pytest.raises(RuntimeError, match=r"/dev/shm"):
                    build_host_iterator(
                        _InMemorySource(8, value_shape=(64, 64, 4)),
                        plan,
                        loader_options=opts,
                        topology=TopologySpec(),
                    )

                # Variable-length leaves are sized from a record measured in the
                # main process before workers spawn.
                dynamic_plan = _make_plan(
                    8, extra_fields={"x": ArraySpec((8, None, 4), "float32")}
                )
                with pytest.raises(RuntimeError, match=r"/dev/shm.*--shm-size"):
                    build_host_iterator(
                        _InMemorySource(8, value_shape=(4096, 4)),
                        dynamic_plan,
                        loader_options=opts,
                        topology=TopologySpec(),
                    )


def test_shm_batch_estimate_sizes_dynamic_leaves_from_a_measured_record() -> None:
    """Dynamic inner dimensions are budgeted from a measured record, never skipped."""
    schema = BatchSchema(
        {
            "waveform": ArraySpec((None, None, 1), "float32"),
            "image": ArraySpec((None, 64, 64, 4), "float32"),
            "label": ArraySpec((None,), "int32"),
        }
    )
    record = {
        "waveform": np.zeros((16_000, 1), dtype=np.float32),
        "image": np.zeros((64, 64, 4), dtype=np.float32),
        "label": np.int32(0),
    }
    assert estimate_shm_batch_bytes(schema, 8, record=record) == (
        8 * 16_000 * 4 + 8 * 64 * 64 * 4 * 4
    )
    # A dynamic leaf whose measured batch stays under SHM_MIN_NBYTES is not shared.
    short = {**record, "waveform": np.zeros((100, 1), dtype=np.float32)}
    assert estimate_shm_batch_bytes(schema, 8, record=short) == 8 * 64 * 64 * 4 * 4
    with pytest.raises(ValueError, match=r"waveform.*dynamic"):
        estimate_shm_batch_bytes(schema, 8)


def test_selective_shared_memory_fd_cap_and_zero_shm_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only leaves >= 65_536 bytes use SharedMemoryArray; early close leaks 0 SHM segments."""
    import grain.python as grain_py

    import xylax.core.engine as engine

    # 35 small leaves (< 64 KiB each) + 1 large leaf (batch=4 * 64 * 64 * 4 = 65_536 bytes)
    source = _InMemorySource(
        24,
        value_shape=(64, 64),
        dtype="float32",
        extra_small_leaves=35,
    )
    plan = _make_plan(
        4,
        value_shape=(64, 64),
        dtype="float32",
        extra_small_leaves=35,
    )
    opts = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=2,
        per_worker_buffer_size=2,
        intra_op_threads=1,
    )

    # Record which leaves of each raw worker batch arrive as SharedMemoryArray before the
    # iterator unwraps them, without pulling batches past the iterator's own accounting.
    shm_leaves_per_batch: list[list[str]] = []
    real_unwrap = engine._unwrap_shm_tree

    def _shm_paths(obj: Any, prefix: str = "") -> list[str]:
        if isinstance(obj, dict):
            return [
                path
                for k, v in obj.items()
                for path in _shm_paths(v, f"{prefix}.{k}" if prefix else k)
            ]
        return [prefix] if isinstance(obj, grain_py.SharedMemoryArray) else []

    def _recording_unwrap(obj: Any, shm_cls: type[Any] | None) -> Any:
        if isinstance(obj, dict) and "padding_mask" in obj:
            shm_leaves_per_batch.append(_shm_paths(obj))
        return real_unwrap(obj, shm_cls)

    monkeypatch.setattr(engine, "_unwrap_shm_tree", _recording_unwrap)
    shm_before = _list_shm_entries()

    with build_host_iterator(
        source, plan, loader_options=opts, topology=TopologySpec()
    ) as it:
        batches = [next(it)]

    # Consumer receives plain np.ndarray (never leaked SharedMemoryArray subclass).
    for batch in batches:
        assert type(batch["x"]) is np.ndarray
        assert batch["x"].nbytes == SHM_MIN_NBYTES
        assert type(batch["small_0"]) is np.ndarray
        assert type(batch["padding_mask"]) is np.ndarray
    # Out of 40+ leaves (35 small_* + label + padding_mask + global_record_index +
    # epoch + view + batch_index + metadata.* + x), ONLY "x" (>= 64 KiB) used SHM.
    assert shm_leaves_per_batch == [["x"]]

    # Closing after 1 of 6 batches, before each of the 2 workers delivered one, must
    # drain the still-pending worker iterators and leave 0 /dev/shm files once close()
    # returns, without the caller collecting garbage or waiting.
    leaked = {n for n in _list_shm_entries() - shm_before if n.startswith("psm_")}
    assert leaked == set(), f"Leaked /dev/shm segments: {leaked}"


def test_cache_quota_abort_in_workers_leaks_no_shared_memory(tmp_path: Path) -> None:
    """A quota_exceeded abort of a worker-backed cache build unlinks every SHM segment.

    Runs in a fresh interpreter so Python's resource_tracker, which warns at shutdown about
    segments still registered, audits the whole worker process tree.
    """
    # A distinct >64 KiB record size (16_411 * 4 = 65_644 bytes) keeps the /dev/shm
    # check from colliding with unrelated processes' segments.
    sample_elems = 16_411
    assert sample_elems * 4 >= SHM_MIN_NBYTES
    src_store_dir = tmp_path / "src_store"
    write_arrow_store(
        src_store_dir,
        [
            {
                "x": np.full((sample_elems,), float(i), dtype=np.float32),
                "label": np.int32(i),
            }
            for i in range(32)
        ],
        schema=CACHE_SCHEMA,
        fingerprint="fp_sub_src",
    )
    sub_cache_dir = tmp_path / "sub_quota_cache"
    code = (
        "import os\n"
        "from pathlib import Path\n"
        "from xylax.core._storage import CACHE_SCHEMA, ArrowRecordStore\n"
        "from xylax.core.cache import CacheError, CachePolicy, materialize_host_cache\n"
        "from xylax.core.protocols import ArraySpec, BatchSchema\n"
        "from xylax.core.specs import HostStage, LoaderOptions, PipelinePlan, TopologySpec\n"
        "def psm_of_record_size():\n"
        "    names = set()\n"
        "    for name in os.listdir('/dev/shm') if os.path.isdir('/dev/shm') else ():\n"
        "        try:\n"
        f"            if name.startswith('psm_') and os.stat('/dev/shm/' + name).st_size == {sample_elems * 4}:\n"
        "                names.add(name)\n"
        "        except FileNotFoundError:\n"
        "            pass\n"
        "    return names\n"
        "class _Dev:\n"
        "    is_stochastic = False\n"
        "    def __call__(self, b, k=None):\n"
        "        return b\n"
        "schema = BatchSchema({\n"
        f"    'x': ArraySpec((2, {sample_elems}), 'float32'),\n"
        "    'label': ArraySpec((2,), 'int32'),\n"
        "})\n"
        "plan = PipelinePlan(host=HostStage(), device=_Dev(), host_schema=schema, device_schema=schema)\n"
        f"policy = CachePolicy(Path({os.fspath(sub_cache_dir)!r}), cutpoint='host_preprocessed', max_bytes=1, max_examples=32)\n"
        "opts = LoaderOptions(global_batch_size=2, mode='eval', num_workers=2, per_worker_buffer_size=2, intra_op_threads=1)\n"
        "before = psm_of_record_size()\n"
        f"with ArrowRecordStore.open({os.fspath(src_store_dir)!r}, expected_schema=CACHE_SCHEMA, mmap=True) as src:\n"
        "    try:\n"
        "        materialize_host_cache(src, plan, policy, resolved_cutpoint='host_preprocessed', fingerprint='fp_sub_quota', loader_options=opts, topology=TopologySpec())\n"
        "    except CacheError as exc:\n"
        "        assert exc.code == 'quota_exceeded', exc.code\n"
        "    else:\n"
        "        raise AssertionError('quota_exceeded was not raised')\n"
        "leaked = psm_of_record_size() - before\n"
        "assert not leaked, f'Leaked /dev/shm segments after quota abort: {leaked}'\n"
        "print('QUOTA_SHM_CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "QUOTA_SHM_CLEAN" in proc.stdout, (
        f"rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert "resource_tracker" not in proc.stderr, (
        f"resource_tracker reported leaked SHM:\n{proc.stderr}"
    )


def test_num_workers_zero_vs_four_order_and_pcg64_rng_parity() -> None:
    """num_workers=0 and num_workers=4 yield bit-identical order and host PCG64 augmentations."""
    source = _InMemorySource(18, value_shape=(8,), dtype="float32")
    plan = _make_plan(
        4,
        value_shape=(8,),
        dtype="float32",
        augment=(_StochasticNoiseTransform(),),
    )
    topology = TopologySpec()

    opts_w0 = LoaderOptions(
        global_batch_size=4,
        mode="train",
        seed=12345,
        view=2,
        num_workers=0,
        drop_remainder=False,
    )
    opts_w4 = opts_w0.replace(
        num_workers=4, per_worker_buffer_size=1, intra_op_threads=1
    )

    with build_host_iterator(
        source, plan, loader_options=opts_w0, topology=topology, epoch=3
    ) as it0:
        batches_w0 = list(it0)

    with build_host_iterator(
        source, plan, loader_options=opts_w4, topology=topology, epoch=3
    ) as it4:
        batches_w4 = list(it4)

    assert len(batches_w0) == len(batches_w4) == 5
    for b_idx, (b0, b4) in enumerate(zip(batches_w0, batches_w4, strict=True)):
        assert int(b0["batch_index"]) == int(b4["batch_index"]) == b_idx
        assert int(b0["epoch"]) == int(b4["epoch"]) == 3
        assert int(b0["view"]) == int(b4["view"]) == 2
        assert b0["epoch"].shape == () and b0["epoch"].dtype == np.int32
        assert b0["view"].shape == () and b0["view"].dtype == np.int32
        assert b0["batch_index"].shape == () and b0["batch_index"].dtype == np.int64
        np.testing.assert_array_equal(
            b0["global_record_index"], b4["global_record_index"]
        )
        np.testing.assert_array_equal(b0["padding_mask"], b4["padding_mask"])
        np.testing.assert_array_equal(b0["x"], b4["x"])
        np.testing.assert_array_equal(b0["label"], b4["label"])

    # Verify exact PCG64 RNG formula on first valid sample and start_batch O(1) seek parity!
    first_rec_idx = int(batches_w0[0]["global_record_index"][0])
    expected_noise = make_host_rng(
        run_seed=12345,
        epoch=3,
        view=2,
        global_record_index=first_rec_idx,
        repetition_index=0,
        op_index=0,
    ).integers(0, 1000, size=(8,), dtype=np.int32)
    expected_x = np.full(
        (8,), first_rec_idx + 1, dtype=np.float32
    ) + expected_noise.astype(np.float32)
    np.testing.assert_array_equal(batches_w0[0]["x"][0], expected_x)

    # Mid-epoch resume via start_batch=2 must match batches_w0[2:] identically.
    with build_host_iterator(
        source, plan, loader_options=opts_w0, topology=topology, epoch=3, start_batch=2
    ) as it_resume:
        resumed = list(it_resume)
    assert len(resumed) == 3
    for b_full, b_res in zip(batches_w0[2:], resumed, strict=True):
        assert int(b_full["batch_index"]) == int(b_res["batch_index"])
        np.testing.assert_array_equal(b_full["x"], b_res["x"])
        np.testing.assert_array_equal(
            b_full["global_record_index"], b_res["global_record_index"]
        )


def test_sharding_repeated_augmentation_edge_cardinalities_and_sentinel() -> None:
    """Verify R=1 invariance, R=3 transposed placement, N=0/N=1, and sentinel -1 padding."""
    # N=0 => empty iterator
    plan_empty = _make_plan(4, include_supervision_valid=True)
    with build_host_iterator(
        _InMemorySource(0, include_supervision_valid=True),
        plan_empty,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
        topology=TopologySpec(),
    ) as it_empty:
        assert list(it_empty) == []

    # N=1 with drop_remainder=False => 1 batch: slot 0 valid, slots 1..3 sentinel -1
    plan_one = _make_plan(4, include_supervision_valid=True)
    with build_host_iterator(
        _InMemorySource(1, include_supervision_valid=True),
        plan_one,
        loader_options=LoaderOptions(
            global_batch_size=4,
            mode="train",
            seed=7,
            num_workers=0,
            drop_remainder=False,
        ),
        topology=TopologySpec(),
    ) as it_one:
        batches_one = list(it_one)
    assert len(batches_one) == 1
    b_one = batches_one[0]
    np.testing.assert_array_equal(b_one["global_record_index"], [0, -1, -1, -1])
    np.testing.assert_array_equal(b_one["padding_mask"], [True, False, False, False])
    np.testing.assert_array_equal(
        b_one["supervision_valid"], [True, False, False, False]
    )
    np.testing.assert_array_equal(b_one["x"][1:], 0.0)

    # Multi-host R=1: 2 hosts x 2 local shards (D=4, G=8) concatenating hosts == D=1 exact order
    source = _InMemorySource(13)
    plan_r1 = _make_plan(8)
    opts_r1 = LoaderOptions(
        global_batch_size=8, mode="train", seed=99, num_workers=0, drop_remainder=False
    )
    with build_host_iterator(
        source, plan_r1, loader_options=opts_r1, topology=TopologySpec()
    ) as it_single:
        single_batches = list(it_single)

    host_batches = []
    for p_idx in range(2):
        topo = TopologySpec(process_index=p_idx, process_count=2, local_device_count=2)
        plan_h = _make_plan(4)
        with build_host_iterator(
            source, plan_h, loader_options=opts_r1, topology=topo
        ) as it_h:
            host_batches.append(list(it_h))

    assert len(host_batches[0]) == len(host_batches[1]) == len(single_batches) == 2
    for b_s, b_h0, b_h1 in zip(
        single_batches, host_batches[0], host_batches[1], strict=True
    ):
        combined_idx = np.concatenate(
            [b_h0["global_record_index"], b_h1["global_record_index"]]
        )
        np.testing.assert_array_equal(b_s["global_record_index"], combined_idx)

    # Tail batch with source numeric metadata NOT listed in plan.host_schema (numeric_only):
    # sentinel -1 rows must mirror source numeric metadata + row_id/view_id cleanly.
    plan_no_meta_schema = _make_plan(4, include_metadata=False)
    with build_host_iterator(
        _InMemorySource(5),
        plan_no_meta_schema,
        loader_options=LoaderOptions(
            global_batch_size=4,
            mode="eval",
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
    ) as it_tail_meta:
        tail_batches = list(it_tail_meta)
    assert len(tail_batches) == 2
    np.testing.assert_array_equal(
        tail_batches[1]["padding_mask"], [True, False, False, False]
    )
    assert "metadata" in tail_batches[1]
    assert set(tail_batches[1]["metadata"]) == {"rank", "row_id", "view_id"}
    np.testing.assert_array_equal(tail_batches[1]["metadata"]["rank"], [40, 0, 0, 0])
    np.testing.assert_array_equal(tail_batches[1]["metadata"]["row_id"][1:], [0, 0, 0])

    # R=3 Repeated Augmentation across D=4 shards (G=8, B_local=2):
    # consecutive repeats 0, 1, 2 of the same record land on distinct shards d=0, 1, 2!
    plan_r3 = _make_plan(8, num_repeats=3)
    topo_d4 = TopologySpec(process_index=0, process_count=1, local_device_count=4)
    opts_r3 = LoaderOptions(
        global_batch_size=8, mode="train", seed=11, num_workers=0, drop_remainder=True
    )
    # Repeated Augmentation keeps the N-slot epoch, so the count ignores R.
    assert compute_epoch_cardinality(13, global_batch_size=8, drop_remainder=True) == 1
    with pytest.raises(TypeError, match="num_repeats"):
        compute_epoch_cardinality(
            13,
            global_batch_size=8,
            drop_remainder=True,
            num_repeats=3,  # type: ignore[call-arg]
        )
    with build_host_iterator(
        source, plan_r3, loader_options=opts_r3, topology=topo_d4
    ) as it_r3:
        r3_batches = list(it_r3)
    assert len(r3_batches) == 1
    g_idx = r3_batches[0]["global_record_index"].reshape(4, 2)  # [D=4, B_local=2]
    r_idx = r3_batches[0]["repetition_index"].reshape(4, 2)
    # Virtual slots u=0,1,2 land at (d=0,i=0), (d=1,i=0), (d=2,i=0) => same record, reps 0,1,2!
    assert g_idx[0, 0] == g_idx[1, 0] == g_idx[2, 0]
    assert [int(r_idx[0, 0]), int(r_idx[1, 0]), int(r_idx[2, 0])] == [0, 1, 2]


def test_arrow_record_store_opens_lazily_in_workers_with_explicit_thread_clamp(
    tmp_path: Path,
) -> None:
    """ArrowRecordStore opens lazily inside workers clamped to explicit intra_op_threads."""
    store_dir = tmp_path / "arrow_store"
    samples = [
        {
            "x": np.full((8,), float(i), dtype=np.float32),
            "label": np.int32(i % 5),
            "metadata": {
                "example_id": f"arrow_{i:03d}",
                "split": "train",
                "rank": i * 3,
            },
        }
        for i in range(12)
    ]
    write_arrow_store(
        store_dir, samples, schema=CACHE_SCHEMA, fingerprint="fp_engine_mmap"
    )
    with ArrowRecordStore.open(store_dir, mmap=True, verify_sha256=True) as store:
        # Touch row 0 in main process so parent has live open mmap handles before spawning workers!
        assert store[0]["label"] == np.int32(0)
        assert store._records_source is not None

        plan = _make_plan(
            4,
            value_shape=(8,),
            dtype="float32",
            preprocess=(_WorkerProbeTransform(),),
            extra_fields=_PROBE_FIELDS,
        )
        opts = LoaderOptions(
            global_batch_size=4,
            mode="eval",
            num_workers=2,
            per_worker_buffer_size=1,
            intra_op_threads=1,
            metadata_mode="full",
        )
        with build_host_iterator(
            store, plan, loader_options=opts, topology=TopologySpec()
        ) as it:
            batches = list(it)

    assert len(batches) == 3
    all_ids = [eid for batch in batches for eid in batch["metadata"]["example_id"]]
    assert all_ids == [f"arrow_{i:03d}" for i in range(12)]
    for b_idx, batch in enumerate(batches):
        _assert_isolated_worker_batch(batch, 1)
        for local_i in range(4):
            idx = b_idx * 4 + local_i
            np.testing.assert_array_equal(
                batch["x"][local_i], np.full((8,), float(idx), dtype=np.float32)
            )


def test_sidecar_buffered_flush_exception_non_flush_and_multihost_rejection(
    tmp_path: Path,
) -> None:
    """Verify buffered main-process sidecar flush, exception non-flush, and process_count>1 error."""
    from xylax.core.metadata import MetadataSidecar, stable_int64_hash

    source = _InMemorySource(6)
    plan = _make_plan(
        4,
        view_descriptors=({"corruption": "gaussian_noise", "severity": 2},),
    )
    opts = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=0,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )

    # 1. Buffered flush on normal exhaustion (NOT written mid-iteration!)
    sidecar_ok_path = tmp_path / "sidecar_ok.jsonl"
    sidecar_ok = MetadataSidecar(path=sidecar_ok_path, policy="create")
    with build_host_iterator(
        source,
        plan,
        loader_options=opts,
        topology=TopologySpec(),
        sidecar=sidecar_ok,
        return_host_tracking=True,
    ) as it:
        first_batch, tracking = next(it)
        g_idx, v_ids, pad = tracking
        assert g_idx.dtype == np.int64 and g_idx.shape == (4,)
        assert v_ids.dtype == np.int64 and v_ids.shape == (4,)
        assert pad.dtype == np.bool_ and pad.shape == (4,)
        assert not sidecar_ok_path.exists()  # Buffered in RAM during iteration!
        assert len(sidecar_ok.records) == 4
        # Exhaust remaining batch (2 real + 2 padded)
        second_batch, _ = next(it)
        np.testing.assert_array_equal(
            second_batch["padding_mask"], [True, True, False, False]
        )
        np.testing.assert_array_equal(second_batch["metadata"]["row_id"][2:], [0, 0])
        np.testing.assert_array_equal(second_batch["metadata"]["view_id"][2:], [0, 0])

    assert sidecar_ok_path.is_file()
    reloaded = MetadataSidecar.read_jsonl(os.fspath(sidecar_ok_path))
    assert len(reloaded.records) == 6
    assert stable_int64_hash("rec_0000") in reloaded.records
    assert len(reloaded.view_records) == 6
    assert reloaded.records[stable_int64_hash("rec_0005")]["example_id"] == "rec_0005"

    # 2. Exception exit from `with` block skips disk flush!
    sidecar_err_path = tmp_path / "sidecar_err.jsonl"
    sidecar_err = MetadataSidecar(path=sidecar_err_path, policy="create")
    with pytest.raises(RuntimeError, match="abort mid-epoch"):
        with build_host_iterator(
            source,
            plan,
            loader_options=opts,
            topology=TopologySpec(),
            sidecar=sidecar_err,
        ) as it_err:
            next(it_err)
            assert len(sidecar_err.records) == 4
            raise RuntimeError("abort mid-epoch")
    assert not sidecar_err_path.exists()

    # 3. Mutable sidecar rejected when topology.process_count > 1; immutable accepted!
    topo_mh = TopologySpec(process_index=0, process_count=2, local_device_count=1)
    mutable_sc = MetadataSidecar(path=tmp_path / "mh.jsonl", policy="create")
    with pytest.raises(ValueError, match="process_count > 1"):
        build_host_iterator(
            source, plan, loader_options=opts, topology=topo_mh, sidecar=mutable_sc
        )

    # Immutable sidecar with metadata_mode != numeric_only rejected
    imm_sc = MetadataSidecar.from_metadata(
        source.get_record_metadata(i) for i in range(len(source))
    )
    with pytest.raises(ValueError, match="numeric_only"):
        build_host_iterator(
            source,
            plan,
            loader_options=opts,
            topology=TopologySpec(),
            metadata_mode="full",
            sidecar=imm_sc,
        )


def test_concat_indexed_canonical_trace_and_error_attribution() -> None:
    """Verify ConcatRecordSource, IndexedRecordSource, iter_canonical_records, trace_span, errors."""
    s0 = _InMemorySource(4, prefix="a")
    s1 = _InMemorySource(3, prefix="b")
    concat = ConcatRecordSource([s0, s1], split_names=["train", "val"])
    assert isinstance(concat, RecordSource)
    assert len(concat) == 7
    assert concat.get_record_metadata(0)["example_id"] == "a_0000"
    assert concat.get_record_metadata(4)["example_id"] == "b_0000"
    assert concat.split_for_index(4) == "val"

    indexed = IndexedRecordSource(
        concat, np.array([1, 4, 6], dtype=np.int64), pre_filter_digest="pf_123"
    )
    assert isinstance(indexed, RecordSource)
    assert len(indexed) == 3
    assert indexed.get_record_metadata(1)["example_id"] == "b_0000"
    assert indexed.source_digest() != concat.source_digest()

    # iter_canonical_records parity between num_workers=0 and num_workers=2
    recs_w0 = list(
        iter_canonical_records(
            indexed, (_StochasticNoiseTransform(),), num_workers=0, run_seed=55
        )
    )
    recs_w2 = list(
        iter_canonical_records(
            indexed,
            (_StochasticNoiseTransform(),),
            num_workers=2,
            per_worker_buffer_size=1,
            intra_op_threads=1,
            run_seed=55,
        )
    )
    assert len(recs_w0) == len(recs_w2) == 3
    for r0, r2 in zip(recs_w0, recs_w2, strict=True):
        np.testing.assert_array_equal(r0["x"], r2["x"])
        assert r0["metadata"] == r2["metadata"]

    # trace_span hook + metadata_mode="none"
    spans: list[str] = []

    @contextmanager
    def _record_span(name: str):
        spans.append(name)
        yield

    plan_none = _make_plan(2, include_metadata=False)
    opts_none = LoaderOptions(
        global_batch_size=2,
        mode="eval",
        num_workers=0,
        drop_remainder=False,
        metadata_mode="none",
    )
    with build_host_iterator(
        indexed,
        plan_none,
        loader_options=opts_none,
        topology=TopologySpec(),
        trace_span=_record_span,
    ) as it_none:
        none_batches = list(it_none)
    assert len(none_batches) == 2
    assert all("metadata" not in b for b in none_batches)
    assert spans == ["xylax.host.next", "xylax.host.next", "xylax.host.next"]

    # Structured HostWorkerError attribution across spawned worker
    bad_source = ConcatRecordSource(
        [
            _InMemorySource(4, prefix="ok"),
            _InMemorySource(4, prefix="bad", fail_index=1),
        ],
        split_names=["train", "val"],
    )
    plan_err = _make_plan(4)
    opts_err = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=2,
        per_worker_buffer_size=1,
        intra_op_threads=1,
    )
    with pytest.raises(HostWorkerError) as exc_info:
        with build_host_iterator(
            bad_source,
            plan_err,
            loader_options=opts_err,
            topology=TopologySpec(),
            source_name="unit_src",
        ) as it_bad:
            list(it_bad)
    err = exc_info.value
    assert err.source == "unit_src"
    assert err.split == "val"
    assert err.stage == "source_getitem"
    assert err.worker_pid != os.getpid()

    # Transform failure attribution
    plan_tf_err = _make_plan(4, augment=(_FailingTransform(fail_label=2),))
    with pytest.raises(HostWorkerError) as tf_exc:
        with build_host_iterator(
            _InMemorySource(4, prefix="tf"),
            plan_tf_err,
            loader_options=LoaderOptions(
                global_batch_size=4, mode="eval", num_workers=0
            ),
            topology=TopologySpec(),
            source_name="tf_src",
            split_name="eval_split",
        ) as it_tf:
            list(it_tf)
    assert tf_exc.value.source == "tf_src"
    assert tf_exc.value.split == "eval_split"
    assert tf_exc.value.record_id == "tf_0002"
    assert tf_exc.value.worker_pid == os.getpid()
    assert "host_augment[0]:_FailingTransform" == tf_exc.value.stage
    # Attribution is JSON-serializable
    json.dumps(tf_exc.value.attribution)


@pytest.mark.parametrize("index_map", [None, (0, 5)])
def test_host_worker_error_names_failing_record_split_on_multi_split_load(
    index_map: tuple[int, ...] | None,
) -> None:
    concat = ConcatRecordSource(
        [
            _InMemorySource(4, prefix="ok"),
            _InMemorySource(4, prefix="bad", fail_index=1),
        ],
        split_names=("train", "val"),
    )
    source: RecordSource = concat
    if index_map is not None:
        source = IndexedRecordSource(
            concat, np.array(index_map, dtype=np.int64), pre_filter_digest="pf"
        )
    with pytest.raises(HostWorkerError) as exc_info:
        with build_host_iterator(
            source,
            _make_plan(2),
            loader_options=LoaderOptions(
                global_batch_size=2, mode="eval", num_workers=0
            ),
            topology=TopologySpec(),
            split_name="train,val",
        ) as it:
            list(it)
    assert exc_info.value.split == "val"
    assert exc_info.value.attribution["split"] == "val"


class _InflateToLargeArrayTransform:
    """Host transform inflating a tiny input into a >=64 KiB array."""

    is_stochastic: bool = False

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None
    ) -> dict[str, Any]:
        del rng
        out = dict(sample)
        out["x"] = np.zeros((64, 64, 4), dtype=np.float32)  # 64 KiB
        return out


def test_iter_canonical_records_and_host_cache_enforce_dev_shm_preflight(
    tmp_path: Path,
) -> None:
    """iter_canonical_records and materialize_host_cache fail fast on low /dev/shm before spawning."""
    large_source = _InMemorySource(4, value_shape=(64, 64, 4), dtype="float32")
    tiny_source = _InMemorySource(4, value_shape=(4,), dtype="float32")
    tiny_stat = SimpleNamespace(f_bavail=1, f_frsize=4096)  # 4 KiB available

    with pytest.raises(ValueError, match="estimated_shm_record_bytes"):
        iter_canonical_records(large_source, (), estimated_shm_record_bytes=-1)
    with pytest.raises(ValueError, match="estimated_shm_record_bytes"):
        iter_canonical_records(
            large_source,
            (),
            estimated_shm_record_bytes=True,  # type: ignore[arg-type]
        )

    with (
        patch("xylax.core.engine.sys.platform", "linux"),
        patch("xylax.core.engine.os.path.exists", return_value=True),
        patch("xylax.core.engine.os.statvfs", return_value=tiny_stat),
    ):
        # 1. Auto-estimated from sample 0 raw large leaf (fails before spawning workers).
        with pytest.raises(RuntimeError, match=r"/dev/shm.*--shm-size"):
            iter_canonical_records(
                large_source, (), num_workers=2, per_worker_buffer_size=2
            )

        # 2. Auto-estimated from post-transform sample 0 when transform expands a small input.
        with pytest.raises(RuntimeError, match=r"/dev/shm.*--shm-size"):
            iter_canonical_records(
                tiny_source,
                (_InflateToLargeArrayTransform(),),
                num_workers=2,
                per_worker_buffer_size=2,
            )

        # 3. Explicit estimated_shm_record_bytes hint avoids reading sample 0 before failing.
        unreadable_src = _InMemorySource(4, value_shape=(4,), fail_index=0)
        with pytest.raises(RuntimeError, match=r"/dev/shm.*--shm-size"):
            iter_canonical_records(
                unreadable_src,
                (),
                num_workers=2,
                per_worker_buffer_size=2,
                estimated_shm_record_bytes=SHM_MIN_NBYTES,
            )

        # 4. Enforced through materialize_host_cache for both host_ready and host_preprocessed,
        #    leaving no uncommitted target or staging files behind.
        plan = _make_plan(2, value_shape=(64, 64, 4), dtype="float32")
        opts = LoaderOptions(
            global_batch_size=2,
            mode="eval",
            num_workers=2,
            per_worker_buffer_size=2,
            intra_op_threads=1,
        )
        for cutpoint in ("host_ready", "host_preprocessed"):
            cache_dir = tmp_path / f"low_shm_{cutpoint}"
            policy = CachePolicy(
                cache_dir,
                cutpoint=cutpoint,
                max_bytes=16 * 1024 * 1024,
                max_examples=16,
            )
            with pytest.raises(RuntimeError, match=r"/dev/shm.*--shm-size"):
                materialize_host_cache(
                    large_source,
                    plan,
                    policy,
                    resolved_cutpoint=cutpoint,
                    fingerprint=f"fp_low_shm_{cutpoint}",
                    loader_options=opts,
                    topology=TopologySpec(),
                )
            assert not cache_dir.exists()
            assert not list(tmp_path.glob(f".{cache_dir.name}.tmp.*"))


def test_numeric_only_and_empty_view_descriptors_align_with_sidecar() -> None:
    """build_host_iterator and MetadataSidecar compute identical view_id for numeric-only/empty views."""
    from xylax.core.metadata import MetadataSidecar, stable_int64_hash

    source = _InMemorySource(4)
    opts = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=0,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )
    topo = TopologySpec()

    # Numeric-only non-empty descriptor must yield identical non-zero view_id with or without sidecar.
    numeric_desc = {"severity": 3, "scale": 0.5}
    numeric_plan = _make_plan(4, view_descriptors=(numeric_desc,))
    expected_vid = MetadataSidecar.view_key(numeric_desc)
    assert expected_vid != 0

    with build_host_iterator(
        source, numeric_plan, loader_options=opts, topology=topo
    ) as it_no_sc:
        batch_no_sc = next(it_no_sc)

    sidecar = MetadataSidecar()
    with build_host_iterator(
        source, numeric_plan, loader_options=opts, topology=topo, sidecar=sidecar
    ) as it_sc:
        batch_sc = next(it_sc)

    np.testing.assert_array_equal(
        batch_no_sc["metadata"]["view_id"], np.full((4,), expected_vid, dtype=np.int64)
    )
    np.testing.assert_array_equal(
        batch_sc["metadata"]["view_id"], batch_no_sc["metadata"]["view_id"]
    )
    assert len(sidecar.view_records) == 4
    for i in range(4):
        rid = stable_int64_hash(f"rec_{i:04d}")
        assert sidecar.view_records[(rid, expected_vid)] == numeric_desc

    # Empty view descriptor must yield view_id == 0 and zero view_records with or without sidecar.
    empty_plan = _make_plan(4, view_descriptors=({},))
    with build_host_iterator(
        source, empty_plan, loader_options=opts, topology=topo
    ) as it_empty_no_sc:
        batch_empty_no_sc = next(it_empty_no_sc)
    empty_sidecar = MetadataSidecar()
    with build_host_iterator(
        source, empty_plan, loader_options=opts, topology=topo, sidecar=empty_sidecar
    ) as it_empty_sc:
        batch_empty_sc = next(it_empty_sc)

    np.testing.assert_array_equal(
        batch_empty_no_sc["metadata"]["view_id"], np.zeros((4,), dtype=np.int64)
    )
    np.testing.assert_array_equal(
        batch_empty_sc["metadata"]["view_id"], np.zeros((4,), dtype=np.int64)
    )
    assert empty_sidecar.view_records == {}


class _ViewIdMetadataSource(_InMemorySource):
    """Source whose records from ``view_id_from`` onward carry a reserved ``view_id`` key."""

    def __init__(self, n: int, *, view_id_from: int) -> None:
        super().__init__(n)
        self._view_id_from = view_id_from

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = super().__getitem__(index)
        if index >= self._view_id_from:
            sample["metadata"]["view_id"] = np.int64(7)
        return sample

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        metadata = dict(super().get_record_metadata(index))
        if index >= self._view_id_from:
            metadata["view_id"] = 7
        return metadata


@pytest.mark.parametrize(
    ("view_id_from", "num_workers", "with_sidecar"),
    [
        (0, 0, False),
        (0, 0, True),
        (3, 0, False),
        (3, 0, True),
    ],
)
def test_record_metadata_view_id_is_rejected(
    view_id_from: int, num_workers: int, with_sidecar: bool
) -> None:
    """view_id is derived from the plan only; a record-level view_id raises ValueError."""
    from xylax.core.metadata import MetadataSidecar

    opts = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=num_workers,
        per_worker_buffer_size=1,
        intra_op_threads=1,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )
    plan = _make_plan(4, view_descriptors=({"severity": 3},))
    sidecar = MetadataSidecar() if with_sidecar else None
    expected = "record 0" if view_id_from == 0 else r"record 'rec_000[3-7]'"
    with pytest.raises(ValueError, match=rf"'view_id' is reserved.*{expected}"):
        with build_host_iterator(
            _ViewIdMetadataSource(8, view_id_from=view_id_from),
            plan,
            loader_options=opts,
            topology=TopologySpec(),
            sidecar=sidecar,
        ) as it:
            list(it)


class _MetadataUnavailableSource(_InMemorySource):
    """Source whose record metadata lookup fails."""

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        raise RuntimeError("metadata unavailable")


def test_record_metadata_lookup_failure_propagates_from_build_host_iterator() -> None:
    """A failing metadata probe surfaces instead of yielding a metadata-free sentinel."""
    opts = LoaderOptions(
        global_batch_size=2,
        num_workers=0,
        metadata_mode="numeric_only",
    )
    with pytest.raises(RuntimeError, match="metadata unavailable"):
        build_host_iterator(
            _MetadataUnavailableSource(4),
            _make_plan(2),
            loader_options=opts,
            topology=TopologySpec(),
        )


class _ForeignFrameworkDataset:
    """Stands in for a third-party framework object that workers must never import."""


_ForeignFrameworkDataset.__module__ = "torch.utils.data"


class _HoldingSource(_InMemorySource):
    """In-memory source holding an arbitrary attribute and counting record reads."""

    def __init__(self, n: int, held: Any) -> None:
        super().__init__(n)
        self.held = held
        self.reads = 0

    def __getitem__(self, index: int) -> dict[str, Any]:
        self.reads += 1
        return super().__getitem__(index)

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        self.reads += 1
        return super().get_record_metadata(index)


class _LeakyImportSource(_InMemorySource):
    """Registers a banned module while reading a record, like a lazy framework import."""

    def __getitem__(self, index: int) -> dict[str, Any]:
        sys.modules.setdefault("tensorflow", ModuleType("tensorflow"))
        return super().__getitem__(index)


class _ProvenanceLeaf(_InMemorySource):
    def __init__(
        self,
        n: int,
        provenance: SourceProvenance,
        *,
        keys: frozenset[str] | None = None,
    ) -> None:
        super().__init__(n)
        self._provenance = provenance
        self._keys = keys
        self.released = 0

    def provenance(self) -> SourceProvenance:
        return self._provenance

    def source_digest(self) -> str | None:  # type: ignore[override]
        return self._provenance.digest

    def record_keys(self) -> frozenset[str] | None:
        return self._keys

    def release_handles(self) -> None:
        self.released += 1


def test_worker_preflight_rejects_banned_modules_and_unpicklable_sources() -> None:
    """Banned framework references fail with RuntimeError, closures with TypeError."""
    banned = _HoldingSource(4, _ForeignFrameworkDataset())
    with pytest.raises(RuntimeError, match="torch.utils.data"):
        preflight_worker_source(banned, 2)
    with pytest.raises(RuntimeError, match="torch.utils.data"):
        preflight_worker_source(ConcatRecordSource([_InMemorySource(2), banned]), 2)

    closure = _HoldingSource(4, lambda value: value)
    with pytest.raises(TypeError, match="cannot be pickled"):
        preflight_worker_source(closure, 2)

    preflight_worker_source(closure, 0)
    preflight_worker_source(_InMemorySource(4), 2)
    assert banned.reads == closure.reads == 0


def test_worker_preflight_warns_on_spawn_copies_counting_shared_buffers_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-band buffers are sized once per object and scaled by num_workers."""
    from loguru import logger

    import xylax.core.engine as engine

    payload = np.zeros(1 << 20, dtype=np.uint8)
    source = _HoldingSource(2, (payload, payload))
    monkeypatch.setattr(engine, "_WORKER_SPAWN_RAM_WARN_BYTES", 3 << 20)
    monkeypatch.setattr(engine, "_available_ram_bytes", lambda: None)
    messages: list[str] = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        preflight_worker_source(source, 2)
        assert messages == []
        preflight_worker_source(source, 4)
        assert len(messages) == 1 and "num_workers=4" in messages[0]

        monkeypatch.setattr(engine, "_available_ram_bytes", lambda: 4 << 20)
        preflight_worker_source(source, 2)
        assert len(messages) == 2
    finally:
        logger.remove(handler)


def test_build_host_iterator_preflights_worker_sources_before_reading_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker preflight runs before any main-process read and can be skipped."""
    import xylax.core.engine as engine

    opts = LoaderOptions(global_batch_size=2, num_workers=2, mode="eval")
    banned = _HoldingSource(4, _ForeignFrameworkDataset())
    with pytest.raises(RuntimeError, match="torch.utils.data"):
        build_host_iterator(
            banned, _make_plan(2), loader_options=opts, topology=TopologySpec()
        )
    assert banned.reads == 0

    calls: list[int] = []

    def _fake_preflight_source(source: Any, num_workers: int) -> int:
        del source
        calls.append(num_workers)
        return 0

    monkeypatch.setattr(
        engine,
        "preflight_worker_source",
        _fake_preflight_source,
    )
    for skip in (False, True):
        build_host_iterator(
            _InMemorySource(4),
            _make_plan(2),
            loader_options=opts,
            topology=TopologySpec(),
            skip_worker_preflight=skip,
        ).close()
    assert calls == [2]


class _HoldingHostTransform:
    """Picklable-unless-payload-fails HostTransform for transform preflight tests."""

    is_stochastic: bool = False

    def __init__(self, held: Any) -> None:
        self.held = held

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None
    ) -> dict[str, Any]:
        del rng
        return sample


def test_preflight_worker_transforms_attribution_ram_and_entry_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-transform preflight attributes failures by op class and suppresses duplicate warnings."""
    from loguru import logger

    import xylax.core.engine as engine

    banned_op = _HoldingHostTransform(_ForeignFrameworkDataset())
    closure_op = _HoldingHostTransform(lambda x: x)
    clean_op = _HoldingHostTransform(123)

    assert preflight_worker_transforms((closure_op,), 0) == 0
    assert preflight_worker_transforms((clean_op,), 2) > 0

    with pytest.raises(
        RuntimeError, match=r"HostTransform _HoldingHostTransform.*torch\.utils\.data"
    ):
        preflight_worker_transforms((clean_op, banned_op), 2)

    with pytest.raises(
        TypeError, match=r"HostTransform _HoldingHostTransform cannot be pickled"
    ):
        preflight_worker_transforms((clean_op, closure_op), 2)

    # Duplicate-warning suppression when source_bytes alone already exceeded threshold.
    monkeypatch.setattr(engine, "_WORKER_SPAWN_RAM_WARN_BYTES", 2 << 20)
    monkeypatch.setattr(engine, "_available_ram_bytes", lambda: None)
    small_payload_op = _HoldingHostTransform(np.zeros(400_000, dtype=np.uint8))
    large_payload_op = _HoldingHostTransform(np.zeros(1_500_000, dtype=np.uint8))

    messages: list[str] = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        # Source alone already > 2 MiB (2 * 1.5 MiB = 3 MiB), transforms alone <= 2 MiB -> no duplicate warn.
        preflight_worker_transforms((small_payload_op,), 2, source_bytes=1_500_000)
        assert messages == []

        # Source alone <= 2 MiB (2 * 0.9 MiB = 1.8 MiB), combined > 2 MiB -> warn once.
        preflight_worker_transforms((small_payload_op,), 2, source_bytes=900_000)
        assert len(messages) == 1

        # Transforms alone > 2 MiB (2 * 1.5 MiB = 3 MiB) -> always warn even if source already warned.
        preflight_worker_transforms((large_payload_op,), 2, source_bytes=1_500_000)
        assert len(messages) == 2
    finally:
        logger.remove(handler)

    # Both build_host_iterator and iter_canonical_records run transform preflight before reading.
    src = _HoldingSource(4, None)
    with pytest.raises(TypeError, match="_HoldingHostTransform"):
        build_host_iterator(
            src,
            _make_plan(2, preprocess=(closure_op,)),
            loader_options=LoaderOptions(
                global_batch_size=2, num_workers=2, mode="eval"
            ),
            topology=TopologySpec(),
        )
    assert src.reads == 0

    with pytest.raises(RuntimeError, match="_HoldingHostTransform"):
        iter_canonical_records(src, (banned_op,), num_workers=2)
    assert src.reads == 0


@pytest.mark.parametrize("module_name", ["torch", "tensorflow", "torchcodec"])
def test_assert_worker_isolation_rejects_framework_modules(
    module_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, module_name, ModuleType(module_name))
    with pytest.raises(RuntimeError, match=module_name):
        assert_worker_isolation()


def test_worker_record_reads_fail_closed_when_a_banned_module_appears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A banned import during a worker read aborts outside HostWorkerError wrapping."""
    import xylax.core.engine as engine

    monkeypatch.setattr(engine, "_IN_GRAIN_WORKER", True)
    assert "tensorflow" not in sys.modules
    try:
        with pytest.raises(RuntimeError, match="tensorflow") as err:
            next(iter_canonical_records(_LeakyImportSource(2), ()))
        assert not isinstance(err.value, HostWorkerError)
    finally:
        sys.modules.pop("tensorflow", None)


def test_worker_record_reads_fail_closed_on_non_cpu_jax_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-record worker checks also catch a GPU backend initialized by a read."""
    import types

    import xylax.core.engine as engine

    monkeypatch.setattr(engine, "_IN_GRAIN_WORKER", True)
    # Earlier tests may have imported banned packages in this process; check backends only.
    monkeypatch.setattr(engine, "_BANNED_WORKER_MODULES", ())
    monkeypatch.setitem(
        sys.modules,
        "jax._src.xla_bridge",
        types.SimpleNamespace(_backends={"cpu": object(), "gpu": object()}),
    )
    with pytest.raises(RuntimeError, match="Non-CPU JAX XLA backends") as err:
        next(iter_canonical_records(_InMemorySource(2), ()))
    assert not isinstance(err.value, HostWorkerError)


def test_combinator_provenance_traversal_description_and_handle_release() -> None:
    """Combinators compose provenance monotonically and expose one canonical graph."""
    verified = _InMemorySource(2, prefix="a")
    other = _InMemorySource(3, prefix="b")
    fingerprinted = _ProvenanceLeaf(
        2, SourceProvenance("user_fingerprint", "fp"), keys=frozenset({"x"})
    )
    unverified = _ProvenanceLeaf(
        3, SourceProvenance("unverified", None), keys=frozenset({"x"})
    )

    concat = ConcatRecordSource([verified, other], split_names=["s1", "s2"])
    expected_digest = canonical_config_sha256(
        {
            "kind": "concat",
            "sources": [
                {"digest": verified.source_digest(), "length": 2, "split": "s1"},
                {"digest": other.source_digest(), "length": 3, "split": "s2"},
            ],
        }
    )
    assert get_source_provenance(concat) == SourceProvenance(
        "verified", expected_digest
    )
    assert get_source_provenance(ConcatRecordSource([])) == SourceProvenance(
        "verified", canonical_config_sha256({"kind": "concat", "sources": []})
    )

    mixed = ConcatRecordSource([verified, fingerprinted])
    assert get_source_provenance(mixed).mode == "user_fingerprint"
    assert isinstance(mixed.source_digest(), str)
    worst = ConcatRecordSource([mixed, unverified])
    assert get_source_provenance(worst) == SourceProvenance("unverified", None)
    assert worst.source_digest() is None

    picked = IndexedRecordSource(fingerprinted, np.array([1]), pre_filter_digest="f")
    assert get_source_provenance(picked).mode == "user_fingerprint"
    assert IndexedRecordSource(
        unverified, np.array([0]), pre_filter_digest="f"
    ).provenance() == SourceProvenance("unverified", None)

    assert ConcatRecordSource([fingerprinted, unverified]).record_keys() == {"x"}
    assert ConcatRecordSource([fingerprinted, verified]).record_keys() is None
    assert picked.record_keys() == {"x"}

    indexed = IndexedRecordSource(worst, np.array([0, 4]), pre_filter_digest="f")
    root = ConcatRecordSource([indexed, fingerprinted])
    assert list(walk_record_sources(root)) == [
        root,
        indexed,
        worst,
        mixed,
        verified,
        fingerprinted,
        unverified,
    ]
    release_source_handles(root)
    assert (fingerprinted.released, unverified.released) == (1, 1)

    tree = describe_source_tree(indexed)
    assert tree["kind"] == "indexed" and tree["provenance"] == "unverified"
    assert [child["kind"] for child in tree["children"][0]["children"]] == [
        "concat",
        "_ProvenanceLeaf",
    ]
    assert tree["children"][0]["children"][0]["children"][0] == {
        "kind": "_InMemorySource",
        "num_examples": 2,
        "provenance": "verified",
    }


def test_source_provenance_rejects_inconsistent_digests() -> None:
    class _EmptyDigestSource(_InMemorySource):
        def source_digest(self) -> str:
            return ""

    with pytest.raises(ValueError, match="non-empty string or None"):
        get_source_provenance(_EmptyDigestSource(1))
    for mode, digest in (
        ("verified", None),
        ("user_fingerprint", ""),
        ("unverified", "abc"),
        ("trusted", "abc"),
    ):
        with pytest.raises(ValueError):
            SourceProvenance(mode, digest)  # type: ignore[arg-type]
