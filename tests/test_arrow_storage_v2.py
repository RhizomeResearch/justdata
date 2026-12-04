"""Tests for Arrow IPC v2 storage, admitted inventories, and auto-gated stage caches."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
from typing import Any, Literal

from filelock import FileLock
import numpy as np
import pytest

from justdata.core._storage import (
    CACHE_SCHEMA_V2,
    INVENTORY_SCHEMA_V2,
    ArrowRecordStore,
    ArrowRecordWriter,
    StorageError,
    write_arrow_store,
)
from justdata.core.cache import (
    CacheError,
    CachePolicy,
    compute_cache_fingerprint,
    describe_upstream_host_plan,
    inspect_cache,
    materialize_host_cache,
    open_cached_store,
    resolve_cache_cutpoint,
)
from justdata.core.filters import MetadataFilter, filter_by_metadata, groupby_metadata
from justdata.core.inventory import (
    AdmittedInventory,
    InventoryAsset,
    InventoryFilter,
    InventoryLoadError,
    InventoryRecord,
    InventorySource,
    admit_inventory,
    open_inventory,
)
from justdata.core.metadata import MetadataSidecar, stable_int64_hash
from justdata.core.protocols import ArraySpec, BatchSchema, RecordSource
from justdata.core.specs import HostStage, LoaderOptions, PipelinePlan, TopologySpec
from loader_harness import InMemoryRecordSource


def _spawn_read_record(pickled_source: bytes, index: int) -> tuple[int, str]:
    src = pickle.loads(pickled_source)
    sample = src[index]
    meta = src.get_record_metadata(index)
    return int(sample["x"]), str(meta["example_id"])


@dataclass(frozen=True)
class _ScaleOp:
    factor: int = 2
    is_stochastic: bool = False

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None
    ) -> dict[str, Any]:
        del rng
        return {**sample, "x": np.asarray(sample["x"] * self.factor, dtype=np.int32)}


@dataclass(frozen=True)
class _NoiseOp:
    scale: int = 10
    is_stochastic: bool = True

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None
    ) -> dict[str, Any]:
        assert rng is not None
        delta = np.int32(rng.integers(0, self.scale))
        return {**sample, "x": np.asarray(sample["x"] + delta, dtype=np.int32)}


@dataclass(frozen=True)
class _DummyDeviceOp:
    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False
    cutpoint: str | None = None

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        del key
        return batch


@dataclass(frozen=True)
class _DummyDeviceStage:
    ops: tuple[_DummyDeviceOp, ...] = ()

    @property
    def is_stochastic(self) -> bool:
        return any(op.is_stochastic for op in self.ops)

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        del key
        return batch


def _InMemorySource(
    values: list[int], *, digest: str | None = None
) -> InMemoryRecordSource:
    records = tuple(
        {
            "x": np.asarray(val, dtype=np.int32),
            "metadata": {
                "example_id": f"rec-{index}",
                "group": "A" if index % 2 == 0 else "B",
            },
        }
        for index, val in enumerate(values)
    )
    resolved_digest = (
        digest or hashlib.sha256(json.dumps(list(values)).encode("utf-8")).hexdigest()
    )
    return InMemoryRecordSource(
        records=records, name="storage-mem", digest=resolved_digest
    )


def _make_plan(
    *,
    preprocess: tuple[Any, ...] = (),
    augment: tuple[Any, ...] = (),
    device_ops: tuple[_DummyDeviceOp, ...] = (),
    supported_cutpoints: tuple[str, ...] = ("host_preprocessed", "host_ready"),
) -> PipelinePlan:
    schema = BatchSchema({"x": ArraySpec((None,), "int32")})
    return PipelinePlan(
        host=HostStage(preprocess=preprocess, augment=augment),
        device=_DummyDeviceStage(ops=device_ops),
        host_schema=schema,
        device_schema=schema,
        supported_cutpoints=supported_cutpoints,
    )


def _write_asset(root: Path, name: str, payload: bytes) -> InventoryAsset:
    path = root / name
    path.write_bytes(payload)
    return InventoryAsset(path=path, sha256=hashlib.sha256(payload).hexdigest())


def _build_source(
    root: Path, values: list[int], *, prefix: str = "row"
) -> InventorySource:
    records = []
    for idx, val in enumerate(values):
        asset = _write_asset(root, f"{prefix}-{idx}.bin", str(val).encode("utf-8"))
        records.append(
            InventoryRecord(
                record_id=f"{prefix}-{idx}",
                assets={"payload": asset},
                metadata={"ordinal": idx, "value": val},
            )
        )

    def reader(payloads: dict[str, bytes], metadata: dict[str, Any]) -> dict[str, Any]:
        return {
            "x": np.asarray(int(payloads["payload"].decode("utf-8")), dtype=np.int32),
            "metadata": {"ordinal": metadata["ordinal"]},
        }

    return InventorySource(splits={"test": records}, reader=reader)


# ---------------------------------------------------------------------------
# Arrow IPC v2 storage wire schema, endianness, multi-batch, and spawn pickling
# ---------------------------------------------------------------------------


def test_arrow_storage_v2_roundtrip_variable_shapes_nested_keys_and_endianness(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "store_v2"
    count = 260  # Exceeds DEFAULT_RECORD_BATCH_SIZE (256) -> 2 RecordBatches.
    samples = []
    for i in range(count):
        h = 2 + (i % 3)
        w = 3 + (i % 2)
        # Supply big-endian int32 to verify canonical little-endian serialization.
        be_arr = np.arange(h * w, dtype=">i4").reshape(h, w) + i
        samples.append(
            {
                "image": be_arr,
                "nested": {
                    "a.b": np.asarray([float(i), float(i) + 0.5], dtype=np.float32)
                },
                "metadata": {
                    "example_id": f"id-{i}",
                    "sensor": {"camera": f"cam-{i % 4}"},
                    "valid": bool(i % 2 == 0),
                    "score": float(i) * 0.25,
                },
            }
        )

    manifest = write_arrow_store(
        store_dir,
        samples,
        schema=CACHE_SCHEMA_V2,
        fingerprint="a" * 64,
    )
    assert manifest.count == count
    assert manifest.schema == CACHE_SCHEMA_V2
    assert (store_dir / "manifest.json").is_file()
    assert (store_dir / "metadata.arrow").is_file()
    assert (store_dir / "records.arrow").is_file()

    for mmap_mode in (True, False):
        with ArrowRecordStore.open(
            store_dir,
            expected_schema=CACHE_SCHEMA_V2,
            mmap=mmap_mode,
            verify_sha256=True,
        ) as store:
            assert len(store) == count
            for idx in (0, 1, 255, 256, count - 1):
                row = store[idx]
                np.testing.assert_array_equal(row["image"], samples[idx]["image"])
                assert row["image"].dtype == np.dtype("int32")
                np.testing.assert_array_equal(
                    row["nested"]["a.b"], samples[idx]["nested"]["a.b"]
                )
                assert row["metadata"] == samples[idx]["metadata"]
                assert store.get_record_metadata(idx) == samples[idx]["metadata"]


def test_arrow_storage_v2_empty_store(tmp_path: Path) -> None:
    store_dir = tmp_path / "empty_store"
    schema = BatchSchema(
        {
            "x": ArraySpec((), "int32"),
            "metadata": BatchSchema({"example_id": ArraySpec((), "string")}),
        }
    )
    manifest = write_arrow_store(
        store_dir, [], schema=CACHE_SCHEMA_V2, fingerprint="b" * 64, schema_spec=schema
    )
    assert manifest.count == 0
    with ArrowRecordStore.open(store_dir, verify_sha256=True) as store:
        assert len(store) == 0


# ---------------------------------------------------------------------------
# AdmittedInventory v2: multi-source ordering, selection, snapshot_exists, v1 rejection
# ---------------------------------------------------------------------------


def test_admit_inventory_multisource_order_selection_and_sidecar_metadata_only(
    tmp_path: Path,
) -> None:
    first = _build_source(tmp_path, [10, 20, 30], prefix="first")
    second = _build_source(tmp_path, [5, 25], prefix="second")
    first_split = InventorySource(
        splits={
            "a": first.splits["test"][:1],
            "b": first.splits["test"][1:],
        },
        reader=first.reader,
    )

    filters = [
        InventoryFilter("min_val", "1.0", predicate=lambda s: int(s["x"]) >= 10),
        InventoryFilter("max_val", "1.0", predicate=lambda s: int(s["x"]) <= 25),
    ]
    snap_dir = tmp_path / "inventory_v2"
    admitted = admit_inventory(
        {"first": first_split, "second": second},
        {"second": ["test"], "first": ["b", "a"]},
        inventory_id="multi-v2",
        snapshot_dir=snap_dir,
        output_signature={
            "x": ArraySpec((), "int32"),
            "metadata": {"ordinal": ArraySpec((), "int64")},
        },
        selection=filters,
    )
    assert isinstance(admitted, AdmittedInventory)
    assert isinstance(admitted, RecordSource)
    assert admitted.manifest["schema"] == INVENTORY_SCHEMA_V2
    # Order requested: second-0 (5, excl by min_val), second-1 (25, keep),
    #                  first-1 (20, keep), first-2 (30, excl by max_val), first-0 (10, keep)
    assert len(admitted) == 3
    assert [admitted.get_record_metadata(i)["example_id"] for i in range(3)] == [
        "second-1",
        "first-1",
        "first-0",
    ]
    assert [int(admitted[i]["x"]) for i in range(3)] == [25, 20, 10]
    assert admitted.report["selection"] == {
        "inventory_id": "multi-v2",
        "filters": [
            {"name": "min_val", "version": "1.0"},
            {"name": "max_val", "version": "1.0"},
        ],
    }
    assert admitted.report["excluded_counts"] == {"min_val": 1, "max_val": 1}
    assert admitted.report["excluded"] == [
        {
            "source": "second",
            "split": "test",
            "record_id": "second-0",
            "excluded_by": "min_val",
        },
        {
            "source": "first",
            "split": "b",
            "record_id": "first-2",
            "excluded_by": "max_val",
        },
    ]

    # Pre-publish snapshot_exists rejection
    with pytest.raises(InventoryLoadError) as exists_err:
        admit_inventory(
            {"second": second},
            {"second": ["test"]},
            inventory_id="dup",
            snapshot_dir=snap_dir,
            output_signature={
                "x": ArraySpec((), "int32"),
                "metadata": {"ordinal": ArraySpec((), "int64")},
            },
        )
    assert exists_err.value.issue["code"] == "snapshot_exists"

    # Spawn worker pickling + lazy open
    pickled = pickle.dumps(admitted)
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        x_val, rec_id = pool.apply(_spawn_read_record, (pickled, 1))
    assert (x_val, rec_id) == (20, "first-1")

    # MetadataSidecar.from_inventory reads metadata.arrow directly without records.arrow
    sidecar = MetadataSidecar.from_inventory(admitted)
    assert sidecar.immutable is True
    assert len(sidecar.records) == 3
    assert (
        sidecar.records[stable_int64_hash("first-1")]["source_record"]["split"] == "b"
    )

    # Reopen with verify_sha256=True detects bit-flip tampering in records.arrow & report.json
    reopened = open_inventory(snap_dir, verify_sha256=True)
    assert reopened.source_digest() == admitted.source_digest()
    reopened.close()
    admitted.close()

    rec_path = snap_dir / "records.arrow"
    raw = bytearray(rec_path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    rec_path.write_bytes(bytes(raw))
    with pytest.raises(InventoryLoadError) as corrupt_err:
        open_inventory(snap_dir, verify_sha256=True)
    assert corrupt_err.value.issue["code"] == "snapshot_digest_mismatch"


def test_open_inventory_rejects_v1_snapshot_with_unsupported_v1_format(
    tmp_path: Path,
) -> None:
    v1_dir = tmp_path / "v1_inv"
    v1_dir.mkdir()
    (v1_dir / "records.tfrecord").write_bytes(b"legacy")
    (v1_dir / "manifest.json").write_text(
        json.dumps({"schema": "justdata.inventory.v1", "artifacts": {}}),
        encoding="utf-8",
    )
    with pytest.raises(InventoryLoadError) as err:
        open_inventory(v1_dir)
    assert err.value.issue["code"] == "unsupported_v1_format"


def test_admit_inventory_preflight_errors(tmp_path: Path) -> None:
    src = _build_source(tmp_path, [1])
    sig = {"x": ArraySpec((), "int32"), "metadata": {"ordinal": ArraySpec((), "int64")}}

    with pytest.raises(InventoryLoadError) as err:
        admit_inventory(
            {"a": src},
            {"missing": ["test"]},
            inventory_id="id",
            snapshot_dir=tmp_path / "s1",
            output_signature=sig,
        )
    assert err.value.issue["code"] == "missing_source"

    with pytest.raises(InventoryLoadError) as err:
        admit_inventory(
            {"a": src},
            {"a": ["nope"]},
            inventory_id="id",
            snapshot_dir=tmp_path / "s2",
            output_signature=sig,
        )
    assert err.value.issue["code"] == "missing_split"

    with pytest.raises(InventoryLoadError) as err:
        admit_inventory(
            {"a": src},
            {"a": []},
            inventory_id="id",
            snapshot_dir=tmp_path / "s3",
            output_signature=sig,
        )
    assert err.value.issue["code"] == "invalid_splits"


# ---------------------------------------------------------------------------
# Auto-gated 3-cutpoint CachePolicy v2, narrow keys, quotas, contention, v1
# ---------------------------------------------------------------------------


def test_resolve_cache_cutpoint_auto_gating_and_stochastic_upstream(
    tmp_path: Path,
) -> None:
    cache_path = tmp_path / "cache"
    base_policy = CachePolicy(cache_path, max_bytes=10_000_000, max_examples=100)

    # 1. Stochastic host_augment -> auto selects host_preprocessed
    stoch_host_plan = _make_plan(preprocess=(_ScaleOp(),), augment=(_NoiseOp(),))
    assert resolve_cache_cutpoint(stoch_host_plan, base_policy) == (
        "host_preprocessed",
        False,
    )

    # Explicit host_ready downstream of stochastic host_augment -> stochastic_upstream
    ready_policy = CachePolicy(
        cache_path, cutpoint="host_ready", max_bytes=10_000_000, max_examples=100
    )
    with pytest.raises(CacheError) as err:
        resolve_cache_cutpoint(stoch_host_plan, ready_policy)
    assert err.value.code == "stochastic_upstream"

    # With allow_stochastic_freeze=True -> permitted and marked froze_stochastic=True
    freeze_policy = CachePolicy(
        cache_path,
        cutpoint="host_ready",
        max_bytes=10_000_000,
        max_examples=100,
        allow_stochastic_freeze=True,
    )
    assert resolve_cache_cutpoint(stoch_host_plan, freeze_policy) == (
        "host_ready",
        True,
    )

    # 2. Deterministic vision plan (no device_frontend cutpoint) -> auto selects host_ready
    det_vision_plan = _make_plan(
        preprocess=(_ScaleOp(),),
        augment=(_ScaleOp(factor=3),),
        supported_cutpoints=("host_preprocessed", "host_ready"),
    )
    assert resolve_cache_cutpoint(det_vision_plan, base_policy) == ("host_ready", False)

    # 3. Deterministic acoustic plan without pre-STFT stochastic op -> auto selects device_frontend
    det_acoustic_plan = _make_plan(
        preprocess=(_ScaleOp(),),
        device_ops=(
            _DummyDeviceOp(is_stochastic=False, cutpoint="device_frontend"),
            _DummyDeviceOp(is_stochastic=True, cutpoint=None),  # downstream SpecAugment
        ),
        supported_cutpoints=("host_preprocessed", "host_ready", "device_frontend"),
    )
    assert resolve_cache_cutpoint(det_acoustic_plan, base_policy) == (
        "device_frontend",
        False,
    )

    # 4. Deterministic-host acoustic WITH pre-STFT WavMix -> auto falls back to host_ready
    wavmix_plan = _make_plan(
        preprocess=(_ScaleOp(),),
        device_ops=(
            _DummyDeviceOp(scope="per_batch", is_stochastic=True, cutpoint=None),
            _DummyDeviceOp(is_stochastic=False, cutpoint="device_frontend"),
        ),
        supported_cutpoints=("host_preprocessed", "host_ready", "device_frontend"),
    )
    assert resolve_cache_cutpoint(wavmix_plan, base_policy) == ("host_ready", False)
    fe_policy = CachePolicy(
        cache_path, cutpoint="device_frontend", max_bytes=10_000_000, max_examples=100
    )
    with pytest.raises(CacheError) as err:
        resolve_cache_cutpoint(wavmix_plan, fe_policy)
    assert err.value.code == "stochastic_upstream"


def test_cache_v2_materialize_narrow_keys_quotas_contention_and_v1_handling(
    tmp_path: Path,
) -> None:
    source = _InMemorySource([1, 2, 3, 4])
    plan = _make_plan(preprocess=(_ScaleOp(factor=3),))
    cache_dir = tmp_path / "host_cache"
    policy = CachePolicy(
        cache_dir, cutpoint="auto", max_bytes=1_000_000, max_examples=16
    )
    resolved_cp, froze = resolve_cache_cutpoint(plan, policy)
    assert (resolved_cp, froze) == ("host_ready", False)

    plan_json = describe_upstream_host_plan(plan, resolved_cp)
    fp1 = compute_cache_fingerprint(
        source_digest=source.source_digest(),
        pre_filter_digest=None,
        upstream_stage_plan_json=plan_json,
        upstream_backend_versions={"numpy": np.__version__},
        cutpoint=resolved_cp,
    )
    # Deterministic fingerprint is invariant to seed/view/batch/workers/topology
    fp_same = compute_cache_fingerprint(
        source_digest=source.source_digest(),
        pre_filter_digest=None,
        upstream_stage_plan_json=plan_json,
        upstream_backend_versions={"numpy": np.__version__},
        cutpoint=resolved_cp,
        froze_stochastic=False,
        run_seed=999,
        view=7,
    )
    assert fp1 == fp_same

    # Stochastic freeze binds (run_seed, 0, view)
    fp_freeze_a = compute_cache_fingerprint(
        source_digest=source.source_digest(),
        pre_filter_digest=None,
        upstream_stage_plan_json=plan_json,
        upstream_backend_versions={"numpy": np.__version__},
        cutpoint=resolved_cp,
        froze_stochastic=True,
        run_seed=1,
        view=0,
    )
    fp_freeze_b = compute_cache_fingerprint(
        source_digest=source.source_digest(),
        pre_filter_digest=None,
        upstream_stage_plan_json=plan_json,
        upstream_backend_versions={"numpy": np.__version__},
        cutpoint=resolved_cp,
        froze_stochastic=True,
        run_seed=2,
        view=0,
    )
    assert fp_freeze_a != fp_freeze_b

    opts = LoaderOptions(global_batch_size=2, num_workers=0, seed=0)
    topo = TopologySpec()
    assert inspect_cache(cache_dir) == {
        "state": "missing",
        "path": os.fspath(cache_dir),
    }

    store = materialize_host_cache(
        source,
        plan,
        policy,
        resolved_cutpoint=resolved_cp,
        fingerprint=fp1,
        loader_options=opts,
        topology=topo,
    )
    assert len(store) == 4
    assert [int(store[i]["x"]) for i in range(4)] == [3, 6, 9, 12]
    store.close()

    status = inspect_cache(cache_dir)
    assert status["state"] == "complete"
    assert status["count"] == 4
    assert status["fingerprint"] == fp1

    # Fast O(1) open succeeds for matching fingerprint and raises incompatible on mismatch
    reopened = open_cached_store(policy, expected_fingerprint=fp1)
    assert reopened is not None
    reopened.close()

    with pytest.raises(CacheError) as mismatch:
        open_cached_store(policy, expected_fingerprint="f" * 64)
    assert mismatch.value.code == "incompatible"

    # Full SHA-256 inspect_cache detects payload bit-flip, whereas fast open skips full SHA-256
    rec_file = cache_dir / "records.arrow"
    orig_bytes = rec_file.read_bytes()
    flipped = bytearray(orig_bytes)
    flipped[len(flipped) // 2] ^= 0x01
    rec_file.write_bytes(bytes(flipped))
    assert inspect_cache(cache_dir)["state"] == "corrupt"
    # Restore clean bytes
    rec_file.write_bytes(orig_bytes)
    assert inspect_cache(cache_dir)["state"] == "complete"

    # Quota exceeded (max_examples and max_bytes)
    with pytest.raises(CacheError) as q_ex:
        materialize_host_cache(
            source,
            plan,
            CachePolicy(tmp_path / "q_ex", max_bytes=1_000_000, max_examples=2),
            resolved_cutpoint=resolved_cp,
            fingerprint=fp1,
            loader_options=opts,
            topology=topo,
        )
    assert q_ex.value.code == "quota_exceeded"

    with pytest.raises(CacheError) as q_bytes:
        materialize_host_cache(
            source,
            plan,
            CachePolicy(tmp_path / "q_bytes", max_bytes=16, max_examples=100),
            resolved_cutpoint=resolved_cp,
            fingerprint=fp1,
            loader_options=opts,
            topology=topo,
        )
    assert q_bytes.value.code == "quota_exceeded"

    # Concurrent multi-host build contention under FileLock(timeout=0)
    contended_dir = tmp_path / "contended"
    lock = FileLock(f"{contended_dir.absolute()}.lock", timeout=0)
    with lock:
        with pytest.raises(CacheError) as cont_err:
            materialize_host_cache(
                source,
                plan,
                CachePolicy(contended_dir, max_bytes=1_000_000, max_examples=16),
                resolved_cutpoint=resolved_cp,
                fingerprint=fp1,
                loader_options=opts,
                topology=TopologySpec(process_index=0, process_count=2),
            )
    assert cont_err.value.code == "concurrent_multihost_build"

    # v1 cache detection: inspect_cache returns state without raising; open_cached_store raises
    v1_cache = tmp_path / "v1_cache"
    v1_cache.mkdir()
    (v1_cache / "records.tfrecord").write_bytes(b"v1")
    assert inspect_cache(v1_cache) == {
        "state": "unsupported_v1_format",
        "path": os.fspath(v1_cache),
    }
    with pytest.raises(CacheError) as v1_err:
        open_cached_store(
            CachePolicy(v1_cache, max_bytes=1024, max_examples=10),
            expected_fingerprint=fp1,
        )
    assert v1_err.value.code == "unsupported_v1_format"


def test_storage_writer_cleanup_and_v1_detection(tmp_path: Path) -> None:
    target = tmp_path / "aborted"
    with pytest.raises(StorageError) as err:
        with ArrowRecordWriter(
            target,
            schema=CACHE_SCHEMA_V2,
            fingerprint="c" * 64,
            max_examples=1,
        ) as writer:
            writer.write({"x": np.int32(1)})
            writer.write({"x": np.int32(2)})
    assert err.value.code == "quota_exceeded"
    assert not target.exists()
    assert not list(tmp_path.glob(f".{target.name}.tmp.*"))


@pytest.mark.parametrize(
    "fields",
    [
        {1: ArraySpec((), "int32")},
        {"": ArraySpec((), "int32")},
        {"a": ArraySpec((), "int32"), 1: ArraySpec((), "int32")},
    ],
)
def test_batch_schema_rejects_non_string_keys_with_value_error(
    fields: dict[Any, ArraySpec],
) -> None:
    with pytest.raises(ValueError, match="non-empty strings"):
        BatchSchema(fields)
    with pytest.raises(ValueError, match="non-empty strings"):
        BatchSchema.from_dict(fields)


def test_core_immutable_contracts_pickle_roundtrip_across_protocols() -> None:
    empty_schema = BatchSchema({})
    nested_schema = BatchSchema(
        {
            "image": ArraySpec((None, 32, 32, 3), "uint8"),
            "metadata": BatchSchema({"example_id": ArraySpec((), "string")}),
        }
    )
    plan = PipelinePlan(
        host=HostStage(preprocess=(_ScaleOp(factor=2),)),
        device=_DummyDeviceStage(ops=(_DummyDeviceOp(),)),
        host_schema=nested_schema,
        device_schema=nested_schema,
        view_descriptors=({"corruption": "blur", "version": "2.0.0"},),
        layout="bhwc",
    )
    flt = filter_by_metadata(device="A") & filter_by_metadata(scene_in=("bus", "park"))

    for protocol in (0, pickle.HIGHEST_PROTOCOL):
        assert (
            pickle.loads(pickle.dumps(empty_schema, protocol=protocol)) == empty_schema
        )
        restored_schema = pickle.loads(pickle.dumps(nested_schema, protocol=protocol))
        assert restored_schema == nested_schema
        with pytest.raises(TypeError):
            restored_schema.fields["x"] = ArraySpec((), "int32")  # type: ignore[index]

        restored_plan = pickle.loads(pickle.dumps(plan, protocol=protocol))
        assert restored_plan == plan
        with pytest.raises(TypeError):
            restored_plan.view_descriptors[0]["corruption"] = "other"  # type: ignore[index]

        restored_flt = pickle.loads(pickle.dumps(flt, protocol=protocol))
        assert restored_flt == flt
        assert restored_flt.to_dict() == flt.to_dict()


@pytest.mark.parametrize(
    "extra",
    [{"criteria": {"a": 1}}, {"predicate": lambda metadata: True}],
    ids=["criteria", "predicate"],
)
def test_metadata_filter_rejects_children_combined_with_predicate_or_criteria(
    extra: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="children cannot be combined"):
        MetadataFilter(
            name="x", version="1", children=(filter_by_metadata(b=2),), **extra
        )


def _metadata_parity_source(samples: list[dict[str, Any]]) -> InMemoryRecordSource:
    """Plain in-memory RecordSource mirroring an Arrow store for exact filter/groupby parity."""
    return InMemoryRecordSource(
        records=tuple(samples), name="parity-src", digest="parity-src"
    )


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        ([{"a": 1}, {"b": 2}], {1: [0]}),
        ([{"a": 1}, {"b": 2}, {"a": None}], {1: [0], None: [2]}),
    ],
)
def test_groupby_metadata_leaves_records_missing_a_key_out_of_every_group(
    records: list[dict[str, Any]], expected: dict[Any, list[int]]
) -> None:
    """A missing key forms no group; an explicit null forms the ``None`` group."""
    source = _metadata_parity_source([{"metadata": meta} for meta in records])
    groups = groupby_metadata(source, "a")
    assert list(groups.keys()) == list(expected.keys())
    for key, indices in expected.items():
        np.testing.assert_array_equal(
            groups[key].select_indices(source), np.array(indices, dtype=np.int64)
        )


@pytest.mark.parametrize(
    ("records", "keys", "expected"),
    [
        ([{"a": float("nan")}, {"a": 1.0}], "a", {1.0: [1]}),
        ([{"a": np.float32("nan")}, {"a": float("nan")}], "a", {}),
        (
            [{"a": float("nan"), "b": "x"}, {"a": 2.0, "b": "x"}],
            ["a", "b"],
            {(2.0, "x"): [1]},
        ),
        (
            [{"a": True}, {"a": 2}, {"a": np.bool_(False)}],
            "a",
            {True: [0], 2: [1], False: [2]},
        ),
    ],
)
def test_groupby_metadata_returns_filters_selecting_exactly_their_group(
    records: list[dict[str, Any]], keys: str | list[str], expected: dict[Any, list[int]]
) -> None:
    """``NaN`` matches nothing so forms no group; booleans group apart from numbers."""
    source = _metadata_parity_source([{"metadata": meta} for meta in records])
    groups = groupby_metadata(source, keys)
    assert list(groups.keys()) == list(expected.keys())
    for key, indices in expected.items():
        np.testing.assert_array_equal(
            groups[key].select_indices(source), np.array(indices, dtype=np.int64)
        )


@pytest.mark.parametrize(
    ("records", "keys"),
    [
        ([{"a": 1}, {"a": True}], "a"),
        ([{"a": False}, {"a": 0.0}], "a"),
        ([{"a": 1, "b": "x"}, {"a": True, "b": "x"}], ["a", "b"]),
    ],
)
def test_groupby_metadata_rejects_boolean_and_equal_number_under_one_key(
    records: list[dict[str, Any]], keys: str | list[str]
) -> None:
    """``True``/``1`` are distinct groups that one result dict key cannot hold."""
    source = _metadata_parity_source([{"metadata": meta} for meta in records])
    with pytest.raises(ValueError, match="both a boolean and an equal number"):
        groupby_metadata(source, keys)


def test_arrow_groupby_metadata_forms_no_group_for_nan(tmp_path: Path) -> None:
    """The columnar path skips ``NaN`` group values exactly like the per-record path."""
    nan = float("nan")
    samples: list[dict[str, Any]] = [
        {
            "x": np.asarray(i, dtype=np.int32),
            "metadata": {
                "score": (1.0, nan, 1.0, nan, 2.0)[i],
                "device": ("A", "A", "B", "B", "A")[i],
            },
        }
        for i in range(5)
    ]
    store_dir = tmp_path / "nan_group_store"
    write_arrow_store(store_dir, samples, schema=CACHE_SCHEMA_V2, fingerprint="f" * 64)
    plain = _metadata_parity_source(samples)
    with ArrowRecordStore.open(store_dir, mmap=True, verify_sha256=True) as store:
        for keys, expected in (
            ("score", {1.0: [0, 2], 2.0: [4]}),
            (["device", "score"], {("A", 1.0): [0], ("B", 1.0): [2], ("A", 2.0): [4]}),
        ):
            for source in (store, plain):
                groups = groupby_metadata(source, keys)
                assert list(groups.keys()) == list(expected.keys())
                for key, indices in expected.items():
                    np.testing.assert_array_equal(
                        groups[key].select_indices(source),
                        np.array(indices, dtype=np.int64),
                    )


def test_arrow_vectorized_metadata_filter_and_groupby_parity_without_opening_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vectorized PyArrow filtering/grouping matches Python parity without opening records.arrow."""
    big_int = (1 << 53) + 1
    samples: list[dict[str, Any]] = [
        {
            "x": np.asarray([i, i + 1], dtype=np.int32),
            "metadata": {
                "example_id": f"rec-{i}",
                "device": ("A", "B", None, "A", "S1", "B")[i],
                "scene": ("bus", "airport", "bus", "park", "bus", None)[i],
                "rank": (1, 3, 0, big_int, None, 3)[i],
                "score": (1.0, 3.0, 2.5, float(1 << 53), None, 3.5)[i],
                "active": (True, False, True, None, False, True)[i],
                "metadata": {"inner_tag": ("t0", "t1", "t0", "t2", None, "t1")[i]},
                "sensor": {"camera": f"cam-{i % 2}"},
            },
        }
        for i in range(6)
    ]
    store_dir = tmp_path / "filter_store"
    write_arrow_store(store_dir, samples, schema=CACHE_SCHEMA_V2, fingerprint="d" * 64)

    # Mirror the exact metadata dict shape ArrowRecordStore produces (None for missing scalars).
    with ArrowRecordStore.open(store_dir, mmap=True, verify_sha256=True) as ref_store:
        ref_samples = [
            {"x": samples[i]["x"], "metadata": ref_store.get_record_metadata(i)}
            for i in range(len(ref_store))
        ]
    plain = _metadata_parity_source(ref_samples)

    filters: list[MetadataFilter] = [
        filter_by_metadata(device="A"),
        filter_by_metadata(device=None),
        filter_by_metadata(device_in=("B", "S1")),
        filter_by_metadata(device_in=("A", None)),
        filter_by_metadata(device_in=(None,)),
        filter_by_metadata(device_in=()),
        filter_by_metadata(active=True),
        filter_by_metadata(active=1),  # int must NOT match bool column
        filter_by_metadata(rank=True),  # bool must NOT match int64 column
        filter_by_metadata(rank=3),
        filter_by_metadata(rank=3.0),  # exact integer float matches int64
        filter_by_metadata(rank=3.5),  # fractional float must NOT match int64
        filter_by_metadata(rank=float(1 << 53)),  # must NOT match (1 << 53) + 1
        filter_by_metadata(rank=big_int),
        filter_by_metadata(rank_in=(1, 3.0, True, "bad", None)),
        filter_by_metadata(score=3),  # exact int matches float64
        filter_by_metadata(score=big_int),  # inexact int must NOT match float(1 << 53)
        filter_by_metadata(score=2.5),
        filter_by_metadata(score_in=(1, 2.5, None, False)),
        filter_by_metadata(inner_tag="t0"),  # ("metadata", "inner_tag") fallback
        filter_by_metadata(missing_col="x"),
        filter_by_metadata(missing_col=None),
        filter_by_metadata(device="A") & filter_by_metadata(scene_in=("bus", "park")),
        filter_by_metadata(active=True) & filter_by_metadata(rank_in=(0, 1, 3)),
        MetadataFilter(
            name="custom_pred",
            version="1",
            predicate=lambda m: m.get("device") == "A" and m.get("rank") == 1,
        ),
        filter_by_metadata(device="A")
        & MetadataFilter(
            name="pred_with_criteria",
            version="1",
            predicate=lambda m: m.get("scene") == "park",
        ),
        filter_by_metadata(sensor={"camera": "cam-0"}),  # nested mapping fallback
    ]

    with ArrowRecordStore.open(store_dir, mmap=True, verify_sha256=True) as store:

        def _forbid_records_open(self: ArrowRecordStore) -> None:
            raise AssertionError(
                "records.arrow must never be opened during filtering/grouping"
            )

        monkeypatch.setattr(
            ArrowRecordStore, "_ensure_records_open_locked", _forbid_records_open
        )

        # Verify declarative criteria never call per-row get_record_metadata on Arrow stores.
        row_meta_calls = 0
        orig_get_meta = store.get_record_metadata

        def _counting_get_meta(index: int) -> dict[str, Any]:
            nonlocal row_meta_calls
            row_meta_calls += 1
            return orig_get_meta(index)

        monkeypatch.setattr(store, "get_record_metadata", _counting_get_meta)

        for flt in filters:
            is_vectorized = not flt._has_predicate() and not (
                flt.criteria is not None and "sensor" in flt.criteria
            )
            calls_before = row_meta_calls
            arrow_idx, arrow_digest = flt.select_with_digest(store)
            plain_idx, plain_digest = flt.select_with_digest(plain)
            np.testing.assert_array_equal(arrow_idx, plain_idx)
            assert arrow_idx.dtype == np.int64
            assert arrow_digest == plain_digest
            if is_vectorized:
                assert row_meta_calls == calls_before

        for group_keys in (
            "device",
            "rank",
            "active",
            "inner_tag",
            "missing_col",
            ["device", "scene"],
            ["device", "missing_col"],
        ):
            calls_before = row_meta_calls
            arrow_groups = groupby_metadata(store, group_keys)
            plain_groups = groupby_metadata(plain, group_keys)
            assert row_meta_calls == calls_before
            assert list(arrow_groups.keys()) == list(plain_groups.keys())
            for k in plain_groups:
                assert arrow_groups[k].to_dict() == plain_groups[k].to_dict()
                arrow_selected = arrow_groups[k].select_indices(store)
                np.testing.assert_array_equal(
                    arrow_selected, plain_groups[k].select_indices(plain)
                )
                assert arrow_selected.size > 0

        assert store._records_source is None

    # Verify AdmittedInventory also uses vectorized metadata.arrow scans without opening records.arrow.
    inv_src = _build_source(tmp_path, [10, 20, 30, 40], prefix="invf")
    admitted = admit_inventory(
        {"src": inv_src},
        {"src": ["test"]},
        inventory_id="filter-inv",
        snapshot_dir=tmp_path / "filter_inv",
        output_signature={
            "x": ArraySpec((), "int32"),
            "metadata": {"ordinal": ArraySpec((), "int64")},
        },
    )
    try:
        inv_idx = filter_by_metadata(ordinal_in=(1, 3)).select_indices(admitted)
        np.testing.assert_array_equal(inv_idx, np.array([1, 3], dtype=np.int64))
        inv_groups = groupby_metadata(admitted, "ordinal")
        assert list(inv_groups.keys()) == [0, 1, 2, 3]
        assert admitted._get_store()._records_source is None
    finally:
        admitted.close()

    # Empty store parity.
    empty_dir = tmp_path / "empty_filter_store"
    empty_schema = BatchSchema(
        {
            "x": ArraySpec((), "int32"),
            "metadata": BatchSchema({"device": ArraySpec((), "string")}),
        }
    )
    write_arrow_store(
        empty_dir,
        [],
        schema=CACHE_SCHEMA_V2,
        fingerprint="e" * 64,
        schema_spec=empty_schema,
    )
    with ArrowRecordStore.open(empty_dir, mmap=True, verify_sha256=True) as empty_store:
        np.testing.assert_array_equal(
            filter_by_metadata(device="A").select_indices(empty_store),
            np.empty((0,), dtype=np.int64),
        )
        assert groupby_metadata(empty_store, "device") == {}
        assert empty_store._records_source is None


class _TableMetadataSource:
    """Columnar leaf streaming a ``pyarrow.Table`` as metadata, counting row reads."""

    def __init__(self, table: Any, *, max_chunksize: int | None = None) -> None:
        self._table = table
        self._max_chunksize = max_chunksize
        self.row_reads = 0
        self.released = 0

    def __len__(self) -> int:
        return self._table.num_rows

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"metadata": dict(self.get_record_metadata(index))}

    def source_digest(self) -> str:
        return "table-source"

    def get_record_metadata(self, index: int) -> dict[str, Any]:
        self.row_reads += 1
        return self._table.slice(index, 1).to_pylist()[0]

    def metadata_column_paths(self) -> dict[str, tuple[str, ...]]:
        return {name: (name,) for name in self._table.column_names}

    def iter_metadata_batches(self, columns: Any) -> Any:
        yield from self._table.select(list(columns)).to_batches(
            max_chunksize=self._max_chunksize
        )

    def release_handles(self) -> None:
        self.released += 1


def _python_twin(columnar: _TableMetadataSource) -> InMemoryRecordSource:
    rows = [columnar.get_record_metadata(i) for i in range(len(columnar))]
    columnar.row_reads = 0
    return _metadata_parity_source([{"metadata": row} for row in rows])


def _typed_metadata_table() -> Any:
    import pyarrow as pa

    return pa.table(
        {
            "i8": pa.array([5, -128, 127, None, 5, 44], type=pa.int8()),
            "u64": pa.array([0, (1 << 64) - 1, 7, 1 << 63, None, 7], type=pa.uint64()),
            "f16": pa.array(np.array([0.5, 1.5, 0.5, 2.0, 0.25, 1.5], np.float16)),
            "f32": pa.array(np.array([0.1, 0.2, 0.1, 0.3, 0.1, 0.5], np.float32)),
            "dict": pa.array(["a", "b", "a", "c", None, "b"]).dictionary_encode(),
            "sv": pa.array(["x", "y", "x", None, "z", "y"], type=pa.string_view()),
            "nul": pa.nulls(6),
            "flag": pa.array([True, False, None, True, False, True]),
            "lst": pa.array([[1, 2], [3], [1, 2], [], None, [3]]),
        }
    )


def test_columnar_filters_match_python_semantics_across_arrow_types() -> None:
    """Streaming Arrow comparisons agree with per-record Python matching per type."""
    f32_value = float(np.float32(0.1))
    columnar = _TableMetadataSource(_typed_metadata_table(), max_chunksize=4)
    plain = _python_twin(columnar)
    vectorized_filters = [
        filter_by_metadata(i8=5),
        filter_by_metadata(i8=300),  # out of int8 range: no match, no Arrow overflow
        filter_by_metadata(i8=-129),
        filter_by_metadata(i8=127.0),
        filter_by_metadata(i8_in=(5, 300, None)),
        filter_by_metadata(u64=(1 << 64) - 1),
        filter_by_metadata(u64=-1),
        filter_by_metadata(u64=1 << 63),
        filter_by_metadata(u64_in=(7, 1 << 65)),
        filter_by_metadata(f16=0.5),
        filter_by_metadata(f16=1),
        filter_by_metadata(f32=f32_value),  # exact float32 value as a Python float
        filter_by_metadata(f32=0.1),  # the float64 literal is not the stored value
        filter_by_metadata(dict="b"),
        filter_by_metadata(dict_in=("a", None)),
        filter_by_metadata(sv="x"),
        filter_by_metadata(sv_in=("y", "z")),
        filter_by_metadata(nul=None),
        filter_by_metadata(nul="a"),
        filter_by_metadata(nul_in=("a", None)),
        filter_by_metadata(flag=1),  # int never matches a bool column
        filter_by_metadata(flag_in=(True, None)),
        filter_by_metadata(i8=5) & filter_by_metadata(dict="a"),
    ]
    for flt in vectorized_filters:
        expected = flt.select_indices(plain)
        np.testing.assert_array_equal(flt.select_indices(columnar), expected)
        assert columnar.row_reads == 0, flt.to_dict()

    # List columns are not vectorized, so they read records only for remaining rows.
    nested_flt = filter_by_metadata(lst=[1, 2]) & filter_by_metadata(i8=5)
    np.testing.assert_array_equal(
        nested_flt.select_indices(columnar), nested_flt.select_indices(plain)
    )
    assert columnar.row_reads == 2
    assert columnar.released == len(vectorized_filters) + 1

    columnar.row_reads = 0
    for keys in ("i8", "u64", "f16", "f32", "dict", "sv", "nul", ["dict", "flag"]):
        columnar_groups = groupby_metadata(columnar, keys)
        plain_groups = groupby_metadata(plain, keys)
        assert list(columnar_groups) == list(plain_groups)
        for key, group in plain_groups.items():
            assert columnar_groups[key].to_dict() == group.to_dict()
    assert columnar.row_reads == 0
    assert list(groupby_metadata(columnar, "lst")) == list(
        groupby_metadata(plain, "lst")
    )


def test_metadata_filters_stream_concat_and_indexed_children() -> None:
    """Concatenations evaluate each child's own schema; index views stream their parent."""
    import pyarrow as pa

    from justdata.core.engine import ConcatRecordSource, IndexedRecordSource

    left = _TableMetadataSource(
        pa.table({"device": ["a", "b", "a"], "flag": [True, False, True]}),
        max_chunksize=2,
    )
    middle = _metadata_parity_source(
        [{"metadata": {"device": "b"}}, {"metadata": {"device": "a", "flag": None}}]
    )
    right = _TableMetadataSource(pa.table({"device": ["a", "c"]}))
    concat = ConcatRecordSource([left, middle, right])
    plain = _metadata_parity_source(
        [{"metadata": dict(concat.get_record_metadata(i))} for i in range(len(concat))]
    )
    left.row_reads = right.row_reads = 0

    for flt in (
        filter_by_metadata(device="a"),
        filter_by_metadata(flag=None),  # absent in `right`, explicit None in `middle`
        filter_by_metadata(flag_in=(True, None)),
    ):
        np.testing.assert_array_equal(
            flt.select_indices(concat), flt.select_indices(plain)
        )
    for keys in ("device", "flag", ["device", "flag"]):
        assert list(groupby_metadata(concat, keys)) == list(
            groupby_metadata(plain, keys)
        )
    assert left.row_reads == right.row_reads == 0

    monotonic = IndexedRecordSource(
        concat, np.array([0, 2, 2, 3, 6]), pre_filter_digest="d"
    )
    shuffled = IndexedRecordSource(concat, np.array([6, 0, 3]), pre_filter_digest="d")
    for view in (monotonic, shuffled):
        view_plain = _metadata_parity_source(
            [{"metadata": dict(view.get_record_metadata(i))} for i in range(len(view))]
        )
        left.row_reads = right.row_reads = 0
        flt = filter_by_metadata(device="a")
        np.testing.assert_array_equal(
            flt.select_indices(view), flt.select_indices(view_plain)
        )
        assert list(groupby_metadata(view, "device")) == list(
            groupby_metadata(view_plain, "device")
        )
        if view is monotonic:
            assert left.row_reads == right.row_reads == 0

    clash = ConcatRecordSource(
        [
            _TableMetadataSource(pa.table({"k": [True]})),
            _TableMetadataSource(pa.table({"k": [1]})),
        ]
    )
    with pytest.raises(ValueError, match="both a boolean and an equal number"):
        groupby_metadata(clash, "k")


def test_arrow_record_store_source_hooks_and_non_destructive_release(
    tmp_path: Path,
) -> None:
    """Store hooks describe columns and keys; released handles reopen lazily."""
    from justdata.core.protocols import (
        ColumnarMetadataSource,
        SourceProvenance,
        get_source_provenance,
    )

    samples = [
        {"x": np.asarray(i, np.int32), "metadata": {"device": f"d{i}", "n": i}}
        for i in range(3)
    ]
    store_dir = tmp_path / "hooks_store"
    write_arrow_store(store_dir, samples, schema=CACHE_SCHEMA_V2, fingerprint="a" * 64)
    with ArrowRecordStore.open(store_dir) as store:
        assert isinstance(store, ColumnarMetadataSource)
        assert get_source_provenance(store) == SourceProvenance("verified", "a" * 64)
        assert store.record_keys() == frozenset({"x", "metadata"})
        paths = store.metadata_column_paths()
        assert sorted(paths.values()) == [("device",), ("n",)]
        device_id = next(name for name, path in paths.items() if path == ("device",))
        batches = list(store.iter_metadata_batches([device_id]))
        assert [b.column(0).to_pylist() for b in batches] == [["d0", "d1", "d2"]]
        assert [b.num_rows for b in store.iter_metadata_batches([])] == [3]

        assert int(store[1]["x"]) == 1
        assert store._records_source is not None
        store.release_handles()
        assert store._records_source is None and store._metadata_source is None
        assert int(store[2]["x"]) == 2

        filter_by_metadata(device="d1").select_indices(store)
        assert store._records_source is None and store._metadata_source is None

    with pytest.raises(RuntimeError, match="closed"):
        list(store.iter_metadata_batches([]))


def test_arrow_record_store_metadata_streams_bounded_slices_and_validates_eagerly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Filters see O(batch) slices; bad calls fail at call time, not on first next()."""
    from justdata.core import _storage

    monkeypatch.setattr(_storage, "_METADATA_SLICE_ROWS", 2)
    samples = [
        {"x": np.asarray(i, np.int32), "metadata": {"device": f"d{i % 2}"}}
        for i in range(5)
    ]
    store_dir = tmp_path / "sliced_store"
    write_arrow_store(store_dir, samples, schema=CACHE_SCHEMA_V2, fingerprint="b" * 64)
    with ArrowRecordStore.open(store_dir) as store:
        (device_id,) = store.metadata_column_paths()
        batches = list(store.iter_metadata_batches([device_id]))
        assert [b.num_rows for b in batches] == [2, 2, 1]
        assert [v for b in batches for v in b.column(0).to_pylist()] == [
            "d0",
            "d1",
            "d0",
            "d1",
            "d0",
        ]
        np.testing.assert_array_equal(
            filter_by_metadata(device="d0").select_indices(store), [0, 2, 4]
        )
        with pytest.raises(KeyError, match="not found"):
            store.iter_metadata_batches(["missing"])
    with pytest.raises(RuntimeError, match="closed"):
        store.iter_metadata_batches([])


def test_monotonic_index_view_over_per_record_parent_reads_only_selected_rows() -> None:
    """A sparse subset of a non-columnar source must not scan the rows it skips."""
    from justdata.core.engine import IndexedRecordSource

    reads: list[int] = []

    class _CountingSource(InMemoryRecordSource):
        def get_record_metadata(self, index: int) -> Any:
            reads.append(index)
            return super().get_record_metadata(index)

    parent = _CountingSource(
        records=tuple({"metadata": {"k": i % 3}} for i in range(1000)),
        name="counting",
        digest="counting",
    )
    view = IndexedRecordSource(parent, np.array([10, 500, 990]), pre_filter_digest="d")
    np.testing.assert_array_equal(filter_by_metadata(k=0).select_indices(view), [2])
    assert sorted(reads) == [10, 500, 990]
    reads.clear()
    assert dict(groupby_metadata(view, "k")).keys() == {0, 1, 2}
    assert sorted(reads) == [10, 500, 990]


def test_materialize_host_cache_single_host_contention_and_froze_stochastic_validation(
    tmp_path: Path,
) -> None:
    """Single-host lock contention maps to concurrent_multihost_build; froze_stochastic is validated."""
    source = _InMemorySource([1, 2, 3])
    opts = LoaderOptions(global_batch_size=2, num_workers=0, seed=0)

    # Single-host contention uses concurrent_multihost_build with single-host diagnostic message.
    det_plan = _make_plan(preprocess=(_ScaleOp(factor=2),))
    contended_single = tmp_path / "contended_single"
    lock = FileLock(f"{contended_single.absolute()}.lock", timeout=0)
    with lock:
        with pytest.raises(CacheError, match="Another writer currently holds") as err:
            materialize_host_cache(
                source,
                det_plan,
                CachePolicy(contended_single, max_bytes=1_000_000, max_examples=16),
                resolved_cutpoint="host_ready",
                fingerprint="f" * 64,
                loader_options=opts,
                topology=TopologySpec(process_index=0, process_count=1),
            )
    assert err.value.code == "concurrent_multihost_build"

    # froze_stochastic rejects non-bool values and requires policy.allow_stochastic_freeze=True.
    policy_no_freeze = CachePolicy(
        tmp_path / "no_freeze", max_bytes=1_000_000, max_examples=16
    )
    with pytest.raises(TypeError, match="froze_stochastic"):
        materialize_host_cache(
            source,
            det_plan,
            policy_no_freeze,
            resolved_cutpoint="host_ready",
            fingerprint="f" * 64,
            loader_options=opts,
            topology=TopologySpec(),
            froze_stochastic="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(CacheError) as freeze_flag_err:
        materialize_host_cache(
            source,
            det_plan,
            policy_no_freeze,
            resolved_cutpoint="host_ready",
            fingerprint="f" * 64,
            loader_options=opts,
            topology=TopologySpec(),
            froze_stochastic=True,
        )
    assert freeze_flag_err.value.code == "stochastic_upstream"

    stoch_plan = _make_plan(preprocess=(_ScaleOp(),), augment=(_NoiseOp(),))
    with pytest.raises(CacheError) as stoch_op_err:
        materialize_host_cache(
            source,
            stoch_plan,
            policy_no_freeze,
            resolved_cutpoint="host_ready",
            fingerprint="f" * 64,
            loader_options=opts,
            topology=TopologySpec(),
            froze_stochastic=False,
        )
    assert stoch_op_err.value.code == "stochastic_upstream"
