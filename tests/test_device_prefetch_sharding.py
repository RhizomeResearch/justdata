"""Multi-device sharding, zero-collective mixing, TopologySpec, and multi-host tests."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from justdata.core.cache import CacheError, CachePolicy
from justdata.core.filters import filter_by_metadata
from justdata.core.inventory import (
    InventoryRecord,
    InventorySource,
    admit_inventory,
)
from justdata.core.metadata import MetadataSidecar
from justdata.core.protocols import ArraySpec, BatchSchema
from justdata.core.replay import ReplayError, count_real_examples
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax import (
    DeviceBatchIterator,
    DevicePrefetcher,
    DeviceStage,
    ReadyBatchIterator,
    apply_scoped_batch_mix,
    compute_feature_stats,
    fold_batch_key,
    fold_sample_keys,
    load,
    load_inventory,
    load_replay_epoch,
    require_key,
    resolve_device_sharding,
    sample_beta,
    sample_valid_partner_indices,
    smooth_labels,
    topology_from_jax,
)
from justdata.jax.etl import materialize_device_cache
from justdata.jax.topology import make_single_device_sharding
from loader_harness import SyntheticV2Spec, make_synthetic_record_source
from sharding_harness import assert_zero_collectives, require_4_devices

REPO_ROOT = Path(__file__).resolve().parents[1]


def _key_bits(k: jax.Array) -> np.ndarray:
    if jax.dtypes.issubdtype(k.dtype, jax.dtypes.prng_key):
        return np.asarray(jax.random.key_data(k))
    return np.asarray(k)


def test_topology_spec_defaults_and_validation() -> None:
    default = TopologySpec()
    assert default.effective_data_shards == 1
    assert default.effective_dp_process_index == 0
    assert default.effective_dp_process_count == 1
    assert default.local_data_shards == 1
    assert default.host_batch_size(8) == 8
    assert default.local_batch_size(8) == 8

    inferred = TopologySpec(process_index=1, process_count=2, local_device_count=4)
    assert inferred.effective_data_shards == 8
    assert inferred.effective_dp_process_index == 1
    assert inferred.effective_dp_process_count == 2
    assert inferred.local_data_shards == 4
    assert inferred.host_batch_size(16) == 8
    assert inferred.local_batch_size(16) == 2

    with pytest.raises(ValueError, match="data_shards"):
        TopologySpec(data_shards=0)

    with pytest.raises(ValueError, match="divisible"):
        inferred.validate_global_batch_size(12)


def test_topology_from_jax_rejects_non_contiguous_and_uneven_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass(frozen=True)
    class _FakeDevice:
        process_index: int
        id: int

    class _FakeMesh:
        def __init__(self, devices: np.ndarray, axis_names: tuple[str, ...]) -> None:
            self.devices = devices
            self.axis_names = axis_names
            self.shape = {
                name: int(dim) for name, dim in zip(axis_names, devices.shape)
            }

    monkeypatch.setattr(jax, "process_index", lambda: 0)
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(jax, "local_device_count", lambda: 2)
    monkeypatch.setattr("justdata.jax.topology.Mesh", _FakeMesh)

    # Non-contiguous host coordinates: process 0 owns [0, 2], process 1 owns [1, 3]
    non_contig = _FakeMesh(
        np.array(
            [_FakeDevice(0, 0), _FakeDevice(1, 1), _FakeDevice(0, 2), _FakeDevice(1, 3)]
        ),
        ("data",),
    )
    with pytest.raises(ValueError, match="non-contiguous"):
        topology_from_jax(non_contig, data_axis="data")  # type: ignore[arg-type]

    # Uneven host shard counts: process 0 owns [0, 1], process 1 owns [2]
    uneven = _FakeMesh(
        np.array([_FakeDevice(0, 0), _FakeDevice(0, 1), _FakeDevice(1, 2)]),
        ("data",),
    )
    with pytest.raises(ValueError, match="uneven"):
        topology_from_jax(uneven, data_axis="data")  # type: ignore[arg-type]


def test_4_device_1d_and_2d_mesh_sharding_and_scalar_replication() -> None:
    if not require_4_devices(
        __file__, "test_4_device_1d_and_2d_mesh_sharding_and_scalar_replication"
    ):
        return

    devices = np.array(jax.devices()[:4])
    source = make_synthetic_record_source(num_examples=12, feature_shape=(4, 4))
    spec = SyntheticV2Spec(feature_shape=(4, 4), enable_mix=True)

    # 1D 4-device default sharding (sharding=None)
    topo_1d = topology_from_jax()
    assert topo_1d.effective_data_shards == 4
    assert topo_1d.effective_dp_process_count == 1

    options = LoaderOptions(
        global_batch_size=8, mode="train", num_workers=0, drop_remainder=False
    )
    bundle = load(source, None, spec, loader_options=options, topology=topo_1d)
    with bundle.iter_device(prefetch=1) as dev_iter:
        batch = next(dev_iter)
        assert isinstance(batch["features"].sharding, NamedSharding)
        assert batch["features"].sharding.spec == P("data")
        assert batch["padding_mask"].sharding.spec == P("data")
        assert batch["global_record_index"].sharding.spec == P("data")
        assert batch["epoch"].shape == ()
        assert batch["epoch"].sharding.spec == P()
        assert batch["view"].shape == ()
        assert batch["view"].sharding.spec == P()
        assert batch["batch_index"].shape == ()
        assert batch["batch_index"].sharding.spec == P()

    # Reject mismatched sharding shard count
    wrong_sharding = make_single_device_sharding(devices[0])
    with pytest.raises(ValueError, match="effective_data_shards"):
        bundle.iter_device(sharding=wrong_sharding)

    # 2D (dp=2, mp=2) mesh sharding
    mesh_2d = Mesh(devices.reshape(2, 2), ("dp", "mp"))
    topo_2d = topology_from_jax(mesh_2d, data_axis="dp", global_batch_size=8)
    assert topo_2d.effective_data_shards == 2
    assert topo_2d.effective_dp_process_index == 0
    assert topo_2d.effective_dp_process_count == 1
    assert topo_2d.local_batch_size(8) == 4

    sharding_2d = NamedSharding(mesh_2d, P("dp"))
    bundle_2d = load(source, None, spec, loader_options=options, topology=topo_2d)
    with bundle_2d.iter_ready(sharding=sharding_2d, prefetch=1) as ready_iter:
        batch_2d = next(ready_iter)
        assert batch_2d["features"].shape == (8, 4, 4)
        assert batch_2d["features"].sharding == sharding_2d
        assert batch_2d["label"].shape == (8, 5)
        assert batch_2d["epoch"].sharding == NamedSharding(mesh_2d, P())


def test_compiled_hlo_zero_collectives_and_0_1_valid_row_fallback() -> None:
    if not require_4_devices(
        __file__, "test_compiled_hlo_zero_collectives_and_0_1_valid_row_fallback"
    ):
        return

    devices = np.array(jax.devices()[:4])
    mesh_1d = Mesh(devices, ("data",))
    sharded_1d = NamedSharding(mesh_1d, P("data"))
    replicated_1d = NamedSharding(mesh_1d, P())

    # 4 shards of B_local=4:
    # shard 0: 4 valid, shard 1: 2 valid + 2 padded (with NaN/sentinel),
    # shard 2: 1 valid (exact identity), shard 3: 0 valid (exact identity, 0 NaNs).
    mask_np = np.array(
        [
            True,
            True,
            True,
            True,
            True,
            False,
            True,
            False,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
        ],
        dtype=bool,
    )
    rng = np.random.default_rng(11)
    feat_np = rng.normal(size=(16, 4, 4)).astype(np.float32)
    feat_np[~mask_np] = 1e6
    lbl_np = np.eye(5, dtype=np.float32)[np.arange(16) % 5]
    lbl_np[~mask_np] = 0.0

    batch = {
        "features": jax.device_put(jnp.asarray(feat_np), sharded_1d),
        "label": jax.device_put(jnp.asarray(lbl_np), sharded_1d),
        "padding_mask": jax.device_put(jnp.asarray(mask_np), sharded_1d),
        "epoch": jax.device_put(jnp.int32(1), replicated_1d),
        "view": jax.device_put(jnp.int32(0), replicated_1d),
        "batch_index": jax.device_put(jnp.int32(3), replicated_1d),
    }
    key = jax.device_put(jax.random.key(99), replicated_1d)

    def _mix_local(local_batch: dict[str, Any], shard_key: jax.Array) -> dict[str, Any]:
        k_p, k_l = jax.random.split(shard_key)
        mask = local_batch["padding_mask"]
        partners = sample_valid_partner_indices(mask, k_p)
        lam = sample_beta(k_l, 0.8, shape=(mask.shape[0],))
        x = local_batch["features"]
        y = local_batch["label"]
        return dict(
            local_batch,
            features=lam[:, None, None] * x + (1.0 - lam[:, None, None]) * x[partners],
            label=lam[:, None] * y + (1.0 - lam[:, None]) * y[partners],
        )

    @jax.jit
    def run_mix(b: dict[str, Any], k: jax.Array) -> dict[str, Any]:
        return apply_scoped_batch_mix(
            b,
            k,
            op_index=0,
            mixing_scope="per_device",
            data_shards=4,
            mix_local_fn=_mix_local,
        )

    compiled = run_mix.lower(batch, key).compile()
    assert_zero_collectives(compiled.as_text(), "per_device mixing on 4-device 1D mesh")
    out = compiled(batch, key)
    out_feat = np.asarray(out["features"])
    out_lbl = np.asarray(out["label"])

    assert not np.any(np.isnan(out_feat))
    assert not np.any(np.isnan(out_lbl))

    # Shard 1: valid rows 4 & 6 mixed strictly with each other (zero 1e6 padded leak)
    assert np.all(np.abs(out_feat[4]) < 100.0)
    assert np.all(np.abs(out_feat[6]) < 100.0)
    assert out_feat[5].tobytes() == feat_np[5].tobytes()
    assert out_feat[7].tobytes() == feat_np[7].tobytes()

    # Shard 2 (1 valid) & Shard 3 (0 valid): bit-exact identity
    assert out_feat[8:12].tobytes() == feat_np[8:12].tobytes()
    assert out_lbl[8:12].tobytes() == lbl_np[8:12].tobytes()
    assert out_feat[12:16].tobytes() == feat_np[12:16].tobytes()
    assert out_lbl[12:16].tobytes() == lbl_np[12:16].tobytes()

    # Verify NaN in padded rows never contaminates valid rows
    nan_feat = feat_np.copy()
    nan_feat[~mask_np] = np.nan
    nan_batch = dict(batch, features=jax.device_put(jnp.asarray(nan_feat), sharded_1d))
    nan_out = np.asarray(compiled(nan_batch, key)["features"])
    assert not np.any(np.isnan(nan_out[mask_np]))

    # Verify 2D (dp=2, mp=2) mesh also emits zero collectives
    mesh_2d = Mesh(devices.reshape(2, 2), ("dp", "mp"))
    sharded_2d = NamedSharding(mesh_2d, P("dp"))
    replicated_2d = NamedSharding(mesh_2d, P())
    batch_2d = {
        "features": jax.device_put(jnp.asarray(feat_np), sharded_2d),
        "label": jax.device_put(jnp.asarray(lbl_np), sharded_2d),
        "padding_mask": jax.device_put(jnp.asarray(mask_np), sharded_2d),
        "epoch": jax.device_put(jnp.int32(1), replicated_2d),
        "view": jax.device_put(jnp.int32(0), replicated_2d),
        "batch_index": jax.device_put(jnp.int32(3), replicated_2d),
    }
    key_2d = jax.device_put(jax.random.key(99), replicated_2d)
    compiled_2d = (
        jax.jit(
            lambda b, k: apply_scoped_batch_mix(
                b,
                k,
                op_index=0,
                mixing_scope="per_device",
                data_shards=2,
                mix_local_fn=_mix_local,
            )
        )
        .lower(batch_2d, key_2d)
        .compile()
    )
    assert_zero_collectives(
        compiled_2d.as_text(), "per_device mixing on 2D (dp=2, mp=2) mesh"
    )

    # Verify fold_sample_keys invariance across D=1, 2, 4 and op_index independence
    rec = jnp.array([0, 1, -1, 5, 10, 11, -1, 20], dtype=jnp.int32)
    rep = jnp.array([0, 1, 0, 2, 0, 1, 0, 2], dtype=jnp.int32)
    per_d = {}
    for d in (1, 2, 4):
        m = Mesh(devices[:d], ("data",))
        r_s = jax.device_put(rec, NamedSharding(m, P("data")))
        rp_s = jax.device_put(rep, NamedSharding(m, P("data")))
        k_r = jax.device_put(jax.random.key(7), NamedSharding(m, P()))
        c = (
            jax.jit(lambda k, r, rp: fold_sample_keys(k, 2, 1, r, rp, op_index=4))
            .lower(k_r, r_s, rp_s)
            .compile()
        )
        if d == 4:
            assert_zero_collectives(c.as_text(), "fold_sample_keys on D=4")
        per_d[d] = _key_bits(c(k_r, r_s, rp_s))
    np.testing.assert_array_equal(per_d[1], per_d[2])
    np.testing.assert_array_equal(per_d[1], per_d[4])

    k_op0 = _key_bits(fold_sample_keys(jax.random.key(7), 2, 1, rec, rep, op_index=0))
    k_op1 = _key_bits(fold_sample_keys(jax.random.key(7), 2, 1, rec, rep, op_index=1))
    assert not np.array_equal(k_op0, k_op1)


def test_r1_invariance_and_r3_transposed_placement_and_tail_padding_across_d() -> None:
    """Verify R==1 exact row order, R==3 distinct-shard repeat placement, and sentinel tail padding across D=1,2,4,8."""
    from justdata.core.engine import build_host_iterator

    source = make_synthetic_record_source(num_examples=19, feature_shape=(2, 2))
    gbs = 8

    # R == 1: exact ordered global rows across D = 1, 2, 4, 8 (simulating P_dp = D hosts)
    spec_r1 = SyntheticV2Spec(feature_shape=(2, 2), num_repeats=1)
    plan_r1 = spec_r1.compile("train")
    opts_r1 = LoaderOptions(
        global_batch_size=gbs,
        mode="train",
        seed=17,
        view=0,
        num_workers=0,
        drop_remainder=False,
    )

    global_rows_by_d: dict[int, list[list[int]]] = {}
    for d in (1, 2, 4, 8):
        host_batches_per_rank = []
        for rank in range(d):
            topo = TopologySpec(
                process_index=rank,
                process_count=d,
                local_device_count=1,
                data_shards=d,
                dp_process_index=rank,
                dp_process_count=d,
            )
            with build_host_iterator(
                source, plan_r1, loader_options=opts_r1, topology=topo, epoch=0
            ) as it:
                host_batches_per_rank.append(list(it))

        # All hosts yield identical global batch count (prevents tail-batch deadlocks)
        counts = {len(batches) for batches in host_batches_per_rank}
        assert counts == {3}, (
            f"D={d}: expected 3 global batches across all hosts, got {counts}"
        )

        stitched_batches: list[list[int]] = []
        total_real = 0
        for b_idx in range(3):
            row_ids = np.concatenate(
                [
                    host_batches_per_rank[r][b_idx]["global_record_index"]
                    for r in range(d)
                ]
            )
            masks = np.concatenate(
                [host_batches_per_rank[r][b_idx]["padding_mask"] for r in range(d)]
            )
            total_real += count_real_examples({"padding_mask": masks})
            # Sentinel rows always have global_record_index == -1 and padding_mask == False
            assert np.all(row_ids[~masks] == -1)
            assert np.all(row_ids[masks] >= 0)
            stitched_batches.append(row_ids.tolist())
        assert total_real == 19
        global_rows_by_d[d] = stitched_batches

    for d in (2, 4, 8):
        assert global_rows_by_d[d] == global_rows_by_d[1], (
            f"R=1 row order diverged at D={d}"
        )

    # R == 3: identical (global_record_index, repetition_index) multiset across D=1,2,4,8
    # and consecutive repeats land on distinct shards whenever D >= R (D=4, 8).
    spec_r3 = SyntheticV2Spec(feature_shape=(2, 2), num_repeats=3)
    plan_r3 = spec_r3.compile("train")
    opts_r3 = LoaderOptions(
        global_batch_size=gbs,
        mode="train",
        seed=17,
        view=0,
        num_workers=0,
        drop_remainder=False,
    )

    multisets_by_d: dict[int, list[list[tuple[int, int]]]] = {}
    for d in (1, 2, 4, 8):
        b_local = gbs // d
        host_batches_per_rank = []
        for rank in range(d):
            topo = TopologySpec(
                process_index=rank,
                process_count=d,
                local_device_count=1,
                data_shards=d,
                dp_process_index=rank,
                dp_process_count=d,
            )
            with build_host_iterator(
                source, plan_r3, loader_options=opts_r3, topology=topo, epoch=0
            ) as it:
                host_batches_per_rank.append(list(it))

        batch_multisets: list[list[tuple[int, int]]] = []
        for b_idx in range(len(host_batches_per_rank[0])):
            pairs: list[tuple[int, int]] = []
            shard_records: dict[int, list[int]] = {}
            for shard_id in range(d):
                rec_ids = host_batches_per_rank[shard_id][b_idx][
                    "global_record_index"
                ].tolist()
                rep_ids = host_batches_per_rank[shard_id][b_idx][
                    "repetition_index"
                ].tolist()
                assert len(rec_ids) == b_local
                shard_records[shard_id] = [rid for rid in rec_ids if rid >= 0]
                pairs.extend(zip(rec_ids, rep_ids))
            batch_multisets.append(sorted(pairs))

            if d >= 3:
                # For every record appearing multiple times in the global batch, its repeats
                # occupy distinct shards!
                shards_by_rec: dict[int, list[int]] = {}
                for shard_id, rids in shard_records.items():
                    for rid in rids:
                        shards_by_rec.setdefault(rid, []).append(shard_id)
                for rid, shard_list in shards_by_rec.items():
                    assert len(shard_list) == len(set(shard_list)), (
                        f"D={d}, batch={b_idx}: repeat of record {rid} landed on same shard: {shard_list}"
                    )

        multisets_by_d[d] = batch_multisets

    for d in (2, 4, 8):
        assert multisets_by_d[d] == multisets_by_d[1], f"R=3 multiset diverged at D={d}"


def test_device_prefetcher_exception_and_early_close_teardown() -> None:
    """Worker/H2D exceptions propagate cleanly and early break never deadlocks."""
    closed_flag = {"closed": False}

    class _FailingHostIter:
        def __init__(self) -> None:
            self._n = 0

        def __iter__(self) -> _FailingHostIter:
            return self

        def __next__(self) -> dict[str, Any]:
            if self._n == 1:
                raise RuntimeError("simulated worker boom")
            self._n += 1
            return {
                "features": np.zeros((4, 2), dtype=np.float32),
                "epoch": np.int32(0),
            }

        def close(self) -> None:
            closed_flag["closed"] = True

    topo = TopologySpec()
    with DevicePrefetcher(
        _FailingHostIter(),
        topology=topo,
        global_batch_size=4,
        prefetch=2,
    ) as pref:
        first = next(pref)
        assert first["features"].shape == (4, 2)
        with pytest.raises(RuntimeError, match="simulated worker boom"):
            next(pref)

    assert closed_flag["closed"]

    # Early close with a full prefetch queue must exit promptly without deadlocking
    early_closed = {"closed": False}

    class _InfiniteHostIter:
        def __iter__(self) -> _InfiniteHostIter:
            return self

        def __next__(self) -> dict[str, Any]:
            return {
                "features": np.ones((4, 2), dtype=np.float32),
                "epoch": np.int32(0),
            }

        def close(self) -> None:
            early_closed["closed"] = True

    start = time.monotonic()
    with DevicePrefetcher(
        _InfiniteHostIter(),
        topology=topo,
        global_batch_size=4,
        prefetch=2,
    ) as pref:
        _ = next(pref)
    elapsed = time.monotonic() - start
    assert elapsed < 2.0, f"Early close stalled for {elapsed:.2f}s"
    assert early_closed["closed"]

    # Boundary validator rejects string leaves before H2D
    class _StringLeafIter:
        def __iter__(self) -> _StringLeafIter:
            return self

        def __next__(self) -> dict[str, Any]:
            return {
                "features": np.zeros((4, 2), dtype=np.float32),
                "metadata": {"id": np.array(["a", "b", "c", "d"])},
            }

        def close(self) -> None:
            pass

    with DevicePrefetcher(
        _StringLeafIter(),
        topology=topo,
        global_batch_size=4,
        prefetch=0,
    ) as pref:
        with pytest.raises(ValueError, match="Non-numeric leaf"):
            next(pref)


@pytest.mark.parametrize("prefetch", [1, 2, 3])
def test_device_prefetcher_stages_at_most_prefetch_batches_on_device(
    prefetch: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``prefetch=N`` bounds H2D-staged batches awaiting the consumer to N."""
    import justdata.jax.prefetch as prefetch_mod

    transfers = 0
    lock = threading.Lock()
    real_put = prefetch_mod._put_batch_to_device

    def _counting_put(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal transfers
        with lock:
            transfers += 1
        return real_put(*args, **kwargs)

    monkeypatch.setattr(prefetch_mod, "_put_batch_to_device", _counting_put)

    class _InfiniteHostIter:
        def __iter__(self) -> _InfiniteHostIter:
            return self

        def __next__(self) -> dict[str, Any]:
            return {"features": np.ones((4, 2), dtype=np.float32)}

        def close(self) -> None:
            pass

    def _settled_transfers() -> int:
        # The producer blocks once it is at its bound; give it time to overshoot.
        time.sleep(0.5)
        with lock:
            return transfers

    with DevicePrefetcher(
        _InfiniteHostIter(),
        topology=TopologySpec(),
        global_batch_size=4,
        prefetch=prefetch,
    ) as pref:
        assert _settled_transfers() == prefetch
        next(pref)
        assert _settled_transfers() == prefetch + 1


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("wrapping", ["prefetcher", "device", "ready"])
def test_abandoned_device_prefetcher_is_finalized(prefetch: int, wrapping: str) -> None:
    """Dropping an unclosed iterator stops its producer and closes the host iterator.

    Garbage collection is not a clean close, so ``on_clean_close`` must not run.
    """
    closed = threading.Event()
    clean_closes: list[None] = []

    class _InfiniteHostIter:
        def __iter__(self) -> _InfiniteHostIter:
            return self

        def __next__(self) -> dict[str, Any]:
            return {"features": np.ones((4, 2), dtype=np.float32)}

        def close(self) -> None:
            closed.set()

    pref = DevicePrefetcher(
        _InfiniteHostIter(),
        topology=TopologySpec(),
        global_batch_size=4,
        prefetch=prefetch,
        on_clean_close=lambda: clean_closes.append(None),
    )
    thread = pref._thread
    it: Any = pref
    if wrapping == "device":
        it = DeviceBatchIterator(pref)
    elif wrapping == "ready":
        it = ReadyBatchIterator(
            DeviceBatchIterator(pref), DeviceStage(), jit_compile=False
        )
    next(it)
    del it, pref
    gc.collect()

    assert closed.wait(timeout=5.0), (
        "abandoned prefetcher never closed its host iterator"
    )
    if thread is not None:
        thread.join(timeout=5.0)
        assert not thread.is_alive()
    assert clean_closes == []


def test_device_stage_prng_keys_and_compute_feature_stats() -> None:
    """Verify DeviceStage key requirements and cutpoint feature stats."""
    source = make_synthetic_record_source(
        num_examples=10, feature_shape=(3, 4), groups=("devA", "devB")
    )
    spec = SyntheticV2Spec(
        feature_shape=(3, 4),
        stochastic_device_sample=True,
        include_frontend_cutpoint=True,
        layout="btf",
    )

    # Stochastic DeviceStage requires key when called directly; iter_ready defaults key=run_key
    train_opts = LoaderOptions(
        global_batch_size=4, mode="train", num_workers=0, drop_remainder=False
    )
    train_bundle = load(
        source, None, spec, loader_options=train_opts, topology=TopologySpec()
    )
    assert train_bundle.device_transform.is_stochastic
    with train_bundle.iter_device(prefetch=0) as dev_it:
        raw_batch = next(dev_it)
    with pytest.raises(ValueError, match="_SampleNoiseOp"):
        train_bundle.device_transform(raw_batch, key=None)

    with train_bundle.iter_ready(prefetch=0) as ready_it:
        assert not ready_it.is_jitted
        ready_batch = next(ready_it)
        assert ready_batch["features"].shape == (4, 3, 4)

    # compute_feature_stats rejects train mode and multi-host topologies
    with pytest.raises(ValueError, match="mode == 'eval'"):
        compute_feature_stats(train_bundle, feature_key="features", axes=("time",))

    eval_opts = LoaderOptions(global_batch_size=4, mode="eval", num_workers=0)
    eval_bundle = load(
        source, None, spec, loader_options=eval_opts, topology=TopologySpec()
    )

    stats_all = compute_feature_stats(
        eval_bundle,
        feature_key="features",
        axes=("time",),
        cutpoint="device_frontend",
    )
    # Frontend scales features by 2.0; 10 valid examples * 3 time frames = 30 observations per freq bin (4)
    assert set(stats_all.keys()) == {"all"}
    assert stats_all["all"]["count"] == 30
    assert stats_all["all"]["mean"].shape == (4,)
    expected_all = np.stack([source[i]["features"] * 2.0 for i in range(10)], axis=0)
    np.testing.assert_allclose(
        stats_all["all"]["mean"], expected_all.mean(axis=(0, 1)), atol=1e-5
    )
    np.testing.assert_allclose(
        stats_all["all"]["std"], expected_all.std(axis=(0, 1)), atol=1e-5
    )

    stats_grouped = compute_feature_stats(
        eval_bundle,
        feature_key="features",
        axes=("time",),
        groupby="device",
        cutpoint="device_frontend",
    )
    assert set(stats_grouped.keys()) == {"devA", "devB"}
    assert stats_grouped["devA"]["count"] == 15
    assert stats_grouped["devB"]["count"] == 15
    expected_a = np.stack(
        [source[i]["features"] * 2.0 for i in range(0, 10, 2)], axis=0
    )
    np.testing.assert_allclose(
        stats_grouped["devA"]["mean"], expected_a.mean(axis=(0, 1)), atol=1e-5
    )

    # Check smooth_labels and require_key directly
    y = smooth_labels(
        jnp.array([0, 2], dtype=jnp.int32), num_classes=4, label_smoothing=0.2
    )
    assert y.shape == (2, 4) and y.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(y).sum(axis=-1), [1.0, 1.0], atol=1e-6)
    with pytest.raises(ValueError, match="OpA"):
        require_key(None, ["OpA", "OpB"])
    assert not np.array_equal(
        _key_bits(fold_batch_key(jax.random.key(0), 0, 0, 0, shard_id=0, op_index=0)),
        _key_bits(fold_batch_key(jax.random.key(0), 0, 0, 0, shard_id=1, op_index=0)),
    )
    assert isinstance(eval_bundle.device_transform, DeviceStage)
    assert "PipelineBundle" in eval_bundle.describe()


@dataclass(frozen=True)
class _UniformDrawOp:
    """Device op writing one per-sample uniform draw from its folded key."""

    name: str
    is_stochastic: bool = True
    cutpoint: str | None = None
    scope: str = "per_sample"

    def __call__(self, batch: dict[str, Any], key: jax.Array | None) -> dict[str, Any]:
        out = dict(batch)
        if self.is_stochastic:
            out[self.name] = jax.vmap(lambda k: jax.random.uniform(k, ()))(key)
        return out


def test_device_stage_cutpoint_suffix_preserves_full_pipeline_op_index() -> None:
    stage = DeviceStage(
        (
            _UniformDrawOp("head"),
            _UniformDrawOp("frontend", is_stochastic=False, cutpoint="device_frontend"),
            _UniformDrawOp("tail"),
        )
    )
    batch = {"global_record_index": jnp.arange(4, dtype=jnp.int32)}
    key = jax.random.key(7)

    suffix = stage.suffix_after("device_frontend")
    assert suffix.op_index_offset == 2
    assert stage.prefix_through("device_frontend").op_index_offset == 0

    full = stage(batch, key)
    cached = stage.prefix_through("device_frontend")(batch, key)
    resumed = suffix(cached, key)
    np.testing.assert_array_equal(np.asarray(resumed["tail"]), np.asarray(full["tail"]))

    # Without the offset the tail op would draw from op_index 0's stream instead.
    unshifted = DeviceStage(suffix.ops)(cached, key)
    assert not np.array_equal(np.asarray(unshifted["tail"]), np.asarray(full["tail"]))


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_two_process_jax_distributed_multihost_prefetch_and_sharding() -> None:
    """Spawn 2 local jax.distributed CPU processes (2 devices each, D=4) and verify global sharding."""
    port = _find_free_port()
    worker_code = f"""
import json
import os
import sys
sys.path.insert(0, {os.fspath(REPO_ROOT / "tests")!r})
import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from justdata.core.specs import LoaderOptions
from justdata.jax import load, topology_from_jax
from loader_harness import SyntheticV2Spec, make_synthetic_record_source

pid = int(os.environ["JUSTDATA_TEST_PID"])
jax.distributed.initialize(
    coordinator_address="127.0.0.1:{port}",
    num_processes=2,
    process_id=pid,
)
try:
    mesh = Mesh(np.array(jax.devices()), ("data",))
    topo = topology_from_jax(mesh, data_axis="data", global_batch_size=8)
    assert topo.process_index == pid
    assert topo.process_count == 2
    assert topo.local_device_count == 2
    assert topo.effective_data_shards == 4
    assert topo.effective_dp_process_count == 2
    assert topo.effective_dp_process_index == pid

    source = make_synthetic_record_source(num_examples=10, feature_shape=(4, 4))
    spec = SyntheticV2Spec(feature_shape=(4, 4), enable_mix=True)
    options = LoaderOptions(
        global_batch_size=8,
        mode="train",
        seed=5,
        num_workers=0,
        drop_remainder=False,
    )
    bundle = load(source, None, spec, loader_options=options, topology=topo)
    assert bundle.cardinality == 2

    # Multi-host sharding=None must raise ValueError
    try:
        bundle.iter_device(sharding=None)
        raise AssertionError("Expected ValueError for sharding=None on multi-host")
    except ValueError:
        pass

    sharding = NamedSharding(mesh, P("data"))
    summary = []
    with bundle.iter_ready(sharding=sharding, prefetch=1) as it:
        for batch in it:
            assert batch["features"].shape == (8, 4, 4)
            assert batch["label"].shape == (8, 5)
            assert batch["epoch"].shape == ()
            local_shards = [
                np.asarray(s.data).tolist()
                for s in batch["global_record_index"].addressable_shards
            ]
            local_masks = [
                np.asarray(s.data).tolist()
                for s in batch["padding_mask"].addressable_shards
            ]
            summary.append({{"records": local_shards, "masks": local_masks}})
    print("RESULT:" + json.dumps(summary))
finally:
    jax.distributed.shutdown()
"""

    procs: list[subprocess.Popen[str]] = []
    for pid in (0, 1):
        env = dict(os.environ)
        env["JAX_PLATFORMS"] = "cpu"
        env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
        env["JUSTDATA_TEST_PID"] = str(pid)
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", worker_code],
                cwd=os.fspath(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )

    outputs: dict[int, list[dict[str, Any]]] = {}
    for pid, proc in enumerate(procs):
        stdout, stderr = proc.communicate(timeout=90)
        assert proc.returncode == 0, (
            f"Process {pid} failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )
        result_lines = [
            line for line in stdout.splitlines() if line.startswith("RESULT:")
        ]
        assert result_lines, (
            f"Process {pid} emitted no RESULT line:\n{stdout}\n{stderr}"
        )
        outputs[pid] = json.loads(result_lines[-1].removeprefix("RESULT:"))

    # Both processes saw 2 global batches; combined valid rows across both hosts == 10 (N)
    assert len(outputs[0]) == 2 and len(outputs[1]) == 2
    total_valid = 0
    seen_records: list[int] = []
    for b_idx in range(2):
        for pid in (0, 1):
            for rec_shard, mask_shard in zip(
                outputs[pid][b_idx]["records"], outputs[pid][b_idx]["masks"]
            ):
                for rid, valid in zip(rec_shard, mask_shard):
                    if valid:
                        total_valid += 1
                        seen_records.append(rid)
                    else:
                        assert rid == -1
    assert total_valid == 10
    assert sorted(seen_records) == list(range(10))


def test_load_cache_device_frontend_inventory_sidecar_and_replay_epoch(
    tmp_path: Path,
) -> None:
    """Exercise load, device_frontend cache, load_inventory, sidecar tracking, and load_replay_epoch."""
    source = make_synthetic_record_source(num_examples=10, feature_shape=(3, 4))
    spec = SyntheticV2Spec(
        feature_shape=(3, 4),
        include_frontend_cutpoint=True,
        layout="btf",
    )
    topo = TopologySpec()

    # 1. device_frontend CachePolicy builds Arrow IPC v2 cache and survives downstream spec changes
    cache_dir = tmp_path / "frontend_cache"
    policy = CachePolicy(
        cache_dir,
        cutpoint="device_frontend",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    opts = LoaderOptions(global_batch_size=4, mode="eval", num_workers=0)
    b1 = load(source, None, spec, loader_options=opts, topology=topo, cache=policy)
    b2 = load(
        source,
        None,
        spec.replace(enable_mix=True),
        loader_options=opts,
        topology=topo,
        cache=policy,
    )
    assert (
        b1.config.to_dict()["cache"]["fingerprint"]
        == b2.config.to_dict()["cache"]["fingerprint"]
    )
    with b1.iter_ready(prefetch=0) as it1, b2.iter_ready(prefetch=0) as it2:
        batches1 = list(it1)
        batches2 = list(it2)
    assert len(batches1) == len(batches2) == 3
    for a, b in zip(batches1, batches2):
        np.testing.assert_allclose(np.asarray(a["features"]), np.asarray(b["features"]))

    # 2. metadata_mode="full" allowed on iter_host, rejected on iter_device/iter_ready
    full_opts = LoaderOptions(
        global_batch_size=4, mode="eval", num_workers=0, metadata_mode="full"
    )
    full_bundle = load(source, None, spec, loader_options=full_opts, topology=topo)
    with full_bundle.iter_host() as host_it:
        host_batch = next(host_it)
        assert "metadata" in host_batch
    with pytest.raises(ValueError, match="metadata_mode='full'"):
        full_bundle.iter_device(prefetch=0)
    with pytest.raises(ValueError, match="metadata_mode='full'"):
        full_bundle.iter_ready(prefetch=0)

    # 3. Stochastic freeze cache binds to epoch=0 and rejects epoch != 0
    stoch_spec = SyntheticV2Spec(feature_shape=(3, 4), stochastic_host=True)
    freeze_policy = CachePolicy(
        tmp_path / "freeze_cache",
        cutpoint="host_ready",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
        allow_stochastic_freeze=True,
    )
    train_opts = LoaderOptions(
        global_batch_size=4, mode="train", seed=11, num_workers=0, drop_remainder=False
    )
    frozen_bundle = load(
        source,
        None,
        stoch_spec,
        loader_options=train_opts,
        topology=topo,
        cache=freeze_policy,
    )
    with frozen_bundle.iter_ready(epoch=0, prefetch=0) as it0:
        assert len(list(it0)) == 3
    with pytest.raises(ValueError, match="epoch 0"):
        frozen_bundle.iter_ready(epoch=1, prefetch=0)

    # 4. AdmittedInventory rejects pre_filter in load and loads cleanly via load_inventory
    inv_records = [
        InventoryRecord(
            record_id=f"rec-{i}",
            metadata={"example_id": f"rec-{i}", "device": "a" if i % 2 == 0 else "b"},
        )
        for i in range(6)
    ]

    def _reader(
        _payloads: dict[str, bytes], metadata: dict[str, Any]
    ) -> dict[str, Any]:
        idx = int(str(metadata["example_id"]).split("-")[1])
        return {
            "features": np.full((3, 4), float(idx + 1), dtype=np.float32),
            "label": np.int32(idx % 5),
            "metadata": dict(metadata),
        }

    admitted = admit_inventory(
        {"src": InventorySource(splits={"train": inv_records}, reader=_reader)},
        {"src": ["train"]},
        inventory_id="inv-v2-test",
        snapshot_dir=tmp_path / "inv_snapshot",
        output_signature=BatchSchema(
            {
                "features": ArraySpec((3, 4), "float32"),
                "label": ArraySpec((), "int32"),
                "metadata": BatchSchema({"device": ArraySpec((), "string")}),
            }
        ),
    )
    with pytest.raises(ValueError, match="pre_filter"):
        load(
            admitted,
            None,
            spec,
            loader_options=opts,
            topology=topo,
            pre_filter=filter_by_metadata(device="a"),
        )
    inv_bundle = load_inventory(admitted, spec, loader_options=opts, topology=topo)
    assert inv_bundle.cardinality == 2

    # 5. Mutable sidecar updates via iter_device without D2H stall
    sidecar_path = tmp_path / "sidecar.jsonl"
    sidecar = MetadataSidecar(path=sidecar_path, policy="create")
    sc_bundle = load(
        source, None, spec, loader_options=opts, topology=topo, sidecar=sidecar
    )
    with sc_bundle.iter_device(prefetch=1) as dev_it:
        _ = list(dev_it)
    assert len(sidecar.records) == 10
    assert sidecar_path.is_file()

    # 6. load_replay_epoch: cursor resume, remaining_examples, and error rejections
    with pytest.raises(ReplayError) as exc_freeze:
        load_replay_epoch(
            source,
            None,
            stoch_spec,
            loader_options=train_opts,
            epoch=0,
            topology=topo,
            cache=freeze_policy,
        )
    assert exc_freeze.value.status == "unsupported_replay"
    assert exc_freeze.value.reason == "stochastic_cache_freeze"

    mutable_sc = MetadataSidecar()
    with pytest.raises(ReplayError) as exc_sc:
        load_replay_epoch(
            source,
            None,
            spec,
            loader_options=train_opts,
            epoch=0,
            topology=topo,
            sidecar=mutable_sc,
        )
    assert exc_sc.value.status == "unsupported_replay"
    assert exc_sc.value.reason == "streaming_sidecar"

    replay_spec = SyntheticV2Spec(
        feature_shape=(3, 4), stochastic_device_sample=True, enable_mix=True
    )
    ep = load_replay_epoch(
        source,
        None,
        replay_spec,
        loader_options=train_opts,
        epoch=2,
        topology=topo,
    )
    assert ep.remaining_batches == 3
    assert ep.remaining_examples == 10
    with ep.bundle.iter_ready(prefetch=0) as full_it:
        full_batches = list(full_it)

    with pytest.raises(ReplayError) as exc_ep:
        ep.bundle.iter_ready(epoch=3, prefetch=0)
    assert exc_ep.value.reason == "epoch_mismatch"

    saved_state = ep.state.with_next_batch(1)
    resumed = load_replay_epoch(
        source,
        None,
        replay_spec,
        loader_options=train_opts,
        epoch=2,
        state=saved_state,
        topology=topo,
    )
    assert resumed.bundle.cardinality == 3
    assert resumed.remaining_batches == 2
    assert resumed.remaining_examples == 6
    with resumed.bundle.iter_ready(prefetch=0) as res_it:
        resumed_batches = list(res_it)
    assert len(resumed_batches) == 2
    assert int(resumed_batches[0]["batch_index"]) == 1
    assert int(resumed_batches[1]["batch_index"]) == 2
    for expected_b, actual_b in zip(full_batches[1:], resumed_batches):
        np.testing.assert_array_equal(
            np.asarray(expected_b["features"]), np.asarray(actual_b["features"])
        )
        np.testing.assert_array_equal(
            np.asarray(expected_b["label"]), np.asarray(actual_b["label"])
        )


def test_sidecar_view_records_and_immutable_validation_on_iter_device_and_ready(
    tmp_path: Path,
) -> None:
    """Verify view_descriptors populate view_records and immutable sidecars validate on device/ready."""
    source = make_synthetic_record_source(num_examples=6, feature_shape=(3, 4))
    view_spec = SyntheticV2Spec(
        feature_shape=(3, 4),
        view_descriptors=(
            (("corruption", "gaussian_noise"), ("severity", 2), ("domain", "waveform")),
        ),
    )
    opts = LoaderOptions(global_batch_size=4, mode="eval", num_workers=0)
    topo = TopologySpec()

    # (a) Mutable sidecar with non-empty view_descriptors populates view_records on iter_device & iter_ready
    dev_sc_path = tmp_path / "dev_views.jsonl"
    dev_sidecar = MetadataSidecar(path=dev_sc_path, policy="create")
    dev_bundle = load(
        source, None, view_spec, loader_options=opts, topology=topo, sidecar=dev_sidecar
    )
    with dev_bundle.iter_device(prefetch=1) as dev_it:
        _ = list(dev_it)
    assert len(dev_sidecar.records) == 6
    assert len(dev_sidecar.view_records) == 6
    expected_view = {
        "corruption": "gaussian_noise",
        "severity": 2,
        "domain": "waveform",
    }
    assert all(v == expected_view for v in dev_sidecar.view_records.values())
    assert dev_sc_path.is_file()

    ready_sidecar = MetadataSidecar()
    ready_bundle = load(
        source,
        None,
        view_spec,
        loader_options=opts,
        topology=topo,
        sidecar=ready_sidecar,
    )
    with ready_bundle.iter_ready(prefetch=1) as ready_it:
        _ = list(ready_it)
    assert len(ready_sidecar.records) == 6
    assert len(ready_sidecar.view_records) == 6
    assert all(v == expected_view for v in ready_sidecar.view_records.values())

    # (b) Immutable sidecar validates missing and conflicting records on iter_device & iter_ready
    plain_spec = SyntheticV2Spec(feature_shape=(3, 4))
    all_meta = [source.get_record_metadata(i) for i in range(len(source))]

    valid_immutable = MetadataSidecar.from_metadata(all_meta)
    valid_bundle = load(
        source,
        None,
        plain_spec,
        loader_options=opts,
        topology=topo,
        sidecar=valid_immutable,
    )
    with valid_bundle.iter_device(prefetch=1) as it_ok:
        assert len(list(it_ok)) == 2
    with valid_bundle.iter_ready(prefetch=1) as it_ok_ready:
        assert len(list(it_ok_ready)) == 2

    missing_immutable = MetadataSidecar.from_metadata(all_meta[:-1])
    missing_bundle = load(
        source,
        None,
        plain_spec,
        loader_options=opts,
        topology=topo,
        sidecar=missing_immutable,
    )
    with pytest.raises(ValueError, match="Unknown sidecar ID"):
        with missing_bundle.iter_device(prefetch=1) as it_missing:
            _ = list(it_missing)
    with pytest.raises(ValueError, match="Unknown sidecar ID"):
        with missing_bundle.iter_ready(prefetch=1) as it_missing_ready:
            _ = list(it_missing_ready)

    conflicting_meta = [dict(m) for m in all_meta]
    conflicting_meta[0]["device"] = "wrong-device"
    conflicting_immutable = MetadataSidecar.from_metadata(conflicting_meta)
    conflicting_bundle = load(
        source,
        None,
        plain_spec,
        loader_options=opts,
        topology=topo,
        sidecar=conflicting_immutable,
    )
    with pytest.raises(ValueError, match="Conflicting metadata"):
        with conflicting_bundle.iter_device(prefetch=1) as it_conflict:
            _ = list(it_conflict)
    with pytest.raises(ValueError, match="Conflicting metadata"):
        with conflicting_bundle.iter_ready(prefetch=1) as it_conflict_ready:
            _ = list(it_conflict_ready)


def test_resolve_device_sharding_requires_named_sharding_on_multihost() -> None:
    """Multi-host topologies must reject non-NamedSharding even when shard counts match."""
    single_sharding = make_single_device_sharding(jax.local_devices()[0])
    multihost_topo = TopologySpec(
        process_index=0,
        process_count=2,
        local_device_count=1,
        data_shards=1,
        dp_process_index=0,
        dp_process_count=1,
    )

    with pytest.raises(ValueError, match="NamedSharding"):
        resolve_device_sharding(single_sharding, multihost_topo)

    source = make_synthetic_record_source(num_examples=4, feature_shape=(2, 2))
    spec = SyntheticV2Spec(feature_shape=(2, 2))
    opts = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    bundle = load(source, None, spec, loader_options=opts, topology=multihost_topo)
    with pytest.raises(ValueError, match="NamedSharding"):
        bundle.iter_device(sharding=single_sharding, prefetch=0)


def test_materialize_device_cache_cutpoint_none_topology_invalid_path_and_post_lock_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify materialize_device_cache supports cutpoint=None, builds per-host multi-host caches, maps invalid_path, and re-checks post-lock."""
    import justdata.jax.etl as etl_mod

    source = make_synthetic_record_source(num_examples=5, feature_shape=(3, 4))
    spec = SyntheticV2Spec(
        feature_shape=(3, 4),
        host_scale=1.5,
        include_frontend_cutpoint=True,
    )
    plan = spec.compile("eval")
    opts = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    topo = TopologySpec()
    fp = "a" * 64

    # 1. resolved_cutpoint=None materializes the full DeviceStage cleanly.
    full_dir = tmp_path / "full_device_cache"
    full_policy = CachePolicy(
        full_dir,
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    with materialize_device_cache(
        source,
        plan,
        full_policy,
        resolved_cutpoint=None,
        fingerprint=fp,
        loader_options=opts,
        topology=topo,
    ) as store:
        assert len(store) == 5
        for idx in range(5):
            # host_scale=1.5 followed by _FrontendOp scale=2.0 -> 3.0x
            np.testing.assert_allclose(
                store[idx]["features"],
                source[idx]["features"] * np.float32(3.0),
                atol=1e-5,
            )

    # 2. A multi-host process builds the full cache on its own node-local path.
    with materialize_device_cache(
        source,
        plan,
        CachePolicy(
            tmp_path / "node_local_device_cache",
            max_bytes=16 * 1024 * 1024,
            max_examples=100,
        ),
        resolved_cutpoint="device_frontend",
        fingerprint=fp,
        loader_options=opts,
        topology=TopologySpec(process_index=1, process_count=2),
    ) as node_store:
        assert len(node_store) == 5
        for idx in range(5):
            np.testing.assert_allclose(
                node_store[idx]["features"],
                source[idx]["features"] * np.float32(3.0),
                atol=1e-5,
            )

    # 3. Missing parent directory translates StorageError("invalid_path") -> CacheError("invalid_path").
    missing_parent_policy = CachePolicy(
        tmp_path / "does_not_exist" / "cache",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    with pytest.raises(CacheError) as path_err:
        materialize_device_cache(
            source,
            plan,
            missing_parent_policy,
            resolved_cutpoint="device_frontend",
            fingerprint=fp,
            loader_options=opts,
            topology=topo,
        )
    assert path_err.value.code == "invalid_path"

    # 3b. Lock contention translates StorageError("concurrent_build") with single-host diagnostic.
    from filelock import FileLock

    contended_dir = tmp_path / "contended_device_cache"
    contended_policy = CachePolicy(
        contended_dir,
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    with FileLock(f"{contended_dir.absolute()}.lock", timeout=0):
        with pytest.raises(
            CacheError, match="Another writer currently holds the cache lock for"
        ) as lock_err:
            materialize_device_cache(
                source,
                plan,
                contended_policy,
                resolved_cutpoint="device_frontend",
                fingerprint=fp,
                loader_options=opts,
                topology=topo,
            )
    assert lock_err.value.code == "concurrent_multihost_build"

    # 4. Post-lock cache-hit re-check returns existing store without reading source.
    class _FailOnReadSource:
        def __len__(self) -> int:
            return len(source)

        def __getitem__(self, index: int) -> dict[str, Any]:
            raise AssertionError(
                f"source[{index}] must not be read on post-lock cache hit"
            )

        def source_digest(self) -> str:
            return source.source_digest()

        def get_record_metadata(self, index: int) -> Any:
            return source.get_record_metadata(index)

    real_open = etl_mod.open_cached_store
    calls = {"n": 0}

    def _miss_then_hit(policy: CachePolicy, *, expected_fingerprint: str) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return real_open(policy, expected_fingerprint=expected_fingerprint)

    monkeypatch.setattr(etl_mod, "open_cached_store", _miss_then_hit)
    with materialize_device_cache(
        _FailOnReadSource(),
        plan,
        full_policy,
        resolved_cutpoint=None,
        fingerprint=fp,
        loader_options=opts,
        topology=topo,
    ) as reused:
        assert calls["n"] == 2
        assert len(reused) == 5
    assert not list(tmp_path.glob(f".{full_dir.name}.tmp.*"))


def test_admitted_inventory_prefilter_rejected_through_concat_and_indexed_wrappers(
    tmp_path: Path,
) -> None:
    """pre_filter must be rejected when an AdmittedInventory is wrapped in Concat/IndexedRecordSource."""
    from justdata.core.engine import ConcatRecordSource, IndexedRecordSource

    inv_records = [
        InventoryRecord(
            record_id=f"wrap-{i}",
            metadata={"example_id": f"wrap-{i}", "device": "a" if i % 2 == 0 else "b"},
        )
        for i in range(4)
    ]

    def _reader(
        _payloads: dict[str, bytes], metadata: dict[str, Any]
    ) -> dict[str, Any]:
        idx = int(str(metadata["example_id"]).split("-")[1])
        return {
            "features": np.full((3, 4), float(idx + 1), dtype=np.float32),
            "label": np.int32(idx % 5),
            "metadata": dict(metadata),
        }

    admitted = admit_inventory(
        {"src": InventorySource(splits={"train": inv_records}, reader=_reader)},
        {"src": ["train"]},
        inventory_id="wrapped-inv-test",
        snapshot_dir=tmp_path / "wrapped_inv",
        output_signature=BatchSchema(
            {
                "features": ArraySpec((3, 4), "float32"),
                "label": ArraySpec((), "int32"),
                "metadata": BatchSchema({"device": ArraySpec((), "string")}),
            }
        ),
    )
    plain = make_synthetic_record_source(num_examples=4, feature_shape=(3, 4))
    spec = SyntheticV2Spec(feature_shape=(3, 4))
    opts = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    topo = TopologySpec()
    flt = filter_by_metadata(device="a")

    try:
        concat_src = ConcatRecordSource([admitted, plain])
        indexed_src = IndexedRecordSource(
            admitted,
            np.array([0, 1], dtype=np.int64),
            pre_filter_digest="b" * 64,
        )
        nested_src = ConcatRecordSource([plain, indexed_src])

        for wrapped in (concat_src, indexed_src, nested_src):
            with pytest.raises(ValueError, match="pre_filter"):
                load(
                    wrapped,
                    None,
                    spec,
                    loader_options=opts,
                    topology=topo,
                    pre_filter=flt,
                )

        # load_inventory still requires a direct AdmittedInventory (not a wrapper).
        with pytest.raises(TypeError, match="AdmittedInventory"):
            load_inventory(
                concat_src,  # type: ignore[arg-type]
                spec,
                loader_options=opts,
                topology=topo,
            )
    finally:
        admitted.close()


def test_host_cache_fingerprint_ignores_jax_version_while_device_frontend_tracks_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-only caches exclude 'jax' from upstream_backend_versions; device_frontend includes it."""
    import justdata.jax.loader as loader_mod

    real_collect = loader_mod.collect_backend_versions
    jax_ver = {"value": "0.12.1"}

    def _patched_versions(extra: Any = None) -> dict[str, str]:
        versions = real_collect(extra)
        versions["jax"] = jax_ver["value"]
        return dict(sorted(versions.items()))

    monkeypatch.setattr(loader_mod, "collect_backend_versions", _patched_versions)

    source = make_synthetic_record_source(num_examples=4, feature_shape=(3, 4))
    spec = SyntheticV2Spec(
        feature_shape=(3, 4),
        host_scale=2.0,
        include_frontend_cutpoint=True,
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    topo = TopologySpec()

    for cutpoint in ("host_preprocessed", "host_ready"):
        jax_ver["value"] = "0.12.1"
        policy = CachePolicy(
            tmp_path / f"cache_{cutpoint}",
            cutpoint=cutpoint,
            max_bytes=16 * 1024 * 1024,
            max_examples=100,
        )
        b_old = load(
            source, None, spec, loader_options=opts, topology=topo, cache=policy
        )
        jax_ver["value"] = "99.0.0"
        b_new = load(
            source, None, spec, loader_options=opts, topology=topo, cache=policy
        )
        assert (
            b_old.config.to_dict()["cache"]["fingerprint"]
            == b_new.config.to_dict()["cache"]["fingerprint"]
        )

    jax_ver["value"] = "0.12.1"
    fe_policy = CachePolicy(
        tmp_path / "cache_device_frontend",
        cutpoint="device_frontend",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    load(source, None, spec, loader_options=opts, topology=topo, cache=fe_policy)
    jax_ver["value"] = "99.0.0"
    with pytest.raises(CacheError) as err:
        load(source, None, spec, loader_options=opts, topology=topo, cache=fe_policy)
    assert err.value.code == "incompatible"


def test_xla_single_compilation_across_batches_and_sentinel_tail() -> None:
    """Verify jax.jit(bundle.device_transform) and bundle.iter_ready() compile exactly once across batches and sentinel tails."""
    if not require_4_devices(
        __file__, "test_xla_single_compilation_across_batches_and_sentinel_tail"
    ):
        return

    topo = topology_from_jax()
    source = make_synthetic_record_source(num_examples=18, feature_shape=(4, 4))

    # 18 examples with global_batch_size=8 -> 3 batches per epoch: [8 valid, 8 valid, 2 valid + 6 sentinel].
    stoch_spec = SyntheticV2Spec(
        feature_shape=(4, 4),
        stochastic_device_sample=True,
        enable_mix=True,
    )
    train_opts = LoaderOptions(
        global_batch_size=8,
        mode="train",
        seed=13,
        num_workers=1,
        drop_remainder=False,
    )
    stoch_bundle = load(
        source, None, stoch_spec, loader_options=train_opts, topology=topo
    )
    assert stoch_bundle.cardinality == 3

    # (a) Explicit jax.jit(bundle.device_transform) compiles once across 2 epochs (6 batches incl. 2 sentinel tails).
    trace_calls = {"count": 0}

    @jax.jit
    def _traced_step(batch: dict[str, Any], key: jax.Array) -> dict[str, Any]:
        trace_calls["count"] += 1
        return stoch_bundle.device_transform(batch, key)

    jitted_direct = jax.jit(stoch_bundle.device_transform)

    seen_batches = 0
    seen_padded_tails = 0
    for ep in (0, 1):
        with stoch_bundle.iter_device(prefetch=1, epoch=ep) as dev_it:
            for dev_batch in dev_it:
                out_a = _traced_step(dev_batch, stoch_bundle.run_key)
                out_b = jitted_direct(dev_batch, stoch_bundle.run_key)
                np.testing.assert_array_equal(
                    np.asarray(out_a["features"]), np.asarray(out_b["features"])
                )
                mask = np.asarray(dev_batch["padding_mask"])
                if np.any(~mask):
                    seen_padded_tails += 1
                seen_batches += 1

    assert seen_batches == 6
    assert seen_padded_tails == 2
    assert trace_calls["count"] == 1
    assert jitted_direct._cache_size() == 1

    # (b) Stochastic bundle.iter_ready() (num_workers=1 -> is_jitted=True) compiles exactly once.
    with stoch_bundle.iter_ready(prefetch=1, epoch=0) as ready_it:
        assert ready_it.is_jitted is True
        ready_batches = list(ready_it)
        assert len(ready_batches) == 3
        tail_mask = np.asarray(ready_batches[-1]["padding_mask"])
        assert np.any(tail_mask) and np.any(~tail_mask)
        assert ready_it._compiled_with_key._cache_size() == 1

    # (c) Deterministic bundle.iter_ready() (key=None path) also compiles exactly once.
    det_spec = SyntheticV2Spec(feature_shape=(4, 4), include_frontend_cutpoint=True)
    eval_opts = LoaderOptions(
        global_batch_size=8,
        mode="eval",
        seed=0,
        num_workers=1,
        drop_remainder=False,
    )
    det_bundle = load(source, None, det_spec, loader_options=eval_opts, topology=topo)
    with det_bundle.iter_ready(prefetch=1, epoch=0) as det_ready_it:
        assert det_ready_it.is_jitted is True
        det_batches = list(det_ready_it)
        assert len(det_batches) == 3
        det_tail_mask = np.asarray(det_batches[-1]["padding_mask"])
        assert np.any(det_tail_mask) and np.any(~det_tail_mask)
        assert det_ready_it._compiled._cache_size() == 1
