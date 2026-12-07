"""Tests for committed-batch v2 replay state contracts (justdata.replay.v2)."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
import json
from pathlib import Path
import pickle
from types import MappingProxyType

import numpy as np
import pytest

import justdata
from justdata.core.cache import CachePolicy
from justdata.core.filters import filter_by_metadata
from justdata.core.inventory import (
    InventoryRecord,
    InventorySource,
    admit_inventory,
    open_inventory,
)
from justdata.core.metadata import MetadataSidecar, stable_int64_hash
from justdata.core.protocols import ArraySpec, get_source_provenance
from justdata.core.replay import (
    REPLAY_SCHEMA_V2,
    ReplayError,
    ReplayState,
    canonical_source_digest,
    collect_backend_versions,
    collect_source_backend_versions,
    count_real_examples,
)
from justdata.core.specs import LoaderOptions, TopologySpec
from loader_harness import (
    CountingRecordSource,
    InMemoryRecordSource,
    SyntheticV2Spec,
    make_synthetic_record_source,
)


def _sample_state(**overrides) -> ReplayState:
    base = {
        "schema": REPLAY_SCHEMA_V2,
        "source_digest": canonical_source_digest("a" * 64, "b" * 64),
        "config_digest": "c" * 64,
        "run_seed": 17,
        "epoch": 2,
        "view": 1,
        "global_batch_size": 8,
        "drop_remainder": True,
        "total_batches": 10,
        "next_batch": 0,
        "mixing_scope": "per_device",
        "data_shards": 4,
        "backend_versions": {
            "python": "3.12.16",
            "numpy": "2.0.0",
            "justdata": "2.0.0",
        },
    }
    base.update(overrides)
    return ReplayState(**base)


def test_replay_state_v2_roundtrip_and_immutable_sorted_backend_versions() -> None:
    state = _sample_state(
        backend_versions={
            "z_lib": "1.0",
            "a_lib": "2.0",
            "python": "3.12.16",
        }
    )
    assert isinstance(state.backend_versions, MappingProxyType)
    assert list(state.backend_versions.keys()) == ["a_lib", "python", "z_lib"]
    with pytest.raises(TypeError):
        state.backend_versions["a_lib"] = "3.0"  # type: ignore[invalid-assignment]

    advanced = state.with_next_batch(4)
    assert advanced.next_batch == 4
    assert state.next_batch == 0

    encoded = advanced.to_json()
    decoded = ReplayState.from_json(encoded)
    assert decoded == advanced
    assert ReplayState.from_dict(advanced.to_dict()) == advanced
    for protocol in (0, pickle.HIGHEST_PROTOCOL):
        unpickled = pickle.loads(pickle.dumps(advanced, protocol=protocol))
        assert unpickled == advanced
        assert isinstance(unpickled.backend_versions, MappingProxyType)
    assert json.loads(encoded)["schema"] == "justdata.replay.v2"
    assert list(json.loads(encoded)["backend_versions"].keys()) == [
        "a_lib",
        "python",
        "z_lib",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": "justdata.replay.v1"},
        {
            "schema": "justdata.replay.v1",
            "inventory_digest": "0" * 64,
            "tensorflow_version": "2.18.1",
        },
        {
            "schema": "justdata.replay.v1",
            "inventory_digest": "0" * 64,
            "config_digest": "1" * 64,
            "run_seed": 0,
            "epoch": 0,
            "view": 0,
            "batch_size": 4,
            "drop_remainder": False,
            "total_batches": 2,
            "next_batch": 0,
            "python_version": "3.12.0",
            "tensorflow_version": "2.18.1",
            "justdata_version": "1.7.0",
        },
    ],
    ids=["minimal-v1", "partial-v1", "complete-v1"],
)
def test_replay_v1_rejected_before_key_set_validation(payload: dict) -> None:
    with pytest.raises(ReplayError) as dict_err:
        ReplayState.from_dict(payload)
    assert dict_err.value.status == "incompatible_replay"
    assert dict_err.value.reason == "unsupported_v1_format"
    assert str(dict_err.value) == "v1 replay state is not supported in v2.0."

    with pytest.raises(ReplayError) as json_err:
        ReplayState.from_json(json.dumps(payload))
    assert json_err.value.status == "incompatible_replay"
    assert json_err.value.reason == "unsupported_v1_format"
    assert str(json_err.value) == "v1 replay state is not supported in v2.0."


def test_with_next_batch_enforces_monotonic_bounds() -> None:
    state = _sample_state(total_batches=5, next_batch=2)
    assert state.with_next_batch(2).next_batch == 2
    assert state.with_next_batch(5).next_batch == 5

    for invalid in (-1, 1, 6, True, "3"):
        with pytest.raises(ReplayError) as err:
            state.with_next_batch(invalid)  # type: ignore[arg-type]
        assert err.value.status == "invalid_replay_cursor"
        assert err.value.reason == "batch_position"


@pytest.mark.parametrize(
    ("field", "changed_value"),
    [
        ("source_digest", "d" * 64),
        ("config_digest", "e" * 64),
        ("run_seed", 18),
        ("epoch", 3),
        ("view", 2),
        ("global_batch_size", 16),
        ("drop_remainder", False),
        ("total_batches", 11),
        ("mixing_scope", "global"),
        ("data_shards", 8),
        (
            "backend_versions",
            {"python": "3.13.0", "numpy": "2.0.0", "justdata": "2.0.0"},
        ),
    ],
)
def test_validate_compatible_requires_exact_match_except_next_batch(
    field: str, changed_value
) -> None:
    baseline = _sample_state(next_batch=0)
    resumed = baseline.with_next_batch(3)
    baseline.validate_compatible(resumed)

    altered = _sample_state(**{field: changed_value})
    with pytest.raises(ReplayError) as err:
        baseline.validate_compatible(altered)
    assert err.value.status == "incompatible_replay"
    assert err.value.reason == "state_mismatch"
    assert field in str(err.value)


def test_replay_state_format_validation_errors() -> None:
    # Unknown schema
    with pytest.raises(ReplayError) as err:
        _sample_state(schema="justdata.replay.v99")
    assert (err.value.status, err.value.reason) == ("incompatible_replay", "schema")

    # Bad hex digest
    with pytest.raises(ReplayError) as err:
        _sample_state(source_digest="not-a-sha256")
    assert err.value.reason == "state_format"

    # Non-positive batch size / data_shards or cursor past total_batches
    for bad in (
        {"global_batch_size": 0},
        {"data_shards": 0},
        {"next_batch": 11, "total_batches": 10},
        {"mixing_scope": "invalid"},
        {"backend_versions": {}},
        {"drop_remainder": 1},
    ):
        with pytest.raises(ReplayError):
            _sample_state(**bad)

    # Missing fields or bad JSON
    with pytest.raises(ReplayError) as err:
        ReplayState.from_dict({"schema": REPLAY_SCHEMA_V2})
    assert err.value.reason == "state_format"
    with pytest.raises(ReplayError) as err:
        ReplayState.from_json("{invalid json")
    assert err.value.reason == "state_format"


def test_canonical_source_digest_and_backend_versions_and_count_real_examples() -> None:
    d_none = canonical_source_digest("src-v1", None)
    d_filt = canonical_source_digest("src-v1", "flt-v1")
    d_other = canonical_source_digest("src-v2", None)
    assert len(d_none) == len(d_filt) == 64
    assert len({d_none, d_filt, d_other}) == 3

    versions = collect_backend_versions({"pillow": "12.2.0"})
    assert "python" in versions
    assert "numpy" in versions
    assert "justdata" in versions
    assert versions["pillow"] == "12.2.0"

    assert set(collect_backend_versions()) == {
        "python",
        "grain",
        "numpy",
        "jax",
        "pyarrow",
        "justdata",
    }

    assert count_real_examples({"padding_mask": np.array([True, False, True])}) == 2
    assert count_real_examples({"padding_mask": np.array([False, False])}) == 0
    assert count_real_examples({"padding_mask": np.array([], dtype=np.bool_)}) == 0
    assert type(count_real_examples({"padding_mask": [True, True]})) is int
    with pytest.raises(KeyError):
        count_real_examples({})


def test_collect_backend_versions_raises_when_core_backend_metadata_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import justdata.core.replay as replay_mod

    real_version = replay_mod.package_version

    def _version_without_jax(name: str) -> str:
        if name == "jax":
            raise PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(replay_mod, "package_version", _version_without_jax)
    with pytest.raises(PackageNotFoundError):
        collect_backend_versions()


@pytest.mark.parametrize(
    "core_key", ["python", "grain", "numpy", "jax", "pyarrow", "justdata"]
)
def test_collect_backend_versions_rejects_extra_contradicting_core_key(
    core_key: str,
) -> None:
    with pytest.raises(ValueError, match=core_key):
        collect_backend_versions({core_key: "0"})
    core = collect_backend_versions()
    assert collect_backend_versions({core_key: core[core_key]}) == core


class _VersionedSource(InMemoryRecordSource):
    def __init__(self, versions: dict[str, str]) -> None:
        super().__init__(records=({"metadata": {"example_id": "v0"}},))
        object.__setattr__(self, "_versions", versions)

    def backend_versions(self) -> dict[str, str]:
        return self._versions


class _UnverifiedSource(InMemoryRecordSource):
    def source_digest(self) -> None:  # type: ignore[override]
        return None


def test_collect_source_backend_versions_merges_graph_and_rejects_conflicts() -> None:
    from justdata.core.engine import ConcatRecordSource

    datasets = _VersionedSource({"datasets": "4.5.0"})
    both = _VersionedSource({"datasets": "4.5.0", "array-record": "0.9.0"})
    plain = make_synthetic_record_source(num_examples=1)
    assert collect_source_backend_versions(
        ConcatRecordSource([datasets, plain, both])
    ) == {"array-record": "0.9.0", "datasets": "4.5.0"}
    assert collect_source_backend_versions(plain) == {}

    clash = ConcatRecordSource([datasets, _VersionedSource({"datasets": "5.0.0"})])
    with pytest.raises(ValueError, match="conflicting backend version for 'datasets'"):
        collect_source_backend_versions(clash)


def test_load_replay_epoch_rejects_unverified_source_provenance(
    tmp_path: Path,
) -> None:
    """Replay fails closed on unverified sources even when a cache is requested."""
    source = _UnverifiedSource(
        records=make_synthetic_record_source(num_examples=4).records
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    topo = TopologySpec()
    policy = CachePolicy(
        tmp_path / "cache", cutpoint="host_ready", max_bytes=1 << 20, max_examples=8
    )
    for cache in (None, policy):
        with pytest.raises(ReplayError) as err:
            justdata.load_replay_epoch(
                source,
                SyntheticV2Spec(),
                loader_options=opts,
                topology=topo,
                cache=cache,
            )
        assert (err.value.status, err.value.reason) == (
            "unsupported_replay",
            "unverified_source_provenance",
        )
    assert not (tmp_path / "cache").exists()


def test_load_replay_epoch_o1_cursor_resume_matches_full_epoch() -> None:
    base_source = make_synthetic_record_source(num_examples=10, name="replay")
    spec = SyntheticV2Spec(
        stochastic_host=True,
        stochastic_device_sample=True,
        enable_mix=True,
    )
    opts = LoaderOptions(
        global_batch_size=3,
        mode="train",
        seed=17,
        view=2,
        num_workers=0,
        drop_remainder=False,
    )
    topo = TopologySpec(process_index=0, process_count=1, local_device_count=1)

    counting = CountingRecordSource(base_source)
    full = justdata.load_replay_epoch(
        counting,
        spec,
        loader_options=opts,
        epoch=1,
        topology=topo,
    )
    assert full.bundle.cardinality == full.state.total_batches == 4
    assert full.remaining_batches == 4
    assert full.remaining_examples == 10
    with full.bundle.iter_ready() as it:
        expected = list(it)
    assert len(expected) == 4
    assert len(counting.read_indices) == 10
    assert [int(batch["batch_index"]) for batch in expected] == [0, 1, 2, 3]
    assert count_real_examples(expected[-1]) == 1

    # Resume from committed batch 2 using serialized JSON state.
    saved = ReplayState.from_json(full.state.with_next_batch(2).to_json())
    counting.read_indices.clear()
    resumed = justdata.load_replay_epoch(
        counting,
        spec,
        loader_options=opts,
        epoch=1,
        state=saved,
        topology=topo,
    )
    assert resumed.bundle.cardinality == 4
    assert resumed.remaining_batches == 2
    assert resumed.remaining_examples == 4
    assert resumed.state == saved

    with resumed.bundle.iter_ready() as it:
        actual = list(it)
    # O(1) seek must only read the 4 remaining real records, never the 6 skipped ones.
    assert len(counting.read_indices) == 4
    assert [int(batch["batch_index"]) for batch in actual] == [2, 3]
    assert count_real_examples(actual[-1]) == 1

    for resumed_batch, expected_batch in zip(actual, expected[2:], strict=True):
        np.testing.assert_array_equal(
            np.asarray(resumed_batch["global_record_index"]),
            np.asarray(expected_batch["global_record_index"]),
        )
        np.testing.assert_array_equal(
            np.asarray(resumed_batch["padding_mask"]),
            np.asarray(expected_batch["padding_mask"]),
        )
        np.testing.assert_array_equal(
            np.asarray(resumed_batch["features"]),
            np.asarray(expected_batch["features"]),
        )
        np.testing.assert_array_equal(
            np.asarray(resumed_batch["label"]),
            np.asarray(expected_batch["label"]),
        )

    # Exhausted epoch cursor returns 0 remaining batches/examples and empty iterator.
    completed = justdata.load_replay_epoch(
        counting,
        spec,
        loader_options=opts,
        epoch=1,
        state=saved.with_next_batch(4),
        topology=topo,
    )
    assert completed.remaining_batches == 0
    assert completed.remaining_examples == 0
    with completed.bundle.iter_host() as it:
        assert list(it) == []


@pytest.mark.parametrize(
    ("drop_remainder", "total_batches", "cursor_to_remaining"),
    [
        (True, 3, {0: (3, 9), 1: (2, 6), 2: (1, 3), 3: (0, 0)}),
        (False, 4, {0: (4, 10), 1: (3, 7), 2: (2, 4), 3: (1, 1), 4: (0, 0)}),
    ],
    ids=["drop_remainder=True", "drop_remainder=False"],
)
def test_load_replay_epoch_remaining_examples_under_drop_remainder(
    drop_remainder: bool,
    total_batches: int,
    cursor_to_remaining: dict[int, tuple[int, int]],
) -> None:
    source = make_synthetic_record_source(num_examples=10, name="rem")
    spec = SyntheticV2Spec()
    opts = LoaderOptions(
        global_batch_size=3,
        mode="train",
        seed=5,
        num_workers=0,
        drop_remainder=drop_remainder,
    )
    topo = TopologySpec(process_index=0, process_count=1, local_device_count=1)
    initial = justdata.load_replay_epoch(
        source, spec, loader_options=opts, epoch=0, topology=topo
    )
    assert initial.state.total_batches == total_batches

    for cursor, (exp_batches, exp_examples) in cursor_to_remaining.items():
        resumed = justdata.load_replay_epoch(
            source,
            spec,
            loader_options=opts,
            epoch=0,
            state=initial.state.with_next_batch(cursor),
            topology=topo,
        )
        assert resumed.remaining_batches == exp_batches
        assert resumed.remaining_examples == exp_examples


def test_load_replay_epoch_rejects_mismatched_epoch() -> None:
    source = make_synthetic_record_source(num_examples=6, name="ep")
    spec = SyntheticV2Spec()
    opts = LoaderOptions(
        global_batch_size=2, mode="train", seed=3, num_workers=0, drop_remainder=True
    )
    topo = TopologySpec(process_index=0, process_count=1, local_device_count=1)

    ep1 = justdata.load_replay_epoch(
        source, spec, loader_options=opts, epoch=1, topology=topo
    )
    saved = ep1.state.with_next_batch(1)

    # Mismatched epoch argument to load_replay_epoch raises ReplayError state_mismatch.
    with pytest.raises(ReplayError) as load_err:
        justdata.load_replay_epoch(
            source,
            spec,
            loader_options=opts,
            epoch=2,
            state=saved,
            topology=topo,
        )
    assert load_err.value.status == "incompatible_replay"
    assert load_err.value.reason == "state_mismatch"
    assert "epoch" in str(load_err.value)

    # Mismatched epoch passed to iter_host / iter_device / iter_ready raises ReplayError.
    with pytest.raises(ReplayError):
        ep1.bundle.iter_host(epoch=2)
    with pytest.raises(ReplayError):
        ep1.bundle.iter_device(epoch=2)
    with pytest.raises(ReplayError):
        ep1.bundle.iter_ready(epoch=2)


def test_load_replay_epoch_rejects_stochastic_freeze_cache_and_mutable_sidecar(
    tmp_path: Path,
) -> None:
    source = make_synthetic_record_source(num_examples=6, name="guards")
    spec = SyntheticV2Spec(stochastic_host=True)
    opts = LoaderOptions(
        global_batch_size=2,
        mode="train",
        seed=0,
        num_workers=0,
        metadata_mode="numeric_only",
    )
    topo = TopologySpec(process_index=0, process_count=1, local_device_count=1)

    freeze_cache = CachePolicy(
        tmp_path / "freeze_cache",
        cutpoint="host_ready",
        max_bytes=10_000_000,
        max_examples=100,
        allow_stochastic_freeze=True,
    )
    with pytest.raises(ReplayError) as cache_err:
        justdata.load_replay_epoch(
            source,
            spec,
            loader_options=opts,
            epoch=0,
            topology=topo,
            cache=freeze_cache,
        )
    assert (cache_err.value.status, cache_err.value.reason) == (
        "unsupported_replay",
        "stochastic_cache_freeze",
    )

    for mutable_sidecar in (
        MetadataSidecar(),
        MetadataSidecar(path=tmp_path / "stream.jsonl"),
    ):
        with pytest.raises(ReplayError) as sidecar_err:
            justdata.load_replay_epoch(
                source,
                spec,
                loader_options=opts,
                epoch=0,
                topology=topo,
                sidecar=mutable_sidecar,
            )
        assert (sidecar_err.value.status, sidecar_err.value.reason) == (
            "unsupported_replay",
            "streaming_sidecar",
        )

    # Immutable sidecar is allowed and resumes cleanly.
    immutable_sidecar = MetadataSidecar.from_metadata(
        source.get_record_metadata(i) for i in range(len(source))
    )
    ok_epoch = justdata.load_replay_epoch(
        source,
        spec,
        loader_options=opts,
        epoch=0,
        topology=topo,
        sidecar=immutable_sidecar,
    )
    with ok_epoch.bundle.iter_device() as it:
        batches = list(it)
    assert len(batches) == ok_epoch.remaining_batches == 3

    # AdmittedInventory rejects pre_filter under load_replay_epoch as well.
    records = [InventoryRecord(f"inv-{i}", metadata={"ordinal": i}) for i in range(4)]
    admitted = admit_inventory(
        {
            "local": InventorySource(
                splits={"train": records},
                reader=lambda _p, m: {
                    "features": np.full((4, 4), float(m["ordinal"]), dtype=np.float32),
                    "label": np.int32(m["ordinal"] % 2),
                },
            )
        },
        {"local": ["train"]},
        inventory_id="replay-inv",
        snapshot_dir=tmp_path / "inv_snap",
        output_signature={
            "features": ArraySpec((4, 4), "float32"),
            "label": ArraySpec((), "int32"),
        },
    )
    with pytest.raises(ValueError, match="pre_filter"):
        justdata.load_replay_epoch(
            admitted,
            spec,
            loader_options=opts,
            epoch=0,
            topology=topo,
            pre_filter=filter_by_metadata(example_id="inv-0"),
        )

    # ConcatRecordSource wrapping AdmittedInventory also rejects pre_filter.
    from justdata.core.engine import ConcatRecordSource

    with pytest.raises(ValueError, match="pre_filter"):
        justdata.load_replay_epoch(
            ConcatRecordSource([admitted, source]),
            spec,
            loader_options=opts,
            epoch=0,
            topology=topo,
            pre_filter=filter_by_metadata(example_id="inv-0"),
        )
    admitted.close()

    # Non-MetadataSidecar objects raise TypeError (not AttributeError).
    for invalid_sidecar in ("not-a-sidecar", object(), 123):
        with pytest.raises(TypeError, match="MetadataSidecar"):
            justdata.load_replay_epoch(
                source,
                spec,
                loader_options=opts,
                epoch=0,
                topology=topo,
                sidecar=invalid_sidecar,  # type: ignore[arg-type]
            )


def test_admitted_inventory_replay_rejoins_immutable_sidecar_and_handles_empty(
    tmp_path: Path,
) -> None:
    records = [InventoryRecord(f"row-{i}", metadata={"ordinal": i}) for i in range(5)]
    admitted = admit_inventory(
        {
            "local": InventorySource(
                splits={"train": records},
                reader=lambda _p, m: {
                    "features": np.full((4, 4), float(m["ordinal"]), dtype=np.float32),
                    "label": np.int32(m["ordinal"] % 3),
                },
            )
        },
        {"local": ["train"]},
        inventory_id="replay-5",
        snapshot_dir=tmp_path / "inv5",
        output_signature={
            "features": ArraySpec((4, 4), "float32"),
            "label": ArraySpec((), "int32"),
        },
    )
    sidecar = MetadataSidecar.from_inventory(admitted)
    spec = SyntheticV2Spec()
    opts = LoaderOptions(
        global_batch_size=3,
        mode="train",
        seed=17,
        num_workers=0,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )
    topo = TopologySpec()

    first = justdata.load_replay_epoch(
        admitted,
        spec,
        loader_options=opts,
        epoch=0,
        topology=topo,
        sidecar=sidecar,
    )
    with first.bundle.iter_host() as it:
        first_batch = next(it)
    first_ids = set(
        int(k)
        for k, valid in zip(
            np.asarray(first_batch["metadata"]["row_id"], dtype=np.int64),
            np.asarray(first_batch["padding_mask"]),
            strict=True,
        )
        if valid
    )

    reopened = open_inventory(admitted.path)
    resumed = justdata.load_replay_epoch(
        reopened,
        spec,
        loader_options=opts,
        epoch=0,
        state=first.state.with_next_batch(1),
        topology=topo,
        sidecar=sidecar,
    )
    with resumed.bundle.iter_host() as it:
        second_batch = next(it)
    resumed_ids = [
        int(k)
        for k, valid in zip(
            np.asarray(second_batch["metadata"]["row_id"], dtype=np.int64),
            np.asarray(second_batch["padding_mask"]),
            strict=True,
        )
        if valid
    ]
    assert len(resumed_ids) == 2
    assert all(k in sidecar.records for k in resumed_ids)
    expected_all = {stable_int64_hash(f"row-{i}") for i in range(5)}
    assert set(resumed_ids) == expected_all - first_ids

    # Device replay also validates the immutable sidecar and yields matching record indices.
    with resumed.bundle.iter_device(prefetch=0) as dev_it:
        dev_batch = next(dev_it)
    np.testing.assert_array_equal(
        np.asarray(dev_batch["global_record_index"]),
        np.asarray(second_batch["global_record_index"]),
    )
    np.testing.assert_array_equal(
        np.asarray(dev_batch["padding_mask"]),
        np.asarray(second_batch["padding_mask"]),
    )
    reopened.close()
    admitted.close()

    # Empty source yields 0 batches cleanly.
    empty_source = make_synthetic_record_source(num_examples=0, name="empty")
    empty_epoch = justdata.load_replay_epoch(
        empty_source, spec, loader_options=opts, epoch=0, topology=topo
    )
    assert empty_epoch.remaining_batches == 0
    assert empty_epoch.remaining_examples == 0
    with empty_epoch.bundle.iter_ready(prefetch=0) as it:
        assert list(it) == []


def test_replay_with_completed_deterministic_preprocess_cache(tmp_path: Path) -> None:
    source = make_synthetic_record_source(num_examples=5, name="cached")
    spec = SyntheticV2Spec(host_scale=2.0, stochastic_host=True)
    opts = LoaderOptions(
        global_batch_size=2,
        mode="train",
        seed=9,
        num_workers=0,
        drop_remainder=False,
    )
    topo = TopologySpec()
    cache = CachePolicy(
        tmp_path / "prep_cache",
        cutpoint="auto",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )

    full = justdata.load_replay_epoch(
        source, spec, loader_options=opts, epoch=0, topology=topo, cache=cache
    )
    with full.bundle.iter_ready(prefetch=0) as it:
        expected = list(it)

    resumed = justdata.load_replay_epoch(
        source,
        spec,
        loader_options=opts,
        epoch=0,
        state=full.state.with_next_batch(1),
        topology=topo,
        cache=cache,
    )
    with resumed.bundle.iter_ready(prefetch=0) as it:
        actual = list(it)

    assert len(actual) == len(expected) - 1 == 2
    for res_b, exp_b in zip(actual, expected[1:], strict=True):
        np.testing.assert_array_equal(
            np.asarray(res_b["features"]), np.asarray(exp_b["features"])
        )
        np.testing.assert_array_equal(
            np.asarray(res_b["global_record_index"]),
            np.asarray(exp_b["global_record_index"]),
        )


@pytest.mark.parametrize("use_filter", [False, True])
@pytest.mark.parametrize("use_cache", [False, True])
def test_load_replay_epoch_state_records_source_filter_and_backend_identity(
    tmp_path: Path, use_filter: bool, use_cache: bool
) -> None:
    source = make_synthetic_record_source(num_examples=10)
    spec = SyntheticV2Spec()
    pre_filter = filter_by_metadata(device="a") if use_filter else None
    cache = (
        CachePolicy(
            tmp_path / "cache",
            cutpoint="host_ready",
            max_bytes=1 << 20,
            max_examples=16,
        )
        if use_cache
        else None
    )
    opts = LoaderOptions(
        global_batch_size=2, mode="eval", num_workers=0, drop_remainder=False
    )

    epoch = justdata.load_replay_epoch(
        source,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        cache=cache,
        pre_filter=pre_filter,
    )

    filter_digest, expected_examples = None, 10
    if pre_filter is not None:
        indices, filter_digest = pre_filter.select_with_digest(source)
        expected_examples = len(indices)
    assert epoch.state.source_digest == canonical_source_digest(
        get_source_provenance(source).digest, filter_digest
    )
    assert dict(epoch.state.backend_versions) == collect_backend_versions(
        dict(spec.backend_versions())
    )
    assert epoch.remaining_examples == expected_examples
