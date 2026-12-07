"""Protected v2 Arrow IPC cache identity, cutpoint auto-gating, quotas, and contention."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

from filelock import FileLock
import numpy as np
import pytest

from justdata.core._storage import ArrowRecordStore
from justdata.core.cache import (
    CacheError,
    CachePolicy,
    compute_cache_fingerprint,
    describe_upstream_host_plan,
    inspect_cache,
    open_cached_store,
    resolve_cache_cutpoint,
)
from justdata.core.replay import collect_backend_versions
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import _load_bundles_for_specs, load
from loader_harness import (
    InMemoryRecordSource,
    SyntheticV2Spec,
    make_synthetic_record_source,
)


def _source(values: list[int], *, name: str = "cache-src") -> InMemoryRecordSource:
    records = tuple(
        {
            "features": np.full((2, 2), float(val), dtype=np.float32),
            "label": np.int32(idx % 3),
            "metadata": {
                "example_id": f"{name}-{idx:03d}",
                "group": "a" if idx % 2 == 0 else "b",
            },
        }
        for idx, val in enumerate(values)
    )
    return InMemoryRecordSource(records=records, name=name)


def _eval_opts(batch_size: int = 2, **kwargs: Any) -> LoaderOptions:
    return LoaderOptions(
        global_batch_size=batch_size,
        mode="eval",
        seed=17,
        num_workers=0,
        drop_remainder=False,
        **kwargs,
    )


def test_cache_reuse_incompatibility_and_corruption_detection(tmp_path: Path) -> None:
    cache_path = tmp_path / "prepared"
    src_a = _source([1, 2, 3], name="src-a")
    spec_a = SyntheticV2Spec(feature_shape=(2, 2), host_scale=3.0)
    policy = CachePolicy(cache_path, max_bytes=16 * 1024 * 1024, max_examples=16)

    bundle = load(
        src_a,
        spec_a,
        loader_options=_eval_opts(),
        topology=TopologySpec(),
        cache=policy,
    )
    assert bundle.cardinality == 2
    with bundle.iter_ready(prefetch=0) as it:
        batches = list(it)
    values = [
        float(np.asarray(b["features"])[i, 0, 0])
        for b in batches
        for i, valid in enumerate(np.asarray(b["padding_mask"]))
        if valid
    ]
    assert values == [3.0, 6.0, 9.0]

    status = inspect_cache(cache_path)
    assert status["state"] == "complete"
    assert status["count"] == 3
    assert bundle.config.to_dict()["cache"]["cutpoint"] == "host_ready"
    assert bundle.config.to_dict()["cache"]["fingerprint"] == status["fingerprint"]

    # Reusing with the exact same source digest + upstream plan hits the cached store
    # without touching modified records in an identically digested source.
    same_digest_src = InMemoryRecordSource(
        records=tuple(
            {
                **src_a.records[i],
                "features": np.full((2, 2), 999.0, dtype=np.float32),
            }
            for i in range(len(src_a))
        ),
        name="src-a",
    )
    reused = load(
        same_digest_src,
        spec_a,
        loader_options=_eval_opts(),
        topology=TopologySpec(),
        cache=policy,
    )
    with reused.iter_ready(prefetch=0) as it:
        first_val = float(np.asarray(next(it)["features"])[0, 0, 0])
    assert first_val == 3.0

    # Changed source identity -> CacheError(code='incompatible')
    with pytest.raises(CacheError) as changed_input:
        load(
            _source([1, 2, 3], name="src-b"),
            spec_a,
            loader_options=_eval_opts(),
            topology=TopologySpec(),
            cache=policy,
        )
    assert changed_input.value.code == "incompatible"

    # Changed upstream preprocessing scale -> CacheError(code='incompatible')
    with pytest.raises(CacheError) as changed_preproc:
        load(
            src_a,
            SyntheticV2Spec(feature_shape=(2, 2), host_scale=4.0),
            loader_options=_eval_opts(),
            topology=TopologySpec(),
            cache=policy,
        )
    assert changed_preproc.value.code == "incompatible"

    # Downstream-only change (batch size / seed / view / device mix) reuses deterministic cache!
    reused_diff_batch = load(
        src_a,
        SyntheticV2Spec(feature_shape=(2, 2), host_scale=3.0, enable_mix=True),
        loader_options=_eval_opts(batch_size=1),
        topology=TopologySpec(),
        cache=policy,
    )
    assert (
        reused_diff_batch.config.to_dict()["cache"]["fingerprint"]
        == status["fingerprint"]
    )

    # Bit-flipping records.arrow is detected by full SHA-256 inspect_cache
    rec_path = cache_path / "records.arrow"
    raw = bytearray(rec_path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    rec_path.write_bytes(bytes(raw))
    assert inspect_cache(cache_path)["state"] == "corrupt"


class _UnverifiedSource(InMemoryRecordSource):
    def source_digest(self) -> None:  # type: ignore[override]
        return None


def test_unverified_sources_load_uncached_but_fail_closed_with_cache(
    tmp_path: Path,
) -> None:
    """Uncached loads warn and record a null digest; caching raises before writing."""
    from loguru import logger

    source = _UnverifiedSource(records=_source([1, 2, 3]).records, name="unverified")
    messages: list[str] = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        bundle = load(
            source,
            SyntheticV2Spec(),
            loader_options=_eval_opts(),
            topology=TopologySpec(),
        )
    finally:
        logger.remove(handler)
    assert bundle.config.to_dict()["source"]["source_digest"] is None
    assert any("unverified provenance" in message for message in messages)
    assert sum(1 for _ in bundle.iter_host()) == 2

    cache_path = tmp_path / "never_written"
    with pytest.raises(CacheError) as err:
        load(
            source,
            SyntheticV2Spec(),
            loader_options=_eval_opts(),
            topology=TopologySpec(),
            cache=CachePolicy(
                cache_path, cutpoint="host_ready", max_bytes=1 << 20, max_examples=8
            ),
        )
    assert err.value.code == "unverified_source_provenance"
    assert err.value.path == str(cache_path)
    assert not cache_path.exists()


def test_select_input_keys_contract_and_plan_description() -> None:
    """SelectInputKeys validates sorted keys, strips extras, and serializes as a list."""
    from justdata.core.specs import HostStage, SelectInputKeys

    select = SelectInputKeys(("image", "label", "metadata"))
    sample = {"image": 1, "label": 2, "metadata": {}}
    assert select(sample, None) is sample
    assert select({**sample, "caption": "x", "path": "p"}, None) == sample
    assert select.is_stochastic is False
    assert select.to_dict() == {"accepted_keys": ["image", "label", "metadata"]}
    for bad, error in (
        (("label", "image", "metadata"), ValueError),
        (("image", "image", "metadata"), ValueError),
        (("image", "label"), ValueError),
        ((), ValueError),
        (("image", 3, "metadata"), TypeError),
    ):
        with pytest.raises(error):
            SelectInputKeys(bad)  # type: ignore[arg-type]

    stage = HostStage(
        preprocess=(select,), required_input_keys=[["image", "path"], ("label",)]
    )
    assert stage.accepted_input_keys == frozenset({"image", "label", "metadata"})
    assert stage.required_input_keys == (("image", "path"), ("label",))
    assert HostStage().accepted_input_keys is None
    with pytest.raises(ValueError):
        HostStage(required_input_keys=((),))

    plan = SyntheticV2Spec().compile("eval")
    plan = replace(plan, host=replace(plan.host, preprocess=(select,)))
    described = json.loads(describe_upstream_host_plan(plan, "host_preprocessed"))
    assert described["host_ops"][0]["config"] == {
        "accepted_keys": ["image", "label", "metadata"]
    }


def test_auto_cutpoint_gating_and_stochastic_freeze(tmp_path: Path) -> None:
    source = make_synthetic_record_source(num_examples=6, feature_shape=(2, 2))
    topo = TopologySpec()
    train_opts = LoaderOptions(
        global_batch_size=2,
        mode="train",
        seed=13,
        num_workers=0,
        drop_remainder=False,
    )

    # Stochastic host_augment -> auto selects host_preprocessed
    stoch_spec = SyntheticV2Spec(
        feature_shape=(2, 2), host_scale=2.0, stochastic_host=True
    )
    auto_policy = CachePolicy(
        tmp_path / "auto_stoch",
        cutpoint="auto",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    b_auto = load(
        source,
        stoch_spec,
        loader_options=train_opts,
        topology=topo,
        cache=auto_policy,
    )
    assert b_auto.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"
    assert b_auto.config.to_dict()["cache"]["froze_stochastic"] is False

    # Explicit host_ready downstream of stochastic host_augment fails unless allow_stochastic_freeze=True
    bad_ready = CachePolicy(
        tmp_path / "bad_ready",
        cutpoint="host_ready",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    with pytest.raises(CacheError) as err:
        load(
            source,
            stoch_spec,
            loader_options=train_opts,
            topology=topo,
            cache=bad_ready,
        )
    assert err.value.code == "stochastic_upstream"

    # Explicit allow_stochastic_freeze=True permits freezing epoch 0 and rejects epoch != 0
    freeze_policy = CachePolicy(
        tmp_path / "freeze",
        cutpoint="host_ready",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
        allow_stochastic_freeze=True,
    )
    b_freeze = load(
        source,
        stoch_spec,
        loader_options=train_opts,
        topology=topo,
        cache=freeze_policy,
    )
    assert b_freeze.config.to_dict()["cache"]["cutpoint"] == "host_ready"
    assert b_freeze.config.to_dict()["cache"]["froze_stochastic"] is True
    with b_freeze.iter_ready(epoch=0, prefetch=0) as it0:
        assert len(list(it0)) == 3
    with pytest.raises(ValueError, match="epoch 0"):
        b_freeze.iter_ready(epoch=1, prefetch=0)

    # Deterministic device_frontend cutpoint -> auto selects device_frontend
    fe_spec = SyntheticV2Spec(
        feature_shape=(2, 2),
        host_scale=1.5,
        include_frontend_cutpoint=True,
        stochastic_device_sample=True,
    )
    fe_policy = CachePolicy(
        tmp_path / "fe_auto",
        cutpoint="auto",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    b_fe = load(
        source, fe_spec, loader_options=train_opts, topology=topo, cache=fe_policy
    )
    assert b_fe.config.to_dict()["cache"]["cutpoint"] == "device_frontend"
    with b_fe.iter_ready(prefetch=0) as it_fe:
        assert len(list(it_fe)) == 3


def test_public_plan_description_reproduces_device_frontend_fingerprint(
    tmp_path: Path,
) -> None:
    # A caller fingerprinting a cache by hand must get the value load() writes,
    # which covers the device ops through the frontend cutpoint.
    source = _source([1, 2, 3, 4])
    spec = SyntheticV2Spec(
        feature_shape=(2, 2), host_scale=1.5, include_frontend_cutpoint=True
    )
    policy = CachePolicy(
        tmp_path / "fe_cache",
        cutpoint="device_frontend",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
    )
    bundle = load(
        source,
        spec,
        loader_options=_eval_opts(),
        topology=TopologySpec(),
        cache=policy,
    )
    with bundle.iter_ready(prefetch=0) as it:
        assert len(list(it)) == 2

    plan = spec.compile("eval")
    expected = compute_cache_fingerprint(
        source_digest=source.source_digest(),
        pre_filter_digest=None,
        upstream_stage_plan_json=describe_upstream_host_plan(
            plan,
            "device_frontend",
            device_ops=plan.device.prefix_through("device_frontend").ops,
        ),
        upstream_backend_versions=collect_backend_versions(spec.backend_versions()),
        cutpoint="device_frontend",
    )
    assert inspect_cache(policy.path)["fingerprint"] == expected

    with pytest.raises(ValueError, match="device_ops"):
        describe_upstream_host_plan(plan, "device_frontend")
    with pytest.raises(ValueError, match="device_ops"):
        describe_upstream_host_plan(
            plan,
            "host_ready",
            device_ops=plan.device.prefix_through("device_frontend").ops,
        )


def test_frozen_preprocess_cache_keeps_augment_op_index(tmp_path: Path) -> None:
    # A stochastic host_preprocess frozen at "host_preprocessed" must leave the
    # host_augment ops on their full-pipeline op_index, so epoch 0 of the cached
    # bundle reproduces the uncached run bit-for-bit.
    source = _source([1, 2, 3, 4, 5, 6])
    spec = SyntheticV2Spec(
        feature_shape=(2, 2),
        host_scale=2.0,
        stochastic_preprocess=True,
        stochastic_host=True,
    )
    train_opts = LoaderOptions(global_batch_size=2, mode="train", seed=5, num_workers=0)
    policy = CachePolicy(
        tmp_path / "frozen_pre",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
        allow_stochastic_freeze=True,
    )

    cached = load(
        source,
        spec,
        loader_options=train_opts,
        topology=TopologySpec(),
        cache=policy,
    )
    cache_info = cached.config.to_dict()["cache"]
    assert cache_info["cutpoint"] == "host_preprocessed"
    assert cache_info["froze_stochastic"] is True

    uncached = load(source, spec, loader_options=train_opts, topology=TopologySpec())
    with cached.iter_ready(epoch=0, prefetch=0) as it:
        cached_features = [np.asarray(b["features"]) for b in it]
    with uncached.iter_ready(epoch=0, prefetch=0) as it:
        uncached_features = [np.asarray(b["features"]) for b in it]

    assert len(cached_features) == len(uncached_features) == 3
    for got, want in zip(cached_features, uncached_features, strict=True):
        np.testing.assert_array_equal(got, want)


def test_canonical_etl_over_frozen_preprocess_cache_keeps_augment_op_index(
    tmp_path: Path,
) -> None:
    # The canonical-order ETL stream over a "host_preprocessed" tail plan must
    # draw host_augment noise at the same full-pipeline op_index as the uncached
    # plan, so both yield identical features per global_record_index.
    from justdata.jax.etl import iter_valid_device_batches

    source = _source([1, 2, 3, 4, 5, 6])
    spec = SyntheticV2Spec(
        feature_shape=(2, 2),
        host_scale=2.0,
        stochastic_preprocess=True,
        stochastic_host=True,
    )
    train_opts = LoaderOptions(global_batch_size=2, mode="train", seed=5, num_workers=0)
    policy = CachePolicy(
        tmp_path / "frozen_pre_etl",
        max_bytes=16 * 1024 * 1024,
        max_examples=100,
        allow_stochastic_freeze=True,
    )
    cached = load(
        source,
        spec,
        loader_options=train_opts,
        topology=TopologySpec(),
        cache=policy,
    )
    assert cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"
    uncached = load(source, spec, loader_options=train_opts, topology=TopologySpec())

    def _features_by_index(bundle: Any) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for batch, indices in iter_valid_device_batches(
            bundle._source,
            bundle._plan,
            loader_options=train_opts,
            topology=TopologySpec(),
            canonical_order=True,
            epoch=0,
        ):
            for row, idx in enumerate(indices.tolist()):
                out[idx] = np.asarray(batch["features"][row])
        return out

    cached_features = _features_by_index(cached)
    uncached_features = _features_by_index(uncached)
    assert sorted(cached_features) == sorted(uncached_features) == list(range(6))
    for idx, want in uncached_features.items():
        np.testing.assert_array_equal(cached_features[idx], want)


def test_cache_quotas_multihost_contention_and_v1_rejection(tmp_path: Path) -> None:
    source = _source([1, 2, 3, 4])
    spec = SyntheticV2Spec(feature_shape=(2, 2), host_scale=2.0)
    topo = TopologySpec()

    # max_examples quota
    with pytest.raises(CacheError) as ex_err:
        load(
            source,
            spec,
            loader_options=_eval_opts(),
            topology=topo,
            cache=CachePolicy(tmp_path / "q_ex", max_bytes=1_000_000, max_examples=2),
        )
    assert ex_err.value.code == "quota_exceeded"
    assert inspect_cache(tmp_path / "q_ex")["state"] == "missing"

    # max_bytes quota
    with pytest.raises(CacheError) as bytes_err:
        load(
            source,
            spec,
            loader_options=_eval_opts(),
            topology=topo,
            cache=CachePolicy(tmp_path / "q_bytes", max_bytes=16, max_examples=100),
        )
    assert bytes_err.value.code == "quota_exceeded"

    # Multi-host lock contention reports concurrent_multihost_build
    contended = tmp_path / "contended"
    lock = FileLock(f"{contended.absolute()}.lock", timeout=0)
    with lock:
        with pytest.raises(CacheError) as cont_err:
            load(
                source,
                spec,
                loader_options=_eval_opts(),
                topology=TopologySpec(process_index=0, process_count=2),
                cache=CachePolicy(contended, max_bytes=1_000_000, max_examples=16),
            )
    assert cont_err.value.code == "concurrent_multihost_build"

    # Legacy v1 TFRecord cache is reported cleanly and rejected on open
    v1_dir = tmp_path / "legacy_v1_cache"
    v1_dir.mkdir()
    (v1_dir / "records.tfrecord").write_bytes(b"v1-data")
    assert inspect_cache(v1_dir)["state"] == "unsupported_v1_format"
    plan = spec.compile("eval")
    cp, _ = resolve_cache_cutpoint(
        plan, CachePolicy(v1_dir, max_bytes=1024, max_examples=10)
    )
    fp = compute_cache_fingerprint(
        source_digest=source.source_digest(),
        pre_filter_digest=None,
        upstream_stage_plan_json=describe_upstream_host_plan(plan, cp),
        upstream_backend_versions={"numpy": np.__version__},
        cutpoint=cp,
    )
    with pytest.raises(CacheError) as v1_err:
        open_cached_store(
            CachePolicy(v1_dir, max_bytes=1024, max_examples=10),
            expected_fingerprint=fp,
        )
    assert v1_err.value.code == "unsupported_v1_format"


def test_multihost_device_frontend_cache_builds_node_local_and_rejects_shared_contention(
    tmp_path: Path,
) -> None:
    # Every host of a multi-host job builds the whole device_frontend cache on its
    # own node-local path; only simultaneous misses on one shared path fail fast.
    values = [1, 2, 3, 4, 5]
    source = _source(values)
    spec = SyntheticV2Spec(
        feature_shape=(2, 2), host_scale=1.5, include_frontend_cutpoint=True
    )
    for process_index in (0, 1):
        node_local = tmp_path / f"node{process_index}"
        node_local.mkdir()
        policy = CachePolicy(
            node_local / "fe_cache",
            cutpoint="device_frontend",
            max_bytes=16 * 1024 * 1024,
            max_examples=100,
        )
        bundle = load(
            source,
            spec,
            loader_options=_eval_opts(),
            topology=TopologySpec(process_index=process_index, process_count=2),
            cache=policy,
        )
        assert bundle.config.to_dict()["cache"]["cutpoint"] == "device_frontend"
        with ArrowRecordStore.open(policy.path) as store:
            assert len(store) == len(values)
            for idx, val in enumerate(values):
                # host_scale=1.5 then the frontend op's scale=2.0
                np.testing.assert_allclose(
                    store[idx]["features"], np.full((2, 2), 3.0 * val), atol=1e-5
                )

    shared = tmp_path / "shared_fe_cache"
    with FileLock(f"{shared.absolute()}.lock", timeout=0):
        with pytest.raises(
            CacheError,
            match="Multiple hosts missed simultaneously on shared cache path",
        ) as cont_err:
            load(
                source,
                spec,
                loader_options=_eval_opts(),
                topology=TopologySpec(process_index=0, process_count=2),
                cache=CachePolicy(
                    shared,
                    cutpoint="device_frontend",
                    max_bytes=16 * 1024 * 1024,
                    max_examples=100,
                ),
            )
    assert cont_err.value.code == "concurrent_multihost_build"


def test_specs_loaded_together_must_share_one_cache_prefix(tmp_path: Path) -> None:
    opts = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    with pytest.raises(ValueError, match="share one cache prefix"):
        _load_bundles_for_specs(
            make_synthetic_record_source(num_examples=4),
            [SyntheticV2Spec(host_scale=1.0), SyntheticV2Spec(host_scale=2.0)],
            loader_options=opts,
            topology=TopologySpec(),
            cache=CachePolicy(
                tmp_path / "cache",
                cutpoint="host_ready",
                max_bytes=1 << 20,
                max_examples=8,
            ),
        )
