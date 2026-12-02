"""Host/device batch finalization: metadata modes, padding, drop_remainder, sidecars, prefetch."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from justdata.core.engine import build_host_iterator
from justdata.core.metadata import MetadataSidecar, apply_metadata_mode
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource, SyntheticV2Spec


def _source(num_examples: int = 3) -> InMemoryRecordSource:
    records = tuple(
        {
            "features": np.full((2, 2), float(idx + 1), dtype=np.float32),
            "label": np.int32(idx),
            "metadata": {
                "example_id": np.int64(11 + idx),
                "source": ("a", "b", "c")[idx % 3],
                "score": np.float32(0.1 * (idx + 1)),
            },
        }
        for idx in range(num_examples)
    )
    return InMemoryRecordSource(records=records, name="finalization")


@pytest.mark.parametrize("metadata_mode", ["full", "numeric_only", "none"])
def test_host_iterator_applies_metadata_modes_and_padding_mask(
    metadata_mode: str,
) -> None:
    spec = SyntheticV2Spec(feature_shape=(2, 2))
    opts = LoaderOptions(
        global_batch_size=2,
        mode="eval",
        num_workers=0,
        drop_remainder=False,
        metadata_mode=metadata_mode,  # type: ignore[arg-type]
    )
    bundle = load(_source(3), None, spec, loader_options=opts, topology=TopologySpec())
    assert bundle.cardinality == 2

    with bundle.iter_host() as it:
        first, final = list(it)

    np.testing.assert_array_equal(first["padding_mask"], [True, True])
    np.testing.assert_array_equal(final["padding_mask"], [True, False])
    np.testing.assert_array_equal(final["global_record_index"], [2, -1])

    if metadata_mode == "none":
        assert "metadata" not in first
        assert "metadata" not in final
    elif metadata_mode == "numeric_only":
        assert "source" not in first["metadata"]
        assert "score" in first["metadata"]
        np.testing.assert_allclose(final["metadata"]["score"], [0.3, 0.0], atol=1e-6)
    else:
        assert list(first["metadata"]["source"]) == ["a", "b"]
        assert list(final["metadata"]["source"]) == ["c", ""]


@pytest.mark.parametrize(
    "metadata",
    [
        ({"example_id": np.int64(11)}, {"example_id": np.int64(12), "score": 0.5}),
        ({"example_id": np.int64(11), "score": 0.5}, {"example_id": np.int64(12)}),
        ({}, {"example_id": np.int64(12)}),
    ],
    ids=["later_row_adds_key", "later_row_drops_key", "later_row_adds_metadata"],
)
def test_host_iterator_rejects_batches_with_mismatched_metadata_keys(
    metadata: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    records = tuple(
        {
            "features": np.full((2, 2), float(idx), dtype=np.float32),
            "label": np.int32(idx),
            "metadata": meta,
        }
        for idx, meta in enumerate(metadata)
    )
    opts = LoaderOptions(
        global_batch_size=2, mode="eval", num_workers=0, metadata_mode="numeric_only"
    )
    bundle = load(
        InMemoryRecordSource(records=records, name="mismatched_metadata"),
        None,
        SyntheticV2Spec(feature_shape=(2, 2)),
        loader_options=opts,
        topology=TopologySpec(),
    )

    with pytest.raises(ValueError, match="key"), bundle.iter_host() as it:
        next(it)


def test_finalization_stage_order_and_sidecar_buffered_write(tmp_path: Path) -> None:
    sidecar_path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=sidecar_path, policy="create")
    spec = SyntheticV2Spec(
        feature_shape=(2, 2), host_scale=2.0, include_frontend_cutpoint=True
    )
    opts = LoaderOptions(
        global_batch_size=2,
        mode="eval",
        num_workers=0,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )
    bundle = load(
        _source(3),
        None,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        sidecar=sidecar,
    )

    with bundle.iter_ready(prefetch=1) as it:
        first, final = list(it)

    # Host scale 2.0 * device frontend scale 2.0 = 4.0
    np.testing.assert_allclose(np.asarray(first["features"])[:, 0, 0], [4.0, 8.0])
    np.testing.assert_allclose(np.asarray(final["features"])[:, 0, 0], [12.0, 0.0])
    np.testing.assert_array_equal(np.asarray(final["padding_mask"]), [True, False])

    reloaded = MetadataSidecar.read_jsonl(os.fspath(sidecar_path))
    assert reloaded.records[11]["source"] == "a"
    assert reloaded.records[12]["source"] == "b"
    assert reloaded.records[13]["source"] == "c"


def test_drop_remainder_and_device_vs_host_numpy_contract() -> None:
    spec = SyntheticV2Spec(feature_shape=(2, 2))
    opts = LoaderOptions(
        global_batch_size=2,
        mode="train",
        seed=5,
        num_workers=0,
        drop_remainder=True,
        metadata_mode="numeric_only",
    )
    bundle = load(_source(3), None, spec, loader_options=opts, topology=TopologySpec())
    assert bundle.cardinality == 1

    with bundle.iter_host() as it:
        batches = list(it)
    assert len(batches) == 1
    assert isinstance(batches[0]["features"], np.ndarray)
    np.testing.assert_array_equal(batches[0]["padding_mask"], [True, True])


def test_sidecar_joins_survive_shuffle_and_reiteration(tmp_path: Path) -> None:
    sidecar_path = tmp_path / "shuffled.jsonl"
    sidecar = MetadataSidecar(path=sidecar_path, policy="resume")
    spec = SyntheticV2Spec(feature_shape=(2, 2))
    opts = LoaderOptions(
        global_batch_size=2,
        mode="train",
        seed=7,
        num_workers=0,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )
    bundle = load(
        _source(3),
        None,
        spec,
        loader_options=opts,
        topology=TopologySpec(),
        sidecar=sidecar,
    )

    with bundle.iter_host(epoch=0) as it1:
        first_ids = [
            int(eid)
            for batch in it1
            for eid, keep in zip(
                batch["metadata"]["row_id"], batch["padding_mask"], strict=True
            )
            if keep
        ]
    first_bytes = sidecar_path.read_bytes()

    with bundle.iter_host(epoch=0) as it2:
        second_ids = [
            int(eid)
            for batch in it2
            for eid, keep in zip(
                batch["metadata"]["row_id"], batch["padding_mask"], strict=True
            )
            if keep
        ]

    assert first_ids == second_ids
    assert sorted(first_ids) == [11, 12, 13]
    assert sidecar_path.read_bytes() == first_bytes
    reloaded = MetadataSidecar.read_jsonl(os.fspath(sidecar_path))
    assert {k: r["source"] for k, r in reloaded.records.items()} == {
        11: "a",
        12: "b",
        13: "c",
    }


@pytest.mark.parametrize("prefetch", [-1, 1.5, "2", True])
def test_device_prefetch_rejects_invalid_limits(prefetch: Any) -> None:
    spec = SyntheticV2Spec(feature_shape=(2, 2))
    opts = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    bundle = load(_source(2), None, spec, loader_options=opts, topology=TopologySpec())
    with pytest.raises((ValueError, TypeError)):
        bundle.iter_device(prefetch=prefetch)


def test_apply_metadata_mode_preserves_nested_numeric_leaves() -> None:
    sample = {
        "x": np.int32(1),
        "metadata": {
            "id": np.int64(7),
            "tag": "alpha",
            "nested": {"score": np.float32(0.5), "city": "Paris"},
        },
    }
    full = apply_metadata_mode(sample, "full")
    assert full["metadata"]["tag"] == "alpha"
    assert full["metadata"]["nested"]["city"] == "Paris"

    numeric = apply_metadata_mode(sample, "numeric_only")
    assert set(numeric["metadata"]) == {"id", "nested"}
    assert set(numeric["metadata"]["nested"]) == {"score"}

    stripped = apply_metadata_mode(sample, "none")
    assert "metadata" not in stripped


def test_eval_and_train_default_drop_remainder_and_explicit_override() -> None:
    plan = SyntheticV2Spec(feature_shape=(2, 2)).compile("eval")

    with pytest.raises(TypeError, match="drop_remainder"):
        LoaderOptions(global_batch_size=2, mode="eval", drop_remainder="yes")  # type: ignore[arg-type]

    # Default eval keeps the partial trailing batch; default train drops it.
    train_default = LoaderOptions(global_batch_size=2, mode="train", num_workers=0)
    assert train_default.effective_drop_remainder is True

    eval_default = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    assert eval_default.effective_drop_remainder is False
    with build_host_iterator(
        _source(3), plan, loader_options=eval_default, topology=TopologySpec()
    ) as it:
        batches = list(it)
    assert len(batches) == 2
    assert np.sum(batches[-1]["padding_mask"]) == 1

    # Explicit drop_remainder=True drops the trailing partial batch.
    eval_drop = LoaderOptions(
        global_batch_size=2, mode="eval", drop_remainder=True, num_workers=0
    )
    assert eval_drop.effective_drop_remainder is True
    with build_host_iterator(
        _source(3), plan, loader_options=eval_drop, topology=TopologySpec()
    ) as it:
        dropped_batches = list(it)
    assert len(dropped_batches) == 1
    assert np.all(dropped_batches[0]["padding_mask"])
