"""Nested metadata modes, padding, and sidecar identity hashing in v2 pipelines."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from justdata.core.metadata import MetadataSidecar
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource, SyntheticV2Spec


def _nested_metadata_source() -> InMemoryRecordSource:
    records = (
        {
            "features": np.full((2, 2), 1.0, dtype=np.float32),
            "label": np.int32(0),
            "metadata": {
                "example_id": np.int64(101),
                "clip_id": "clip-a",
                "nested": {"score": np.float32(0.1), "city": "Paris"},
            },
        },
        {
            "features": np.full((2, 2), 2.0, dtype=np.float32),
            "label": np.int32(1),
            "metadata": {
                "example_id": np.int64(102),
                "clip_id": "clip-b",
                "nested": {"score": np.float32(0.2), "city": "Berlin"},
            },
        },
        {
            "features": np.full((2, 2), 3.0, dtype=np.float32),
            "label": np.int32(2),
            "metadata": {
                "example_id": np.int64(103),
                "clip_id": "clip-c",
                "nested": {"score": np.float32(0.3), "city": "Rome"},
            },
        },
    )
    return InMemoryRecordSource(records=records, name="nested-meta")


def _load_nested(
    *,
    metadata_mode: str = "full",
    sidecar: MetadataSidecar | None = None,
):
    return load(
        _nested_metadata_source(),
        None,
        SyntheticV2Spec(feature_shape=(2, 2)),
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=0,
            num_workers=0,
            drop_remainder=False,
            metadata_mode=metadata_mode,  # type: ignore[arg-type]
        ),
        topology=TopologySpec(),
        sidecar=sidecar,
    )


def test_loader_sidecar_writes_nested_strings_by_example_id(tmp_path: Path) -> None:
    path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=path, policy="create")
    bundle = _load_nested(metadata_mode="numeric_only", sidecar=sidecar)
    with bundle.iter_host() as it:
        _ = list(it)

    reloaded = MetadataSidecar.read_jsonl(os.fspath(path))
    assert reloaded.records[101]["clip_id"] == "clip-a"
    assert reloaded.records[101]["nested"]["city"] == "Paris"
    assert reloaded.records[103]["nested"]["city"] == "Rome"


@pytest.mark.parametrize(
    ("metadata", "expected_id"),
    [
        ({"example_id": 7, "source": "integer"}, 7),
        ({"example_id": "example-a", "source": "string"}, 5862446126654077062),
        (
            {"dataset": "dataset", "split": "train", "clip_id": "clip-a"},
            1147561614405543418,
        ),
    ],
)
def test_sidecar_preserves_valid_id_hashes_and_json_shape(
    tmp_path: Path, metadata: dict[str, Any], expected_id: int
) -> None:
    path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=path, policy="create")
    row_id, view_id = sidecar.record_metadata(metadata)
    assert row_id == expected_id
    assert view_id == 0
    sidecar.close()

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record == {
        "example_id": expected_id,
        "identity": (
            {key: metadata[key] for key in ("dataset", "split", "clip_id")}
            if "dataset" in metadata
            else {"example_id": metadata["example_id"]}
        ),
        "metadata": dict(metadata),
    }
    assert path.read_text(encoding="utf-8") == (
        json.dumps(record, sort_keys=True) + "\n"
    )


def test_sidecar_deduplicates_repeated_dataset_iteration(tmp_path: Path) -> None:
    path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=path, policy="resume")
    bundle = _load_nested(metadata_mode="numeric_only", sidecar=sidecar)

    with bundle.iter_host() as it1:
        _ = list(it1)
    first_contents = path.read_bytes()
    with bundle.iter_host() as it2:
        _ = list(it2)

    assert path.read_bytes() == first_contents
    assert len(first_contents.splitlines()) == 3


def test_sidecar_rejects_missing_identity_before_writing(tmp_path: Path) -> None:
    path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=path, policy="create")
    with pytest.raises(ValueError, match="requires either non-null"):
        sidecar.record_metadata({"source": "first"})
    assert not path.exists()


def test_sidecar_rejects_conflicting_duplicate_id_without_leaking_values(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=path, policy="create")
    sidecar.record_metadata({"example_id": 42, "source": "private-a"})
    with pytest.raises(ValueError) as error:
        sidecar.record_metadata({"example_id": 42, "source": "private-b"})

    message = str(error.value)
    assert "Conflicting metadata for sidecar ID 42" in message
    assert "private-a" not in message
    assert "private-b" not in message


def test_partial_consumption_flushes_joinable_sidecar_records_on_clean_close(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=path, policy="create")
    bundle = _load_nested(metadata_mode="numeric_only", sidecar=sidecar)

    with bundle.iter_host() as it:
        first_batch = next(it)

    reloaded = MetadataSidecar.read_jsonl(os.fspath(path))
    for row_id in first_batch["metadata"]["row_id"]:
        assert int(row_id) in reloaded.records


@pytest.mark.parametrize("metadata_mode", ["full", "numeric_only", "none"])
def test_padding_and_metadata_modes_for_nested_metadata(metadata_mode: str) -> None:
    bundle = _load_nested(metadata_mode=metadata_mode)
    with bundle.iter_host() as it:
        first, final = list(it)

    np.testing.assert_array_equal(final["padding_mask"], [True, False])

    if metadata_mode == "none":
        assert "metadata" not in first
        assert "metadata" not in final
        return

    np.testing.assert_allclose(
        final["metadata"]["nested"]["score"], [0.3, 0.0], atol=1e-6
    )
    if metadata_mode == "full":
        assert list(final["metadata"]["clip_id"]) == ["clip-c", ""]
        assert list(final["metadata"]["nested"]["city"]) == ["Rome", ""]
    else:
        for batch in (first, final):
            assert "clip_id" not in batch["metadata"]
            assert "city" not in batch["metadata"]["nested"]
            assert "score" in batch["metadata"]["nested"]
