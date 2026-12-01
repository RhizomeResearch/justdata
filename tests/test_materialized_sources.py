"""Lazy picklable host RecordSource contracts for local audio, DCASE 2025, and vision files."""

from __future__ import annotations

import io
from pathlib import Path
import pickle
from typing import Any

import numpy as np
from PIL import Image
import pytest

from justdata.acoustic.host.sources.dcase2025 import (
    DCASE2025RecordSource,
    load_dcase2025_task1_splits,
)
from justdata.acoustic.host.sources.local import LocalAudioRecordSource
from justdata.core.protocols import RecordSource
from justdata.vision.host.sources.files import FilePairRecordSource


def _local_records(labels: list[object]) -> list[dict[str, object]]:
    return [
        {
            "path": f"/missing/{index}.wav",
            "label": label,
            "split": "eval",
            "clip_id": str(index),
            "source_id": "device-a",
            "start_time": 0.0,
            "end_time": 0.1,
            "dataset": "local",
            "example_id": f"é-{index}",
            "filename": f"{index}.wav",
        }
        for index, label in enumerate(labels)
    ]


def _png_bytes(pixel: int, *, shape: tuple[int, int] = (8, 10)) -> bytes:
    buf = io.BytesIO()
    arr = np.full((shape[0], shape[1], 3), pixel, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("labels", [[], [1, 2], ["airport"], [1, "park"]])
def test_local_audio_record_source_handles_label_types_metadata_and_pickling(
    labels: list[object],
) -> None:
    src = LocalAudioRecordSource(_local_records(labels), decode_audio=False)
    assert isinstance(src, RecordSource)
    assert len(src) == len(labels)
    assert len(src.source_digest()) == 64

    restored = pickle.loads(pickle.dumps(src))
    assert len(restored) == len(labels)
    for idx in range(len(labels)):
        meta = src.get_record_metadata(idx)
        assert meta["example_id"] == f"é-{idx}"
        assert restored.get_record_metadata(idx) == meta
        row = src[idx]
        assert row["example_id"] == f"é-{idx}"
        assert restored[idx] == row


@pytest.mark.parametrize("split", ["dev_train_25", "dev_test", "eval", "absent"])
def test_dcase_record_source_loads_fixture_splits_deterministically(split: str) -> None:
    fixture = Path(__file__).parent / "acoustic" / "fixtures" / "dcase2025"
    (src,) = load_dcase2025_task1_splits(
        "dcase2025_task1", [split], fixture, decode_audio=False
    )
    assert isinstance(src, DCASE2025RecordSource)
    assert isinstance(src, RecordSource)
    assert len(src.source_digest()) == 64

    restored = pickle.loads(pickle.dumps(src))
    assert len(restored) == len(src)
    for idx in range(len(src)):
        assert restored.get_record_metadata(idx) == src.get_record_metadata(idx)
        assert restored[idx] == src[idx]


@pytest.mark.parametrize("empty", [False, True])
def test_vision_file_pair_record_source_roundtrip_and_pickling(
    tmp_path: Path, empty: bool
) -> None:
    path = tmp_path / "image.png"
    path.write_bytes(_png_bytes(1))
    paths = [] if empty else [path, path]
    labels = [] if empty else [0, 1]

    src = FilePairRecordSource(paths, labels=labels, dataset_name="local", split="eval")
    assert isinstance(src, RecordSource)
    assert len(src) == len(paths)
    assert len(src.source_digest()) == 64

    restored = pickle.loads(pickle.dumps(src))
    for idx in range(len(src)):
        np.testing.assert_array_equal(restored[idx]["image"], src[idx]["image"])
        assert restored[idx]["label"] == src[idx]["label"]
        assert restored.get_record_metadata(idx) == src.get_record_metadata(idx)


def test_vision_file_pair_digest_tracks_per_record_metadata(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    path.write_bytes(_png_bytes(1))

    def digest(metadata: list[dict[str, Any]] | None) -> str:
        return FilePairRecordSource([path], metadata=metadata).source_digest()

    assert digest([{"example_id": "a"}]) != digest(None)
    assert digest([{"example_id": "a"}]) != digest([{"example_id": "b"}])
    assert digest([{"rank": np.int64(3)}]) == digest([{"rank": 3}])


def test_vision_file_pair_decoding_remains_lazy_and_repeats(tmp_path: Path) -> None:
    path = tmp_path / "lazy.png"
    src = FilePairRecordSource([path, path], labels=[0, 1], validate_headers=False)
    assert len(src) == 2
    assert src.get_record_metadata(0)["filename"] == "lazy.png"
    with pytest.raises(FileNotFoundError):
        _ = src[0]

    for pixel in (11, 29):
        path.write_bytes(_png_bytes(pixel))
        for idx in range(len(src)):
            sample = src[idx]
            assert sample["image"].shape == (8, 10, 3)
            np.testing.assert_array_equal(sample["image"], pixel)
