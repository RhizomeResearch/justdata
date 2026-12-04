"""Lazy picklable host RecordSource contracts for DCASE 2025 and local vision files."""

from __future__ import annotations

import io
from pathlib import Path
import pickle

import numpy as np
from PIL import Image
import pytest

from justdata.acoustic.host.sources.dcase2025 import (
    DCASE2025RecordSource,
    load_dcase2025_task1_splits,
)
from justdata.core.protocols import RecordSource
from justdata.sources import from_columns
from justdata.vision.host.decode import DecodeVisionImage

DCASE_FIXTURE = Path(__file__).parent / "acoustic" / "fixtures" / "dcase2025"


def _png_bytes(pixel: int, *, shape: tuple[int, int] = (8, 10)) -> bytes:
    buf = io.BytesIO()
    arr = np.full((shape[0], shape[1], 3), pixel, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("split", ["dev_train_25", "dev_test", "eval", "absent"])
def test_dcase_record_source_loads_fixture_splits_deterministically(split: str) -> None:
    (src,) = load_dcase2025_task1_splits(
        "dcase2025_task1", [split], DCASE_FIXTURE, decode_audio=False
    )
    assert isinstance(src, DCASE2025RecordSource)
    assert isinstance(src, RecordSource)
    assert len(src.source_digest()) == 64

    restored = pickle.loads(pickle.dumps(src))
    assert len(restored) == len(src)
    for idx in range(len(src)):
        assert restored.get_record_metadata(idx) == src.get_record_metadata(idx)
        assert restored[idx] == src[idx]


def test_dcase_undecoded_records_carry_path_window_label_and_metadata() -> None:
    (src,) = load_dcase2025_task1_splits(
        "dcase2025_task1", ["dev_train_25"], DCASE_FIXTURE, decode_audio=False
    )
    record = src[0]
    meta = src.get_record_metadata(0)

    assert set(record) == {"path", "start_time", "end_time", "label", "metadata"}
    assert src.record_keys() == frozenset(record)
    assert record["path"] == meta["path"]
    assert record["path"].endswith("airport-paris-loc1-0001-a.wav")
    assert (record["start_time"], record["end_time"]) == (0.0, 0.0)
    assert record["label"] == np.int64(0)
    assert record["metadata"] == meta
    assert meta["split"] == "dev_train_25"
    assert meta["device"] == "A"
    assert meta["scene_id"].dtype == np.int64
    assert meta["start_time"].dtype == np.float32
    assert meta["is_known_device"].dtype == np.bool_


def test_dcase_digest_hashes_manifest_bytes_or_index(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_bytes((DCASE_FIXTURE / "manifest.csv").read_bytes())
    (src,) = load_dcase2025_task1_splits(
        "dcase2025:manifest.csv", ["dev_test"], tmp_path, decode_audio=False
    )
    before = src.source_digest()
    assert src.describe_source()["kind"] == "dcase2025_task1"

    manifest.write_bytes(manifest.read_bytes() + b"\n")
    assert src.source_digest() != before

    records = [
        {
            "path": "/data/a.wav",
            "split": "eval",
            "dataset": "dcase2025_task1",
            "example_id": "eval:a",
            "clip_id": "0001",
            "source_id": "src",
            "start_time": 0.0,
            "end_time": 1.0,
            "filename": "a.wav",
            "scene_label": "airport",
            "scene_id": 0,
            "device": "A",
            "device_type": "real",
            "is_known_device": True,
            "city": "Paris",
            "location_id": "loc1",
            "segment_id": "0001",
            "source_recording_id": "src",
            "fold": "",
        }
    ]
    structural = DCASE2025RecordSource(records, split="eval", decode_audio=False)
    renamed = DCASE2025RecordSource(
        [records[0] | {"clip_id": "0002"}], split="eval", decode_audio=False
    )
    assert structural.source_digest() != renamed.source_digest()
    assert (
        structural.source_digest()
        == DCASE2025RecordSource(
            records, split="eval", decode_audio=False
        ).source_digest()
    )


def test_local_file_columns_stay_lazy_and_decode_on_every_read(tmp_path: Path) -> None:
    path = tmp_path / "lazy.png"
    src = from_columns(
        {"path": [str(path), str(path)], "label": [0, 1]}, path_columns=("path",)
    )
    decode = DecodeVisionImage()
    assert len(src) == 2
    assert src[0]["path"] == str(path)
    restored = pickle.loads(pickle.dumps(src))
    with pytest.raises(FileNotFoundError):
        decode(restored[0])

    for pixel in (11, 29):
        path.write_bytes(_png_bytes(pixel))
        for idx in range(len(src)):
            sample = decode(src[idx])
            assert sample["image"].shape == (8, 10, 3)
            np.testing.assert_array_equal(sample["image"], pixel)
            assert sample["metadata"]["filename"] == "lazy.png"
