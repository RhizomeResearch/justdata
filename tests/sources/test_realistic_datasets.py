"""Offline miniatures of common benchmark layouts loaded end to end (< 10 MiB on disk)."""

from __future__ import annotations

import importlib
import io
import json
import os
from pathlib import Path
from typing import Any
import wave

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

import justdata
import justdata.acoustic  # noqa: F401
from justdata.acoustic.presets import (
    ast_audioset_16k_10s_fbank128,
    ast_esc50_16k_5s_fbank128,
    ast_speechcommands_16k_1s_fbank128,
)
from justdata.core.specs import LoaderOptions
from justdata.sources import (
    from_arrow,
    from_arrow_table,
    from_folder,
    from_hf,
    from_manifest,
    wrap,
)
import justdata.vision  # noqa: F401
from justdata.vision.host.geometry import DenseGeometryConfig
from justdata.vision.specs import VisionClassificationSpec, VisionSegmentationSpec
from loader_harness import encode_rgb_png_bytes

MAX_FIXTURE_BYTES = 10 * 1024**2


def _import_optional(name: str) -> Any:
    # The optional-sources CI job sets this so a missing backend fails instead of skipping.
    if os.environ.get("JUSTDATA_REQUIRE_OPTIONAL_SOURCES") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


def _options(**overrides: Any) -> LoaderOptions:
    values: dict[str, Any] = {
        "global_batch_size": 2,
        "mode": "eval",
        "seed": 0,
        "num_workers": 0,
        "drop_remainder": False,
        "metadata_mode": "numeric_only",
    }
    values.update(overrides)
    return LoaderOptions(**values)


def _first_ready(source: Any, spec: Any, **overrides: Any) -> dict[str, Any]:
    bundle = justdata.load(source, spec, loader_options=_options(**overrides))
    with bundle.iter_ready() as ready_it:
        return next(ready_it)


def _rgb_png(seed: int, size: tuple[int, int] = (32, 32)) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (*size, 3), dtype=np.uint8)
    return encode_rgb_png_bytes(pixels)


def _wav(path: Path | None, *, seconds: float, sample_rate: int, seed: int) -> bytes:
    frames = int(seconds * sample_rate)
    pcm = (np.random.default_rng(seed).standard_normal(frames) * 2000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.tobytes())
    data = buf.getvalue()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


@pytest.fixture(autouse=True)
def _bounded_fixture_disk(tmp_path: Path):
    yield
    used = sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())
    assert used < MAX_FIXTURE_BYTES, f"fixture used {used} bytes"


# Vision -------------------------------------------------------------------------


def test_imagenet_class_folders_keep_train_indices_on_a_val_split_missing_synsets(
    tmp_path: Path,
) -> None:
    synsets = ["n01440764", "n01443537", "n01484850"]
    for split, present in (("train", synsets), ("val", synsets[1:])):
        for c, synset in enumerate(present):
            for i in range(2):
                path = tmp_path / split / synset / f"{synset}_{i}.JPEG"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(_rgb_png(10 * c + i))

    train = from_folder(tmp_path, split="train", dataset_name="imagenet")
    val = from_folder(tmp_path, split="val", dataset_name="imagenet")
    assert len(train) == 6 and len(val) == 4
    assert {val[i]["label"] for i in range(len(val))} == {1, 2}
    assert val.get_record_metadata(0)["class_name"] == "n01443537"

    spec = VisionClassificationSpec.from_preset("cifar").replace(num_classes=3)
    batch = _first_ready(val, spec)
    assert batch["image"].shape == (2, 3, 32, 32)
    np.testing.assert_array_equal(np.asarray(batch["label"]), [1, 1])


def _cifar_table(num: int = 4) -> pa.Table:
    return pa.table(
        {
            "img": pa.array([_rgb_png(i) for i in range(num)], pa.binary()),
            "label": pa.array([i % 10 for i in range(num)], pa.int64()),
        }
    )


def test_cifar10_routes_yield_identical_batches(tmp_path: Path) -> None:
    datasets = _import_optional("datasets")
    table = _cifar_table()
    arrow_path = tmp_path / "cifar10-test.arrow"
    with ipc.new_file(arrow_path, table.schema) as writer:
        writer.write_table(table, max_chunksize=2)
    parquet_path = tmp_path / "cifar10-test.parquet"
    pq.write_table(table, parquet_path)
    hf_ds = datasets.Dataset.from_dict(
        {
            "img": [
                {"bytes": b, "path": None} for b in table.column("img").to_pylist()
            ],
            "label": table.column("label").to_pylist(),
        }
    ).cast_column("img", datasets.Image())
    rows = table.to_pylist()

    columns = {"image": "img"}
    routes = {
        "hf": from_hf(hf_ds, split="test", columns=columns),
        "arrow": from_arrow(arrow_path, split="test", columns=columns),
        "parquet": from_arrow_table(
            pq.read_table(parquet_path), fingerprint="cifar10-test-v1", columns=columns
        ),
        "wrap": wrap(
            rows,
            adapter=lambda row: {"image": row["img"], "label": row["label"]},
            fingerprint="cifar10-test-rows-v1",
        ),
    }
    spec = VisionClassificationSpec.from_preset("cifar").replace(num_classes=10)
    batches = {name: _first_ready(source, spec) for name, source in routes.items()}
    reference = batches.pop("arrow")
    for name, batch in batches.items():
        np.testing.assert_array_equal(
            np.asarray(batch["image"]), np.asarray(reference["image"]), err_msg=name
        )
        np.testing.assert_array_equal(
            np.asarray(batch["label"]), np.asarray(reference["label"]), err_msg=name
        )


class _FakeBagzReader:
    """Random-access reader shaped like ``bagz.Reader`` / ``ArrayRecordReader`` sources."""

    def __init__(self, records: list[bytes]) -> None:
        self._records = records

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> bytes:
        return self._records[index]


def _decode_serialized(raw: bytes) -> dict[str, Any]:
    header, _, image = raw.partition(b"\n")
    return {"image": image, "label": json.loads(header)["label"]}


def test_wrapped_record_readers_deserialize_in_the_adapter() -> None:
    serialized = [
        json.dumps({"label": i % 10}).encode() + b"\n" + _rgb_png(i) for i in range(4)
    ]
    source = wrap(
        _FakeBagzReader(serialized),
        adapter=_decode_serialized,
        fingerprint="bagz-cifar-shard-0",
        dataset_name="cifar_bagz",
    )
    spec = VisionClassificationSpec.from_preset("cifar").replace(num_classes=10)
    batch = _first_ready(source, spec)
    assert batch["image"].shape == (2, 3, 32, 32)
    np.testing.assert_array_equal(np.asarray(batch["label"]), [0, 1])


def test_lars_style_manifest_serves_semantic_masks_and_mask_free_eval(
    tmp_path: Path,
) -> None:
    rows = []
    for i in range(2):
        (tmp_path / "images").mkdir(exist_ok=True)
        (tmp_path / "masks").mkdir(exist_ok=True)
        (tmp_path / "images" / f"{i}.png").write_bytes(_rgb_png(i, (24, 32)))
        mask = np.zeros((24, 32), dtype=np.uint8)
        mask[12:] = 2
        (tmp_path / "masks" / f"{i}.png").write_bytes(encode_rgb_png_bytes(mask))
        rows.append(f"images/{i}.png,masks/{i}.png,{i:04d}")
    manifest = tmp_path / "lars.csv"
    manifest.write_text("image,mask,example_id\n" + "\n".join(rows) + "\n")
    mask_free = tmp_path / "lars_test.csv"
    mask_free.write_text(
        "image,example_id\n" + "".join(f"images/{i}.png,{i:04d}\n" for i in range(2))
    )

    spec = VisionSegmentationSpec(
        recorded_geometry=True,
        geometry=DenseGeometryConfig(class_values=(0, 1, 2), patch_size=16),
        eval_canvas=(32, 32),
    )
    labeled = from_manifest(manifest, split_column=None)
    assert labeled[0]["example_id"] if "example_id" in labeled[0] else True
    batch = _first_ready(labeled, spec)
    masks = np.asarray(batch["targets"]["masks"])
    assert masks.shape[0] == 2 and masks.any()

    unlabeled = _first_ready(from_manifest(mask_free, split_column=None), spec)
    assert unlabeled["image"].shape[0] == 2


# Acoustic -----------------------------------------------------------------------


def test_esc50_manifest_folds_feed_the_ast_recipe(tmp_path: Path) -> None:
    lines = ["filename,fold,target,category"]
    for i in range(4):
        fold = 1 if i < 2 else 5
        name = f"{fold}-{100 + i}-A-{i}.wav"
        _wav(tmp_path / "audio" / name, seconds=5.0, sample_rate=16000, seed=i)
        lines.append(f"{name},{fold},{i},class{i}")
    manifest = tmp_path / "meta" / "esc50.csv"
    manifest.parent.mkdir()
    manifest.write_text("\n".join(lines) + "\n")

    def fold(split: str) -> Any:
        return from_manifest(
            manifest,
            base_dir=tmp_path / "audio",
            split_column="fold",
            split=split,
            columns={"path": "filename", "label": "target"},
            metadata_columns=["category"],
            dataset_name="esc50",
        )

    test_fold = fold("5")
    assert len(test_fold) == 2
    assert test_fold.get_record_metadata(0)["category"] == "class2"
    batch = _first_ready(test_fold, ast_esc50_16k_5s_fbank128())
    assert batch["features"].shape == (2, 512, 128)
    np.testing.assert_array_equal(np.asarray(batch["label"]).argmax(-1), [2, 3])


def test_speech_commands_folders_and_windowed_manifests(tmp_path: Path) -> None:
    words = ["no", "yes"]
    for c, word in enumerate(words):
        for i in range(2):
            _wav(
                tmp_path / "train" / word / f"speaker{i}_nohash_0.wav",
                seconds=1.0,
                sample_rate=16000,
                seed=10 * c + i,
            )
    spec = ast_speechcommands_16k_1s_fbank128()
    folder = from_folder(tmp_path, split="train", dataset_name="speech_commands")
    batch = _first_ready(folder, spec)
    assert batch["features"].shape == (2, 128, 128)

    _wav(tmp_path / "long.wav", seconds=2.0, sample_rate=16000, seed=99)
    manifest = tmp_path / "windows.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"path": "long.wav", "label": 0, "start_time": 0.0, "end_time": 1.0},
                {"path": "long.wav", "label": 1, "start_time": 1.0, "end_time": None},
            )
        )
        + "\n"
    )
    windows = from_manifest(manifest, split_column=None)
    bundle = justdata.load(windows, spec, loader_options=_options())
    with bundle.iter_host() as host_it:
        host_batch = next(host_it)
    np.testing.assert_array_equal(
        np.asarray(host_batch["waveform_length"]), [16000, 16000]
    )


def test_hf_speech_commands_audio_stays_undecoded_until_the_host(
    tmp_path: Path,
) -> None:
    datasets = _import_optional("datasets")
    ds = datasets.Dataset.from_dict(
        {
            "audio": [
                {
                    "bytes": _wav(None, seconds=1.0, sample_rate=16000, seed=i),
                    "path": f"yes/{i}.wav",
                }
                for i in range(2)
            ],
            "label": [3, 4],
        }
    ).cast_column("audio", datasets.Audio(sampling_rate=16000))
    source = from_hf(ds, dataset_name="speech_commands", split="validation")
    assert source.dataset.features["audio"].decode is False
    batch = _first_ready(source, ast_speechcommands_16k_1s_fbank128())
    np.testing.assert_array_equal(np.asarray(batch["label"]).argmax(-1), [3, 4])


def test_audioset_multilabel_jsonl_becomes_multi_hot_targets(tmp_path: Path) -> None:
    rows = []
    # Host batching needs equal-length label rows; negative entries pad and are ignored.
    for i, labels in enumerate(([0, 5], [137, -1])):
        name = f"clip{i}.wav"
        _wav(tmp_path / name, seconds=1.0, sample_rate=16000, seed=i)
        rows.append({"path": name, "labels": labels, "ytid": f"-{i}abc"})
    manifest = tmp_path / "audioset.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    source = from_manifest(
        manifest,
        split_column=None,
        columns={"label": "labels"},
        metadata_columns=["ytid"],
    )
    assert source.get_record_metadata(0)["ytid"] == "-0abc"
    batch = _first_ready(source, ast_audioset_16k_10s_fbank128())
    labels = np.asarray(batch["label"])
    assert labels.shape == (2, 527)
    np.testing.assert_array_equal(np.flatnonzero(labels[0]), [0, 5])
    np.testing.assert_array_equal(np.flatnonzero(labels[1]), [137])
