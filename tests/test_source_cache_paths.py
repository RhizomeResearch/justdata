import os
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

import justdata.vision  # noqa: F401
import justdata.core.sources as core_sources
from justdata.vision.sources import load_huggingface_vision_splits


class FakeHFVisionDataset:
    column_names = ["image", "label"]

    def __len__(self):
        return 1

    def iter(self, batch_size):
        yield {
            "image": [np.zeros((4, 4, 3), dtype=np.uint8)],
            "label": [0],
        }


def test_source_cache_dir_uses_uniform_default_root():
    assert core_sources.source_cache_dir(None, "zenodo", "123") == (
        Path.home() / ".cache" / "justdata" / "zenodo" / "123"
    )


def test_source_cache_dir_appends_parts_to_explicit_root(tmp_path):
    assert core_sources.source_cache_dir(tmp_path, "hf", "vision") == (
        tmp_path / "hf" / "vision"
    )


def test_tfds_source_uses_namespaced_cache_dir(monkeypatch, tmp_path):
    tfds = pytest.importorskip("tensorflow_datasets")
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return tf.data.Dataset.range(1)

    monkeypatch.setattr(tfds, "load", load_dataset)

    core_sources.load_tfds_splits("mnist", ["train"], data_dir=tmp_path)

    assert calls[0][1]["data_dir"] == os.fspath(tmp_path / "tfds")


def test_hf_vision_source_uses_namespaced_cache_dir(monkeypatch, tmp_path):
    datasets = pytest.importorskip("datasets")
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeHFVisionDataset()

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)

    ds = load_huggingface_vision_splits(
        "hf:unit/vision",
        ["train"],
        data_dir=tmp_path,
    )[0]

    assert calls[0][1]["cache_dir"] == os.fspath(tmp_path / "hf" / "vision")
    assert next(iter(ds))["image"].shape == (4, 4, 3)


# ---------------------------------------------------------------------------
# v2 host RecordSource cache paths, firewall, and guards (hf, tfds, files)
# ---------------------------------------------------------------------------

import io as _io  # noqa: E402
import pickle as _pickle  # noqa: E402
import subprocess as _subprocess  # noqa: E402
import sys as _sys  # noqa: E402
import types as _types  # noqa: E402

from PIL import Image as _PILImage  # noqa: E402

from justdata.core.protocols import RecordSource  # noqa: E402
from justdata.vision.host import decode as _host_decode  # noqa: E402
from justdata.vision.host.sources import source_cache_dir as v2_source_cache_dir  # noqa: E402
from justdata.vision.host.sources.files import FilePairRecordSource  # noqa: E402
from justdata.vision.host.sources.hf import (  # noqa: E402
    HFVisionRecordSource,
    load_huggingface_vision_splits as load_hf_v2_splits,
)
from justdata.vision.host.sources.tfds import (  # noqa: E402
    TFDSRecordSource,
    load_tfds_vision_splits as load_tfds_v2_splits,
)


def _make_png(arr: np.ndarray, *, mode: str | None = None) -> bytes:
    buf = _io.BytesIO()
    img = (
        _PILImage.fromarray(arr, mode=mode)
        if mode is not None
        else _PILImage.fromarray(arr)
    )
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_v2_source_cache_dir_matches_uniform_root(tmp_path):
    assert v2_source_cache_dir(None, "zenodo", "123") == (
        Path.home() / ".cache" / "justdata" / "zenodo" / "123"
    )
    assert v2_source_cache_dir(tmp_path, "hf", "vision") == (tmp_path / "hf" / "vision")


def test_v2_hf_source_import_does_not_load_pil_cv2_jax_or_tf():
    code = (
        "import sys\n"
        "import justdata.vision.host.sources.hf\n"
        "forbidden = ('PIL', 'cv2', 'jax', 'jaxlib', 'scipy', 'tensorflow', 'torch', 'grain', 'datasets')\n"
        "leaked = [m for m in forbidden if m in sys.modules]\n"
        "assert not leaked, f'Leaked on hf source import: {leaked}'\n"
    )
    proc = _subprocess.run(
        [_sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_v2_hf_vision_source_forces_decode_false_uses_guards_and_arrow_fingerprint(
    monkeypatch, tmp_path
):
    datasets = pytest.importorskip("datasets")
    png_rgb = _make_png(np.full((6, 8, 3), 42, dtype=np.uint8), mode="RGB")
    png_mask = _make_png(np.full((6, 8), 3, dtype=np.uint8), mode="L")
    arrow_ds = datasets.Dataset.from_dict(
        {
            "image": [{"bytes": png_rgb, "path": "subdir/sample0.png"}],
            "label": [7],
            "mask": [{"bytes": png_mask, "path": "subdir/mask0.png"}],
        }
    )
    # Explicitly start with decode=True to prove HFVisionRecordSource forces decode=False.
    arrow_ds = arrow_ds.cast_column("image", datasets.Image(decode=True))
    arrow_ds = arrow_ds.cast_column("mask", datasets.Image(decode=True))

    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return arrow_ds

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    (src,) = load_hf_v2_splits(
        "hf:unit/vision",
        ["train"],
        data_dir=tmp_path,
        mask_column="mask",
    )
    assert isinstance(src, HFVisionRecordSource)
    assert isinstance(src, RecordSource)
    assert calls[0][1]["cache_dir"] == os.fspath(tmp_path / "hf" / "vision")
    assert src.dataset.features["image"].decode is False
    assert src.dataset.features["mask"].decode is False

    meta = src.get_record_metadata(0)
    assert meta == {
        "dataset": "unit/vision",
        "split": "train",
        "example_id": "0",
        "filename": "sample0.png",
    }
    assert len(src.source_digest()) == 64

    item = src[0]
    assert item["image"].shape == (6, 8, 3)
    assert item["image"].dtype == np.uint8
    assert item["label"] == np.int64(7)
    assert item["mask"].shape == (6, 8, 1)
    assert item["mask"].dtype == np.uint8

    # Shared decode.py guards enforced on HF records
    monkeypatch.setattr(_host_decode, "_MAX_IMAGE_PIXELS", 20)
    with pytest.raises(ValueError, match="decoded pixels"):
        _ = src[0]
    monkeypatch.setattr(_host_decode, "_MAX_IMAGE_PIXELS", 64_000_000)

    # Pickle round-trip works cleanly
    restored = _pickle.loads(_pickle.dumps(src))
    np.testing.assert_array_equal(restored[0]["image"], item["image"])


def test_v2_hf_vision_source_rejects_rgb_mask_png():
    datasets = pytest.importorskip("datasets")
    png_rgb = _make_png(np.full((4, 4, 3), 10, dtype=np.uint8), mode="RGB")
    arrow_ds = (
        datasets.Dataset.from_dict(
            {
                "image": [{"bytes": png_rgb, "path": "a.png"}],
                "label": [0],
                "mask": [{"bytes": png_rgb, "path": "bad_rgb_mask.png"}],
            }
        )
        .cast_column("image", datasets.Image(decode=True))
        .cast_column("mask", datasets.Image(decode=True))
    )
    src = HFVisionRecordSource(
        arrow_ds, dataset_name="unit/badmask", split="train", mask_column="mask"
    )
    with pytest.raises(ValueError, match="8-bit grayscale PNG"):
        _ = src[0]


def test_v2_tfds_source_uses_namespaced_cache_dir_and_wraps_data_source(
    monkeypatch, tmp_path
):
    calls = []

    class FakeArrayRecordSource:
        def __init__(self):
            self.dataset_info = _types.SimpleNamespace(version="1.2.3")
            self._rows = [
                {"image": np.full((6, 6, 3), 5, dtype=np.uint8), "label": np.int64(2)},
                {
                    "image": _make_png(
                        np.full((6, 6, 3), 9, dtype=np.uint8), mode="RGB"
                    ),
                    "label": 4,
                },
            ]

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, idx):
            return self._rows[idx]

    def fake_data_source(name, *, split, data_dir):
        calls.append((name, split, data_dir))
        return FakeArrayRecordSource()

    fake_tfds = _types.SimpleNamespace(data_source=fake_data_source)
    monkeypatch.setitem(_sys.modules, "tensorflow_datasets", fake_tfds)

    (src,) = load_tfds_v2_splits("tfds:cifar10", ["train"], data_dir=tmp_path)
    assert isinstance(src, TFDSRecordSource)
    assert isinstance(src, RecordSource)
    assert calls == [("cifar10", "train", os.fspath(tmp_path / "tfds"))]
    assert len(src) == 2
    assert src[0]["image"].shape == (6, 6, 3)
    assert src[0]["label"] == np.int64(2)
    assert src[1]["image"].shape == (6, 6, 3)
    assert src[1]["label"] == np.int64(4)
    assert src.get_record_metadata(1) == {
        "dataset": "cifar10",
        "split": "train",
        "example_id": "1",
    }
    assert len(src.source_digest()) == 64

    # Pickle drops live handle and reopens via tfds.data_source lazily
    restored = _pickle.loads(_pickle.dumps(src))
    assert restored._ds is None
    assert restored[0]["label"] == np.int64(2)
    assert len(calls) == 2


def test_v2_file_pair_record_source_decodes_images_and_masks_with_guards(
    monkeypatch, tmp_path
):
    img_path = tmp_path / "img0.png"
    mask8_path = tmp_path / "mask0.png"
    mask16_path = tmp_path / "mask16.png"
    rgb_mask_path = tmp_path / "bad_rgb_mask.png"

    img_path.write_bytes(_make_png(np.full((8, 10, 3), 15, dtype=np.uint8), mode="RGB"))
    mask8_path.write_bytes(_make_png(np.full((8, 10), 2, dtype=np.uint8), mode="L"))
    mask16_path.write_bytes(_make_png(np.full((8, 10), 1024, dtype=np.uint16)))
    rgb_mask_path.write_bytes(
        _make_png(np.full((8, 10, 3), 1, dtype=np.uint8), mode="RGB")
    )

    src = FilePairRecordSource(
        [img_path],
        labels=[1],
        mask_paths=[mask8_path],
        mask_dtype=np.uint8,
        dataset_name="local_demo",
        split="val",
        validate_headers=True,
    )
    assert isinstance(src, RecordSource)
    assert len(src) == 1
    rec = src[0]
    assert rec["image"].shape == (8, 10, 3)
    assert rec["label"] == np.int64(1)
    assert rec["mask"].shape == (8, 10, 1)
    assert rec["mask"].dtype == np.uint8
    assert src.get_record_metadata(0)["filename"] == "img0.png"

    # 16-bit grayscale mask
    src16 = FilePairRecordSource(
        [img_path], mask_paths=[mask16_path], mask_dtype=np.uint16
    )
    rec16 = src16[0]
    assert rec16["mask"].dtype == np.uint16
    assert int(rec16["mask"][0, 0, 0]) == 1024

    # RGB mask rejected before Pillow decode
    src_bad = FilePairRecordSource(
        [img_path], mask_paths=[rgb_mask_path], mask_dtype=np.uint8
    )
    with pytest.raises(ValueError, match="8-bit grayscale PNG"):
        _ = src_bad[0]

    # Pickling round-trip & digest sensitivity
    digest_before = src.source_digest()
    restored = _pickle.loads(_pickle.dumps(src))
    np.testing.assert_array_equal(restored[0]["image"], rec["image"])
    img_path.write_bytes(
        _make_png(np.full((12, 10, 3), 33, dtype=np.uint8), mode="RGB")
    )
    assert src.source_digest() != digest_before
