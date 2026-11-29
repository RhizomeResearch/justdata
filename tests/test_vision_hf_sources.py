"""Tests for Hugging Face vision RecordSource auto-detected mask decoding."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from justdata.core.sources import get_source_loader
import justdata.vision  # noqa: F401
from justdata.vision.host.sources.hf import (
    HFVisionRecordSource,
    load_huggingface_vision_splits,
)


def _make_png(arr: np.ndarray, *, mode: str | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(arr, mode=mode) if mode is not None else Image.fromarray(arr)
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_hf_vision_auto_detects_and_decodes_mask_and_panoptic_mask_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    datasets = pytest.importorskip("datasets")
    png_rgb = _make_png(np.full((6, 8, 3), 42, dtype=np.uint8), mode="RGB")
    png_mask = _make_png(np.full((6, 8), 3, dtype=np.uint8), mode="L")
    png_panoptic = _make_png(np.full((6, 8), 5, dtype=np.uint8), mode="L")

    seg_ds = (
        datasets.Dataset.from_dict(
            {
                "image": [{"bytes": png_rgb, "path": "subdir/img0.png"}],
                "label": [1],
                "mask": [{"bytes": png_mask, "path": "subdir/mask0.png"}],
            }
        )
        .cast_column("image", datasets.Image(decode=True))
        .cast_column("mask", datasets.Image(decode=True))
    )

    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: seg_ds)

    # Default hf: URI loader passes mask_column=None and must still cast + decode mask PNGs.
    loader = get_source_loader("hf:unit/seg")
    (src,) = loader("hf:unit/seg", ["train"], data_dir=tmp_path)
    assert isinstance(src, HFVisionRecordSource)
    assert src.dataset.features["image"].decode is False
    assert src.dataset.features["mask"].decode is False

    rec = src[0]
    assert rec["image"].shape == (6, 8, 3)
    assert rec["label"] == np.int64(1)
    assert rec["mask"].shape == (6, 8, 1)
    assert rec["mask"].dtype == np.uint8
    assert int(rec["mask"][0, 0, 0]) == 3

    # Panoptic mask column is auto-detected, cast decode=False, and decoded via decode_mask_payload.
    pan_ds = (
        datasets.Dataset.from_dict(
            {
                "image": [{"bytes": png_rgb, "path": "subdir/img0.png"}],
                "label": [2],
                "panoptic_mask": [{"bytes": png_panoptic, "path": "subdir/pan0.png"}],
            }
        )
        .cast_column("image", datasets.Image(decode=True))
        .cast_column("panoptic_mask", datasets.Image(decode=True))
    )
    pan_src = HFVisionRecordSource(pan_ds, dataset_name="unit/pan", split="train")
    assert pan_src.dataset.features["panoptic_mask"].decode is False
    pan_rec = pan_src[0]
    assert "mask" not in pan_rec
    assert pan_rec["panoptic_mask"].shape == (6, 8, 1)
    assert int(pan_rec["panoptic_mask"][0, 0, 0]) == 5

    # RGB mask PNG is rejected by decode_mask_png even when mask_column is auto-detected.
    bad_mask_ds = (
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
    bad_src = HFVisionRecordSource(
        bad_mask_ds, dataset_name="unit/badmask", split="train"
    )
    with pytest.raises(ValueError, match="8-bit grayscale PNG"):
        _ = bad_src[0]

    # Standard classification datasets without mask columns emit no mask keys.
    cls_ds = datasets.Dataset.from_dict(
        {
            "image": [{"bytes": png_rgb, "path": "c0.png"}],
            "label": [4],
        }
    ).cast_column("image", datasets.Image(decode=True))
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: cls_ds)
    (cls_src,) = load_huggingface_vision_splits(
        "hf:unit/cls", ["train"], data_dir=tmp_path
    )
    cls_rec = cls_src[0]
    assert "mask" not in cls_rec
    assert "panoptic_mask" not in cls_rec
    assert cls_rec["label"] == np.int64(4)
