"""Tests for Hugging Face vision RecordSource auto-detected mask decoding."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest

import justdata
from justdata.core.sources import get_source_loader
from justdata.core.specs import LoaderOptions, TopologySpec
import justdata.vision  # noqa: F401
from justdata.vision.host.sources.hf import (
    HFVisionRecordSource,
    load_huggingface_vision_splits,
)
from justdata.vision.specs import VisionClassificationSpec, VisionDINOv2Spec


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


def _image_only_hf_dataset(datasets: Any, num_examples: int) -> Any:
    png_rgb = _make_png(np.full((40, 40, 3), 90, dtype=np.uint8), mode="RGB")
    return datasets.Dataset.from_dict(
        {
            "image": [
                {"bytes": png_rgb, "path": f"u{i}.png"} for i in range(num_examples)
            ]
        }
    ).cast_column("image", datasets.Image(decode=True))


def test_hf_uri_loads_label_free_split_for_dinov2_and_rejects_classification_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    datasets = pytest.importorskip("datasets")
    ssl_ds = _image_only_hf_dataset(datasets, num_examples=4)
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: ssl_ds)
    options = LoaderOptions(global_batch_size=2, mode="train", seed=3, num_workers=0)

    dino_spec = VisionDINOv2Spec.from_preset("dinov2").replace(
        global_crop_size=32, local_crop_size=16, n_global_crops=2, n_local_crops=2
    )
    bundle = justdata.load(
        "hf:unit/ssl",
        "train",
        dino_spec,
        loader_options=options,
        topology=TopologySpec(),
        data_dir=tmp_path,
    )
    with bundle.iter_host() as it:
        batch = next(iter(it))
    assert batch["global_crops"].shape == (2, 2, 32, 32, 3)
    assert "label" not in batch

    cls_spec = VisionClassificationSpec(
        image_size=24, val_resize_size=None, augment_type="none", num_classes=3
    )
    with pytest.raises(ValueError, match=r"'label'.*no label column 'label'"):
        justdata.load(
            "hf:unit/ssl",
            "train",
            cls_spec,
            loader_options=options,
            topology=TopologySpec(),
            data_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="'image' and 'label' columns"):
        load_huggingface_vision_splits("hf:unit/ssl", ["train"], data_dir=tmp_path)

    label_only_ds = datasets.Dataset.from_dict({"label": [0]})
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: label_only_ds)
    loader = get_source_loader("hf:unit/no_image")
    with pytest.raises(ValueError, match=r"must contain an 'image' column\."):
        loader("hf:unit/no_image", ["train"], data_dir=tmp_path)


def test_hf_uri_query_selects_columns_and_rejects_bad_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    datasets = pytest.importorskip("datasets")
    png_rgb = _make_png(np.full((20, 20, 3), 70, dtype=np.uint8), mode="RGB")
    # CIFAR-10 on the Hugging Face Hub names its image column ``img``.
    cifar_like = datasets.Dataset.from_dict(
        {"img": [{"bytes": png_rgb, "path": "c0.png"}], "label": [7]}
    ).cast_column("img", datasets.Image(decode=True))
    requested: list[str] = []

    def load_dataset(name: str, *args: Any, **kwargs: Any) -> Any:
        requested.append(name)
        return cifar_like

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    loader = get_source_loader("hf:unit/cifar")

    with pytest.raises(ValueError, match=r"must contain an 'image' column\."):
        loader("hf:unit/cifar", ["train"], data_dir=tmp_path)

    (src,) = loader("hf:unit/cifar?image_column=img", ["train"], data_dir=tmp_path)
    assert requested[-1] == "unit/cifar"
    record = src[0]
    assert record["image"].shape == (20, 20, 3)
    assert record["label"] == np.int64(7)
    assert src.get_record_metadata(0)["dataset"] == "unit/cifar"

    for uri, message in (
        ("hf:unit/cifar?image=img", "Unsupported hf: option 'image'"),
        (
            "hf:unit/cifar?image_column=img&image_column=img",
            "Duplicate hf: option 'image_column'",
        ),
        ("hf:unit/cifar?image_column=", "requires a non-empty value"),
    ):
        with pytest.raises(ValueError, match=message):
            loader(uri, ["train"], data_dir=tmp_path)
