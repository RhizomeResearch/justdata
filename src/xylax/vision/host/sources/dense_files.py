"""Local source builders for the official semantic and panoptic releases."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any, get_args

from xylax.sources import from_records
from xylax.sources.tabular import TabularRecordSource
from xylax.vision.host.sources._catalog import TrainValSplit


def _paired_source(
    root: Path, dataset: str, split: str, pairs: list[tuple[Path, Path]]
) -> TabularRecordSource:
    if not pairs:
        raise FileNotFoundError(f"No {dataset} examples for {split!r} under {root}")
    rows = [
        {"image": str(image.relative_to(root)), "mask": str(mask.relative_to(root))}
        for image, mask in pairs
    ]
    return from_records(
        rows,
        base_dir=root,
        path_columns=("image", "mask"),
        stat_assets=True,
        dataset_name=dataset,
        split=split,
    )


def from_cityscapes(root: str | Path, *, split: TrainValSplit) -> TabularRecordSource:
    """Pair fine raw labelIds with leftImg8bit by city and frame (train/val)."""
    if split not in get_args(TrainValSplit):
        raise ValueError("Cityscapes fine labels require the train or val split")
    root = Path(root)
    images = sorted((root / "leftImg8bit" / split).glob("*/*_leftImg8bit.png"))
    pairs = [
        (
            image,
            root
            / "gtFine"
            / split
            / image.parent.name
            / (image.name.removesuffix("_leftImg8bit.png") + "_gtFine_labelIds.png"),
        )
        for image in images
    ]
    return _paired_source(root, "cityscapes", split, pairs)


def from_ade20k(root: str | Path, *, split: str) -> TabularRecordSource:
    """Read the SceneParse150 ADEChallengeData2016 layout, not annotations_instance."""
    if split not in ("training", "validation"):
        raise ValueError("ADEChallengeData2016 split must be training or validation")
    root = Path(root)
    images = sorted((root / "images" / split).glob("*.jpg"))
    return _paired_source(
        root,
        "ade20k",
        split,
        [
            (image, root / "annotations" / split / (image.stem + ".png"))
            for image in images
        ],
    )


def from_kitti_road(root: str | Path) -> TabularRecordSource:
    """Read labeled data_road/training examples, excluding the separate lane task."""
    root = Path(root)
    masks = sorted((root / "training/gt_image_2").glob("*_road_*.png"))
    return _paired_source(
        root,
        "kitti_road",
        "training",
        [
            (root / "training/image_2" / mask.name.replace("_road_", "_", 1), mask)
            for mask in masks
        ],
    )


def _panoptic_pairs(
    data: dict[str, Any],
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    images = {image["id"]: image for image in data["images"]}
    if len(images) != len(data["images"]):
        raise ValueError("duplicate COCO image ID")
    for annotation in data["annotations"]:
        image_id = annotation["image_id"]
        if image_id not in images:
            raise ValueError(
                f"unknown or duplicate COCO annotation image ID {image_id}"
            )
        yield images.pop(image_id), annotation
    if not data["annotations"] or images:
        raise ValueError("COCO images and panoptic annotations must match one-to-one")


def from_coco_panoptic(root: str | Path, *, split: str) -> TabularRecordSource:
    """Join COCO 2017 images and panoptic annotations by image ID, once on host."""
    if split not in ("train2017", "val2017"):
        raise ValueError("COCO panoptic split must be train2017 or val2017")
    root = Path(root)
    prefix = f"panoptic_{split}"
    with (root / "annotations" / f"{prefix}.json").open(encoding="utf-8") as handle:
        data = json.load(handle)
    rows = [
        {
            "image": str(Path(split) / image["file_name"]),
            "panoptic_mask": str(
                Path("annotations") / prefix / annotation["file_name"]
            ),
            "segments": annotation["segments_info"],
            "image_id": image["id"],
        }
        for image, annotation in _panoptic_pairs(data)
    ]
    return from_records(
        rows,
        base_dir=root,
        path_columns=("image", "panoptic_mask"),
        stat_assets=True,
        metadata_columns=["image_id"],
        dataset_name="coco_panoptic",
        split=split,
    )
