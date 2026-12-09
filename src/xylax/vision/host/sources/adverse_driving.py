"""ACDC and MUSES frame-camera annotations in their extracted release layouts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, get_args

from xylax.sources import from_records
from xylax.sources.tabular import TabularRecordSource
from xylax.vision.host.sources._catalog import TrainValTestSplit
from xylax.vision.host.sources.dense_files import _panoptic_pairs

MusesTask = Literal["semantic", "panoptic", "image"]


def from_acdc(
    root: str | Path, *, split: TrainValTestSplit, weather: str | None = None
) -> TabularRecordSource:
    """Read adverse RGB frames, train IDs and independent invalid-region annotations."""
    conditions = ("fog", "night", "rain", "snow")
    if split not in get_args(TrainValTestSplit) or (
        weather is not None and weather not in conditions
    ):
        raise ValueError("invalid ACDC split or weather")
    root = Path(root)
    rows: list[dict[str, Any]] = []
    for condition in conditions if weather is None else (weather,):
        directory = Path(condition) / split
        for image in sorted((root / "rgb_anon" / directory).glob("*/*_rgb_anon.png")):
            frame = image.name.removesuffix("_rgb_anon.png")
            row = {
                "image": str(image.relative_to(root)),
                "example_id": str(directory / image.parent.name / frame),
                "weather": condition,
                "sequence": image.parent.name,
                "path_to_reference_frame": str(
                    Path("rgb_anon")
                    / condition
                    / f"{split}_ref"
                    / image.parent.name
                    / f"{frame}_rgb_ref_anon.png"
                ),
            }
            if split != "test":
                gt = Path("gt") / directory / image.parent.name
                row["mask"] = str(gt / f"{frame}_gt_labelTrainIds.png")
                row["uncertainty_mask"] = str(gt / f"{frame}_gt_invIds.png")
            rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no adverse ACDC frames for {split!r} under {root}")
    return from_records(
        rows,
        base_dir=root,
        dataset_name="acdc",
        split=split,
        stat_assets=True,
        path_columns=("image",)
        if split == "test"
        else ("image", "mask", "uncertainty_mask"),
    )


def from_muses(
    root: str | Path,
    *,
    split: TrainValTestSplit,
    task: MusesTask = "semantic",
    uncertainty: bool = False,
) -> TabularRecordSource:
    """Read selected frame-camera targets; other sensor paths remain relative metadata."""
    if split not in get_args(TrainValTestSplit) or task not in get_args(MusesTask):
        raise ValueError("invalid MUSES split or task")
    root = Path(root)
    scenes = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    annotations = {}
    if task == "panoptic":
        data = json.loads(
            (root / "gt_panoptic" / f"{split}.json").read_text(encoding="utf-8")
        )
        annotations = {
            image["id"]: annotation for image, annotation in _panoptic_pairs(data)
        }
    rows = []
    paths = ["image"]
    if task != "image":
        paths.append("mask" if task == "semantic" else "panoptic_mask")
    if uncertainty:
        paths.append("uncertainty_mask")
    for frame, scene in scenes.items():
        if scene["split"] != split:
            continue
        image = Path(scene["path_to_frame_camera"])
        # Only the selected payloads must be installed. Keep SDK sensor paths
        # relative to the release root, even for RGB-only installations.
        row = {
            k: v
            for k, v in scene.items()
            if k.startswith("path_to_")
            and not k.startswith("path_to_gt_")
            and k != "path_to_frame_camera"
        }
        row.update(
            image=str(image),
            example_id=frame,
            weather=scene["weather"],
            time_of_day=scene["time_of_day"],
        )
        relative = image.relative_to("frame_camera").parent
        if task == "semantic":
            row["mask"] = str(
                Path("gt_semantic") / relative / f"{frame}_gt_labelTrainIds.png"
            )
        elif task == "panoptic":
            if frame not in annotations:
                raise ValueError(f"missing MUSES panoptic annotation for {frame}")
            ann = annotations.pop(frame)
            row["panoptic_mask"] = str(Path("gt_panoptic") / ann["file_name"])
            row["segments"] = ann["segments_info"]
        if uncertainty:
            row["uncertainty_mask"] = scene["path_to_gt_uncertainty"]
        rows.append(row)
    if annotations:
        raise ValueError(
            "MUSES panoptic annotations reference frames missing from meta.json"
        )
    if not rows:
        raise FileNotFoundError(f"no MUSES {split} frames under {root}")
    return from_records(
        rows,
        base_dir=root,
        path_columns=paths,
        dataset_name="muses",
        split=split,
        stat_assets=True,
    )
