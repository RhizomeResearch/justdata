"""Official Real-IAD manifests and the PolypGen 2021 multicenter release."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Literal, get_args

from xylax.sources import from_records
from xylax.sources.tabular import TabularRecordSource
from xylax.vision.host.sources._catalog import TrainTestSplit

RealIADResolution = Literal["256", "512", "1024", "raw"]


def from_real_iad(
    root: str | Path,
    *,
    category: str,
    split: TrainTestSplit,
    resolution: RealIADResolution = "1024",
) -> TabularRecordSource:
    """Load one category's official multi-view split, one record per camera image."""
    if not re.fullmatch(r"[a-z0-9_]+", category):
        raise ValueError("category must be a Real-IAD category name")
    if split not in get_args(TrainTestSplit) or resolution not in get_args(
        RealIADResolution
    ):
        raise ValueError("invalid Real-IAD split or resolution")
    root = Path(root)
    manifests = root / "realiad_jsons"
    if (manifests / "realiad_jsons").is_dir():
        manifests /= "realiad_jsons"
    manifest = json.loads((manifests / f"{category}.json").read_text(encoding="utf-8"))
    prefix = Path(f"realiad_{resolution}") / category
    rows = []
    for sample in manifest[split]:
        path = Path(sample["image_path"])
        camera = re.search(r"_C([1-5])_", path.name)
        if camera is None or sample["category"] != category:
            raise ValueError(f"invalid Real-IAD camera or category for {path}")
        defect = sample["anomaly_class"]
        anomalous = defect != "OK"
        mask = sample["mask_path"]
        if anomalous and not mask:
            raise ValueError(f"anomalous Real-IAD image has no mask: {path}")
        rows.append(
            {
                "image": str(prefix / path),
                "mask": str(prefix / mask) if mask else None,
                "example_id": str(path),
                "label": int(anomalous),
                "known_background": not anomalous,
                "category": category,
                "object_id": str(Path(category) / path.parent),
                "camera_id": int(camera[1]),
                "anomaly_class": defect,
            }
        )
    if not rows:
        raise ValueError(f"empty Real-IAD {category}/{split} manifest")
    return from_records(
        rows,
        base_dir=root,
        path_columns=("image", "mask"),
        dataset_name="real_iad",
        split=split,
        stat_assets=True,
    )


def from_polypgen(root: str | Path, *, split: TrainTestSplit) -> TabularRecordSource:
    """Load PolypGen v3 with C6 held out, including stills and whole sequences."""
    if split not in get_args(TrainTestSplit):
        raise ValueError("PolypGen split must be train (C1–C5) or test (C6)")
    root = Path(root)
    test = split == "test"
    rows: list[dict[str, Any]] = []

    def add_group(directory: Path, group: str, *, negative: bool = False) -> None:
        images = directory if negative else directory / f"images_{group}"
        for image in sorted(images.glob("*.jpg")):
            # C3_EndoCV2021_00489_.jpg has a trailing '_' only on the image.
            mask = directory / f"masks_{group}" / f"{image.stem.rstrip('_')}_mask.jpg"
            if not negative and not mask.is_file():
                raise FileNotFoundError(
                    f"missing PolypGen annotation for {image}: {mask}"
                )
            rows.append(
                {
                    "example_id": str(image.relative_to(root)),
                    "image": str(image.relative_to(root)),
                    "mask": None if negative else str(mask.relative_to(root)),
                    "known_background": negative,
                    "group": group,
                    "center_group": "C6" if test else "C1-C5",
                }
            )

    for center in range(6, 7) if test else range(1, 6):
        add_group(root / f"data_C{center}", f"C{center}")
    # Ali et al., Fig. 7: positive and negative sequences are independently numbered.
    for number in range(16, 24) if test else range(1, 16):
        group = f"seq{number}"
        add_group(root / "sequenceData/positive" / group, group)
    for number in range(14, 24) if test else range(1, 14):
        group = f"seq{number}_neg"
        add_group(root / "sequenceData/negativeOnly" / group, group, negative=True)
    if not rows:
        raise FileNotFoundError(f"no PolypGen {split} frames under {root}")
    return from_records(
        rows,
        base_dir=root,
        path_columns=("image", "mask"),
        dataset_name="polypgen",
        split=split,
        stat_assets=True,
    )
