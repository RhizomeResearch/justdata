"""Wild-Time's FMoW environments over WILDS v1.1 RGB images, without torch or pickle."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from xylax.sources import from_columns
from xylax.sources.tabular import TabularRecordSource
from xylax.vision.host.sources._catalog import TrainValSplit, TrainValTestSplit

WildTimeSplit = Literal["train", "heldout", "all"]

# FMoWDataset.category_to_idx (WILDS): fixed even when a year lacks a class.
_CLASSES = (
    "airport airport_hangar airport_terminal amusement_park aquaculture archaeological_site barn "
    "border_checkpoint burial_site car_dealership construction_site crop_field dam debris_or_rubble "
    "educational_institution electric_substation factory_or_powerplant fire_station flooded_road "
    "fountain gas_station golf_course ground_transportation_station helipad hospital "
    "impoverished_settlement interchange lake_or_pond lighthouse military_facility multi-unit_residential "
    "nuclear_powerplant office_building oil_or_gas_facility park parking_lot_or_garage place_of_worship "
    "police_station port prison race_track railway_bridge recreational_facility road_bridge runway "
    "shipyard shopping_mall single-unit_residential smokestack solar_farm space_facility stadium "
    "storage_tank surface_mine swimming_pool toll_booth tower tunnel_opening waste_disposal "
    "water_treatment_facility wind_farm zoo"
).split()
_LABELS: dict[str, int] = {name: i for i, name in enumerate(_CLASSES)}


def _partitions(year: int, split: WildTimeSplit) -> tuple[str, ...]:
    if year >= 2013:
        return ("val",) if year < 2016 else ("test",)
    if split == "heldout":
        return ("test",)
    # Wild-Time concatenates WILDS train, ID val, then (mode 2 only) ID test.
    return get_args(TrainValTestSplit if split == "all" else TrainValSplit)


def from_wild_time_fmow(
    root: str | Path, *, years: Sequence[int], split: WildTimeSplit
) -> TabularRecordSource:
    """Select calendar years (2002–2017) and official Wild-Time mode 0, 1 or 2.

    ``root`` contains WILDS's ``rgb_metadata.csv`` and ``images/rgb_img_<id>.png``.
    For Eval-Fix, train through 2015 and evaluate all records from 2016 and 2017.
    """
    selected = set(years)
    if not selected or any(
        type(y) is not int or y not in range(2002, 2018) for y in selected
    ):
        raise ValueError("years must select calendar years between 2002 and 2017")
    if split not in get_args(WildTimeSplit):
        raise ValueError("Wild-Time split must be train, heldout, or all")
    root = Path(root)
    partitions = {year: _partitions(year, split) for year in sorted(selected)}
    groups: dict[tuple[int, str], list[tuple[int, int]]] = {
        (year, part): [] for year, parts in partitions.items() for part in parts
    }
    with (root / "rgb_metadata.csv").open(newline="", encoding="utf-8") as handle:
        for image_id, row in enumerate(csv.DictReader(handle)):
            partition = row["split"]
            if partition == "seq":
                continue
            timestamp = datetime.fromisoformat(row["timestamp"])
            if timestamp.tzinfo is None:
                raise ValueError(f"FMoW timestamp lacks a UTC offset at row {image_id}")
            year = timestamp.astimezone(UTC).year
            group = groups.get((year, partition))
            if group is not None:
                group.append((image_id, _LABELS[row["category"]]))

    ids, labels, calendar_years = [], [], []
    for year, parts in partitions.items():
        records = [row for part in parts for row in groups.pop((year, part))]
        if year >= 2013 and split != "all":
            # The upstream split resets the legacy MT19937 stream for *each* year.
            order = np.random.RandomState(0).permutation(len(records))
            cut = int(0.9 * len(records))
            indices = order[:cut] if split == "train" else order[cut:]
            records = [records[i] for i in indices]
        for image_id, label in records:
            ids.append(image_id)
            labels.append(label)
            calendar_years.append(year)
    if not ids:
        raise ValueError(f"no Wild-Time FMoW {split} records for {sorted(selected)}")
    return from_columns(
        {
            "image": [f"images/rgb_img_{i}.png" for i in ids],
            "label": labels,
            "example_id": ids,
            "year": calendar_years,
            "image_id": ids,
        },
        base_dir=root,
        path_columns=("image",),
        stat_assets=True,
        metadata_columns=("year", "image_id"),
        dataset_name="wild_time_fmow",
        split=split,
    )
