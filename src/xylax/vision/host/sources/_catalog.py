"""Split, view and class definitions shared by registrations and source adapters."""

from __future__ import annotations

from typing import Literal

TrainValSplit = Literal["train", "val"]
TrainTestSplit = Literal["train", "test"]
TrainValTestSplit = Literal["train", "val", "test"]

ShiftView = Literal[
    "front", "left_stereo", "left_45", "left_90", "right_45", "right_90"
]

SHIFT_SEMANTIC_CLASS_NAMES: tuple[str, ...] = (
    "unlabeled",
    "building",
    "fence",
    "other",
    "pedestrian",
    "pole",
    "road line",
    "road",
    "sidewalk",
    "vegetation",
    "vehicle",
    "wall",
    "traffic sign",
    "sky",
    "ground",
    "bridge",
    "rail track",
    "guard rail",
    "traffic light",
    "static",
    "dynamic",
    "water",
    "terrain",
)
SHIFT_SEMANTIC_CLASS_VALUES: tuple[int, ...] = tuple(
    range(len(SHIFT_SEMANTIC_CLASS_NAMES))
)
SHIFT_INSTANCE_CLASS_NAMES: tuple[str, ...] = (
    "pedestrian",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
)
SHIFT_INSTANCE_CLASS_VALUES: tuple[int, ...] = tuple(
    range(len(SHIFT_INSTANCE_CLASS_NAMES))
)

__all__ = [
    "TrainValSplit",
    "TrainTestSplit",
    "TrainValTestSplit",
    "ShiftView",
    "SHIFT_SEMANTIC_CLASS_NAMES",
    "SHIFT_SEMANTIC_CLASS_VALUES",
    "SHIFT_INSTANCE_CLASS_NAMES",
    "SHIFT_INSTANCE_CLASS_VALUES",
]
