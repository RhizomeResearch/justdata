"""Annotation conventions used by the built-in dense dataset recipes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

# cityscapesScripts/helpers/labels.py, in trainId order. Also the inverse
# mapping for exporting predicted classes back to official labelIds.
CITYSCAPES_LABEL_IDS = (
    7,
    8,
    11,
    12,
    13,
    17,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    31,
    32,
    33,
)
_CITYSCAPES_TRAIN_IDS = np.full(256, 255, dtype=np.uint8)
_CITYSCAPES_TRAIN_IDS[list(CITYSCAPES_LABEL_IDS)] = np.arange(19, dtype=np.uint8)
_CITYSCAPES_TRAIN_IDS.flags.writeable = False


def cityscapes_train_ids(label_ids: np.ndarray) -> np.ndarray:
    """Map an official 8-bit labelIds PNG array to train IDs 0–18 or ignore 255."""
    if label_ids.dtype != np.uint8 or label_ids.ndim != 2:
        raise ValueError("Cityscapes labelIds must be a uint8 [H,W] mask")
    return _CITYSCAPES_TRAIN_IDS[label_ids]


def kitti_road_labels(rgb: np.ndarray) -> np.ndarray:
    """KITTI Road devkit: blue marks road and red marks the evaluation region."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("KITTI Road ground truth must be a uint8 RGB image")
    return np.where(rgb[..., 0] > 0, rgb[..., 2] > 0, np.uint8(255))


def coco_segments_table(
    segments_info: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    """Convert one COCO panoptic annotation's JSON rows to a xylax segment table."""
    ids, categories, crowd = [], [], []
    for row in segments_info:
        segment_id, category_id, iscrowd = row["id"], row["category_id"], row["iscrowd"]
        if type(segment_id) is not int or not 0 < segment_id < 2**24:
            raise ValueError(
                "COCO panoptic id must be a positive 24-bit RGB segment ID"
            )
        if (
            type(category_id) is not int
            or not 0 <= category_id < 2**31
            or iscrowd not in (0, 1)
        ):
            raise ValueError("invalid COCO panoptic category_id or iscrowd")
        ids.append(segment_id)
        categories.append(category_id)
        crowd.append(iscrowd)
    return {
        "segment_ids": np.asarray(ids, dtype=np.int64),
        "category_ids": np.asarray(categories, dtype=np.int32),
        "is_crowd": np.asarray(crowd, dtype=np.bool_),
        "valid_mask": np.ones(len(ids), dtype=np.bool_),
    }
