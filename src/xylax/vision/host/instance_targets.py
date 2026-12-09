"""Fixed-capacity instance boxes, tracks, 3D boxes, and masks: the instance dense
target family (pure NumPy)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, get_args

import numpy as np

from xylax.core.protocols import ArraySpec, BatchSchema
from xylax.core.specs import _require_bool, _require_float, _require_literal
from xylax.vision.host._targets import (
    _MAX_INT16_TARGETS,
    _class_values,
    _nested_inputs,
    _pad_rows,
    _require_target_capacity,
    _required_field,
    _TargetFamilyConfig,
)
from xylax.vision.host.geometry import (
    _CATEGORICAL_DTYPES,
    FamilySchema,
    _finite_float32,
)

if TYPE_CHECKING:
    from xylax.vision.host.geometry import SpatialView

InstanceOverflowPolicy = Literal["error", "keep_largest"]
_INSTANCE_OVERFLOW_POLICIES: frozenset[str] = frozenset(
    get_args(InstanceOverflowPolicy)
)
_INSTANCE_FIELDS = frozenset(
    {"boxes", "class_ids", "track_ids", "boxes_3d", "mask_index_map"}
)


def _float_rows(
    instances: Mapping[str, Any], key: str, width: int, count: int | None = None
) -> np.ndarray:
    """Return finite ``float32[count, width]`` rows (an empty sequence is zero rows)."""
    arr = _required_field(instances, "instances", key)
    if arr.size == 0:
        arr = arr.reshape(0, width)
    if arr.ndim != 2 or arr.shape[1] != width or count not in (None, arr.shape[0]):
        raise ValueError(
            f"instances.{key} must have shape [{'N' if count is None else count}, "
            f"{width}]; got {arr.shape}"
        )
    return _finite_float32(f"instances.{key}", arr)


def _int_rows(
    instances: Mapping[str, Any], key: str, count: int, dtype: type[np.integer[Any]]
) -> np.ndarray:
    arr = _required_field(instances, "instances", key)
    if arr.size == 0:
        arr = arr.astype(dtype).reshape(0)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"instances.{key} must have integer dtype; got {arr.dtype}")
    if arr.shape != (count,):
        raise ValueError(f"instances.{key} must have shape [{count}]; got {arr.shape}")
    info = np.iinfo(dtype)
    if count and (int(arr.min()) < info.min or int(arr.max()) > info.max):
        raise ValueError(f"instances.{key} must fit {np.dtype(dtype).name}")
    return np.ascontiguousarray(arr, dtype=dtype)


def _mask_index_map(
    instances: Mapping[str, Any], count: int, image_hw: tuple[int, int]
) -> np.ndarray:
    arr = _required_field(instances, "instances", "mask_index_map")
    if arr.dtype not in _CATEGORICAL_DTYPES:
        raise TypeError(
            "instances.mask_index_map must have uint8/uint16/int16/int32/int64 dtype"
        )
    if arr.shape != image_hw:
        raise ValueError(
            f"image/instances.mask_index_map size mismatch: {image_hw} vs {arr.shape}"
        )
    if count > _MAX_INT16_TARGETS:
        raise ValueError(
            f"instances.mask_index_map indexes {count} rows; int16 holds at most "
            f"{_MAX_INT16_TARGETS}"
        )
    if arr.size and (int(arr.min()) < -1 or int(arr.max()) >= count):
        raise ValueError(
            "instances.mask_index_map values must be -1 or an instance row index"
        )
    return np.ascontiguousarray(arr, dtype=np.int16)


@dataclass(frozen=True)
class InstanceTargetConfig(_TargetFamilyConfig):
    """Instance target family of ``VisionDenseSpec`` (batch key ``instances``).

    Reads the required original-frame ``instances`` mapping: ``boxes`` (xyxy
    continuous pixels, pixel ``c`` covering ``[c, c + 1)``), ``class_ids`` (each one
    of ``class_values``), and, when enabled, ``track_ids``, ``boxes_3d`` (center
    xyz, size ``(l, h, w)``, box-to-camera quaternion ``(w, x, y, z)``) and
    ``mask_index_map`` (``-1`` or the row of the instance owning each pixel).

    Replay maps boxes into model-input pixels clipped to the visible content and
    drops instances whose clipped width or height is below ``min_box_size``,
    whose visible fraction of the mapped box is below ``min_visible_fraction``,
    or, with ``masks``, that keep no mask pixel. Kept rows come first in input
    order, padded to ``max_instances`` with zeros and ``valid_mask=False``. More
    kept rows than ``max_instances`` raise under ``"error"``; ``"keep_largest"``
    keeps the largest clipped boxes (earlier rows win ties) and reports the rest
    in ``num_overflow``. ``class_indices`` are positions in ``class_values``, and
    ``mask_index_map`` is renumbered to kept rows (``-1`` elsewhere) for the
    device stage to expand into ``masks: bool[B, max_instances, H, W]``.
    """

    name: ClassVar[str] = "instances"
    input_keys: ClassVar[tuple[str, ...]] = ("instances",)
    required_input_keys: ClassVar[tuple[str, ...]] = input_keys
    prepare_fields: ClassVar[tuple[str, ...]] = (
        "class_values",
        "track_ids",
        "masks",
        "boxes_3d",
    )

    class_values: tuple[int, ...]
    max_instances: int = 128
    overflow_policy: InstanceOverflowPolicy = "error"
    track_ids: bool = False
    masks: bool = False
    boxes_3d: bool = False
    min_box_size: float = 1.0
    min_visible_fraction: float = 0.0

    def validate(self) -> Self:
        object.__setattr__(self, "class_values", _class_values(self.class_values))
        _require_target_capacity("max_instances", self.max_instances)
        _require_literal(
            "overflow_policy", self.overflow_policy, _INSTANCE_OVERFLOW_POLICIES
        )
        for flag in ("track_ids", "masks", "boxes_3d"):
            _require_bool(flag, getattr(self, flag))
        min_box_size = _require_float(
            "min_box_size", self.min_box_size, minimum=0.0, strict_min=True
        )
        visible = _require_float(
            "min_visible_fraction", self.min_visible_fraction, minimum=0.0, maximum=1.0
        )
        object.__setattr__(self, "min_box_size", min_box_size)
        object.__setattr__(self, "min_visible_fraction", visible)
        return self

    @property
    def index_map(self) -> tuple[str, int] | None:
        return ("mask_index_map", self.max_instances) if self.masks else None

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        instances = _nested_inputs(sample, "instances", _INSTANCE_FIELDS)
        boxes = _float_rows(instances, "boxes", 4)
        if np.any(boxes[:, 2:] < boxes[:, :2]):
            raise ValueError("instances.boxes must be xyxy with x2 >= x1 and y2 >= y1")
        count = int(boxes.shape[0])
        class_ids = _int_rows(instances, "class_ids", count, np.int32)
        undeclared = np.setdiff1d(class_ids, self.class_values)
        if undeclared.size:
            raise ValueError(
                f"instance class id {int(undeclared[0])} is not in class_values"
            )
        prepared = {"boxes": boxes, "class_ids": class_ids}
        if self.track_ids:
            prepared["track_ids"] = _int_rows(instances, "track_ids", count, np.int64)
        if self.boxes_3d:
            prepared["boxes_3d"] = _float_rows(instances, "boxes_3d", 10, count)
        if self.masks:
            prepared["mask_index_map"] = _mask_index_map(instances, count, image_hw)
        return {"instances": prepared}

    def replay(self, inputs: Mapping[str, Any], view: SpatialView) -> dict[str, Any]:
        instances = inputs["instances"]
        boxes, visible = view.boxes(instances["boxes"])
        size = boxes[:, 2:] - boxes[:, :2]
        keep = np.all(size >= self.min_box_size, axis=1) & (
            visible >= self.min_visible_fraction
        )
        if self.masks:
            index_map = view.categorical(instances["mask_index_map"], -1)
            pixels = np.bincount(index_map[index_map >= 0], minlength=keep.size)
            keep &= pixels > 0
        rows = np.flatnonzero(keep)
        overflow = max(rows.size - self.max_instances, 0)
        if overflow:
            if self.overflow_policy == "error":
                raise ValueError(
                    f"{rows.size} instances exceed max_instances={self.max_instances}; "
                    "raise max_instances or use overflow_policy='keep_largest'"
                )
            area = np.prod(size[rows], axis=1)
            largest = np.argsort(-area, kind="stable")[: self.max_instances]
            rows = np.sort(rows[largest])
        capacity = self.max_instances
        class_ids = instances["class_ids"][rows]
        replayed: dict[str, Any] = {
            "boxes": _pad_rows(boxes[rows], capacity),
            "class_ids": _pad_rows(class_ids, capacity),
            "class_indices": _pad_rows(
                np.array(
                    [self.class_values.index(c) for c in class_ids.tolist()],
                    dtype=np.int32,
                ),
                capacity,
            ),
            "valid_mask": np.arange(capacity) < rows.size,
            "num_instances": np.asarray(rows.size, dtype=np.int32),
            "num_overflow": np.asarray(overflow, dtype=np.int32),
        }
        if self.track_ids:
            replayed["track_ids"] = _pad_rows(instances["track_ids"][rows], capacity)
        if self.boxes_3d:
            replayed["boxes_3d"] = _pad_rows(
                view.boxes_3d(instances["boxes_3d"][rows]), capacity
            )
        if self.masks:
            # One trailing -1 entry so unowned pixels (index -1) stay -1.
            renumber = np.full(keep.size + 1, -1, dtype=np.int16)
            renumber[rows] = np.arange(rows.size, dtype=np.int16)
            replayed["mask_index_map"] = renumber[index_map]
        return replayed

    def schema(self, height: int, width: int) -> FamilySchema:
        cap = self.max_instances
        host: dict[str, ArraySpec | BatchSchema] = {
            "boxes": ArraySpec((None, cap, 4), "float32"),
            "class_ids": ArraySpec((None, cap), "int32"),
            "class_indices": ArraySpec((None, cap), "int32"),
            "valid_mask": ArraySpec((None, cap), "bool"),
            "num_instances": ArraySpec((None,), "int32"),
            "num_overflow": ArraySpec((None,), "int32"),
        }
        if self.track_ids:
            host["track_ids"] = ArraySpec((None, cap), "int64")
        if self.boxes_3d:
            host["boxes_3d"] = ArraySpec((None, cap, 10), "float32")
        if not self.masks:
            return host, {}
        host["mask_index_map"] = ArraySpec((None, height, width), "int16")
        return host, {"masks": ArraySpec((None, cap, height, width), "bool")}


__all__ = [
    "InstanceOverflowPolicy",
    "InstanceTargetConfig",
]
