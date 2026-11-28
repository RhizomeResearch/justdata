"""Panoptic segment validation, projection, and compact fixed-capacity targets (pure NumPy)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from justdata.vision.host.semantic_targets import (
    _CATEGORICAL_DTYPES,
    _MAX_INT16_TARGETS,
    _validate_bool_scalar,
)

_OVERFLOW_POLICIES = ("error", "exclude_supervision", "merge_by_category")
OverflowPolicy = Literal["error", "exclude_supervision", "merge_by_category"]


def decode_panoptic_rgb(rgb: Any) -> np.ndarray:
    """Decode COCO/LaRS RGB segment IDs ``R + 256*G + 65536*B`` as ``int64[H, W]``."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        raise TypeError("panoptic RGB mask must be uint8")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"panoptic RGB mask must have shape [H, W, 3]; got {arr.shape}"
        )
    rgb64 = arr.astype(np.int64)
    decoded = rgb64[..., 0] + rgb64[..., 1] * 256 + rgb64[..., 2] * 65536
    return np.ascontiguousarray(decoded, dtype=np.int64)


def _values(
    class_values: Sequence[int],
    thing_class_values: Sequence[int],
    void_value: int,
    max_segments: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    classes = tuple(class_values)
    things = tuple(thing_class_values)
    if (
        not classes
        or any(type(value) is not int or not 0 <= value < 2**31 for value in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("class_values must be unique nonnegative int32 IDs")
    if (
        any(type(value) is not int for value in things)
        or len(set(things)) != len(things)
        or not set(things) <= set(classes)
    ):
        raise ValueError("thing_class_values must be a unique subset of class_values")
    if type(void_value) is not int or not 0 <= void_value < 2**63:
        raise ValueError("void_value must be a nonnegative int64 ID")
    if type(max_segments) is not int or max_segments <= 0:
        raise ValueError("max_segments must be a positive integer")
    if max_segments > _MAX_INT16_TARGETS:
        raise ValueError(
            f"max_segments ({max_segments}) exceeds int16 target_index_map capacity ({_MAX_INT16_TARGETS})"
        )
    return classes, things


def _valid_sorted_segments(
    segments: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return valid segment IDs, categories, and crowd flags ordered by ID."""
    valid = segments["valid_mask"]
    ids = segments["segment_ids"][valid]
    categories = segments["category_ids"][valid]
    crowd = segments["is_crowd"][valid]
    order = np.argsort(ids, kind="stable")
    return ids[order], categories[order], crowd[order]


def _pad_segment_table(
    ids: np.ndarray,
    categories: np.ndarray,
    crowd: np.ndarray,
    max_segments: int,
    **columns: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pad a segment table to its static capacity, with valid rows first."""
    count = int(ids.shape[0])
    pad = max_segments - count
    if pad < 0:
        raise ValueError("segment capacity exceeded")

    def padded(value: np.ndarray) -> np.ndarray:
        pad_width = ((0, pad),) + ((0, 0),) * (value.ndim - 1)
        return np.ascontiguousarray(np.pad(value, pad_width, mode="constant"))

    valid_mask = np.zeros((max_segments,), dtype=np.bool_)
    valid_mask[:count] = True
    table: dict[str, np.ndarray] = {
        "segment_ids": padded(ids.astype(np.int64, copy=False)),
        "category_ids": padded(categories.astype(np.int32, copy=False)),
        "is_crowd": padded(crowd.astype(np.bool_, copy=False)),
        "valid_mask": valid_mask,
    }
    for key, value in columns.items():
        table[key] = padded(value)
    return table


def _validate_map_segments(
    mask: Any,
    source: Mapping[str, Any],
    classes: tuple[int, ...],
    void_value: int,
    max_segments: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Check exact map references without allocating RGB.

    Returns the int64 map and the valid table rows ordered by segment ID.
    """
    mask_arr = np.asarray(mask)
    if mask_arr.dtype not in _CATEGORICAL_DTYPES:
        raise TypeError("panoptic_mask must have an integer categorical dtype")
    if mask_arr.ndim != 2:
        raise ValueError(f"panoptic_mask must have shape [H, W]; got {mask_arr.shape}")
    mask64 = np.ascontiguousarray(mask_arr.astype(np.int64, copy=False))
    if mask64.size and int(mask64.min()) < 0:
        raise ValueError("panoptic_mask values must be non-negative")

    required = {"segment_ids", "category_ids", "is_crowd", "valid_mask"}
    if not isinstance(source, Mapping) or set(source.keys()) not in (
        required,
        required | {"area", "bbox"},
    ):
        raise ValueError(
            "segments requires segment_ids, category_ids, is_crowd, valid_mask"
        )

    segments: dict[str, np.ndarray] = {}
    expected_len: int | None = None
    for key, expected_dtype in (
        ("segment_ids", np.dtype(np.int64)),
        ("category_ids", np.dtype(np.int32)),
        ("is_crowd", np.dtype(np.bool_)),
        ("valid_mask", np.dtype(np.bool_)),
    ):
        value = np.asarray(source[key])
        if value.dtype != expected_dtype:
            raise TypeError(f"segments.{key} must be {expected_dtype.name}")
        if value.ndim != 1:
            raise ValueError(f"segments.{key} must be 1D; got shape {value.shape}")
        if expected_len is None:
            expected_len = int(value.shape[0])
        elif int(value.shape[0]) != expected_len:
            raise ValueError(
                f"segments.{key} length ({value.shape[0]}) does not match segment_ids ({expected_len})"
            )
        segments[key] = value

    ids, categories, crowd = _valid_sorted_segments(segments)
    if max_segments is not None and ids.size > max_segments:
        raise ValueError("segment capacity exceeded")
    if ids.size and int(ids.min()) < 0:
        raise ValueError("segment_ids must be non-negative")
    if ids.size and np.any(ids == void_value):
        raise ValueError("segment_ids must not contain void_value")
    if ids.size > 1 and np.any(ids[1:] == ids[:-1]):
        raise ValueError("duplicate segment ID")

    allowed_set = set(classes)
    if not all(int(c) in allowed_set for c in categories.tolist()):
        raise ValueError("undeclared panoptic category")

    unique_ids = np.unique(mask64)
    present = unique_ids[unique_ids != void_value]
    if not np.array_equal(present, ids):
        raise ValueError("panoptic map and segment table disagree")
    return mask64, ids, categories, crowd


def _lookup(
    mask: np.ndarray,
    ids: np.ndarray,
    categories: np.ndarray,
    crowd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map each pixel's segment ID to its category and crowd flag."""
    if ids.size == 0:
        return (
            np.zeros(mask.shape, dtype=np.int32),
            np.zeros(mask.shape, dtype=np.bool_),
        )
    flat = mask.ravel()
    indices = np.minimum(np.searchsorted(ids, flat), ids.size - 1)
    matched = ids[indices] == flat
    cat = np.where(matched, categories[indices], np.int32(0)).reshape(mask.shape)
    is_crowd = np.where(matched, crowd[indices], False).reshape(mask.shape)
    return cat, is_crowd


def validate_panoptic_sample(
    sample: Mapping[str, Any],
    *,
    class_values: Sequence[int],
    thing_class_values: Sequence[int],
    void_value: int = 0,
    max_segments: int,
) -> dict[str, Any]:
    """Return a sorted, padded segment table and verify exact map references."""
    classes, _ = _values(class_values, thing_class_values, void_value, max_segments)
    image = np.asarray(sample["image"])
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape [H, W, 3]; got {image.shape}")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image spatial dimensions must be positive")
    mask, ids, categories, crowd = _validate_map_segments(
        sample["panoptic_mask"], sample["segments"], classes, void_value, max_segments
    )
    if mask.shape != image.shape[:2]:
        raise ValueError(
            f"image/panoptic_mask size mismatch: {image.shape[:2]} vs {mask.shape}"
        )
    padded = _pad_segment_table(ids, categories, crowd, max_segments)
    result = dict(sample) | {
        "image": image,
        "panoptic_mask": mask,
        "segments": padded,
    }
    if "annotation_valid_mask" in sample:
        validity = np.asarray(sample["annotation_valid_mask"])
        if validity.dtype != np.bool_:
            raise TypeError("annotation_valid_mask must be boolean")
        if validity.shape != mask.shape:
            raise ValueError(
                f"annotation validity size mismatch: {validity.shape} vs {mask.shape}"
            )
        result["annotation_valid_mask"] = np.ascontiguousarray(validity, dtype=np.bool_)
    return result


def panoptic_map_to_semantic(
    mask: Any,
    segments: Mapping[str, Any],
    *,
    class_values: Sequence[int],
    thing_class_values: Sequence[int],
    semantic_values: Sequence[int],
    ignore_value: int = 255,
    void_value: int = 0,
    max_segments: int,
    annotation_valid_mask: Any | None = None,
    include_crowd: bool = True,
) -> np.ndarray:
    """Project source categories to semantic labels, retaining crowds by default."""
    classes, _ = _values(class_values, thing_class_values, void_value, max_segments)
    sem_tuple = tuple(int(v) for v in semantic_values)
    if len(sem_tuple) != len(classes):
        raise ValueError("semantic_values must match class_values")
    mask64, ids, categories, crowd = _validate_map_segments(
        mask, segments, classes, void_value, max_segments
    )
    category, crowd_pixels = _lookup(mask64, ids, categories, crowd)

    cat_to_sem = {
        cls_id: sem_id for cls_id, sem_id in zip(classes, sem_tuple, strict=True)
    }
    mapped = np.full(mask64.shape, int(ignore_value), dtype=np.int32)
    valid = mask64 != void_value
    if annotation_valid_mask is not None:
        ann = np.asarray(annotation_valid_mask)
        if ann.dtype != np.bool_:
            raise TypeError("annotation_valid_mask must be boolean")
        if ann.shape != mask64.shape:
            raise ValueError("annotation_valid_mask shape must match panoptic_mask")
        valid = valid & ann
    if not include_crowd:
        valid = valid & ~crowd_pixels

    if np.any(valid):
        # Map every valid pixel's category ID to its semantic ID.
        for cls_id, sem_id in cat_to_sem.items():
            mapped[valid & (category == cls_id)] = np.int32(sem_id)
    return mapped


def _things_with_own_target(
    thing_areas: np.ndarray,
    class_index: np.ndarray,
    num_classes: int,
    room: int,
    policy: str,
) -> np.ndarray:
    """Select the things that keep their own target when ``room`` targets remain.

    Things rank by valid area (descending), ties in target order, and the
    largest that fit are kept. Merging also needs one target for each category
    with things left over; a category left with a single thing keeps it as an
    instance, since it takes that target either way.
    """
    count = int(class_index.shape[0])
    if policy == "error":
        return np.ones((count,), dtype=np.bool_)
    if count == 0:
        if room < 0:
            raise ValueError("panoptic target capacity exceeded")
        return np.ones((0,), dtype=np.bool_)

    # Descending area with stable tie-breaking preserving target order.
    desc_order = np.argsort(-thing_areas, kind="stable")
    rank = np.empty((count,), dtype=np.int32)
    rank[desc_order] = np.arange(count, dtype=np.int32)

    kept = np.arange(count + 1, dtype=np.int32)
    needed = kept.copy()
    if policy == "merge_by_category":
        last = np.full((num_classes,), -1, dtype=np.int32)
        np.maximum.at(last, class_index, rank)
        needed = needed + np.sum(last[np.newaxis, :] >= kept[:, np.newaxis], axis=1)

    fit = int(np.sum(needed <= room)) - 1
    if fit < 0:
        raise ValueError("panoptic target capacity exceeded")
    own = rank < fit
    if policy == "merge_by_category":
        left = np.bincount(class_index[~own], minlength=num_classes)
        own = own | (left[class_index] == 1)
    return own


def _unique_in_order(values: np.ndarray) -> np.ndarray:
    """Return unique 1D int32 values preserving first-appearance order."""
    if values.size == 0:
        return np.zeros((0,), dtype=np.int32)
    seen: set[int] = set()
    ordered: list[int] = []
    for item in values.tolist():
        iv = int(item)
        if iv not in seen:
            seen.add(iv)
            ordered.append(iv)
    return np.asarray(ordered, dtype=np.int32)


def panoptic_map_to_targets(
    mask: Any,
    segments: Mapping[str, Any],
    *,
    class_values: Sequence[int],
    thing_class_values: Sequence[int],
    void_value: int = 0,
    max_segments: int,
    pixel_valid_mask: Any,
    example_valid: Any = True,
    overflow_policy: OverflowPolicy = "error",
) -> dict[str, np.ndarray]:
    """Build compact 1D panoptic target tables + 2D ``target_index_map: int16[H, W]``.

    ``max_segments`` is the target capacity; the segment table may hold more
    rows. Stuff targets come first in ``class_values`` order, then kept thing
    instances by category and segment ID, then optional merged overflow targets.
    Void, crowd, invalid, and excluded-overflow pixels receive ``-1`` in
    ``target_index_map``.
    """
    classes, things = _values(
        class_values, thing_class_values, void_value, max_segments
    )
    if overflow_policy not in _OVERFLOW_POLICIES:
        raise ValueError(f"overflow_policy must be one of {_OVERFLOW_POLICIES}")
    mask64, ids, categories, crowd = _validate_map_segments(
        mask, segments, classes, void_value
    )

    spatial = np.asarray(pixel_valid_mask)
    if spatial.dtype != np.bool_:
        raise TypeError("pixel_valid_mask must be boolean")
    if spatial.shape != mask64.shape:
        raise ValueError(
            f"panoptic_mask/pixel_valid_mask size mismatch: {mask64.shape} vs {spatial.shape}"
        )
    row_valid = _validate_bool_scalar(example_valid, "example_valid")

    category, crowd_pixels = _lookup(mask64, ids, categories, crowd)
    spatial = np.ascontiguousarray(
        spatial & row_valid & (mask64 != void_value) & ~crowd_pixels,
        dtype=np.bool_,
    )

    values = np.asarray(classes, dtype=np.int32)
    thing_set = set(things)
    cat_to_idx = {cls_id: idx for idx, cls_id in enumerate(classes)}
    isthing_class = np.array(
        [cls_id in thing_set for cls_id in classes], dtype=np.bool_
    )

    # Present stuff classes in configured class_values order.
    present_cats = (
        set(np.unique(category[spatial]).tolist()) if np.any(spatial) else set()
    )
    stuff_indices = np.asarray(
        [
            idx
            for idx, cls_id in enumerate(classes)
            if (not isthing_class[idx]) and (cls_id in present_cats)
        ],
        dtype=np.int32,
    )

    # Thing segments ordered by configured category order, then segment ID.
    seg_class_index = np.asarray(
        [cat_to_idx[int(c)] for c in categories.tolist()], dtype=np.int32
    )
    is_thing_seg = (
        isthing_class[seg_class_index] & ~crowd
        if seg_class_index.size
        else np.zeros((0,), dtype=np.bool_)
    )
    thing_seg_ids = ids[is_thing_seg]
    thing_class_idx = seg_class_index[is_thing_seg]
    order = np.argsort(thing_class_idx, kind="stable")
    thing_seg_ids = thing_seg_ids[order]
    thing_class_idx = thing_class_idx[order]

    if np.any(spatial) and thing_seg_ids.size > 0:
        present_seg_ids, present_counts = np.unique(mask64[spatial], return_counts=True)
        count_by_id = dict(
            zip(present_seg_ids.tolist(), present_counts.tolist(), strict=True)
        )
        thing_areas = np.asarray(
            [count_by_id.get(int(sid), 0) for sid in thing_seg_ids.tolist()],
            dtype=np.int32,
        )
    else:
        thing_areas = np.zeros((thing_seg_ids.size,), dtype=np.int32)

    present_thing = thing_areas > 0
    thing_seg_ids = thing_seg_ids[present_thing]
    thing_class_idx = thing_class_idx[present_thing]
    thing_areas = thing_areas[present_thing]

    own = _things_with_own_target(
        thing_areas,
        thing_class_idx,
        len(classes),
        max_segments - int(stuff_indices.size),
        overflow_policy,
    )
    overflow_seg_ids = thing_seg_ids[~own]
    num_overflow_things = int(overflow_seg_ids.size)

    if overflow_policy == "exclude_supervision" and overflow_seg_ids.size > 0:
        overflow_pixels = spatial & np.isin(mask64, overflow_seg_ids)
        spatial = np.ascontiguousarray(spatial & ~overflow_pixels, dtype=np.bool_)

    merged_indices = (
        _unique_in_order(thing_class_idx[~own])
        if overflow_policy == "merge_by_category"
        else np.zeros((0,), dtype=np.int32)
    )

    kept_seg_ids = thing_seg_ids[own]
    kept_class_idx = thing_class_idx[own]

    n_stuff = int(stuff_indices.size)
    n_thing = int(kept_seg_ids.size)
    n_merged = int(merged_indices.size)
    count = n_stuff + n_thing + n_merged
    if count > max_segments:
        raise ValueError("panoptic target capacity exceeded")

    # Build compact int16[H, W] target_index_map (-1 for void/crowd/invalid/excluded).
    target_index_map = np.full(mask64.shape, -1, dtype=np.int16)
    if np.any(spatial):
        for slot, ci in enumerate(stuff_indices.tolist()):
            target_index_map[spatial & (category == classes[ci])] = np.int16(slot)

        if n_thing > 0:
            thing_slots = np.arange(n_stuff, n_stuff + n_thing, dtype=np.int16)
            seg_order = np.argsort(kept_seg_ids)
            sorted_kept_ids = kept_seg_ids[seg_order]
            sorted_kept_slots = thing_slots[seg_order]

            flat_mask = mask64.ravel()
            flat_spatial = spatial.ravel()
            pos = np.searchsorted(sorted_kept_ids, flat_mask)
            pos_clipped = np.minimum(pos, n_thing - 1)
            matched = flat_spatial & (sorted_kept_ids[pos_clipped] == flat_mask)
            target_index_map.ravel()[matched] = sorted_kept_slots[pos_clipped[matched]]

        if n_merged > 0:
            overflow_pixels = spatial & np.isin(mask64, overflow_seg_ids)
            for offset, ci in enumerate(merged_indices.tolist()):
                slot = n_stuff + n_thing + offset
                target_index_map[overflow_pixels & (category == classes[ci])] = (
                    np.int16(slot)
                )

    indices = np.concatenate([stuff_indices, kept_class_idx, merged_indices]).astype(
        np.int32, copy=False
    )
    void64 = np.int64(void_value)
    target_ids = np.concatenate(
        [
            np.full((n_stuff,), void64, dtype=np.int64),
            kept_seg_ids.astype(np.int64, copy=False),
            np.full((n_merged,), void64, dtype=np.int64),
        ]
    )
    thing_flags = np.concatenate(
        [
            np.zeros((n_stuff,), dtype=np.bool_),
            np.ones((n_thing,), dtype=np.bool_),
            np.zeros((n_merged,), dtype=np.bool_),
        ]
    )

    pad = max_segments - count
    target_valid_mask = np.zeros((max_segments,), dtype=np.bool_)
    target_valid_mask[:count] = True

    return {
        "class_ids": np.ascontiguousarray(
            np.pad(values[indices], (0, pad), mode="constant"), dtype=np.int32
        ),
        "class_indices": np.ascontiguousarray(
            np.pad(indices, (0, pad), mode="constant"), dtype=np.int32
        ),
        "segment_ids": np.ascontiguousarray(
            np.pad(target_ids, (0, pad), mode="constant"), dtype=np.int64
        ),
        "is_thing": np.ascontiguousarray(
            np.pad(thing_flags, (0, pad), mode="constant"), dtype=np.bool_
        ),
        "target_index_map": target_index_map,
        "target_valid_mask": target_valid_mask,
        "pixel_valid_mask": spatial,
        "num_targets": np.asarray(count, dtype=np.int32),
        "num_overflow_things": np.asarray(num_overflow_things, dtype=np.int32),
        "supervision_valid": np.asarray(bool(np.any(spatial)), dtype=np.bool_),
    }


def with_panoptic_targets(
    sample: dict[str, Any],
    *,
    class_values: Sequence[int],
    thing_class_values: Sequence[int],
    void_value: int = 0,
    max_segments: int,
    overflow_policy: OverflowPolicy = "error",
) -> dict[str, Any]:
    """Attach compact panoptic targets after paired geometry while preserving provenance."""
    if "targets" in sample:
        raise ValueError("sample already contains targets")
    if "pixel_valid_mask" not in sample:
        raise ValueError("sample requires pixel_valid_mask")
    targets = panoptic_map_to_targets(
        sample["panoptic_mask"],
        sample["segments"],
        class_values=class_values,
        thing_class_values=thing_class_values,
        void_value=void_value,
        max_segments=max_segments,
        pixel_valid_mask=sample["pixel_valid_mask"],
        example_valid=sample.get("padding_mask", True),
        overflow_policy=overflow_policy,
    )
    return sample | {"targets": targets}


@dataclass(frozen=True)
class PanopticTargetsTransform:
    """Picklable deterministic ``HostTransform`` attaching compact panoptic targets."""

    class_values: tuple[int, ...]
    thing_class_values: tuple[int, ...]
    void_value: int = 0
    max_segments: int = 128
    overflow_policy: OverflowPolicy = "error"

    def __post_init__(self) -> None:
        classes, things = _values(
            self.class_values,
            self.thing_class_values,
            self.void_value,
            self.max_segments,
        )
        if self.overflow_policy not in _OVERFLOW_POLICIES:
            raise ValueError(f"overflow_policy must be one of {_OVERFLOW_POLICIES}")
        object.__setattr__(self, "class_values", classes)
        object.__setattr__(self, "thing_class_values", things)

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        return with_panoptic_targets(
            sample,
            class_values=self.class_values,
            thing_class_values=self.thing_class_values,
            void_value=self.void_value,
            max_segments=self.max_segments,
            overflow_policy=self.overflow_policy,
        )


__all__ = [
    "OverflowPolicy",
    "PanopticTargetsTransform",
    "decode_panoptic_rgb",
    "panoptic_map_to_semantic",
    "panoptic_map_to_targets",
    "validate_panoptic_sample",
    "with_panoptic_targets",
]
