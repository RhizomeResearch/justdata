"""Compact host semantic target encoding (pure NumPy, JAX- and TF-free)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_CATEGORICAL_DTYPES: tuple[np.dtype[Any], ...] = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.int16),
    np.dtype(np.int32),
    np.dtype(np.int64),
)
_MAX_INT16_TARGETS = 32767


def _class_contract(
    class_values: Sequence[int],
    ignore_value: int,
) -> tuple[int, ...]:
    """Validate declared int32 class IDs and a distinct ignore ID."""
    values = tuple(class_values)
    if not values or any(type(value) is not int for value in values):
        raise ValueError("class_values must contain integer class IDs")
    if len(set(values)) != len(values):
        raise ValueError("class_values must be unique")
    if len(values) > _MAX_INT16_TARGETS:
        raise ValueError(
            f"class_values length ({len(values)}) exceeds int16 target_index_map capacity ({_MAX_INT16_TARGETS})"
        )
    if type(ignore_value) is not int or ignore_value in values:
        raise ValueError("ignore_value must be an integer distinct from class_values")
    if any(not -(2**31) <= value < 2**31 for value in (*values, ignore_value)):
        raise ValueError("class_values and ignore_value must fit int32")
    return values


def _categorical_mask(mask: Any) -> np.ndarray:
    """Return a contiguous integer HW mask, accepting a trailing singleton channel."""
    arr = np.asarray(mask)
    if arr.dtype not in _CATEGORICAL_DTYPES:
        raise TypeError(
            "categorical mask must have uint8/uint16/int16/int32/int64 dtype"
        )
    if arr.ndim == 3:
        if arr.shape[-1] != 1:
            raise ValueError(
                f"categorical mask must have shape [H, W] or [H, W, 1]; got {arr.shape}"
            )
        arr = arr[:, :, 0]
    elif arr.ndim != 2:
        raise ValueError(
            f"categorical mask must have shape [H, W] or [H, W, 1]; got {arr.shape}"
        )
    return np.ascontiguousarray(arr)


def _assert_declared_labels(
    mask: np.ndarray,
    class_values: Sequence[int] | np.ndarray,
    ignore_value: int | np.integer[Any],
) -> None:
    """Require every mask value to be a declared class or the ignore value."""
    info = np.iinfo(mask.dtype)
    fill = int(ignore_value)
    if fill < int(info.min) or fill > int(info.max):
        raise ValueError("ignore value does not fit mask dtype")
    allowed = np.concatenate(
        [
            np.asarray(class_values, dtype=np.int64).ravel(),
            np.array([fill], dtype=np.int64),
        ]
    )
    allowed_set = set(allowed.tolist())
    unique_labels = np.unique(mask.astype(np.int64, copy=False))
    if not all(int(label) in allowed_set for label in unique_labels.tolist()):
        raise ValueError("mask contains undeclared class/ignore values")


def _validate_rgb_image_hwc(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"image must have shape [H, W, 3]; got {arr.shape}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError("image spatial dimensions must be positive")
    return arr


def _validate_annotation_valid_mask(
    value: Any,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    valid = np.asarray(value)
    if valid.dtype != np.bool_:
        raise TypeError("annotation_valid_mask must be boolean")
    if valid.shape != expected_shape:
        raise ValueError(
            f"annotation validity size mismatch: {valid.shape} vs {expected_shape}"
        )
    return np.ascontiguousarray(valid, dtype=np.bool_)


def _validate_bool_scalar(value: Any, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype == np.bool_:
        return bool(value.item())
    raise TypeError(f"{name} must be boolean")


def expand_target_index_map(
    target_index_map: np.ndarray,
    max_targets: int,
    *,
    target_valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Expand ``int16[H, W]`` (or ``[B, H, W]``) ``target_index_map`` into boolean masks.

    Indices ``0..max_targets-1`` map to their corresponding slot; ``-1`` (void /
    unassigned) maps to all-``False``. When ``target_valid_mask`` is supplied,
    inactive slots are additionally masked off.
    """
    if (
        isinstance(max_targets, bool)
        or not isinstance(max_targets, int)
        or max_targets < 1
    ):
        raise ValueError(
            f"max_targets must be a positive integer; got {max_targets!r}."
        )
    idx = np.asarray(target_index_map)
    if not np.issubdtype(idx.dtype, np.integer):
        raise TypeError(f"target_index_map must have integer dtype; got {idx.dtype}.")
    slots = np.arange(max_targets, dtype=np.int32)
    idx32 = idx.astype(np.int32, copy=False)
    if idx32.ndim == 2:
        masks = idx32[np.newaxis, :, :] == slots[:, np.newaxis, np.newaxis]
        if target_valid_mask is not None:
            valid = np.asarray(target_valid_mask, dtype=bool)
            masks = masks & valid[:, np.newaxis, np.newaxis]
        return np.ascontiguousarray(masks, dtype=np.bool_)
    if idx32.ndim == 3:
        masks = (
            idx32[:, np.newaxis, :, :] == slots[np.newaxis, :, np.newaxis, np.newaxis]
        )
        if target_valid_mask is not None:
            valid = np.asarray(target_valid_mask, dtype=bool)
            masks = masks & valid[:, :, np.newaxis, np.newaxis]
        return np.ascontiguousarray(masks, dtype=np.bool_)
    raise ValueError(f"target_index_map must have rank 2 or 3; got shape {idx.shape}.")


def semantic_map_to_targets(
    mask: Any | None,
    *,
    class_values: Sequence[int],
    ignore_value: int,
    pixel_valid_mask: Any,
    example_valid: Any = True,
) -> dict[str, np.ndarray]:
    """Convert one HW/HW1 semantic map into compact 1D tables + ``int16[H, W]`` index map.

    Slots follow ``class_values`` order (``0..T-1``). Pixels that are invalid,
    ignored, unlabelled, or belong to an invalid example receive ``-1`` in
    ``target_index_map``. Device-side expansion turns ``target_index_map`` into
    4D boolean ``targets["masks"]``.
    """
    values = _class_contract(class_values, ignore_value)
    num_slots = len(values)

    spatial_valid = np.asarray(pixel_valid_mask)
    if spatial_valid.dtype != np.bool_:
        raise TypeError("pixel_valid_mask must be boolean")
    if spatial_valid.ndim != 2:
        raise ValueError(
            f"pixel_valid_mask must have shape [H, W]; got {spatial_valid.shape}"
        )
    row_valid = _validate_bool_scalar(example_valid, "example_valid")

    class_ids = np.asarray(values, dtype=np.int32)
    class_indices = np.arange(num_slots, dtype=np.int32)
    height, width = int(spatial_valid.shape[0]), int(spatial_valid.shape[1])

    if mask is None:
        if np.any(spatial_valid):
            raise ValueError("a missing mask requires entirely false pixel validity")
        refined_valid = np.zeros((height, width), dtype=np.bool_)
        target_index_map = np.full((height, width), -1, dtype=np.int16)
        target_valid = np.zeros((num_slots,), dtype=np.bool_)
    else:
        cat_mask = _categorical_mask(mask)
        if cat_mask.shape != spatial_valid.shape:
            raise ValueError(
                f"mask/validity size mismatch: {cat_mask.shape} vs {spatial_valid.shape}"
            )
        _assert_declared_labels(cat_mask, class_ids, ignore_value)
        labels = cat_mask.astype(np.int64, copy=False)
        refined_valid = np.ascontiguousarray(
            spatial_valid & (labels != int(ignore_value)) & row_valid,
            dtype=np.bool_,
        )
        target_index_map = np.full((height, width), -1, dtype=np.int16)
        target_valid = np.zeros((num_slots,), dtype=np.bool_)

        if np.any(refined_valid):
            order = np.argsort(class_ids.astype(np.int64))
            sorted_ids = class_ids.astype(np.int64)[order]
            sorted_slots = order.astype(np.int16)

            valid_labels = labels[refined_valid]
            pos = np.searchsorted(sorted_ids, valid_labels)
            slots_for_valid = sorted_slots[pos]
            target_index_map[refined_valid] = slots_for_valid

            present_slots = np.unique(slots_for_valid)
            target_valid[present_slots] = True

    return {
        "class_ids": class_ids,
        "class_indices": class_indices,
        "target_index_map": target_index_map,
        "target_valid_mask": target_valid,
        "pixel_valid_mask": refined_valid,
        "num_targets": np.asarray(int(np.sum(target_valid)), dtype=np.int32),
        "supervision_valid": np.asarray(bool(np.any(target_valid)), dtype=np.bool_),
    }


def with_semantic_targets(
    sample: dict[str, Any],
    *,
    class_values: Sequence[int],
    ignore_value: int,
) -> dict[str, Any]:
    """Attach compact semantic targets after paired geometry while preserving provenance."""
    if "targets" in sample:
        raise ValueError("sample already contains targets")
    if "pixel_valid_mask" not in sample:
        raise ValueError("sample requires pixel_valid_mask")
    targets = semantic_map_to_targets(
        sample.get("mask"),
        class_values=class_values,
        ignore_value=ignore_value,
        pixel_valid_mask=sample["pixel_valid_mask"],
        example_valid=sample.get("padding_mask", True),
    )
    return sample | {"targets": targets}


@dataclass(frozen=True)
class SemanticTargetsTransform:
    """Picklable deterministic ``HostTransform`` attaching compact semantic targets."""

    class_values: tuple[int, ...]
    ignore_value: int = 255

    def __post_init__(self) -> None:
        validated = _class_contract(self.class_values, self.ignore_value)
        object.__setattr__(self, "class_values", validated)

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        return with_semantic_targets(
            sample,
            class_values=self.class_values,
            ignore_value=self.ignore_value,
        )


__all__ = [
    "SemanticTargetsTransform",
    "expand_target_index_map",
    "semantic_map_to_targets",
    "with_semantic_targets",
]
