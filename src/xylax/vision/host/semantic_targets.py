"""Compact host semantic targets and the semantic dense target family (pure NumPy)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, get_args

import numpy as np

from xylax.core.specs import _require_bool, _require_int
from xylax.vision.annotations import cityscapes_train_ids, kitti_road_labels
from xylax.vision.host._targets import (
    _MAX_INT16_TARGETS,
    _class_values,
    _packed_target_schema,
    _TargetFamilyConfig,
)
from xylax.vision.host.decode import (
    PngMaskDecodeMode,
    _normalize_mask_dtype,
    decode_mask_payload,
    decode_rgb_payload,
    validate_image_file,
)
from xylax.vision.host.geometry import _CATEGORICAL_DTYPES, FamilySchema

if TYPE_CHECKING:
    from xylax.vision.host.geometry import SpatialView

# Mask dtypes small enough to check and pack through a per-value lookup table.
_LOOKUP_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
SemanticMaskEncoding = Literal["class_ids", "cityscapes_label_ids", "kitti_road_rgb"]


def _class_contract(
    class_values: Sequence[int],
    ignore_value: int,
) -> tuple[int, ...]:
    """Validate declared int32 class IDs and a distinct ignore ID."""
    values = _class_values(class_values)
    if len(values) > _MAX_INT16_TARGETS:
        raise ValueError(
            f"class_values length ({len(values)}) exceeds int16 target_index_map capacity ({_MAX_INT16_TARGETS})"
        )
    if type(ignore_value) is not int or ignore_value in values:
        raise ValueError("ignore_value must be an integer distinct from class_values")
    if not -(2**31) <= ignore_value < 2**31:
        raise ValueError("ignore_value must fit int32")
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
    declared = [*np.asarray(class_values, dtype=np.int64).ravel().tolist(), fill]
    if mask.dtype in _LOOKUP_DTYPES:
        allowed = np.zeros(int(info.max) + 1, dtype=np.bool_)
        allowed[[value for value in declared if 0 <= value <= int(info.max)]] = True
        valid = bool(allowed.take(mask).all())
    else:
        allowed_set = set(declared)
        valid = all(int(label) in allowed_set for label in np.unique(mask).tolist())
    if not valid:
        raise ValueError("mask contains undeclared class/ignore values")


def _class_slots(
    mask: np.ndarray, class_values: tuple[int, ...], valid: np.ndarray
) -> np.ndarray:
    """``int16`` slot of each ``valid`` pixel's class in ``class_values``, ``-1`` elsewhere.

    Every valid pixel must hold a declared class.
    """
    if mask.dtype in _LOOKUP_DTYPES:
        lookup = np.full(int(np.iinfo(mask.dtype).max) + 1, -1, dtype=np.int16)
        for slot, value in enumerate(class_values):
            if 0 <= value < lookup.size:
                lookup[value] = slot
        return np.where(valid, lookup.take(mask), np.int16(-1))
    slots = np.full(mask.shape, -1, dtype=np.int16)
    if np.any(valid):
        class_ids = np.asarray(class_values, dtype=np.int64)
        order = np.argsort(class_ids)
        positions = np.searchsorted(class_ids[order], mask[valid].astype(np.int64))
        slots[valid] = order.astype(np.int16)[positions]
    return slots


def _pack_semantic(
    mask: np.ndarray | None,
    class_values: tuple[int, ...],
    pixel_valid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pack a declared-label map whose ``pixel_valid`` already excludes ignored pixels."""
    num_slots = len(class_values)
    if mask is None:
        target_index_map = np.full(pixel_valid.shape, -1, dtype=np.int16)
    else:
        target_index_map = _class_slots(mask, class_values, pixel_valid)
    target_valid = (
        np.bincount(target_index_map[target_index_map >= 0], minlength=num_slots) > 0
    )
    return {
        "class_ids": np.asarray(class_values, dtype=np.int32),
        "class_indices": np.arange(num_slots, dtype=np.int32),
        "target_index_map": target_index_map,
        "target_valid_mask": target_valid,
        "num_targets": np.asarray(int(np.sum(target_valid)), dtype=np.int32),
        "supervision_valid": np.asarray(bool(np.any(target_valid)), dtype=np.bool_),
    }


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


def semantic_class_map(
    target_index_map: Any,
    *,
    class_values: Sequence[int],
    ignore_value: int,
) -> np.ndarray:
    """Class value of each pixel of a semantic ``target_index_map``, as ``int32``.

    Accepts ``[H, W]`` or batched ``[B, H, W]`` maps; slot ``i`` becomes
    ``class_values[i]`` and ``-1`` (unsupervised) becomes ``ignore_value``.
    """
    values = _class_contract(class_values, ignore_value)
    idx = np.asarray(target_index_map)
    if not np.issubdtype(idx.dtype, np.integer):
        raise TypeError(f"target_index_map must have integer dtype; got {idx.dtype}.")
    if idx.size and (int(idx.min()) < -1 or int(idx.max()) >= len(values)):
        raise ValueError(
            f"target_index_map values must lie in [-1, {len(values) - 1}] for "
            f"{len(values)} class_values"
        )
    # Index -1 selects the trailing ignore_value.
    return np.asarray((*values, ignore_value), dtype=np.int32)[idx]


def semantic_map_to_targets(
    mask: Any | None,
    *,
    class_values: Sequence[int],
    ignore_value: int,
    pixel_valid_mask: Any,
) -> dict[str, np.ndarray]:
    """Convert one HW/HW1 semantic map into compact 1D tables + ``int16[H, W]`` index map.

    Slots follow ``class_values`` order (``0..T-1``). Pixels that are invalid,
    ignored, or unlabelled receive ``-1`` in ``target_index_map``. Device-side
    expansion turns ``target_index_map`` into 4D boolean ``masks``.
    """
    values = _class_contract(class_values, ignore_value)

    spatial_valid = np.asarray(pixel_valid_mask)
    if spatial_valid.dtype != np.bool_:
        raise TypeError("pixel_valid_mask must be boolean")
    if spatial_valid.ndim != 2:
        raise ValueError(
            f"pixel_valid_mask must have shape [H, W]; got {spatial_valid.shape}"
        )

    if mask is None:
        if np.any(spatial_valid):
            raise ValueError("a missing mask requires entirely false pixel validity")
        return _pack_semantic(None, values, np.zeros(spatial_valid.shape, np.bool_))
    cat_mask = _categorical_mask(mask)
    if cat_mask.shape != spatial_valid.shape:
        raise ValueError(
            f"mask/validity size mismatch: {cat_mask.shape} vs {spatial_valid.shape}"
        )
    _assert_declared_labels(cat_mask, values, ignore_value)
    refined_valid = np.ascontiguousarray(
        spatial_valid & (cat_mask != np.asarray(ignore_value, dtype=cat_mask.dtype)),
        dtype=np.bool_,
    )
    return _pack_semantic(cat_mask, values, refined_valid)


@dataclass(frozen=True)
class SemanticTargetConfig(_TargetFamilyConfig):
    """Semantic class-map target family of ``VisionDenseSpec`` (batch key ``semantic``).

    Reads the optional original-frame ``mask`` (grayscale PNG bytes/path or integer
    ``[H, W]``/``[H, W, 1]`` array, decoded through ``decode_mask_payload`` with
    ``mask_dtype``) whose values must be ``class_values`` or ``ignore_value``.
    Replay nearest-resamples the mask and packs it (as ``semantic_map_to_targets``)
    into ``class_ids``, ``class_indices``, ``target_index_map``,
    ``target_valid_mask``, ``num_targets``, and ``supervision_valid``. Each pixel's
    label ships once, as its ``target_index_map`` slot: ``-1`` marks pixels outside
    the source frame, ignored, annotation-invalid, or without a mask, and
    ``semantic_class_map`` recovers class values. With ``expand_masks`` the device
    stage expands the index map into ``masks: bool[B, len(class_values), H, W]``.
    """

    name: ClassVar[str] = "semantic"
    input_keys: ClassVar[tuple[str, ...]] = ("mask",)
    required_input_keys: ClassVar[tuple[str, ...]] = ()
    prepare_fields: ClassVar[tuple[str, ...]] = (
        "class_values",
        "ignore_value",
        "mask_dtype",
        "encoding",
        "foreground_threshold",
    )

    class_values: tuple[int, ...]
    ignore_value: int = 255
    expand_masks: bool = True
    mask_dtype: PngMaskDecodeMode = "auto"
    encoding: SemanticMaskEncoding = "class_ids"
    foreground_threshold: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        if self.foreground_threshold is None:
            del data["foreground_threshold"]
        return data

    def validate(self) -> Self:
        values = _class_contract(tuple(self.class_values), self.ignore_value)
        if self.encoding not in get_args(SemanticMaskEncoding):
            raise ValueError(f"Unknown semantic mask encoding: {self.encoding!r}")
        if self.foreground_threshold is not None:
            _require_int(
                "foreground_threshold",
                self.foreground_threshold,
                minimum=1,
                maximum=255,
            )
            if self.encoding != "class_ids" or not {0, 1} <= {
                *values,
                self.ignore_value,
            }:
                raise ValueError(
                    "thresholded masks require class_ids with 0 and 1 as class or ignore values"
                )
        _require_bool("expand_masks", self.expand_masks)
        object.__setattr__(self, "class_values", values)
        # Stored as the mode string so np.uint8 / np.uint16 hash like "uint8" /
        # "uint16" in cache fingerprints.
        object.__setattr__(
            self,
            "mask_dtype",
            _normalize_mask_dtype(self.mask_dtype, allow_panoptic=False),
        )
        return self

    @property
    def index_map(self) -> tuple[str, int] | None:
        if not self.expand_masks:
            return None
        return ("target_index_map", len(self.class_values))

    def decode_mask(
        self, sample: Mapping[str, Any], *, image_hw: tuple[int, int] | None = None
    ) -> np.ndarray | None:
        """Decode native ground truth without geometry; only known negatives get a zero mask."""
        if sample.get("mask") is None:
            known_background = (sample.get("metadata") or {}).get(
                "known_background", False
            )
            if (
                self.foreground_threshold is None
                or not isinstance(known_background, (bool, np.bool_))
                or not known_background
            ):
                return None
            if image_hw is None:
                image = sample.get("image")
                if image is None:
                    image = sample["path"]
                if isinstance(image, (str, PathLike)):
                    width, height = validate_image_file(image)
                    image_hw = height, width
                else:
                    image_hw = decode_rgb_payload(image).shape[:2]
            return np.zeros(image_hw, dtype=np.uint8)
        if self.foreground_threshold is not None:
            gray = decode_rgb_payload(sample["mask"], source="binary mask")[..., 0]
            mask = (gray >= self.foreground_threshold).astype(np.uint8)
        elif self.encoding == "kitti_road_rgb":
            mask = kitti_road_labels(decode_rgb_payload(sample["mask"]))
        else:
            mask = decode_mask_payload(sample["mask"], dtype=self.mask_dtype)
            if self.encoding == "cityscapes_label_ids":
                mask = cityscapes_train_ids(mask)
        if image_hw is not None and mask.shape != image_hw:
            raise ValueError(f"image/mask size mismatch: {image_hw} vs {mask.shape}")
        _assert_declared_labels(mask, self.class_values, self.ignore_value)
        return mask

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]:
        mask = self.decode_mask(sample, image_hw=image_hw)
        return {} if mask is None else {"mask": mask}

    def replay(self, inputs: Mapping[str, Any], view: SpatialView) -> dict[str, Any]:
        if "mask" not in inputs:
            unlabelled = np.zeros_like(view.source_valid_mask)
            return _pack_semantic(None, self.class_values, unlabelled)
        mask = view.categorical(inputs["mask"], self.ignore_value)
        pixel_valid = view.label_valid_mask(
            mask != np.asarray(self.ignore_value, dtype=mask.dtype)
        )
        return _pack_semantic(mask, self.class_values, pixel_valid)

    def schema(self, height: int, width: int) -> FamilySchema:
        return _packed_target_schema(len(self.class_values), height, width)


__all__ = [
    "SemanticTargetConfig",
    "expand_target_index_map",
    "semantic_class_map",
    "semantic_map_to_targets",
]
