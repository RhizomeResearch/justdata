"""Host-side Pillow classification, evaluation view, and DINOv2 multi-crop transforms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from PIL import Image

from xylax.vision.host.auto_augment import _require_rng
from xylax.vision.specs import (
    _VALID_CROP_TYPES as VALID_CROP_TYPES,
    _VALID_EVAL_VIEW_MODES as VALID_EVAL_VIEW_MODES,
    _VALID_INTERPOLATIONS as VALID_INTERPOLATIONS,
    _VALID_PAD_MODES as VALID_PAD_MODES,
    CropType,
    EvalViewMode,
    InterpolationMode,
    PadMode,
    _resolve_eval_view_resize_size,
    resolve_eval_resize_size,
)


def _resample_filter(interpolation: str) -> Image.Resampling:
    if interpolation == "bilinear":
        return Image.Resampling.BILINEAR
    if interpolation == "bicubic":
        return Image.Resampling.BICUBIC
    raise ValueError(
        f"Unsupported interpolation {interpolation!r}; expected 'bilinear' or 'bicubic'."
    )


def _normalize_size(size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, int) and not isinstance(size, bool):
        if size <= 0:
            raise ValueError(f"size must be positive; got {size}.")
        return size, size
    if isinstance(size, tuple) and len(size) == 2:
        h, w = size
        if (
            isinstance(h, bool)
            or isinstance(w, bool)
            or not isinstance(h, int)
            or not isinstance(w, int)
            or h <= 0
            or w <= 0
        ):
            raise ValueError(f"size dimensions must be positive ints; got {size!r}.")
        return h, w
    raise ValueError(f"size must be a positive int or (h, w) tuple; got {size!r}.")


def _validate_range(name: str, bounds: tuple[float, float]) -> None:
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise ValueError(f"{name} must be a (min, max) tuple; got {bounds!r}.")
    lo, hi = bounds
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0.0 or lo > hi:
        raise ValueError(f"{name} must satisfy 0 < min <= max; got {bounds!r}.")


def _validate_prob(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
        or value > 1.0
    ):
        raise ValueError(f"{name} must be in [0.0, 1.0]; got {value!r}.")


def eval_view_count(
    mode: EvalViewMode,
    num_crops: int = 1,
    include_flip: bool = False,
) -> int:
    """Return total number of evaluation views ``V`` for an ``EvalViewConfig``."""
    if mode not in VALID_EVAL_VIEW_MODES:
        raise ValueError(
            f"mode must be one of {sorted(VALID_EVAL_VIEW_MODES)}; got {mode!r}."
        )
    if isinstance(num_crops, bool) or not isinstance(num_crops, int) or num_crops <= 0:
        raise ValueError(f"num_crops must be a positive integer; got {num_crops!r}.")
    base_crops = num_crops if mode == "multi_crop" else 1
    return base_crops * (2 if include_flip else 1)


def eval_view_descriptors(
    image_size: int,
    *,
    mode: EvalViewMode = "center_crop",
    resize_size: int | Literal["auto"] | None = None,
    num_crops: int = 1,
    include_flip: bool = False,
    interpolation: InterpolationMode = "bilinear",
) -> tuple[dict[str, Any], ...]:
    """Return deterministic view descriptors matching ``EvalViewTransform`` ordering."""
    resolved_resize = _resolve_eval_view_resize_size(image_size, resize_size, mode)
    base_crops = num_crops if mode == "multi_crop" else 1
    if mode != "multi_crop" or base_crops == 1:
        crop_names = ("center",)
    elif base_crops == 5:
        crop_names = ("top_left", "top_right", "bottom_left", "bottom_right", "center")
    else:
        crop_names = tuple(f"grid_{idx}" for idx in range(base_crops))

    descriptors: list[dict[str, Any]] = []
    view_idx = 0
    for flipped in (False, True) if include_flip else (False,):
        for crop_idx, crop_name in enumerate(crop_names):
            descriptors.append(
                {
                    "view_index": view_idx,
                    "crop_index": crop_idx,
                    "crop_name": crop_name,
                    "flip": flipped,
                    "mode": mode,
                    "image_size": image_size,
                    "resize_size": resolved_resize,
                    "interpolation": interpolation,
                }
            )
            view_idx += 1
    return tuple(descriptors)


def resize_rgb_uint8(
    image: np.ndarray,
    size: int | tuple[int, int],
    *,
    interpolation: InterpolationMode = "bicubic",
    box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Antialiased Pillow ``uint8 [H, W, 3]`` resize with optional fused ``box`` crop."""
    target_h, target_w = _normalize_size(size)
    resample = _resample_filter(interpolation)
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if box is None and arr.shape[0] == target_h and arr.shape[1] == target_w:
        return arr
    pil_img = Image.fromarray(arr, mode="RGB")
    resized = pil_img.resize((target_w, target_h), resample=resample, box=box)
    return np.array(resized, dtype=np.uint8, copy=True)


def resize_short_side_uint8(
    image: np.ndarray,
    target_size: int,
    *,
    interpolation: InterpolationMode = "bilinear",
    torchvision_coordinates: bool = False,
) -> tuple[np.ndarray, float]:
    """Resize ``uint8 [H, W, 3]`` so the shorter side equals ``target_size``."""
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    min_side = float(min(h, w))
    scale = float(target_size) / min_side
    if torchvision_coordinates:
        new_h, new_w = h * target_size // min(h, w), w * target_size // min(h, w)
    else:
        new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    if new_h == h and new_w == w:
        return arr, scale
    resized = resize_rgb_uint8(arr, (new_h, new_w), interpolation=interpolation)
    return resized, scale


def center_crop_uint8(
    image: np.ndarray,
    crop_size: int | tuple[int, int],
    *,
    torchvision_coordinates: bool = False,
) -> np.ndarray:
    """Center-crop a ``uint8 [H, W, 3]`` array to ``crop_size``."""
    crop_h, crop_w = _normalize_size(crop_size)
    h, w = int(image.shape[0]), int(image.shape[1])
    if h < crop_h or w < crop_w:
        raise ValueError(
            f"Cannot center-crop ({crop_h}, {crop_w}) from image of shape ({h}, {w})."
        )
    top = round((h - crop_h) / 2) if torchvision_coordinates else (h - crop_h) // 2
    left = round((w - crop_w) / 2) if torchvision_coordinates else (w - crop_w) // 2
    return np.ascontiguousarray(image[top : top + crop_h, left : left + crop_w])


def sample_random_resized_crop_box(
    height: int,
    width: int,
    rng: np.random.Generator,
    *,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
) -> tuple[int, int, int, int]:
    """Sample a ``timm``/``torchvision``-parity ``(top, left, crop_h, crop_w)`` box."""
    area = float(height * width)
    log_ratio_lo = math.log(ratio[0])
    log_ratio_hi = math.log(ratio[1])

    for _ in range(10):
        target_area = area * float(rng.uniform(scale[0], scale[1]))
        aspect_ratio = math.exp(float(rng.uniform(log_ratio_lo, log_ratio_hi)))
        crop_w = int(round(math.sqrt(target_area * aspect_ratio)))
        crop_h = int(round(math.sqrt(target_area / aspect_ratio)))
        if 0 < crop_w <= width and 0 < crop_h <= height:
            top = int(rng.integers(0, height - crop_h + 1))
            left = int(rng.integers(0, width - crop_w + 1))
            return top, left, crop_h, crop_w

    in_ratio = float(width) / float(height)
    if in_ratio < ratio[0]:
        crop_w = width
        crop_h = max(1, min(height, int(round(crop_w / ratio[0]))))
    elif in_ratio > ratio[1]:
        crop_h = height
        crop_w = max(1, min(width, int(round(crop_h * ratio[1]))))
    else:
        crop_w = width
        crop_h = height
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    return top, left, crop_h, crop_w


def random_resized_crop_uint8(
    image: np.ndarray,
    size: int | tuple[int, int],
    rng: np.random.Generator,
    *,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
    interpolation: InterpolationMode = "bicubic",
) -> np.ndarray:
    """Apply antialiased ``timm``-parity Pillow RandomResizedCrop to ``uint8 [H, W, 3]``."""
    target_h, target_w = _normalize_size(size)
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    top, left, crop_h, crop_w = sample_random_resized_crop_box(
        h, w, rng, scale=scale, ratio=ratio
    )
    box = (float(left), float(top), float(left + crop_w), float(top + crop_h))
    return resize_rgb_uint8(
        arr, (target_h, target_w), interpolation=interpolation, box=box
    )


def _pad_uint8(image: np.ndarray, padding: int, pad_mode: PadMode) -> np.ndarray:
    if padding <= 0:
        return image
    pad_width = ((padding, padding), (padding, padding), (0, 0))
    if pad_mode == "CONSTANT":
        return np.pad(image, pad_width, mode="constant", constant_values=0)
    if pad_mode == "REFLECT":
        return np.pad(image, pad_width, mode="reflect")
    if pad_mode == "SYMMETRIC":
        return np.pad(image, pad_width, mode="symmetric")
    raise ValueError(
        f"Unsupported pad_mode {pad_mode!r}; expected one of {sorted(VALID_PAD_MODES)}."
    )


def random_crop_with_pad_uint8(
    image: np.ndarray,
    size: int | tuple[int, int],
    rng: np.random.Generator,
    *,
    padding: int = 4,
    pad_mode: PadMode = "REFLECT",
    interpolation: InterpolationMode = "bicubic",
) -> np.ndarray:
    """Pad an RGB uint8 image and extract a random ``(target_h, target_w)`` crop."""
    target_h, target_w = _normalize_size(size)
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.shape[0] + 2 * padding < target_h or arr.shape[1] + 2 * padding < target_w:
        arr = resize_rgb_uint8(arr, (target_h, target_w), interpolation=interpolation)
    padded = _pad_uint8(arr, padding, pad_mode)
    max_y = max(0, int(padded.shape[0]) - target_h)
    max_x = max(0, int(padded.shape[1]) - target_w)
    top = int(rng.integers(0, max_y + 1))
    left = int(rng.integers(0, max_x + 1))
    return np.ascontiguousarray(padded[top : top + target_h, left : left + target_w])


def validate_crop_params(
    *,
    image_size: int | tuple[int, int],
    crop_type: CropType,
    crop_scale: tuple[float, float],
    crop_ratio: tuple[float, float],
    padding: int,
    pad_mode: PadMode,
    interpolation: InterpolationMode,
    horizontal_flip_probability: float,
    vertical_flip_probability: float,
    image_key: str,
) -> None:
    """Validate common classification and paired-segmentation crop parameters."""
    _normalize_size(image_size)
    if crop_type not in VALID_CROP_TYPES:
        raise ValueError(
            f"Unsupported crop_type {crop_type!r}; expected one of "
            f"{sorted(VALID_CROP_TYPES)}."
        )
    _validate_range("crop_scale", crop_scale)
    _validate_range("crop_ratio", crop_ratio)
    if isinstance(padding, bool) or not isinstance(padding, int) or padding < 0:
        raise ValueError(f"padding must be a non-negative integer; got {padding!r}.")
    if pad_mode not in VALID_PAD_MODES:
        raise ValueError(
            f"Unsupported pad_mode {pad_mode!r}; expected one of "
            f"{sorted(VALID_PAD_MODES)}."
        )
    if interpolation not in VALID_INTERPOLATIONS:
        raise ValueError(
            f"Unsupported interpolation {interpolation!r}; expected one of "
            f"{sorted(VALID_INTERPOLATIONS)}."
        )
    _validate_prob("horizontal_flip_probability", horizontal_flip_probability)
    _validate_prob("vertical_flip_probability", vertical_flip_probability)
    if not isinstance(image_key, str) or not image_key:
        raise ValueError("image_key must be a non-empty string.")


def apply_paired_crop_uint8(
    image: np.ndarray,
    *,
    size: int | tuple[int, int],
    crop_type: CropType,
    rng: np.random.Generator | None,
    op_name: str,
    crop_scale: tuple[float, float] = (0.08, 1.0),
    crop_ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
    padding: int = 0,
    pad_mode: PadMode = "CONSTANT",
    interpolation: InterpolationMode = "bicubic",
    horizontal_flip_probability: float = 0.5,
    vertical_flip_probability: float = 0.5,
    mask: np.ndarray | None = None,
    mask_resize_fn: Callable[[np.ndarray, tuple[int, int]], np.ndarray] | None = None,
    mask_pad_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply one of the 7 ``CropType`` modes to an RGB image and optional paired mask."""
    target_h, target_w = _normalize_size(size)
    target_size = (target_h, target_w)
    arr = np.ascontiguousarray(image, dtype=np.uint8)

    if crop_type == "none":
        out_img = resize_rgb_uint8(arr, target_size, interpolation=interpolation)
        out_mask = (
            mask_resize_fn(mask, target_size)
            if mask is not None and mask_resize_fn is not None
            else None
        )
        return out_img, out_mask

    gen = _require_rng(rng, op_name)

    def _maybe_hflip_pair(
        img: np.ndarray, cur_mask: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if (
            horizontal_flip_probability > 0.0
            and float(gen.random()) < horizontal_flip_probability
        ):
            img = np.ascontiguousarray(img[:, ::-1, :])
            if cur_mask is not None:
                cur_mask = np.ascontiguousarray(cur_mask[:, ::-1])
        return img, cur_mask

    def _maybe_vflip_pair(
        img: np.ndarray, cur_mask: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if (
            vertical_flip_probability > 0.0
            and float(gen.random()) < vertical_flip_probability
        ):
            img = np.ascontiguousarray(img[::-1, :, :])
            if cur_mask is not None:
                cur_mask = np.ascontiguousarray(cur_mask[::-1, :])
        return img, cur_mask

    if crop_type in ("random_resized", "random_resized_hvflip"):
        h, w = int(arr.shape[0]), int(arr.shape[1])
        top, left, crop_h, crop_w = sample_random_resized_crop_box(
            h, w, gen, scale=crop_scale, ratio=crop_ratio
        )
        box = (float(left), float(top), float(left + crop_w), float(top + crop_h))
        out_img = resize_rgb_uint8(
            arr, target_size, interpolation=interpolation, box=box
        )
        out_mask = (
            mask_resize_fn(mask[top : top + crop_h, left : left + crop_w], target_size)
            if mask is not None and mask_resize_fn is not None
            else None
        )
        out_img, out_mask = _maybe_hflip_pair(out_img, out_mask)
        if crop_type == "random_resized_hvflip":
            out_img, out_mask = _maybe_vflip_pair(out_img, out_mask)
    elif crop_type == "random_pad":
        work_img, work_mask = arr, mask
        if (
            int(work_img.shape[0]) + 2 * padding < target_h
            or int(work_img.shape[1]) + 2 * padding < target_w
        ):
            work_img = resize_rgb_uint8(
                work_img, target_size, interpolation=interpolation
            )
            if work_mask is not None and mask_resize_fn is not None:
                work_mask = mask_resize_fn(work_mask, target_size)
        padded_img = _pad_uint8(work_img, padding, pad_mode)
        padded_mask = (
            mask_pad_fn(work_mask, padding)
            if work_mask is not None and mask_pad_fn is not None
            else None
        )
        max_y = max(0, int(padded_img.shape[0]) - target_h)
        max_x = max(0, int(padded_img.shape[1]) - target_w)
        top = int(gen.integers(0, max_y + 1))
        left = int(gen.integers(0, max_x + 1))
        out_img = np.ascontiguousarray(
            padded_img[top : top + target_h, left : left + target_w]
        )
        out_mask = (
            np.ascontiguousarray(
                padded_mask[top : top + target_h, left : left + target_w]
            )
            if padded_mask is not None
            else None
        )
        out_img, out_mask = _maybe_hflip_pair(out_img, out_mask)
    elif crop_type in ("random_hflip", "resize_random_hflip"):
        out_img = resize_rgb_uint8(arr, target_size, interpolation=interpolation)
        out_mask = (
            mask_resize_fn(mask, target_size)
            if mask is not None and mask_resize_fn is not None
            else None
        )
        out_img, out_mask = _maybe_hflip_pair(out_img, out_mask)
    elif crop_type == "random_rot90_hflip":
        k = int(gen.integers(0, 4))
        rot_img = np.ascontiguousarray(np.rot90(arr, k=k)) if k else arr
        rot_mask = (
            np.ascontiguousarray(np.rot90(mask, k=k))
            if (mask is not None and k)
            else mask
        )
        rot_img, rot_mask = _maybe_hflip_pair(rot_img, rot_mask)
        out_img = resize_rgb_uint8(rot_img, target_size, interpolation=interpolation)
        out_mask = (
            mask_resize_fn(rot_mask, target_size)
            if rot_mask is not None and mask_resize_fn is not None
            else None
        )
    else:
        raise ValueError(f"Unsupported crop_type {crop_type!r}.")

    return out_img, out_mask


@dataclass(frozen=True)
class ClassificationCropTransform:
    """Picklable HostTransform implementing all 7 classification ``crop_type`` modes."""

    image_size: int
    crop_type: CropType = "random_resized"
    crop_scale: tuple[float, float] = (0.08, 1.0)
    crop_ratio: tuple[float, float] = (0.75, 4.0 / 3.0)
    padding: int = 0
    pad_mode: PadMode = "CONSTANT"
    interpolation: InterpolationMode = "bicubic"
    horizontal_flip_probability: float = 0.5
    vertical_flip_probability: float = 0.5
    image_key: str = "image"

    def __post_init__(self) -> None:
        validate_crop_params(
            image_size=self.image_size,
            crop_type=self.crop_type,
            crop_scale=self.crop_scale,
            crop_ratio=self.crop_ratio,
            padding=self.padding,
            pad_mode=self.pad_mode,
            interpolation=self.interpolation,
            horizontal_flip_probability=self.horizontal_flip_probability,
            vertical_flip_probability=self.vertical_flip_probability,
            image_key=self.image_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.crop_type != "none"

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        out_img, _ = apply_paired_crop_uint8(
            sample[self.image_key],
            size=self.image_size,
            crop_type=self.crop_type,
            rng=rng,
            op_name=f"ClassificationCropTransform({self.crop_type!r})",
            crop_scale=self.crop_scale,
            crop_ratio=self.crop_ratio,
            padding=self.padding,
            pad_mode=self.pad_mode,
            interpolation=self.interpolation,
            horizontal_flip_probability=self.horizontal_flip_probability,
            vertical_flip_probability=self.vertical_flip_probability,
        )
        return sample | {self.image_key: out_img}


@dataclass(frozen=True)
class EvalCropTransform:
    """Deterministic classification evaluation resize + center-crop ``HostTransform``."""

    image_size: int
    val_resize_size: int | Literal["auto"] | None = "auto"
    interpolation: InterpolationMode = "bilinear"
    image_key: str = "image"
    torchvision_coordinates: bool = False

    def __post_init__(self) -> None:
        resolved = resolve_eval_resize_size(self.image_size, self.val_resize_size)
        if resolved is not None and resolved < self.image_size:
            raise ValueError(
                f"val_resize_size ({resolved}) must be >= image_size ({self.image_size})."
            )
        if self.interpolation not in VALID_INTERPOLATIONS:
            raise ValueError(
                f"Unsupported interpolation {self.interpolation!r}; expected one of "
                f"{sorted(VALID_INTERPOLATIONS)}."
            )
        if not isinstance(self.image_key, str) or not self.image_key:
            raise ValueError("image_key must be a non-empty string.")

    @property
    def is_stochastic(self) -> bool:
        return False

    @property
    def resolved_resize_size(self) -> int | None:
        return resolve_eval_resize_size(self.image_size, self.val_resize_size)

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        image = np.ascontiguousarray(sample[self.image_key], dtype=np.uint8)
        resize_size = self.resolved_resize_size
        if resize_size is not None:
            resized, _ = resize_short_side_uint8(
                image,
                resize_size,
                interpolation=self.interpolation,
                torchvision_coordinates=self.torchvision_coordinates,
            )
            out_img = center_crop_uint8(
                resized,
                self.image_size,
                torchvision_coordinates=self.torchvision_coordinates,
            )
        else:
            out_img = resize_rgb_uint8(
                image, self.image_size, interpolation=self.interpolation
            )
        return sample | {self.image_key: out_img}


def _eval_view_crop_boxes(
    height: int,
    width: int,
    crop_size: int,
    mode: EvalViewMode,
    num_crops: int,
) -> np.ndarray:
    max_y = max(height - crop_size, 0)
    max_x = max(width - crop_size, 0)
    center_y = max_y // 2
    center_x = max_x // 2

    if mode != "multi_crop" or num_crops == 1:
        return np.array([[center_y, center_x, crop_size, crop_size]], dtype=np.int32)

    if num_crops == 5:
        return np.array(
            [
                [0, 0, crop_size, crop_size],
                [0, max_x, crop_size, crop_size],
                [max_y, 0, crop_size, crop_size],
                [max_y, max_x, crop_size, crop_size],
                [center_y, center_x, crop_size, crop_size],
            ],
            dtype=np.int32,
        )

    if max_y == 0 and max_x > 0:
        rows, cols = 1, num_crops
    elif max_x == 0 and max_y > 0:
        rows, cols = num_crops, 1
    else:
        cols = math.ceil(math.sqrt(num_crops))
        rows = math.ceil(num_crops / cols)

    row_ys = (
        np.array([center_y], dtype=np.int32)
        if rows == 1
        else np.round(np.linspace(0.0, float(max_y), rows)).astype(np.int32)
    )
    col_xs = (
        np.array([center_x], dtype=np.int32)
        if cols == 1
        else np.round(np.linspace(0.0, float(max_x), cols)).astype(np.int32)
    )
    grid_y, grid_x = np.meshgrid(row_ys, col_xs, indexing="ij")
    ys = grid_y.reshape(-1)[:num_crops]
    xs = grid_x.reshape(-1)[:num_crops]
    sizes = np.full((num_crops,), crop_size, dtype=np.int32)
    return np.stack([ys, xs, sizes, sizes], axis=1)


@dataclass(frozen=True)
class EvalViewTransform:
    """Deterministic multi-view evaluation ``HostTransform`` supporting ``EvalViewConfig``."""

    image_size: int
    mode: EvalViewMode = "center_crop"
    resize_size: int | Literal["auto"] | None = None
    num_crops: int = 1
    include_flip: bool = False
    interpolation: InterpolationMode = "bilinear"
    emit_view_metadata: bool = True
    image_key: str = "image"

    def __post_init__(self) -> None:
        resolved = resolve_eval_resize_size(self.image_size, self.resize_size)
        if resolved is not None and resolved < self.image_size:
            raise ValueError(
                f"resize_size ({resolved}) must be >= image_size ({self.image_size})."
            )
        if self.mode not in VALID_EVAL_VIEW_MODES:
            raise ValueError(
                f"mode must be one of {sorted(VALID_EVAL_VIEW_MODES)}; got {self.mode!r}."
            )
        if (
            isinstance(self.num_crops, bool)
            or not isinstance(self.num_crops, int)
            or self.num_crops <= 0
        ):
            raise ValueError(
                f"num_crops must be a positive integer; got {self.num_crops!r}."
            )
        if not isinstance(self.include_flip, bool):
            raise TypeError("include_flip must be a boolean.")
        if self.interpolation not in VALID_INTERPOLATIONS:
            raise ValueError(
                f"Unsupported interpolation {self.interpolation!r}; expected one of "
                f"{sorted(VALID_INTERPOLATIONS)}."
            )
        if not isinstance(self.image_key, str) or not self.image_key:
            raise ValueError("image_key must be a non-empty string.")

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        image_size: int,
        val_resize_size: int | Literal["auto"] | None = "auto",
        image_key: str = "image",
        emit_view_metadata: bool = True,
    ) -> EvalViewTransform:
        """Build an ``EvalViewTransform`` from an ``EvalViewConfig`` or mapping."""
        if isinstance(config, dict):
            mode = config.get("mode", "center_crop")
            cfg_resize = config.get("resize_size")
            num_crops = config.get("num_crops", 1)
            include_flip = config.get("include_flip", False)
            interpolation = config.get("interpolation", "bilinear")
        else:
            mode = config.mode
            cfg_resize = config.resize_size
            num_crops = config.num_crops
            include_flip = config.include_flip
            interpolation = config.interpolation

        effective_resize = cfg_resize if cfg_resize is not None else val_resize_size
        return cls(
            image_size=image_size,
            mode=mode,
            resize_size=effective_resize,
            num_crops=num_crops,
            include_flip=include_flip,
            interpolation=interpolation,
            emit_view_metadata=emit_view_metadata,
            image_key=image_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return False

    @property
    def num_views(self) -> int:
        return eval_view_count(self.mode, self.num_crops, self.include_flip)

    @property
    def emits_multi_view(self) -> bool:
        return self.num_views > 1

    @property
    def view_descriptors(self) -> tuple[dict[str, Any], ...]:
        return eval_view_descriptors(
            self.image_size,
            mode=self.mode,
            resize_size=self.resize_size,
            num_crops=self.num_crops,
            include_flip=self.include_flip,
            interpolation=self.interpolation,
        )

    def _resize_image(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        resolved_resize = _resolve_eval_view_resize_size(
            self.image_size, self.resize_size, self.mode
        )
        h, w = int(image.shape[0]), int(image.shape[1])
        min_side = min(h, w)

        if resolved_resize is not None:
            return resize_short_side_uint8(
                image, resolved_resize, interpolation=self.interpolation
            )

        if min_side < self.image_size:
            return resize_short_side_uint8(
                image, self.image_size, interpolation=self.interpolation
            )
        return image, 1.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        image = np.ascontiguousarray(sample[self.image_key], dtype=np.uint8)
        resized, scale = self._resize_image(image)
        h, w = int(resized.shape[0]), int(resized.shape[1])
        crop_boxes = _eval_view_crop_boxes(
            h, w, self.image_size, self.mode, self.num_crops
        )

        crops_list = [
            resized[y : y + ch, x : x + cw] for y, x, ch, cw in crop_boxes.tolist()
        ]
        crops = np.stack(crops_list, axis=0)
        flip = np.zeros((crops.shape[0],), dtype=np.bool_)

        if self.include_flip:
            crops = np.concatenate([crops, crops[:, :, ::-1, :]], axis=0)
            crop_boxes = np.concatenate([crop_boxes, crop_boxes], axis=0)
            flip = np.concatenate([flip, np.ones_like(flip)], axis=0)

        num_views = int(crops.shape[0])
        out_image = crops[0] if num_views == 1 else crops

        out = sample | {self.image_key: out_image}
        if self.emit_view_metadata:
            out["view_metadata"] = {
                "crop_box": crop_boxes,
                "scale": np.full((num_views,), scale, dtype=np.float32),
                "flip": flip,
                "view_index": np.arange(num_views, dtype=np.int32),
            }
        return out


@dataclass(frozen=True)
class DINOv2MultiCropTransform:
    """Picklable HostTransform producing stacked ``uint8`` DINOv2 global/local crops."""

    global_crop_size: int = 224
    local_crop_size: int = 98
    n_global_crops: int = 2
    n_local_crops: int = 8
    global_crop_scale: tuple[float, float] = (0.32, 1.0)
    local_crop_scale: tuple[float, float] = (0.05, 0.32)
    crop_ratio: tuple[float, float] = (0.75, 4.0 / 3.0)
    interpolation: InterpolationMode = "bicubic"
    horizontal_flip_probability: float = 0.5
    image_key: str = "image"
    drop_image: bool = True

    def __post_init__(self) -> None:
        _normalize_size(self.global_crop_size)
        _normalize_size(self.local_crop_size)
        if (
            isinstance(self.n_global_crops, bool)
            or not isinstance(self.n_global_crops, int)
            or self.n_global_crops < 1
        ):
            raise ValueError(
                f"n_global_crops must be >= 1; got {self.n_global_crops!r}."
            )
        if (
            isinstance(self.n_local_crops, bool)
            or not isinstance(self.n_local_crops, int)
            or self.n_local_crops < 0
        ):
            raise ValueError(f"n_local_crops must be >= 0; got {self.n_local_crops!r}.")
        _validate_range("global_crop_scale", self.global_crop_scale)
        _validate_range("local_crop_scale", self.local_crop_scale)
        _validate_range("crop_ratio", self.crop_ratio)
        if self.interpolation not in VALID_INTERPOLATIONS:
            raise ValueError(
                f"Unsupported interpolation {self.interpolation!r}; expected one of "
                f"{sorted(VALID_INTERPOLATIONS)}."
            )
        _validate_prob("horizontal_flip_probability", self.horizontal_flip_probability)
        if not isinstance(self.image_key, str) or not self.image_key:
            raise ValueError("image_key must be a non-empty string.")

    @property
    def is_stochastic(self) -> bool:
        return True

    def _extract_crops(
        self,
        pil_img: Image.Image,
        height: int,
        width: int,
        count: int,
        target_size: int,
        scale: tuple[float, float],
        rng: np.random.Generator,
        resample: Image.Resampling,
    ) -> np.ndarray:
        if count == 0:
            return np.empty((0, target_size, target_size, 3), dtype=np.uint8)
        out = np.empty((count, target_size, target_size, 3), dtype=np.uint8)
        for idx in range(count):
            top, left, crop_h, crop_w = sample_random_resized_crop_box(
                height, width, rng, scale=scale, ratio=self.crop_ratio
            )
            box = (float(left), float(top), float(left + crop_w), float(top + crop_h))
            resized = pil_img.resize(
                (target_size, target_size), resample=resample, box=box
            )
            if (
                self.horizontal_flip_probability > 0.0
                and float(rng.random()) < self.horizontal_flip_probability
            ):
                resized = resized.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            out[idx] = np.asarray(resized, dtype=np.uint8)
        return out

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        gen = _require_rng(rng, "DINOv2MultiCropTransform")
        image = np.ascontiguousarray(sample[self.image_key], dtype=np.uint8)
        height, width = int(image.shape[0]), int(image.shape[1])
        resample = _resample_filter(self.interpolation)
        pil_img = Image.fromarray(image, mode="RGB")

        global_crops = self._extract_crops(
            pil_img,
            height,
            width,
            self.n_global_crops,
            self.global_crop_size,
            self.global_crop_scale,
            gen,
            resample,
        )
        local_crops = self._extract_crops(
            pil_img,
            height,
            width,
            self.n_local_crops,
            self.local_crop_size,
            self.local_crop_scale,
            gen,
            resample,
        )

        out = {
            k: v
            for k, v in sample.items()
            if not (self.drop_image and k == self.image_key)
        }
        out["global_crops"] = global_crops
        if self.n_local_crops > 0:
            out["local_crops"] = local_crops
        return out


__all__ = [
    "ClassificationCropTransform",
    "CropType",
    "DINOv2MultiCropTransform",
    "EvalCropTransform",
    "EvalViewMode",
    "EvalViewTransform",
    "InterpolationMode",
    "PadMode",
    "VALID_CROP_TYPES",
    "VALID_EVAL_VIEW_MODES",
    "VALID_INTERPOLATIONS",
    "VALID_PAD_MODES",
    "center_crop_uint8",
    "eval_view_count",
    "eval_view_descriptors",
    "random_crop_with_pad_uint8",
    "random_resized_crop_uint8",
    "resize_rgb_uint8",
    "resize_short_side_uint8",
    "resolve_eval_resize_size",
    "sample_random_resized_crop_box",
]
