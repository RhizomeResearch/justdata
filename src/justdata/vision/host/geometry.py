"""Versioned, paired host dense geometry, restoration, and mask readers (JAX-/TF-free).

Coordinate sampling executes in host ``np.float64`` while emitting canonical
numeric ``sample["geometry"]`` fields so identical warps replay across paired
masks/modalities and OpenCV ``restore_dense_scores`` / ``restore_dense_predictions``
invert evaluation views back to original coordinates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, get_args

import numpy as np

from justdata.core.protocols import RecordSource
from justdata.core.specs import _SerializableConfig
from justdata.vision.host.panoptic_targets import (
    _lookup,
    _pad_segment_table,
    _valid_sorted_segments,
    decode_panoptic_rgb,
    validate_panoptic_sample,
)
from justdata.vision.host.semantic_targets import (
    _CATEGORICAL_DTYPES,
    _assert_declared_labels,
    _categorical_mask,
    _class_contract,
)

if TYPE_CHECKING:
    from justdata.vision.host.decode import decode_mask_png
    from justdata.vision.host.sources.files import FilePairRecordSource

# Sample fields that replay validates, derives, or transforms itself.
_REPLAYED_FIELDS = frozenset(
    {
        "image",
        "mask",
        "panoptic_mask",
        "segments",
        "annotation_valid_mask",
        "geometry",
        "source_valid_mask",
        "pixel_valid_mask",
    }
)
# Defined here rather than in ``vision.specs`` (which re-exports them) because
# ``vision.specs`` imports this module eagerly.
CropType = Literal[
    "none",
    "random_resized",
    "random_resized_hvflip",
    "random_pad",
    "random_hflip",
    "resize_random_hflip",
    "random_rot90_hflip",
]
PadMode = Literal["CONSTANT", "REFLECT", "SYMMETRIC"]
InterpolationMode = Literal["bilinear", "bicubic"]

# Integer codes persisted in geometry records (``image_pad_mode``); never renumber.
_PAD_MODE_CODES: dict[str, int] = {"CONSTANT": 0, "REFLECT": 1, "SYMMETRIC": 2}
_VALID_CROP_TYPES: frozenset[str] = frozenset(get_args(CropType))
_VALID_PAD_MODES: frozenset[str] = frozenset(get_args(PadMode))
_VALID_INTERPOLATIONS: frozenset[str] = frozenset(get_args(InterpolationMode))
_CV2_MAX_CHANNELS = 512


def _align_to_patch(length: int, patch_size: int) -> int:
    return ((length + patch_size - 1) // patch_size) * patch_size


def _validate_canvas(
    eval_canvas: Sequence[int] | None,
    patch_size: int,
) -> tuple[int, int] | None:
    if eval_canvas is None:
        return None
    if isinstance(eval_canvas, (str, bytes)) or not isinstance(eval_canvas, Sequence):
        raise ValueError("eval_canvas must be a 2-tuple of positive integers or None")
    if len(eval_canvas) != 2:
        raise ValueError("eval_canvas must be a 2-tuple of positive integers or None")
    h, w = eval_canvas[0], eval_canvas[1]
    if type(h) is not int or type(w) is not int or h <= 0 or w <= 0:
        raise ValueError("eval_canvas must contain two positive integers")
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(
            f"eval_canvas {(h, w)} must be divisible by patch_size ({patch_size})"
        )
    return (h, w)


@dataclass(frozen=True)
class DenseGeometryConfig(_SerializableConfig):
    """Geometry and categorical-label contract for one dense view.

    Training samples either an integer shorter-side size from the inclusive
    resize range or a scale relative to fitting the image inside the crop.
    It pads to fit a square crop, samples its origin uniformly, optionally
    flips horizontally, then pads to the patch multiple. Evaluation caps the
    longer side, without upscaling by default, and pads to either the tight
    patch multiple or a fixed patch-aligned ``eval_canvas``.

    ``class_values`` defaults to ``()`` so dataset-agnostic presets (e.g.,
    ``segmentation_a1``/``a2``/``a3``) can be stored in ``PRESET_REGISTRY`` and
    specialized via ``.replace(class_values=...)`` before sampling, replay, or
    compilation.
    """

    class_values: tuple[int, ...] = ()
    ignore_value: int = 255
    train_crop_size: int = 512
    train_resize_range: tuple[int, int] | None = (512, 1024)
    train_scale_range: tuple[float, float] | None = None
    horizontal_flip_probability: float = 0.5
    eval_long_side: int = 1024
    eval_upscale: bool = False
    eval_canvas: tuple[int, int] | None = None
    patch_size: int = 16
    image_pad_mode: PadMode = "CONSTANT"
    image_pad_value: tuple[float, float, float] = (0.0, 0.0, 0.0)
    image_antialias: bool = True

    def validate(self) -> Self:
        raw_classes = tuple(self.class_values)
        if raw_classes:
            values = _class_contract(raw_classes, self.ignore_value)
        else:
            if type(self.ignore_value) is not int or not (
                -(2**31) <= self.ignore_value < 2**31
            ):
                raise ValueError("ignore_value must be an int32 integer")
            values = ()
        for name in ("train_crop_size", "eval_long_side", "patch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (self.train_resize_range is None) == (self.train_scale_range is None):
            raise ValueError("exactly one training resize or scale range is required")
        if self.train_resize_range is not None:
            resize_range = tuple(self.train_resize_range)
            if (
                len(resize_range) != 2
                or any(type(v) is not int or v <= 0 for v in resize_range)
                or resize_range[0] > resize_range[1]
            ):
                raise ValueError(
                    "train_resize_range must be two ordered positive integers"
                )
            object.__setattr__(self, "train_resize_range", resize_range)
        if self.train_scale_range is not None:
            raw_scale = tuple(self.train_scale_range)
            if (
                len(raw_scale) != 2
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(v)
                    or v <= 0
                    for v in raw_scale
                )
                or raw_scale[0] > raw_scale[1]
            ):
                raise ValueError(
                    "train_scale_range must be two ordered positive numbers"
                )
            object.__setattr__(
                self, "train_scale_range", (float(raw_scale[0]), float(raw_scale[1]))
            )
        if (
            isinstance(self.horizontal_flip_probability, bool)
            or not isinstance(self.horizontal_flip_probability, (int, float))
            or not math.isfinite(self.horizontal_flip_probability)
            or not 0.0 <= self.horizontal_flip_probability <= 1.0
        ):
            raise ValueError("horizontal_flip_probability must be in [0, 1]")
        object.__setattr__(
            self,
            "horizontal_flip_probability",
            float(self.horizontal_flip_probability),
        )
        if (
            type(self.eval_upscale) is not bool
            or type(self.image_antialias) is not bool
        ):
            raise ValueError("eval_upscale and image_antialias must be booleans")
        canvas = _validate_canvas(self.eval_canvas, self.patch_size)
        if self.image_pad_mode not in _VALID_PAD_MODES:
            raise ValueError("image_pad_mode must be CONSTANT, REFLECT, or SYMMETRIC")
        raw_fill = tuple(self.image_pad_value)
        if len(raw_fill) != 3 or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0.0 <= v <= 255.0
            for v in raw_fill
        ):
            raise ValueError(
                "image_pad_value must contain three finite RGB values in [0, 255]"
            )
        fill = (float(raw_fill[0]), float(raw_fill[1]), float(raw_fill[2]))
        object.__setattr__(self, "class_values", values)
        object.__setattr__(self, "eval_canvas", canvas)
        object.__setattr__(self, "image_pad_value", fill)
        return self


@dataclass(frozen=True)
class PanopticGeometryConfig(_SerializableConfig):
    """Spatial settings shared with dense semantic geometry, without label IDs."""

    train_crop_size: int = 512
    train_resize_range: tuple[int, int] | None = (512, 1024)
    train_scale_range: tuple[float, float] | None = None
    horizontal_flip_probability: float = 0.5
    eval_long_side: int = 1024
    eval_upscale: bool = False
    eval_canvas: tuple[int, int] | None = None
    patch_size: int = 16
    image_pad_mode: PadMode = "CONSTANT"
    image_pad_value: tuple[float, float, float] = (0.0, 0.0, 0.0)
    image_antialias: bool = True

    def validate(self) -> Self:
        validated = _spatial_config(self)
        object.__setattr__(self, "train_resize_range", validated.train_resize_range)
        object.__setattr__(self, "train_scale_range", validated.train_scale_range)
        object.__setattr__(
            self,
            "horizontal_flip_probability",
            validated.horizontal_flip_probability,
        )
        object.__setattr__(self, "eval_canvas", validated.eval_canvas)
        object.__setattr__(self, "image_pad_value", validated.image_pad_value)
        return self


def _spatial_config(config: PanopticGeometryConfig) -> DenseGeometryConfig:
    """Express panoptic spatial settings through the semantic implementation."""
    return DenseGeometryConfig(class_values=(0,), ignore_value=-1, **asdict(config))


def train_input_size(
    config: DenseGeometryConfig | PanopticGeometryConfig,
) -> tuple[int, int]:
    """Static ``(H, W)`` of a square training view: crop padded to patch multiple."""
    side = _align_to_patch(config.train_crop_size, config.patch_size)
    return (side, side)


def resolve_eval_canvas(
    config: DenseGeometryConfig | PanopticGeometryConfig,
    eval_canvas: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Resolve the fixed patch-aligned ``(H, W)`` evaluation canvas.

    Uses explicit ``eval_canvas`` if passed, otherwise ``config.eval_canvas``,
    otherwise the patch-aligned square derived from ``config.eval_long_side``.
    """
    if eval_canvas is not None:
        resolved = _validate_canvas(eval_canvas, config.patch_size)
        assert resolved is not None
        return resolved
    if config.eval_canvas is not None:
        return config.eval_canvas
    side = _align_to_patch(config.eval_long_side, config.patch_size)
    return (side, side)


def _resolve_paired_eval_canvas(
    image_size: int,
    *,
    patch_align: bool,
    patch_size: int,
    eval_canvas: tuple[int, int] | None,
) -> tuple[int, int]:
    """Resolve the fixed ``(H, W)`` canvas of non-recorded paired segmentation eval.

    Uses explicit ``eval_canvas`` if passed, otherwise the square of side ``image_size``
    rounded up to a ``patch_size`` multiple when ``patch_align``, otherwise
    ``(image_size, image_size)``.
    """
    if eval_canvas is not None:
        return eval_canvas
    if patch_align:
        side = _align_to_patch(image_size, patch_size)
        return (side, side)
    return (image_size, image_size)


def _normalize_seed_pair(seed: Any) -> tuple[int, ...]:
    """Normalize an int or length-2 integer seed so int32 and int64 values match."""
    if isinstance(seed, (bool, np.bool_)):
        raise TypeError("seed must have integer dtype")
    if isinstance(seed, (int, np.integer)):
        iv = int(seed)
        if not -(2**63) <= iv < 2**63:
            raise ValueError("seed value must fit int64")
        return (iv & 0xFFFFFFFFFFFFFFFF,)
    arr = np.asarray(seed)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError("seed must have integer dtype")
    if arr.shape != (2,):
        raise ValueError(f"seed must be an integer or have shape [2]; got {arr.shape}")
    words: list[int] = []
    for raw in arr.tolist():
        iv = int(raw)
        if not -(2**63) <= iv < 2**63:
            raise ValueError("seed values must fit int64")
        words.append(iv & 0xFFFFFFFFFFFFFFFF)
    return tuple(words)


def _resolve_rng(
    seed: int | Sequence[int] | np.ndarray | np.random.Generator | None,
    rng: np.random.Generator | None,
) -> np.random.Generator:
    if seed is not None and rng is not None:
        raise ValueError("pass at most one of seed or rng")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                f"rng must be a numpy.random.Generator; got {type(rng).__name__}"
            )
        return rng
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        raise ValueError("training geometry requires a stateless seed or rng")
    words = _normalize_seed_pair(seed)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


def sample_dense_geometry(
    original_size: Sequence[int] | np.ndarray,
    config: DenseGeometryConfig,
    *,
    is_training: bool,
    seed: int | Sequence[int] | np.ndarray | np.random.Generator | None = None,
    rng: np.random.Generator | None = None,
    eval_canvas: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Sample a version-2 dense geometry record in host ``np.float64``.

    Training requires either ``seed`` (int or int32/int64 shape ``[2]``) or a
    record-addressed ``np.random.Generator`` (``rng``). Equal integer seed
    values produce identical views regardless of ``int32``/``int64`` dtype.
    """
    if not config.class_values:
        raise ValueError("semantic geometry requires non-empty class_values")
    orig_arr = np.asarray(original_size)
    if orig_arr.dtype == np.bool_ or not np.issubdtype(orig_arr.dtype, np.integer):
        raise TypeError("original_size must have integer dtype")
    if orig_arr.shape != (2,):
        raise ValueError(f"original_size must have shape [2]; got {orig_arr.shape}")
    original = orig_arr.astype(np.int32, copy=False)
    if np.any(original <= 0):
        raise ValueError("original_size must be positive")
    orig_f64 = original.astype(np.float64)

    if is_training:
        gen = _resolve_rng(seed, rng)
        if config.train_resize_range is not None:
            low, high = config.train_resize_range
            target = int(gen.integers(low, high + 1))
            scale = float(target) / float(np.min(orig_f64))
        else:
            assert config.train_scale_range is not None
            low_s, high_s = config.train_scale_range
            fraction = float(gen.random())
            factor = low_s + (high_s - low_s) * fraction
            scale = factor * float(np.min(float(config.train_crop_size) / orig_f64))
        resized = np.maximum(
            1, np.floor(orig_f64 * scale + 0.5).astype(np.int32)
        ).astype(np.int32)
        before = np.maximum(config.train_crop_size - resized, 0).astype(np.int32)
        available = resized + before - config.train_crop_size
        top = int(gen.integers(0, int(available[0]) + 1))
        left = int(gen.integers(0, int(available[1]) + 1))
        cropped = np.array(
            [config.train_crop_size, config.train_crop_size], dtype=np.int32
        )
        flip = bool(gen.random() < config.horizontal_flip_probability)
        after = (
            (config.patch_size - (cropped % config.patch_size)) % config.patch_size
        ).astype(np.int32)
    else:
        canvas = (
            _validate_canvas(eval_canvas, config.patch_size)
            if eval_canvas is not None
            else config.eval_canvas
        )
        scale = float(config.eval_long_side) / float(np.max(orig_f64))
        if canvas is not None:
            scale = min(
                scale,
                float(canvas[0]) / float(orig_f64[0]),
                float(canvas[1]) / float(orig_f64[1]),
            )
        if not config.eval_upscale:
            scale = min(scale, 1.0)
        resized = np.maximum(
            1, np.floor(orig_f64 * scale + 0.5).astype(np.int32)
        ).astype(np.int32)
        if canvas is not None:
            canvas_arr = np.array(canvas, dtype=np.int32)
            resized = np.minimum(resized, canvas_arr)
        before = np.zeros((2,), dtype=np.int32)
        top, left = 0, 0
        cropped = resized
        flip = False
        if canvas is not None:
            after = (np.array(canvas, dtype=np.int32) - cropped).astype(np.int32)
        else:
            after = (
                (config.patch_size - (cropped % config.patch_size)) % config.patch_size
            ).astype(np.int32)

    input_size = (cropped + after).astype(np.int32)
    return {
        "version": np.asarray(2, dtype=np.int32),
        "original_size": np.ascontiguousarray(original, dtype=np.int32),
        "resized_size": np.ascontiguousarray(resized, dtype=np.int32),
        "crop_box": np.array(
            [top, left, int(cropped[0]), int(cropped[1])], dtype=np.int32
        ),
        "pre_padding": np.array([0, int(before[0]), 0, int(before[1])], dtype=np.int32),
        "post_padding": np.array([0, int(after[0]), 0, int(after[1])], dtype=np.int32),
        "horizontal_flip": np.asarray(flip, dtype=np.bool_),
        "is_training": np.asarray(bool(is_training), dtype=np.bool_),
        "model_input_size": np.ascontiguousarray(input_size, dtype=np.int32),
        "patch_size": np.asarray(config.patch_size, dtype=np.int32),
        "grid_size": np.ascontiguousarray(
            input_size // config.patch_size, dtype=np.int32
        ),
        # Numeric enum values shared by versions 1 and 2, see docs/vision.md.
        "image_interpolation": np.asarray(1, dtype=np.int32),
        "mask_interpolation": np.asarray(0, dtype=np.int32),
        "alignment": np.asarray(1, dtype=np.int32),
        "image_antialias": np.asarray(config.image_antialias, dtype=np.bool_),
        "image_pad_mode": np.asarray(
            _PAD_MODE_CODES[config.image_pad_mode], dtype=np.int32
        ),
        "image_pad_value": np.array(config.image_pad_value, dtype=np.float32),
        "mask_fill_value": np.asarray(config.ignore_value, dtype=np.int32),
        "class_values": np.array(config.class_values, dtype=np.int32),
    }


def sample_panoptic_geometry(
    original_size: Sequence[int] | np.ndarray,
    config: PanopticGeometryConfig,
    *,
    void_value: int,
    is_training: bool,
    seed: int | Sequence[int] | np.ndarray | np.random.Generator | None = None,
    rng: np.random.Generator | None = None,
    eval_canvas: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Sample version-2 geometry with a panoptic label contract."""
    record = sample_dense_geometry(
        original_size,
        _spatial_config(config),
        is_training=is_training,
        seed=seed,
        rng=rng,
        eval_canvas=eval_canvas,
    )
    return record | {
        "mask_fill_value": np.asarray(void_value, dtype=np.int64),
        "class_values": np.zeros((0,), dtype=np.int32),
    }


def _check_record(record: Mapping[str, Any]) -> dict[str, np.ndarray]:
    checked = {key: np.asarray(val) for key, val in record.items()}
    version = checked["version"]
    if version.ndim != 0:
        raise ValueError(f"version must be a scalar; got shape {version.shape}")
    if int(version) not in (1, 2):
        raise ValueError("unsupported geometry version")
    for key, expected in (
        ("alignment", 1),
        ("image_interpolation", 1),
        ("mask_interpolation", 0),
    ):
        if int(checked[key]) != expected:
            raise ValueError(f"unsupported geometry {key}")
    for key in ("original_size", "resized_size", "model_input_size", "grid_size"):
        arr = checked[key]
        if arr.shape != (2,) or np.any(arr <= 0):
            raise ValueError(f"{key} must be a positive [2] integer vector")
    for key in ("pre_padding", "post_padding", "crop_box"):
        arr = checked[key]
        if arr.shape != (4,) or np.any(arr < 0):
            raise ValueError(f"{key} must be a non-negative [4] integer vector")
    if np.any(checked["crop_box"][2:] <= 0):
        raise ValueError("crop_box height and width must be positive")
    if int(checked["patch_size"]) <= 0:
        raise ValueError("patch_size must be positive")
    pad_mode = int(checked["image_pad_mode"])
    if not 0 <= pad_mode <= 2:
        raise ValueError("image_pad_mode must be in {0, 1, 2}")
    pre_size = checked["resized_size"] + checked["pre_padding"].reshape(2, 2).sum(
        axis=1
    )
    if np.any(checked["crop_box"][:2] + checked["crop_box"][2:] > pre_size):
        raise ValueError("crop outside resized frame")
    output_size = checked["crop_box"][2:] + checked["post_padding"].reshape(2, 2).sum(
        axis=1
    )
    if not np.array_equal(checked["model_input_size"], output_size):
        raise ValueError("model input geometry mismatch")
    if not np.array_equal(checked["grid_size"] * checked["patch_size"], output_size):
        raise ValueError("patch grid mismatch")
    return checked


def center_dense_crop(
    record: Mapping[str, Any],
    center: Sequence[float] | np.ndarray,
    *,
    offset: Sequence[int] | np.ndarray = (0, 0),
) -> dict[str, np.ndarray]:
    """Return a training record with its crop centered on continuous ``center``.

    ``center`` is a ``[row, column]`` position in continuous original-frame
    coordinates, where pixel ``(r, c)`` covers ``[r, r + 1) x [c, c + 1)``. It
    is scaled in ``float64`` to the resized frame, rounded half up, shifted by
    integer ``offset`` in resized pixels, and clipped to valid crop corners.
    """
    checked = _check_record(record)
    if not bool(checked["is_training"]):
        raise ValueError("only training crops can be centered")
    center_arr = np.asarray(center, dtype=np.float64)
    if center_arr.shape != (2,):
        raise ValueError(f"center must have shape [2]; got {center_arr.shape}")
    offset_arr = np.asarray(offset)
    if offset_arr.dtype == np.bool_ or not np.issubdtype(offset_arr.dtype, np.integer):
        raise TypeError("offset must be in integer resized pixels")
    if offset_arr.shape != (2,):
        raise ValueError(f"offset must have shape [2]; got {offset_arr.shape}")

    size = checked["crop_box"][2:].astype(np.int32)
    scale = checked["resized_size"].astype(np.float64) / checked[
        "original_size"
    ].astype(np.float64)
    before = checked["pre_padding"][::2].astype(np.float64)
    point = center_arr * scale + before
    corner = np.floor(point - size.astype(np.float64) / 2.0 + 0.5).astype(np.int32)
    corner = corner + offset_arr.astype(np.int32)
    padded = checked["resized_size"] + checked["pre_padding"].reshape(2, 2).sum(axis=1)
    corner = np.clip(corner, 0, padded - size).astype(np.int32)
    return checked | {"crop_box": np.concatenate([corner, size]).astype(np.int32)}


def validate_dense_sample(
    sample: Mapping[str, Any],
    class_values: Sequence[int] | np.ndarray,
    ignore_value: int | np.integer[Any],
) -> dict[str, Any]:
    """Check HWC RGB and integer HW/HW1 masks before any resampling or crop."""
    image = np.asarray(sample["image"])
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape [H, W, 3]; got {image.shape}")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image spatial dimensions must be positive")
    result = dict(sample) | {"image": image}
    if "mask" in sample and sample["mask"] is not None:
        mask = _categorical_mask(sample["mask"])
        if mask.shape != image.shape[:2]:
            raise ValueError(
                f"image/mask size mismatch: {image.shape[:2]} vs {mask.shape}"
            )
        _assert_declared_labels(mask, class_values, ignore_value)
        result["mask"] = mask
    if (
        "annotation_valid_mask" in sample
        and sample["annotation_valid_mask"] is not None
    ):
        valid = np.asarray(sample["annotation_valid_mask"])
        if valid.dtype != np.bool_:
            raise TypeError("annotation_valid_mask must be boolean")
        if valid.shape != image.shape[:2]:
            raise ValueError(
                f"annotation validity size mismatch: {valid.shape} vs {image.shape[:2]}"
            )
        result["annotation_valid_mask"] = np.ascontiguousarray(valid, dtype=np.bool_)
    return result


def _categorical_fields(
    sample: Mapping[str, Any],
    fields: Mapping[str, int | bool] | None,
) -> dict[str, tuple[np.ndarray, int | bool]]:
    """Check extra integer or boolean HW/HW1 maps and their constant fills."""
    checked: dict[str, tuple[np.ndarray, int | bool]] = {}
    image_shape = np.asarray(sample["image"]).shape[:2]
    for name, fill in (fields or {}).items():
        if name in _REPLAYED_FIELDS:
            raise ValueError(f"{name} is replayed by its own contract")
        if name not in sample:
            raise ValueError(f"sample has no categorical field {name}")
        field = np.asarray(sample[name])
        if field.dtype == np.bool_:
            if type(fill) is not bool:
                raise TypeError(f"{name} fill must be boolean")
        elif field.dtype in _CATEGORICAL_DTYPES:
            info = np.iinfo(field.dtype)
            if type(fill) is not int or not int(info.min) <= fill <= int(info.max):
                raise ValueError(f"{name} fill must be an integer that fits its dtype")
        else:
            raise TypeError(
                f"{name} must have bool/uint8/uint16/int16/int32/int64 dtype"
            )
        if field.ndim == 3:
            if field.shape[-1] != 1:
                raise ValueError(f"{name} must have shape [H, W] or [H, W, 1]")
            field = field[:, :, 0]
        elif field.ndim != 2:
            raise ValueError(f"{name} must have shape [H, W] or [H, W, 1]")
        if field.shape != image_shape:
            raise ValueError(f"image/{name} size mismatch")
        checked[name] = (np.ascontiguousarray(field), fill)
    return checked


def _nearest(
    array: np.ndarray,
    size: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
) -> np.ndarray:
    """Sample rows and columns ``[start, stop)`` of ``array`` resized to ``size``."""
    indices: list[np.ndarray] = []
    for axis in (0, 1):
        length = int(array.shape[axis])
        centers = np.arange(int(start[axis]), int(stop[axis]), dtype=np.float64) + 0.5
        scale = float(length) / float(size[axis])
        nearest = np.floor(centers * scale).astype(np.int64)
        indices.append(np.minimum(nearest, length - 1))
    return np.ascontiguousarray(array[indices[0]][:, indices[1]])


def _constant_pad(
    array: np.ndarray,
    widths: np.ndarray,
    value: int | bool | float,
) -> np.ndarray:
    top, bottom, left, right = (int(w) for w in widths)
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return np.ascontiguousarray(array)
    if array.ndim == 3:
        pad_width = ((top, bottom), (left, right), (0, 0))
    else:
        pad_width = ((top, bottom), (left, right))
    return np.ascontiguousarray(
        np.pad(array, pad_width, mode="constant", constant_values=value)
    )


def _pad_rgb_uint8(
    image: np.ndarray,
    widths: np.ndarray,
    record: Mapping[str, np.ndarray],
) -> np.ndarray:
    top, bottom, left, right = (int(w) for w in widths)
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return np.ascontiguousarray(image, dtype=np.uint8)
    pad_mode = int(record["image_pad_mode"])
    if pad_mode == 0:
        fill = np.rint(
            np.clip(np.asarray(record["image_pad_value"], dtype=np.float32), 0.0, 255.0)
        ).astype(np.uint8)
        h, w = int(image.shape[0]), int(image.shape[1])
        out = np.empty((h + top + bottom, w + left + right, 3), dtype=np.uint8)
        out[...] = fill
        out[top : top + h, left : left + w] = image
        return out

    symmetric = 1 if pad_mode == 2 else 0
    result = image
    for axis in (0, 1):
        length = int(result.shape[axis])
        start_p, end_p = int(widths[2 * axis]), int(widths[2 * axis + 1])
        if start_p == 0 and end_p == 0:
            continue
        period = max(2 * (length - 1 + symmetric), 1)
        indices = np.mod(np.arange(-start_p, length + end_p, dtype=np.int64), period)
        indices = np.minimum(indices, period - indices - symmetric)
        result = result[indices] if axis == 0 else result[:, indices]
    return np.ascontiguousarray(result, dtype=np.uint8)


def _bilinear_window_no_antialias(
    image: np.ndarray,
    resized_size: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
) -> np.ndarray:
    """Exact half-pixel non-antialiased bilinear resampling over window ``[start, stop)``."""
    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    res_h, res_w = int(resized_size[0]), int(resized_size[1])
    start_y, start_x = int(start[0]), int(start[1])
    stop_y, stop_x = int(stop[0]), int(stop[1])

    if start_y == 0 and start_x == 0 and stop_y == res_h and stop_x == res_w:
        import cv2

        resized_f32 = cv2.resize(
            image.astype(np.float32, copy=False),
            (res_w, res_h),
            interpolation=cv2.INTER_LINEAR,
        )
        return np.ascontiguousarray(
            np.rint(np.clip(resized_f32, 0.0, 255.0)).astype(np.uint8)
        )

    sy = np.clip(
        (np.arange(start_y, stop_y, dtype=np.float64) + 0.5) * orig_h / res_h - 0.5,
        0.0,
        float(orig_h - 1),
    )
    sx = np.clip(
        (np.arange(start_x, stop_x, dtype=np.float64) + 0.5) * orig_w / res_w - 0.5,
        0.0,
        float(orig_w - 1),
    )
    y0 = np.floor(sy).astype(np.int64)
    x0 = np.floor(sx).astype(np.int64)
    y1 = np.minimum(y0 + 1, orig_h - 1)
    x1 = np.minimum(x0 + 1, orig_w - 1)
    dy = (sy - y0).astype(np.float32)[:, np.newaxis, np.newaxis]
    dx = (sx - x0).astype(np.float32)[np.newaxis, :, np.newaxis]

    img_f32 = image.astype(np.float32, copy=False)
    row_top = img_f32[y0]
    row_bot = img_f32[y1]
    interp_y = row_top * (1.0 - dy) + row_bot * dy
    interp = interp_y[:, x0] * (1.0 - dx) + interp_y[:, x1] * dx
    return np.ascontiguousarray(np.rint(np.clip(interp, 0.0, 255.0)).astype(np.uint8))


def _resample_rgb_uint8(
    image: np.ndarray,
    record: Mapping[str, np.ndarray],
    start: np.ndarray,
    stop: np.ndarray,
) -> np.ndarray:
    """Resample rows and columns ``[start, stop)`` of the resized RGB frame to ``uint8``."""
    img_u8 = np.ascontiguousarray(
        np.rint(np.clip(image, 0.0, 255.0)).astype(np.uint8)
        if np.issubdtype(image.dtype, np.floating)
        else image.astype(np.uint8, copy=False)
    )
    orig_h, orig_w = int(img_u8.shape[0]), int(img_u8.shape[1])
    res_h, res_w = int(record["resized_size"][0]), int(record["resized_size"][1])
    start_y, start_x = int(start[0]), int(start[1])
    stop_y, stop_x = int(stop[0]), int(stop[1])
    out_h, out_w = stop_y - start_y, stop_x - start_x

    if (
        start_y == 0
        and start_x == 0
        and stop_y == orig_h
        and stop_x == orig_w
        and res_h == orig_h
        and res_w == orig_w
    ):
        return img_u8

    if bool(record["image_antialias"]):
        from PIL import Image

        pil_img = Image.fromarray(img_u8, mode="RGB")
        if start_y == 0 and start_x == 0 and stop_y == res_h and stop_x == res_w:
            resized = pil_img.resize((out_w, out_h), resample=Image.Resampling.BILINEAR)
        else:
            box = (
                float(start_x) * orig_w / res_w,
                float(start_y) * orig_h / res_h,
                float(stop_x) * orig_w / res_w,
                float(stop_y) * orig_h / res_h,
            )
            resized = pil_img.resize(
                (out_w, out_h), resample=Image.Resampling.BILINEAR, box=box
            )
        return np.array(resized, dtype=np.uint8, copy=True)

    return _bilinear_window_no_antialias(img_u8, record["resized_size"], start, stop)


def _replay_spatial(
    sample: Mapping[str, Any],
    record: dict[str, np.ndarray],
) -> tuple[dict[str, Any], Any]:
    image_arr = np.asarray(sample["image"])
    if not np.array_equal(image_arr.shape[:2], record["original_size"]):
        raise ValueError("replay requires original sample dimensions")

    resized = record["resized_size"]
    origin, size = record["crop_box"][:2], record["crop_box"][2:]
    before = record["pre_padding"][::2]
    window = (
        (int(record["version"]) == 2)
        & (origin >= before)
        & (origin + size <= before + resized)
    )
    start = np.where(window, origin - before, 0).astype(np.int32)
    stop = np.where(window, start + size, resized).astype(np.int32)
    pre_padding = np.where(np.repeat(window, 2), 0, record["pre_padding"]).astype(
        np.int32
    )
    offset = np.where(window, 0, origin).astype(np.int32)
    flip = bool(record["horizontal_flip"])

    def crop_flip(arr: np.ndarray) -> np.ndarray:
        top, left = int(offset[0]), int(offset[1])
        height, width = int(size[0]), int(size[1])
        cropped = arr[top : top + height, left : left + width]
        if flip:
            cropped = cropped[:, ::-1]
        return np.ascontiguousarray(cropped)

    image = _resample_rgb_uint8(image_arr, record, start, stop)
    image = _pad_rgb_uint8(image, pre_padding, record)
    image = _pad_rgb_uint8(crop_flip(image), record["post_padding"], record)

    def categorical(arr: np.ndarray, fill: int | bool) -> np.ndarray:
        sampled = _nearest(arr, resized, start, stop)
        padded = _constant_pad(sampled, pre_padding, fill)
        return _constant_pad(crop_flip(padded), record["post_padding"], fill)

    support = categorical(
        np.ones(tuple(int(d) for d in record["original_size"]), dtype=np.bool_),
        False,
    )
    result = dict(sample) | {
        "image": image,
        "geometry": record,
        "source_valid_mask": support,
    }
    return result, categorical


def replay_dense_geometry(
    sample: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    categorical_fields: Mapping[str, int | bool] | None = None,
) -> dict[str, Any]:
    """Apply a stored geometry record to an HWC sample without an RNG.

    Emits ``image: uint8[H, W, 3]``, ``geometry``, ``source_valid_mask: bool[H, W]``,
    and ``pixel_valid_mask: bool[H, W]`` (plus replayed ``mask``,
    ``annotation_valid_mask``, and any requested ``categorical_fields``).
    """
    checked_record = _check_record(record)
    if checked_record["class_values"].size == 0:
        raise ValueError("semantic geometry requires class values")
    validated_sample = validate_dense_sample(
        sample,
        checked_record["class_values"],
        int(checked_record["mask_fill_value"]),
    )
    extra_fields = _categorical_fields(validated_sample, categorical_fields)
    result, categorical = _replay_spatial(validated_sample, checked_record)
    for name, (field, fill) in extra_fields.items():
        result[name] = categorical(field, fill)
    support = result["source_valid_mask"]
    if "mask" in validated_sample and validated_sample["mask"] is not None:
        fill_val = int(checked_record["mask_fill_value"])
        mask = categorical(validated_sample["mask"], fill_val)
        result["mask"] = mask
        valid = support & (mask != np.asarray(fill_val, dtype=mask.dtype))
    else:
        valid = np.zeros_like(support, dtype=np.bool_)
    if (
        "annotation_valid_mask" in validated_sample
        and validated_sample["annotation_valid_mask"] is not None
    ):
        annotation = categorical(validated_sample["annotation_valid_mask"], False)
        result["annotation_valid_mask"] = annotation
        valid = valid & annotation
    return result | {"pixel_valid_mask": np.ascontiguousarray(valid, dtype=np.bool_)}


def _visible_segments(
    mask: np.ndarray,
    segments: Mapping[str, np.ndarray],
    max_segments: int,
) -> dict[str, np.ndarray]:
    """Keep segments visible in a replayed view and recompute area and bbox."""
    height, width = int(mask.shape[0]), int(mask.shape[1])
    flat = mask.ravel()
    unique_ids, inv = np.unique(flat, return_inverse=True)
    size = int(unique_ids.size)
    counts = np.bincount(inv, minlength=size).astype(np.int32)
    rows = np.repeat(np.arange(height, dtype=np.int32), width)
    cols = np.tile(np.arange(width, dtype=np.int32), height)
    top = np.full(size, height, dtype=np.int32)
    left = np.full(size, width, dtype=np.int32)
    bottom = np.full(size, -1, dtype=np.int32)
    right = np.full(size, -1, dtype=np.int32)
    np.minimum.at(top, inv, rows)
    np.minimum.at(left, inv, cols)
    np.maximum.at(bottom, inv, rows)
    np.maximum.at(right, inv, cols)

    source_ids = segments["segment_ids"]
    if size > 0 and source_ids.size > 0:
        pos = np.minimum(np.searchsorted(unique_ids, source_ids), size - 1)
        found = (unique_ids[pos] == source_ids) & segments["valid_mask"]
        areas = np.where(found, counts[pos], np.int32(0))
        box_left = left[pos]
        box_top = top[pos]
        boxes = np.stack(
            [
                box_left,
                box_top,
                right[pos] - box_left + 1,
                bottom[pos] - box_top + 1,
            ],
            axis=-1,
        ).astype(np.int32)
        boxes = np.where(found[:, np.newaxis], boxes, np.int32(0))
    else:
        found = np.zeros_like(segments["valid_mask"], dtype=np.bool_)
        areas = np.zeros(source_ids.shape, dtype=np.int32)
        boxes = np.zeros((source_ids.shape[0], 4), dtype=np.int32)

    kept = found & (areas > 0)
    return _pad_segment_table(
        source_ids[kept],
        segments["category_ids"][kept],
        segments["is_crowd"][kept],
        max_segments,
        area=areas[kept],
        bbox=boxes[kept],
    )


def replay_panoptic_geometry(
    sample: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    class_values: Sequence[int],
    thing_class_values: Sequence[int],
    void_value: int,
    max_segments: int,
    categorical_fields: Mapping[str, int | bool] | None = None,
) -> dict[str, Any]:
    """Replay a version 1 or 2 record, including panoptic map, visible segments, and crowd validity."""
    checked_record = _check_record(record)
    if checked_record["class_values"].size != 0:
        raise ValueError("panoptic geometry must not contain semantic class values")
    if checked_record["mask_fill_value"].dtype != np.dtype(np.int64):
        raise TypeError("panoptic geometry mask fill must be int64")
    if int(checked_record["mask_fill_value"]) != int(void_value):
        raise ValueError("panoptic geometry void value mismatch")
    validated_sample = validate_panoptic_sample(
        sample,
        class_values=class_values,
        thing_class_values=thing_class_values,
        void_value=void_value,
        max_segments=max_segments,
    )
    extra_fields = _categorical_fields(validated_sample, categorical_fields)
    result, categorical = _replay_spatial(validated_sample, checked_record)
    for name, (field, fill) in extra_fields.items():
        result[name] = categorical(field, fill)
    mask = categorical(validated_sample["panoptic_mask"], int(void_value))
    segments = _visible_segments(mask, validated_sample["segments"], max_segments)
    support = result["source_valid_mask"]
    valid = support & (mask != int(void_value))
    if (
        "annotation_valid_mask" in validated_sample
        and validated_sample["annotation_valid_mask"] is not None
    ):
        annotation = categorical(validated_sample["annotation_valid_mask"], False)
        result["annotation_valid_mask"] = annotation
        valid = valid & annotation
    _, crowd = _lookup(mask, *_valid_sorted_segments(segments))
    valid = valid & ~crowd
    return result | {
        "panoptic_mask": mask,
        "segments": segments,
        "pixel_valid_mask": np.ascontiguousarray(valid, dtype=np.bool_),
    }


def _validate_scores(scores: Any) -> np.ndarray:
    arr = np.asarray(scores)
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError("scores must be floating point; restore before argmax")
    if arr.ndim != 3 or any(dim <= 0 for dim in arr.shape):
        raise ValueError(
            f"scores must be a positive 3D [H, W, C] array; got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must be finite")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _bilinear_scores(scores: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """OpenCV ``INTER_LINEAR`` float32 bilinear resize matching half-pixel centers."""
    target_h, target_w = int(size[0]), int(size[1])
    if scores.shape[0] == target_h and scores.shape[1] == target_w:
        return np.ascontiguousarray(scores, dtype=np.float32)
    import cv2

    channels = int(scores.shape[2])
    if channels <= _CV2_MAX_CHANNELS:
        resized = cv2.resize(
            scores, (target_w, target_h), interpolation=cv2.INTER_LINEAR
        )
        if resized.ndim == 2:
            resized = resized[..., np.newaxis]
        return np.ascontiguousarray(resized, dtype=np.float32)
    chunks = []
    for start in range(0, channels, _CV2_MAX_CHANNELS):
        chunk = cv2.resize(
            scores[..., start : start + _CV2_MAX_CHANNELS],
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR,
        )
        if chunk.ndim == 2:
            chunk = chunk[..., np.newaxis]
        chunks.append(chunk)
    return np.ascontiguousarray(np.concatenate(chunks, axis=-1), dtype=np.float32)


def restore_dense_scores(
    scores: Any,
    record: Mapping[str, Any],
    *,
    from_model_input: bool = False,
) -> np.ndarray:
    """Restore one HWC score/logit field to its original evaluation frame via OpenCV.

    Bilinearly resizes to ``model_input_size`` (skipped when ``from_model_input=True``),
    slices off ``post_padding`` to ``resized_size``, then bilinearly resizes back
    to ``original_size`` using ``cv2.INTER_LINEAR`` (half-pixel centers, clamped
    borders, float32). Training crops have no scoring inverse here.
    """
    checked = _check_record(record)
    arr = _validate_scores(scores)
    if bool(checked["is_training"]):
        raise ValueError("training crops have no defined scoring inverse")
    if bool(checked["horizontal_flip"]):
        raise ValueError("flipped evaluation view has no defined scoring inverse")
    if np.any(checked["pre_padding"] != 0):
        raise ValueError("pre-padded evaluation view has no defined scoring inverse")
    expected_crop = np.concatenate([[0, 0], checked["resized_size"]])
    if not np.array_equal(checked["crop_box"], expected_crop):
        raise ValueError("evaluation crop has no defined scoring inverse")

    model_size = (
        int(checked["model_input_size"][0]),
        int(checked["model_input_size"][1]),
    )
    if from_model_input:
        if arr.shape[:2] != model_size:
            raise ValueError("scores must match padded model input")
    else:
        arr = _bilinear_scores(arr, model_size)

    top, _, left, _ = (int(v) for v in checked["post_padding"])
    height, width = int(checked["resized_size"][0]), int(checked["resized_size"][1])
    arr = arr[top : top + height, left : left + width]
    orig_size = (int(checked["original_size"][0]), int(checked["original_size"][1]))
    return _bilinear_scores(arr, orig_size)


def restore_dense_predictions(
    logits: Any,
    record: Mapping[str, Any],
    *,
    from_model_input: bool = False,
) -> np.ndarray:
    """Restore pointwise HWC logits, then return argmax channel indices as ``int32``."""
    return np.argmax(
        restore_dense_scores(logits, record, from_model_input=from_model_input),
        axis=-1,
    ).astype(np.int32)


def _read_png_bytes(payload: Any) -> bytes:
    from justdata.vision.host.decode import MAX_IMAGE_BYTES

    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
    elif isinstance(payload, (str, os.PathLike)):
        file_path = Path(payload)
        if file_path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError(
                f"Mask {file_path} exceeds the encoded-file limit of {MAX_IMAGE_BYTES} bytes."
            )
        raw = file_path.read_bytes()
    elif isinstance(payload, Mapping):
        raw_bytes = payload.get("bytes")
        raw_path = payload.get("path")
        if raw_bytes is not None:
            raw = bytes(raw_bytes)
        elif raw_path:
            return _read_png_bytes(raw_path)
        else:
            raise ValueError(
                "Mask mapping payload must contain non-null 'bytes' or 'path'."
            )
    else:
        raise TypeError(
            f"Unsupported unmaterialized mask payload type {type(payload).__name__}."
        )
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Mask exceeds the encoded-file limit of {MAX_IMAGE_BYTES} bytes."
        )
    return raw


def read_original_mask(
    source: RecordSource,
    index: int,
    *,
    key: str = "mask",
) -> np.ndarray:
    """Retrieve an original-resolution 2D integer ground-truth mask from ``source[index]``.

    Materialized 2D (or ``[H, W, 1]``) integer ndarrays are returned directly as
    2D arrays (squeezing singleton channels). Unmaterialized PNG bytes, paths, or
    HF ``{bytes, path}`` mappings are validated via PNG IHDR headers:
    - ``key == "mask"`` (or other semantic keys): auto-detects 8-bit vs 16-bit
      grayscale IHDR via ``decode_mask_png`` and squeezes ``[H, W, 1] -> [H, W]``.
    - ``key == "panoptic_mask"``: decodes RGB/RGBA PNGs via ``decode_rgb_bytes``
      + ``decode_panoptic_rgb`` (``R + 256*G + 65536*B -> int64[H, W]``), or
      single-channel 8-bit/16-bit grayscale PNGs to ``int64[H, W]``.
    """
    record = source[index]
    if key not in record:
        raise KeyError(f"Record {index} has no field {key!r}.")
    value = record[key]

    # Materialized array path (including FilePairRecordSource [H, W, 1] and AdmittedInventory [H, W]).
    if isinstance(value, np.ndarray):
        if (
            key == "panoptic_mask"
            and value.ndim == 3
            and value.shape[2] == 3
            and value.dtype == np.uint8
        ):
            return decode_panoptic_rgb(value)
        if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.integer):
            raise TypeError(
                f"Materialized {key!r} must have integer dtype; got {value.dtype}."
            )
        if value.ndim == 2:
            return np.ascontiguousarray(value)
        if value.ndim == 3 and value.shape[2] == 1:
            return np.ascontiguousarray(value[:, :, 0])
        raise ValueError(
            f"Materialized {key!r} must have shape [H, W] or [H, W, 1]; got {value.shape}."
        )

    # PIL Image fallback (for custom in-memory RecordSources).
    if hasattr(value, "size") and hasattr(value, "mode"):
        if key == "panoptic_mask":
            if value.mode in ("RGB", "RGBA"):
                return decode_panoptic_rgb(
                    np.array(value.convert("RGB"), dtype=np.uint8)
                )
            arr = np.array(value, copy=True)
            if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(
                    f"Unsupported PIL mode {value.mode!r} for panoptic_mask."
                )
            return np.ascontiguousarray(arr.astype(np.int64, copy=False))
        if value.mode in ("L", "I;16", "I;16B", "I;16L", "I"):
            arr = np.array(value, copy=True)
            return np.ascontiguousarray(arr)
        raise ValueError(
            f"Semantic mask PIL image must be grayscale; got mode {value.mode!r}."
        )

    # Unmaterialized bytes / path / HF mapping path: strict PNG IHDR inspection.
    if isinstance(value, (bytes, bytearray, memoryview, str, os.PathLike, Mapping)):
        from justdata.vision.host.decode import (
            _PNG_SIGNATURE_AND_HEADER_CHUNK,
            decode_mask_png,
            decode_rgb_bytes,
        )

        raw = _read_png_bytes(value)
        if len(raw) < 26 or raw[:16] != _PNG_SIGNATURE_AND_HEADER_CHUNK:
            raise ValueError(f"{key} must be a valid PNG")
        bit_depth, color_type = raw[24], raw[25]
        if color_type == 0:
            if bit_depth == 8:
                decoded = decode_mask_png(raw, dtype=np.uint8)[:, :, 0]
            elif bit_depth == 16:
                decoded = decode_mask_png(raw, dtype=np.uint16)[:, :, 0]
            else:
                raise ValueError("masks must be 8-bit or 16-bit grayscale PNG")
            if key == "panoptic_mask":
                return np.ascontiguousarray(decoded.astype(np.int64, copy=False))
            return np.ascontiguousarray(decoded)
        if key == "panoptic_mask" and color_type in (2, 6) and bit_depth == 8:
            rgb = decode_rgb_bytes(raw, source=key)
            return decode_panoptic_rgb(rgb)
        raise ValueError("masks must be 8-bit or 16-bit grayscale PNG")

    # Generic array-like fallback (e.g., nested Python lists of ints).
    arr = np.asarray(value)
    if (
        key == "panoptic_mask"
        and arr.ndim == 3
        and arr.shape[2] == 3
        and arr.dtype == np.uint8
    ):
        return decode_panoptic_rgb(arr)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{key!r} must have integer dtype; got {arr.dtype}.")
    if arr.ndim == 2:
        return np.ascontiguousarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.ascontiguousarray(arr[:, :, 0])
    raise ValueError(f"{key!r} must have shape [H, W] or [H, W, 1]; got {arr.shape}.")


@dataclass(frozen=True)
class ValidateDenseSample:
    """Picklable deterministic ``HostTransform`` validating dense image/mask pairs."""

    class_values: tuple[int, ...]
    ignore_value: int = 255
    keep_original_mask: bool = False

    def __post_init__(self) -> None:
        validated = _class_contract(self.class_values, self.ignore_value)
        if not isinstance(self.keep_original_mask, bool):
            raise TypeError("keep_original_mask must be a bool")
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
        validated = validate_dense_sample(sample, self.class_values, self.ignore_value)
        if self.keep_original_mask:
            for key in ("mask", "annotation_valid_mask"):
                if key in validated and validated[key] is not None:
                    validated = validated | {f"original_{key}": validated[key]}
        return validated


@dataclass(frozen=True)
class DenseGeometryTransform:
    """Picklable ``HostTransform`` applying recorded semantic dense geometry."""

    config: DenseGeometryConfig
    is_training: bool = True
    eval_canvas: tuple[int, int] | None = None
    fixed_eval_canvas: bool = True
    categorical_fields: tuple[tuple[str, int | bool], ...] = ()
    record_seeds: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config, DenseGeometryConfig):
            raise TypeError("config must be a DenseGeometryConfig")
        if not self.config.class_values:
            raise ValueError(
                "DenseGeometryTransform requires non-empty config.class_values"
            )
        if not isinstance(self.is_training, bool):
            raise TypeError("is_training must be a bool")
        if not isinstance(self.fixed_eval_canvas, bool):
            raise TypeError("fixed_eval_canvas must be a bool")
        canvas = _validate_canvas(self.eval_canvas, self.config.patch_size)
        object.__setattr__(self, "eval_canvas", canvas)
        object.__setattr__(
            self,
            "categorical_fields",
            tuple((str(k), v) for k, v in self.categorical_fields),
        )
        if self.record_seeds is not None:
            normalized = tuple(_normalize_seed_pair(s) for s in self.record_seeds)
            object.__setattr__(self, "record_seeds", normalized)

    @property
    def is_stochastic(self) -> bool:
        return self.is_training and self.record_seeds is None

    @property
    def resolved_eval_canvas(self) -> tuple[int, int] | None:
        if self.fixed_eval_canvas:
            return resolve_eval_canvas(self.config, self.eval_canvas)
        return (
            self.eval_canvas
            if self.eval_canvas is not None
            else self.config.eval_canvas
        )

    @property
    def output_size(self) -> tuple[int, int] | None:
        if self.is_training:
            return train_input_size(self.config)
        return self.resolved_eval_canvas

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        orig_size = np.asarray(sample["image"]).shape[:2]
        if self.is_training:
            if self.record_seeds is not None:
                meta = sample.get("metadata")
                if isinstance(meta, Mapping) and "example_id" in meta:
                    idx = int(meta["example_id"])
                elif "global_record_index" in sample:
                    idx = int(sample["global_record_index"])
                else:
                    raise ValueError(
                        "record_seeds requires metadata['example_id'] or global_record_index"
                    )
                seed_words = self.record_seeds[idx]
                local_rng = np.random.Generator(
                    np.random.PCG64(np.random.SeedSequence(seed_words))
                )
                record = sample_dense_geometry(
                    orig_size, self.config, is_training=True, rng=local_rng
                )
            else:
                record = sample_dense_geometry(
                    orig_size, self.config, is_training=True, rng=rng
                )
        else:
            record = sample_dense_geometry(
                orig_size,
                self.config,
                is_training=False,
                eval_canvas=self.resolved_eval_canvas,
            )
        cat_fields = dict(self.categorical_fields) if self.categorical_fields else None
        return replay_dense_geometry(sample, record, categorical_fields=cat_fields)


@dataclass(frozen=True)
class ValidatePanopticSample:
    """Picklable deterministic ``HostTransform`` validating panoptic samples."""

    class_values: tuple[int, ...]
    thing_class_values: tuple[int, ...]
    void_value: int = 0
    max_segments: int = 128
    keep_original_annotations: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.keep_original_annotations, bool):
            raise TypeError("keep_original_annotations must be a bool")
        object.__setattr__(self, "class_values", tuple(self.class_values))
        object.__setattr__(self, "thing_class_values", tuple(self.thing_class_values))

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        validated = validate_panoptic_sample(
            sample,
            class_values=self.class_values,
            thing_class_values=self.thing_class_values,
            void_value=self.void_value,
            max_segments=self.max_segments,
        )
        if self.keep_original_annotations:
            validated = validated | {
                "original_panoptic_mask": validated["panoptic_mask"],
                "original_segments": validated["segments"],
            }
            if (
                "annotation_valid_mask" in validated
                and validated["annotation_valid_mask"] is not None
            ):
                validated["original_annotation_valid_mask"] = validated[
                    "annotation_valid_mask"
                ]
        return validated


@dataclass(frozen=True)
class PanopticGeometryTransform:
    """Picklable ``HostTransform`` applying recorded panoptic geometry."""

    config: PanopticGeometryConfig
    class_values: tuple[int, ...]
    thing_class_values: tuple[int, ...]
    void_value: int = 0
    max_segments: int = 128
    is_training: bool = True
    eval_canvas: tuple[int, int] | None = None
    fixed_eval_canvas: bool = True
    categorical_fields: tuple[tuple[str, int | bool], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.config, PanopticGeometryConfig):
            raise TypeError("config must be a PanopticGeometryConfig")
        if not isinstance(self.is_training, bool):
            raise TypeError("is_training must be a bool")
        if not isinstance(self.fixed_eval_canvas, bool):
            raise TypeError("fixed_eval_canvas must be a bool")
        canvas = _validate_canvas(self.eval_canvas, self.config.patch_size)
        object.__setattr__(self, "eval_canvas", canvas)
        object.__setattr__(self, "class_values", tuple(self.class_values))
        object.__setattr__(self, "thing_class_values", tuple(self.thing_class_values))
        object.__setattr__(
            self,
            "categorical_fields",
            tuple((str(k), v) for k, v in self.categorical_fields),
        )

    @property
    def is_stochastic(self) -> bool:
        return self.is_training

    @property
    def resolved_eval_canvas(self) -> tuple[int, int] | None:
        if self.fixed_eval_canvas:
            return resolve_eval_canvas(self.config, self.eval_canvas)
        return (
            self.eval_canvas
            if self.eval_canvas is not None
            else self.config.eval_canvas
        )

    @property
    def output_size(self) -> tuple[int, int] | None:
        if self.is_training:
            return train_input_size(self.config)
        return self.resolved_eval_canvas

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        orig_size = np.asarray(sample["image"]).shape[:2]
        if self.is_training:
            record = sample_panoptic_geometry(
                orig_size,
                self.config,
                void_value=self.void_value,
                is_training=True,
                rng=rng,
            )
        else:
            record = sample_panoptic_geometry(
                orig_size,
                self.config,
                void_value=self.void_value,
                is_training=False,
                eval_canvas=self.resolved_eval_canvas,
            )
        cat_fields = dict(self.categorical_fields) if self.categorical_fields else None
        return replay_panoptic_geometry(
            sample,
            record,
            class_values=self.class_values,
            thing_class_values=self.thing_class_values,
            void_value=self.void_value,
            max_segments=self.max_segments,
            categorical_fields=cat_fields,
        )


def dense_views_from_files(
    image_paths: Sequence[str | os.PathLike[str]],
    config: DenseGeometryConfig,
    *,
    mask_paths: Sequence[str | os.PathLike[str]] | None = None,
    mask_dtype: np.dtype[Any] | type[np.unsignedinteger[Any]] | str = np.uint8,
    seeds: Sequence[Any] | np.ndarray | None = None,
    eval_canvas: tuple[int, int] | None = None,
    fixed_eval_canvas: bool = False,
) -> tuple[FilePairRecordSource, DenseGeometryTransform]:
    """Build a JAX-free ``(FilePairRecordSource, DenseGeometryTransform)`` pair.

    Element ``i`` obtained via ``transform(source[i], None)`` matches
    ``replay_dense_geometry`` of the decoded sample with the training record for
    ``seeds[i]`` (when ``seeds`` is provided) or the evaluation record (when
    ``seeds`` is ``None``). Masks are validated with ``decode_mask_png`` in
    ``FilePairRecordSource``.
    """
    from justdata.vision.host.sources.files import FilePairRecordSource

    source = FilePairRecordSource(
        image_paths,
        mask_paths=mask_paths,
        mask_dtype=mask_dtype,
    )
    record_seeds: tuple[tuple[int, ...], ...] | None = None
    if seeds is not None:
        seed_list = list(seeds)
        if len(seed_list) != len(source):
            raise ValueError(
                f"seeds length ({len(seed_list)}) must match image_paths length ({len(source)})"
            )
        record_seeds = tuple(_normalize_seed_pair(s) for s in seed_list)

    transform = DenseGeometryTransform(
        config=config,
        is_training=record_seeds is not None,
        eval_canvas=eval_canvas,
        fixed_eval_canvas=fixed_eval_canvas,
        record_seeds=record_seeds,
    )
    return source, transform


# ---------------------------------------------------------------------------
# Non-recorded paired segmentation crop/eval transforms (recorded_geometry=False)
# ---------------------------------------------------------------------------


def _resize_mask_nearest(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor resize for 2D or ``[H, W, 1]`` integer masks (exact gather)."""
    arr = np.asarray(mask)
    has_channel = arr.ndim == 3 and arr.shape[-1] == 1
    mask_2d = arr[:, :, 0] if has_channel else arr
    if mask_2d.ndim != 2:
        raise ValueError(
            f"Mask must have shape [H, W] or [H, W, 1]; got {tuple(arr.shape)}."
        )
    target_h, target_w = int(size[0]), int(size[1])
    if mask_2d.shape == (target_h, target_w):
        return np.ascontiguousarray(arr)
    resized = _nearest(
        mask_2d,
        np.array([target_h, target_w], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.array([target_h, target_w], dtype=np.int32),
    )
    if has_channel:
        resized = resized[..., np.newaxis]
    return np.ascontiguousarray(resized)


def _pad_image_symmetric_or_const(
    image: np.ndarray,
    padding: int,
    pad_mode: PadMode,
) -> np.ndarray:
    if padding <= 0:
        return image
    pad_width = ((padding, padding), (padding, padding), (0, 0))
    if pad_mode == "CONSTANT":
        return np.pad(image, pad_width, mode="constant", constant_values=0)
    if pad_mode == "REFLECT":
        return np.pad(image, pad_width, mode="reflect")
    if pad_mode == "SYMMETRIC":
        return np.pad(image, pad_width, mode="symmetric")
    raise ValueError(f"Unsupported pad_mode {pad_mode!r}.")


def _pad_mask_const(
    mask: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    fill_value: int,
) -> np.ndarray:
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return mask
    pad_width = (
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
        if mask.ndim == 3
        else ((pad_top, pad_bottom), (pad_left, pad_right))
    )
    return np.ascontiguousarray(
        np.pad(mask, pad_width, mode="constant", constant_values=fill_value)
    )


@dataclass(frozen=True)
class PairedSegmentationCropTransform:
    """Picklable ``HostTransform`` applying paired non-recorded image+mask crops."""

    image_size: int
    crop_type: CropType = "random_resized"
    crop_scale: tuple[float, float] = (0.08, 1.0)
    crop_ratio: tuple[float, float] = (0.75, 4.0 / 3.0)
    padding: int = 4
    pad_mode: PadMode = "REFLECT"
    interpolation: InterpolationMode = "bicubic"
    horizontal_flip_probability: float = 0.5
    vertical_flip_probability: float = 0.5
    mask_fill_value: int = 255
    image_key: str = "image"
    mask_key: str = "mask"

    def __post_init__(self) -> None:
        if (
            isinstance(self.image_size, bool)
            or not isinstance(self.image_size, int)
            or self.image_size <= 0
        ):
            raise ValueError(
                f"image_size must be positive int; got {self.image_size!r}."
            )
        if self.crop_type not in _VALID_CROP_TYPES:
            raise ValueError(f"Unsupported crop_type {self.crop_type!r}.")
        if self.pad_mode not in _VALID_PAD_MODES:
            raise ValueError(f"Unsupported pad_mode {self.pad_mode!r}.")
        if self.interpolation not in _VALID_INTERPOLATIONS:
            raise ValueError(f"Unsupported interpolation {self.interpolation!r}.")
        if (
            isinstance(self.padding, bool)
            or not isinstance(self.padding, int)
            or self.padding < 0
        ):
            raise ValueError(f"padding must be >= 0; got {self.padding!r}.")
        if isinstance(self.mask_fill_value, bool) or not isinstance(
            self.mask_fill_value, int
        ):
            raise ValueError(
                f"mask_fill_value must be an integer; got {self.mask_fill_value!r}."
            )

    @property
    def is_stochastic(self) -> bool:
        return self.crop_type != "none"

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        from justdata.vision.host.crops import (
            resize_rgb_uint8,
            sample_random_resized_crop_box,
        )

        image = np.ascontiguousarray(sample[self.image_key], dtype=np.uint8)
        has_mask = self.mask_key in sample and sample[self.mask_key] is not None
        mask: np.ndarray | None = (
            np.ascontiguousarray(sample[self.mask_key]) if has_mask else None
        )
        size = (self.image_size, self.image_size)

        if self.crop_type == "none":
            out_img = resize_rgb_uint8(image, size, interpolation=self.interpolation)
            if mask is not None:
                return sample | {
                    self.image_key: out_img,
                    self.mask_key: _resize_mask_nearest(mask, size),
                }
            return sample | {self.image_key: out_img}

        if rng is None:
            raise ValueError(
                f"PairedSegmentationCropTransform({self.crop_type!r}) requires a PCG64 rng."
            )

        h, w = int(image.shape[0]), int(image.shape[1])
        if self.crop_type in ("random_resized", "random_resized_hvflip"):
            top, left, crop_h, crop_w = sample_random_resized_crop_box(
                h, w, rng, scale=self.crop_scale, ratio=self.crop_ratio
            )
            box = (float(left), float(top), float(left + crop_w), float(top + crop_h))
            out_img = resize_rgb_uint8(
                image, size, interpolation=self.interpolation, box=box
            )
            out_mask = (
                _resize_mask_nearest(
                    mask[top : top + crop_h, left : left + crop_w], size
                )
                if mask is not None
                else None
            )
            if (
                self.horizontal_flip_probability > 0.0
                and float(rng.random()) < self.horizontal_flip_probability
            ):
                out_img = np.ascontiguousarray(out_img[:, ::-1, :])
                if out_mask is not None:
                    out_mask = np.ascontiguousarray(out_mask[:, ::-1])
            if (
                self.crop_type == "random_resized_hvflip"
                and self.vertical_flip_probability > 0.0
                and float(rng.random()) < self.vertical_flip_probability
            ):
                out_img = np.ascontiguousarray(out_img[::-1, :, :])
                if out_mask is not None:
                    out_mask = np.ascontiguousarray(out_mask[::-1, :])
        elif self.crop_type == "random_pad":
            work_img = image
            work_mask = mask
            if (
                h + 2 * self.padding < self.image_size
                or w + 2 * self.padding < self.image_size
            ):
                work_img = resize_rgb_uint8(
                    work_img, size, interpolation=self.interpolation
                )
                if work_mask is not None:
                    work_mask = _resize_mask_nearest(work_mask, size)
            padded_img = _pad_image_symmetric_or_const(
                work_img, self.padding, self.pad_mode
            )
            padded_mask = (
                _pad_mask_const(
                    work_mask,
                    self.padding,
                    self.padding,
                    self.padding,
                    self.padding,
                    self.mask_fill_value,
                )
                if work_mask is not None
                else None
            )
            max_y = max(0, int(padded_img.shape[0]) - self.image_size)
            max_x = max(0, int(padded_img.shape[1]) - self.image_size)
            top = int(rng.integers(0, max_y + 1))
            left = int(rng.integers(0, max_x + 1))
            out_img = np.ascontiguousarray(
                padded_img[top : top + self.image_size, left : left + self.image_size]
            )
            out_mask = (
                np.ascontiguousarray(
                    padded_mask[
                        top : top + self.image_size, left : left + self.image_size
                    ]
                )
                if padded_mask is not None
                else None
            )
            if (
                self.horizontal_flip_probability > 0.0
                and float(rng.random()) < self.horizontal_flip_probability
            ):
                out_img = np.ascontiguousarray(out_img[:, ::-1, :])
                if out_mask is not None:
                    out_mask = np.ascontiguousarray(out_mask[:, ::-1])
        elif self.crop_type in ("random_hflip", "resize_random_hflip"):
            out_img = resize_rgb_uint8(image, size, interpolation=self.interpolation)
            out_mask = _resize_mask_nearest(mask, size) if mask is not None else None
            if (
                self.horizontal_flip_probability > 0.0
                and float(rng.random()) < self.horizontal_flip_probability
            ):
                out_img = np.ascontiguousarray(out_img[:, ::-1, :])
                if out_mask is not None:
                    out_mask = np.ascontiguousarray(out_mask[:, ::-1])
        elif self.crop_type == "random_rot90_hflip":
            k = int(rng.integers(0, 4))
            rot_img = np.ascontiguousarray(np.rot90(image, k=k)) if k else image
            rot_mask = (
                np.ascontiguousarray(np.rot90(mask, k=k))
                if (mask is not None and k)
                else mask
            )
            if (
                self.horizontal_flip_probability > 0.0
                and float(rng.random()) < self.horizontal_flip_probability
            ):
                rot_img = np.ascontiguousarray(rot_img[:, ::-1, :])
                if rot_mask is not None:
                    rot_mask = np.ascontiguousarray(rot_mask[:, ::-1])
            out_img = resize_rgb_uint8(rot_img, size, interpolation=self.interpolation)
            out_mask = (
                _resize_mask_nearest(rot_mask, size) if rot_mask is not None else None
            )
        else:
            raise ValueError(f"Unsupported crop_type {self.crop_type!r}.")

        if out_mask is not None:
            return sample | {self.image_key: out_img, self.mask_key: out_mask}
        return sample | {self.image_key: out_img}


@dataclass(frozen=True)
class PairedSegmentationEvalTransform:
    """Deterministic paired non-recorded segmentation eval resize/patch-align transform."""

    image_size: int
    patch_align: bool = False
    patch_size: int = 16
    eval_canvas: tuple[int, int] | None = None
    mask_fill_value: int = 255
    interpolation: InterpolationMode = "bilinear"
    image_key: str = "image"
    mask_key: str = "mask"

    def __post_init__(self) -> None:
        if (
            isinstance(self.image_size, bool)
            or not isinstance(self.image_size, int)
            or self.image_size <= 0
        ):
            raise ValueError(
                f"image_size must be positive int; got {self.image_size!r}."
            )
        if not isinstance(self.patch_align, bool):
            raise TypeError("patch_align must be a bool.")
        if (
            isinstance(self.patch_size, bool)
            or not isinstance(self.patch_size, int)
            or self.patch_size <= 0
        ):
            raise ValueError(
                f"patch_size must be positive int; got {self.patch_size!r}."
            )
        if self.eval_canvas is not None:
            canvas = _validate_canvas(
                self.eval_canvas, self.patch_size if self.patch_align else 1
            )
            object.__setattr__(self, "eval_canvas", canvas)
        elif self.patch_align:
            # Stored so every record pads to one static shape and cache fingerprints
            # (built from these fields) see the canvas actually used.
            object.__setattr__(
                self,
                "eval_canvas",
                _resolve_paired_eval_canvas(
                    self.image_size,
                    patch_align=True,
                    patch_size=self.patch_size,
                    eval_canvas=None,
                ),
            )
        if self.interpolation not in _VALID_INTERPOLATIONS:
            raise ValueError(f"Unsupported interpolation {self.interpolation!r}.")

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        from justdata.vision.host.crops import (
            resize_rgb_uint8,
            resize_short_side_uint8,
        )

        image = np.ascontiguousarray(sample[self.image_key], dtype=np.uint8)
        has_mask = self.mask_key in sample and sample[self.mask_key] is not None
        mask: np.ndarray | None = (
            np.ascontiguousarray(sample[self.mask_key]) if has_mask else None
        )

        if self.patch_align:
            interp: InterpolationMode = (
                "bicubic" if self.interpolation == "bicubic" else "bilinear"
            )
            resized_img, _ = resize_short_side_uint8(
                image, self.image_size, interpolation=interp
            )
            rh, rw = int(resized_img.shape[0]), int(resized_img.shape[1])
            assert self.eval_canvas is not None
            th, tw = self.eval_canvas
            if rh > th or rw > tw:
                scale = min(float(th) / rh, float(tw) / rw)
                rh = max(1, min(th, int(round(rh * scale))))
                rw = max(1, min(tw, int(round(rw * scale))))
                resized_img = resize_rgb_uint8(image, (rh, rw), interpolation=interp)
            pad_b, pad_r = th - rh, tw - rw
            out_img = np.ascontiguousarray(
                np.pad(
                    resized_img,
                    ((0, pad_b), (0, pad_r), (0, 0)),
                    mode="constant",
                    constant_values=0,
                )
            )
            if mask is not None:
                resized_mask = _resize_mask_nearest(mask, (rh, rw))
                out_mask = _pad_mask_const(
                    resized_mask, 0, pad_b, 0, pad_r, self.mask_fill_value
                )
                return sample | {self.image_key: out_img, self.mask_key: out_mask}
            return sample | {self.image_key: out_img}

        target = self.eval_canvas or (self.image_size, self.image_size)
        out_img = resize_rgb_uint8(image, target, interpolation=self.interpolation)
        if mask is not None:
            out_mask = _resize_mask_nearest(mask, target)
            return sample | {self.image_key: out_img, self.mask_key: out_mask}
        return sample | {self.image_key: out_img}


def __getattr__(name: str) -> Any:
    if name == "decode_mask_png":
        from justdata.vision.host.decode import decode_mask_png as _decode_mask_png

        globals()["decode_mask_png"] = _decode_mask_png
        return _decode_mask_png
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CropType",
    "DenseGeometryConfig",
    "DenseGeometryTransform",
    "InterpolationMode",
    "PadMode",
    "PairedSegmentationCropTransform",
    "PairedSegmentationEvalTransform",
    "PanopticGeometryConfig",
    "PanopticGeometryTransform",
    "ValidateDenseSample",
    "ValidatePanopticSample",
    "center_dense_crop",
    "decode_mask_png",
    "dense_views_from_files",
    "read_original_mask",
    "replay_dense_geometry",
    "replay_panoptic_geometry",
    "resolve_eval_canvas",
    "restore_dense_predictions",
    "restore_dense_scores",
    "sample_dense_geometry",
    "sample_panoptic_geometry",
    "train_input_size",
    "validate_dense_sample",
]
