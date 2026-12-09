"""Versioned, paired host dense geometry, restoration, and mask readers (JAX-/TF-free).

Coordinate sampling executes in host ``np.float64`` while emitting canonical
numeric ``sample["geometry"]`` fields so identical warps replay across the image,
every target family, and extra aligned maps, and OpenCV ``restore_dense_scores`` /
``restore_dense_predictions`` invert evaluation views back to original coordinates.
Label contracts live in target families (``TargetFamily``), never in the record.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field, fields
import math
import os
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, Self, get_args

import numpy as np

from xylax.core.protocols import ArraySpec, BatchSchema, RecordSource
from xylax.core.specs import _SerializableConfig

if TYPE_CHECKING:
    from xylax.sources.tabular import TabularRecordSource
    from xylax.vision.host.decode import DecodeVisionImage, decode_mask_png

# Sample fields the engine itself validates, derives, or transforms; target
# families additionally own their input keys and their output key.
_REPLAYED_FIELDS = frozenset(
    {
        "image",
        "annotation_valid_mask",
        "geometry",
        "source_valid_mask",
    }
)
_CATEGORICAL_DTYPES: tuple[np.dtype[Any], ...] = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.int16),
    np.dtype(np.int32),
    np.dtype(np.int64),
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
MapInterpolation = Literal["nearest", "bilinear"]

# Integer codes persisted in geometry records (``image_pad_mode``); never renumber.
_PAD_MODE_CODES: dict[str, int] = {"CONSTANT": 0, "REFLECT": 1, "SYMMETRIC": 2}
_VALID_PAD_MODES: frozenset[str] = frozenset(get_args(PadMode))
_VALID_INTERPOLATIONS: frozenset[str] = frozenset(get_args(InterpolationMode))
# OpenCV 5 caps one matrix at 128 channels (``CV_CN_MAX``).
_CV2_MAX_CHANNELS = 128


def _align_to_patch(length: int, patch_size: int) -> int:
    return ((length + patch_size - 1) // patch_size) * patch_size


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


def _finite_float32(name: str, arr: np.ndarray) -> np.ndarray:
    """Return a numeric (non-boolean) all-finite array as contiguous ``float32``."""
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be numeric; got {arr.dtype}")
    values = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    return values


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
    """Spatial settings of one dense view; label contracts belong to target families.

    Training samples either an integer shorter-side size from the inclusive
    resize range or a scale relative to fitting the image inside the crop.
    It pads to fit a square crop, samples its origin uniformly, optionally
    flips horizontally, then pads to the patch multiple. Evaluation caps the
    longer side, without upscaling by default, and pads to either the tight
    patch multiple or a fixed patch-aligned ``eval_canvas``.
    """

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
        object.__setattr__(self, "eval_canvas", canvas)
        object.__setattr__(self, "image_pad_value", fill)
        return self


def train_input_size(config: DenseGeometryConfig) -> tuple[int, int]:
    """Static ``(H, W)`` of a square training view: crop padded to patch multiple."""
    side = _align_to_patch(config.train_crop_size, config.patch_size)
    return (side, side)


def eval_resized_size(
    height: int,
    width: int,
    *,
    eval_long_side: int,
    eval_upscale: bool,
    canvas: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Compute half-up rounded evaluation resized ``(H, W)`` within ``eval_long_side`` and optional ``canvas``."""
    orig_h, orig_w = float(height), float(width)
    scale = float(eval_long_side) / max(orig_h, orig_w)
    if canvas is not None:
        scale = min(scale, float(canvas[0]) / orig_h, float(canvas[1]) / orig_w)
    if not eval_upscale:
        scale = min(scale, 1.0)
    resized_h = max(1, int(math.floor(orig_h * scale + 0.5)))
    resized_w = max(1, int(math.floor(orig_w * scale + 0.5)))
    if canvas is not None:
        resized_h = min(resized_h, int(canvas[0]))
        resized_w = min(resized_w, int(canvas[1]))
    return resized_h, resized_w


def resolve_eval_canvas(
    config: DenseGeometryConfig,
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
    """Sample a version-3 dense geometry record in host ``np.float64``.

    Training requires either ``seed`` (int or int32/int64 shape ``[2]``) or a
    record-addressed ``np.random.Generator`` (``rng``). Equal integer seed
    values produce identical views regardless of ``int32``/``int64`` dtype.
    The record is purely spatial: target families supply their own fills.
    """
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
        resized = np.array(
            eval_resized_size(
                int(original[0]),
                int(original[1]),
                eval_long_side=config.eval_long_side,
                eval_upscale=config.eval_upscale,
                canvas=canvas,
            ),
            dtype=np.int32,
        )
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
        "version": np.asarray(3, dtype=np.int32),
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
        # Numeric enum values shared by versions 1 to 3, see docs/vision.md.
        "image_interpolation": np.asarray(1, dtype=np.int32),
        "mask_interpolation": np.asarray(0, dtype=np.int32),
        "alignment": np.asarray(1, dtype=np.int32),
        "image_antialias": np.asarray(config.image_antialias, dtype=np.bool_),
        "image_pad_mode": np.asarray(
            _PAD_MODE_CODES[config.image_pad_mode], dtype=np.int32
        ),
        "image_pad_value": np.array(config.image_pad_value, dtype=np.float32),
    }


def _check_record(record: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Check a version 1, 2, or 3 record; label fields of versions 1 and 2 are ignored."""
    checked = {key: np.asarray(val) for key, val in record.items()}
    version = checked["version"]
    if version.ndim != 0:
        raise ValueError(f"version must be a scalar; got shape {version.shape}")
    if int(version) not in (1, 2, 3):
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


# Host leaves of one target family, and the device-only leaves added under it.
FamilySchema = tuple[
    dict[str, ArraySpec | BatchSchema], dict[str, ArraySpec | BatchSchema]
]


class TargetFamily(Protocol):
    """One optional label family replayed by the dense engine.

    A family owns its ``input_keys`` (original-frame sample keys, of which
    ``required_input_keys`` must be present) and writes exactly one output key,
    ``name``. ``prepare`` decodes and validates its inputs against the image size
    and returns them keyed by input key (omitting absent optional inputs); it reads
    only the config fields named by ``prepare_fields``, the ones the preprocess
    cache fingerprint hashes. ``replay`` maps prepared inputs through a
    ``SpatialView`` and packs targets; ``schema`` returns the host leaves and the
    device-only additions under ``name``; ``index_map`` names the
    ``(leaf, capacity)`` the device stage expands into boolean ``masks``, or
    ``None``.
    """

    name: ClassVar[str]
    input_keys: ClassVar[tuple[str, ...]]
    required_input_keys: ClassVar[tuple[str, ...]]
    prepare_fields: ClassVar[tuple[str, ...]]

    @property
    def index_map(self) -> tuple[str, int] | None: ...

    def prepare(
        self, sample: Mapping[str, Any], image_hw: tuple[int, int]
    ) -> dict[str, Any]: ...

    def replay(
        self, inputs: Mapping[str, Any], view: SpatialView
    ) -> dict[str, Any]: ...

    def schema(self, height: int, width: int) -> FamilySchema: ...

    def to_dict(self) -> dict[str, Any]: ...


def _check_targets(targets: Sequence[TargetFamily]) -> tuple[TargetFamily, ...]:
    families = tuple(targets)
    names = [family.name for family in families]
    if len(set(names)) != len(names):
        raise ValueError(f"target families must have distinct names; got {names}")
    return families


def _family_inputs(sample: Mapping[str, Any], family: TargetFamily) -> dict[str, Any]:
    """Return the family's present inputs from a validated sample."""
    return {
        key: sample[key] for key in family.input_keys if sample.get(key) is not None
    }


def _describe_with_targets(
    op: Any, targets: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    """Describe a host op whose ``targets`` tuple is described by family name.

    Family configs serialize as plain field mappings, so keying them by name keeps
    cache fingerprints and executed configs unambiguous across families.
    """
    described = {item.name: getattr(op, item.name) for item in fields(op)}
    described["targets"] = dict(targets)
    return described


def validate_dense_sample(
    sample: Mapping[str, Any],
    targets: Sequence[TargetFamily] = (),
) -> dict[str, Any]:
    """Check an HWC RGB image, each family's inputs, and annotation validity.

    Returns the sample with the validated image, every family's prepared inputs
    under their input keys, and a validated boolean ``annotation_valid_mask`` when
    one is supplied; nothing is resampled or cropped.
    """
    image = _validate_rgb_image_hwc(sample["image"])
    expected_hw = (int(image.shape[0]), int(image.shape[1]))
    result = dict(sample) | {"image": image}
    for family in targets:
        for key in family.required_input_keys:
            if sample.get(key) is None:
                raise ValueError(
                    f"the {family.name!r} target family requires sample input {key!r}"
                )
        result |= family.prepare(sample, expected_hw)
    if (
        "annotation_valid_mask" in sample
        and sample["annotation_valid_mask"] is not None
    ):
        result["annotation_valid_mask"] = _validate_annotation_valid_mask(
            sample["annotation_valid_mask"], expected_hw
        )
    return result


def _categorical_fields(
    sample: Mapping[str, Any],
    requested: Mapping[str, int | bool] | None,
    reserved: frozenset[str],
) -> dict[str, tuple[np.ndarray, int | bool]]:
    """Check extra integer or boolean HW/HW1 maps and their constant fills."""
    checked: dict[str, tuple[np.ndarray, int | bool]] = {}
    image_shape = np.asarray(sample["image"]).shape[:2]
    for name, fill in (requested or {}).items():
        if name in reserved:
            raise ValueError(f"{name} is replayed by its own contract")
        if name not in sample:
            raise ValueError(f"sample has no categorical field {name}")
        values = np.asarray(sample[name])
        if values.dtype == np.bool_:
            if type(fill) is not bool:
                raise TypeError(f"{name} fill must be boolean")
        elif values.dtype in _CATEGORICAL_DTYPES:
            info = np.iinfo(values.dtype)
            if type(fill) is not int or not int(info.min) <= fill <= int(info.max):
                raise ValueError(f"{name} fill must be an integer that fits its dtype")
        else:
            raise TypeError(
                f"{name} must have bool/uint8/uint16/int16/int32/int64 dtype"
            )
        if values.ndim == 3:
            if values.shape[-1] != 1:
                raise ValueError(f"{name} must have shape [H, W] or [H, W, 1]")
            values = values[:, :, 0]
        elif values.ndim != 2:
            raise ValueError(f"{name} must have shape [H, W] or [H, W, 1]")
        if values.shape != image_shape:
            raise ValueError(f"image/{name} size mismatch")
        checked[name] = (np.ascontiguousarray(values), fill)
    return checked


def _nearest_indices(
    shape: tuple[int, ...],
    size: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Source rows and columns of window ``[start, stop)`` for an HW ``shape`` resized to ``size``."""
    indices: list[np.ndarray] = []
    for axis in (0, 1):
        length = int(shape[axis])
        centers = np.arange(int(start[axis]), int(stop[axis]), dtype=np.float64) + 0.5
        scale = float(length) / float(size[axis])
        nearest = np.floor(centers * scale).astype(np.int64)
        indices.append(np.minimum(nearest, length - 1))
    return indices[0], indices[1]


def _as_slice(indices: np.ndarray) -> slice | None:
    """The basic slice selecting ``indices`` when they ascend in one positive step."""
    first = int(indices[0])
    step = int(indices[1]) - first if indices.size > 1 else 1
    if step <= 0 or not np.array_equal(
        indices, np.arange(first, first + step * indices.size, step)
    ):
        return None
    return slice(first, first + step * (indices.size - 1) + 1, step)


def _gather(array: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """``array[rows][:, cols]`` as a new C-contiguous array.

    Chained fancy indexing yields a column-major result that every consumer then
    transposes; ``take`` gathers row-major, and a strided slice (such as the
    ``1::2`` grid of a half-scale view) is cheaper still.
    """
    row_slice, col_slice = _as_slice(rows), _as_slice(cols)
    if row_slice is not None and col_slice is not None:
        return array[row_slice, col_slice].copy()
    return array.take(rows, axis=0).take(cols, axis=1)


def _finite_pixels(values: np.ndarray) -> np.ndarray:
    """HW pixels of an HW or HWC field whose every channel is finite."""
    if values.ndim == 2:
        return np.isfinite(values)
    # Per-channel passes: reducing over a short trailing axis is ~40x slower.
    finite = np.isfinite(values[..., 0])
    for channel in range(1, values.shape[-1]):
        finite &= np.isfinite(values[..., channel])
    return finite


def _nearest(
    array: np.ndarray,
    size: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
) -> np.ndarray:
    """Sample rows and columns ``[start, stop)`` of ``array`` resized to ``size``."""
    rows, cols = _nearest_indices(array.shape, size, start, stop)
    return _gather(array, rows, cols)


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


def _bilinear_taps(
    length: int, resized: int, start: int, stop: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source taps and ``float32`` weights of half-pixel bilinear sampling along one axis."""
    position = np.clip(
        (np.arange(start, stop, dtype=np.float64) + 0.5) * length / resized - 0.5,
        0.0,
        float(length - 1),
    )
    low = np.floor(position).astype(np.int64)
    return low, np.minimum(low + 1, length - 1), (position - low).astype(np.float32)


def _bilinear_window(
    values: np.ndarray,
    resized_size: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
) -> np.ndarray:
    """Half-pixel non-antialiased ``float32`` bilinear resampling of an HW or HWC field.

    Covers window ``[start, stop)`` of the field resized to ``resized_size``.
    """
    res_h, res_w = int(resized_size[0]), int(resized_size[1])
    window = (int(start[0]), int(start[1]), int(stop[0]), int(stop[1]))
    if window == (0, 0, res_h, res_w):
        return _cv2_bilinear(values, (res_h, res_w))

    (y0, y1, dy), (x0, x1, dx) = (
        _bilinear_taps(
            int(values.shape[axis]),
            int(resized_size[axis]),
            int(start[axis]),
            int(stop[axis]),
        )
        for axis in (0, 1)
    )
    channels = (1,) * (values.ndim - 2)
    dy = dy.reshape(-1, 1, *channels)
    dx = dx.reshape(1, -1, *channels)
    interp_y = values[y0] * (1.0 - dy) + values[y1] * dy
    return np.ascontiguousarray(interp_y[:, x0] * (1.0 - dx) + interp_y[:, x1] * dx)


def _bilinear_window_no_antialias(
    image: np.ndarray,
    resized_size: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
) -> np.ndarray:
    """Exact half-pixel non-antialiased bilinear resampling over window ``[start, stop)``."""
    interp = _bilinear_window(
        image.astype(np.float32, copy=False), resized_size, start, stop
    )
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


_Affine = tuple[float, float, float, float]


def _affine_coefficients(record: Mapping[str, np.ndarray]) -> _Affine:
    """``(ax, bx, ay, by)`` mapping a checked record's original frame to model input."""
    scale = record["resized_size"] / record["original_size"]
    width = float(record["crop_box"][3])
    # (top, left) of the resized frame inside the crop, and of the crop inside
    # the model input.
    inside = (record["pre_padding"][::2] - record["crop_box"][:2]).astype(np.float64)
    post = record["post_padding"][::2].astype(np.float64)
    ay, by = float(scale[0]), float(inside[0] + post[0])
    if bool(record["horizontal_flip"]):
        return -float(scale[1]), float(width - inside[1] + post[1]), ay, by
    return float(scale[1]), float(inside[1] + post[1]), ay, by


def _inverse_affine(affine: _Affine) -> _Affine:
    ax, bx, ay, by = affine
    return 1.0 / ax, -bx / ax, 1.0 / ay, -by / ay


def _map_boxes(boxes: np.ndarray, affine: _Affine) -> np.ndarray:
    """Map ``float64`` xyxy rows through ``affine``, re-sorting x when it mirrors."""
    ax, bx, ay, by = affine
    xs = np.sort(boxes[:, 0::2] * ax + bx, axis=1)
    ys = boxes[:, 1::2] * ay + by
    return np.stack([xs[:, 0], ys[:, 0], xs[:, 1], ys[:, 1]], axis=1)


def _map_intrinsics(intrinsics: np.ndarray, affine: _Affine) -> np.ndarray:
    """Return ``A @ K @ M`` for pixel map ``A`` and camera mirror ``M = diag(sign(ax), 1, 1)``.

    Projecting the mirrored camera point through the result lands where ``A``
    maps the original projection, so focal lengths stay positive under flips.
    """
    ax, bx, ay, by = affine
    pixel_map = np.array([[ax, 0.0, bx], [0.0, ay, by], [0.0, 0.0, 1.0]])
    mirror = np.diag([math.copysign(1.0, ax), 1.0, 1.0])
    return pixel_map @ intrinsics @ mirror


def _orient_boxes_3d(boxes: np.ndarray, flip: bool) -> np.ndarray:
    """Mirror ``float64`` 3D box rows across the camera's ``x = 0`` plane when
    ``flip``, then give every quaternion the canonical sign ``w >= 0``.

    The box→camera rotation becomes ``M R M_lat`` with ``M = diag(-1, 1, 1)`` and
    ``M_lat = diag(1, 1, -1)``: a proper rotation whose heading (local +x) is the
    mirrored heading. In quaternions ``M R M`` is ``(w, x, -y, -z)`` and
    ``M M_lat`` is a half turn about y, so the product is ``(y, z, w, x)``.
    ``q`` and ``-q`` are the same rotation; one sign for every row keeps the
    targets of flipped and unflipped samples comparable.
    """
    rows = boxes.copy()
    if flip:
        rows[:, 0] = -boxes[:, 0]
        rows[:, 6:] = boxes[:, [8, 9, 6, 7]]
    rows[rows[:, 6] < 0.0, 6:] *= -1.0
    return rows.astype(np.float32)


@dataclass(frozen=True, eq=False)
class SpatialView:
    """Replay of one geometry record, built once per (sample, record).

    Continuous original-frame coordinates (pixel ``(r, c)`` covers
    ``[r, r + 1) x [c, c + 1)``) map to model-input coordinates as
    ``x' = ax * x + bx`` and ``y' = ay * y + by``; a horizontal flip makes ``ax``
    negative. ``source_valid_mask`` marks model-input pixels backed by the source
    frame and ``annotation_valid_mask`` is the replayed original-frame annotation
    validity (``None`` when none was supplied), which ``label_valid_mask``
    composes for label maps. ``image``, ``categorical``,
    ``float_map``, and ``vector_map`` resample whole fields (every nearest field of
    one height and width shares its gather indices); ``boxes``, ``intrinsics``,
    ``boxes_3d``, and ``extrinsics`` map geometric annotations through the same
    affine map, mirroring the camera frame across ``x = 0`` under a flip.
    """

    record: Mapping[str, Any]
    original_annotation_valid_mask: InitVar[np.ndarray | None] = None
    ax: float = field(init=False)
    bx: float = field(init=False)
    ay: float = field(init=False)
    by: float = field(init=False)
    source_valid_mask: np.ndarray = field(init=False, repr=False)
    annotation_valid_mask: np.ndarray | None = field(init=False, repr=False)
    _start: np.ndarray = field(init=False, repr=False)
    _stop: np.ndarray = field(init=False, repr=False)
    _pre_padding: np.ndarray = field(init=False, repr=False)
    _offset: np.ndarray = field(init=False, repr=False)
    _indices_by_hw: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = field(
        init=False, repr=False
    )

    def __post_init__(self, original_annotation_valid_mask: np.ndarray | None) -> None:
        record = _check_record(self.record)
        resized = record["resized_size"]
        origin, size = record["crop_box"][:2], record["crop_box"][2:]
        before = record["pre_padding"][::2]
        # Version 2+ resamples only the crop window when it lies inside the resized
        # frame; version 1 resamples the whole frame, then pads and crops.
        window = (
            (int(record["version"]) >= 2)
            & (origin >= before)
            & (origin + size <= before + resized)
        )
        start = np.where(window, origin - before, 0).astype(np.int32)
        set_attr = object.__setattr__
        set_attr(self, "record", record)
        for name, value in zip(
            ("ax", "bx", "ay", "by"), _affine_coefficients(record), strict=True
        ):
            set_attr(self, name, value)
        set_attr(self, "_start", start)
        set_attr(
            self, "_stop", np.where(window, start + size, resized).astype(np.int32)
        )
        set_attr(
            self,
            "_pre_padding",
            np.where(np.repeat(window, 2), 0, record["pre_padding"]).astype(np.int32),
        )
        set_attr(self, "_offset", np.where(window, 0, origin).astype(np.int32))
        set_attr(self, "_indices_by_hw", {})
        # Nearest resampling of an all-True map is all-True with one row and column
        # per sampled index, so the full-resolution map is never built.
        rows, cols = self._nearest_indices(
            (int(record["original_size"][0]), int(record["original_size"][1]))
        )
        set_attr(
            self,
            "source_valid_mask",
            self._pad_crop_flip(np.ones((rows.size, cols.size), dtype=np.bool_), False),
        )
        set_attr(
            self,
            "annotation_valid_mask",
            None
            if original_annotation_valid_mask is None
            else self.categorical(original_annotation_valid_mask, False),
        )

    def _nearest_indices(self, hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        if hw not in self._indices_by_hw:
            self._indices_by_hw[hw] = _nearest_indices(
                hw, self.record["resized_size"], self._start, self._stop
            )
        return self._indices_by_hw[hw]

    @property
    def _affine(self) -> _Affine:
        return self.ax, self.bx, self.ay, self.by

    @property
    def _flip(self) -> bool:
        return self.ax < 0.0

    def _crop_flip(self, arr: np.ndarray) -> np.ndarray:
        top, left = int(self._offset[0]), int(self._offset[1])
        size = self.record["crop_box"][2:]
        cropped = arr[top : top + int(size[0]), left : left + int(size[1])]
        if self._flip:
            cropped = cropped[:, ::-1]
        return np.ascontiguousarray(cropped)

    def _pad_crop_flip(self, sampled: np.ndarray, fill: float) -> np.ndarray:
        padded = _constant_pad(sampled, self._pre_padding, fill)
        return _constant_pad(self._crop_flip(padded), self.record["post_padding"], fill)

    def _bilinear_valid(self, valid: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        """Window pixels whose positively weighted bilinear taps are all valid."""
        resized = self.record["resized_size"]
        (y0, y1, dy), (x0, x1, dx) = (
            _bilinear_taps(
                hw[axis],
                int(resized[axis]),
                int(self._start[axis]),
                int(self._stop[axis]),
            )
            for axis in (0, 1)
        )
        # A zero-weight tap does not contribute, so an exact source position (such
        # as every pixel of an unscaled axis) depends on its own pixel only.
        rows = valid[y0] & (valid[y1] | (dy == 0.0)[:, np.newaxis])
        return rows[:, x0] & (rows[:, x1] | (dx == 0.0)[np.newaxis, :])

    def image(self, arr: Any) -> np.ndarray:
        """Resample an HWC RGB image (``uint8`` or float) to ``uint8`` model input."""
        image = _resample_rgb_uint8(
            np.asarray(arr), self.record, self._start, self._stop
        )
        image = _pad_rgb_uint8(image, self._pre_padding, self.record)
        return _pad_rgb_uint8(
            self._crop_flip(image), self.record["post_padding"], self.record
        )

    def categorical(self, arr: np.ndarray, fill: int | bool) -> np.ndarray:
        """Nearest-resample an integer or boolean HW map, padding with ``fill``."""
        rows, cols = self._nearest_indices((int(arr.shape[0]), int(arr.shape[1])))
        return self._pad_crop_flip(_gather(arr, rows, cols), fill)

    def label_valid_mask(self, labelled: np.ndarray) -> np.ndarray:
        """Model-input pixels that are ``labelled``, source-backed, and annotation-valid."""
        valid = self.source_valid_mask & labelled
        if self.annotation_valid_mask is not None:
            valid = valid & self.annotation_valid_mask
        return np.ascontiguousarray(valid, dtype=np.bool_)

    def float_map(
        self,
        arr: Any,
        fill: float,
        interpolation: MapInterpolation,
        valid: np.ndarray | None = None,
        *,
        finite: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resample an HW or HWC float field to ``float32`` without rescaling values.

        Returns the field and its boolean HW validity: inside ``source_valid_mask``
        and, given source ``valid``, backed only by valid source pixels (the
        sampled pixel for ``"nearest"``, every positively weighted tap for
        ``"bilinear"``). With ``finite``, source pixels with a non-finite channel
        are invalid too. Values outside the returned validity are ``fill``.
        """
        values = np.ascontiguousarray(arr, dtype=np.float32)
        hw = (int(values.shape[0]), int(values.shape[1]))
        if interpolation == "nearest":
            rows, cols = self._nearest_indices(hw)
            sampled = _gather(values, rows, cols)
            sampled_valid = None if valid is None else _gather(valid, rows, cols)
            if finite:
                # Nearest sampling copies values, so checking the samples is exact.
                sampled_finite = _finite_pixels(sampled)
                sampled_valid = (
                    sampled_finite
                    if sampled_valid is None
                    else sampled_valid & sampled_finite
                )
        elif interpolation == "bilinear":
            if finite:
                source_finite = _finite_pixels(values)
                valid = source_finite if valid is None else valid & source_finite
            if valid is not None:
                # Invalid sources may be non-finite; they never reach a valid output.
                values = np.where(
                    valid.reshape(valid.shape + (1,) * (values.ndim - 2)),
                    values,
                    np.float32(0.0),
                )
            sampled = _bilinear_window(
                values, self.record["resized_size"], self._start, self._stop
            )
            sampled_valid = None if valid is None else self._bilinear_valid(valid, hw)
        else:
            raise ValueError(f"unsupported map interpolation {interpolation!r}")
        out_valid = (
            self.source_valid_mask
            if sampled_valid is None
            else self._pad_crop_flip(sampled_valid, False)
        )
        out = self._pad_crop_flip(sampled, fill)
        out[~out_valid] = fill
        return out, out_valid

    def vector_map(
        self,
        arr: Any,
        interpolation: MapInterpolation,
        valid: np.ndarray | None = None,
        *,
        finite: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resample an HW2 ``(dx, dy)`` pixel-displacement field into model-input pixels.

        Resamples like ``float_map`` (``0`` where invalid), then scales the channels
        by ``(ax, ay)``, so a flip also negates ``dx``.
        """
        shape = np.shape(arr)
        if len(shape) != 3 or shape[-1] != 2:
            raise ValueError(f"vector map must have shape [H, W, 2]; got {shape}")
        values, out_valid = self.float_map(
            arr, 0.0, interpolation, valid, finite=finite
        )
        # Per channel in place: broadcasting a length-2 factor is ~5x slower.
        values[..., 0] *= np.float32(self.ax)
        values[..., 1] *= np.float32(self.ay)
        return values, out_valid

    def boxes(self, xyxy: Any) -> tuple[np.ndarray, np.ndarray]:
        """Map continuous xyxy boxes ``[N, 4]`` and clip them to the visible content.

        The content rectangle bounds ``source_valid_mask``. Returns the clipped
        ``float32`` boxes and the ``float32`` clipped / unclipped mapped area
        (``0`` for boxes whose mapped area is zero).
        """
        mapped = _map_boxes(np.asarray(xyxy, dtype=np.float64), self._affine)
        rows = np.flatnonzero(self.source_valid_mask.any(axis=1))
        cols = np.flatnonzero(self.source_valid_mask.any(axis=0))
        low = np.array([cols[0], rows[0]], dtype=np.float64)
        high = np.array([cols[-1] + 1, rows[-1] + 1], dtype=np.float64)
        clipped = np.clip(mapped, np.tile(low, 2), np.tile(high, 2))
        area = np.prod(mapped[:, 2:] - mapped[:, :2], axis=1)
        clipped_area = np.prod(clipped[:, 2:] - clipped[:, :2], axis=1)
        visible = np.divide(
            clipped_area, area, out=np.zeros_like(area), where=area > 0.0
        )
        return clipped.astype(np.float32), visible.astype(np.float32)

    def intrinsics(self, intrinsics: Any) -> np.ndarray:
        """Map a ``[3, 3]`` pinhole matrix to model-input pixels.

        ``fx' = |ax| fx``, ``skew' = ax skew``, ``cx' = ax cx + bx``, ``fy' = ay fy``,
        ``cy' = ay cy + by``: projecting a camera point (x-mirrored under a flip,
        as ``boxes_3d`` and ``extrinsics`` do) lands on its mapped pixel.
        """
        matrix = np.asarray(intrinsics, dtype=np.float64)
        return _map_intrinsics(matrix, self._affine).astype(np.float32)

    def boxes_3d(self, boxes: Any) -> np.ndarray:
        """Return ``[N, 10]`` camera-frame 3D boxes, mirrored across ``x = 0`` under a
        flip, with quaternions ``w >= 0``."""
        return _orient_boxes_3d(np.asarray(boxes, dtype=np.float64), self._flip)

    def extrinsics(self, extrinsics: Any) -> np.ndarray:
        """Return a ``[4, 4]`` camera-to-world transform of the (mirrored) camera frame."""
        matrix = np.asarray(extrinsics, dtype=np.float64)
        if self._flip:
            matrix = matrix @ np.diag([-1.0, 1.0, 1.0, 1.0])
        return matrix.astype(np.float32)


def replay_dense_geometry(
    sample: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    targets: Sequence[TargetFamily] = (),
    categorical_fields: Mapping[str, int | bool] | None = None,
) -> dict[str, Any]:
    """Apply a stored geometry record to an HWC sample without an RNG.

    Emits ``image: uint8[H, W, 3]``, ``geometry``, ``source_valid_mask: bool[H, W]``,
    the replayed ``annotation_valid_mask`` when supplied, each requested
    ``categorical_fields`` map, and one key per target family (named after it)
    holding that family's replayed fields. Family input keys are consumed; every
    other sample key passes through unchanged.
    """
    families = _check_targets(targets)
    return _replay_prepared(
        validate_dense_sample(sample, families), record, families, categorical_fields
    )


def _replay_prepared(
    validated: Mapping[str, Any],
    record: Mapping[str, Any],
    families: tuple[TargetFamily, ...],
    categorical_fields: Mapping[str, int | bool] | None,
) -> dict[str, Any]:
    """``replay_dense_geometry`` of a sample ``validate_dense_sample`` already prepared."""
    view = SpatialView(record, validated.get("annotation_valid_mask"))
    reserved = _REPLAYED_FIELDS | {
        key for family in families for key in (family.name, *family.input_keys)
    }
    extra_fields = _categorical_fields(validated, categorical_fields, reserved)
    image_arr = np.asarray(validated["image"])
    if not np.array_equal(image_arr.shape[:2], view.record["original_size"]):
        raise ValueError("replay requires original sample dimensions")

    consumed = {key for family in families for key in family.input_keys}
    result = {key: value for key, value in validated.items() if key not in consumed}
    result |= {
        "image": view.image(image_arr),
        "geometry": view.record,
        "source_valid_mask": view.source_valid_mask,
    }
    for name, (values, fill) in extra_fields.items():
        result[name] = view.categorical(values, fill)
    if view.annotation_valid_mask is not None:
        result["annotation_valid_mask"] = view.annotation_valid_mask
    for family in families:
        if family.name in result:
            raise ValueError(
                f"sample key {family.name!r} would be overwritten by the "
                f"{family.name!r} target family output"
            )
        result[family.name] = family.replay(_family_inputs(validated, family), view)
    return result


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


def _cv2_bilinear(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """OpenCV ``INTER_LINEAR`` resize of an HW or HWC field.

    Half-pixel centers and clamped borders, any channel count.
    """
    import cv2

    target_h, target_w = int(size[0]), int(size[1])
    field = values.reshape(*values.shape[:2], -1)
    # OpenCV drops a trailing single-channel axis, so each chunk is reshaped back.
    chunks = [
        cv2.resize(
            field[..., start : start + _CV2_MAX_CHANNELS],
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR,
        ).reshape(target_h, target_w, -1)
        for start in range(0, field.shape[2], _CV2_MAX_CHANNELS)
    ]
    resized = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=-1)
    return np.ascontiguousarray(resized.reshape(target_h, target_w, *values.shape[2:]))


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
        arr = _cv2_bilinear(arr, model_size)

    top, _, left, _ = (int(v) for v in checked["post_padding"])
    height, width = int(checked["resized_size"][0]), int(checked["resized_size"][1])
    arr = arr[top : top + height, left : left + width]
    orig_size = (int(checked["original_size"][0]), int(checked["original_size"][1]))
    return _cv2_bilinear(arr, orig_size)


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


def restore_flow(
    flow: Any,
    record: Mapping[str, Any],
    *,
    from_model_input: bool = False,
) -> np.ndarray:
    """Restore an HW2 ``(dx, dy)`` flow prediction to original-frame pixels.

    Resamples like ``restore_dense_scores`` (same evaluation-view contract), then
    divides each channel by the forward pixel scale.
    """
    arr = np.asarray(flow)
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError(f"flow must have shape [H, W, 2]; got {arr.shape}")
    restored = restore_dense_scores(arr, record, from_model_input=from_model_input)
    ax, _, ay, _ = _affine_coefficients(_check_record(record))
    return restored / np.array([ax, ay], dtype=np.float32)


def _check_rows(value: Any, name: str, width: int) -> np.ndarray:
    rows = np.asarray(value, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != width:
        raise ValueError(f"{name} must have shape [N, {width}]; got {rows.shape}")
    return rows


def restore_boxes(
    boxes: Any,
    record: Mapping[str, Any],
    *,
    clip: bool = True,
) -> np.ndarray:
    """Map model-input xyxy boxes ``[N, 4]`` back to the original frame.

    Inverts the affine map of any record, training crops and flips included;
    ``clip`` bounds the result to the original image.
    """
    checked = _check_record(record)
    restored = _map_boxes(
        _check_rows(boxes, "boxes", 4),
        _inverse_affine(_affine_coefficients(checked)),
    )
    if clip:
        height, width = (float(v) for v in checked["original_size"])
        restored = np.clip(restored, 0.0, [width, height, width, height])
    return restored.astype(np.float32)


def restore_intrinsics(intrinsics: Any, record: Mapping[str, Any]) -> np.ndarray:
    """Map a model-input ``[3, 3]`` pinhole matrix back to the original camera."""
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"intrinsics must have shape [3, 3]; got {matrix.shape}")
    affine = _inverse_affine(_affine_coefficients(_check_record(record)))
    return _map_intrinsics(matrix, affine).astype(np.float32)


def restore_boxes_3d(boxes: Any, record: Mapping[str, Any]) -> np.ndarray:
    """Map model-input-frame 3D boxes ``[N, 10]`` back to the original camera frame,
    with quaternions ``w >= 0``."""
    flip = bool(_check_record(record)["horizontal_flip"])
    return _orient_boxes_3d(_check_rows(boxes, "boxes", 10), flip)


def read_original_mask(
    source: RecordSource,
    index: int,
    *,
    key: str = "mask",
) -> np.ndarray:
    """Retrieve an original-resolution 2-D integer ground-truth mask from ``source[index]``.

    ``key == "panoptic_mask"`` decodes through ``decode_panoptic_mask_payload``
    (COCO RGB/RGBA ``R + 256*G + 65536*B`` or grayscale ids as ``int64 [H, W]``);
    every other key decodes through ``decode_mask_payload(dtype="auto")`` (8/16-bit
    grayscale PNGs, or materialized integer ``[H, W]`` / ``[H, W, 1]`` arrays).
    """
    from xylax.vision.host.decode import decode_mask_payload

    record = source[index]
    if key not in record:
        raise KeyError(f"Record {index} has no field {key!r}.")
    return decode_mask_payload(
        record[key], dtype="panoptic" if key == "panoptic_mask" else "auto"
    )


@dataclass(frozen=True)
class ValidateDenseSample:
    """Picklable deterministic ``HostTransform`` validating dense samples.

    Runs ``validate_dense_sample`` for the image, annotation validity, and every
    target family. With ``keep_original_annotations``, also stores the validated
    original-frame inputs as ``original[<family>][<input key>]`` and
    ``original["annotation_valid_mask"]``; geometry replay passes them through.
    """

    targets: tuple[TargetFamily, ...] = ()
    keep_original_annotations: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", _check_targets(self.targets))
        if not isinstance(self.keep_original_annotations, bool):
            raise TypeError("keep_original_annotations must be a bool")

    @property
    def is_stochastic(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        # Only what ``prepare`` reads, so replay and packing settings never
        # invalidate a preprocess cache.
        return _describe_with_targets(
            self,
            {
                family.name: {
                    key: value
                    for key, value in family.to_dict().items()
                    if key in family.prepare_fields
                }
                for family in self.targets
            },
        )

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        validated = validate_dense_sample(sample, self.targets)
        if not self.keep_original_annotations:
            return validated
        original: dict[str, Any] = {}
        for family in self.targets:
            inputs = _family_inputs(validated, family)
            if inputs:
                original[family.name] = inputs
        if validated.get("annotation_valid_mask") is not None:
            original["annotation_valid_mask"] = validated["annotation_valid_mask"]
        if original:
            validated["original"] = original
        return validated


@dataclass(frozen=True)
class DenseGeometryTransform:
    """Picklable ``HostTransform`` sampling and replaying recorded dense geometry.

    Training samples a record from the passed rng, or from ``record_seeds`` looked
    up by ``metadata["example_id"]`` (else ``global_record_index``); evaluation
    samples the deterministic view on ``resolved_eval_canvas``. The record is
    replayed like ``replay_dense_geometry`` with ``targets`` and
    ``categorical_fields``, on a sample ``ValidateDenseSample`` (or its cached
    output) already prepared for the same ``targets``.
    """

    config: DenseGeometryConfig
    targets: tuple[TargetFamily, ...] = ()
    is_training: bool = True
    eval_canvas: tuple[int, int] | None = None
    fixed_eval_canvas: bool = True
    categorical_fields: tuple[tuple[str, int | bool], ...] = ()
    record_seeds: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config, DenseGeometryConfig):
            raise TypeError("config must be a DenseGeometryConfig")
        object.__setattr__(self, "targets", _check_targets(self.targets))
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

    def to_dict(self) -> dict[str, Any]:
        return _describe_with_targets(
            self, {family.name: family.to_dict() for family in self.targets}
        )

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
        return _replay_prepared(sample, record, self.targets, cat_fields)


@dataclass(frozen=True)
class DecodeAndDenseGeometryTransform:
    """Picklable ``HostTransform`` decoding and validating a raw dense record, then
    replaying geometry.

    ``transform(source[i], None)`` on a ``dense_views_from_files`` source yields the
    decoded, geometry-replayed view of file ``i``.
    """

    decode_op: DecodeVisionImage
    geometry_op: DenseGeometryTransform

    def __post_init__(self) -> None:
        from xylax.vision.host.decode import DecodeVisionImage

        if not isinstance(self.decode_op, DecodeVisionImage):
            raise TypeError("decode_op must be a DecodeVisionImage")
        if not isinstance(self.geometry_op, DenseGeometryTransform):
            raise TypeError("geometry_op must be a DenseGeometryTransform")

    @property
    def is_stochastic(self) -> bool:
        return self.geometry_op.is_stochastic

    @property
    def record_seeds(self) -> tuple[tuple[int, ...], ...] | None:
        return self.geometry_op.record_seeds

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        validated = validate_dense_sample(
            self.decode_op(sample), self.geometry_op.targets
        )
        return self.geometry_op(validated, rng)


def dense_views_from_files(
    image_paths: Sequence[str | os.PathLike[str]],
    config: DenseGeometryConfig,
    *,
    mask_paths: Sequence[str | os.PathLike[str]] | None = None,
    targets: Sequence[TargetFamily] = (),
    seeds: Sequence[Any] | np.ndarray | None = None,
    eval_canvas: tuple[int, int] | None = None,
    fixed_eval_canvas: bool = False,
    allow_symlinks: bool = False,
) -> tuple[TabularRecordSource, DecodeAndDenseGeometryTransform]:
    """Build a JAX-free ``(TabularRecordSource, DecodeAndDenseGeometryTransform)`` pair.

    The source emits undecoded ``path`` (and ``mask``) file paths with
    ``example_id = str(i)``; element ``i`` obtained via ``transform(source[i], None)``
    matches ``replay_dense_geometry`` of the decoded sample with ``targets`` and the
    training record for ``seeds[i]`` (when ``seeds`` is provided) or the evaluation
    record (when ``seeds`` is ``None``). Mask files are decoded by the target family
    that reads ``mask`` (e.g. ``SemanticTargetConfig.mask_dtype``), which
    ``mask_paths`` requires. Symlinked files are rejected unless
    ``allow_symlinks=True``.
    """
    from xylax.sources.tabular import from_columns
    from xylax.vision.host.decode import DecodeVisionImage

    families = tuple(targets)
    if isinstance(image_paths, (str, bytes)) or not isinstance(image_paths, Sequence):
        raise TypeError("image_paths must be a sequence of filesystem paths.")
    columns: dict[str, list[str]] = {"path": [os.fspath(p) for p in image_paths]}
    if mask_paths is not None:
        if isinstance(mask_paths, (str, bytes)) or not isinstance(mask_paths, Sequence):
            raise TypeError("mask_paths must be a sequence of filesystem paths.")
        if len(mask_paths) != len(image_paths):
            raise ValueError(
                f"mask_paths length ({len(mask_paths)}) must match image_paths length "
                f"({len(image_paths)})."
            )
        if not any("mask" in family.input_keys for family in families):
            raise ValueError(
                "mask_paths requires a target family that reads 'mask', such as "
                "SemanticTargetConfig."
            )
        columns["mask"] = [os.fspath(p) for p in mask_paths]
    source = from_columns(
        columns,
        path_columns=tuple(columns),
        allow_symlinks=allow_symlinks,
        dataset_name="files",
    )

    record_seeds: tuple[tuple[int, ...], ...] | None = None
    if seeds is not None:
        seed_list = list(seeds)
        if len(seed_list) != len(source):
            raise ValueError(
                f"seeds length ({len(seed_list)}) must match image_paths length ({len(source)})"
            )
        # Raw seeds: DenseGeometryTransform normalizes them, and normalizing twice
        # rejects int seeds and masked negative words.
        record_seeds = tuple(seed_list)

    geometry_op = DenseGeometryTransform(
        config=config,
        targets=families,
        is_training=record_seeds is not None,
        eval_canvas=eval_canvas,
        fixed_eval_canvas=fixed_eval_canvas,
        record_seeds=record_seeds,
    )
    return source, DecodeAndDenseGeometryTransform(DecodeVisionImage(), geometry_op)


# ---------------------------------------------------------------------------
# Non-recorded paired segmentation crop/eval transforms (VisionPairedSegmentationSpec)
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
        from xylax.vision.host.crops import validate_crop_params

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
        from xylax.vision.host.crops import apply_paired_crop_uint8

        has_mask = self.mask_key in sample and sample[self.mask_key] is not None
        mask: np.ndarray | None = (
            np.ascontiguousarray(sample[self.mask_key]) if has_mask else None
        )
        out_img, out_mask = apply_paired_crop_uint8(
            sample[self.image_key],
            size=(self.image_size, self.image_size),
            crop_type=self.crop_type,
            rng=rng,
            op_name=f"PairedSegmentationCropTransform({self.crop_type!r})",
            crop_scale=self.crop_scale,
            crop_ratio=self.crop_ratio,
            padding=self.padding,
            pad_mode=self.pad_mode,
            interpolation=self.interpolation,
            horizontal_flip_probability=self.horizontal_flip_probability,
            vertical_flip_probability=self.vertical_flip_probability,
            mask=mask,
            mask_resize_fn=_resize_mask_nearest,
            mask_pad_fn=lambda m, pad: _constant_pad(
                m, np.array([pad, pad, pad, pad], dtype=np.int32), self.mask_fill_value
            ),
        )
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
        from xylax.vision.host.crops import (
            resize_rgb_uint8,
            resize_short_side_uint8,
        )

        image = np.ascontiguousarray(sample[self.image_key], dtype=np.uint8)
        has_mask = self.mask_key in sample and sample[self.mask_key] is not None
        mask: np.ndarray | None = (
            np.ascontiguousarray(sample[self.mask_key]) if has_mask else None
        )

        if self.patch_align:
            resized_img, _ = resize_short_side_uint8(
                image, self.image_size, interpolation=self.interpolation
            )
            rh, rw = int(resized_img.shape[0]), int(resized_img.shape[1])
            assert self.eval_canvas is not None
            th, tw = self.eval_canvas
            if rh > th or rw > tw:
                scale = min(float(th) / rh, float(tw) / rw)
                rh = max(1, min(th, int(round(rh * scale))))
                rw = max(1, min(tw, int(round(rw * scale))))
                resized_img = resize_rgb_uint8(
                    image, (rh, rw), interpolation=self.interpolation
                )
            pad_widths = np.array([0, th - rh, 0, tw - rw], dtype=np.int32)
            out_img = _constant_pad(resized_img, pad_widths, 0)
            if mask is not None:
                resized_mask = _resize_mask_nearest(mask, (rh, rw))
                out_mask = _constant_pad(resized_mask, pad_widths, self.mask_fill_value)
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
        from xylax.vision.host.decode import decode_mask_png as _decode_mask_png

        globals()["decode_mask_png"] = _decode_mask_png
        return _decode_mask_png
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CropType",
    "DecodeAndDenseGeometryTransform",
    "DenseGeometryConfig",
    "DenseGeometryTransform",
    "InterpolationMode",
    "MapInterpolation",
    "PadMode",
    "PairedSegmentationCropTransform",
    "PairedSegmentationEvalTransform",
    "SpatialView",
    "ValidateDenseSample",
    "center_dense_crop",
    "decode_mask_png",
    "dense_views_from_files",
    "eval_resized_size",
    "read_original_mask",
    "replay_dense_geometry",
    "resolve_eval_canvas",
    "restore_boxes",
    "restore_boxes_3d",
    "restore_dense_predictions",
    "restore_dense_scores",
    "restore_flow",
    "restore_intrinsics",
    "sample_dense_geometry",
    "train_input_size",
    "validate_dense_sample",
]
