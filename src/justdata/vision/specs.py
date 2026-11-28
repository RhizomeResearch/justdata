"""JAX-free vision classification and DINOv2 SSL pipeline specs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
import math
from typing import Any, Literal, Self, TypeVar

import numpy as np

from justdata.core.protocols import ArraySpec, BatchSchema, HostTransform
from justdata.core.specs import (
    HostStage,
    PipelinePlan,
    PipelineSpec,
    _SerializableConfig,
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGENET_NORM: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    IMAGENET_MEAN,
    IMAGENET_STD,
)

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
AugmentType = Literal[
    "none",
    "rand_augment",
    "trivial_augment",
    "trivial_augment_wide",
    "color_jitter",
]
LabelMode = Literal["single_label", "multi_label", "event_frames"]
NormalizationMode = Literal["mean_std", "per_image"]
EvalViewMode = Literal["center_crop", "resize_crop", "multi_crop"]

_VALID_CROP_TYPES: frozenset[str] = frozenset(
    {
        "none",
        "random_resized",
        "random_resized_hvflip",
        "random_pad",
        "random_hflip",
        "resize_random_hflip",
        "random_rot90_hflip",
    }
)
_VALID_PAD_MODES: frozenset[str] = frozenset({"CONSTANT", "REFLECT", "SYMMETRIC"})
_VALID_INTERPOLATIONS: frozenset[str] = frozenset({"bilinear", "bicubic"})
_VALID_AUGMENT_TYPES: frozenset[str] = frozenset(
    {
        "none",
        "rand_augment",
        "trivial_augment",
        "trivial_augment_wide",
        "color_jitter",
    }
)
_VALID_LABEL_MODES: frozenset[str] = frozenset(
    {"single_label", "multi_label", "event_frames"}
)
_VALID_NORMALIZATION_MODES: frozenset[str] = frozenset({"mean_std", "per_image"})
_VALID_EVAL_VIEW_MODES: frozenset[str] = frozenset(
    {"center_crop", "resize_crop", "multi_crop"}
)
_SUPPORTED_CUTPOINTS: tuple[str, ...] = ("host_preprocessed", "host_ready")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def _require_int(
    name: str,
    value: Any,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if not _is_strict_int(value):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {value!r}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}; got {value!r}.")
    return int(value)


def _require_float(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if minimum is not None:
        if strict_min and fval <= minimum:
            raise ValueError(f"{name} must be > {minimum}; got {value!r}.")
        if not strict_min and fval < minimum:
            raise ValueError(f"{name} must be >= {minimum}; got {value!r}.")
    if maximum is not None:
        if strict_max and fval >= maximum:
            raise ValueError(f"{name} must be < {maximum}; got {value!r}.")
        if not strict_max and fval > maximum:
            raise ValueError(f"{name} must be <= {maximum}; got {value!r}.")
    return fval


def _require_literal(name: str, value: Any, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(repr(item) for item in sorted(allowed))
        raise ValueError(f"{name} must be one of {choices}; got {value!r}.")
    return value


def _coerce_str_tuple(name: str, value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of strings.")
    result: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(f"{name}[{idx}] must be a non-empty string; got {item!r}.")
        result.append(item)
    return tuple(result)


def _coerce_float_pair(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_min: bool = False,
    require_ordered: bool = True,
) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a 2-element sequence of numbers.")
    if len(value) != 2:
        raise ValueError(f"{name} must have length 2; got length {len(value)}.")
    low = _require_float(
        f"{name}[0]",
        value[0],
        minimum=minimum,
        maximum=maximum,
        strict_min=strict_min,
    )
    high = _require_float(
        f"{name}[1]",
        value[1],
        minimum=minimum,
        maximum=maximum,
        strict_min=strict_min,
    )
    if require_ordered and low > high:
        raise ValueError(f"{name} lower bound ({low}) must be <= upper bound ({high}).")
    return (low, high)


def _coerce_float_tuple(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of numbers.")
    return tuple(
        _require_float(f"{name}[{idx}]", item, minimum=minimum, maximum=maximum)
        for idx, item in enumerate(value)
    )


def _coerce_norm_params(
    value: Any,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            "normalization_params must be a (mean, std) pair of 3-float sequences."
        )
    if len(value) != 2:
        raise ValueError(
            f"normalization_params must contain (mean, std); got length {len(value)}."
        )
    raw_mean, raw_std = value
    if (
        isinstance(raw_mean, (str, bytes))
        or not isinstance(raw_mean, Sequence)
        or len(raw_mean) != 3
    ):
        raise ValueError("normalization_params[0] (mean) must have 3 numeric channels.")
    if (
        isinstance(raw_std, (str, bytes))
        or not isinstance(raw_std, Sequence)
        or len(raw_std) != 3
    ):
        raise ValueError("normalization_params[1] (std) must have 3 numeric channels.")
    mean = (
        _require_float("normalization_params.mean[0]", raw_mean[0]),
        _require_float("normalization_params.mean[1]", raw_mean[1]),
        _require_float("normalization_params.mean[2]", raw_mean[2]),
    )
    std = (
        _require_float(
            "normalization_params.std[0]", raw_std[0], minimum=0.0, strict_min=True
        ),
        _require_float(
            "normalization_params.std[1]", raw_std[1], minimum=0.0, strict_min=True
        ),
        _require_float(
            "normalization_params.std[2]", raw_std[2], minimum=0.0, strict_min=True
        ),
    )
    return (mean, std)


_ConfigT = TypeVar("_ConfigT", bound=_SerializableConfig)


def _coerce_nested_config(
    name: str,
    cls: type[_ConfigT],
    value: Any,
    *,
    allow_none: bool = True,
) -> _ConfigT | None:
    if value is None:
        if allow_none:
            return None
        raise TypeError(f"{name} must be a {cls.__name__} or mapping, not None.")
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls.from_dict(value)
    raise TypeError(
        f"{name} must be a {cls.__name__} or mapping; got {type(value).__name__}."
    )


def _collect_vision_backend_versions() -> dict[str, str]:
    """Return installed Pillow and OpenCV versions without importing JAX or C extensions."""
    versions: dict[str, str] = {}
    try:
        versions["pillow"] = package_version("pillow")
    except PackageNotFoundError:
        pass
    for pkg in (
        "opencv-python-headless",
        "opencv-python",
        "opencv-contrib-python-headless",
        "opencv-contrib-python",
    ):
        try:
            versions["opencv"] = package_version(pkg)
            break
        except PackageNotFoundError:
            continue
    return dict(sorted(versions.items()))


@dataclass(frozen=True)
class RandAugmentConfig(_SerializableConfig):
    """Frozen 31-bin RandAugment configuration (compiled into HostStage.augment)."""

    num_layers: int = 2
    magnitude: float = 9.0
    magnitude_std: float = 0.0
    prob_to_apply: float | None = None
    cutout_const: float = 40.0
    translate_const: float = 100.0
    rotate_max: float = 30.0
    shear_max: float = 0.3
    enhance_max: float = 0.9
    posterize_max_bits: int = 4
    exclude_ops: tuple[str, ...] = ()

    def validate(self) -> Self:
        object.__setattr__(
            self, "num_layers", _require_int("num_layers", self.num_layers, minimum=0)
        )
        object.__setattr__(
            self,
            "magnitude",
            _require_float("magnitude", self.magnitude, minimum=0.0, maximum=30.0),
        )
        object.__setattr__(
            self,
            "magnitude_std",
            _require_float("magnitude_std", self.magnitude_std, minimum=0.0),
        )
        if self.prob_to_apply is not None:
            object.__setattr__(
                self,
                "prob_to_apply",
                _require_float(
                    "prob_to_apply", self.prob_to_apply, minimum=0.0, maximum=1.0
                ),
            )
        object.__setattr__(
            self,
            "cutout_const",
            _require_float("cutout_const", self.cutout_const, minimum=0.0),
        )
        object.__setattr__(
            self,
            "translate_const",
            _require_float("translate_const", self.translate_const, minimum=0.0),
        )
        object.__setattr__(
            self,
            "rotate_max",
            _require_float("rotate_max", self.rotate_max, minimum=0.0),
        )
        object.__setattr__(
            self,
            "shear_max",
            _require_float("shear_max", self.shear_max, minimum=0.0),
        )
        object.__setattr__(
            self,
            "enhance_max",
            _require_float("enhance_max", self.enhance_max, minimum=0.0),
        )
        object.__setattr__(
            self,
            "posterize_max_bits",
            _require_int(
                "posterize_max_bits", self.posterize_max_bits, minimum=0, maximum=7
            ),
        )
        object.__setattr__(
            self, "exclude_ops", _coerce_str_tuple("exclude_ops", self.exclude_ops)
        )
        return self


@dataclass(frozen=True)
class TrivialAugmentConfig(_SerializableConfig):
    """Frozen TrivialAugment / TrivialAugmentWide configuration."""

    wide: bool = True
    cutout_const: float = 40.0
    translate_const: float | None = None
    exclude_ops: tuple[str, ...] = ()

    def validate(self) -> Self:
        _require_bool("wide", self.wide)
        object.__setattr__(
            self,
            "cutout_const",
            _require_float("cutout_const", self.cutout_const, minimum=0.0),
        )
        if self.translate_const is not None:
            object.__setattr__(
                self,
                "translate_const",
                _require_float("translate_const", self.translate_const, minimum=0.0),
            )
        object.__setattr__(
            self, "exclude_ops", _coerce_str_tuple("exclude_ops", self.exclude_ops)
        )
        return self

    def resolved_translate_const(self, image_width: int) -> float:
        """Resolve ``translate_const=None`` per v1/torchvision rules."""
        if self.translate_const is not None:
            return self.translate_const
        if self.wide:
            return 32.0
        return (150.0 / 331.0) * float(image_width)


@dataclass(frozen=True)
class ColorJitterConfig(_SerializableConfig):
    """Frozen HSV/RGB color jitter configuration (executed in DeviceStage)."""

    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    hue: float = 0.0
    probability: float = 1.0

    def validate(self) -> Self:
        object.__setattr__(
            self,
            "brightness",
            _require_float("brightness", self.brightness, minimum=0.0),
        )
        object.__setattr__(
            self, "contrast", _require_float("contrast", self.contrast, minimum=0.0)
        )
        object.__setattr__(
            self,
            "saturation",
            _require_float("saturation", self.saturation, minimum=0.0),
        )
        object.__setattr__(
            self,
            "hue",
            _require_float("hue", self.hue, minimum=0.0, maximum=0.5),
        )
        object.__setattr__(
            self,
            "probability",
            _require_float("probability", self.probability, minimum=0.0, maximum=1.0),
        )
        return self


@dataclass(frozen=True)
class PhotometricDistortionConfig(_SerializableConfig):
    """Frozen dense-vision photometric distortion configuration."""

    brightness: float = 32.0 / 255.0
    contrast: float = 0.5
    saturation: float = 0.5
    hue: float = 0.05
    probability: float = 0.5

    def validate(self) -> Self:
        object.__setattr__(
            self,
            "brightness",
            _require_float("brightness", self.brightness, minimum=0.0),
        )
        object.__setattr__(
            self, "contrast", _require_float("contrast", self.contrast, minimum=0.0)
        )
        object.__setattr__(
            self,
            "saturation",
            _require_float("saturation", self.saturation, minimum=0.0),
        )
        object.__setattr__(
            self,
            "hue",
            _require_float("hue", self.hue, minimum=0.0, maximum=0.5),
        )
        object.__setattr__(
            self,
            "probability",
            _require_float("probability", self.probability, minimum=0.0, maximum=1.0),
        )
        return self


@dataclass(frozen=True)
class EvalViewConfig(_SerializableConfig):
    """Deterministic evaluation view policy inheriting target size from its parent spec."""

    mode: EvalViewMode = "center_crop"
    resize_size: int | None = None
    num_crops: int = 1
    include_flip: bool = False
    interpolation: InterpolationMode = "bilinear"

    def validate(self) -> Self:
        _require_literal("mode", self.mode, _VALID_EVAL_VIEW_MODES)
        if self.resize_size is not None:
            object.__setattr__(
                self,
                "resize_size",
                _require_int("resize_size", self.resize_size, minimum=1),
            )
        object.__setattr__(
            self, "num_crops", _require_int("num_crops", self.num_crops, minimum=1)
        )
        _require_bool("include_flip", self.include_flip)
        _require_literal("interpolation", self.interpolation, _VALID_INTERPOLATIONS)
        return self

    @property
    def effective_num_crops(self) -> int:
        return self.num_crops if self.mode == "multi_crop" else 1

    @property
    def num_views(self) -> int:
        return self.effective_num_crops * (2 if self.include_flip else 1)

    @property
    def is_multi_view(self) -> bool:
        return self.num_views > 1


def _validate_compile_args(
    mode: Literal["train", "eval"],
    start_cutpoint: str | None,
    mixing_scope: Literal["per_device", "global"],
    data_shards: int,
) -> None:
    if mode not in ("train", "eval"):
        raise ValueError(f"mode must be 'train' or 'eval'; got {mode!r}.")
    if start_cutpoint is not None and start_cutpoint not in _SUPPORTED_CUTPOINTS:
        raise ValueError(
            f"Unsupported start_cutpoint {start_cutpoint!r}; "
            f"expected one of {_SUPPORTED_CUTPOINTS}."
        )
    if mixing_scope not in ("per_device", "global"):
        raise ValueError(
            f"mixing_scope must be 'per_device' or 'global'; got {mixing_scope!r}."
        )
    _require_int("data_shards", data_shards, minimum=1)


def _coordinate_schema_fields(
    *, include_repetition_index: bool
) -> dict[str, ArraySpec]:
    fields: dict[str, ArraySpec] = {
        "padding_mask": ArraySpec((None,), "bool"),
        "global_record_index": ArraySpec((None,), "int64"),
        "epoch": ArraySpec((), "int32"),
        "view": ArraySpec((), "int32"),
        "batch_index": ArraySpec((), "int64"),
    }
    if include_repetition_index:
        fields["repetition_index"] = ArraySpec((None,), "int32")
    return fields


@dataclass(frozen=True)
class _NormalizeClassificationLabel:
    """Picklable deterministic HostTransform normalizing label dtypes to host_schema."""

    label_mode: LabelMode = "single_label"
    label_key: str = "label"

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        if self.label_key not in sample:
            return sample
        raw = sample[self.label_key]
        if self.label_mode in ("multi_label", "event_frames"):
            normalized: Any = np.asarray(raw, dtype=np.float32)
        elif isinstance(raw, (int, np.integer)) and not isinstance(
            raw, (bool, np.bool_)
        ):
            normalized = np.int64(int(raw))
        else:
            arr = np.asarray(raw)
            if arr.ndim == 0 and np.issubdtype(arr.dtype, np.integer):
                normalized = np.int64(int(arr.item()))
            elif np.issubdtype(arr.dtype, np.floating):
                normalized = arr.astype(np.float32, copy=False)
            else:
                normalized = arr
        return sample | {self.label_key: normalized}


@dataclass(frozen=True)
class _DropKeysTransform:
    """Picklable deterministic HostTransform dropping specified keys when present."""

    keys: tuple[str, ...] = ("label",)

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        if not any(key in sample for key in self.keys):
            return sample
        drop = set(self.keys)
        return {k: v for k, v in sample.items() if k not in drop}


@dataclass(frozen=True)
class VisionClassificationSpec(PipelineSpec):
    """Declarative v2.0 vision classification pipeline specification."""

    image_size: int = 224
    train_image_size: int | None = None
    val_resize_size: int | Literal["auto"] | None = "auto"
    crop_type: CropType = "random_resized"
    crop_scale: tuple[float, float] = (0.08, 1.0)
    crop_ratio: tuple[float, float] = (0.75, 4.0 / 3.0)
    padding: int = 0
    pad_mode: PadMode = "CONSTANT"
    interpolation: InterpolationMode = "bicubic"
    augment_type: AugmentType = "rand_augment"
    ra_config: RandAugmentConfig | None = None
    ta_config: TrivialAugmentConfig | None = None
    color_jitter: ColorJitterConfig | None = None
    num_repeats: int = 1
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    mix_prob: float = 1.0
    switch_prob: float = 0.5
    label_smoothing: float = 0.0
    bce_target: bool = False
    label_mode: LabelMode = "single_label"
    num_classes: int | None = None
    one_hot_labels: bool = False
    keep_hard_label_in_metadata: bool = True
    random_erasing_prob: float = 0.0
    normalize_image: bool = True
    normalization_mode: NormalizationMode = "mean_std"
    normalization_params: (
        tuple[tuple[float, float, float], tuple[float, float, float]] | None
    ) = IMAGENET_NORM
    permute_image: bool = True
    eval_view_config: EvalViewConfig | None = None
    augment_eval: bool = False

    def validate(self) -> Self:
        object.__setattr__(
            self, "image_size", _require_int("image_size", self.image_size, minimum=1)
        )
        if self.train_image_size is not None:
            object.__setattr__(
                self,
                "train_image_size",
                _require_int("train_image_size", self.train_image_size, minimum=1),
            )
        if self.val_resize_size is not None and self.val_resize_size != "auto":
            object.__setattr__(
                self,
                "val_resize_size",
                _require_int("val_resize_size", self.val_resize_size, minimum=1),
            )

        _require_literal("crop_type", self.crop_type, _VALID_CROP_TYPES)
        object.__setattr__(
            self,
            "crop_scale",
            _coerce_float_pair(
                "crop_scale",
                self.crop_scale,
                minimum=0.0,
                maximum=1.0,
                strict_min=True,
            ),
        )
        object.__setattr__(
            self,
            "crop_ratio",
            _coerce_float_pair(
                "crop_ratio",
                self.crop_ratio,
                minimum=0.0,
                strict_min=True,
            ),
        )
        object.__setattr__(
            self, "padding", _require_int("padding", self.padding, minimum=0)
        )
        _require_literal("pad_mode", self.pad_mode, _VALID_PAD_MODES)
        _require_literal("interpolation", self.interpolation, _VALID_INTERPOLATIONS)
        _require_literal("augment_type", self.augment_type, _VALID_AUGMENT_TYPES)

        object.__setattr__(
            self,
            "ra_config",
            _coerce_nested_config("ra_config", RandAugmentConfig, self.ra_config),
        )
        object.__setattr__(
            self,
            "ta_config",
            _coerce_nested_config("ta_config", TrivialAugmentConfig, self.ta_config),
        )
        object.__setattr__(
            self,
            "color_jitter",
            _coerce_nested_config("color_jitter", ColorJitterConfig, self.color_jitter),
        )
        object.__setattr__(
            self,
            "eval_view_config",
            _coerce_nested_config(
                "eval_view_config", EvalViewConfig, self.eval_view_config
            ),
        )

        object.__setattr__(
            self,
            "num_repeats",
            _require_int("num_repeats", self.num_repeats, minimum=1),
        )
        object.__setattr__(
            self,
            "mixup_alpha",
            _require_float("mixup_alpha", self.mixup_alpha, minimum=0.0),
        )
        object.__setattr__(
            self,
            "cutmix_alpha",
            _require_float("cutmix_alpha", self.cutmix_alpha, minimum=0.0),
        )
        object.__setattr__(
            self,
            "mix_prob",
            _require_float("mix_prob", self.mix_prob, minimum=0.0, maximum=1.0),
        )
        object.__setattr__(
            self,
            "switch_prob",
            _require_float("switch_prob", self.switch_prob, minimum=0.0, maximum=1.0),
        )
        object.__setattr__(
            self,
            "label_smoothing",
            _require_float(
                "label_smoothing",
                self.label_smoothing,
                minimum=0.0,
                maximum=1.0,
                strict_max=True,
            ),
        )
        _require_bool("bce_target", self.bce_target)
        _require_literal("label_mode", self.label_mode, _VALID_LABEL_MODES)
        if self.num_classes is not None:
            object.__setattr__(
                self,
                "num_classes",
                _require_int("num_classes", self.num_classes, minimum=1),
            )
        _require_bool("one_hot_labels", self.one_hot_labels)
        _require_bool("keep_hard_label_in_metadata", self.keep_hard_label_in_metadata)
        object.__setattr__(
            self,
            "random_erasing_prob",
            _require_float(
                "random_erasing_prob",
                self.random_erasing_prob,
                minimum=0.0,
                maximum=1.0,
            ),
        )
        _require_bool("normalize_image", self.normalize_image)
        _require_literal(
            "normalization_mode", self.normalization_mode, _VALID_NORMALIZATION_MODES
        )
        if self.normalization_params is not None:
            object.__setattr__(
                self,
                "normalization_params",
                _coerce_norm_params(self.normalization_params),
            )
        elif self.normalize_image and self.normalization_mode == "mean_std":
            raise ValueError(
                "normalization_params must be provided when normalize_image=True "
                "and normalization_mode='mean_std'."
            )
        _require_bool("permute_image", self.permute_image)
        _require_bool("augment_eval", self.augment_eval)
        return self

    def resolved_val_resize_size(self) -> int | None:
        """Resolve effective validation short-side resize size."""
        if (
            self.eval_view_config is not None
            and self.eval_view_config.resize_size is not None
        ):
            return self.eval_view_config.resize_size
        if self.val_resize_size == "auto":
            return int(self.image_size / 0.875)
        return self.val_resize_size

    def backend_versions(self) -> dict[str, str]:
        return _collect_vision_backend_versions()

    def _build_eval_view_descriptors(
        self,
        *,
        eval_cfg: EvalViewConfig,
        resize_size: int | None,
    ) -> tuple[dict[str, Any], ...]:
        effective_crops = eval_cfg.effective_num_crops
        if eval_cfg.mode != "multi_crop" or effective_crops == 1:
            crop_names: tuple[str, ...] = ("center",)
        elif effective_crops == 5:
            crop_names = (
                "top_left",
                "top_right",
                "bottom_left",
                "bottom_right",
                "center",
            )
        else:
            crop_names = tuple(f"grid_{idx}" for idx in range(effective_crops))

        flips = (False, True) if eval_cfg.include_flip else (False,)
        descriptors: list[dict[str, Any]] = []
        view_idx = 0
        for flipped in flips:
            for crop_idx, crop_name in enumerate(crop_names):
                descriptors.append(
                    {
                        "view_index": view_idx,
                        "crop_index": crop_idx,
                        "crop_name": crop_name,
                        "flip": flipped,
                        "mode": eval_cfg.mode,
                        "image_size": self.image_size,
                        "resize_size": resize_size,
                        "interpolation": eval_cfg.interpolation,
                    }
                )
                view_idx += 1
        return tuple(descriptors)

    def _build_schemas(
        self,
        *,
        mode: Literal["train", "eval"],
        use_augment: bool,
        effective_size: int,
        effective_num_repeats: int,
        eval_cfg: EvalViewConfig | None,
    ) -> tuple[BatchSchema, BatchSchema]:
        del mode
        include_rep = effective_num_repeats > 1
        has_eval_views = not use_augment and eval_cfg is not None
        num_views = (
            eval_cfg.num_views if (has_eval_views and eval_cfg is not None) else 1
        )
        multi_view = has_eval_views and num_views > 1

        if multi_view:
            host_image_spec = ArraySpec(
                (None, num_views, effective_size, effective_size, 3), "uint8"
            )
            device_image_shape = (
                (None, num_views, 3, effective_size, effective_size)
                if self.permute_image
                else (None, num_views, effective_size, effective_size, 3)
            )
        else:
            host_image_spec = ArraySpec(
                (None, effective_size, effective_size, 3), "uint8"
            )
            device_image_shape = (
                (None, 3, effective_size, effective_size)
                if self.permute_image
                else (None, effective_size, effective_size, 3)
            )
        device_image_spec = ArraySpec(device_image_shape, "float32")

        mixing_active = use_augment and (
            self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0
        )
        if self.label_mode == "multi_label":
            host_label_spec = ArraySpec((None, self.num_classes), "float32")
            device_label_spec = ArraySpec((None, self.num_classes), "float32")
        elif self.label_mode == "event_frames":
            host_label_spec = ArraySpec((None, None, self.num_classes), "float32")
            device_label_spec = ArraySpec((None, None, self.num_classes), "float32")
        else:
            host_label_spec = ArraySpec((None,), "int64")
            dense_device_label = (
                mixing_active
                or self.one_hot_labels
                or (use_augment and (self.label_smoothing > 0.0 or self.bce_target))
            )
            if dense_device_label:
                device_label_spec = ArraySpec((None, self.num_classes), "float32")
            else:
                device_label_spec = ArraySpec((None,), "int64")

        coord_fields = _coordinate_schema_fields(include_repetition_index=include_rep)
        host_fields: dict[str, ArraySpec | BatchSchema] = {
            "image": host_image_spec,
            "label": host_label_spec,
            **coord_fields,
        }
        device_fields: dict[str, ArraySpec | BatchSchema] = {
            "image": device_image_spec,
            "label": device_label_spec,
            **coord_fields,
        }
        if has_eval_views:
            view_meta_schema = BatchSchema(
                {
                    "crop_box": ArraySpec((None, num_views, 4), "int32"),
                    "scale": ArraySpec((None, num_views), "float32"),
                    "flip": ArraySpec((None, num_views), "bool"),
                    "view_index": ArraySpec((None, num_views), "int32"),
                }
            )
            host_fields["view_metadata"] = view_meta_schema
            device_fields["view_metadata"] = view_meta_schema

        return BatchSchema(host_fields), BatchSchema(device_fields)

    def compile(
        self,
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        """Compile classification spec into a host/device ``PipelinePlan``."""
        _validate_compile_args(mode, start_cutpoint, mixing_scope, data_shards)

        use_augment = mode == "train" or self.augment_eval
        effective_num_repeats = self.num_repeats if use_augment else 1
        effective_size = (
            self.train_image_size
            if (mode == "train" and self.train_image_size is not None)
            else self.image_size
        )

        mixing_active = use_augment and (
            self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0
        )
        needs_num_classes = self.label_mode == "single_label" and (
            mixing_active
            or self.one_hot_labels
            or (use_augment and (self.label_smoothing > 0.0 or self.bce_target))
        )
        if needs_num_classes and self.num_classes is None:
            raise ValueError(
                "num_classes must be set when Mixup/CutMix, one_hot_labels, "
                "label_smoothing, or bce_target is active for single_label mode."
            )

        eval_cfg = None if use_augment else self.eval_view_config
        resolved_val_resize = self.resolved_val_resize_size()
        view_descriptors: tuple[dict[str, Any], ...] = (
            self._build_eval_view_descriptors(
                eval_cfg=eval_cfg,
                resize_size=resolved_val_resize,
            )
            if eval_cfg is not None
            else ()
        )

        host_stage = self._build_host_stage(
            use_augment=use_augment,
            effective_size=effective_size,
            eval_cfg=eval_cfg,
            start_cutpoint=start_cutpoint,
        )

        from justdata.vision.device.pipelines import build_classification_device_stage

        device_stage = build_classification_device_stage(
            self,
            mode=mode,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )

        host_schema, device_schema = self._build_schemas(
            mode=mode,
            use_augment=use_augment,
            effective_size=effective_size,
            effective_num_repeats=effective_num_repeats,
            eval_cfg=eval_cfg,
        )
        layout = "bchw" if self.permute_image else "bhwc"

        return PipelinePlan(
            host=host_stage,
            device=device_stage,
            host_schema=host_schema,
            device_schema=device_schema,
            num_repeats=effective_num_repeats,
            supported_cutpoints=_SUPPORTED_CUTPOINTS,
            view_descriptors=view_descriptors,
            layout=layout,
        )

    def _build_host_stage(
        self,
        *,
        use_augment: bool,
        effective_size: int,
        eval_cfg: EvalViewConfig | None,
        start_cutpoint: str | None,
    ) -> HostStage:
        if start_cutpoint == "host_ready":
            return HostStage(preprocess=(), augment=())

        from justdata.vision.host.auto_augment import RandAugment, TrivialAugment
        from justdata.vision.host.crops import (
            ClassificationCropTransform,
            EvalCropTransform,
            EvalViewTransform,
        )
        from justdata.vision.host.decode import DecodeVisionImage

        preprocess_ops: list[HostTransform] = []
        augment_ops: list[HostTransform] = []

        if start_cutpoint is None:
            preprocess_ops.append(DecodeVisionImage())
            preprocess_ops.append(
                _NormalizeClassificationLabel(label_mode=self.label_mode)
            )

        if not use_augment:
            if start_cutpoint is None:
                if eval_cfg is not None:
                    preprocess_ops.append(
                        EvalViewTransform.from_config(
                            eval_cfg,
                            image_size=self.image_size,
                            val_resize_size=self.val_resize_size,
                            emit_view_metadata=True,
                        )
                    )
                else:
                    preprocess_ops.append(
                        EvalCropTransform(
                            image_size=self.image_size,
                            val_resize_size=self.val_resize_size,
                            interpolation=self.interpolation,
                        )
                    )
            return HostStage(
                preprocess=tuple(preprocess_ops),
                augment=(),
            )

        crop_op = ClassificationCropTransform(
            image_size=effective_size,
            crop_type=self.crop_type,
            crop_scale=self.crop_scale,
            crop_ratio=self.crop_ratio,
            padding=self.padding,
            pad_mode=self.pad_mode,
            interpolation=self.interpolation,
        )
        if crop_op.is_stochastic:
            augment_ops.append(crop_op)
        elif start_cutpoint is None:
            preprocess_ops.append(crop_op)

        if self.augment_type == "rand_augment":
            ra = self.ra_config if self.ra_config is not None else RandAugmentConfig()
            augment_ops.append(
                RandAugment(
                    num_layers=ra.num_layers,
                    magnitude=ra.magnitude,
                    magnitude_std=ra.magnitude_std,
                    prob_to_apply=ra.prob_to_apply,
                    cutout_const=ra.cutout_const,
                    translate_const=ra.translate_const,
                    rotate_max=ra.rotate_max,
                    shear_max=ra.shear_max,
                    enhance_max=ra.enhance_max,
                    posterize_max_bits=ra.posterize_max_bits,
                    exclude_ops=ra.exclude_ops,
                )
            )
        elif self.augment_type in ("trivial_augment", "trivial_augment_wide"):
            wide = self.augment_type == "trivial_augment_wide"
            ta = (
                self.ta_config
                if self.ta_config is not None
                else TrivialAugmentConfig(wide=wide)
            )
            augment_ops.append(
                TrivialAugment(
                    wide=wide if self.ta_config is None else ta.wide,
                    cutout_const=ta.cutout_const,
                    translate_const=ta.translate_const,
                    exclude_ops=ta.exclude_ops,
                )
            )

        return HostStage(
            preprocess=tuple(preprocess_ops),
            augment=tuple(augment_ops),
        )


@dataclass(frozen=True)
class VisionDINOv2Spec(PipelineSpec):
    """Declarative v2.0 DINOv2 asymmetric multi-crop SSL pipeline specification."""

    global_crop_size: int = 224
    local_crop_size: int = 96
    n_global_crops: int = 2
    n_local_crops: int = 8
    global_crop_scale: tuple[float, float] = (0.32, 1.0)
    local_crop_scale: tuple[float, float] = (0.05, 0.32)
    interpolation: InterpolationMode = "bicubic"
    color_jitter: ColorJitterConfig = ColorJitterConfig(0.4, 0.4, 0.2, 0.1, 0.8)
    grayscale_prob: float = 0.2
    global_blur_probs: tuple[float, ...] = (1.0, 0.1)
    local_blur_prob: float = 0.5
    global_solarize_probs: tuple[float, ...] = (0.0, 0.2)
    local_solarize_prob: float = 0.0
    blur_sigma_range: tuple[float, float] = (0.1, 2.0)
    normalize_image: bool = True
    normalization_params: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = IMAGENET_NORM
    permute_image: bool = True

    def validate(self) -> Self:
        object.__setattr__(
            self,
            "global_crop_size",
            _require_int("global_crop_size", self.global_crop_size, minimum=1),
        )
        object.__setattr__(
            self,
            "local_crop_size",
            _require_int("local_crop_size", self.local_crop_size, minimum=1),
        )
        object.__setattr__(
            self,
            "n_global_crops",
            _require_int("n_global_crops", self.n_global_crops, minimum=1),
        )
        object.__setattr__(
            self,
            "n_local_crops",
            _require_int("n_local_crops", self.n_local_crops, minimum=0),
        )
        object.__setattr__(
            self,
            "global_crop_scale",
            _coerce_float_pair(
                "global_crop_scale",
                self.global_crop_scale,
                minimum=0.0,
                maximum=1.0,
                strict_min=True,
            ),
        )
        object.__setattr__(
            self,
            "local_crop_scale",
            _coerce_float_pair(
                "local_crop_scale",
                self.local_crop_scale,
                minimum=0.0,
                maximum=1.0,
                strict_min=True,
            ),
        )
        _require_literal("interpolation", self.interpolation, _VALID_INTERPOLATIONS)
        cj = _coerce_nested_config(
            "color_jitter", ColorJitterConfig, self.color_jitter, allow_none=False
        )
        assert cj is not None
        object.__setattr__(self, "color_jitter", cj)
        object.__setattr__(
            self,
            "grayscale_prob",
            _require_float(
                "grayscale_prob", self.grayscale_prob, minimum=0.0, maximum=1.0
            ),
        )
        blur_probs = _coerce_float_tuple(
            "global_blur_probs", self.global_blur_probs, minimum=0.0, maximum=1.0
        )
        if len(blur_probs) != self.n_global_crops:
            raise ValueError(
                f"global_blur_probs length ({len(blur_probs)}) must match "
                f"n_global_crops ({self.n_global_crops})."
            )
        object.__setattr__(self, "global_blur_probs", blur_probs)
        object.__setattr__(
            self,
            "local_blur_prob",
            _require_float(
                "local_blur_prob", self.local_blur_prob, minimum=0.0, maximum=1.0
            ),
        )
        solarize_probs = _coerce_float_tuple(
            "global_solarize_probs",
            self.global_solarize_probs,
            minimum=0.0,
            maximum=1.0,
        )
        if len(solarize_probs) != self.n_global_crops:
            raise ValueError(
                f"global_solarize_probs length ({len(solarize_probs)}) must match "
                f"n_global_crops ({self.n_global_crops})."
            )
        object.__setattr__(self, "global_solarize_probs", solarize_probs)
        object.__setattr__(
            self,
            "local_solarize_prob",
            _require_float(
                "local_solarize_prob",
                self.local_solarize_prob,
                minimum=0.0,
                maximum=1.0,
            ),
        )
        object.__setattr__(
            self,
            "blur_sigma_range",
            _coerce_float_pair(
                "blur_sigma_range",
                self.blur_sigma_range,
                minimum=0.0,
                strict_min=True,
            ),
        )
        _require_bool("normalize_image", self.normalize_image)
        object.__setattr__(
            self,
            "normalization_params",
            _coerce_norm_params(self.normalization_params),
        )
        _require_bool("permute_image", self.permute_image)
        return self

    def backend_versions(self) -> dict[str, str]:
        return _collect_vision_backend_versions()

    def _build_schemas(
        self,
        *,
        mode: Literal["train", "eval"],
    ) -> tuple[BatchSchema, BatchSchema]:
        coord_fields = _coordinate_schema_fields(include_repetition_index=False)
        if mode == "eval":
            size = self.global_crop_size
            host_fields: dict[str, ArraySpec | BatchSchema] = {
                "image": ArraySpec((None, size, size, 3), "uint8"),
                **coord_fields,
            }
            device_fields: dict[str, ArraySpec | BatchSchema] = {
                "image": ArraySpec(
                    (None, 3, size, size)
                    if self.permute_image
                    else (None, size, size, 3),
                    "float32",
                ),
                **coord_fields,
            }
            return BatchSchema(host_fields), BatchSchema(device_fields)

        gs = self.global_crop_size
        ls = self.local_crop_size
        host_fields = {
            "global_crops": ArraySpec((None, self.n_global_crops, gs, gs, 3), "uint8"),
            **coord_fields,
        }
        device_fields = {
            "global_crops": ArraySpec(
                (None, self.n_global_crops, 3, gs, gs)
                if self.permute_image
                else (None, self.n_global_crops, gs, gs, 3),
                "float32",
            ),
            **coord_fields,
        }
        if self.n_local_crops > 0:
            host_fields["local_crops"] = ArraySpec(
                (None, self.n_local_crops, ls, ls, 3), "uint8"
            )
            device_fields["local_crops"] = ArraySpec(
                (None, self.n_local_crops, 3, ls, ls)
                if self.permute_image
                else (None, self.n_local_crops, ls, ls, 3),
                "float32",
            )
        return BatchSchema(host_fields), BatchSchema(device_fields)

    def compile(
        self,
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        """Compile DINOv2 SSL spec into a host/device ``PipelinePlan``."""
        _validate_compile_args(mode, start_cutpoint, mixing_scope, data_shards)

        host_stage = self._build_host_stage(mode=mode, start_cutpoint=start_cutpoint)

        from justdata.vision.device.pipelines import build_dinov2_device_stage

        device_stage = build_dinov2_device_stage(self, mode=mode)
        host_schema, device_schema = self._build_schemas(mode=mode)
        layout = "bchw" if self.permute_image else "bhwc"

        return PipelinePlan(
            host=host_stage,
            device=device_stage,
            host_schema=host_schema,
            device_schema=device_schema,
            num_repeats=1,
            supported_cutpoints=_SUPPORTED_CUTPOINTS,
            view_descriptors=(),
            layout=layout,
        )

    def _build_host_stage(
        self,
        *,
        mode: Literal["train", "eval"],
        start_cutpoint: str | None,
    ) -> HostStage:
        if start_cutpoint == "host_ready":
            return HostStage(preprocess=(), augment=())

        from justdata.vision.host.crops import (
            DINOv2MultiCropTransform,
            EvalCropTransform,
        )
        from justdata.vision.host.decode import DecodeVisionImage

        preprocess_ops: list[HostTransform] = []
        if start_cutpoint is None:
            preprocess_ops.append(DecodeVisionImage())
            preprocess_ops.append(_DropKeysTransform(("label",)))

        if mode == "eval":
            if start_cutpoint is None:
                preprocess_ops.append(
                    EvalCropTransform(
                        image_size=self.global_crop_size,
                        val_resize_size="auto",
                        interpolation=self.interpolation,
                    )
                )
            return HostStage(preprocess=tuple(preprocess_ops), augment=())

        augment_ops: tuple[HostTransform, ...] = (
            DINOv2MultiCropTransform(
                global_crop_size=self.global_crop_size,
                local_crop_size=self.local_crop_size,
                n_global_crops=self.n_global_crops,
                n_local_crops=self.n_local_crops,
                global_crop_scale=self.global_crop_scale,
                local_crop_scale=self.local_crop_scale,
                interpolation=self.interpolation,
            ),
        )
        return HostStage(preprocess=tuple(preprocess_ops), augment=augment_ops)


__all__ = [
    "AugmentType",
    "ColorJitterConfig",
    "CropType",
    "EvalViewConfig",
    "EvalViewMode",
    "IMAGENET_MEAN",
    "IMAGENET_NORM",
    "IMAGENET_STD",
    "InterpolationMode",
    "LabelMode",
    "NormalizationMode",
    "PadMode",
    "PhotometricDistortionConfig",
    "RandAugmentConfig",
    "TrivialAugmentConfig",
    "VisionClassificationSpec",
    "VisionDINOv2Spec",
]
