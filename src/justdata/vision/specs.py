"""JAX-free vision classification, DINOv2 SSL, semantic segmentation, and panoptic specs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version as package_version
import math
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar, get_args

import numpy as np

from justdata.core.protocols import (
    HOST_CUTPOINTS,
    ArraySpec,
    BatchSchema,
    HostTransform,
    LabelMixMode as LabelMode,
    MixingScope,
    PipelineMode,
)
from justdata.core.specs import (
    HostStage,
    PipelinePlan,
    PipelineSpec,
    SelectInputKeys,
    _SerializableConfig,
    coordinate_schema_fields,
)
from justdata.vision.host.geometry import (
    _VALID_INTERPOLATIONS,
    _VALID_PAD_MODES,
    CropType,
    DenseGeometryConfig,
    InterpolationMode,
    PadMode,
    PanopticGeometryConfig,
)
from justdata.vision.host.panoptic_targets import OverflowPolicy
from justdata.vision.host.semantic_targets import _MAX_INT16_TARGETS

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGENET_NORM: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    IMAGENET_MEAN,
    IMAGENET_STD,
)

AugmentType = Literal[
    "none",
    "rand_augment",
    "trivial_augment",
    "trivial_augment_wide",
    "color_jitter",
]
NormalizationMode = Literal["mean_std", "per_image"]
EvalViewMode = Literal["center_crop", "resize_crop", "multi_crop"]

_VALID_OVERFLOW_POLICIES: frozenset[str] = frozenset(get_args(OverflowPolicy))

_VALID_CROP_TYPES: frozenset[str] = frozenset(get_args(CropType))
_VALID_AUGMENT_TYPES: frozenset[str] = frozenset(get_args(AugmentType))
_VALID_LABEL_MODES: frozenset[str] = frozenset(get_args(LabelMode))
_VALID_NORMALIZATION_MODES: frozenset[str] = frozenset(get_args(NormalizationMode))
_VALID_EVAL_VIEW_MODES: frozenset[str] = frozenset(get_args(EvalViewMode))
_SUPPORTED_CUTPOINTS: tuple[str, ...] = HOST_CUTPOINTS

# Top-level source keys each full (uncached) plan consumes; SelectInputKeys strips the
# rest at HostStage.preprocess[0]. Sorted, as SelectInputKeys requires.
_IMAGE_INPUT_GROUP: tuple[str, ...] = ("image", "path")
_CLASSIFICATION_INPUT_KEYS: tuple[str, ...] = ("image", "label", "metadata", "path")
_IMAGE_ONLY_INPUT_KEYS: tuple[str, ...] = ("image", "metadata", "path")
_SEGMENTATION_INPUT_KEYS: tuple[str, ...] = (
    "annotation_valid_mask",
    "image",
    "mask",
    "metadata",
    "path",
)
_PANOPTIC_INPUT_KEYS: tuple[str, ...] = (
    "annotation_valid_mask",
    "image",
    "metadata",
    "panoptic_mask",
    "path",
    "segments",
)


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


class _PhotometricConfigMixin(_SerializableConfig):
    """Zero-field mixin sharing 5-field photometric config validation."""

    if TYPE_CHECKING:

        @property
        def brightness(self) -> float: ...
        @property
        def contrast(self) -> float: ...
        @property
        def saturation(self) -> float: ...
        @property
        def hue(self) -> float: ...
        @property
        def probability(self) -> float: ...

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
class ColorJitterConfig(_PhotometricConfigMixin):
    """Frozen HSV/RGB color jitter configuration (executed in DeviceStage)."""

    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    hue: float = 0.0
    probability: float = 1.0


@dataclass(frozen=True)
class PhotometricDistortionConfig(_PhotometricConfigMixin):
    """Frozen dense-vision photometric distortion configuration."""

    brightness: float = 32.0 / 255.0
    contrast: float = 0.5
    saturation: float = 0.5
    hue: float = 0.05
    probability: float = 0.5


@dataclass(frozen=True)
class IBOTMaskingConfig(_SerializableConfig):
    """Frozen DINOv2 / iBOT rectangular block masking configuration (executed in DeviceStage)."""

    patch_size: int = 14
    mask_probability: float = 0.5
    mask_ratio_min_max: tuple[float, float] = (0.1, 0.5)
    min_num_patches: int = 4
    max_num_patches: int | None = None
    min_aspect: float = 0.3
    max_aspect: float | None = None

    def validate(self) -> Self:
        object.__setattr__(
            self, "patch_size", _require_int("patch_size", self.patch_size, minimum=1)
        )
        object.__setattr__(
            self,
            "mask_probability",
            _require_float(
                "mask_probability", self.mask_probability, minimum=0.0, maximum=1.0
            ),
        )
        object.__setattr__(
            self,
            "mask_ratio_min_max",
            _coerce_float_pair(
                "mask_ratio_min_max",
                self.mask_ratio_min_max,
                minimum=0.0,
                maximum=1.0,
            ),
        )
        min_patches = _require_int("min_num_patches", self.min_num_patches, minimum=1)
        object.__setattr__(self, "min_num_patches", min_patches)
        if self.max_num_patches is not None:
            object.__setattr__(
                self,
                "max_num_patches",
                _require_int(
                    "max_num_patches", self.max_num_patches, minimum=min_patches
                ),
            )
        min_asp = _require_float(
            "min_aspect", self.min_aspect, minimum=0.0, strict_min=True
        )
        object.__setattr__(self, "min_aspect", min_asp)
        if self.max_aspect is None:
            if min_asp > 1.0:
                raise ValueError(
                    "min_aspect must be <= 1.0 when max_aspect is None "
                    f"(implied max_aspect = 1 / min_aspect); got {min_asp!r}."
                )
        else:
            object.__setattr__(
                self,
                "max_aspect",
                _require_float("max_aspect", self.max_aspect, minimum=min_asp),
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


def _validate_classification_color_jitter(augment_type: str, color_jitter: Any) -> None:
    if color_jitter is not None and augment_type != "color_jitter":
        raise ValueError(
            "color_jitter is applied only when augment_type='color_jitter'; got "
            f"augment_type={augment_type!r}. Set color_jitter=None or "
            "augment_type='color_jitter'."
        )


def _validate_trivial_augment_consistency(
    augment_type: str,
    ta_config: TrivialAugmentConfig | None,
) -> None:
    if ta_config is None:
        return
    if augment_type == "trivial_augment" and ta_config.wide:
        raise ValueError(
            "augment_type='trivial_augment' conflicts with ta_config.wide=True; "
            "pass TrivialAugmentConfig(wide=False) or use "
            "augment_type='trivial_augment_wide'."
        )
    if augment_type == "trivial_augment_wide" and not ta_config.wide:
        raise ValueError(
            "augment_type='trivial_augment_wide' conflicts with ta_config.wide=False; "
            "pass TrivialAugmentConfig(wide=True) or use "
            "augment_type='trivial_augment'."
        )


def _validate_compile_args(
    mode: PipelineMode,
    start_cutpoint: str | None,
    mixing_scope: MixingScope,
    data_shards: int,
) -> None:
    if mode not in get_args(PipelineMode):
        raise ValueError(f"mode must be 'train' or 'eval'; got {mode!r}.")
    if start_cutpoint is not None and start_cutpoint not in _SUPPORTED_CUTPOINTS:
        raise ValueError(
            f"Unsupported start_cutpoint {start_cutpoint!r}; "
            f"expected one of {_SUPPORTED_CUTPOINTS}."
        )
    if mixing_scope not in get_args(MixingScope):
        raise ValueError(
            f"mixing_scope must be 'per_device' or 'global'; got {mixing_scope!r}."
        )
    _require_int("data_shards", data_shards, minimum=1)


def resolve_eval_resize_size(
    image_size: int,
    val_resize_size: int | Literal["auto"] | None,
) -> int | None:
    """Resolve ``val_resize_size='auto'`` to ``int(image_size / 0.875)``."""
    if (
        isinstance(image_size, bool)
        or not isinstance(image_size, int)
        or image_size <= 0
    ):
        raise ValueError(f"image_size must be a positive integer; got {image_size!r}.")
    if val_resize_size is None:
        return None
    if val_resize_size == "auto":
        return int(image_size / 0.875)
    if (
        isinstance(val_resize_size, bool)
        or not isinstance(val_resize_size, int)
        or val_resize_size <= 0
    ):
        raise ValueError(
            f"val_resize_size must be a positive int, 'auto', or None; got {val_resize_size!r}."
        )
    return val_resize_size


def _resolve_eval_view_resize_size(
    image_size: int,
    resize_size: int | Literal["auto"] | None,
    mode: EvalViewMode,
) -> int | None:
    resolved = resolve_eval_resize_size(image_size, resize_size)
    if resolved is None and mode == "resize_crop":
        return int(image_size / 0.875)
    return resolved


def _build_auto_augment_op(
    augment_type: AugmentType,
    ra_config: RandAugmentConfig | None,
    ta_config: TrivialAugmentConfig | None,
    *,
    apply_to_mask: bool = False,
    mask_fill_value: int | None = None,
) -> HostTransform | None:
    from justdata.vision.host.auto_augment import RandAugment, TrivialAugment

    if augment_type == "rand_augment":
        ra = ra_config if ra_config is not None else RandAugmentConfig()
        return RandAugment(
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
            apply_to_mask=apply_to_mask,
            mask_fill_value=mask_fill_value,
        )
    if augment_type in ("trivial_augment", "trivial_augment_wide"):
        wide = augment_type == "trivial_augment_wide"
        ta = ta_config if ta_config is not None else TrivialAugmentConfig(wide=wide)
        return TrivialAugment(
            wide=wide,
            cutout_const=ta.cutout_const,
            translate_const=ta.translate_const,
            exclude_ops=ta.exclude_ops,
            apply_to_mask=apply_to_mask,
            mask_fill_value=mask_fill_value,
        )
    return None


def _select_input_keys(
    host: HostStage,
    *,
    start_cutpoint: str | None,
    accepted_keys: tuple[str, ...],
    required_input_keys: tuple[tuple[str, ...], ...],
) -> HostStage:
    """Prepend ``SelectInputKeys`` on full plans; cache-hit tail plans read stored keys."""
    if start_cutpoint is not None:
        return host
    return replace(
        host,
        preprocess=(SelectInputKeys(accepted_keys), *host.preprocess),
        required_input_keys=required_input_keys,
    )


def _build_recorded_dense_host_stage(
    *,
    mode: PipelineMode,
    start_cutpoint: str | None,
    decode_op: HostTransform,
    validate_op: HostTransform,
    geometry_op: HostTransform,
    targets_op: HostTransform | None,
) -> HostStage:
    preprocess_ops: list[HostTransform] = []
    if start_cutpoint is None:
        preprocess_ops.extend((decode_op, validate_op))

    trailing: tuple[HostTransform, ...] = (
        (geometry_op, targets_op) if targets_op is not None else (geometry_op,)
    )
    if mode == "eval":
        if start_cutpoint is None:
            preprocess_ops.extend(trailing)
        return HostStage(preprocess=tuple(preprocess_ops), augment=())
    return HostStage(preprocess=tuple(preprocess_ops), augment=trailing)


class _VisionSpecMixin(PipelineSpec):
    """Zero-field mixin sharing layout, schema, backend version, and plan helpers."""

    if TYPE_CHECKING:

        @property
        def normalize_image(self) -> bool: ...
        @property
        def normalization_params(self) -> Any: ...
        @property
        def permute_image(self) -> bool: ...

    def backend_versions(self) -> dict[str, str]:
        return _collect_vision_backend_versions()

    def _image_layout(self) -> str:
        return "bchw" if self.permute_image else "bhwc"

    def _rgb_image_specs(
        self,
        height: int,
        width: int,
        *,
        leading: tuple[int | None, ...] = (None,),
    ) -> tuple[ArraySpec, ArraySpec]:
        host = ArraySpec((*leading, height, width, 3), "uint8")
        device = ArraySpec(
            (*leading, 3, height, width)
            if self.permute_image
            else (*leading, height, width, 3),
            "float32",
        )
        return host, device

    def _validate_normalization(
        self,
        *,
        allow_none_params: bool = False,
        normalization_mode: NormalizationMode = "mean_std",
    ) -> None:
        _require_bool("normalize_image", self.normalize_image)
        if allow_none_params:
            _require_literal(
                "normalization_mode", normalization_mode, _VALID_NORMALIZATION_MODES
            )
            if self.normalization_params is not None:
                object.__setattr__(
                    self,
                    "normalization_params",
                    _coerce_norm_params(self.normalization_params),
                )
            elif self.normalize_image and normalization_mode == "mean_std":
                raise ValueError(
                    "normalization_params must be provided when normalize_image=True "
                    "and normalization_mode='mean_std'."
                )
        else:
            object.__setattr__(
                self,
                "normalization_params",
                _coerce_norm_params(self.normalization_params),
            )
        _require_bool("permute_image", self.permute_image)

    def _build_plan(
        self,
        *,
        host: HostStage,
        device: Any,
        host_schema: BatchSchema,
        device_schema: BatchSchema,
        num_repeats: int = 1,
        view_descriptors: tuple[Mapping[str, Any], ...] = (),
    ) -> PipelinePlan:
        return PipelinePlan(
            host=host,
            device=device,
            host_schema=host_schema,
            device_schema=device_schema,
            num_repeats=num_repeats,
            supported_cutpoints=_SUPPORTED_CUTPOINTS,
            view_descriptors=view_descriptors,
            layout=self._image_layout(),
        )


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
class VisionClassificationSpec(_VisionSpecMixin):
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
    labeled: bool = True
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
        _validate_trivial_augment_consistency(self.augment_type, self.ta_config)
        object.__setattr__(
            self,
            "color_jitter",
            _coerce_nested_config("color_jitter", ColorJitterConfig, self.color_jitter),
        )
        _validate_classification_color_jitter(self.augment_type, self.color_jitter)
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
        _require_bool("labeled", self.labeled)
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
        self._validate_normalization(
            allow_none_params=True,
            normalization_mode=self.normalization_mode,
        )
        _require_bool("augment_eval", self.augment_eval)
        return self

    def resolved_val_resize_size(self) -> int | None:
        """Resolve effective validation short-side resize size."""
        if (
            self.eval_view_config is not None
            and self.eval_view_config.resize_size is not None
        ):
            return self.eval_view_config.resize_size
        if self.eval_view_config is not None:
            return _resolve_eval_view_resize_size(
                self.image_size,
                self.val_resize_size,
                self.eval_view_config.mode,
            )
        return resolve_eval_resize_size(self.image_size, self.val_resize_size)

    def _build_eval_view_descriptors(
        self,
        *,
        eval_cfg: EvalViewConfig,
        resize_size: int | None,
    ) -> tuple[dict[str, Any], ...]:
        from justdata.vision.host.crops import eval_view_descriptors

        return eval_view_descriptors(
            self.image_size,
            mode=eval_cfg.mode,
            resize_size=resize_size,
            num_crops=eval_cfg.num_crops,
            include_flip=eval_cfg.include_flip,
            interpolation=eval_cfg.interpolation,
        )

    def _label_specs(self, use_augment: bool) -> tuple[ArraySpec, ArraySpec]:
        """Return the host and device ``label`` leaves for ``label_mode``."""
        if self.label_mode == "multi_label":
            spec = ArraySpec((None, self.num_classes), "float32")
            return spec, spec
        if self.label_mode == "event_frames":
            spec = ArraySpec((None, None, self.num_classes), "float32")
            return spec, spec
        mixing_active = use_augment and (
            self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0
        )
        dense_device_label = (
            mixing_active
            or self.one_hot_labels
            or (use_augment and (self.label_smoothing > 0.0 or self.bce_target))
        )
        if dense_device_label:
            return ArraySpec((None,), "int64"), ArraySpec(
                (None, self.num_classes), "float32"
            )
        return ArraySpec((None,), "int64"), ArraySpec((None,), "int64")

    def _build_schemas(
        self,
        *,
        mode: PipelineMode,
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

        host_image_spec, device_image_spec = self._rgb_image_specs(
            effective_size,
            effective_size,
            leading=(None, num_views) if multi_view else (None,),
        )

        coord_fields = coordinate_schema_fields(include_repetition_index=include_rep)
        host_fields: dict[str, ArraySpec | BatchSchema] = {"image": host_image_spec}
        device_fields: dict[str, ArraySpec | BatchSchema] = {"image": device_image_spec}
        if self.labeled:
            host_fields["label"], device_fields["label"] = self._label_specs(
                use_augment
            )
        host_fields.update(coord_fields)
        device_fields.update(coord_fields)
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
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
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
        needs_num_classes = (
            self.labeled
            and self.label_mode == "single_label"
            and (
                mixing_active
                or self.one_hot_labels
                or (use_augment and (self.label_smoothing > 0.0 or self.bce_target))
            )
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

        host_stage = _select_input_keys(
            self._build_host_stage(
                use_augment=use_augment,
                effective_size=effective_size,
                eval_cfg=eval_cfg,
                start_cutpoint=start_cutpoint,
            ),
            start_cutpoint=start_cutpoint,
            accepted_keys=(
                _CLASSIFICATION_INPUT_KEYS if self.labeled else _IMAGE_ONLY_INPUT_KEYS
            ),
            required_input_keys=(
                (_IMAGE_INPUT_GROUP, ("label",))
                if self.labeled
                else (_IMAGE_INPUT_GROUP,)
            ),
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
        return self._build_plan(
            host=host_stage,
            device=device_stage,
            host_schema=host_schema,
            device_schema=device_schema,
            num_repeats=effective_num_repeats,
            view_descriptors=view_descriptors,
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
            if self.labeled:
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

        auto_aug_op = _build_auto_augment_op(
            self.augment_type,
            self.ra_config,
            self.ta_config,
        )
        if auto_aug_op is not None:
            augment_ops.append(auto_aug_op)

        return HostStage(
            preprocess=tuple(preprocess_ops),
            augment=tuple(augment_ops),
        )


@dataclass(frozen=True)
class VisionDINOv2Spec(_VisionSpecMixin):
    """Declarative v2.0 DINOv2 asymmetric multi-crop SSL pipeline specification."""

    global_crop_size: int = 224
    local_crop_size: int = 98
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
    ibot_masking: IBOTMaskingConfig | None = IBOTMaskingConfig()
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
        ibot = _coerce_nested_config(
            "ibot_masking", IBOTMaskingConfig, self.ibot_masking, allow_none=True
        )
        if ibot is not None:
            if self.global_crop_size % ibot.patch_size != 0:
                raise ValueError(
                    f"global_crop_size ({self.global_crop_size}) must be divisible by "
                    f"ibot_masking.patch_size ({ibot.patch_size})."
                )
            grid = self.global_crop_size // ibot.patch_size
            if grid < 2:
                raise ValueError(
                    "global_crop_size // ibot_masking.patch_size must be >= 2; "
                    f"got {grid} ({self.global_crop_size} // {ibot.patch_size})."
                )
            max_block_area = (grid - 1) * (grid - 1)
            if ibot.min_num_patches > max_block_area:
                raise ValueError(
                    f"ibot_masking.min_num_patches ({ibot.min_num_patches}) exceeds "
                    f"largest strict sub-block ({grid - 1}x{grid - 1} = {max_block_area}) "
                    f"on a {grid}x{grid} patch grid."
                )
            if ibot.max_num_patches is not None and ibot.max_num_patches > grid * grid:
                raise ValueError(
                    f"ibot_masking.max_num_patches ({ibot.max_num_patches}) exceeds "
                    f"total patches ({grid * grid}) on a {grid}x{grid} patch grid."
                )
        object.__setattr__(self, "ibot_masking", ibot)
        self._validate_normalization()
        return self

    def _build_schemas(
        self,
        *,
        mode: PipelineMode,
    ) -> tuple[BatchSchema, BatchSchema]:
        coord_fields = coordinate_schema_fields(include_repetition_index=False)
        if mode == "eval":
            host_img, dev_img = self._rgb_image_specs(
                self.global_crop_size, self.global_crop_size
            )
            return (
                BatchSchema({"image": host_img, **coord_fields}),
                BatchSchema({"image": dev_img, **coord_fields}),
            )

        host_global, dev_global = self._rgb_image_specs(
            self.global_crop_size,
            self.global_crop_size,
            leading=(None, self.n_global_crops),
        )
        host_fields: dict[str, ArraySpec | BatchSchema] = {
            "global_crops": host_global,
            **coord_fields,
        }
        device_fields: dict[str, ArraySpec | BatchSchema] = {
            "global_crops": dev_global,
            **coord_fields,
        }
        if self.n_local_crops > 0:
            host_local, dev_local = self._rgb_image_specs(
                self.local_crop_size,
                self.local_crop_size,
                leading=(None, self.n_local_crops),
            )
            host_fields["local_crops"] = host_local
            device_fields["local_crops"] = dev_local
        if self.ibot_masking is not None:
            grid = self.global_crop_size // self.ibot_masking.patch_size
            mask_shape = (None, self.n_global_crops, grid, grid)
            device_fields["ibot_masks"] = ArraySpec(shape=mask_shape, dtype="bool")
            device_fields["ibot_mask_weights"] = ArraySpec(
                shape=mask_shape, dtype="float32"
            )
        return BatchSchema(host_fields), BatchSchema(device_fields)

    def compile(
        self,
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        """Compile DINOv2 SSL spec into a host/device ``PipelinePlan``."""
        _validate_compile_args(mode, start_cutpoint, mixing_scope, data_shards)

        host_stage = _select_input_keys(
            self._build_host_stage(mode=mode, start_cutpoint=start_cutpoint),
            start_cutpoint=start_cutpoint,
            accepted_keys=_IMAGE_ONLY_INPUT_KEYS,
            required_input_keys=(_IMAGE_INPUT_GROUP,),
        )

        from justdata.vision.device.pipelines import build_dinov2_device_stage

        device_stage = build_dinov2_device_stage(
            self,
            mode=mode,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )
        host_schema, device_schema = self._build_schemas(mode=mode)
        return self._build_plan(
            host=host_stage,
            device=device_stage,
            host_schema=host_schema,
            device_schema=device_schema,
        )

    def _build_host_stage(
        self,
        *,
        mode: PipelineMode,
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


def _coerce_canvas(
    name: str,
    value: Any,
    *,
    patch_size: int = 1,
) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(
            f"{name} must be a (height, width) pair of positive ints or None."
        )
    if len(value) != 2:
        raise ValueError(f"{name} must have length 2; got length {len(value)}.")
    h = _require_int(f"{name}[0]", value[0], minimum=1)
    w = _require_int(f"{name}[1]", value[1], minimum=1)
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(
            f"{name} {(h, w)} must be divisible by patch_size ({patch_size})."
        )
    return (h, w)


def _coerce_int_tuple(
    name: str,
    value: Any,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of integers.")
    parsed = tuple(
        _require_int(f"{name}[{idx}]", item, minimum=minimum, maximum=maximum)
        for idx, item in enumerate(value)
    )
    if not allow_empty and not parsed:
        raise ValueError(f"{name} must be non-empty.")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name} must contain unique integers.")
    return parsed


def _recorded_geometry_schema(
    *,
    is_panoptic: bool,
    num_semantic_classes: int = 0,
) -> BatchSchema:
    return BatchSchema(
        {
            "version": ArraySpec((None,), "int32"),
            "original_size": ArraySpec((None, 2), "int32"),
            "resized_size": ArraySpec((None, 2), "int32"),
            "crop_box": ArraySpec((None, 4), "int32"),
            "pre_padding": ArraySpec((None, 4), "int32"),
            "post_padding": ArraySpec((None, 4), "int32"),
            "horizontal_flip": ArraySpec((None,), "bool"),
            "is_training": ArraySpec((None,), "bool"),
            "model_input_size": ArraySpec((None, 2), "int32"),
            "patch_size": ArraySpec((None,), "int32"),
            "grid_size": ArraySpec((None, 2), "int32"),
            "image_interpolation": ArraySpec((None,), "int32"),
            "mask_interpolation": ArraySpec((None,), "int32"),
            "alignment": ArraySpec((None,), "int32"),
            "image_antialias": ArraySpec((None,), "bool"),
            "image_pad_mode": ArraySpec((None,), "int32"),
            "image_pad_value": ArraySpec((None, 3), "float32"),
            "mask_fill_value": ArraySpec((None,), "int64" if is_panoptic else "int32"),
            "class_values": ArraySpec(
                (None, 0 if is_panoptic else num_semantic_classes), "int32"
            ),
        }
    )


@dataclass(frozen=True)
class VisionSegmentationSpec(_VisionSpecMixin):
    """Declarative v2.0 vision semantic segmentation specification.

    Supports both recorded-geometry dense views (``recorded_geometry=True``) with
    compact ``target_index_map`` host transport and late device mask expansion, and
    non-recorded paired image+mask pipelines (``recorded_geometry=False``) with
    mask-synced host CPU RA/TA.
    """

    recorded_geometry: bool = True
    geometry: DenseGeometryConfig | None = None
    eval_canvas: tuple[int, int] | None = None
    photometric: PhotometricDistortionConfig | None = None
    color_jitter: ColorJitterConfig | None = None
    emit_semantic_targets: bool = True
    keep_original_mask: bool = False
    image_size: int = 224
    crop_type: CropType = "random_resized"
    augment_type: AugmentType = "none"
    ra_config: RandAugmentConfig | None = None
    ta_config: TrivialAugmentConfig | None = None
    mask_fill_value: int = 255
    patch_align: bool = False
    patch_size: int = 16
    normalize_image: bool = True
    normalization_params: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = IMAGENET_NORM
    permute_image: bool = True

    def validate(self) -> Self:
        _require_bool("recorded_geometry", self.recorded_geometry)
        object.__setattr__(
            self,
            "geometry",
            _coerce_nested_config("geometry", DenseGeometryConfig, self.geometry),
        )
        object.__setattr__(
            self,
            "photometric",
            _coerce_nested_config(
                "photometric", PhotometricDistortionConfig, self.photometric
            ),
        )
        object.__setattr__(
            self,
            "color_jitter",
            _coerce_nested_config("color_jitter", ColorJitterConfig, self.color_jitter),
        )
        _require_bool("emit_semantic_targets", self.emit_semantic_targets)
        _require_bool("keep_original_mask", self.keep_original_mask)
        object.__setattr__(
            self, "image_size", _require_int("image_size", self.image_size, minimum=1)
        )
        _require_literal("crop_type", self.crop_type, _VALID_CROP_TYPES)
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
            "mask_fill_value",
            _require_int("mask_fill_value", self.mask_fill_value),
        )
        _require_bool("patch_align", self.patch_align)
        object.__setattr__(
            self, "patch_size", _require_int("patch_size", self.patch_size, minimum=1)
        )
        self._validate_normalization()

        if self.photometric is not None and self.color_jitter is not None:
            raise ValueError(
                "photometric and color_jitter are mutually exclusive on VisionSegmentationSpec."
            )

        if self.recorded_geometry:
            if self.geometry is None:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=True) requires geometry to be set."
                )
            if self.augment_type != "none":
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=True) forbids "
                    f"augment_type={self.augment_type!r}; RA/TA affine warps are only "
                    "allowed when recorded_geometry=False."
                )
            if self.ra_config is not None:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=True) forbids ra_config."
                )
            if self.ta_config is not None:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=True) forbids ta_config."
                )
            object.__setattr__(
                self,
                "eval_canvas",
                _coerce_canvas(
                    "eval_canvas",
                    self.eval_canvas,
                    patch_size=self.geometry.patch_size,
                ),
            )
        else:
            if self.geometry is not None:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=False) forbids geometry."
                )
            if self.photometric is not None:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=False) forbids photometric."
                )
            if self.color_jitter is not None:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=False) forbids color_jitter."
                )
            if self.augment_type == "color_jitter":
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=False) forbids "
                    "augment_type='color_jitter'."
                )
            _validate_trivial_augment_consistency(self.augment_type, self.ta_config)
            if self.emit_semantic_targets:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=False) forbids emit_semantic_targets=True."
                )
            if self.keep_original_mask:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=False) forbids keep_original_mask=True."
                )
            object.__setattr__(
                self,
                "eval_canvas",
                _coerce_canvas(
                    "eval_canvas",
                    self.eval_canvas,
                    patch_size=self.patch_size if self.patch_align else 1,
                ),
            )

        return self

    def _resolved_spatial_size(
        self,
        *,
        mode: PipelineMode,
    ) -> tuple[int, int]:
        from justdata.vision.host.geometry import (
            _resolve_paired_eval_canvas,
            resolve_eval_canvas,
            train_input_size,
        )

        if self.recorded_geometry:
            assert self.geometry is not None
            if mode == "train":
                return train_input_size(self.geometry)
            return resolve_eval_canvas(self.geometry, self.eval_canvas)

        if mode == "train":
            return (self.image_size, self.image_size)
        return _resolve_paired_eval_canvas(
            self.image_size,
            patch_align=self.patch_align,
            patch_size=self.patch_size,
            eval_canvas=self.eval_canvas,
        )

    def _build_schemas(
        self,
        *,
        mode: PipelineMode,
    ) -> tuple[BatchSchema, BatchSchema]:
        height, width = self._resolved_spatial_size(mode=mode)
        coord_fields = coordinate_schema_fields(include_repetition_index=False)
        host_image, device_image = self._rgb_image_specs(height, width)

        host_fields: dict[str, ArraySpec | BatchSchema] = {
            "image": host_image,
            **coord_fields,
        }
        device_fields: dict[str, ArraySpec | BatchSchema] = {
            "image": device_image,
            **coord_fields,
        }

        if self.recorded_geometry:
            assert self.geometry is not None
            num_classes = len(self.geometry.class_values)
            geom_schema = _recorded_geometry_schema(
                is_panoptic=False, num_semantic_classes=num_classes
            )
            valid_mask_spec = ArraySpec((None, height, width), "bool")
            shared_dense: dict[str, ArraySpec | BatchSchema] = {
                "geometry": geom_schema,
                "source_valid_mask": valid_mask_spec,
                "pixel_valid_mask": valid_mask_spec,
            }
            host_fields.update(shared_dense)
            device_fields.update(shared_dense)

            if self.emit_semantic_targets:
                host_target_fields: dict[str, ArraySpec | BatchSchema] = {
                    "class_ids": ArraySpec((None, num_classes), "int32"),
                    "class_indices": ArraySpec((None, num_classes), "int32"),
                    "target_index_map": ArraySpec((None, height, width), "int16"),
                    "target_valid_mask": ArraySpec((None, num_classes), "bool"),
                    "pixel_valid_mask": ArraySpec((None, height, width), "bool"),
                    "num_targets": ArraySpec((None,), "int32"),
                    "supervision_valid": ArraySpec((None,), "bool"),
                }
                device_target_fields = host_target_fields | {
                    "masks": ArraySpec((None, num_classes, height, width), "bool"),
                }
                host_fields["targets"] = BatchSchema(host_target_fields)
                device_fields["targets"] = BatchSchema(device_target_fields)

        return BatchSchema(host_fields), BatchSchema(device_fields)

    def _build_host_stage(
        self,
        *,
        mode: PipelineMode,
        start_cutpoint: str | None,
    ) -> HostStage:
        if start_cutpoint == "host_ready":
            return HostStage(preprocess=(), augment=())

        from justdata.vision.host.decode import DecodeVisionImage
        from justdata.vision.host.geometry import (
            DenseGeometryTransform,
            PairedSegmentationCropTransform,
            PairedSegmentationEvalTransform,
            ValidateDenseSample,
        )
        from justdata.vision.host.semantic_targets import SemanticTargetsTransform

        decode_op = DecodeVisionImage(mask_key="mask", mask_dtype="auto")
        if self.recorded_geometry:
            assert self.geometry is not None
            geom = self.geometry
            return _build_recorded_dense_host_stage(
                mode=mode,
                start_cutpoint=start_cutpoint,
                decode_op=decode_op,
                validate_op=ValidateDenseSample(
                    class_values=geom.class_values,
                    ignore_value=geom.ignore_value,
                    keep_original_mask=self.keep_original_mask,
                ),
                geometry_op=DenseGeometryTransform(
                    config=geom,
                    is_training=mode != "eval",
                    eval_canvas=self.eval_canvas,
                    fixed_eval_canvas=True,
                ),
                targets_op=(
                    SemanticTargetsTransform(
                        class_values=geom.class_values,
                        ignore_value=geom.ignore_value,
                    )
                    if self.emit_semantic_targets
                    else None
                ),
            )

        # Non-recorded segmentation mode (recorded_geometry=False).
        preprocess_ops: list[HostTransform] = []
        augment_ops: list[HostTransform] = []
        if start_cutpoint is None:
            preprocess_ops.append(decode_op)

        if mode == "eval":
            if start_cutpoint is None:
                preprocess_ops.append(
                    PairedSegmentationEvalTransform(
                        image_size=self.image_size,
                        patch_align=self.patch_align,
                        patch_size=self.patch_size,
                        eval_canvas=self.eval_canvas,
                        mask_fill_value=self.mask_fill_value,
                        interpolation="bicubic" if self.patch_align else "bilinear",
                    )
                )
            return HostStage(preprocess=tuple(preprocess_ops), augment=())

        crop_op = PairedSegmentationCropTransform(
            image_size=self.image_size,
            crop_type=self.crop_type,
            mask_fill_value=self.mask_fill_value,
        )
        if crop_op.is_stochastic:
            augment_ops.append(crop_op)
        elif start_cutpoint is None:
            preprocess_ops.append(crop_op)

        auto_aug_op = _build_auto_augment_op(
            self.augment_type,
            self.ra_config,
            self.ta_config,
            apply_to_mask=True,
            mask_fill_value=self.mask_fill_value,
        )
        if auto_aug_op is not None:
            augment_ops.append(auto_aug_op)

        return HostStage(
            preprocess=tuple(preprocess_ops),
            augment=tuple(augment_ops),
        )

    def compile(
        self,
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        """Compile semantic segmentation spec into a host/device ``PipelinePlan``."""
        _validate_compile_args(mode, start_cutpoint, mixing_scope, data_shards)
        if self.recorded_geometry:
            assert self.geometry is not None
            if not self.geometry.class_values:
                raise ValueError(
                    "VisionSegmentationSpec(recorded_geometry=True) requires non-empty "
                    "geometry.class_values before compilation; specialize presets via "
                    "spec.replace(geometry=spec.geometry.replace(class_values=...))."
                )

        host_stage = _select_input_keys(
            self._build_host_stage(mode=mode, start_cutpoint=start_cutpoint),
            start_cutpoint=start_cutpoint,
            accepted_keys=_SEGMENTATION_INPUT_KEYS,
            required_input_keys=(_IMAGE_INPUT_GROUP,),
        )

        from justdata.vision.device.pipelines import build_segmentation_device_stage

        device_stage = build_segmentation_device_stage(self, mode=mode)
        host_schema, device_schema = self._build_schemas(mode=mode)
        return self._build_plan(
            host=host_stage,
            device=device_stage,
            host_schema=host_schema,
            device_schema=device_schema,
        )


@dataclass(frozen=True)
class VisionPanopticSpec(_VisionSpecMixin):
    """Declarative v2.0 vision panoptic segmentation specification."""

    geometry: PanopticGeometryConfig
    class_values: tuple[int, ...]
    thing_class_values: tuple[int, ...]
    void_value: int = 0
    max_segments: int = 128
    max_targets: int | None = None
    overflow_policy: OverflowPolicy = "error"
    eval_canvas: tuple[int, int] | None = None
    photometric: PhotometricDistortionConfig | None = None
    color_jitter: ColorJitterConfig | None = None
    emit_panoptic_targets: bool = True
    keep_original_annotations: bool = False
    normalize_image: bool = True
    normalization_params: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = IMAGENET_NORM
    permute_image: bool = True

    def validate(self) -> Self:
        geom = _coerce_nested_config(
            "geometry", PanopticGeometryConfig, self.geometry, allow_none=False
        )
        assert geom is not None
        object.__setattr__(self, "geometry", geom)

        classes = _coerce_int_tuple(
            "class_values",
            self.class_values,
            minimum=0,
            maximum=2**31 - 1,
            allow_empty=False,
        )
        things = _coerce_int_tuple(
            "thing_class_values",
            self.thing_class_values,
            minimum=0,
            maximum=2**31 - 1,
            allow_empty=True,
        )
        if not set(things) <= set(classes):
            raise ValueError(
                "thing_class_values must be a unique subset of class_values."
            )
        object.__setattr__(self, "class_values", classes)
        object.__setattr__(self, "thing_class_values", things)

        object.__setattr__(
            self,
            "void_value",
            _require_int("void_value", self.void_value, minimum=0, maximum=2**63 - 1),
        )
        object.__setattr__(
            self,
            "max_segments",
            _require_int(
                "max_segments",
                self.max_segments,
                minimum=1,
                maximum=_MAX_INT16_TARGETS,
            ),
        )
        if self.max_targets is not None:
            object.__setattr__(
                self,
                "max_targets",
                _require_int(
                    "max_targets",
                    self.max_targets,
                    minimum=1,
                    maximum=_MAX_INT16_TARGETS,
                ),
            )
        _require_literal(
            "overflow_policy", self.overflow_policy, _VALID_OVERFLOW_POLICIES
        )
        object.__setattr__(
            self,
            "eval_canvas",
            _coerce_canvas("eval_canvas", self.eval_canvas, patch_size=geom.patch_size),
        )
        object.__setattr__(
            self,
            "photometric",
            _coerce_nested_config(
                "photometric", PhotometricDistortionConfig, self.photometric
            ),
        )
        object.__setattr__(
            self,
            "color_jitter",
            _coerce_nested_config("color_jitter", ColorJitterConfig, self.color_jitter),
        )
        if self.photometric is not None and self.color_jitter is not None:
            raise ValueError(
                "photometric and color_jitter are mutually exclusive on VisionPanopticSpec."
            )
        _require_bool("emit_panoptic_targets", self.emit_panoptic_targets)
        _require_bool("keep_original_annotations", self.keep_original_annotations)
        self._validate_normalization()
        return self

    @property
    def effective_max_targets(self) -> int:
        return self.max_targets if self.max_targets is not None else self.max_segments

    def _build_schemas(
        self,
        *,
        mode: PipelineMode,
    ) -> tuple[BatchSchema, BatchSchema]:
        from justdata.vision.host.geometry import resolve_eval_canvas, train_input_size

        height, width = (
            train_input_size(self.geometry)
            if mode == "train"
            else resolve_eval_canvas(self.geometry, self.eval_canvas)
        )
        coord_fields = coordinate_schema_fields(include_repetition_index=False)
        host_image, device_image = self._rgb_image_specs(height, width)
        geom_schema = _recorded_geometry_schema(is_panoptic=True)
        valid_mask_spec = ArraySpec((None, height, width), "bool")
        panoptic_mask_spec = ArraySpec((None, height, width), "int64")
        segments_schema = BatchSchema(
            {
                "segment_ids": ArraySpec((None, self.max_segments), "int64"),
                "category_ids": ArraySpec((None, self.max_segments), "int32"),
                "is_crowd": ArraySpec((None, self.max_segments), "bool"),
                "valid_mask": ArraySpec((None, self.max_segments), "bool"),
                "area": ArraySpec((None, self.max_segments), "int32"),
                "bbox": ArraySpec((None, self.max_segments, 4), "int32"),
            }
        )
        shared_fields: dict[str, ArraySpec | BatchSchema] = {
            "panoptic_mask": panoptic_mask_spec,
            "segments": segments_schema,
            "geometry": geom_schema,
            "source_valid_mask": valid_mask_spec,
            "pixel_valid_mask": valid_mask_spec,
            **coord_fields,
        }

        host_fields: dict[str, ArraySpec | BatchSchema] = {
            "image": host_image,
            **shared_fields,
        }
        device_fields: dict[str, ArraySpec | BatchSchema] = {
            "image": device_image,
            **shared_fields,
        }

        if self.emit_panoptic_targets:
            cap = self.effective_max_targets
            host_target_fields: dict[str, ArraySpec | BatchSchema] = {
                "class_ids": ArraySpec((None, cap), "int32"),
                "class_indices": ArraySpec((None, cap), "int32"),
                "segment_ids": ArraySpec((None, cap), "int64"),
                "is_thing": ArraySpec((None, cap), "bool"),
                "target_index_map": ArraySpec((None, height, width), "int16"),
                "target_valid_mask": ArraySpec((None, cap), "bool"),
                "pixel_valid_mask": ArraySpec((None, height, width), "bool"),
                "num_targets": ArraySpec((None,), "int32"),
                "num_overflow_things": ArraySpec((None,), "int32"),
                "supervision_valid": ArraySpec((None,), "bool"),
            }
            device_target_fields = host_target_fields | {
                "masks": ArraySpec((None, cap, height, width), "bool"),
            }
            host_fields["targets"] = BatchSchema(host_target_fields)
            device_fields["targets"] = BatchSchema(device_target_fields)

        return BatchSchema(host_fields), BatchSchema(device_fields)

    def _build_host_stage(
        self,
        *,
        mode: PipelineMode,
        start_cutpoint: str | None,
    ) -> HostStage:
        if start_cutpoint == "host_ready":
            return HostStage(preprocess=(), augment=())

        from justdata.vision.host.decode import DecodeVisionImage
        from justdata.vision.host.geometry import (
            PanopticGeometryTransform,
            ValidatePanopticSample,
        )
        from justdata.vision.host.panoptic_targets import PanopticTargetsTransform

        return _build_recorded_dense_host_stage(
            mode=mode,
            start_cutpoint=start_cutpoint,
            decode_op=DecodeVisionImage(
                mask_key="panoptic_mask", mask_dtype="panoptic"
            ),
            validate_op=ValidatePanopticSample(
                class_values=self.class_values,
                thing_class_values=self.thing_class_values,
                void_value=self.void_value,
                max_segments=self.max_segments,
                keep_original_annotations=self.keep_original_annotations,
            ),
            geometry_op=PanopticGeometryTransform(
                config=self.geometry,
                class_values=self.class_values,
                thing_class_values=self.thing_class_values,
                void_value=self.void_value,
                max_segments=self.max_segments,
                is_training=mode != "eval",
                eval_canvas=self.eval_canvas,
                fixed_eval_canvas=True,
            ),
            targets_op=(
                PanopticTargetsTransform(
                    class_values=self.class_values,
                    thing_class_values=self.thing_class_values,
                    void_value=self.void_value,
                    max_segments=self.effective_max_targets,
                    overflow_policy=self.overflow_policy,
                )
                if self.emit_panoptic_targets
                else None
            ),
        )

    def compile(
        self,
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        """Compile panoptic segmentation spec into a host/device ``PipelinePlan``."""
        _validate_compile_args(mode, start_cutpoint, mixing_scope, data_shards)

        host_stage = _select_input_keys(
            self._build_host_stage(mode=mode, start_cutpoint=start_cutpoint),
            start_cutpoint=start_cutpoint,
            accepted_keys=_PANOPTIC_INPUT_KEYS,
            required_input_keys=(
                _IMAGE_INPUT_GROUP,
                ("panoptic_mask",),
                ("segments",),
            ),
        )

        from justdata.vision.device.pipelines import build_panoptic_device_stage

        device_stage = build_panoptic_device_stage(self, mode=mode)
        host_schema, device_schema = self._build_schemas(mode=mode)
        return self._build_plan(
            host=host_stage,
            device=device_stage,
            host_schema=host_schema,
            device_schema=device_schema,
        )


__all__ = [
    "AugmentType",
    "ColorJitterConfig",
    "CropType",
    "DenseGeometryConfig",
    "EvalViewConfig",
    "EvalViewMode",
    "IBOTMaskingConfig",
    "IMAGENET_MEAN",
    "IMAGENET_NORM",
    "IMAGENET_STD",
    "InterpolationMode",
    "LabelMode",
    "NormalizationMode",
    "OverflowPolicy",
    "PadMode",
    "PanopticGeometryConfig",
    "PhotometricDistortionConfig",
    "RandAugmentConfig",
    "TrivialAugmentConfig",
    "VisionClassificationSpec",
    "VisionDINOv2Spec",
    "VisionPanopticSpec",
    "VisionSegmentationSpec",
]
