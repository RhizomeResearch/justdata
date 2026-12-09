"""Host CPU Pillow RandAugment, TrivialAugment, and TrivialAugmentWide transforms.

Preserves v1's canonical 14-op ``RAND_AUGMENT_OPS`` pool and 31-bin (``0..30``)
magnitude scale in ``[0, 255]`` ``uint8`` image space between sequential layers,
with optional nearest-neighbor mask synchronization for non-recorded segmentation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

# 31-bin scale: magnitude m in {0, ..., 30}, B = max index = 30.
_B = 30.0
_DEFAULT_FILL_COLOR: tuple[int, int, int] = (128, 128, 128)

RAND_AUGMENT_OPS: tuple[str, ...] = (
    "Identity",
    "AutoContrast",
    "Equalize",
    "Rotate",
    "Posterize",
    "Solarize",
    "Color",
    "Contrast",
    "Brightness",
    "Sharpness",
    "ShearX",
    "ShearY",
    "TranslateX",
    "TranslateY",
)

RAND_AUGMENT_SPATIAL_OPS: tuple[str, ...] = (
    "Rotate",
    "ShearX",
    "ShearY",
    "TranslateX",
    "TranslateY",
)

_WIDE_ROTATE_MAX = 135.0
_WIDE_SHEAR_MAX = 0.99
_WIDE_ENHANCE_MAX = 0.99
_WIDE_POSTERIZE_MAX_BITS = 6
_WIDE_TRANSLATE_CONST = 32.0
_STANDARD_TRANSLATE_RATIO = 150.0 / 331.0


_TIMM_INCREASING_OPS = (*RAND_AUGMENT_OPS[1:], "Invert", "SolarizeAdd")


def _resolve_available_ops(
    exclude_ops: Sequence[str], timm_increasing: bool = False
) -> tuple[str, ...]:
    excluded = frozenset(exclude_ops)
    pool = _TIMM_INCREASING_OPS if timm_increasing else RAND_AUGMENT_OPS
    ops = tuple(op for op in pool if op not in excluded)
    if not ops:
        raise ValueError("AutoAugment requires at least one non-excluded operation.")
    return ops


def _require_rng(rng: np.random.Generator | None, name: str) -> np.random.Generator:
    if rng is None:
        raise ValueError(
            f"{name} is stochastic and requires a record-addressed PCG64 rng."
        )
    return rng


def _assert_non_recorded_sample(
    sample: Mapping[str, Any],
    available_ops: tuple[str, ...],
) -> None:
    """Forbid affine RA/TA spatial warps on recorded-geometry or panoptic samples."""
    if not any(op in RAND_AUGMENT_SPATIAL_OPS for op in available_ops):
        return
    # Every recorded replay emits its geometry record, whatever its target families.
    if "geometry" in sample or "panoptic_mask" in sample or "segments" in sample:
        raise ValueError(
            "Affine RA/TA spatial ops are forbidden on recorded-geometry or panoptic "
            "samples; mask-synced affine RA/TA applies only to non-recorded raw mask tensors."
        )


def _mask_array_to_pil(
    mask: np.ndarray,
    *,
    mask_fill_value: int | None = None,
) -> tuple[Image.Image, bool, np.dtype[Any]]:
    arr = np.asarray(mask)
    orig_dtype = arr.dtype
    if arr.ndim == 3 and arr.shape[-1] == 1:
        has_channel = True
        mask_2d = arr[:, :, 0]
    elif arr.ndim == 2:
        has_channel = False
        mask_2d = arr
    else:
        raise ValueError(
            f"Mask must have shape [H, W] or [H, W, 1]; got {tuple(arr.shape)}."
        )

    if not np.issubdtype(orig_dtype, np.integer):
        raise TypeError(
            f"Mask must have an integer dtype for nearest-neighbor warping; got {orig_dtype}."
        )
    if mask_fill_value is not None:
        info = np.iinfo(orig_dtype)
        if not int(info.min) <= mask_fill_value <= int(info.max):
            raise ValueError(
                f"mask_fill_value ({mask_fill_value}) does not fit mask dtype {orig_dtype}."
            )

    if orig_dtype in (np.uint8, np.int32):
        pil_mask = Image.fromarray(np.ascontiguousarray(mask_2d))
    else:
        if mask_2d.size:
            lo = int(mask_2d.min())
            hi = int(mask_2d.max())
            if lo < -(2**31) or hi >= 2**31:
                raise ValueError(
                    f"Mask values [{lo}, {hi}] exceed 32-bit integer range for Pillow warp."
                )
        # Convert uint16/int16/int64 masks to 32-bit integer mode 'I' for Pillow affine/rotate.
        pil_mask = Image.fromarray(np.ascontiguousarray(mask_2d.astype(np.int32)))
    return pil_mask, has_channel, orig_dtype


def _pil_to_mask_array(
    pil_mask: Image.Image,
    *,
    has_channel: bool,
    orig_dtype: np.dtype[Any],
) -> np.ndarray:
    arr = np.array(pil_mask, copy=True).astype(orig_dtype, copy=False)
    if has_channel:
        arr = arr[..., np.newaxis]
    return np.ascontiguousarray(arr)


def _apply_spatial_pil_op(
    img: Image.Image,
    op_name: str,
    frac: float,
    sign: float,
    *,
    translate_const: float,
    rotate_max: float,
    shear_max: float,
    resample: Image.Resampling,
    fillcolor: int | tuple[int, int, int],
) -> Image.Image:
    if op_name == "Rotate":
        return img.rotate(
            frac * rotate_max * sign,
            resample=resample,
            fillcolor=fillcolor,
        )
    if op_name == "ShearX":
        matrix = (1.0, frac * shear_max * sign, 0.0, 0.0, 1.0, 0.0)
    elif op_name == "ShearY":
        matrix = (1.0, 0.0, 0.0, frac * shear_max * sign, 1.0, 0.0)
    elif op_name == "TranslateX":
        matrix = (1.0, 0.0, frac * translate_const * sign, 0.0, 1.0, 0.0)
    elif op_name == "TranslateY":
        matrix = (1.0, 0.0, 0.0, 0.0, 1.0, frac * translate_const * sign)
    else:
        return img
    return img.transform(
        img.size,
        Image.Transform.AFFINE,
        matrix,
        resample=resample,
        fillcolor=fillcolor,
    )


def _apply_mask_spatial_op(
    pil_mask: Image.Image,
    op_name: str,
    level: float,
    sign: float,
    *,
    translate_const: float,
    rotate_max: float,
    shear_max: float,
    mask_fill_value: int,
) -> Image.Image:
    return _apply_spatial_pil_op(
        pil_mask,
        op_name,
        level / _B,
        sign,
        translate_const=translate_const,
        rotate_max=rotate_max,
        shear_max=shear_max,
        resample=Image.Resampling.NEAREST,
        fillcolor=mask_fill_value,
    )


def apply_pil_op(
    img: Image.Image,
    op_name: str,
    level: float,
    sign: float,
    *,
    translate_const: float = 100.0,
    rotate_max: float = 30.0,
    shear_max: float = 0.3,
    enhance_max: float = 0.9,
    posterize_max_bits: int = 4,
    fill_color: tuple[int, int, int] = _DEFAULT_FILL_COLOR,
    timm_increasing: bool = False,
) -> Image.Image:
    """Apply one canonical 31-bin RA/TA operation to a PIL RGB image."""
    frac = float(np.clip(level, 0.0, _B)) / _B
    if op_name == "Identity":
        return img
    if op_name == "Invert":
        return ImageOps.invert(img)
    if op_name == "SolarizeAdd":
        add = int(frac * 110)
        return img.point([min(i + add, 255) if i < 128 else i for i in range(256)] * 3)
    if op_name == "AutoContrast":
        return ImageOps.autocontrast(img)
    if op_name == "Equalize":
        return ImageOps.equalize(img)
    if op_name in RAND_AUGMENT_SPATIAL_OPS:
        return _apply_spatial_pil_op(
            img,
            op_name,
            frac,
            sign,
            translate_const=translate_const,
            rotate_max=rotate_max,
            shear_max=shear_max,
            resample=Image.Resampling.BICUBIC
            if timm_increasing
            else Image.Resampling.BILINEAR,
            fillcolor=fill_color,
        )
    if op_name == "Posterize":
        if timm_increasing:
            return ImageOps.posterize(img, 4 - int(frac * 4))
        bits = 8 - int(round(frac * float(posterize_max_bits)))
        bits = max(1, min(8, bits))
        return ImageOps.posterize(img, bits)
    if op_name == "Solarize":
        if timm_increasing:
            return ImageOps.solarize(img, 256 - int(frac * 256))
        threshold = max(0, min(255, int(255.0 * (1.0 - frac))))
        return ImageOps.solarize(img, threshold)
    if op_name == "Color":
        return ImageEnhance.Color(img).enhance(1.0 + frac * enhance_max * sign)
    if op_name == "Contrast":
        return ImageEnhance.Contrast(img).enhance(1.0 + frac * enhance_max * sign)
    if op_name == "Brightness":
        return ImageEnhance.Brightness(img).enhance(1.0 + frac * enhance_max * sign)
    if op_name == "Sharpness":
        return ImageEnhance.Sharpness(img).enhance(1.0 + frac * enhance_max * sign)
    raise ValueError(f"Unknown RA/TA op: {op_name!r}.")


def apply_rand_augment(
    image: np.ndarray,
    rng: np.random.Generator,
    *,
    num_layers: int = 2,
    magnitude: float = 9.0,
    magnitude_std: float = 0.0,
    prob_to_apply: float | None = None,
    cutout_const: float = 40.0,
    translate_const: float = 100.0,
    rotate_max: float = 30.0,
    shear_max: float = 0.3,
    enhance_max: float = 0.9,
    posterize_max_bits: int = 4,
    exclude_ops: Sequence[str] = (),
    mask: np.ndarray | None = None,
    mask_fill_value: int = 255,
    fill_color: tuple[int, int, int] = _DEFAULT_FILL_COLOR,
    timm_increasing: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Apply ``num_layers`` sequential 31-bin RandAugment layers in ``uint8 [0, 255]`` space."""
    del cutout_const  # Retained for config parity; Cutout is outside the 14-op pool.
    available_ops = _resolve_available_ops(exclude_ops, timm_increasing)
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(
            f"RandAugment expects an RGB uint8 [H, W, 3] array; got shape {tuple(arr.shape)}."
        )

    pil_img = Image.fromarray(arr, mode="RGB")
    pil_mask: Image.Image | None = None
    mask_has_channel = False
    mask_dtype = np.dtype(np.uint8)
    if mask is not None:
        pil_mask, mask_has_channel, mask_dtype = _mask_array_to_pil(
            mask, mask_fill_value=mask_fill_value
        )
        if pil_mask.size != pil_img.size:
            raise ValueError(
                f"Mask spatial size {pil_mask.size} does not match image size {pil_img.size}."
            )

    n_ops = len(available_ops)
    for _ in range(num_layers):
        op_name = available_ops[int(rng.integers(0, n_ops))]
        if prob_to_apply is not None and float(rng.random()) >= prob_to_apply:
            continue
        level = float(magnitude)
        if magnitude_std > 0.0:
            level = level + float(rng.normal()) * float(magnitude_std)
        # apply_pil_op and the paired-mask path share the native 31-bin scale.
        level = float(np.clip(level * (3.0 if timm_increasing else 1.0), 0.0, _B))
        sign = -1.0 if float(rng.random()) > 0.5 else 1.0

        translation = (
            0.45 * (pil_img.height if op_name == "TranslateY" else pil_img.width)
            if timm_increasing
            else translate_const
        )
        pil_img = apply_pil_op(
            pil_img,
            op_name,
            level,
            sign,
            translate_const=translation,
            rotate_max=rotate_max,
            shear_max=shear_max,
            enhance_max=enhance_max,
            posterize_max_bits=posterize_max_bits,
            fill_color=fill_color,
            timm_increasing=timm_increasing,
        )
        if pil_mask is not None and op_name in RAND_AUGMENT_SPATIAL_OPS:
            pil_mask = _apply_mask_spatial_op(
                pil_mask,
                op_name,
                level,
                sign,
                translate_const=translation,
                rotate_max=rotate_max,
                shear_max=shear_max,
                mask_fill_value=mask_fill_value,
            )

    out_image = np.array(pil_img, dtype=np.uint8, copy=True)
    if pil_mask is None:
        return out_image
    out_mask = _pil_to_mask_array(
        pil_mask, has_channel=mask_has_channel, orig_dtype=mask_dtype
    )
    return out_image, out_mask


def apply_trivial_augment(
    image: np.ndarray,
    rng: np.random.Generator,
    *,
    wide: bool = False,
    cutout_const: float = 40.0,
    translate_const: float | None = None,
    exclude_ops: Sequence[str] = (),
    mask: np.ndarray | None = None,
    mask_fill_value: int = 255,
    fill_color: tuple[int, int, int] = _DEFAULT_FILL_COLOR,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Apply one 31-bin TrivialAugment (standard or wide) op with ``m ~ U{0..30}``."""
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(
            f"TrivialAugment expects an RGB uint8 [H, W, 3] array; got shape {tuple(arr.shape)}."
        )
    magnitude = float(int(rng.integers(0, 31)))
    if translate_const is None:
        resolved_translate = (
            _WIDE_TRANSLATE_CONST
            if wide
            else _STANDARD_TRANSLATE_RATIO * float(arr.shape[1])
        )
    else:
        resolved_translate = float(translate_const)

    return apply_rand_augment(
        arr,
        rng,
        num_layers=1,
        magnitude=magnitude,
        magnitude_std=0.0,
        prob_to_apply=None,
        cutout_const=cutout_const,
        translate_const=resolved_translate,
        rotate_max=_WIDE_ROTATE_MAX if wide else 30.0,
        shear_max=_WIDE_SHEAR_MAX if wide else 0.3,
        enhance_max=_WIDE_ENHANCE_MAX if wide else 0.9,
        posterize_max_bits=_WIDE_POSTERIZE_MAX_BITS if wide else 4,
        exclude_ops=exclude_ops,
        mask=mask,
        mask_fill_value=mask_fill_value,
        fill_color=fill_color,
    )


class _AutoAugmentTransformMixin:
    """Shared host-transform validation and mask-synced invocation."""

    if TYPE_CHECKING:

        @property
        def exclude_ops(self) -> tuple[str, ...]: ...
        @property
        def image_key(self) -> str: ...
        @property
        def apply_to_mask(self) -> bool: ...
        @property
        def mask_key(self) -> str: ...
        @property
        def mask_fill_value(self) -> int | None: ...

    def _validate_common_fields(self, *, timm_increasing: bool = False) -> None:
        normalized_exclude = tuple(self.exclude_ops)
        object.__setattr__(self, "exclude_ops", normalized_exclude)
        _resolve_available_ops(normalized_exclude, timm_increasing)
        if not isinstance(self.image_key, str) or not self.image_key:
            raise ValueError("image_key must be a non-empty string.")
        if not isinstance(self.mask_key, str) or not self.mask_key:
            raise ValueError("mask_key must be a non-empty string.")
        if self.mask_fill_value is not None and (
            isinstance(self.mask_fill_value, bool)
            or not isinstance(self.mask_fill_value, int)
        ):
            raise ValueError(
                f"mask_fill_value must be an integer or None; got {self.mask_fill_value!r}."
            )

    def _invoke(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None,
        apply_fn: Any,
        *,
        timm_increasing: bool = False,
    ) -> dict[str, Any]:
        _assert_non_recorded_sample(
            sample, _resolve_available_ops(self.exclude_ops, timm_increasing)
        )
        gen = _require_rng(rng, type(self).__name__)
        image = sample[self.image_key]
        sync_mask = self.apply_to_mask and self.mask_key in sample
        mask = sample[self.mask_key] if sync_mask else None
        fill_val = 255 if self.mask_fill_value is None else self.mask_fill_value

        result = apply_fn(image, gen, mask=mask, mask_fill_value=fill_val)
        if sync_mask:
            assert isinstance(result, tuple)
            out_img, out_mask = result
            return sample | {self.image_key: out_img, self.mask_key: out_mask}
        assert isinstance(result, np.ndarray)
        return sample | {self.image_key: result}


@dataclass(frozen=True)
class RandAugment(_AutoAugmentTransformMixin):
    """Picklable HostTransform applying sequential 31-bin Pillow RandAugment."""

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
    image_key: str = "image"
    apply_to_mask: bool = False
    mask_key: str = "mask"
    mask_fill_value: int | None = None
    timm_increasing: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_layers, bool)
            or not isinstance(self.num_layers, int)
            or self.num_layers < 0
        ):
            raise ValueError(f"num_layers must be >= 0; got {self.num_layers!r}.")
        if not isinstance(self.timm_increasing, bool):
            raise TypeError("timm_increasing must be a bool")
        max_magnitude = 10.0 if self.timm_increasing else _B
        if (
            not math.isfinite(self.magnitude)
            or self.magnitude < 0.0
            or self.magnitude > max_magnitude
        ):
            raise ValueError(
                f"magnitude must be in [0.0, {max_magnitude}]; got {self.magnitude!r}."
            )
        if not math.isfinite(self.magnitude_std) or self.magnitude_std < 0.0:
            raise ValueError(
                f"magnitude_std must be >= 0.0; got {self.magnitude_std!r}."
            )
        if self.prob_to_apply is not None and (
            not math.isfinite(self.prob_to_apply)
            or self.prob_to_apply < 0.0
            or self.prob_to_apply > 1.0
        ):
            raise ValueError(
                f"prob_to_apply must be in [0.0, 1.0] or None; got {self.prob_to_apply!r}."
            )
        if not math.isfinite(self.translate_const) or self.translate_const < 0.0:
            raise ValueError(
                f"translate_const must be >= 0.0; got {self.translate_const!r}."
            )
        if not math.isfinite(self.rotate_max) or self.rotate_max < 0.0:
            raise ValueError(f"rotate_max must be >= 0.0; got {self.rotate_max!r}.")
        if not math.isfinite(self.shear_max) or self.shear_max < 0.0:
            raise ValueError(f"shear_max must be >= 0.0; got {self.shear_max!r}.")
        if not math.isfinite(self.enhance_max) or self.enhance_max < 0.0:
            raise ValueError(f"enhance_max must be >= 0.0; got {self.enhance_max!r}.")
        if (
            isinstance(self.posterize_max_bits, bool)
            or not isinstance(self.posterize_max_bits, int)
            or self.posterize_max_bits < 0
            or self.posterize_max_bits > 7
        ):
            raise ValueError(
                f"posterize_max_bits must be an int in [0, 7]; got {self.posterize_max_bits!r}."
            )
        self._validate_common_fields(timm_increasing=self.timm_increasing)

    @property
    def is_stochastic(self) -> bool:
        return self.num_layers > 0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if self.num_layers == 0:
            return dict(sample)
        return self._invoke(
            sample,
            rng,
            lambda image, gen, *, mask, mask_fill_value: apply_rand_augment(
                image,
                gen,
                num_layers=self.num_layers,
                magnitude=self.magnitude,
                magnitude_std=self.magnitude_std,
                prob_to_apply=self.prob_to_apply,
                timm_increasing=self.timm_increasing,
                fill_color=(124, 116, 104)
                if self.timm_increasing
                else _DEFAULT_FILL_COLOR,
                cutout_const=self.cutout_const,
                translate_const=self.translate_const,
                rotate_max=self.rotate_max,
                shear_max=self.shear_max,
                enhance_max=self.enhance_max,
                posterize_max_bits=self.posterize_max_bits,
                exclude_ops=self.exclude_ops,
                mask=mask,
                mask_fill_value=mask_fill_value,
            ),
            timm_increasing=self.timm_increasing,
        )


@dataclass(frozen=True)
class TrivialAugment(_AutoAugmentTransformMixin):
    """Picklable HostTransform applying one 31-bin TrivialAugment (or Wide) layer."""

    wide: bool = False
    cutout_const: float = 40.0
    translate_const: float | None = None
    exclude_ops: tuple[str, ...] = ()
    image_key: str = "image"
    apply_to_mask: bool = False
    mask_key: str = "mask"
    mask_fill_value: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.wide, bool):
            raise TypeError(f"wide must be a boolean; got {type(self.wide).__name__}.")
        if self.translate_const is not None and (
            not math.isfinite(self.translate_const) or self.translate_const < 0.0
        ):
            raise ValueError(
                f"translate_const must be >= 0.0 or None; got {self.translate_const!r}."
            )
        self._validate_common_fields()

    @property
    def is_stochastic(self) -> bool:
        return True

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        return self._invoke(
            sample,
            rng,
            lambda image, gen, *, mask, mask_fill_value: apply_trivial_augment(
                image,
                gen,
                wide=self.wide,
                cutout_const=self.cutout_const,
                translate_const=self.translate_const,
                exclude_ops=self.exclude_ops,
                mask=mask,
                mask_fill_value=mask_fill_value,
            ),
        )


@dataclass(frozen=True)
class TrivialAugmentWide(TrivialAugment):
    """Picklable HostTransform for TrivialAugmentWide (``wide=True`` bounds)."""

    wide: bool = True


__all__ = [
    "RAND_AUGMENT_OPS",
    "RAND_AUGMENT_SPATIAL_OPS",
    "RandAugment",
    "TrivialAugment",
    "TrivialAugmentWide",
    "_B",
    "apply_pil_op",
    "apply_rand_augment",
    "apply_trivial_augment",
]
