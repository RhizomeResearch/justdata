"""DeviceStage builders for vision classification and DINOv2 SSL specs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from justdata.core.protocols import DeviceOp
from justdata.jax.mixing import MixingScope
from justdata.jax.stages import DeviceStage
from justdata.vision.device.mixing import (
    LabelMixMode,
    MixupCutMixOp,
    PrepareLabelsOp,
    RandomErasingOp,
)
from justdata.vision.device.normalize import (
    IMAGENET_NORM,
    NormalizationMode,
    NormalizeImage,
    PadMode,
    PermuteNHWCToNCHW,
    ScaleUint8ToFloat32,
)
from justdata.vision.device.photometric import (
    ColorJitterOp,
    DINOv2PhotometricOp,
    PhotometricDistortionOp,
)

_UNSET: Any = object()


def _resolve_field(spec: Any, override: Any, attr: str, default: Any) -> Any:
    if override is not _UNSET:
        return override
    if spec is not None and hasattr(spec, attr):
        return getattr(spec, attr)
    return default


def _get_subattr(obj: Any, name: str, default: Any) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _has_active_color_jitter(cj: Any) -> bool:
    if cj is None:
        return False
    prob = float(_get_subattr(cj, "probability", 1.0))
    if prob <= 0.0:
        return False
    return any(
        float(_get_subattr(cj, attr, 0.0)) > 0.0
        for attr in ("brightness", "contrast", "saturation", "hue")
    )


def build_classification_device_stage(
    spec: Any = None,
    *,
    mode: Literal["train", "eval"] = "train",
    mixing_scope: MixingScope = "per_device",
    data_shards: int = 1,
    augment_type: str = _UNSET,
    color_jitter: Any = _UNSET,
    photometric: Any = _UNSET,
    augment_eval: bool = _UNSET,
    normalize_image: bool = _UNSET,
    normalization_mode: NormalizationMode = _UNSET,
    normalization_params: tuple[tuple[float, ...], tuple[float, ...]] | None = _UNSET,
    permute_image: bool = _UNSET,
    random_erasing_prob: float = _UNSET,
    mixup_alpha: float = _UNSET,
    cutmix_alpha: float = _UNSET,
    mix_prob: float = _UNSET,
    switch_prob: float = _UNSET,
    label_smoothing: float = _UNSET,
    bce_target: bool = _UNSET,
    label_mode: LabelMixMode = _UNSET,
    num_classes: int | None = _UNSET,
    one_hot_labels: bool = _UNSET,
    keep_hard_label_in_metadata: bool = _UNSET,
    image_pad_mode: PadMode = _UNSET,
    image_pad_value: tuple[float, ...] | float | None = _UNSET,
) -> DeviceStage:
    """Compile a pure-JAX ``DeviceStage`` for vision classification pipelines.

    Accepts either a duck-typed ``VisionClassificationSpec`` as ``spec`` or explicit
    keyword fields (which override ``spec`` attributes when both are provided).
    """
    if mode not in ("train", "eval"):
        raise ValueError(f"`mode` must be 'train' or 'eval', got {mode!r}.")

    eff_augment_type: str = _resolve_field(spec, augment_type, "augment_type", "none")
    eff_color_jitter = _resolve_field(spec, color_jitter, "color_jitter", None)
    eff_photometric = _resolve_field(spec, photometric, "photometric", None)
    eff_augment_eval: bool = bool(
        _resolve_field(spec, augment_eval, "augment_eval", False)
    )
    eff_normalize: bool = bool(
        _resolve_field(spec, normalize_image, "normalize_image", True)
    )
    eff_norm_mode: NormalizationMode = _resolve_field(
        spec, normalization_mode, "normalization_mode", "mean_std"
    )
    eff_norm_params = _resolve_field(
        spec, normalization_params, "normalization_params", IMAGENET_NORM
    )
    eff_permute: bool = bool(_resolve_field(spec, permute_image, "permute_image", True))
    eff_re_prob: float = float(
        _resolve_field(spec, random_erasing_prob, "random_erasing_prob", 0.0)
    )
    eff_mixup: float = float(_resolve_field(spec, mixup_alpha, "mixup_alpha", 0.0))
    eff_cutmix: float = float(_resolve_field(spec, cutmix_alpha, "cutmix_alpha", 0.0))
    eff_mix_prob: float = float(_resolve_field(spec, mix_prob, "mix_prob", 1.0))
    eff_switch_prob: float = float(
        _resolve_field(spec, switch_prob, "switch_prob", 0.5)
    )
    eff_smoothing: float = float(
        _resolve_field(spec, label_smoothing, "label_smoothing", 0.0)
    )
    eff_bce: bool = bool(_resolve_field(spec, bce_target, "bce_target", False))
    eff_label_mode: LabelMixMode = _resolve_field(
        spec, label_mode, "label_mode", "single_label"
    )
    eff_num_classes: int | None = _resolve_field(spec, num_classes, "num_classes", None)
    eff_one_hot: bool = bool(
        _resolve_field(spec, one_hot_labels, "one_hot_labels", False)
    )
    eff_keep_hard: bool = bool(
        _resolve_field(
            spec, keep_hard_label_in_metadata, "keep_hard_label_in_metadata", True
        )
    )
    eff_pad_mode: PadMode = _resolve_field(
        spec, image_pad_mode, "image_pad_mode", "CONSTANT"
    )
    eff_pad_value = _resolve_field(spec, image_pad_value, "image_pad_value", None)

    apply_aug = mode == "train" or eff_augment_eval
    ops: list[DeviceOp] = [
        ScaleUint8ToFloat32(
            keys=("image",),
            image_pad_value=eff_pad_value,
            image_pad_mode=eff_pad_mode,
        )
    ]

    if apply_aug and eff_photometric is not None:
        photo_prob = float(_get_subattr(eff_photometric, "probability", 0.5))
        if photo_prob > 0.0:
            ops.append(
                PhotometricDistortionOp(
                    brightness=float(
                        _get_subattr(eff_photometric, "brightness", 32.0 / 255.0)
                    ),
                    contrast=float(_get_subattr(eff_photometric, "contrast", 0.5)),
                    saturation=float(_get_subattr(eff_photometric, "saturation", 0.5)),
                    hue=float(_get_subattr(eff_photometric, "hue", 0.05)),
                    probability=photo_prob,
                    image_pad_mode=eff_pad_mode,
                    image_pad_value=eff_pad_value,
                )
            )

    if (
        apply_aug
        and eff_augment_type == "color_jitter"
        and _has_active_color_jitter(eff_color_jitter)
    ):
        ops.append(
            ColorJitterOp(
                brightness=float(_get_subattr(eff_color_jitter, "brightness", 0.0)),
                contrast=float(_get_subattr(eff_color_jitter, "contrast", 0.0)),
                saturation=float(_get_subattr(eff_color_jitter, "saturation", 0.0)),
                hue=float(_get_subattr(eff_color_jitter, "hue", 0.0)),
                probability=float(_get_subattr(eff_color_jitter, "probability", 1.0)),
            )
        )

    if eff_normalize:
        if eff_norm_mode == "per_image":
            ops.append(
                NormalizeImage(
                    normalization_mode="per_image",
                    mean=None,
                    std=None,
                    keys=("image",),
                )
            )
        else:
            if eff_norm_params is None:
                raise ValueError(
                    "`normalization_params` must be provided when "
                    "`normalize_image=True` and `normalization_mode='mean_std'`."
                )
            mean, std = eff_norm_params
            ops.append(
                NormalizeImage(
                    normalization_mode="mean_std",
                    mean=tuple(mean),
                    std=tuple(std),
                    keys=("image",),
                )
            )

    if eff_permute:
        ops.append(PermuteNHWCToNCHW(keys=("image",)))

    if apply_aug and eff_re_prob > 0.0:
        ops.append(
            RandomErasingOp(
                prob=eff_re_prob,
                channels_first=eff_permute,
            )
        )

    mix_active = apply_aug and (eff_mixup > 0.0 or eff_cutmix > 0.0)
    if mix_active:
        ops.append(
            MixupCutMixOp(
                mixup_alpha=eff_mixup,
                cutmix_alpha=eff_cutmix,
                mix_prob=eff_mix_prob,
                switch_prob=eff_switch_prob,
                label_smoothing=eff_smoothing,
                bce_target=eff_bce,
                label_mode=eff_label_mode,
                num_classes=eff_num_classes,
                mixing_scope=mixing_scope,
                data_shards=data_shards,
                channels_first=eff_permute,
            )
        )
    else:
        record_hard = eff_keep_hard and mode == "eval"
        eval_smoothing = eff_smoothing if apply_aug else 0.0
        eval_bce = eff_bce if apply_aug else False
        if eff_one_hot or eval_smoothing > 0.0 or eval_bce or record_hard:
            ops.append(
                PrepareLabelsOp(
                    num_classes=eff_num_classes,
                    one_hot_labels=eff_one_hot,
                    label_smoothing=eval_smoothing,
                    bce_target=eval_bce,
                    label_mode=eff_label_mode,
                    keep_hard_label_in_metadata=record_hard,
                )
            )

    return DeviceStage(tuple(ops))


def build_dinov2_device_stage(
    spec: Any = None,
    *,
    mode: Literal["train", "eval"] = "train",
    n_global_crops: int = _UNSET,
    n_local_crops: int = _UNSET,
    color_jitter: Any = _UNSET,
    grayscale_prob: float = _UNSET,
    global_blur_probs: tuple[float, ...] = _UNSET,
    local_blur_prob: float = _UNSET,
    global_solarize_probs: tuple[float, ...] = _UNSET,
    local_solarize_prob: float = _UNSET,
    blur_sigma_range: tuple[float, float] = _UNSET,
    solarize_threshold: float = _UNSET,
    normalize_image: bool = _UNSET,
    normalization_params: tuple[tuple[float, ...], tuple[float, ...]] | None = _UNSET,
    permute_image: bool = _UNSET,
) -> DeviceStage:
    """Compile a pure-JAX ``DeviceStage`` for DINOv2 asymmetric multi-crop SSL.

    Accepts either a duck-typed ``VisionDINOv2Spec`` as ``spec`` or explicit keyword
    fields (which override ``spec`` attributes when both are provided).
    """
    if mode not in ("train", "eval"):
        raise ValueError(f"`mode` must be 'train' or 'eval', got {mode!r}.")

    eff_n_global: int = int(_resolve_field(spec, n_global_crops, "n_global_crops", 2))
    eff_n_local: int = int(_resolve_field(spec, n_local_crops, "n_local_crops", 8))
    del eff_n_global
    eff_cj = _resolve_field(spec, color_jitter, "color_jitter", None)
    eff_gray_prob: float = float(
        _resolve_field(spec, grayscale_prob, "grayscale_prob", 0.2)
    )
    eff_g_blur = tuple(
        _resolve_field(spec, global_blur_probs, "global_blur_probs", (1.0, 0.1))
    )
    eff_l_blur: float = float(
        _resolve_field(spec, local_blur_prob, "local_blur_prob", 0.5)
    )
    eff_g_sol = tuple(
        _resolve_field(spec, global_solarize_probs, "global_solarize_probs", (0.0, 0.2))
    )
    eff_l_sol: float = float(
        _resolve_field(spec, local_solarize_prob, "local_solarize_prob", 0.0)
    )
    eff_sigma = tuple(
        _resolve_field(spec, blur_sigma_range, "blur_sigma_range", (0.1, 2.0))
    )
    eff_sol_thresh: float = float(
        _resolve_field(spec, solarize_threshold, "solarize_threshold", 0.5)
    )
    eff_normalize: bool = bool(
        _resolve_field(spec, normalize_image, "normalize_image", True)
    )
    eff_norm_params = _resolve_field(
        spec, normalization_params, "normalization_params", IMAGENET_NORM
    )
    eff_permute: bool = bool(_resolve_field(spec, permute_image, "permute_image", True))

    if mode == "train":
        image_keys: tuple[str, ...] = (
            ("global_crops", "local_crops") if eff_n_local > 0 else ("global_crops",)
        )
    else:
        image_keys = ("image", "global_crops", "local_crops")

    ops: list[DeviceOp] = [ScaleUint8ToFloat32(keys=image_keys)]

    if mode == "train":
        ops.append(
            DINOv2PhotometricOp(
                brightness=float(_get_subattr(eff_cj, "brightness", 0.4)),
                contrast=float(_get_subattr(eff_cj, "contrast", 0.4)),
                saturation=float(_get_subattr(eff_cj, "saturation", 0.2)),
                hue=float(_get_subattr(eff_cj, "hue", 0.1)),
                color_jitter_prob=float(_get_subattr(eff_cj, "probability", 0.8)),
                grayscale_prob=eff_gray_prob,
                global_blur_probs=eff_g_blur,
                local_blur_prob=eff_l_blur,
                global_solarize_probs=eff_g_sol,
                local_solarize_prob=eff_l_sol,
                blur_sigma_range=(float(eff_sigma[0]), float(eff_sigma[1])),
                solarize_threshold=eff_sol_thresh,
            )
        )

    if eff_normalize:
        if eff_norm_params is None:
            raise ValueError(
                "`normalization_params` must be provided when `normalize_image=True`."
            )
        mean, std = eff_norm_params
        ops.append(
            NormalizeImage(
                normalization_mode="mean_std",
                mean=tuple(mean),
                std=tuple(std),
                keys=image_keys,
            )
        )

    if eff_permute:
        ops.append(PermuteNHWCToNCHW(keys=image_keys))

    return DeviceStage(tuple(ops))


__all__ = [
    "build_classification_device_stage",
    "build_dinov2_device_stage",
]
