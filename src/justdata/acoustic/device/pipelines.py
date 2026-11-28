"""DeviceStage compiler for duck-typed ``AudioPreset`` specifications."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any, Literal

from justdata.acoustic.device.augment.batch import (
    AudioCutMix,
    AudioMixup,
    BatchMixStyle,
    WavMix,
)
from justdata.acoustic.device.augment.patchout import Patchout
from justdata.acoustic.device.augment.spectrogram import (
    FrequencyMaskOp,
    MelBinShiftOp,
    RandomEQOp,
    SpecAugment,
    SpectrogramLayout,
    SpectrogramTimeRollOp,
    TimeFrequencyErasingOp,
    TimeMaskOp,
)
from justdata.acoustic.device.compat.ast import (
    ASTAddNoiseAndRollOp,
    ASTKaldiFbankOp,
    ASTMixWaveformsOp,
    ASTNormalizeFbankOp,
    ASTPadOrCropFbankOp,
    ASTSpecAugmentOp,
)
from justdata.acoustic.device.compat.efficientat import EfficientATLogMelOp
from justdata.acoustic.device.frontends import AcousticFrontendOp
from justdata.acoustic.device.labels import (
    LabelMixMode,
    PrepareAudioLabelsOp,
    label_mode_from_transform,
    num_classes_from_transform,
)
from justdata.acoustic.device.layouts import (
    AudioDtype,
    AudioLayout,
    CastAudioDtypeOp,
    ConvertAudioLayoutOp,
    OutputKind,
)
from justdata.acoustic.device.normalization import FeatureNormalizationOp
from justdata.core.protocols import DeviceOp
from justdata.jax.mixing import MixingScope
from justdata.jax.stages import DeviceStage

_VALID_CUTPOINTS: frozenset[str | None] = frozenset(
    {None, "host_preprocessed", "host_ready", "device_frontend"}
)
_AST_TIME_AXIS: dict[str, int] = {"btf": 0, "bft": 1, "bcft": 2, "btfc": 0}
_BATCH_TO_SAMPLE_LAYOUT: dict[str, SpectrogramLayout] = {
    "btf": "tf",
    "bft": "ft",
    "btfc": "tfc",
    "bcft": "cft",
}
_SPECTROGRAM_AUG_NAMES: frozenset[str] = frozenset(
    {
        "spec_augment",
        "specaugment",
        "frequency_mask",
        "time_mask",
        "spectrogram_time_roll",
        "mel_bin_shift",
        "time_frequency_erasing",
        "random_eq",
        "patchout",
        "passt_patchout",
    }
)
_BATCH_AUG_NAMES: frozenset[str] = frozenset(
    {
        "wavmix",
        "mixup",
        "cutmix",
        "cutmix_spec",
        "batch_mixstyle",
        "mixstyle",
        "frequency_mixstyle",
    }
)
_BATCH_ALIASES: dict[str, str] = {
    "cutmix": "cutmix_spec",
    "mixstyle": "batch_mixstyle",
}


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_dict_if_structured(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Expected a dataclass or mapping, got {type(value).__name__}.")


def _normalize_aug_specs(
    raw: Any,
    *,
    canonical: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    if raw is None or raw is False:
        return []
    alias = canonical or {}
    if isinstance(raw, str):
        return [{"name": alias.get(raw, raw)}]
    if isinstance(raw, Mapping):
        if "name" in raw:
            spec = dict(raw)
            name = str(spec["name"])
            spec["name"] = alias.get(name, name)
            return [spec]
        specs: list[dict[str, Any]] = []
        for raw_name, val in raw.items():
            if val is None or val is False:
                continue
            name = alias.get(str(raw_name), str(raw_name))
            if val is True:
                specs.append({"name": name})
            elif isinstance(val, Mapping):
                specs.append({"name": name, **dict(val)})
            elif dataclasses.is_dataclass(val) and not isinstance(val, type):
                specs.append({"name": name, **dataclasses.asdict(val)})
            else:
                specs.append({"name": name, "config": val})
        return specs
    if isinstance(raw, Sequence):
        specs = []
        for item in raw:
            specs.extend(_normalize_aug_specs(item, canonical=alias))
        return specs
    raise TypeError(
        f"Unsupported augmentation specification type: {type(raw).__name__}"
    )


def _unwrap_spec_kwargs(spec: Mapping[str, Any]) -> dict[str, Any]:
    kwargs = dict(spec)
    kwargs.pop("name", None)
    nested = kwargs.pop("config", None)
    if nested is not None:
        merged = _as_dict_if_structured(nested)
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        return merged
    return kwargs


def _has_multi_crop_eval_views(preset: Any, mode: Literal["train", "eval"]) -> bool:
    segment = _get_field(preset, "segment", None)
    if segment is None:
        return False
    duration_policy = _get_field(segment, "duration_policy", "none")
    eval_mode = _get_field(segment, "eval_mode", None)
    if duration_policy == "sliding_windows" or (
        mode == "eval" and duration_policy in (None, "none") and eval_mode == "sliding"
    ):
        raise ValueError(
            "sliding segmentation has a data-dependent number of views and "
            "is rejected in static batched pipelines"
        )
    return (
        mode == "eval"
        and duration_policy in (None, "none")
        and eval_mode == "multi_crop"
    )


def _ast_config_dict(preset: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    metadata = _get_field(preset, "metadata", None)
    train_augment = _get_field(preset, "train_augment", None)
    if isinstance(metadata, Mapping) and isinstance(metadata.get("ast"), Mapping):
        merged.update(metadata["ast"])
    if isinstance(train_augment, Mapping) and isinstance(
        train_augment.get("ast"), Mapping
    ):
        merged.update(train_augment["ast"])
    return merged


def _resolve_ast_target_length(
    layout: str,
    static_shape: Sequence[int | None] | None,
    ast_cfg: Mapping[str, Any],
) -> int:
    if "target_length" in ast_cfg:
        return int(ast_cfg["target_length"])
    if static_shape is None:
        raise ValueError(
            "AST device stage requires static_shape or metadata['ast']['target_length']"
        )
    if layout not in _AST_TIME_AXIS:
        raise ValueError(f"Unsupported AST layout: {layout!r}")
    target_len = static_shape[_AST_TIME_AXIS[layout]]
    if target_len is None:
        raise ValueError(
            "AST device stage requires a static time dimension in static_shape"
        )
    return int(target_len)


def _extract_device_aug_specs(
    preset: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(spectrogram_specs, batch_specs)`` extracted from ``preset``."""
    train_augment = _get_field(preset, "train_augment", None) or {}
    if not isinstance(train_augment, Mapping):
        train_augment = {}

    raw_spec = _get_field(preset, "spectrogram_augmentations", None)
    if raw_spec is None:
        if "spectrogram" in train_augment:
            raw_spec = train_augment["spectrogram"]
        else:
            raw_spec = {
                k: v for k, v in train_augment.items() if k in _SPECTROGRAM_AUG_NAMES
            }

    raw_batch = _get_field(preset, "batch_augmentations", None)
    if raw_batch is None:
        if "batch" in train_augment:
            raw_batch = train_augment["batch"]
        else:
            raw_batch = {
                k: v for k, v in train_augment.items() if k in _BATCH_AUG_NAMES
            }

    spec_specs = _normalize_aug_specs(
        raw_spec, canonical={"patchout": "passt_patchout"}
    )
    batch_specs = _normalize_aug_specs(raw_batch, canonical=_BATCH_ALIASES)

    # Promote batch-level mixstyle specs declared under spectrogram augmentations.
    kept_spec_specs: list[dict[str, Any]] = []
    for spec in spec_specs:
        name = spec["name"]
        if name == "none":
            continue
        if name == "mixstyle":
            promoted = dict(spec)
            promoted["name"] = "batch_mixstyle"
            promoted.setdefault("mix", "global")
            batch_specs.append(promoted)
        elif name == "frequency_mixstyle":
            promoted = dict(spec)
            promoted["name"] = "batch_mixstyle"
            promoted.setdefault("mix", "frequency")
            batch_specs.append(promoted)
        else:
            kept_spec_specs.append(spec)

    filtered_batch = [s for s in batch_specs if s["name"] != "none"]
    return kept_spec_specs, filtered_batch


def _build_spectrogram_op(
    spec: Mapping[str, Any],
    *,
    feature_key: str,
    layout: SpectrogramLayout,
) -> DeviceOp:
    name = str(spec["name"])
    kwargs = _unwrap_spec_kwargs(spec)
    op_layout = kwargs.pop("layout", layout)

    if name in ("spec_augment", "specaugment"):
        return SpecAugment(
            freq_mask_max_width=int(
                kwargs.get("freq_mask_max_width", kwargs.get("freqm", 0))
            ),
            time_mask_max_width=int(
                kwargs.get("time_mask_max_width", kwargs.get("timem", 0))
            ),
            num_freq_masks=int(kwargs.get("num_freq_masks", 1)),
            num_time_masks=int(kwargs.get("num_time_masks", 1)),
            fill_value=kwargs.get("fill_value", "zero"),
            prob=float(kwargs.get("prob", 1.0)),
            feature_key=feature_key,
            layout=op_layout,
        )
    if name == "frequency_mask":
        return FrequencyMaskOp(
            max_width=int(kwargs.get("max_width", 0)),
            fill_value=kwargs.get("fill_value", "zero"),
            prob=float(kwargs.get("prob", 1.0)),
            feature_key=feature_key,
            layout=op_layout,
        )
    if name == "time_mask":
        return TimeMaskOp(
            max_width=int(kwargs.get("max_width", 0)),
            fill_value=kwargs.get("fill_value", "zero"),
            prob=float(kwargs.get("prob", 1.0)),
            feature_key=feature_key,
            layout=op_layout,
        )
    if name == "spectrogram_time_roll":
        return SpectrogramTimeRollOp(
            max_shift=int(kwargs.get("max_shift", 0)),
            shift=kwargs.get("shift"),
            prob=float(kwargs.get("prob", 1.0)),
            feature_key=feature_key,
            layout=op_layout,
        )
    if name == "mel_bin_shift":
        return MelBinShiftOp(
            max_bins=int(kwargs.get("max_bins", 0)),
            shift=kwargs.get("shift"),
            zero_pad=bool(kwargs.get("zero_pad", True)),
            prob=float(kwargs.get("prob", 1.0)),
            feature_key=feature_key,
            layout=op_layout,
        )
    if name == "time_frequency_erasing":
        return TimeFrequencyErasingOp(
            max_time_width=kwargs.get("max_time_width"),
            max_freq_width=kwargs.get("max_freq_width"),
            fill_value=kwargs.get("fill_value", "zero"),
            prob=float(kwargs.get("prob", 1.0)),
            feature_key=feature_key,
            layout=op_layout,
        )
    if name == "random_eq":
        return RandomEQOp(
            num_bands=int(kwargs.get("num_bands", 1)),
            min_db=float(kwargs.get("min_db", -6.0)),
            max_db=float(kwargs.get("max_db", 6.0)),
            min_band_width=int(kwargs.get("min_band_width", 1)),
            max_band_width=kwargs.get("max_band_width"),
            prob=float(kwargs.get("prob", 1.0)),
            feature_key=feature_key,
            layout=op_layout,
        )
    if name == "passt_patchout":
        return Patchout(
            structured_frequency=int(
                kwargs.get("n_freq_patches", kwargs.get("structured_frequency", 0))
            ),
            structured_time=int(
                kwargs.get("n_time_patches", kwargs.get("structured_time", 0))
            ),
            unstructured=int(kwargs.get("n_patches", kwargs.get("unstructured", 0))),
            feature_key=str(kwargs.get("feature_key", feature_key)),
            layout=op_layout,
            debug=bool(kwargs.get("debug", False)),
        )
    raise ValueError(f"Unsupported acoustic device spectrogram augmentation: {name!r}")


def _build_ast_stage(
    preset: Any,
    *,
    mode: Literal["train", "eval"],
    has_view_axis: bool,
    apply_aug: bool,
    mixing_scope: MixingScope,
    data_shards: int,
) -> DeviceStage:
    frontend = _get_field(preset, "frontend")
    layout: AudioLayout = _get_field(preset, "layout", "btf")
    dtype: AudioDtype = _get_field(preset, "dtype", "float32")
    output_key = _get_field(preset, "output_key", None) or "features"
    static_shape = _get_field(preset, "static_shape", None)
    label_transform = _get_field(preset, "label_transform", None)

    ast_cfg = _ast_config_dict(preset)
    target_length = _resolve_ast_target_length(layout, static_shape, ast_cfg)
    mean = float(ast_cfg.get("mean", -4.2677393))
    std = float(ast_cfg.get("std", 4.5689974))
    freqm = int(ast_cfg.get("freqm", 0))
    timem = int(ast_cfg.get("timem", 0))
    noise = bool(ast_cfg.get("noise", False))
    mixup_prob = float(ast_cfg.get("mixup", 0.0))

    lt_mode = _get_field(label_transform, "mode", None)
    resolved_label_mode = label_mode_from_transform(label_transform)
    num_classes = num_classes_from_transform(label_transform)
    smoothing = float(_get_field(label_transform, "smoothing", 0.0))

    ops: list[DeviceOp] = []
    mixed_labels_handled = False

    # 1. Optional pre-STFT AST waveform mixing (is_stochastic=True -> blocks auto device_frontend cache).
    if (
        apply_aug
        and not has_view_axis
        and mixup_prob > 0.0
        and resolved_label_mode != "text"
    ):
        ast_label_mode: LabelMixMode = (
            resolved_label_mode
            if resolved_label_mode in ("single_label", "multi_label", "event_frames")
            else "multi_label"
        )
        ops.append(
            ASTMixWaveformsOp(
                mixup_prob=mixup_prob,
                alpha=10.0,
                label_mode=ast_label_mode,
                num_classes=num_classes,
                label_smoothing=smoothing,
                mixing_scope=mixing_scope,
                data_shards=data_shards,
            )
        )
        mixed_labels_handled = True

    # 2. Exact AST sequence: fbank -> pad/crop (device_frontend) -> specaugment -> normalize -> noise/roll.
    ops.append(
        ASTKaldiFbankOp(
            frontend=frontend,
            has_view_axis=has_view_axis,
            cutpoint=None,
        )
    )
    ops.append(
        ASTPadOrCropFbankOp(
            target_length=target_length,
            cutpoint="device_frontend",
        )
    )
    if apply_aug and not has_view_axis and (freqm > 0 or timem > 0):
        ops.append(ASTSpecAugmentOp(freqm=freqm, timem=timem))
    ops.append(ASTNormalizeFbankOp(mean=mean, std=std))
    if apply_aug and not has_view_axis and noise:
        ops.append(ASTAddNoiseAndRollOp())

    # 3. Final layout permutation, output_key remapping, dtype cast, and labels.
    ops.append(
        ConvertAudioLayoutOp(
            layout=layout,
            output_kind="features",
            input_key="features",
            output_key=output_key,
        )
    )
    if dtype != "float32":
        ops.append(CastAudioDtypeOp(dtype=dtype, keys=(output_key,)))
    if label_transform is not None and lt_mode != "text" and not mixed_labels_handled:
        ops.append(
            PrepareAudioLabelsOp.from_config(
                label_transform,
                apply_smoothing=apply_aug,
            )
        )

    return DeviceStage(tuple(ops))


def build_acoustic_device_stage(
    preset: Any,
    *,
    mode: Literal["train", "eval"] = "train",
    start_cutpoint: str | None = None,
    mixing_scope: MixingScope = "per_device",
    data_shards: int = 1,
) -> DeviceStage:
    """Compile a pure-JAX ``DeviceStage`` from a duck-typed ``AudioPreset``.

    Marks the post-frontend op (``ASTPadOrCropFbankOp`` for AST, or the frontend op for
    all other frontends) with ``cutpoint="device_frontend"`` emitting ``"features"`` before
    feature normalization, ``SpecAugment``, layout remapping (``output_key``), ``Patchout``,
    and post-frontend batch mixing. Pre-STFT ``WavMix`` / ``ASTMixWaveformsOp`` execute
    before the frontend with ``is_stochastic=True`` so ``CachePolicy(cutpoint="auto")``
    rejects ``"device_frontend"`` caching automatically when pre-STFT mixing is active.
    """
    if mode not in ("train", "eval"):
        raise ValueError(f"`mode` must be 'train' or 'eval', got {mode!r}.")
    if start_cutpoint not in _VALID_CUTPOINTS:
        raise ValueError(
            f"Unsupported `start_cutpoint`: {start_cutpoint!r}. "
            f"Expected one of {sorted(str(c) for c in _VALID_CUTPOINTS if c is not None)} or None."
        )
    if mixing_scope not in ("per_device", "global"):
        raise ValueError(
            f"Unsupported `mixing_scope`: {mixing_scope!r}. Expected 'per_device' or 'global'."
        )
    if (
        isinstance(data_shards, bool)
        or not isinstance(data_shards, int)
        or data_shards < 1
    ):
        raise ValueError(
            f"`data_shards` must be a positive integer, got {data_shards!r}."
        )

    frontend = _get_field(preset, "frontend", None)
    if frontend is None:
        raise ValueError("build_acoustic_device_stage requires preset.frontend")
    frontend_name = str(_get_field(frontend, "name"))

    has_view_axis = _has_multi_crop_eval_views(preset, mode)
    augment_eval = bool(_get_field(preset, "augment_eval", False))
    apply_aug = (mode == "train") or augment_eval

    if frontend_name == "ast_kaldi_fbank":
        full_stage = _build_ast_stage(
            preset,
            mode=mode,
            has_view_axis=has_view_axis,
            apply_aug=apply_aug,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )
        if start_cutpoint == "device_frontend":
            return full_stage.suffix_after("device_frontend")
        return full_stage

    output_kind: OutputKind = (
        "waveform" if frontend_name == "raw_waveform" else "features"
    )
    layout: AudioLayout = _get_field(
        preset, "layout", "bt" if output_kind == "waveform" else "btf"
    )
    dtype: AudioDtype = _get_field(preset, "dtype", "float32")
    resolved_output_key: str = _get_field(preset, "output_key", None) or (
        "waveform" if output_kind == "waveform" else "features"
    )
    label_transform = _get_field(preset, "label_transform", None)
    lt_mode = _get_field(label_transform, "mode", None)
    resolved_label_mode = label_mode_from_transform(label_transform) or "single_label"
    num_classes = num_classes_from_transform(label_transform)
    smoothing = float(_get_field(label_transform, "smoothing", 0.0))

    spec_specs, batch_specs = (
        _extract_device_aug_specs(preset) if apply_aug else ([], [])
    )
    pre_stft_wavmix_specs = [s for s in batch_specs if s["name"] == "wavmix"]
    post_frontend_batch_specs = [s for s in batch_specs if s["name"] != "wavmix"]
    pre_layout_spec_specs = [s for s in spec_specs if s["name"] != "passt_patchout"]
    patchout_specs = [s for s in spec_specs if s["name"] == "passt_patchout"]

    ops: list[DeviceOp] = []
    mixed_labels_handled = False
    remaining_smoothing = smoothing

    # 1. Pre-STFT WavMix (runs BEFORE frontend with is_stochastic=True).
    if apply_aug and not has_view_axis and lt_mode != "text":
        for spec in pre_stft_wavmix_specs:
            kwargs = _unwrap_spec_kwargs(spec)
            spec_label_mode: LabelMixMode = kwargs.get(
                "label_mode",
                resolved_label_mode
                if resolved_label_mode
                in ("single_label", "multi_label", "event_frames")
                else "single_label",
            )
            ops.append(
                WavMix(
                    alpha=float(kwargs.get("alpha", 0.8)),
                    prob=float(kwargs.get("prob", 1.0)),
                    label_mode=spec_label_mode,
                    num_classes=kwargs.get("num_classes", num_classes),
                    label_smoothing=float(
                        kwargs.get("label_smoothing", remaining_smoothing)
                    ),
                    bce_target=bool(kwargs.get("bce_target", False)),
                    keep_max_lambda=bool(kwargs.get("keep_max_lambda", True)),
                    mixing_scope=mixing_scope,
                    data_shards=data_shards,
                    input_key=str(kwargs.get("input_key", "waveform")),
                )
            )
            mixed_labels_handled = True
            remaining_smoothing = 0.0

    # 2. Frontend op tagged with cutpoint="device_frontend", emitting canonical "features".
    if frontend_name == "efficientat_logmel":
        ops.append(
            EfficientATLogMelOp(
                frontend=frontend,
                apply_norm=False,
                has_view_axis=has_view_axis,
                cutpoint="device_frontend",
            )
        )
    else:
        ops.append(
            AcousticFrontendOp(
                frontend=frontend,
                apply_norm=False,
                has_view_axis=has_view_axis,
                cutpoint="device_frontend",
            )
        )

    # 3. Post-cutpoint feature normalization (runs on canonical [B, T, F, C] or [B, T, C]).
    norm_cfg = _get_field(frontend, "norm", None)
    norm_kind = str(_get_field(norm_cfg, "kind", "none"))
    if norm_kind != "none":
        ops.append(
            FeatureNormalizationOp.from_config(
                norm_cfg,
                feature_key="features",
                output_kind=output_kind,
            )
        )

    # 4. Per-sample spectrogram augmentations on canonical [B, T, F, C] before layout permute.
    if apply_aug and not has_view_axis and output_kind == "features":
        for spec in pre_layout_spec_specs:
            ops.append(
                _build_spectrogram_op(spec, feature_key="features", layout="tfc")
            )

    # 5. Layout permutation and output_key remapping.
    ops.append(
        ConvertAudioLayoutOp(
            layout=layout,
            output_kind=output_kind,
            input_key="features",
            output_key=resolved_output_key,
        )
    )

    # 6. PaSST Patchout after layout conversion (handles structured + unstructured cleanly).
    if apply_aug and not has_view_axis and output_kind == "features":
        sample_layout = _BATCH_TO_SAMPLE_LAYOUT.get(layout, "tfc")
        for spec in patchout_specs:
            ops.append(
                _build_spectrogram_op(
                    spec,
                    feature_key=resolved_output_key,
                    layout=sample_layout,
                )
            )

    # 7. Post-frontend batch mixers (AudioMixup, AudioCutMix, BatchMixStyle).
    if apply_aug and not has_view_axis:
        for spec in post_frontend_batch_specs:
            name = str(spec["name"])
            kwargs = _unwrap_spec_kwargs(spec)
            target_key = str(kwargs.get("input_key", resolved_output_key))
            if name in ("mixup", "cutmix_spec"):
                if lt_mode == "text":
                    continue
                spec_label_mode = kwargs.get(
                    "label_mode",
                    resolved_label_mode
                    if resolved_label_mode
                    in ("single_label", "multi_label", "event_frames")
                    else "single_label",
                )
                spec_num_classes = kwargs.get("num_classes", num_classes)
                if name == "mixup":
                    ops.append(
                        AudioMixup(
                            alpha=float(kwargs.get("alpha", 0.8)),
                            prob=float(kwargs.get("prob", 1.0)),
                            label_mode=spec_label_mode,
                            num_classes=spec_num_classes,
                            label_smoothing=float(
                                kwargs.get("label_smoothing", remaining_smoothing)
                            ),
                            bce_target=bool(kwargs.get("bce_target", False)),
                            keep_max_lambda=bool(kwargs.get("keep_max_lambda", True)),
                            mixing_scope=mixing_scope,
                            data_shards=data_shards,
                            input_key=target_key,
                        )
                    )
                else:
                    if output_kind != "features":
                        raise ValueError("CutMixSpec only supports spectrogram inputs.")
                    ops.append(
                        AudioCutMix(
                            alpha=float(kwargs.get("alpha", 1.0)),
                            prob=float(kwargs.get("prob", 1.0)),
                            axes=kwargs.get("axes", "time_frequency"),
                            label_mode=spec_label_mode,
                            num_classes=spec_num_classes,
                            label_smoothing=float(
                                kwargs.get("label_smoothing", remaining_smoothing)
                            ),
                            bce_target=bool(kwargs.get("bce_target", False)),
                            keep_max_lambda=bool(kwargs.get("keep_max_lambda", True)),
                            layout=kwargs.get("layout", layout),
                            mixing_scope=mixing_scope,
                            data_shards=data_shards,
                            input_key=target_key,
                        )
                    )
                mixed_labels_handled = True
                remaining_smoothing = 0.0
            elif name in ("batch_mixstyle", "frequency_mixstyle"):
                if output_kind != "features":
                    raise ValueError("Batch MixStyle only supports spectrogram inputs.")
                default_mix = "frequency" if name == "frequency_mixstyle" else "global"
                ops.append(
                    BatchMixStyle(
                        alpha=float(kwargs.get("alpha", 0.1)),
                        prob=float(kwargs.get("prob", 1.0)),
                        mix=kwargs.get("mix", default_mix),
                        layout=kwargs.get("layout", layout),
                        eps=float(kwargs.get("eps", 1e-6)),
                        mixing_scope=mixing_scope,
                        data_shards=data_shards,
                        input_key=target_key,
                    )
                )
            else:
                raise ValueError(f"Unsupported acoustic batch augmentation: {name!r}")

    # 8. Final dtype cast and label preparation.
    if dtype != "float32":
        ops.append(CastAudioDtypeOp(dtype=dtype, keys=(resolved_output_key,)))
    if label_transform is not None and lt_mode != "text" and not mixed_labels_handled:
        ops.append(
            PrepareAudioLabelsOp.from_config(
                label_transform,
                apply_smoothing=apply_aug,
            )
        )

    full_stage = DeviceStage(tuple(ops))
    if start_cutpoint == "device_frontend":
        return full_stage.suffix_after("device_frontend")
    return full_stage


__all__ = [
    "build_acoustic_device_stage",
]
