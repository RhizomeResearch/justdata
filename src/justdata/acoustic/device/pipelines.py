"""DeviceStage compiler for duck-typed ``AudioPreset`` specifications."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, cast, get_args

from justdata.acoustic.configs import (
    _ast_config_dict,
    _extract_device_aug_specs,
    _resolve_ast_target_length,
    _resolve_static_segment_views,
    _unwrap_spec_kwargs,
    _validate_acoustic_compile_args,
)
from justdata.acoustic.device.augment.batch import (
    AudioCutMix,
    AudioMixup,
    BatchMixStyle,
    WavMix,
)
from justdata.acoustic.device.augment.patchout import Patchout
from justdata.acoustic.device.augment.spectrogram import (
    EqualizerDomain,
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
from justdata.acoustic.presets import AST_RECIPE_CONFIGS
from justdata.core.protocols import DeviceOp, PipelineMode
from justdata.core.specs import get_config_field as _get_field
from justdata.jax.mixing import MixingScope
from justdata.jax.stages import DeviceStage

_BATCH_TO_SAMPLE_LAYOUT: dict[str, SpectrogramLayout] = {
    "btf": "tf",
    "bft": "ft",
    "btfc": "tfc",
    "bcft": "cft",
}


def _resolve_label_mixer_common(
    kwargs: Mapping[str, Any],
    *,
    default_alpha: float,
    resolved_label_mode: str,
    num_classes: int | None,
    remaining_smoothing: float,
    mixing_scope: MixingScope,
    data_shards: int,
) -> dict[str, Any] | None:
    prob = float(kwargs.get("prob", 1.0))
    # An inert mixer must not take over label preparation or smoothing.
    if prob <= 0.0:
        return None
    spec_label_mode: LabelMixMode = kwargs.get(
        "label_mode",
        resolved_label_mode
        if resolved_label_mode in get_args(LabelMixMode)
        else "single_label",
    )
    return {
        "alpha": float(kwargs.get("alpha", default_alpha)),
        "prob": prob,
        "label_mode": spec_label_mode,
        "num_classes": kwargs.get("num_classes", num_classes),
        "label_smoothing": float(kwargs.get("label_smoothing", remaining_smoothing)),
        "bce_target": bool(kwargs.get("bce_target", False)),
        "keep_max_lambda": bool(kwargs.get("keep_max_lambda", True)),
        "mixing_scope": mixing_scope,
        "data_shards": data_shards,
    }


def _build_spectrogram_op(
    spec: Mapping[str, Any],
    *,
    feature_key: str,
    layout: SpectrogramLayout,
) -> DeviceOp:
    name = str(spec["name"])
    kwargs = _unwrap_spec_kwargs(spec)
    # build_acoustic_device_stage rejects a layout override on every op but Patchout.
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


# A ``g`` dB signal gain multiplies ``|STFT| ** power`` features by ``10 ** (g * power / 20)``,
# shifting their logarithm by ``g * power / 20`` decades; these are feature units per decade.
_LOG_UNITS_PER_DECADE: dict[str, float] = {
    "log": math.log(10.0),
    "log10": 1.0,
    "db": 10.0,
}
_LOG_FEATURE_FRONTENDS = frozenset({"logmel", "kaldi_fbank", "efficientat_logmel"})
_LINEAR_FEATURE_FRONTENDS = frozenset({"stft_magnitude", "mel_power"})


def _random_eq_scale(frontend: Any) -> tuple[EqualizerDomain, float]:
    """Return how ``random_eq`` maps a dB gain onto this frontend's unnormalized features."""
    name = str(_get_field(frontend, "name"))
    power = float(_get_field(_get_field(frontend, "stft", None), "power", 2.0))
    decades_per_db = power / 20.0
    if name in _LINEAR_FEATURE_FRONTENDS:
        return "linear", decades_per_db * math.log(10.0)
    log_kind = str(_get_field(_get_field(frontend, "log", None), "kind", "log"))
    if name in _LOG_FEATURE_FRONTENDS and log_kind in _LOG_UNITS_PER_DECADE:
        return "log", decades_per_db * _LOG_UNITS_PER_DECADE[log_kind]
    raise ValueError(
        "random_eq applies a fixed dB gain per frequency band, which has no exact "
        f"equivalent on frontend {name!r} with log kind {log_kind!r}; use a "
        f"{sorted(_LOG_FEATURE_FRONTENDS | _LINEAR_FEATURE_FRONTENDS)} frontend "
        f"with log kind in {sorted(_LOG_UNITS_PER_DECADE)}."
    )


def _build_random_eq_op(spec: Mapping[str, Any], frontend: Any) -> RandomEQOp:
    kwargs = _unwrap_spec_kwargs(spec)
    domain, units_per_db = _random_eq_scale(frontend)
    return RandomEQOp(
        num_bands=int(kwargs.get("num_bands", 1)),
        min_db=float(kwargs.get("min_db", -6.0)),
        max_db=float(kwargs.get("max_db", 6.0)),
        min_band_width=int(kwargs.get("min_band_width", 1)),
        max_band_width=kwargs.get("max_band_width"),
        prob=float(kwargs.get("prob", 1.0)),
        feature_key="features",
        layout="tfc",
        domain=domain,
        units_per_db=units_per_db,
    )


def _build_ast_stage(
    preset: Any,
    *,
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
    mean = float(ast_cfg.get("mean", AST_RECIPE_CONFIGS["audioset"]["mean"]))
    std = float(ast_cfg.get("std", AST_RECIPE_CONFIGS["audioset"]["std"]))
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
            cast(LabelMixMode, resolved_label_mode)
            if resolved_label_mode in get_args(LabelMixMode)
            else "multi_label"
        )
        ops.append(
            ASTMixWaveformsOp(
                mixup_prob=mixup_prob,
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
                apply_smoothing=apply_aug and not has_view_axis,
            )
        )

    return DeviceStage(tuple(ops))


def build_acoustic_device_stage(
    preset: Any,
    *,
    mode: PipelineMode = "train",
    start_cutpoint: str | None = None,
    mixing_scope: MixingScope = "per_device",
    data_shards: int = 1,
) -> DeviceStage:
    """Compile a pure-JAX ``DeviceStage`` from a duck-typed ``AudioPreset``.

    Marks the post-frontend op (``ASTPadOrCropFbankOp`` for AST, or the frontend op for
    all other frontends) with ``cutpoint="device_frontend"`` emitting ``"features"`` before
    feature normalization, ``SpecAugment``, layout remapping (``output_key``), ``Patchout``,
    and post-frontend batch mixing. ``random_eq`` runs between the frontend and feature
    normalization, where a dB gain maps exactly onto the features. Pre-STFT ``WavMix`` /
    ``ASTMixWaveformsOp`` execute before the frontend with ``is_stochastic=True`` so
    ``CachePolicy(cutpoint="auto")`` rejects ``"device_frontend"`` caching automatically
    when pre-STFT mixing is active.
    """
    _validate_acoustic_compile_args(mode, start_cutpoint, mixing_scope, data_shards)

    frontend = _get_field(preset, "frontend", None)
    if frontend is None:
        raise ValueError("build_acoustic_device_stage requires preset.frontend")
    frontend_name = str(_get_field(frontend, "name"))

    # Validated in every mode so a spec the selected branch cannot run fails at compile
    # time instead of being dropped from both the train and eval stages.
    declared_spec_specs, declared_batch_specs = _extract_device_aug_specs(preset)
    if frontend_name == "ast_kaldi_fbank" and (
        declared_spec_specs or declared_batch_specs
    ):
        raise ValueError(
            "AST presets configure device augmentation only through "
            "train_augment['ast'] keys ('freqm', 'timem', 'noise', 'mixup'); got "
            f"{sorted(str(s['name']) for s in declared_spec_specs + declared_batch_specs)}."
        )
    if frontend_name == "raw_waveform" and declared_spec_specs:
        raise ValueError(
            "Spectrogram augmentations and Patchout only support spectrogram inputs; "
            f"got {sorted(str(s['name']) for s in declared_spec_specs)} on frontend "
            f"{frontend_name!r}."
        )
    # Every spectrogram op except Patchout runs on the canonical "features" tensor before
    # ConvertAudioLayoutOp, so a layout or key written for the preset's output would read
    # the wrong axes or tensor. layout=None stays valid: it infers "tfc" from the rank-3
    # per-sample canonical features.
    for spec in declared_spec_specs:
        if spec["name"] == "passt_patchout":
            continue
        kwargs = _unwrap_spec_kwargs(spec)
        for field, accepted in (
            ("layout", ("tfc", None)),
            ("feature_key", ("features",)),
        ):
            canonical = accepted[0]
            if kwargs.get(field, canonical) not in accepted:
                raise ValueError(
                    f"Spectrogram augmentation {spec['name']!r} runs on the canonical "
                    f"{canonical!r} features before the layout conversion; it does not "
                    f"accept {field}={kwargs[field]!r}."
                )
        if spec["name"] == "random_eq":
            derived = sorted({"domain", "units_per_db"} & kwargs.keys())
            if derived:
                raise ValueError(
                    "random_eq derives domain and units_per_db from the frontend; "
                    f"remove {derived}."
                )
            _random_eq_scale(frontend)

    has_view_axis = (
        _resolve_static_segment_views(_get_field(preset, "segment", None), mode=mode)
        is not None
    )
    augment_eval = bool(_get_field(preset, "augment_eval", False))
    apply_aug = (mode == "train") or augment_eval

    if frontend_name == "ast_kaldi_fbank":
        full_stage = _build_ast_stage(
            preset,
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
        (declared_spec_specs, declared_batch_specs) if apply_aug else ([], [])
    )
    pre_stft_wavmix_specs = [s for s in batch_specs if s["name"] == "wavmix"]
    post_frontend_batch_specs = [s for s in batch_specs if s["name"] != "wavmix"]
    random_eq_specs = [s for s in spec_specs if s["name"] == "random_eq"]
    pre_layout_spec_specs = [
        s for s in spec_specs if s["name"] not in ("passt_patchout", "random_eq")
    ]
    patchout_specs = [s for s in spec_specs if s["name"] == "passt_patchout"]

    ops: list[DeviceOp] = []
    mixed_labels_handled = False
    remaining_smoothing = smoothing

    # 1. Pre-STFT WavMix (runs BEFORE frontend with is_stochastic=True).
    if apply_aug and not has_view_axis and lt_mode != "text":
        for spec in pre_stft_wavmix_specs:
            kwargs = _unwrap_spec_kwargs(spec)
            common = _resolve_label_mixer_common(
                kwargs,
                default_alpha=0.8,
                resolved_label_mode=resolved_label_mode,
                num_classes=num_classes,
                remaining_smoothing=remaining_smoothing,
                mixing_scope=mixing_scope,
                data_shards=data_shards,
            )
            if common is None:
                continue
            ops.append(
                WavMix(**common, input_key=str(kwargs.get("input_key", "waveform")))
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

    # 3. Random EQ on unnormalized features, whose dB scale the frontend fixes.
    if apply_aug and not has_view_axis:
        for spec in random_eq_specs:
            ops.append(_build_random_eq_op(spec, frontend))

    # 4. Post-cutpoint feature normalization (runs on canonical [B, T, F, C] or [B, T, C]).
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

    # 5. Per-sample spectrogram augmentations on canonical [B, T, F, C] before layout permute.
    if apply_aug and not has_view_axis:
        for spec in pre_layout_spec_specs:
            ops.append(
                _build_spectrogram_op(spec, feature_key="features", layout="tfc")
            )

    # 6. Layout permutation and output_key remapping.
    ops.append(
        ConvertAudioLayoutOp(
            layout=layout,
            output_kind=output_kind,
            input_key="features",
            output_key=resolved_output_key,
        )
    )

    # 7. PaSST Patchout after layout conversion (handles structured + unstructured cleanly).
    if apply_aug and not has_view_axis:
        sample_layout = _BATCH_TO_SAMPLE_LAYOUT.get(layout, "tfc")
        for spec in patchout_specs:
            ops.append(
                _build_spectrogram_op(
                    spec,
                    feature_key=resolved_output_key,
                    layout=sample_layout,
                )
            )

    # 8. Post-frontend batch mixers (AudioMixup, AudioCutMix, BatchMixStyle).
    if apply_aug and not has_view_axis:
        for spec in post_frontend_batch_specs:
            name = str(spec["name"])
            kwargs = _unwrap_spec_kwargs(spec)
            target_key = str(kwargs.get("input_key", resolved_output_key))
            if name in ("mixup", "cutmix_spec"):
                if lt_mode == "text":
                    continue
                if name == "cutmix_spec" and output_kind != "features":
                    raise ValueError("CutMixSpec only supports spectrogram inputs.")
                common = _resolve_label_mixer_common(
                    kwargs,
                    default_alpha=0.8 if name == "mixup" else 1.0,
                    resolved_label_mode=resolved_label_mode,
                    num_classes=num_classes,
                    remaining_smoothing=remaining_smoothing,
                    mixing_scope=mixing_scope,
                    data_shards=data_shards,
                )
                if common is None:
                    continue
                if name == "mixup":
                    ops.append(AudioMixup(**common, input_key=target_key))
                else:
                    ops.append(
                        AudioCutMix(
                            **common,
                            axes=kwargs.get("axes", "time_frequency"),
                            layout=kwargs.get("layout", layout),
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

    # 9. Final dtype cast and label preparation.
    if dtype != "float32":
        ops.append(CastAudioDtypeOp(dtype=dtype, keys=(resolved_output_key,)))
    if label_transform is not None and lt_mode != "text" and not mixed_labels_handled:
        ops.append(
            PrepareAudioLabelsOp.from_config(
                label_transform,
                apply_smoothing=apply_aug and not has_view_axis,
            )
        )

    full_stage = DeviceStage(tuple(ops))
    if start_cutpoint == "device_frontend":
        return full_stage.suffix_after("device_frontend")
    return full_stage


__all__ = [
    "build_acoustic_device_stage",
]
