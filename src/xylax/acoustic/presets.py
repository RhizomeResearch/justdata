"""JAX-free acoustic model-family builders and built-in ``PRESET_REGISTRY`` registrations."""

from __future__ import annotations

from typing import Any, TypedDict

from xylax.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    DurationPolicy,
    FeatureNormConfig,
    FrontendConfig,
    LabelTransformConfig,
    LabelTransformMode,
    LogCompressionConfig,
    MelConfig,
    SegmentPadMode,
    SegmentStrategyConfig,
    STFTConfig,
)
from xylax.acoustic.schema import (
    AST_MIX_LABEL as AST_MIX_LABEL,
    AST_MIX_LAMBDA as AST_MIX_LAMBDA,
    AST_MIX_WAVEFORM as AST_MIX_WAVEFORM,
)
from xylax.core.registry import PRESET_REGISTRY

DCASE_CLASSES: tuple[str, ...] = (
    "airport",
    "shopping_mall",
    "metro_station",
    "street_pedestrian",
    "public_square",
    "street_traffic",
    "tram",
    "bus",
    "metro",
    "park",
)

AST_REFERENCE_COMMIT = "31088be8a3f6ef96416145c4b8d43c81f99eba7a"
SPEECH_COMMANDS_35 = (
    "backward", "follow", "five", "bed", "zero", "on", "learn", "two", "house",
    "tree", "dog", "stop", "seven", "eight", "down", "six", "forward", "cat",
    "right", "visual", "four", "wow", "no", "nine", "off", "three", "left",
    "marvin", "yes", "up", "sheila", "happy", "bird", "go", "one",
)  # fmt: skip


class _ASTRecipe(TypedDict):
    target_length: int
    freqm: int
    timem: int
    mixup: float
    mean: float
    std: float
    noise: bool
    input_duration: float
    num_classes: int


AST_RECIPE_CONFIGS: dict[str, _ASTRecipe] = {
    "audioset": {
        "target_length": 1024,
        "freqm": 48,
        "timem": 192,
        "mixup": 0.5,
        "mean": -4.2677393,
        "std": 4.5689974,
        "noise": False,
        "input_duration": 10.0,
        "num_classes": 527,
    },
    "esc50": {
        "target_length": 512,
        "freqm": 24,
        "timem": 96,
        "mixup": 0.0,
        "mean": -6.6268077,
        "std": 5.358466,
        "noise": False,
        "input_duration": 5.0,
        "num_classes": 50,
    },
    "speechcommands": {
        "target_length": 128,
        "freqm": 48,
        "timem": 48,
        "mixup": 0.6,
        "mean": -6.845978,
        "std": 5.5654526,
        "noise": True,
        "input_duration": 1.0,
        "num_classes": 35,
    },
}

PATCH_GRID: dict[str, int] = {
    "input_fdim": 128,
    "input_tdim": 998,
    "fstride": 10,
    "tstride": 10,
}

PATCHOUT: dict[str, int] = {
    "structured_frequency": 4,
    "structured_time": 40,
    "unstructured": 0,
}


def _dcase_label_transform() -> LabelTransformConfig:
    return LabelTransformConfig(
        mode="index",
        num_classes=len(DCASE_CLASSES),
        class_names=DCASE_CLASSES,
    )


def _audioset_label_transform() -> LabelTransformConfig:
    return LabelTransformConfig(mode="multi_hot", num_classes=527)


def _segment(
    duration: float,
    *,
    duration_policy: DurationPolicy = "none",
) -> SegmentStrategyConfig:
    return SegmentStrategyConfig(
        clip_duration=duration,
        train_mode="random_crop",
        eval_mode="center_crop",
        pad_mode="zero",
        pad_position="right",
        duration_policy=duration_policy,
    )


def _dcase_10s_segment_and_metadata(
    base_metadata: dict[str, Any],
    *,
    duration_policy: DurationPolicy,
    pad_mode: SegmentPadMode,
) -> tuple[SegmentStrategyConfig, dict[str, Any]]:
    metadata = dict(base_metadata)
    metadata["model_input_duration"] = 10.0
    segment = SegmentStrategyConfig(
        clip_duration=10.0,
        train_mode="pad_or_crop",
        eval_mode="center_crop",
        pad_mode=pad_mode,
        pad_position="right",
        duration_policy=duration_policy,
    )
    return segment, metadata


def _preprocess(sample_rate: int) -> AudioPreprocessConfig:
    return AudioPreprocessConfig(
        target_sample_rate=sample_rate,
        resampler="soxr",
        channel_strategy="mono_mean",
        normalize_waveform="none",
    )


def _label(
    mode: LabelTransformMode, num_classes: int | None = None
) -> LabelTransformConfig:
    return LabelTransformConfig(mode=mode, num_classes=num_classes)


# ---------------------------------------------------------------------------
# FrontendConfig builders (5)
# ---------------------------------------------------------------------------


def ast_frontend(num_mel_bins: int = 128) -> FrontendConfig:
    return FrontendConfig(
        name="ast_kaldi_fbank",
        stft=STFTConfig(
            sample_rate=16000,
            n_fft=512,
            win_length=400,
            hop_length=160,
            window="hann",
            window_periodic=False,
            center=False,
            power=2.0,
        ),
        mel=MelConfig(
            n_mels=num_mel_bins,
            f_min=20.0,
            f_max=None,
            mel_scale="htk",
            mel_norm="none",
            filterbank_impl="kaldi_compatible",
        ),
        log=LogCompressionConfig(kind="log"),
    )


def ced_frontend() -> FrontendConfig:
    return FrontendConfig(
        name="logmel",
        stft=STFTConfig(
            sample_rate=16000,
            n_fft=512,
            win_length=512,
            hop_length=160,
            window="hann",
            center=True,
            power=2.0,
        ),
        mel=MelConfig(
            n_mels=64,
            f_min=0.0,
            f_max=8000.0,
            mel_scale="htk",
            mel_norm="none",
            filterbank_impl="torchaudio",
        ),
        log=LogCompressionConfig(kind="db", top_db=120.0),
    )


def efficientat_frontend() -> FrontendConfig:
    return FrontendConfig(
        name="efficientat_logmel",
        stft=STFTConfig(
            sample_rate=32000,
            n_fft=1024,
            win_length=800,
            hop_length=320,
            window="hann",
            window_periodic=False,
            center=True,
            power=2.0,
            normalized=False,
        ),
        mel=MelConfig(
            n_mels=128,
            f_min=0.0,
            f_max=15000.0,
            mel_scale="htk",
            mel_norm="none",
            filterbank_impl="efficientat_kaldi",
        ),
        log=LogCompressionConfig(kind="log", log_offset=1e-5),
        norm=FeatureNormConfig(kind="affine", scale=0.2, bias=0.9),
    )


def panns_frontend(
    *,
    sample_rate: int,
    window_size: int,
    hop_size: int,
    mel_bins: int,
    fmin: float,
    fmax: float,
) -> FrontendConfig:
    return FrontendConfig(
        name="logmel",
        stft=STFTConfig(
            sample_rate=sample_rate,
            n_fft=window_size,
            win_length=window_size,
            hop_length=hop_size,
            center=True,
            power=2.0,
        ),
        mel=MelConfig(
            n_mels=mel_bins,
            f_min=fmin,
            f_max=fmax,
            mel_scale="slaney",
            mel_norm="slaney",
            filterbank_impl="slaney",
        ),
        log=LogCompressionConfig(kind="db"),
    )


def passt_frontend() -> FrontendConfig:
    return efficientat_frontend()


# ---------------------------------------------------------------------------
# AST AudioPreset builders (3)
# ---------------------------------------------------------------------------


def _ast_metadata(recipe_name: str) -> dict[str, Any]:
    recipe = AST_RECIPE_CONFIGS[recipe_name]
    return {
        "preset_version": 2,
        "model_family": "ast",
        "recipe": recipe_name,
        "frontend_contract": "ast-kaldi-fbank-v1",
        "compatibility_status": "frontend_golden",
        "reference_repo": "YuanGongND/ast",
        "reference_commit": AST_REFERENCE_COMMIT,
        "ast": {
            key: recipe[key]
            for key in (
                "target_length",
                "freqm",
                "timem",
                "mixup",
                "mean",
                "std",
                "noise",
            )
        },
    }


def _ast_recipe_preset(name: str, recipe_name: str) -> AudioPreset:
    recipe = AST_RECIPE_CONFIGS[recipe_name]
    metadata = _ast_metadata(recipe_name)
    return AudioPreset(
        name=name,
        input_duration=recipe["input_duration"],
        target_sample_rate=16000,
        preprocess=_preprocess(16000),
        segment=SegmentStrategyConfig(
            clip_duration=recipe["input_duration"],
            train_mode="full",
            eval_mode="full",
            pad_mode="zero",
            pad_position="right",
        ),
        frontend=ast_frontend(),
        label_transform=LabelTransformConfig(
            mode="multi_hot",
            num_classes=recipe["num_classes"],
            class_names=SPEECH_COMMANDS_35 if recipe_name == "speechcommands" else None,
        ),
        layout="btf",
        static_shape=(recipe["target_length"], 128),
        train_augment={"ast": dict(metadata["ast"])},
        metadata=metadata,
    )


def ast_audioset_16k_10s_fbank128() -> AudioPreset:
    return _ast_recipe_preset("ast_audioset_16k_10s_fbank128", "audioset")


def ast_esc50_16k_5s_fbank128() -> AudioPreset:
    return _ast_recipe_preset("ast_esc50_16k_5s_fbank128", "esc50")


def ast_speechcommands_16k_1s_fbank128() -> AudioPreset:
    return _ast_recipe_preset("ast_speechcommands_16k_1s_fbank128", "speechcommands")


# ---------------------------------------------------------------------------
# CED AudioPreset builders (5)
# ---------------------------------------------------------------------------


def _ced_metadata(
    model_size: str, *, source_duration: float | None = None
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "preset_version": 2,
        "model_family": "ced",
        "model_size": model_size,
        "frontend_contract": "ced-hf-melspectrogram-v2",
        "compatibility_status": "frontend_golden",
    }
    if source_duration is not None:
        metadata["source_duration"] = source_duration
    return metadata


def _ced_preset(
    *,
    name: str,
    model_size: str,
    input_duration: float,
    segment: SegmentStrategyConfig,
    label_transform: LabelTransformConfig,
    metadata: dict[str, Any] | None = None,
) -> AudioPreset:
    return AudioPreset(
        name=name,
        input_duration=input_duration,
        target_sample_rate=16000,
        preprocess=_preprocess(16000),
        segment=segment,
        frontend=ced_frontend(),
        layout="btf",
        label_transform=label_transform,
        metadata=metadata or _ced_metadata(model_size),
    )


def _ced_audioset_preset(name: str, model_size: str) -> AudioPreset:
    return _ced_preset(
        name=name,
        model_size=model_size,
        input_duration=10.0,
        segment=_segment(10.0),
        label_transform=_audioset_label_transform(),
    )


def ced_tiny_16k_logmel64() -> AudioPreset:
    return _ced_audioset_preset("ced_tiny_16k_logmel64", "tiny")


def ced_mini_16k_logmel64() -> AudioPreset:
    return _ced_audioset_preset("ced_mini_16k_logmel64", "mini")


def ced_small_16k_logmel64() -> AudioPreset:
    return _ced_audioset_preset("ced_small_16k_logmel64", "small")


def ced_base_16k_logmel64() -> AudioPreset:
    return _ced_audioset_preset("ced_base_16k_logmel64", "base")


def dcase2025_task1_ced_16k_1s() -> AudioPreset:
    return _ced_preset(
        name="dcase2025_task1_ced_16k_1s",
        model_size="base",
        input_duration=1.0,
        segment=_segment(1.0, duration_policy="keep_1s"),
        label_transform=_dcase_label_transform(),
        metadata=_ced_metadata("base", source_duration=1.0),
    )


# ---------------------------------------------------------------------------
# EfficientAT / DyMN AudioPreset builders (6)
# ---------------------------------------------------------------------------


def _efficientat_metadata(
    model_family: str, *, source_duration: float | None = None
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "preset_version": 2,
        "model_family": model_family,
        "frontend_contract": "efficientat-logmel-v1",
        "compatibility_status": "frontend_golden",
    }
    if source_duration is not None:
        metadata["source_duration"] = source_duration
    return metadata


def _efficientat_preset(
    *,
    name: str,
    model_family: str,
    input_duration: float,
    segment: SegmentStrategyConfig,
    label_transform: LabelTransformConfig,
    metadata: dict[str, Any] | None = None,
) -> AudioPreset:
    return AudioPreset(
        name=name,
        input_duration=input_duration,
        target_sample_rate=32000,
        preprocess=_preprocess(32000),
        segment=segment,
        frontend=efficientat_frontend(),
        layout="bcft",
        static_shape=(1, 128, round(input_duration * 100)),
        label_transform=label_transform,
        metadata=metadata or _efficientat_metadata(model_family),
    )


def efficientat_32k_10s_logmel128() -> AudioPreset:
    return _efficientat_preset(
        name="efficientat_32k_10s_logmel128",
        model_family="efficientat",
        input_duration=10.0,
        segment=_segment(10.0),
        label_transform=_audioset_label_transform(),
    )


def dymn_32k_10s_logmel128() -> AudioPreset:
    return _efficientat_preset(
        name="dymn_32k_10s_logmel128",
        model_family="dymn",
        input_duration=10.0,
        segment=_segment(10.0),
        label_transform=_audioset_label_transform(),
    )


def _efficientat_dcase_keep_1s(name: str, model_family: str) -> AudioPreset:
    return _efficientat_preset(
        name=name,
        model_family=model_family,
        input_duration=1.0,
        segment=_segment(1.0, duration_policy="keep_1s"),
        label_transform=_dcase_label_transform(),
        metadata=_efficientat_metadata(model_family, source_duration=1.0),
    )


def dcase2025_task1_efficientat_32k_1s() -> AudioPreset:
    return _efficientat_dcase_keep_1s(
        "dcase2025_task1_efficientat_32k_1s",
        "efficientat",
    )


def dcase2025_task1_dymn_32k_1s() -> AudioPreset:
    return _efficientat_dcase_keep_1s(
        "dcase2025_task1_dymn_32k_1s",
        "dymn",
    )


def _efficientat_dcase_10s(
    name: str, *, duration_policy: DurationPolicy, pad_mode: SegmentPadMode
) -> AudioPreset:
    segment, metadata = _dcase_10s_segment_and_metadata(
        _efficientat_metadata("efficientat", source_duration=1.0),
        duration_policy=duration_policy,
        pad_mode=pad_mode,
    )
    return _efficientat_preset(
        name=name,
        model_family="efficientat",
        input_duration=10.0,
        segment=segment,
        label_transform=_dcase_label_transform(),
        metadata=metadata,
    )


def dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s() -> AudioPreset:
    return _efficientat_dcase_10s(
        "dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s",
        duration_policy="pad_to_model_duration",
        pad_mode="zero",
    )


def dcase2025_task1_efficientat_32k_1s_repeat_to_10s() -> AudioPreset:
    return _efficientat_dcase_10s(
        "dcase2025_task1_efficientat_32k_1s_repeat_to_10s",
        duration_policy="repeat_pad_to_model_duration",
        pad_mode="repeat",
    )


# ---------------------------------------------------------------------------
# PANNs AudioPreset builders (2)
# ---------------------------------------------------------------------------


def _panns_preset(
    *,
    name: str,
    sample_rate: int,
    frontend: FrontendConfig,
) -> AudioPreset:
    return AudioPreset(
        name=name,
        input_duration=10.0,
        target_sample_rate=sample_rate,
        preprocess=_preprocess(sample_rate),
        segment=_segment(10.0),
        frontend=frontend,
        layout="btf",
        label_transform=_audioset_label_transform(),
        metadata={
            "preset_version": 2,
            "model_family": "panns",
            "model_name": "cnn14",
            "frontend_contract": "panns-cnn14-logmel-v1",
            "compatibility_status": "frontend_golden",
        },
    )


def panns_cnn14_32k_10s_logmel64() -> AudioPreset:
    return _panns_preset(
        name="panns_cnn14_32k_10s_logmel64",
        sample_rate=32000,
        frontend=panns_frontend(
            sample_rate=32000,
            window_size=1024,
            hop_size=320,
            mel_bins=64,
            fmin=50.0,
            fmax=14000.0,
        ),
    )


def panns_cnn14_16k_10s_logmel64() -> AudioPreset:
    return _panns_preset(
        name="panns_cnn14_16k_10s_logmel64",
        sample_rate=16000,
        frontend=panns_frontend(
            sample_rate=16000,
            window_size=512,
            hop_size=160,
            mel_bins=64,
            fmin=50.0,
            fmax=8000.0,
        ),
    )


# ---------------------------------------------------------------------------
# PaSST AudioPreset builders (4)
# ---------------------------------------------------------------------------


def _passt_metadata(*, source_duration: float | None = None) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "preset_version": 2,
        "model_family": "passt",
        "frontend_contract": "passt-logmel-v1",
        "compatibility_status": "frontend_golden",
        "patch_grid": dict(PATCH_GRID),
    }
    if source_duration is not None:
        metadata["source_duration"] = source_duration
    return metadata


def _passt_preset(
    *,
    name: str,
    input_duration: float,
    segment: SegmentStrategyConfig,
    label_transform: LabelTransformConfig,
    metadata: dict[str, Any] | None = None,
) -> AudioPreset:
    return AudioPreset(
        name=name,
        input_duration=input_duration,
        target_sample_rate=32000,
        preprocess=_preprocess(32000),
        segment=segment,
        frontend=passt_frontend(),
        layout="bcft",
        static_shape=(1, 128, round(input_duration * 100)),
        label_transform=label_transform,
        metadata=metadata or _passt_metadata(),
    )


def passt_32k_10s_logmel128() -> AudioPreset:
    return _passt_preset(
        name="passt_32k_10s_logmel128",
        input_duration=10.0,
        segment=_segment(10.0),
        label_transform=_audioset_label_transform(),
    )


def dcase2025_task1_passt_32k_1s() -> AudioPreset:
    return _passt_preset(
        name="dcase2025_task1_passt_32k_1s",
        input_duration=1.0,
        segment=_segment(1.0, duration_policy="keep_1s"),
        label_transform=_dcase_label_transform(),
        metadata=_passt_metadata(source_duration=1.0),
    )


def _passt_dcase_10s(
    name: str, *, duration_policy: DurationPolicy, pad_mode: SegmentPadMode
) -> AudioPreset:
    segment, metadata = _dcase_10s_segment_and_metadata(
        _passt_metadata(source_duration=1.0),
        duration_policy=duration_policy,
        pad_mode=pad_mode,
    )
    return _passt_preset(
        name=name,
        input_duration=10.0,
        segment=segment,
        label_transform=_dcase_label_transform(),
        metadata=metadata,
    )


def dcase2025_task1_passt_32k_1s_zero_pad_to_10s() -> AudioPreset:
    return _passt_dcase_10s(
        "dcase2025_task1_passt_32k_1s_zero_pad_to_10s",
        duration_policy="pad_to_model_duration",
        pad_mode="zero",
    )


def dcase2025_task1_passt_32k_1s_repeat_to_10s() -> AudioPreset:
    return _passt_dcase_10s(
        "dcase2025_task1_passt_32k_1s_repeat_to_10s",
        duration_policy="repeat_pad_to_model_duration",
        pad_mode="repeat",
    )


# ---------------------------------------------------------------------------
# Generic & DCASE native built-in presets (7)
# ---------------------------------------------------------------------------


def _logmel_frontend(
    *,
    sample_rate: int,
    n_fft: int,
    win_length: int,
    hop_length: int,
    n_mels: int,
    f_max: float,
) -> FrontendConfig:
    return FrontendConfig(
        name="logmel",
        stft=STFTConfig(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            center=True,
            power=2.0,
        ),
        mel=MelConfig(
            n_mels=n_mels,
            f_min=0.0,
            f_max=f_max,
            mel_scale="htk",
            mel_norm="none",
            filterbank_impl="kaldi_compatible",
        ),
        log=LogCompressionConfig(kind="log"),
    )


def _audio_default_16k_waveform() -> AudioPreset:
    return AudioPreset(
        name="audio_default_16k_waveform",
        input_duration=1.0,
        target_sample_rate=16000,
        preprocess=_preprocess(16000),
        segment=_segment(1.0),
        frontend=FrontendConfig(name="raw_waveform"),
        label_transform=_label("index"),
        layout="bt",
        metadata={
            "preset_version": 1,
            "model_family": "generic",
            "frontend_contract": "raw-waveform-16k-v1",
        },
    )


def _audio_default_32k_logmel(n_mels: int) -> AudioPreset:
    name = f"audio_default_32k_logmel{n_mels}"
    return AudioPreset(
        name=name,
        input_duration=1.0,
        target_sample_rate=32000,
        preprocess=_preprocess(32000),
        segment=_segment(1.0),
        frontend=_logmel_frontend(
            sample_rate=32000,
            n_fft=1024,
            win_length=800,
            hop_length=320,
            n_mels=n_mels,
            f_max=15000.0,
        ),
        label_transform=_label("index"),
        layout="btf",
        metadata={
            "preset_version": 1,
            "model_family": "generic",
            "frontend_contract": f"logmel-32k-{n_mels}-v1",
        },
    )


def _audioset_logmel(
    *,
    name: str,
    sample_rate: int,
    n_fft: int,
    win_length: int,
    hop_length: int,
    n_mels: int,
    f_max: float,
) -> AudioPreset:
    return AudioPreset(
        name=name,
        input_duration=10.0,
        target_sample_rate=sample_rate,
        preprocess=_preprocess(sample_rate),
        segment=_segment(10.0),
        frontend=_logmel_frontend(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_max=f_max,
        ),
        label_transform=_label("multi_hot", 527),
        layout="btf",
        metadata={
            "preset_version": 1,
            "model_family": "generic",
            "frontend_contract": f"audioset-logmel-{sample_rate}-{n_mels}-v1",
        },
    )


def _dcase2025_task1_native_44k_1s() -> AudioPreset:
    return AudioPreset(
        name="dcase2025_task1_native_44k_1s",
        input_duration=1.0,
        target_sample_rate=44100,
        preprocess=_preprocess(44100),
        segment=_segment(1.0),
        frontend=_logmel_frontend(
            sample_rate=44100,
            n_fft=2048,
            win_length=2048,
            hop_length=320,
            n_mels=128,
            f_max=14000.0,
        ),
        label_transform=_dcase_label_transform(),
        layout="btf",
        output_key="inputs",
        dtype="float32",
        metadata={
            "preset_version": 1,
            "model_family": "generic",
            "frontend_contract": "dcase2025-native-logmel-44k-v1",
            "compatibility_status": "declared",
        },
    )


def _whisper_encoder(n_mels: int) -> AudioPreset:
    return AudioPreset(
        name=f"whisper_16k_30s_logmel{n_mels}",
        input_duration=30.0,
        target_sample_rate=16000,
        preprocess=_preprocess(16000),
        segment=_segment(30.0),
        frontend=FrontendConfig(
            name="whisper_logmel",
            stft=STFTConfig(
                sample_rate=16000, n_fft=400, win_length=400, hop_length=160
            ),
            mel=MelConfig(
                n_mels=n_mels,
                f_min=0,
                f_max=8000,
                mel_scale="slaney",
                mel_norm="slaney",
                filterbank_impl="slaney",
            ),
            log=LogCompressionConfig(kind="db", top_db=80),
            norm=FeatureNormConfig(kind="affine", scale=0.025, bias=1.0),
        ),
        label_transform=_label("index"),
        layout="bft",
        metadata={"model_family": "whisper", "compatibility_status": "frontend_golden"},
    )


def _beats_encoder() -> AudioPreset:
    kaldi = ast_frontend()
    assert kaldi.stft is not None
    return AudioPreset(
        name="beats_16k_10s_fbank128",
        input_duration=10.0,
        target_sample_rate=16000,
        preprocess=_preprocess(16000),
        segment=_segment(10.0),
        frontend=kaldi.replace(
            name="beats_fbank",
            stft=kaldi.stft.replace(window="povey"),
            norm=FeatureNormConfig(
                kind="affine", scale=1 / (2 * 6.55582), bias=-15.41663 / (2 * 6.55582)
            ),
        ),
        label_transform=_audioset_label_transform(),
        layout="btf",
        metadata={"model_family": "beats", "compatibility_status": "frontend_golden"},
    )


def _register_builtin_presets() -> None:
    waveform = _audio_default_16k_waveform()
    logmel = _audio_default_32k_logmel(128)
    for preset in (
        waveform,
        _audio_default_32k_logmel(64),
        logmel,
        logmel.replace(
            name="esc50_32k_5s_logmel128",
            input_duration=5.0,
            label_transform=_label("index", 50),
        ),
        logmel.replace(
            name="urbansound8k_32k_4s_logmel128",
            input_duration=4.0,
            label_transform=_label("index", 10),
        ),
        waveform.replace(
            name="speechcommands35_16k_1s_waveform",
            label_transform=LabelTransformConfig(
                mode="index", num_classes=35, class_names=SPEECH_COMMANDS_35
            ),
        ),
        waveform.replace(
            name="speechcommands12_16k_1s_waveform",
            label_transform=LabelTransformConfig(
                mode="index",
                num_classes=12,
                class_names=(
                    "_silence_",
                    "_unknown_",
                    "yes",
                    "no",
                    "up",
                    "down",
                    "left",
                    "right",
                    "on",
                    "off",
                    "stop",
                    "go",
                ),
            ),
        ),
        _whisper_encoder(80),
        _whisper_encoder(128),
        _beats_encoder(),
        _audioset_logmel(
            name="audioset_32k_10s_logmel128",
            sample_rate=32000,
            n_fft=1024,
            win_length=800,
            hop_length=320,
            n_mels=128,
            f_max=15000.0,
        ),
        _audioset_logmel(
            name="audioset_32k_10s_logmel64",
            sample_rate=32000,
            n_fft=1024,
            win_length=800,
            hop_length=320,
            n_mels=64,
            f_max=15000.0,
        ),
        _audioset_logmel(
            name="audioset_16k_10s_logmel64",
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=64,
            f_max=8000.0,
        ),
        _dcase2025_task1_native_44k_1s(),
        efficientat_32k_10s_logmel128(),
        dymn_32k_10s_logmel128(),
        dcase2025_task1_efficientat_32k_1s(),
        dcase2025_task1_dymn_32k_1s(),
        dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s(),
        dcase2025_task1_efficientat_32k_1s_repeat_to_10s(),
        passt_32k_10s_logmel128(),
        dcase2025_task1_passt_32k_1s(),
        dcase2025_task1_passt_32k_1s_zero_pad_to_10s(),
        dcase2025_task1_passt_32k_1s_repeat_to_10s(),
        ced_tiny_16k_logmel64(),
        ced_mini_16k_logmel64(),
        ced_small_16k_logmel64(),
        ced_base_16k_logmel64(),
        dcase2025_task1_ced_16k_1s(),
        panns_cnn14_32k_10s_logmel64(),
        panns_cnn14_16k_10s_logmel64(),
        ast_audioset_16k_10s_fbank128(),
        ast_esc50_16k_5s_fbank128(),
        ast_speechcommands_16k_1s_fbank128(),
    ):
        PRESET_REGISTRY.register(preset.name, preset)


_register_builtin_presets()


__all__ = [
    "AST_MIX_LABEL",
    "AST_MIX_LAMBDA",
    "AST_MIX_WAVEFORM",
    "AST_RECIPE_CONFIGS",
    "AST_REFERENCE_COMMIT",
    "DCASE_CLASSES",
    "PATCHOUT",
    "PATCH_GRID",
    "SPEECH_COMMANDS_35",
    "ast_audioset_16k_10s_fbank128",
    "ast_esc50_16k_5s_fbank128",
    "ast_frontend",
    "ast_speechcommands_16k_1s_fbank128",
    "ced_base_16k_logmel64",
    "ced_frontend",
    "ced_mini_16k_logmel64",
    "ced_small_16k_logmel64",
    "ced_tiny_16k_logmel64",
    "dcase2025_task1_ced_16k_1s",
    "dcase2025_task1_dymn_32k_1s",
    "dcase2025_task1_efficientat_32k_1s",
    "dcase2025_task1_efficientat_32k_1s_repeat_to_10s",
    "dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s",
    "dcase2025_task1_passt_32k_1s",
    "dcase2025_task1_passt_32k_1s_repeat_to_10s",
    "dcase2025_task1_passt_32k_1s_zero_pad_to_10s",
    "dymn_32k_10s_logmel128",
    "efficientat_32k_10s_logmel128",
    "efficientat_frontend",
    "panns_cnn14_16k_10s_logmel64",
    "panns_cnn14_32k_10s_logmel64",
    "panns_frontend",
    "passt_32k_10s_logmel128",
    "passt_frontend",
]
