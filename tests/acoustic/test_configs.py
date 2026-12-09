import ast
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
import pickle

import pytest

from xylax.acoustic import configs
from xylax.acoustic.configs import (
    AdditiveNoiseConfig,
    AudioBatchMixStyleConfig,
    AudioCutMixSpecConfig,
    AudioMixupConfig,
    AudioPreprocessConfig,
    AudioPreset,
    AudioWavMixConfig,
    CodecSimulationConfig,
    DynamicRangeCompressionConfig,
    FeatureNormConfig,
    FrontendConfig,
    LabelTransformConfig,
    LogCompressionConfig,
    MelConfig,
    RandomClippingConfig,
    RandomGainConfig,
    RandomTimeShiftConfig,
    RIRConvolutionConfig,
    SegmentStrategyConfig,
    SpeedPerturbConfig,
    STFTConfig,
)
from xylax.core.registry import PRESET_REGISTRY


def make_preset(**overrides):
    sample_rate = overrides.pop("target_sample_rate", 16000)
    preset = AudioPreset(
        name="unit_logmel",
        input_duration=1.0,
        target_sample_rate=sample_rate,
        preprocess=AudioPreprocessConfig(
            target_sample_rate=sample_rate,
            resampler="identity",
        ),
        segment=SegmentStrategyConfig(
            clip_duration=1.0,
            train_mode="random_crop",
            eval_mode="center_crop",
            pad_mode="zero",
            pad_position="right",
        ),
        frontend=FrontendConfig(
            name="logmel",
            stft=STFTConfig(
                sample_rate=sample_rate,
                n_fft=400,
                win_length=400,
                hop_length=160,
            ),
            mel=MelConfig(n_mels=64),
            log=LogCompressionConfig(kind="log"),
            norm=FeatureNormConfig(
                kind="per_clip_mean_std", axes=("time", "frequency")
            ),
        ),
        label_transform=LabelTransformConfig(
            mode="index",
            num_classes=2,
            class_names=("negative", "positive"),
        ),
        layout="btf",
        train_augment={"random_gain": {"prob": 1.0, "min_db": 3.0, "max_db": 3.0}},
    )
    return replace(preset, **overrides)


def test_config_roundtrip_json():
    preset = make_preset()

    assert AudioPreset.from_json(preset.to_json()) == preset


def test_config_hash_stable_for_same_config():
    assert make_preset().hash() == make_preset().hash()
    assert make_preset().preset_hash() == make_preset().preset_hash()


def test_config_hash_changes_when_frontend_changes():
    preset = make_preset()
    raw = replace(
        preset,
        frontend=FrontendConfig(name="raw_waveform", norm=FeatureNormConfig()),
        layout="bt",
    )

    assert raw.hash() != preset.hash()


def test_audio_preset_requires_target_sample_rate():
    data = make_preset().to_dict()
    data.pop("target_sample_rate")

    with pytest.raises(ValueError, match="target_sample_rate"):
        AudioPreset.from_dict(data)


@pytest.mark.parametrize("config_type", [STFTConfig, AudioPreset])
def test_from_dict_rejects_other_config_types(config_type):
    with pytest.raises(TypeError, match="requires a mapping"):
        config_type.from_dict(LabelTransformConfig(mode="index"))


def test_label_transform_accepts_event_frames_without_rasterization_fields():
    config = LabelTransformConfig(mode="event_frames", num_classes=3)

    assert config.num_frames is None
    assert config.frame_hop_seconds is None
    assert config.hop_length is None
    assert config.sample_rate is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_frames", 10),
        ("frame_hop_seconds", 0.01),
        ("hop_length", 160),
        ("sample_rate", 16000),
    ],
)
def test_label_transform_rejects_event_rasterization_fields(field, value):
    with pytest.raises(ValueError, match=rf"{field}.*\[T_frames, C\]"):
        LabelTransformConfig(mode="event_frames", num_classes=3, **{field: value})


def test_invalid_layout_rejected():
    with pytest.raises(ValueError, match="layout"):
        make_preset(layout="tb")


def test_audio_preset_rejects_non_empty_eval_views():
    preset = AudioPreset.from_preset("audio_default_32k_logmel64")

    with pytest.raises(ValueError, match=r"eval_views.*segment\.eval_mode"):
        replace(preset, eval_views={"mode": "multi_crop"})


def test_nested_recipe_values_are_detached_and_frozen_across_copies():
    base = AudioPreset.from_preset("ast_speechcommands_16k_1s_fbank128")
    data = base.to_dict()
    copied = AudioPreset.from_dict(data)
    data["train_augment"]["ast"]["freqm"] = 0
    for spec in (
        copied,
        base.replace(),
        pickle.loads(pickle.dumps(base)),
        deepcopy(base),
    ):
        with pytest.raises(TypeError):
            spec.train_augment["ast"]["freqm"] = 0
        assert spec.train_augment["ast"]["freqm"] == 48
        assert spec == base


def test_duration_override_matches_waveform_window_and_declared_shape():
    base = AudioPreset.from_preset("audio_default_16k_waveform")
    for spec in (
        base.replace(input_duration=0.25),
        base.replace(segment=base.segment.replace(clip_duration=0.25)),
    ):
        assert spec.input_duration == spec.segment.clip_duration == 0.25
        assert configs.expected_audio_static_shape(spec) == (4000,)
        assert spec.compile("eval").device_schema["waveform"].shape == (None, 4000)


def test_builtin_audio_presets_rebuild_with_empty_eval_views():
    presets = [
        preset
        for _, preset in PRESET_REGISTRY.items()
        if isinstance(preset, AudioPreset)
    ]

    assert presets
    for preset in presets:
        assert preset.eval_views == {}
        assert AudioPreset.from_dict(preset.to_dict()) == preset


def test_invalid_log_compression_rejected():
    with pytest.raises(ValueError, match="kind"):
        LogCompressionConfig(kind="ln")


@pytest.mark.parametrize(
    ("mean", "std"),
    [("stats.json", (1.0,)), ((0.0,), "stats.json")],
    ids=["mean", "std"],
)
def test_feature_norm_config_rejects_path_statistics(mean, std):
    with pytest.raises(ValueError, match="path references"):
        FeatureNormConfig(kind="dataset_mean_std", mean=mean, std=std)


def test_preprocess_resampler_defaults_to_soxr_and_rejects_tensorflow():
    cfg = AudioPreprocessConfig(target_sample_rate=16000)
    assert cfg.resampler == "soxr"
    assert cfg.cache_after_resample is True

    with pytest.raises(ValueError, match="resampler"):
        AudioPreprocessConfig(target_sample_rate=16000, resampler="tensorflow")  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [False, 1, None], ids=["false", "int", "none"])
def test_preprocess_rejects_cache_after_resample_other_than_true(value):
    with pytest.raises(ValueError, match="cache_after_resample must be True"):
        AudioPreprocessConfig(target_sample_rate=16000, cache_after_resample=value)


def test_mel_filterbank_impl_accepts_slaney_and_rejects_librosa():
    mel = MelConfig(
        n_mels=64, mel_scale="slaney", mel_norm="slaney", filterbank_impl="slaney"
    )
    assert mel.filterbank_impl == "slaney"

    with pytest.raises(ValueError, match="filterbank_impl"):
        MelConfig(n_mels=64, filterbank_impl="librosa")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("filterbank_impl", "mel_scale", "mel_norm"),
    [
        ("kaldi_compatible", "slaney", "none"),
        ("kaldi_compatible", "htk", "slaney"),
        ("efficientat_kaldi", "htk", "slaney"),
        ("efficientat_kaldi", "slaney", "none"),
        ("torchaudio", "slaney", "none"),
        ("torchaudio", "htk", "slaney"),
        ("htk", "slaney", "none"),
        ("slaney", "htk", "none"),
        ("slaney", "slaney", "none"),
        ("slaney", "htk", "slaney"),
    ],
)
def test_mel_rejects_scale_and_norm_ignored_by_filterbank_impl(
    filterbank_impl, mel_scale, mel_norm
):
    with pytest.raises(ValueError, match=rf"filterbank_impl='{filterbank_impl}'"):
        MelConfig(
            n_mels=64,
            mel_scale=mel_scale,
            mel_norm=mel_norm,
            filterbank_impl=filterbank_impl,
        )


@pytest.mark.parametrize(
    ("filterbank_impl", "mel_scale", "mel_norm"),
    [
        ("htk", "htk", "slaney"),
        ("htk", "htk", "none"),
        ("slaney", "slaney", "slaney"),
        ("kaldi_compatible", "htk", "none"),
        ("torchaudio", "htk", "none"),
        ("efficientat_kaldi", "htk", "none"),
    ],
)
def test_mel_accepts_scale_and_norm_honored_by_filterbank_impl(
    filterbank_impl, mel_scale, mel_norm
):
    mel = MelConfig(
        n_mels=64,
        mel_scale=mel_scale,
        mel_norm=mel_norm,
        filterbank_impl=filterbank_impl,
    )

    assert (mel.filterbank_impl, mel.mel_scale, mel.mel_norm) == (
        filterbank_impl,
        mel_scale,
        mel_norm,
    )
    assert MelConfig(n_mels=64).filterbank_impl == "kaldi_compatible"


def test_frontend_rejects_mel_f_max_above_nyquist():
    stft = STFTConfig(sample_rate=16000, n_fft=400, win_length=400, hop_length=160)

    with pytest.raises(ValueError, match="Nyquist"):
        FrontendConfig(name="logmel", stft=stft, mel=MelConfig(n_mels=64, f_max=9000.0))

    frontend = FrontendConfig(
        name="logmel", stft=stft, mel=MelConfig(n_mels=64, f_max=8000.0)
    )
    assert frontend.mel is not None and frontend.mel.f_max == 8000.0


def test_rir_convolution_config_rejects_unimplemented_rir_dataset():
    assert RIRConvolutionConfig().rir_dataset is None

    with pytest.raises(ValueError, match="rir_dataset loading is not implemented"):
        RIRConvolutionConfig(rir_dataset="rirs")


def test_audio_preset_has_no_runtime_metadata_mode_field():
    preset = make_preset()
    assert "metadata_mode" not in preset.to_dict()

    with pytest.raises(TypeError):
        AudioPreset(
            **preset.to_dict(),
            metadata_mode="numeric_only",  # type: ignore[call-arg]
        )


@pytest.mark.parametrize(
    "cfg",
    [
        RandomGainConfig(),
        RandomTimeShiftConfig(),
        AdditiveNoiseConfig(),
        RandomClippingConfig(),
        DynamicRangeCompressionConfig(),
        RIRConvolutionConfig(),
        SpeedPerturbConfig(),
        CodecSimulationConfig(),
        AudioMixupConfig(alpha=0.8, prob=0.5, label_mode="single_label"),
        AudioCutMixSpecConfig(alpha=1.0, prob=0.5, axes="time_frequency"),
        AudioWavMixConfig(alpha=0.8, prob=0.5),
        AudioBatchMixStyleConfig(prob=0.5, mix="frequency"),
    ],
)
def test_augmentation_configs_roundtrip_json(cfg):
    cls = type(cfg)
    assert cls.from_json(cfg.to_json()) == cfg


def test_codec_simulation_config_has_no_bitrate():
    assert "bitrate" not in {field.name for field in fields(CodecSimulationConfig)}
    with pytest.raises(TypeError, match="bitrate"):
        CodecSimulationConfig.from_dict(
            {"prob": 0.5, "codec": "mp3_proxy", "bitrate": 64}
        )


def test_all_exports_every_module_literal_alias():
    tree = ast.parse(Path(configs.__file__).read_text(encoding="utf-8"))
    aliases = {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Subscript)
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "Literal"
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert {"AudioLayout", "FeatureNormKind", "FrontendName"} <= aliases
    assert aliases - set(configs.__all__) == set()
