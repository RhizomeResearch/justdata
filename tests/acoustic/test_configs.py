from dataclasses import replace

import pytest

from justdata.acoustic.configs import (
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


def test_invalid_layout_rejected():
    with pytest.raises(ValueError, match="layout"):
        make_preset(layout="tb")


def test_invalid_log_compression_rejected():
    with pytest.raises(ValueError, match="kind"):
        LogCompressionConfig(kind="ln")


def test_preprocess_resampler_defaults_to_soxr_and_rejects_tensorflow():
    cfg = AudioPreprocessConfig(target_sample_rate=16000)
    assert cfg.resampler == "soxr"

    with pytest.raises(ValueError, match="resampler"):
        AudioPreprocessConfig(target_sample_rate=16000, resampler="tensorflow")  # type: ignore[arg-type]


def test_mel_filterbank_impl_accepts_slaney_and_rejects_librosa():
    mel = MelConfig(n_mels=64, filterbank_impl="slaney")
    assert mel.filterbank_impl == "slaney"

    with pytest.raises(ValueError, match="filterbank_impl"):
        MelConfig(n_mels=64, filterbank_impl="librosa")  # type: ignore[arg-type]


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
