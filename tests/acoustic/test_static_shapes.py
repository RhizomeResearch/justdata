from dataclasses import replace

import pytest

from justdata.acoustic import presets
from justdata.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    FrontendConfig,
    LabelTransformConfig,
    MelConfig,
    SegmentStrategyConfig,
    STFTConfig,
    expected_audio_static_shape,
)
from justdata.core.protocols import ArraySpec, BatchSchema
from justdata.core.specs import HostStage, PipelinePlan
from justdata.jax.stages import DeviceStage


def _preset(sample_rate: int, duration: float, hop_length: int) -> AudioPreset:
    return AudioPreset(
        name="unit_static",
        input_duration=duration,
        target_sample_rate=sample_rate,
        preprocess=AudioPreprocessConfig(
            target_sample_rate=sample_rate,
            resampler="identity",
        ),
        segment=SegmentStrategyConfig(
            clip_duration=duration,
            train_mode="pad_or_crop",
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
                hop_length=hop_length,
            ),
            mel=MelConfig(n_mels=64, filterbank_impl="kaldi_compatible"),
        ),
        label_transform=LabelTransformConfig(mode="index", num_classes=10),
        layout="btf",
    )


def test_static_shape_10s_32k_hop320():
    assert expected_audio_static_shape(_preset(32000, 10.0, 320)) == (1001, 64)


def test_static_shape_1s_16k_hop160():
    assert expected_audio_static_shape(_preset(16000, 1.0, 160)) == (101, 64)


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        # Pre-emphasis consumes one sample: 1 + (320000 - 1 + 2 * 512 - 1024) // 320.
        (presets.efficientat_32k_10s_logmel128, (1, 128, 1000)),
        # The AST recipe pads or crops the fbank to target_length frames.
        (presets.ast_audioset_16k_10s_fbank128, (1024, 128)),
    ],
)
def test_static_shape_without_override_matches_frontend_frame_accounting(
    factory, expected
):
    preset = replace(factory(), static_shape=None)

    assert expected_audio_static_shape(preset) == expected


def test_static_shape_override_used():
    preset = replace(_preset(16000, 1.0, 160), static_shape=(100, 64))

    assert expected_audio_static_shape(preset) == (100, 64)


def test_fixed_multi_crop_static_shape_has_leading_view_axis():
    preset = _preset(16000, 1.0, 160)
    preset = replace(
        preset,
        segment=replace(preset.segment, eval_mode="multi_crop", num_views=3),
    )

    assert expected_audio_static_shape(preset) == (3, 101, 64)


def test_sliding_static_shape_fails_instead_of_claiming_fixed_shape():
    preset = _preset(16000, 1.0, 160)
    preset = replace(preset, segment=replace(preset.segment, eval_mode="sliding"))

    with pytest.raises(ValueError, match="sliding"):
        expected_audio_static_shape(preset)


def test_bfloat16_preset_compiles_with_bfloat16_device_output_only():
    plan = replace(_preset(16000, 1.0, 160), dtype="bfloat16").compile("train")

    device_dtypes = dict(plan.device_schema.to_leaves())
    assert device_dtypes[("features",)].dtype == "bfloat16"
    assert all(spec.dtype != "bfloat16" for _, spec in plan.host_schema.to_leaves())


def test_pipeline_plan_rejects_bfloat16_host_schema_leaf():
    schema = BatchSchema({"inputs": ArraySpec((None, 4), "bfloat16")})

    with pytest.raises(ValueError, match="host_schema leaf 'inputs'.*bfloat16"):
        PipelinePlan(
            host=HostStage(),
            device=DeviceStage(()),
            host_schema=schema,
            device_schema=schema,
        )
