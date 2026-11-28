import json
from uuid import uuid4

import justdata.acoustic  # noqa: F401
from justdata.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    FrontendConfig,
    LabelTransformConfig,
    SegmentStrategyConfig,
)
from justdata.core.registry import PRESET_REGISTRY


def make_audio_preset(name: str) -> AudioPreset:
    return AudioPreset(
        name=name,
        input_duration=1.0,
        target_sample_rate=16000,
        preprocess=AudioPreprocessConfig(
            target_sample_rate=16000, resampler="identity"
        ),
        segment=SegmentStrategyConfig(
            clip_duration=1.0,
            train_mode="pad_or_crop",
            eval_mode="center_crop",
            pad_mode="zero",
            pad_position="right",
        ),
        frontend=FrontendConfig(name="raw_waveform"),
        label_transform=LabelTransformConfig(mode="index", num_classes=10),
        layout="bt",
        train_augment={},
    )


def test_acoustic_registered_preset_serializes_and_hashes():
    name = f"unit_audio_{uuid4().hex}"
    PRESET_REGISTRY.register(name, make_audio_preset(name))

    resolved = AudioPreset.from_preset(name)
    data = json.loads(resolved.to_json())

    assert data["target_sample_rate"] == 16000
    assert data["frontend"]["name"] == "raw_waveform"
    assert resolved.hash() == AudioPreset.from_preset(name).hash()
    assert resolved.preset_hash() == AudioPreset.from_preset(name).preset_hash()
