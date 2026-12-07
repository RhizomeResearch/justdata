import numpy as np
import pytest

from justdata.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    FrontendConfig,
    LabelTransformConfig,
    SegmentStrategyConfig,
)
from justdata.acoustic.host.preprocessing import (
    PreprocessWaveformTransform,
    make_preprocessing,
    normalize_waveform,
)


def test_preprocessing_is_deterministic_same_input_same_output():
    config = AudioPreprocessConfig(
        target_sample_rate=4,
        resampler="identity",
        channel_strategy="mono_mean",
        remove_dc_offset=True,
        normalize_waveform="peak",
    )
    preprocess = make_preprocessing(config)
    sample = {
        "waveform": np.array([[0.0, 0.2], [0.4, 0.6], [0.8, 1.0]], dtype=np.float32),
        "sample_rate": np.int32(4),
    }

    first = preprocess(sample)
    second = preprocess(sample)

    np.testing.assert_allclose(first["waveform"], second["waveform"])
    assert int(first["sample_rate"]) == int(second["sample_rate"])


def test_preprocessing_does_not_random_crop():
    config = AudioPreprocessConfig(
        target_sample_rate=4,
        resampler="identity",
        channel_strategy="keep",
    )
    preprocess = make_preprocessing(config)
    sample = {
        "waveform": np.arange(8, dtype=np.float32).reshape(8, 1),
        "sample_rate": np.int32(4),
    }

    result = preprocess(sample)

    assert result["waveform"].shape == (8, 1)
    np.testing.assert_allclose(result["waveform"][:, 0], np.arange(8))


def test_normalize_waveform_rejects_lufs():
    audio = np.array([[0.25], [0.5]], dtype=np.float32)

    with pytest.raises(ValueError, match="lufs"):
        normalize_waveform(audio, "lufs")

    cfg = AudioPreprocessConfig(
        target_sample_rate=16000,
        resampler="identity",
        normalize_waveform="lufs",
    )
    with pytest.raises(ValueError, match="lufs"):
        PreprocessWaveformTransform.from_config(cfg)


def test_audio_preset_compile_wires_structured_preprocess_and_segment_configs():
    preset = AudioPreset(
        name="unit_structured_preproc",
        input_duration=1.0,
        target_sample_rate=4,
        preprocess=AudioPreprocessConfig(
            target_sample_rate=4,
            resampler="identity",
            channel_strategy="keep",
        ),
        segment=SegmentStrategyConfig(
            clip_duration=1.0,
            train_mode="random_crop",
            eval_mode="center_crop",
            pad_mode="zero",
            pad_position="right",
        ),
        frontend=FrontendConfig(name="raw_waveform"),
        label_transform=LabelTransformConfig(mode="index", num_classes=2),
        layout="btc",
    )

    plan = preset.compile("train")
    sample = {
        "waveform": np.arange(8, dtype=np.float32).reshape(8, 1),
        "sample_rate": np.int32(4),
    }

    for op in plan.host.preprocess:
        sample = op(sample, None)
    rng = np.random.Generator(np.random.PCG64(3))
    for op in plan.host.augment:
        sample = op(sample, rng if op.is_stochastic else None)

    assert sample["waveform"].shape == (4, 1)
    assert int(sample["waveform_length"]) == 4


@pytest.mark.parametrize(
    ("payload_rate", "record_rate"),
    [(None, None), (8000, None), (None, 8000), (8000, 8000)],
)
def test_preprocessing_uses_decoded_header_rate_for_encoded_audio(
    payload_rate, record_rate, make_wav_bytes
):
    payload: dict = {"bytes": make_wav_bytes(8000, sample_rate=8000)}
    if payload_rate is not None:
        payload["sampling_rate"] = payload_rate
    sample: dict = {"audio": payload}
    if record_rate is not None:
        sample["sample_rate"] = record_rate
    preprocess = PreprocessWaveformTransform(
        target_sample_rate=8000, resampler="soxr", channel_strategy="keep"
    )

    result = preprocess(sample)

    assert result["waveform"].shape == (8000, 1)
    assert int(result["sample_rate"]) == 8000
    assert int(result["metadata"]["original_sample_rate"]) == 8000


@pytest.mark.parametrize(
    ("payload_rate", "record_key"),
    [(16000, None), (None, "sample_rate"), (None, "sampling_rate")],
)
def test_preprocessing_rejects_declared_rate_contradicting_decoded_header(
    payload_rate, record_key, make_wav_bytes
):
    payload: dict = {"bytes": make_wav_bytes(8000, sample_rate=8000)}
    if payload_rate is not None:
        payload["sampling_rate"] = payload_rate
    sample: dict = {"audio": payload}
    if record_key is not None:
        sample[record_key] = 16000
    preprocess = PreprocessWaveformTransform(
        target_sample_rate=8000, resampler="soxr", channel_strategy="keep"
    )

    with pytest.raises(ValueError, match=r"16000.*8000|8000.*16000"):
        preprocess(sample)


@pytest.mark.parametrize("layout_hint", ["auto", "tc", "ct"])
def test_preprocessing_layout_hint_never_transposes_decoded_audio(
    layout_hint, make_wav_bytes
):
    stereo = np.zeros((100, 2), dtype=np.int16)
    sample = {"audio": {"bytes": make_wav_bytes(stereo, sample_rate=8000)}}
    preprocess = PreprocessWaveformTransform(
        target_sample_rate=8000,
        resampler="soxr",
        channel_strategy="keep",
        layout_hint=layout_hint,
    )

    assert preprocess(sample)["waveform"].shape == (100, 2)
