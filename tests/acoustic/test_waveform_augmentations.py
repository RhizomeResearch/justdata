from typing import get_args

import numpy as np
import pytest

from augmentation_harness import (
    assert_host_transform_different_rng_changes_output,
    assert_host_transform_same_rng_same_output,
)
from justdata.acoustic.configs import (
    AdditiveNoiseConfig,
    AudioPreprocessConfig,
    AudioPreset,
    CodecKind,
    CodecSimulationConfig,
    DynamicRangeCompressionConfig,
    FrontendConfig,
    LabelTransformConfig,
    RandomClippingConfig,
    RandomGainConfig,
    RandomTimeShiftConfig,
    RIRConvolutionConfig,
    SegmentStrategyConfig,
    SpeedPerturbConfig,
)
from justdata.acoustic.host.waveform_augment import (
    AdditiveNoise,
    CodecSimulation,
    DynamicRangeCompression,
    RandomClipping,
    RandomGain,
    RandomTimeShift,
    RIRConvolution,
    SpeedPerturb,
    additive_noise,
    apply_waveform_augmentations,
    build_waveform_augment_transforms,
    codec_simulation,
    colored_noise,
    dynamic_range_compression,
    make_colored_noise,
    polarity_inversion,
    random_clipping,
    random_crop,
    random_gain,
    rir_convolution,
    speed_perturb,
    time_shift,
)
from justdata.acoustic.schema import METADATA, SAMPLE_RATE, WAVEFORM


def _waveform(length: int = 2048) -> np.ndarray:
    t = np.linspace(0.0, 1.0, length, dtype=np.float32)
    x = 0.5 * np.sin(2.0 * np.pi * 17.0 * t).astype(np.float32)
    return x[:, np.newaxis]


def test_random_gain_seed_contract():
    transform = RandomGain(prob=1.0, min_db=-6.0, max_db=6.0)
    sample = {WAVEFORM: _waveform(), SAMPLE_RATE: np.int32(16000)}

    assert_host_transform_same_rng_same_output(transform, sample)
    assert_host_transform_different_rng_changes_output(transform, sample)


def test_random_gain_db_scale_exact_for_forced_gain():
    audio = np.array([[0.25], [-0.5], [1.0]], dtype=np.float32)

    result = random_gain(
        audio,
        16000,
        seed=[1, 0],
        prob=1.0,
        min_db=6.0,
        max_db=6.0,
    )

    np.testing.assert_allclose(result, audio * (10.0 ** (6.0 / 20.0)), rtol=1e-6)


def test_time_shift_roll_preserves_energy():
    audio = _waveform(256)

    result = time_shift(
        audio,
        16000,
        seed=[2, 0],
        prob=1.0,
        max_shift_seconds=0.01,
        mode="roll",
    )

    np.testing.assert_allclose(
        np.sum(np.square(result)),
        np.sum(np.square(audio)),
        rtol=1e-6,
    )


def test_time_shift_zero_inserts_zeros():
    audio = np.arange(10, dtype=np.float32).reshape(10, 1)

    result = time_shift(
        audio,
        seed=[3, 0],
        prob=1.0,
        mode="zero",
        shift_samples=3,
    )

    np.testing.assert_allclose(result[:3, 0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(result[3:, 0], np.arange(7, dtype=np.float32))


def test_random_crop_shape():
    audio = _waveform(200)

    result = random_crop(audio, seed=[4, 0], target_length=80)

    assert result.shape == (80, 1)


def test_additive_noise_snr_close():
    audio = _waveform(4096)

    result = additive_noise(
        audio,
        16000,
        seed=[5, 0],
        prob=1.0,
        snr_db_min=20.0,
        snr_db_max=20.0,
        noise_kind="white",
    )
    noise = result - audio
    snr_db = 10.0 * np.log10(np.mean(np.square(audio)) / np.mean(np.square(noise)))

    assert abs(snr_db - 20.0) < 0.2


def test_pink_noise_spectrum_slope_negative():
    noise = make_colored_noise((8192, 1), seed=[6, 0], kind="pink")[:, 0]
    spectrum = np.fft.rfft(noise)
    power = np.abs(spectrum[1:]) ** 2
    frequencies = np.arange(1, power.shape[0] + 1)

    slope, _ = np.polyfit(np.log(frequencies), np.log(power + 1e-12), 1)

    assert slope < -0.5


def test_polarity_inversion_sign_flip():
    audio = np.array([[0.25], [-0.5], [1.0]], dtype=np.float32)

    result = polarity_inversion(audio, seed=[7, 0], prob=1.0)

    np.testing.assert_allclose(result, -audio)


def test_random_clipping_threshold_respected():
    audio = np.array([[-0.9], [-0.2], [0.2], [0.9]], dtype=np.float32)

    result = random_clipping(
        audio,
        seed=[8, 0],
        prob=1.0,
        min_threshold=0.3,
        max_threshold=0.3,
    )

    assert float(np.max(np.abs(result))) <= 0.300001
    np.testing.assert_allclose(result[:, 0], [-0.3, -0.2, 0.2, 0.3])


def test_dynamic_range_compression_reduces_peaks():
    audio = np.array([[0.05], [0.2], [0.9], [-0.95]], dtype=np.float32)

    result = dynamic_range_compression(
        audio,
        seed=[9, 0],
        prob=1.0,
        threshold_db_min=-12.0,
        threshold_db_max=-12.0,
        ratio_min=4.0,
        ratio_max=4.0,
    )

    assert float(np.max(np.abs(result))) < float(np.max(np.abs(audio)))


def test_rir_convolution_shape():
    audio = np.concatenate([_waveform(128), _waveform(128) * 0.5], axis=1)

    result = rir_convolution(
        audio,
        16000,
        seed=[10, 0],
        prob=1.0,
        rir=np.array([0.5, 1.0, 0.5], dtype=np.float32),
    )

    assert result.shape == audio.shape


def test_speed_perturb_preserves_target_length_after_resample():
    audio = _waveform(512)

    result = speed_perturb(audio, 16000, seed=[11, 0], prob=1.0, rates=(1.2,))

    assert result.shape == audio.shape


def test_codec_simulation_no_nan():
    audio = _waveform(256)

    for codec in ("mulaw", "alaw", "mp3_proxy"):
        result = codec_simulation(audio, 16000, seed=[12, 0], prob=1.0, codec=codec)
        assert np.isfinite(result).all()


def _quantize_levels(x: np.ndarray, levels: int) -> np.ndarray:
    step = np.float32(levels - 1)
    unit = np.clip(x, np.float32(-1.0), np.float32(1.0))
    index = np.rint((unit + np.float32(1.0)) * np.float32(0.5) * step)
    return (index / step * np.float32(2.0) - np.float32(1.0)).astype(np.float32)


def _reference_codec(audio: np.ndarray, codec: str) -> np.ndarray:
    if codec == "mulaw":
        mu = np.float32(255.0)
        encoded = np.sign(audio) * np.log1p(mu * np.abs(audio)) / np.log1p(mu)
        encoded = _quantize_levels(encoded, 256)
        return np.sign(encoded) * np.expm1(np.abs(encoded) * np.log1p(mu)) / mu
    if codec == "alaw":
        a = np.float32(87.6)
        denom = np.float32(1.0) + np.log(a)
        mag = np.abs(audio)
        encoded_mag = np.where(
            mag < np.float32(1.0) / a,
            a * mag / denom,
            (np.float32(1.0) + np.log(a * np.maximum(mag, np.float32(1e-8)))) / denom,
        )
        encoded = _quantize_levels(np.sign(audio) * encoded_mag, 256)
        enc_mag = np.abs(encoded)
        decoded = np.where(
            enc_mag < np.float32(1.0) / denom,
            enc_mag * denom / a,
            np.exp(enc_mag * denom - np.float32(1.0)) / a,
        )
        return np.sign(encoded) * decoded
    padded = np.pad(audio, ((1, 1), (0, 0)))
    smoothed = (
        np.float32(0.2) * padded[:-2]
        + np.float32(0.6) * padded[1:-1]
        + np.float32(0.2) * padded[2:]
    )
    return _quantize_levels(smoothed, 128)


@pytest.mark.parametrize("codec", get_args(CodecKind))
def test_codec_simulation_matches_codec_roundtrip(codec):
    audio = _waveform(256)

    result = codec_simulation(audio, 16000, seed=[12, 0], prob=1.0, codec=codec)

    np.testing.assert_allclose(
        result, _reference_codec(audio, codec), rtol=0.0, atol=1e-6
    )


def test_codec_simulation_rejects_bitrate():
    audio = _waveform(256)

    with pytest.raises(TypeError, match="bitrate"):
        CodecSimulation(codec="mp3_proxy", bitrate=64)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="bitrate"):
        codec_simulation(  # type: ignore[call-arg]
            audio, 16000, seed=[1, 0], prob=1.0, codec="mp3_proxy", bitrate=64
        )


@pytest.mark.parametrize(
    ("fn", "kwargs", "name"),
    [
        (random_gain, {}, "random_gain"),
        (time_shift, {}, "time_shift"),
        (random_crop, {"target_length": 4}, "random_crop"),
        (additive_noise, {}, "additive_noise"),
        (colored_noise, {}, "additive_noise"),
        (polarity_inversion, {}, "polarity_inversion"),
        (random_clipping, {}, "random_clipping"),
        (dynamic_range_compression, {}, "dynamic_range_compression"),
        (rir_convolution, {}, "rir_convolution"),
        (speed_perturb, {}, "speed_perturb"),
        (codec_simulation, {}, "codec_simulation"),
    ],
)
def test_functional_waveform_augment_requires_rng_or_seed_only_when_enabled(
    fn, kwargs, name
):
    audio = np.ones((8, 1), dtype=np.float32)

    with pytest.raises(ValueError, match=f"{name} is stochastic"):
        fn(audio, 16000, prob=1.0, **kwargs)

    np.testing.assert_array_equal(fn(audio, 16000, prob=0.0, **kwargs), audio)


def test_make_colored_noise_requires_rng_or_seed():
    with pytest.raises(ValueError, match="make_colored_noise is stochastic"):
        make_colored_noise((8, 1))


def test_apply_waveform_augmentations_requires_rng_or_seed_when_enabled():
    sample = {WAVEFORM: np.ones((8, 1), dtype=np.float32), SAMPLE_RATE: 16000}
    augmentations = {"random_gain": {"prob": 1.0}}

    with pytest.raises(ValueError, match="apply_waveform_augmentations is stochastic"):
        apply_waveform_augmentations(sample, augmentations)

    for unchanged in (
        apply_waveform_augmentations(sample, None),
        apply_waveform_augmentations(sample, augmentations, is_training=False),
    ):
        np.testing.assert_array_equal(unchanged[WAVEFORM], sample[WAVEFORM])


def test_waveform_augment_transforms_preserve_metadata():
    sample = {
        WAVEFORM: _waveform(128),
        SAMPLE_RATE: np.int32(16000),
        "label": np.int64(3),
        METADATA: {
            "clip_id": "clip-a",
            "fold": np.int32(2),
        },
    }
    transforms = build_waveform_augment_transforms(
        {"random_gain": {"prob": 1.0, "min_db": 6.0, "max_db": 6.0}}
    )
    rng = np.random.Generator(np.random.PCG64(13))
    result = sample
    for transform in transforms:
        result = transform(result, rng if transform.is_stochastic else None)

    assert int(result["label"]) == int(sample["label"])
    assert result[METADATA].keys() == sample[METADATA].keys()
    assert result[METADATA]["clip_id"] == sample[METADATA]["clip_id"]
    assert int(result[METADATA]["fold"]) == int(sample[METADATA]["fold"])
    assert not np.array_equal(result[WAVEFORM], sample[WAVEFORM])


@pytest.mark.parametrize(
    "augmentations",
    [
        {"random_gain": {"prob": 0.5, "min_DB": 3.0}},
        {"random_gain": {"config": {"prob": 0.5, "min_DB": 3.0}}},
        [{"name": "random_gain", "prob": 0.5, "min_DB": 3.0}],
    ],
)
def test_build_waveform_augment_transforms_rejects_unknown_parameter_keys(
    augmentations,
):
    with pytest.raises(ValueError, match=r"RandomGain.*min_DB"):
        build_waveform_augment_transforms(augmentations)


@pytest.mark.parametrize(
    ("name", "config", "expected_cls"),
    [
        ("random_gain", RandomGainConfig(), RandomGain),
        ("time_shift", RandomTimeShiftConfig(), RandomTimeShift),
        ("additive_noise", AdditiveNoiseConfig(), AdditiveNoise),
        ("colored_noise", AdditiveNoiseConfig(noise_kind="pink"), AdditiveNoise),
        ("random_clipping", RandomClippingConfig(), RandomClipping),
        (
            "dynamic_range_compression",
            DynamicRangeCompressionConfig(),
            DynamicRangeCompression,
        ),
        ("rir_convolution", RIRConvolutionConfig(), RIRConvolution),
        ("speed_perturb", SpeedPerturbConfig(), SpeedPerturb),
        ("codec_simulation", CodecSimulationConfig(), CodecSimulation),
    ],
)
def test_build_waveform_augment_transforms_accepts_config_dataclasses(
    name, config, expected_cls
):
    (transform,) = build_waveform_augment_transforms({name: config})
    assert isinstance(transform, expected_cls)


def test_time_shift_random_time_shift_and_colored_noise_compile_and_run():
    sample = {
        WAVEFORM: _waveform(256),
        SAMPLE_RATE: np.int32(16000),
    }

    shift_cfg = {"prob": 1.0, "max_shift_seconds": 0.01, "mode": "roll"}
    t_canonical = build_waveform_augment_transforms({"time_shift": shift_cfg})
    t_alias = build_waveform_augment_transforms({"random_time_shift": shift_cfg})
    assert t_canonical == t_alias
    assert isinstance(t_alias[0], RandomTimeShift)

    out_canonical = apply_waveform_augmentations(
        sample, {"time_shift": shift_cfg}, seed=[19, 0]
    )
    out_alias = apply_waveform_augmentations(
        sample, {"random_time_shift": shift_cfg}, seed=[19, 0]
    )
    np.testing.assert_array_equal(out_canonical[WAVEFORM], out_alias[WAVEFORM])

    colored = build_waveform_augment_transforms(
        {"colored_noise": {"prob": 1.0, "snr_db_min": 15.0, "snr_db_max": 15.0}}
    )
    assert len(colored) == 1
    assert isinstance(colored[0], AdditiveNoise)
    assert colored[0].noise_kind == "pink"

    for key, expected_cls in (
        ("time_shift", RandomTimeShift),
        ("random_time_shift", RandomTimeShift),
        ("colored_noise", AdditiveNoise),
    ):
        preset = AudioPreset(
            name=f"unit_wf_{key}",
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
            label_transform=LabelTransformConfig(mode="index", num_classes=2),
            layout="bt",
            train_augment={key: {"prob": 1.0}},
        )
        plan = preset.compile("train")
        assert any(isinstance(op, expected_cls) for op in plan.host.augment)
