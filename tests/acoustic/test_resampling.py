import numpy as np
import pytest

from justdata.acoustic.host.adapters import standardize_waveform_layout
from justdata.acoustic.host.resampling import ResampleAudioTransform, resample_waveform


def test_standardize_layout_rank1_to_t_c():
    audio = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    result = standardize_waveform_layout(audio)

    assert result.shape == (3, 1)
    np.testing.assert_allclose(result[:, 0], [1.0, 2.0, 3.0])


def test_standardize_layout_c_t_to_t_c():
    audio = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

    result = standardize_waveform_layout(audio, layout_hint="ct")

    assert result.shape == (3, 2)
    np.testing.assert_allclose(result, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])


def test_resample_identity_preserves_values():
    audio = np.array([[0.0], [0.5], [1.0]], dtype=np.float32)

    result = resample_waveform(audio, 16000, 16000, method="identity")

    np.testing.assert_allclose(result, audio)


def test_resample_waveform_changes_time_dimension():
    audio = np.zeros((160, 1), dtype=np.float32)

    result = resample_waveform(audio, 16000, 8000)

    assert result.shape == (80, 1)


def test_resample_waveform_soxr_resamples_each_channel():
    audio = np.zeros((160, 2), dtype=np.float32)

    result = resample_waveform(audio, 16000, 8000, method="soxr")

    assert result.shape == (80, 2)


def test_resample_audio_transform_updates_sample_rate():
    transform = ResampleAudioTransform(target_sample_rate=8000, method="soxr")
    sample = {
        "waveform": np.zeros((160, 1), dtype=np.float32),
        "sample_rate": np.int32(16000),
    }

    out = transform(sample)

    assert out["waveform"].shape == (80, 1)
    assert int(out["sample_rate"]) == 8000


@pytest.mark.parametrize(
    "call",
    [
        lambda: ResampleAudioTransform(16000, quality="bogus"),
        lambda: resample_waveform(
            np.zeros(8, np.float32), 16000, 16000, quality="bogus"
        ),
    ],
    ids=["transform", "equal_rate_waveform"],
)
def test_resample_rejects_unknown_quality(call):
    with pytest.raises(ValueError, match="quality"):
        call()


@pytest.mark.parametrize("rate", [True, 16000.0, 44100.7, "16000", 0, -8000])
def test_resample_rejects_non_positive_integer_rates(rate):
    with pytest.raises(ValueError, match="sample_rate"):
        resample_waveform(np.zeros(8, np.float32), rate, 16000, method="identity")
    with pytest.raises(ValueError, match="sample_rate"):
        ResampleAudioTransform(rate)


@pytest.mark.parametrize("rate", [16000, np.int32(16000), np.array(16000)])
def test_resample_accepts_python_and_numpy_integer_rates(rate):
    out = resample_waveform(np.zeros(8, np.float32), rate, 16000, method="identity")

    assert out.shape == (8,)
