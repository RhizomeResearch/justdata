import numpy as np
import pytest

from justdata.acoustic.corruptions import apply_audio_corruption
from justdata.acoustic.host.corruptions.dynamics import CLIPPING_THRESHOLD

SAMPLE_RATE = 32000
SEED = (11, 29)


def _sine(freq_hz: float, n: int = 4096) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    return np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)[:, np.newaxis]


def _snr_db(reference: np.ndarray, corrupted: np.ndarray) -> float:
    noise = (corrupted - reference).astype(np.float32)
    signal_power = float(np.mean(np.square(reference)))
    noise_power = float(np.mean(np.square(noise)))
    return float(10.0 * np.log10(signal_power / noise_power))


def _band_energy(x: np.ndarray, low_hz: float, high_hz: float) -> float:
    mono = np.squeeze(x.astype(np.float32), axis=-1)
    spectrum = np.abs(np.fft.rfft(mono))
    freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, spectrum.shape[0])
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    return float(np.sum(np.square(spectrum[mask])))


def test_white_noise_snr_decreases_with_severity():
    audio = _sine(1000.0)

    mild = apply_audio_corruption(audio, "additive_white_noise", 1, SEED)
    severe = apply_audio_corruption(audio, "additive_white_noise", 5, SEED)

    assert _snr_db(audio, severe) < _snr_db(audio, mild)


def test_pink_noise_not_equal_white_noise():
    audio = _sine(1000.0)

    white = apply_audio_corruption(audio, "additive_white_noise", 3, SEED)
    pink = apply_audio_corruption(audio, "additive_pink_noise", 3, SEED)

    assert not np.allclose(white, pink)


def test_lowpass_reduces_high_frequency_energy():
    audio = _sine(1000.0) + 0.5 * _sine(10000.0)

    corrupted = apply_audio_corruption(
        audio,
        "low_pass",
        5,
        SEED,
        config={"sample_rate": SAMPLE_RATE},
    )

    assert (
        _band_energy(corrupted, 8000.0, 12000.0)
        < _band_energy(audio, 8000.0, 12000.0) * 0.1
    )


def test_highpass_reduces_low_frequency_energy():
    audio = _sine(500.0) + 0.5 * _sine(8000.0)

    corrupted = apply_audio_corruption(
        audio,
        "high_pass",
        5,
        SEED,
        config={"sample_rate": SAMPLE_RATE},
    )

    assert (
        _band_energy(corrupted, 100.0, 1000.0)
        < _band_energy(audio, 100.0, 1000.0) * 0.1
    )


def test_clipping_threshold_decreases_with_severity():
    audio = np.linspace(-1.0, 1.0, 1024, dtype=np.float32)[:, np.newaxis]

    mild = apply_audio_corruption(audio, "clipping", 1, SEED)
    severe = apply_audio_corruption(audio, "clipping", 5, SEED)

    assert CLIPPING_THRESHOLD[5] < CLIPPING_THRESHOLD[1]
    assert float(np.max(np.abs(severe))) < float(np.max(np.abs(mild)))


def test_drc_reduces_dynamic_range():
    audio = np.linspace(-1.0, 1.0, 4096, dtype=np.float32)[:, np.newaxis]

    compressed = apply_audio_corruption(audio, "dynamic_range_compression", 5, SEED)

    assert float(np.max(np.abs(compressed))) < float(np.max(np.abs(audio)))


def test_packet_dropout_inserts_gaps():
    audio = np.ones((SAMPLE_RATE, 1), dtype=np.float32)

    corrupted = apply_audio_corruption(
        audio,
        "packet_dropout_gaps",
        5,
        SEED,
        config={"sample_rate": SAMPLE_RATE},
    )

    assert int(np.sum(corrupted == 0.0)) > 0


def test_corruption_different_seed_can_change_output():
    audio = _sine(1000.0)

    first = apply_audio_corruption(audio, "additive_white_noise", 3, SEED)
    second = apply_audio_corruption(audio, "additive_white_noise", 3, (11, 30))

    assert not np.allclose(first, second)


def _delayed_tones(onset_s: float, freqs_hz: tuple[float, ...]) -> np.ndarray:
    """One second of silence-then-tone audio, one tone per channel."""
    t = np.arange(SAMPLE_RATE) / float(SAMPLE_RATE)
    gate = (t >= onset_s).astype(np.float32)[:, np.newaxis]
    tones = np.sin(2.0 * np.pi * np.asarray(freqs_hz)[np.newaxis, :] * t[:, None])
    return (0.5 * gate * tones).astype(np.float32)


def _peak_hz(x: np.ndarray, channel: int, start_s: float, stop_s: float) -> float:
    segment = x[int(start_s * SAMPLE_RATE) : int(stop_s * SAMPLE_RATE), channel]
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(segment.shape[0])))
    return float(np.argmax(spectrum) * SAMPLE_RATE / segment.shape[0])


def _onset_s(x: np.ndarray, channel: int) -> float:
    """Time at which the 256-sample RMS envelope first reaches half its peak."""
    frames = x[: x.shape[0] // 256 * 256, channel].reshape(-1, 256)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return float(np.argmax(rms >= 0.5 * rms.max()) * 256 / SAMPLE_RATE)


def test_time_stretch_slows_content_without_changing_pitch():
    audio = _delayed_tones(0.25, (500.0, 1500.0))

    stretched = apply_audio_corruption(
        audio, "time_stretch", 1, SEED, config={"factor": 1.2}
    )

    assert stretched.shape == audio.shape
    assert _onset_s(stretched, 0) == pytest.approx(0.25 * 1.2, abs=0.02)
    for channel, freq in enumerate((500.0, 1500.0)):
        assert _peak_hz(stretched, channel, 0.4, 0.9) == pytest.approx(freq, rel=5e-3)


def test_pitch_shift_moves_pitch_without_changing_timing():
    audio = _delayed_tones(0.25, (500.0, 1500.0))

    shifted = apply_audio_corruption(
        audio,
        "pitch_shift",
        1,
        SEED,
        config={"semitones": 4.0, "sample_rate": SAMPLE_RATE},
    )

    assert shifted.shape == audio.shape
    assert _onset_s(shifted, 0) == pytest.approx(0.25, abs=0.02)
    ratio = 2.0 ** (4.0 / 12.0)
    for channel, freq in enumerate((500.0, 1500.0)):
        assert _peak_hz(shifted, channel, 0.4, 0.9) == pytest.approx(
            freq * ratio, rel=5e-3
        )


@pytest.mark.parametrize(
    ("name", "config"),
    [
        ("time_stretch", {"factor": 0.0}),
        ("time_stretch", {"factor": float("nan")}),
        ("pitch_shift", {"semitones": float("inf")}),
    ],
)
def test_time_frequency_corruptions_reject_invalid_amounts(name, config):
    with pytest.raises(ValueError, match="finite"):
        apply_audio_corruption(_sine(1000.0), name, 1, SEED, config=config)
