import numpy as np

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
