import numpy as np
import pytest

from justdata.acoustic.host.decoding import (
    AudioDecoder,
    DecodeAudioTransform,
    decode_wav_file,
)


def test_decode_wav_float32_range(tmp_path, write_wav_file):
    path = write_wav_file(
        tmp_path / "mono.wav",
        np.array([-32768, 0, 32767], dtype=np.int16),
    )

    waveform, sample_rate = decode_wav_file(path)

    assert waveform.dtype == np.float32
    assert int(sample_rate) == 16000
    assert waveform.min() >= -1.0
    assert waveform.max() <= 1.0
    assert np.isclose(waveform[0, 0], -1.0)


def test_decode_wav_shape_t_c_for_mono(tmp_path, write_wav_file):
    path = write_wav_file(tmp_path / "mono.wav", np.arange(4, dtype=np.int16))

    waveform, _ = decode_wav_file(path)

    assert waveform.shape == (4, 1)


def test_decode_wav_shape_t_c_for_stereo(tmp_path, write_wav_file):
    data = np.stack(
        [
            np.arange(4, dtype=np.int16),
            np.arange(10, 14, dtype=np.int16),
        ],
        axis=1,
    )
    path = write_wav_file(tmp_path / "stereo.wav", data)

    waveform, _ = decode_wav_file(path)

    assert waveform.shape == (4, 2)


def test_audio_decoder_enforces_max_samples_budget(tmp_path, write_wav_file):
    path = write_wav_file(tmp_path / "long.wav", np.zeros(128, dtype=np.int16))
    decoder = AudioDecoder(max_samples=32)

    with pytest.raises(ValueError, match="exceed"):
        decoder.decode_file(path)


def test_decode_audio_transform_decodes_path_sample(tmp_path, write_wav_file):
    path = write_wav_file(tmp_path / "sample.wav", np.arange(8, dtype=np.int16))
    transform = DecodeAudioTransform()

    result = transform({"path": str(path)})

    assert result["waveform"].shape == (8, 1)
    assert result["waveform"].dtype == np.float32
    assert int(result["sample_rate"]) == 16000
