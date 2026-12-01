import ast
from pathlib import Path

import numpy as np
import pytest

import justdata
from justdata.acoustic.host import decoding
from justdata.acoustic.host.adapters import AdaptAcousticRecordTransform
from justdata.acoustic.host.decoding import (
    MAX_DECODED_AUDIO_BYTES,
    MAX_DECODED_AUDIO_SAMPLES,
    AudioDecoder,
    DecodeAudioTransform,
    decode_audio_bytes,
    decode_wav_file,
)
from justdata.acoustic.host.preprocessing import PreprocessWaveformTransform
from justdata.acoustic.host.sources.dcase2025 import DCASE2025RecordSource
from justdata.acoustic.host.sources.hf import HFAudioRecordSource
from justdata.acoustic.host.sources.local import LocalAudioRecordSource

_BUDGETED_CONSTRUCTORS = [
    pytest.param(lambda n: AudioDecoder(max_samples=n), id="AudioDecoder"),
    pytest.param(
        lambda n: DecodeAudioTransform(max_samples=n), id="DecodeAudioTransform"
    ),
    pytest.param(
        lambda n: PreprocessWaveformTransform(target_sample_rate=16000, max_samples=n),
        id="PreprocessWaveformTransform",
    ),
    pytest.param(
        lambda n: AdaptAcousticRecordTransform(max_samples=n),
        id="AdaptAcousticRecordTransform",
    ),
    pytest.param(
        lambda n: decode_audio_bytes(b"x", max_samples=n), id="decode_audio_bytes"
    ),
    pytest.param(
        lambda n: LocalAudioRecordSource([], max_samples=n),
        id="LocalAudioRecordSource",
    ),
    pytest.param(
        lambda n: DCASE2025RecordSource([], split="train", max_samples=n),
        id="DCASE2025RecordSource",
    ),
    pytest.param(
        lambda n: HFAudioRecordSource(
            [], dataset_name="hf", split="train", max_samples=n
        ),
        id="HFAudioRecordSource",
    ),
]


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


def test_decoded_audio_budget_is_256_mib_of_float32_samples():
    assert MAX_DECODED_AUDIO_SAMPLES * 4 == MAX_DECODED_AUDIO_BYTES == 256 * 1024**2


def test_decoded_audio_budget_is_not_repeated_as_a_literal():
    budget = 256 * 1024**2 // 4
    package_root = Path(justdata.__file__).parent
    owner = Path(decoding.__file__)
    literals = [
        f"{path.relative_to(package_root)}:{node.lineno}"
        for path in sorted(package_root.rglob("*.py"))
        if path != owner
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value == budget
    ]
    assert literals == []


@pytest.mark.parametrize("construct", _BUDGETED_CONSTRUCTORS)
@pytest.mark.parametrize("max_samples", [MAX_DECODED_AUDIO_SAMPLES + 1, 0, True, 1.5])
def test_max_samples_rejects_values_outside_the_default_budget(construct, max_samples):
    with pytest.raises(ValueError, match="max_samples"):
        construct(max_samples)


@pytest.mark.parametrize(
    "construct",
    [p for p in _BUDGETED_CONSTRUCTORS if p.id != "decode_audio_bytes"],
)
def test_max_samples_accepts_the_default_budget(construct):
    construct(MAX_DECODED_AUDIO_SAMPLES)


@pytest.mark.parametrize(
    ("payload", "fallback", "expected"),
    [
        (
            {"array": np.zeros(4), "sampling_rate": None, "sample_rate": 8000},
            None,
            8000,
        ),
        ({"array": None, "waveform": np.zeros(4), "sample_rate": 8000}, None, 8000),
        (
            {"array": np.zeros(4), "sampling_rate": None, "sample_rate": None},
            22050,
            22050,
        ),
    ],
    ids=["sampling_rate_none", "array_none", "both_rates_none"],
)
def test_decode_payload_rate_chain_skips_present_none_values(
    payload, fallback, expected
):
    waveform, sample_rate = AudioDecoder().decode_payload(
        payload, fallback_sample_rate=fallback
    )

    assert waveform.shape == (4, 1)
    assert int(sample_rate) == expected


def test_decode_audio_transform_falls_back_to_sampling_rate_when_rate_key_is_none():
    sample = {
        "audio": np.zeros(4, np.float32),
        "sample_rate": None,
        "sampling_rate": 8000,
    }

    result = DecodeAudioTransform()(sample)

    assert int(result["sample_rate"]) == 8000


def test_decode_audio_transform_decodes_path_sample(tmp_path, write_wav_file):
    path = write_wav_file(tmp_path / "sample.wav", np.arange(8, dtype=np.int16))
    transform = DecodeAudioTransform()

    result = transform({"path": str(path)})

    assert result["waveform"].shape == (8, 1)
    assert result["waveform"].dtype == np.float32
    assert int(result["sample_rate"]) == 16000
