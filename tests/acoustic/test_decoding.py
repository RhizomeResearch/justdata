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
        lambda n: DCASE2025RecordSource([], split="train", max_samples=n),
        id="DCASE2025RecordSource",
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


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(
            PreprocessWaveformTransform(
                target_sample_rate=16000, channel_strategy="keep", max_samples=32
            ),
            id="PreprocessWaveformTransform",
        ),
        pytest.param(
            AdaptAcousticRecordTransform(max_samples=32),
            id="AdaptAcousticRecordTransform",
        ),
    ],
)
@pytest.mark.parametrize("payload_key", ["waveform", "audio"])
def test_in_memory_audio_arrays_respect_the_sample_budget(transform, payload_key):
    """Arrays from HF, TFDS raw PCM, or wrap() share the decoded-audio budget."""
    audio = np.zeros(33, dtype=np.float32)
    payload = audio if payload_key == "waveform" else {"array": audio}
    sample = {payload_key: payload, "sample_rate": 16000}

    with pytest.raises(ValueError, match="exceeding the budget of 32 samples"):
        transform(sample)

    sample[payload_key] = (
        audio[:32] if payload_key == "waveform" else {"array": audio[:32]}
    )
    assert transform(sample)["waveform"].shape[0] == 32


def test_windowed_audio_end_of_zero_means_open_ended():
    """Float window columns encode an open end as 0.0 (DCASE manifests rely on it)."""
    from justdata.acoustic.host.adapters import resolve_audio_window

    assert resolve_audio_window(None, None) is None
    assert resolve_audio_window(0.0, 0.0) is None
    assert resolve_audio_window(2.0, 0.0) == (2.0, None)
    assert resolve_audio_window(None, 1.5) == (0.0, 1.5)
    with pytest.raises(ValueError, match="greater than"):
        resolve_audio_window(2.0, 1.0)
    with pytest.raises(ValueError, match="greater than"):
        resolve_audio_window(1.0, 1.0)


def test_pyav_window_decoding_bounds_preroll_discards(tmp_path, write_wav_file):
    """A seek lands on the packet before the window; its discarded head is capped."""
    pytest.importorskip("av")
    rate = 16000
    path = write_wav_file(
        tmp_path / "ramp.wav", np.arange(2 * rate, dtype=np.int16), sample_rate=rate
    )
    # 8001 is not packet-aligned, so the decode must discard part of a packet.
    window = (8001 / rate, 12001 / rate)
    kwargs = {
        "label": "ramp.wav",
        "max_samples": 2 * rate,
        "desired_channels": None,
        "window": window,
        "fallback_sample_rate": None,
    }

    waveform, sr = decoding._decode_av_window(
        path, max_preroll_samples=2 * rate, **kwargs
    )
    assert int(sr) == rate
    assert waveform.shape == (4000, 1)
    np.testing.assert_allclose(
        waveform[[0, -1], 0] * 32768.0, [8001.0, 12000.0], atol=0.5
    )

    with pytest.raises(ValueError, match="pre-roll"):
        decoding._decode_av_window(path, max_preroll_samples=0, **kwargs)


def test_pyav_window_rejects_every_untimestamped_frame_after_a_seek(monkeypatch):
    """A later frame without pts is not placed by the sample counter after a seek."""
    from fractions import Fraction
    from types import SimpleNamespace

    rate = 16000
    time_base = Fraction(1, rate)

    def _frame(pts):
        return SimpleNamespace(
            pts=pts,
            time_base=time_base,
            sample_rate=rate,
            samples=4000,
            layout=SimpleNamespace(channels=[0]),
            format=SimpleNamespace(is_planar=True),
            to_ndarray=lambda: np.zeros((1, 4000), dtype=np.float32),
        )

    stream = SimpleNamespace(
        type="audio", rate=rate, channels=1, time_base=time_base, start_time=0
    )

    class _Container:
        streams = [stream]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def seek(self, *args, **kwargs):
            pass

        def demux(self, selected):
            for pts in (4000, None):
                yield SimpleNamespace(decode=lambda pts=pts: [_frame(pts)])

    monkeypatch.setattr(
        decoding,
        "_import_av",
        lambda: SimpleNamespace(open=lambda source, mode: _Container()),
    )
    with pytest.raises(ValueError, match="without a timestamp after seeking"):
        decoding._decode_av_window(
            "clip.m4a",
            label="clip.m4a",
            max_samples=2 * rate,
            desired_channels=None,
            window=(0.5, 1.0),
            fallback_sample_rate=None,
            max_preroll_samples=2 * rate,
        )


def test_unseekable_soundfile_windows_fall_back_to_pyav(
    tmp_path, write_wav_file, monkeypatch
):
    path = write_wav_file(tmp_path / "ramp.wav", np.arange(8, dtype=np.int16))
    decoded = (np.zeros((4, 1), np.float32), np.int32(16000))
    av_calls: list[object] = []

    def _unseekable(*args, **kwargs):
        raise decoding._UnseekableWindowError("ramp.wav has no seekable frame count")

    def _av(self, source, **kwargs):
        av_calls.append(kwargs["window"])
        return decoded

    monkeypatch.setattr(decoding, "_decode_soundfile", _unseekable)
    monkeypatch.setattr(AudioDecoder, "_decode_av_source", _av)
    assert AudioDecoder().decode_window(path, start_time=0.25, end_time=0.5) is decoded
    assert av_calls == [(0.25, 0.5)]
    with pytest.raises(ValueError, match="no seekable frame count"):
        AudioDecoder(allow_ffmpeg=False).decode_window(
            path, start_time=0.25, end_time=0.5
        )


def test_record_level_rates_reach_encoded_audio_decoders(
    tmp_path, write_wav_file, make_wav_bytes, monkeypatch
):
    """Header-less containers can only decode with the rate the record carries."""
    path = write_wav_file(
        tmp_path / "clip.wav", np.arange(8, dtype=np.int16), sample_rate=8000
    )
    seen: list[tuple[str, object]] = []

    def _spy(name):
        original = getattr(AudioDecoder, name)

        def wrapper(self, payload, **kwargs):
            seen.append((name, kwargs.get("fallback_sample_rate")))
            return original(self, payload, **kwargs)

        return wrapper

    for name in ("decode_window", "decode_file", "decode_bytes"):
        monkeypatch.setattr(AudioDecoder, name, _spy(name))

    PreprocessWaveformTransform(target_sample_rate=16000)(
        {"path": str(path), "sample_rate": 8000}
    )
    DecodeAudioTransform()({"path": str(path), "sample_rate": 8000})
    AudioDecoder().decode_payload(
        {
            "bytes": make_wav_bytes(np.zeros(8, np.int16), sample_rate=8000),
            "fallback_sample_rate": 8000,
        }
    )
    AudioDecoder().decode_payload(str(path), fallback_sample_rate=8000)
    # Nested calls (decode_window delegating to decode_file) must forward it too.
    assert {name for name, _ in seen} == {
        "decode_window",
        "decode_file",
        "decode_bytes",
    }
    assert all(rate == 8000 for _, rate in seen), seen


def test_encoded_mapping_rates_fall_back_in_declared_order(make_wav_bytes, monkeypatch):
    """A mapping's own rate wins over its fallback field, which wins over the caller's."""
    seen: list[object] = []
    original = AudioDecoder.decode_bytes

    def _spy(self, payload, **kwargs):
        seen.append(kwargs.get("fallback_sample_rate"))
        return original(self, payload, **kwargs)

    monkeypatch.setattr(AudioDecoder, "decode_bytes", _spy)
    data = make_wav_bytes(np.zeros(8, np.int16), sample_rate=8000)
    decoder = AudioDecoder()
    decoder.decode_payload(
        {"bytes": data, "sampling_rate": 8000, "fallback_sample_rate": 22050},
        fallback_sample_rate=44100,
    )
    decoder.decode_payload(
        {"bytes": data, "fallback_sample_rate": 8000}, fallback_sample_rate=44100
    )
    decoder.decode_payload({"bytes": data}, fallback_sample_rate=8000)
    assert seen == [8000, 8000, 8000]


def test_declared_rates_contradicting_the_header_raise(
    tmp_path, write_wav_file, make_wav_bytes
):
    data = make_wav_bytes(np.zeros(8, np.int16), sample_rate=16000)
    with pytest.raises(ValueError, match="contradicts"):
        AudioDecoder().decode_payload({"bytes": data, "sampling_rate": 8000})
    path = write_wav_file(
        tmp_path / "clip.wav", np.zeros(8, dtype=np.int16), sample_rate=16000
    )
    for sample in (
        {"path": str(path), "sample_rate": 8000},
        {"audio": {"bytes": data}, "sample_rate": 8000},
    ):
        with pytest.raises(ValueError, match="contradicts"):
            DecodeAudioTransform()(sample)
    # A caller fallback is not a declaration, and arrays carry no header.
    _, rate = AudioDecoder().decode_payload(data, fallback_sample_rate=8000)
    assert int(rate) == 16000
    out = DecodeAudioTransform()({"audio": np.zeros(4), "sample_rate": 8000})
    assert int(out["sample_rate"]) == 8000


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
