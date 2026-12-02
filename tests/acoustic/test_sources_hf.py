import os
import subprocess
import sys

import numpy as np
import pytest

from justdata.acoustic.host.adapters import (
    standardize_waveform_layout,
    to_float32_waveform,
)
from justdata.acoustic.host.sources.hf import (
    _decode_hf_audio_value,
    load_huggingface_audio_splits,
)


class FakeHFDataset:
    def __init__(self, records):
        self.records = records
        self.column_names = list(records[0]) if records else []
        self.cast_calls = []

    def __getitem__(self, index):
        return self.records[index]

    def __len__(self):
        return len(self.records)

    def cast_column(self, column, feature):
        self.cast_calls.append((column, feature))
        return self


class FakeAudioDecoder:
    def __init__(self, array, sampling_rate):
        self.array = array
        self.sampling_rate = sampling_rate

    def __getitem__(self, key):
        if key == "array":
            return self.array
        if key == "sampling_rate":
            return self.sampling_rate
        raise KeyError(key)


@pytest.mark.parametrize(
    "dtype", [np.int16, np.int32, np.uint8, np.float32, np.float64]
)
def test_waveform_numpy_conversion_keeps_values_and_ownership(dtype):
    original = np.arange(24, dtype=dtype).reshape(2, 12)
    value = FakeAudioDecoder(original, 16000)
    result, sample_rate, path = _decode_hf_audio_value(
        value,
        max_samples=None,
        allow_ffmpeg=False,
        source="unit",
    )
    expected = standardize_waveform_layout(
        to_float32_waveform(original, input_dtype=original.dtype), layout_hint="ct"
    ).astype(np.float32)

    assert result.dtype == np.float32
    assert result.shape == (12, 2)
    assert result.tobytes() == expected.tobytes()
    assert int(sample_rate) == 16000
    assert path is None
    result[0, 0] = -99.0
    assert original[0, 0] == 0


def test_hf_audio_loader_uses_audio_column(monkeypatch, tmp_path):
    datasets = pytest.importorskip("datasets")
    calls = []
    fake = FakeHFDataset(
        [
            {
                "sound": {
                    "array": np.array([0.0, 0.5, -0.5], dtype=np.float32),
                    "sampling_rate": 8000,
                },
                "label": 3,
            }
        ]
    )

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return fake

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)

    src = load_huggingface_audio_splits(
        "hf_audio:unit/audio",
        ["train"],
        data_dir=tmp_path,
        audio_column="sound",
    )[0]
    sample = src[0]

    assert calls[0][1]["cache_dir"] == os.fspath(tmp_path / "hf" / "acoustic")
    assert sample["waveform"].shape == (3, 1)
    assert int(sample["sample_rate"]) == 8000
    assert int(sample["label"]) == 3


def test_hf_audio_loader_accepts_decoder_object(monkeypatch):
    datasets = pytest.importorskip("datasets")
    channels_first = np.stack(
        [
            np.linspace(-1.0, 1.0, 12, dtype=np.float32),
            np.linspace(1.0, -1.0, 12, dtype=np.float32),
        ]
    )
    fake = FakeHFDataset(
        [{"audio": FakeAudioDecoder(channels_first, 16000), "label": 1}]
    )
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: fake)

    src = load_huggingface_audio_splits("hf_audio:unit/audio", ["train"])[0]
    sample = src[0]

    np.testing.assert_allclose(sample["waveform"], channels_first.T)
    assert sample["waveform"].dtype == np.float32
    assert int(sample["sample_rate"]) == 16000


@pytest.mark.parametrize("source", ["path", "bytes"])
def test_hf_audio_loader_forces_decode_false_without_torchcodec(
    monkeypatch, tmp_path, source, make_wav_bytes
):
    datasets = pytest.importorskip("datasets")
    contents = make_wav_bytes([0.0, 0.5, -0.5], sample_rate=8000)
    path = tmp_path / "sample.wav"
    path.write_bytes(contents)
    audio = {
        "path": os.fspath(path) if source == "path" else None,
        "bytes": contents if source == "bytes" else None,
    }
    fake = FakeHFDataset([{"audio": audio, "label": 2}])
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: fake)

    src = load_huggingface_audio_splits("hf_audio:unit/audio", ["train"])[0]
    sample = src[0]

    assert fake.cast_calls
    assert fake.cast_calls[0][0] == "audio"
    assert fake.cast_calls[0][1].decode is False
    assert sample["waveform"].shape == (3, 1)
    assert int(sample["sample_rate"]) == 8000


@pytest.mark.parametrize(
    "rate_kwargs",
    [{}, {"target_sample_rate": 8000}, {"hf_audio_sampling_rate": 8000}],
)
def test_hf_audio_loader_missing_sampling_rate_raises(monkeypatch, rate_kwargs):
    datasets = pytest.importorskip("datasets")
    fake = FakeHFDataset([{"audio": np.zeros(4, dtype=np.float32), "label": 0}])
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: fake)

    src = load_huggingface_audio_splits(
        "hf_audio:unit/audio", ["train"], **rate_kwargs
    )[0]

    with pytest.raises(ValueError, match="must provide a sampling_rate"):
        _ = src[0]


def test_hf_audio_loader_missing_audio_column_raises(monkeypatch):
    datasets = pytest.importorskip("datasets")
    fake = FakeHFDataset(
        [
            {
                "other": {
                    "array": np.array([0.0], dtype=np.float32),
                    "sampling_rate": 8000,
                },
                "label": 0,
            }
        ]
    )
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: fake)

    with pytest.raises(ValueError, match="must contain audio column"):
        load_huggingface_audio_splits(
            "hf_audio:unit/audio",
            ["train"],
            audio_column="sound",
        )


def test_hf_audio_loader_resamples_on_read_with_decode_false(monkeypatch):
    datasets = pytest.importorskip("datasets")
    fake = FakeHFDataset(
        [
            {
                "sound": {
                    "array": np.zeros(160, dtype=np.float32),
                    "sampling_rate": 16000,
                },
                "label": 0,
            }
        ]
    )
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: fake)

    src = load_huggingface_audio_splits(
        "hf_audio:unit/audio",
        ["train"],
        audio_column="sound",
        hf_audio_sampling_rate=8000,
    )[0]

    assert fake.cast_calls
    assert fake.cast_calls[0][0] == "sound"
    assert fake.cast_calls[0][1].decode is False
    sample = src[0]
    assert int(sample["sample_rate"]) == 8000
    assert sample["waveform"].shape == (80, 1)


@pytest.mark.parametrize("arrow_table", [False, True])
def test_hf_audio_null_ids_fall_back_to_row_index(monkeypatch, arrow_table):
    datasets = pytest.importorskip("datasets")
    pa = pytest.importorskip("pyarrow")
    ids = ["a", None, None]
    fake = FakeHFDataset(
        [
            {
                "id": example_id,
                "audio": {
                    "array": np.zeros(4, dtype=np.float32),
                    "sampling_rate": 8000,
                },
                "label": 0,
            }
            for example_id in ids
        ]
    )
    if arrow_table:
        fake.data = pa.table({"id": ids})
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: fake)

    src = load_huggingface_audio_splits("hf_audio:unit/audio", ["train"])[0]

    sample_ids = [src[i]["metadata"]["example_id"] for i in range(len(ids))]
    metadata_ids = [src.get_record_metadata(i)["example_id"] for i in range(len(ids))]
    assert sample_ids == ["a", "1", "2"]
    assert metadata_ids == sample_ids


def test_hf_audio_module_import_firewall():
    code = (
        "import sys; import justdata.acoustic.host.sources.hf; "
        "bad = [m for m in ('jax','jaxlib','scipy','tensorflow','torch',"
        "'torchcodec','librosa','grain','soundfile','soxr','av') if m in sys.modules]; "
        "assert not bad, bad"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_hf_audio_uri_query_selects_columns(monkeypatch, tmp_path):
    datasets = pytest.importorskip("datasets")
    import justdata.acoustic  # noqa: F401
    from justdata.core.sources import get_source_loader

    fake = FakeHFDataset(
        [
            {
                "sound": {
                    "array": np.array([0.0, 0.25], dtype=np.float32),
                    "sampling_rate": 8000,
                },
                "target": 2,
            }
        ]
    )
    requested = []

    def load_dataset(name, *args, **kwargs):
        requested.append(name)
        return fake

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    loader = get_source_loader("hf_audio:unit/audio")

    (src,) = loader(
        "hf_audio:unit/audio?audio_column=sound&label_column=target",
        ["train"],
        data_dir=tmp_path,
    )
    assert requested == ["unit/audio"]
    sample = src[0]
    assert sample["waveform"].shape == (2, 1)
    assert int(sample["label"]) == 2

    with pytest.raises(ValueError, match="Unsupported hf_audio: option 'mask_column'"):
        loader("hf_audio:unit/audio?mask_column=m", ["train"], data_dir=tmp_path)
