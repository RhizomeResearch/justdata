import numpy as np
import pytest

import justdata.acoustic  # noqa: F401
from justdata.acoustic.host.adapters import (
    adapt_acoustic_sample,
    speech_commands_adapter,
    to_float32_waveform,
)
from justdata.core.registry import DATASET_REGISTRY


def _adapted_sample():
    return adapt_acoustic_sample(
        {
            "waveform": np.ones((8,), dtype=np.float32),
            "sample_rate": np.int32(4),
            "label": np.int64(1),
            "source_id": "source-a",
            "clip_id": "clip-a",
        }
    )


def test_no_default_peak_normalization():
    audio = np.array([0.25, 0.5], dtype=np.float32)

    result = to_float32_waveform(audio)

    np.testing.assert_allclose(result, [0.25, 0.5])


def test_adapter_sets_duration():
    sample = _adapted_sample()

    assert np.isclose(float(sample["duration"]), 2.0)


def test_adapter_sets_original_sample_rate():
    sample = _adapted_sample()

    assert int(sample["metadata"]["original_sample_rate"]) == 4


def test_adapter_preserves_source_id():
    sample = _adapted_sample()

    assert sample["metadata"]["source_id"] == "source-a"


def test_speech_commands_adapter_supplies_default_sample_rate():
    sample = speech_commands_adapter(
        {
            "audio": np.array([0, 16384, -16384], dtype=np.int16),
            "label": np.int64(2),
        }
    )

    assert int(sample["sample_rate"]) == 16000
    assert sample["waveform"].dtype == np.float32
    assert sample["waveform"].shape == (3, 1)
    assert int(sample["label"]) == 2
    assert sample["metadata"]["dataset"] == "speech_commands"


def test_speech_commands_adapter_preserves_explicit_sample_rate():
    sample = speech_commands_adapter(
        {
            "audio": np.ones((4,), dtype=np.int16),
            "label": np.int64(1),
            "sample_rate": np.int32(8000),
        }
    )

    assert int(sample["sample_rate"]) == 8000


def test_speech_commands_adapter_preserves_sampling_rate_alias():
    sample = speech_commands_adapter(
        {
            "audio": np.ones((4,), dtype=np.int16),
            "label": np.int64(1),
            "sampling_rate": np.int32(22050),
        }
    )

    assert int(sample["sample_rate"]) == 22050


def test_dataset_registrations_resolve_acoustic_modality():
    for dataset in ("esc50", "speech_commands", "audioset", "dcase2025_task1"):
        info = DATASET_REGISTRY.get(dataset)
        assert info.modality == "acoustic"
        assert info.default_preset


@pytest.mark.parametrize(
    ("payload_rate", "record_rate"),
    [(None, None), (8000, None), (None, 8000), (8000, 8000)],
)
def test_adapter_uses_decoded_header_rate_for_encoded_audio(
    payload_rate, record_rate, make_wav_bytes
):
    payload: dict = {"bytes": make_wav_bytes(8000, sample_rate=8000)}
    if payload_rate is not None:
        payload["sampling_rate"] = payload_rate
    sample: dict = {"audio": payload}
    if record_rate is not None:
        sample["sample_rate"] = record_rate

    result = adapt_acoustic_sample(sample, default_sample_rate=16000)

    assert result["waveform"].shape == (8000, 1)
    assert int(result["sample_rate"]) == 8000
    assert int(result["metadata"]["original_sample_rate"]) == 8000


@pytest.mark.parametrize(
    ("payload_rate", "record_key"),
    [(16000, None), (None, "sample_rate"), (None, "sampling_rate")],
)
def test_adapter_rejects_declared_rate_contradicting_decoded_header(
    payload_rate, record_key, make_wav_bytes
):
    payload: dict = {"bytes": make_wav_bytes(8000, sample_rate=8000)}
    if payload_rate is not None:
        payload["sampling_rate"] = payload_rate
    sample: dict = {"audio": payload}
    if record_key is not None:
        sample[record_key] = 16000

    with pytest.raises(ValueError, match=r"16000.*8000|8000.*16000"):
        adapt_acoustic_sample(sample)


@pytest.mark.parametrize("layout_hint", ["auto", "tc", "ct"])
def test_adapter_layout_hint_never_transposes_decoded_audio(
    layout_hint, make_wav_bytes
):
    stereo = np.zeros((100, 2), dtype=np.int16)
    sample = {"audio": {"bytes": make_wav_bytes(stereo, sample_rate=8000)}}

    result = adapt_acoustic_sample(sample, layout_hint=layout_hint)

    assert result["waveform"].shape == (100, 2)


def test_adapter_layout_hint_still_orients_in_memory_arrays():
    sample = {"waveform": np.zeros((2, 100), np.float32), "sample_rate": 8000}

    result = adapt_acoustic_sample(sample, layout_hint="ct")

    assert result["waveform"].shape == (100, 2)
