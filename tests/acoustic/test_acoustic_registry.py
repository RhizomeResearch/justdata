from uuid import uuid4

import pytest

import justdata.acoustic  # noqa: F401
from justdata.acoustic.configs import AudioPreset
from justdata.acoustic.corruptions import (
    get_audio_corruption,
    has_audio_corruption,
    list_audio_corruptions,
    register_audio_corruption,
)
from justdata.acoustic.device.frontends import (
    DEVICE_FRONTENDS,
    get_device_frontend,
)
from justdata.core.registry import DATASET_REGISTRY, PRESET_REGISTRY
from justdata.core.sources import get_source_loader


def test_registry_duplicate_name_raises():
    name = f"unit_audio_corruption_{uuid4().hex}"

    @register_audio_corruption(name)
    def first(audio, severity, seed, config=None):
        del severity, seed, config
        return audio

    with pytest.raises(ValueError, match="already registered"):

        @register_audio_corruption(name)
        def second(audio, severity, seed, config=None):
            del severity, seed, config
            return audio


def test_registry_missing_name_raises_clear_error():
    with pytest.raises(ValueError, match="Unknown acoustic device frontend"):
        get_device_frontend("missing_frontend")

    with pytest.raises(
        ValueError, match="Audio corruption 'missing_corruption' not found"
    ):
        get_audio_corruption("missing_corruption")


def test_list_registries_returns_sorted_names():
    corruptions = list_audio_corruptions()
    assert corruptions == tuple(sorted(corruptions))
    assert "additive_white_noise" in corruptions
    assert has_audio_corruption("additive_white_noise")
    assert "raw_waveform" in DEVICE_FRONTENDS


def test_acoustic_datasets_presets_and_source_loaders_registered():
    for ds_name in ("esc50", "speech_commands", "audioset", "dcase2025_task1"):
        info = DATASET_REGISTRY.get(ds_name)
        assert info.modality == "acoustic"
        assert isinstance(PRESET_REGISTRY.get(info.default_preset), AudioPreset)

    for uri in (
        "hf:unit/ds",
        "tfds:speech_commands",
        "dcase2025:manifest.csv",
        "dcase2025_task1",
    ):
        assert callable(get_source_loader(uri))


@pytest.mark.parametrize("uri", ["hf_audio:unit/ds", "local_audio:manifest.csv"])
def test_removed_acoustic_uri_prefixes_point_to_replacements(uri):
    with pytest.raises(ValueError, match="was removed") as excinfo:
        get_source_loader(uri)
    assert "'hf:'" in str(excinfo.value)
    assert "justdata.sources" in str(excinfo.value)
