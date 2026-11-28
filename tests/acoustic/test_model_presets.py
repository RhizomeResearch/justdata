from dataclasses import replace

import numpy as np
import pytest

import justdata.acoustic  # noqa: F401
from justdata.acoustic.configs import (
    AudioPreset,
    FrontendConfig,
    MelConfig,
    expected_audio_static_shape,
)
from justdata.acoustic.presets import DCASE_CLASSES
from justdata.acoustic.schema import FEATURES, SAMPLE_RATE, WAVEFORM
from justdata.core.registry import DATASET_REGISTRY, PRESET_REGISTRY
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load

EXPECTED_HASHES = {
    "ast_audioset_16k_10s_fbank128": "fc9d18f6336f2b0f",
    "ast_esc50_16k_5s_fbank128": "bb1a55768794d0f9",
    "ast_speechcommands_16k_1s_fbank128": "ccb100ff9ff829f0",
    "audio_default_16k_waveform": "a86c17d5c15697ff",
    "audio_default_32k_logmel128": "daa3c39de8ce239b",
    "audio_default_32k_logmel64": "1625f251e7ec42df",
    "audioset_16k_10s_logmel64": "5988ffd652828c48",
    "audioset_32k_10s_logmel128": "a721d2a15f94b1bc",
    "audioset_32k_10s_logmel64": "e1636c3e80df8f71",
    "ced_base_16k_logmel64": "e569fed9bcc4a87d",
    "ced_mini_16k_logmel64": "e46bc766f7ea0cdc",
    "ced_small_16k_logmel64": "5767d54ce1eebb63",
    "ced_tiny_16k_logmel64": "4c92b1c0e984a3cc",
    "dcase2025_task1_ced_16k_1s": "f23e12ede14ac6ca",
    "dcase2025_task1_dymn_32k_1s": "2e337d412bacb5d8",
    "dcase2025_task1_efficientat_32k_1s": "2b77140dd8ef0c8c",
    "dcase2025_task1_efficientat_32k_1s_repeat_to_10s": "a4fbc26b976fd688",
    "dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s": "1c3fceeed4576793",
    "dcase2025_task1_native_44k_1s": "caf8a55d70859a2a",
    "dcase2025_task1_passt_32k_1s": "a3b76e5ab821520d",
    "dcase2025_task1_passt_32k_1s_repeat_to_10s": "c76af75ad5e92bd8",
    "dcase2025_task1_passt_32k_1s_zero_pad_to_10s": "2d5ced5eb8559177",
    "dymn_32k_10s_logmel128": "d435a2d9d5d5a726",
    "efficientat_32k_10s_logmel128": "d61c61865a5c7cc8",
    "panns_cnn14_16k_10s_logmel64": "e63c2e97f1db8a09",
    "panns_cnn14_32k_10s_logmel64": "eea297a6fead7ea8",
    "passt_32k_10s_logmel128": "de0d4ba612d865e8",
}

EXPECTED_SHAPES = {
    "audio_default_16k_waveform": (16000,),
    "audio_default_32k_logmel64": (101, 64),
    "audio_default_32k_logmel128": (101, 128),
    "audioset_32k_10s_logmel128": (1001, 128),
    "audioset_32k_10s_logmel64": (1001, 64),
    "audioset_16k_10s_logmel64": (1001, 64),
    "efficientat_32k_10s_logmel128": (1, 128, 1000),
    "dymn_32k_10s_logmel128": (1, 128, 1000),
    "dcase2025_task1_efficientat_32k_1s": (1, 128, 100),
    "dcase2025_task1_dymn_32k_1s": (1, 128, 100),
    "dcase2025_task1_native_44k_1s": (138, 128),
    "dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s": (1, 128, 1000),
    "dcase2025_task1_efficientat_32k_1s_repeat_to_10s": (1, 128, 1000),
    "passt_32k_10s_logmel128": (1, 128, 1000),
    "dcase2025_task1_passt_32k_1s": (1, 128, 100),
    "dcase2025_task1_passt_32k_1s_zero_pad_to_10s": (1, 128, 1000),
    "dcase2025_task1_passt_32k_1s_repeat_to_10s": (1, 128, 1000),
    "ced_tiny_16k_logmel64": (1001, 64),
    "ced_mini_16k_logmel64": (1001, 64),
    "ced_small_16k_logmel64": (1001, 64),
    "ced_base_16k_logmel64": (1001, 64),
    "dcase2025_task1_ced_16k_1s": (101, 64),
    "panns_cnn14_32k_10s_logmel64": (1001, 64),
    "panns_cnn14_16k_10s_logmel64": (1001, 64),
    "ast_audioset_16k_10s_fbank128": (1024, 128),
    "ast_esc50_16k_5s_fbank128": (512, 128),
    "ast_speechcommands_16k_1s_fbank128": (128, 128),
}


def _preset(name: str) -> AudioPreset:
    return AudioPreset.from_preset(name)


@pytest.mark.parametrize("name", sorted(EXPECTED_HASHES))
def test_preset_exists_serializes_hashes_and_has_declared_shape(name):
    preset = _preset(name)
    raw = preset.to_dict()

    assert preset.name == name
    assert preset.preprocess.resampler == "soxr"
    assert AudioPreset.from_json(preset.to_json()) == preset
    assert preset.hash() == EXPECTED_HASHES[name]
    assert set(raw["frontend"]) <= set(FrontendConfig.__dataclass_fields__)
    assert expected_audio_static_shape(preset) == EXPECTED_SHAPES[name]


@pytest.mark.parametrize("name", sorted(EXPECTED_HASHES))
def test_layout_and_label_transform_match_contract(name):
    preset = _preset(name)

    if name.startswith("dcase2025_task1"):
        assert preset.label_transform.mode == "index"
        assert preset.label_transform.num_classes == 10
        assert preset.label_transform.class_names == DCASE_CLASSES
    elif name.startswith(
        ("audioset", "efficientat", "dymn", "passt", "ced", "panns", "ast")
    ):
        assert preset.label_transform.mode == "multi_hot"
        if name.startswith("ast_esc50"):
            assert preset.label_transform.num_classes == 50
        elif name.startswith("ast_speechcommands"):
            assert preset.label_transform.num_classes == 35
        else:
            assert preset.label_transform.num_classes == 527
    else:
        assert preset.label_transform.mode == "index"

    if name.startswith(
        (
            "efficientat",
            "dymn",
            "dcase2025_task1_efficientat",
            "dcase2025_task1_dymn",
            "passt",
            "dcase2025_task1_passt",
        )
    ):
        assert preset.layout == "bcft"
    elif name.startswith(
        (
            "ced",
            "dcase2025_task1_ced",
            "dcase2025_task1_native",
            "panns",
            "audioset",
            "audio_default_32k",
            "ast",
        )
    ):
        assert preset.layout == "btf"
    else:
        assert preset.layout == "bt"


def test_golden_family_presets_report_frontend_golden_status():
    golden_prefixes = (
        "ast_",
        "efficientat_",
        "dymn_",
        "dcase2025_task1_efficientat_",
        "dcase2025_task1_dymn_",
        "passt_",
        "dcase2025_task1_passt_",
        "ced_",
        "dcase2025_task1_ced_",
        "panns_",
    )
    for name in EXPECTED_HASHES:
        if name.startswith(golden_prefixes):
            assert _preset(name).metadata["compatibility_status"] == "frontend_golden"


def test_dcase_native_preset_reports_declared_compatibility():
    preset = _preset("dcase2025_task1_native_44k_1s")

    assert preset.metadata == {
        "preset_version": 1,
        "model_family": "generic",
        "frontend_contract": "dcase2025-native-logmel-44k-v1",
        "compatibility_status": "declared",
    }


def test_efficientat_preset_fields():
    preset = _preset("efficientat_32k_10s_logmel128")

    assert preset.input_duration == 10.0
    assert preset.target_sample_rate == 32000
    assert preset.preprocess.channel_strategy == "mono_mean"
    assert preset.preprocess.normalize_waveform == "none"
    assert preset.frontend.stft is not None
    assert preset.frontend.stft.n_fft == 1024
    assert preset.frontend.stft.win_length == 800
    assert preset.frontend.stft.hop_length == 320
    assert preset.frontend.mel is not None
    assert preset.frontend.mel.n_mels == 128
    assert preset.frontend.mel.f_max == 15000.0
    assert preset.frontend.mel.mel_scale == "htk"
    assert preset.frontend.mel.filterbank_impl == "efficientat_kaldi"
    assert preset.frontend.norm.kind == "affine"
    assert preset.frontend.norm.scale == 0.2
    assert preset.frontend.norm.bias == 0.9


def test_dymn_preset_aliases_efficientat_frontend():
    efficientat = _preset("efficientat_32k_10s_logmel128")
    dymn = _preset("dymn_32k_10s_logmel128")

    assert dymn.frontend.to_dict() == efficientat.frontend.to_dict()
    assert dymn.preprocess.to_dict() == efficientat.preprocess.to_dict()


def test_passt_preset_win_length_800_not_1024():
    preset = _preset("passt_32k_10s_logmel128")

    assert preset.frontend.stft is not None
    assert preset.frontend.stft.n_fft == 1024
    assert preset.frontend.stft.win_length == 800
    assert preset.frontend.stft.hop_length == 320
    assert preset.frontend.mel is not None
    assert preset.frontend.mel.mel_scale == "htk"
    assert preset.frontend.mel.mel_norm == "none"
    assert preset.frontend.mel.filterbank_impl == "efficientat_kaldi"
    assert preset.metadata["patch_grid"]["input_tdim"] == 998


def test_passt_patchout_not_enabled_eval():
    preset = _preset("passt_32k_10s_logmel128")

    assert preset.train_augment["patchout"] == {
        "structured_frequency": 4,
        "structured_time": 40,
        "unstructured": 0,
    }
    assert "patchout" not in preset.eval_views


class _SingleWaveSource:
    def __init__(self, waveform: np.ndarray, sample_rate: int = 32000) -> None:
        self._waveform = waveform
        self._sample_rate = sample_rate

    def __len__(self) -> int:
        return 1

    def get_record_metadata(self, index: int) -> dict[str, object]:
        del index
        return {"example_id": "wave-0"}

    def __getitem__(self, index: int) -> dict[str, object]:
        del index
        return {
            WAVEFORM: self._waveform,
            SAMPLE_RATE: np.int32(self._sample_rate),
            "label": np.int64(0),
            "metadata": {"example_id": "wave-0"},
        }

    def source_digest(self) -> str:
        return "single-wave-passt"


def test_passt_assembled_pipeline_applies_patchout_after_frontend():
    preset = _preset("dcase2025_task1_passt_32k_1s")
    waveform = np.sin(np.linspace(0.0, 400.0, 32000, dtype=np.float32))[:, None]
    source = _SingleWaveSource(waveform, sample_rate=32000)

    train_opts = LoaderOptions(
        global_batch_size=1, mode="train", seed=13, num_workers=0
    )
    eval_opts = LoaderOptions(global_batch_size=1, mode="eval", seed=13, num_workers=0)

    train_bundle_1 = load(source, "dev_train_25", preset, loader_options=train_opts)
    train_bundle_2 = load(source, "dev_train_25", preset, loader_options=train_opts)
    eval_bundle = load(source, "dev_test", preset, loader_options=eval_opts)

    with train_bundle_1.iter_ready() as it1:
        first = next(it1)
    with train_bundle_2.iter_ready() as it2:
        second = next(it2)
    with eval_bundle.iter_ready() as it_eval:
        eval_batch = next(it_eval)

    assert eval_batch[FEATURES].shape == (1, 1, 128, 100)
    assert first[FEATURES].shape == (1, 1, 124, 60)
    np.testing.assert_array_equal(
        np.asarray(first[FEATURES]), np.asarray(second[FEATURES])
    )


def test_ced_preset_uses_16k_64mel():
    for name in (
        "ced_tiny_16k_logmel64",
        "ced_mini_16k_logmel64",
        "ced_small_16k_logmel64",
        "ced_base_16k_logmel64",
    ):
        preset = _preset(name)
        assert preset.target_sample_rate == 16000
        assert preset.frontend.name == "logmel"
        assert preset.frontend.mel is not None
        assert preset.frontend.mel.n_mels == 64
        assert preset.layout == "btf"


def test_dcase_presets_keep_1s_by_default():
    for name in (
        "dcase2025_task1_efficientat_32k_1s",
        "dcase2025_task1_dymn_32k_1s",
        "dcase2025_task1_passt_32k_1s",
        "dcase2025_task1_ced_16k_1s",
    ):
        preset = _preset(name)
        assert preset.input_duration == 1.0
        assert preset.segment.clip_duration == 1.0
        assert preset.segment.duration_policy == "keep_1s"


def test_dcase_10s_policy_explicit_in_name():
    explicit = {
        "dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s": "pad_to_model_duration",
        "dcase2025_task1_efficientat_32k_1s_repeat_to_10s": "repeat_pad_to_model_duration",
        "dcase2025_task1_passt_32k_1s_zero_pad_to_10s": "pad_to_model_duration",
        "dcase2025_task1_passt_32k_1s_repeat_to_10s": "repeat_pad_to_model_duration",
    }

    for name, policy in explicit.items():
        preset = _preset(name)
        assert "to_10s" in name
        assert preset.input_duration == 10.0
        assert preset.segment.clip_duration == 10.0
        assert preset.segment.duration_policy == policy


def test_preset_hash_includes_frontend():
    preset = _preset("efficientat_32k_10s_logmel128")
    assert preset.frontend.mel is not None
    changed = replace(
        preset,
        frontend=replace(
            preset.frontend, mel=replace(preset.frontend.mel, f_max=14000.0)
        ),
    )

    assert changed.hash() != preset.hash()


def test_preset_hash_includes_duration_policy():
    preset = _preset("dcase2025_task1_efficientat_32k_1s")
    changed = replace(
        preset,
        segment=replace(preset.segment, duration_policy="pad_to_model_duration"),
    )

    assert changed.hash() != preset.hash()


def test_model_presets_register_with_core_registry():
    preset = PRESET_REGISTRY.get("efficientat_32k_10s_logmel128")
    info = DATASET_REGISTRY.get("audioset")

    assert isinstance(preset, AudioPreset)
    assert info.modality == "acoustic"
    assert preset.name == "efficientat_32k_10s_logmel128"
    assert preset.frontend.stft is not None
    assert preset.frontend.stft.win_length == 800


def test_panns_reference_presets_use_documented_window_hop_and_mel_bins():
    p32 = _preset("panns_cnn14_32k_10s_logmel64")
    p16 = _preset("panns_cnn14_16k_10s_logmel64")

    assert p32.frontend.stft is not None
    assert p32.frontend.stft.sample_rate == 32000
    assert p32.frontend.stft.n_fft == 1024
    assert p32.frontend.stft.hop_length == 320
    assert p32.frontend.mel == MelConfig(
        n_mels=64,
        f_min=50.0,
        f_max=14000.0,
        mel_scale="slaney",
        mel_norm="slaney",
        filterbank_impl="slaney",
    )
    assert p16.frontend.stft is not None
    assert p16.frontend.stft.sample_rate == 16000
    assert p16.frontend.stft.n_fft == 512
    assert p16.frontend.stft.hop_length == 160
    assert p16.frontend.mel is not None
    assert p16.frontend.mel.f_max == 8000.0


def test_ast_presets_match_official_recipe_constants():
    audioset = _preset("ast_audioset_16k_10s_fbank128")
    esc50 = _preset("ast_esc50_16k_5s_fbank128")
    speech = _preset("ast_speechcommands_16k_1s_fbank128")

    assert audioset.frontend.name == "ast_kaldi_fbank"
    assert audioset.target_sample_rate == 16000
    assert audioset.frontend.stft is not None
    assert audioset.frontend.stft.n_fft == 512
    assert audioset.frontend.stft.win_length == 400
    assert audioset.frontend.stft.hop_length == 160
    assert audioset.metadata["ast"]["target_length"] == 1024
    assert audioset.metadata["ast"]["freqm"] == 48
    assert audioset.metadata["ast"]["timem"] == 192
    assert audioset.metadata["ast"]["mixup"] == 0.5
    assert audioset.metadata["ast"]["mean"] == -4.2677393
    assert audioset.metadata["ast"]["std"] == 4.5689974

    assert esc50.metadata["ast"]["target_length"] == 512
    assert esc50.metadata["ast"]["freqm"] == 24
    assert esc50.metadata["ast"]["timem"] == 96
    assert esc50.label_transform.num_classes == 50

    assert speech.metadata["ast"]["target_length"] == 128
    assert speech.metadata["ast"]["noise"] is True
    assert speech.label_transform.num_classes == 35
