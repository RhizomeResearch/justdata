from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

import xylax.acoustic  # noqa: F401
from xylax.acoustic.configs import (
    AudioPreset,
    FrontendConfig,
    MelConfig,
    expected_audio_static_shape,
)
from xylax.acoustic.presets import DCASE_CLASSES
from xylax.acoustic.schema import FEATURES, SAMPLE_RATE, WAVEFORM
from xylax.core.registry import DATASET_REGISTRY, PRESET_REGISTRY
from xylax.core.specs import LoaderOptions
from xylax.jax.loader import load

EXPECTED_HASHES = {
    "ast_audioset_16k_10s_fbank128": "fc9d18f6336f2b0f",
    "ast_esc50_16k_5s_fbank128": "bb1a55768794d0f9",
    "ast_speechcommands_16k_1s_fbank128": "3d6c987cfff48549",
    "audio_default_16k_waveform": "a86c17d5c15697ff",
    "audio_default_32k_logmel128": "daa3c39de8ce239b",
    "audio_default_32k_logmel64": "1625f251e7ec42df",
    "audioset_16k_10s_logmel64": "5988ffd652828c48",
    "audioset_32k_10s_logmel128": "a721d2a15f94b1bc",
    "audioset_32k_10s_logmel64": "e1636c3e80df8f71",
    "beats_16k_10s_fbank128": "850e2f71510c2d3a",
    "ced_base_16k_logmel64": "e569fed9bcc4a87d",
    "ced_mini_16k_logmel64": "e46bc766f7ea0cdc",
    "ced_small_16k_logmel64": "5767d54ce1eebb63",
    "ced_tiny_16k_logmel64": "4c92b1c0e984a3cc",
    "dcase2025_task1_ced_16k_1s": "f23e12ede14ac6ca",
    "dcase2025_task1_dymn_32k_1s": "2e337d412bacb5d8",
    "dcase2025_task1_efficientat_32k_1s": "2b77140dd8ef0c8c",
    "dcase2025_task1_efficientat_32k_1s_repeat_to_10s": "a4fbc26b976fd688",
    "dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s": "1c3fceeed4576793",
    "dcase2025_task1_native_44k_1s": "9409b367a560d7bd",
    "dcase2025_task1_passt_32k_1s": "4a905629df8d371a",
    "dcase2025_task1_passt_32k_1s_repeat_to_10s": "9ea79dc79b0015a6",
    "dcase2025_task1_passt_32k_1s_zero_pad_to_10s": "7d2a19d63db63e42",
    "dymn_32k_10s_logmel128": "d435a2d9d5d5a726",
    "efficientat_32k_10s_logmel128": "d61c61865a5c7cc8",
    "esc50_32k_5s_logmel128": "0c04f3ca10b858fc",
    "panns_cnn14_16k_10s_logmel64": "e63c2e97f1db8a09",
    "panns_cnn14_32k_10s_logmel64": "eea297a6fead7ea8",
    "passt_32k_10s_logmel128": "255d9a8a724d95ca",
    "speechcommands12_16k_1s_waveform": "3088852459bca75b",
    "speechcommands35_16k_1s_waveform": "104adc088671ea80",
    "urbansound8k_32k_4s_logmel128": "ea5d9cc816bbb8bf",
    "whisper_16k_30s_logmel128": "1045a2eb352cf65b",
    "whisper_16k_30s_logmel80": "35a0f4af1d2d95f5",
}

# Frozen `preset_hash()` values: any change here is a preset contract change.
EXPECTED_PRESET_HASHES = {
    "ast_audioset_16k_10s_fbank128": "be274b7bf6f2f9a284375638b4dd776feace7bf52d73a50a64ec896658e18cb5",
    "ast_esc50_16k_5s_fbank128": "b8cab25b7123fddd3f9d145838cf3ecd9a2fbed1e1b14dd2315b84dadecd5308",
    "ast_speechcommands_16k_1s_fbank128": "11038dd5ce998583da89513c2973863b2dc468a912554efc0b7dd63712473af8",
    "audio_default_16k_waveform": "61f5c5da9be301ddce82856846dcd89c8038b9d94f82279200c1ee273a68e8be",
    "audio_default_32k_logmel128": "721f81f819316b47a3d0e4fe75808cad25f1389c29ef6fb090ee96a2776965f1",
    "audio_default_32k_logmel64": "41659903adffac43c18532075bcd88666aba7aa3c804ce0800b885a604cafbf7",
    "audioset_16k_10s_logmel64": "bc7d2f0aa2d16c605f06782e2474deca12ea702a3c8d76c01dac00f599eb7dff",
    "audioset_32k_10s_logmel128": "b4963592768256a17b0287599e334d28bbdc0f2b1cf168469ba07930ab435efc",
    "audioset_32k_10s_logmel64": "f660b3f14bd7eb0e515b2aaa38fe46438e32627d323387ed036d550f1ae6128d",
    "beats_16k_10s_fbank128": "34c9ca1b2651dfcde8faa3425d8c9ab0f07285d2e2ea85c13cdc60eca3f83110",
    "ced_base_16k_logmel64": "43d3ca8bcff6b9773d5d12d7b234e13f78a0afb48329d10b08254e7957b49d20",
    "ced_mini_16k_logmel64": "f1b253e3497a4a957fcfaaecc0456ca59cebcf503dd35ac49cc34f8295e76bcd",
    "ced_small_16k_logmel64": "e7692ded52813d8dc9c2803455387e9ffc81b6f246dd2e65cc3f1017e5863380",
    "ced_tiny_16k_logmel64": "79f4d3716589e793c4247a1e02c7d4040e3d6898e6fc4de9eaa29ac92f6a1075",
    "dcase2025_task1_ced_16k_1s": "c05204ae5a431ca96b0c25973d5b5a3568a32b7536a2a829c46792bc41ada14c",
    "dcase2025_task1_dymn_32k_1s": "ef23b56b8d5f8cbc5fb1c8fd9d520ece45dbd8f6c2e62ee7f6d32a58f61d9e27",
    "dcase2025_task1_efficientat_32k_1s": "d5ce58d2bfb5010c94404229115b6f6c1338a0f3d915f57796a219839770253d",
    "dcase2025_task1_efficientat_32k_1s_repeat_to_10s": "11895202d6c01a266c462c4fa5d4c19512dee72f52b0b88cc931e2d9e654bbd8",
    "dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s": "3566c0af082845f478b65049775ab28eec35ab574f035e821c787448167411ff",
    "dcase2025_task1_native_44k_1s": "55aea18a2876354ab5e6e10c624c55a77cd9c8bb8e1a3ebe53ab111c12d856d6",
    "dcase2025_task1_passt_32k_1s": "e9b53db52b48e3eede5e51362eeb55d23a2651be2a2843340cd59360e317cda2",
    "dcase2025_task1_passt_32k_1s_repeat_to_10s": "9bf5d14a34311ebe87b7e5f44191c79d3b0ab5cd4271fe4ed63d3f7615a83c68",
    "dcase2025_task1_passt_32k_1s_zero_pad_to_10s": "422556a6cc91f4fb73929b5fd516c65de7d8830ccbb7da1f3237aa8ae7a8251f",
    "dymn_32k_10s_logmel128": "a474c497e5e7854fe299f63e61fe9ba7d256c102ead035fec9053ff3d6529079",
    "efficientat_32k_10s_logmel128": "243d76ea96629c8fa7d89c4eeeb3f0e93b863632796ca287242252187c4aa667",
    "esc50_32k_5s_logmel128": "228f35cf79a0b0da72f688fedd2ac59aac75658adf870c146e6bb57806416834",
    "panns_cnn14_16k_10s_logmel64": "102237318d36468216ff3f0016b381745ba20d5aab07c0eb37f1b8c57a5cd860",
    "panns_cnn14_32k_10s_logmel64": "2e7641ca1eaa849c9321346c70fb76dd9c65f6fe7835cca21f2c738cd012e1e1",
    "passt_32k_10s_logmel128": "c73bbb1f36c343632502abbf6d70a7730a8225be6e431d03324e0554b6bf9063",
    "speechcommands12_16k_1s_waveform": "66a545dd7dfc61be5bc54ecae9996840f06f2a31d790d8388c1bdc28d181b492",
    "speechcommands35_16k_1s_waveform": "1bea6e553bee2d32027ea62ad41c1937d5233bf7c80e568d16838ad846259301",
    "urbansound8k_32k_4s_logmel128": "d984d3d89f4f9b5b467fb3029375e7acf4c4e58b5f82c1d0daeef8bba0410dbc",
    "whisper_16k_30s_logmel128": "cdbcfc28319a1890b821c4ef490543ee43af1d3b55777363864694987a315a42",
    "whisper_16k_30s_logmel80": "a75d921db21eeaabfd9c2a993cb333baf1caa331231ccae18369216495f0ca7e",
}


def _builtin_preset_names(modality_module: str) -> set[str]:
    """List built-in presets from a fresh interpreter, free of test-registered presets."""
    code = (
        f"import json, {modality_module}\n"
        "from xylax.core.registry import PRESET_REGISTRY\n"
        "print(json.dumps(PRESET_REGISTRY.list()))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(json.loads(result.stdout))


EXPECTED_SHAPES = {
    "beats_16k_10s_fbank128": (998, 128),
    "whisper_16k_30s_logmel80": (80, 3000),
    "whisper_16k_30s_logmel128": (128, 3000),
    "esc50_32k_5s_logmel128": (501, 128),
    "urbansound8k_32k_4s_logmel128": (401, 128),
    "speechcommands12_16k_1s_waveform": (16000,),
    "speechcommands35_16k_1s_waveform": (16000,),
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


def test_every_builtin_acoustic_preset_hash_is_pinned():
    builtin = _builtin_preset_names("xylax.acoustic")
    assert builtin == set(EXPECTED_HASHES) == set(EXPECTED_PRESET_HASHES)


@pytest.mark.parametrize("name", sorted(EXPECTED_HASHES))
def test_preset_exists_serializes_hashes_and_has_declared_shape(name):
    preset = _preset(name)
    raw = preset.to_dict()

    assert preset.name == name
    assert preset.preprocess.resampler == "soxr"
    assert AudioPreset.from_json(preset.to_json()) == preset
    assert preset.hash() == EXPECTED_HASHES[name]
    assert preset.preset_hash() == EXPECTED_PRESET_HASHES[name]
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
        ("audioset", "efficientat", "dymn", "passt", "ced", "panns", "ast", "beats")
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
            "beats",
            "esc50",
            "urbansound8k",
        )
    ):
        assert preset.layout == "btf"
    elif name.startswith("whisper"):
        assert preset.layout == "bft"
    else:
        assert preset.layout == "bt"


def test_golden_family_presets_report_frontend_golden_status():
    golden_prefixes = (
        "ast_",
        "whisper_",
        "beats_",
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


def test_passt_patchout_is_model_side():
    preset = _preset("passt_32k_10s_logmel128")

    assert "patchout" not in preset.train_augment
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


def test_passt_preserves_full_frontend_shape_for_token_patchout():
    preset = _preset("dcase2025_task1_passt_32k_1s")
    waveform = np.sin(np.linspace(0.0, 400.0, 32000, dtype=np.float32))[:, None]
    source = _SingleWaveSource(waveform, sample_rate=32000)

    train_opts = LoaderOptions(
        global_batch_size=1, mode="train", seed=13, num_workers=0
    )
    eval_opts = LoaderOptions(global_batch_size=1, mode="eval", seed=13, num_workers=0)

    train_bundle_1 = load(source, preset, loader_options=train_opts)
    train_bundle_2 = load(source, preset, loader_options=train_opts)
    eval_bundle = load(source, preset, loader_options=eval_opts)

    with train_bundle_1.iter_ready() as it1:
        first = next(it1)
    with train_bundle_2.iter_ready() as it2:
        second = next(it2)
    with eval_bundle.iter_ready() as it_eval:
        eval_batch = next(it_eval)

    assert eval_batch[FEATURES].shape == (1, 1, 128, 100)
    assert first[FEATURES].shape == (1, 1, 128, 100)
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
