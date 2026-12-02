import copy
from dataclasses import dataclass
from typing import get_args

import numpy as np
import pytest

from justdata.acoustic import configs
from justdata.acoustic.configs import (
    RandomGainConfig,
    WaveformAugmentName,
    _normalize_aug_specs,
)
from justdata.acoustic.host.waveform_augment import (
    _WAVEFORM_AUGMENT_FNS,
    normalize_waveform_augment_specs,
    random_gain,
)


def _normalize_spec_specs(raw):
    return _normalize_aug_specs(raw, canonical={"patchout": "passt_patchout"})


def _normalize_batch_specs(raw):
    return _normalize_aug_specs(
        raw, canonical={"cutmix": "cutmix_spec", "mixstyle": "batch_mixstyle"}
    )


NORMALIZERS = (
    normalize_waveform_augment_specs,
    _normalize_spec_specs,
    _normalize_batch_specs,
)


@pytest.mark.parametrize("normalize", NORMALIZERS)
def test_spec_forms_preserve_order_precedence_and_input(normalize):
    source = [
        None,
        "first",
        {"name": 7, "prob": 0.5},
        {
            "disabled": False,
            "missing": None,
            "enabled": True,
            "outer": {"name": "inner", "prob": 0.25},
            "configured": 0,
        },
        [["last"]],
    ]
    original = copy.deepcopy(source)

    assert normalize(source) == [
        {"name": "first"},
        {"name": "7", "prob": 0.5},
        {"name": "enabled"},
        {"name": "inner", "prob": 0.25},
        {"name": "configured", "config": 0},
        {"name": "last"},
    ]
    assert source == original


@pytest.mark.parametrize("normalize", NORMALIZERS)
def test_explicit_spec_is_copied(normalize):
    source = {"name": "first", "prob": 0.5}
    normalized = normalize(source)
    normalized[0]["prob"] = 1.0
    assert source["prob"] == 0.5


def test_waveform_augment_names_match_literal_alias():
    names = {
        "random_gain",
        "time_shift",
        "random_time_shift",
        "random_crop",
        "additive_noise",
        "colored_noise",
        "polarity_inversion",
        "random_clipping",
        "dynamic_range_compression",
        "rir_convolution",
        "speed_perturb",
        "codec_simulation",
    }
    assert set(get_args(WaveformAugmentName)) == names
    assert set(_WAVEFORM_AUGMENT_FNS) == names
    assert configs._WAVEFORM_AUG_NAMES == names


@pytest.mark.parametrize("name", ["cutmix", "mixstyle", "patchout"])
def test_waveform_does_not_resolve_other_stage_aliases(name):
    for source in (name, {"name": name}, {name: True}):
        assert normalize_waveform_augment_specs(source) == [{"name": name}]


def test_waveform_random_time_shift_alias_normalizes_to_time_shift():
    for source in (
        "random_time_shift",
        {"name": "random_time_shift"},
        {"random_time_shift": True},
    ):
        assert normalize_waveform_augment_specs(source) == [{"name": "time_shift"}]

    assert normalize_waveform_augment_specs(
        {"random_time_shift": {"prob": 1.0, "mode": "zero"}}
    ) == [{"name": "time_shift", "prob": 1.0, "mode": "zero"}]
    assert normalize_waveform_augment_specs({"colored_noise": {"prob": 0.5}}) == [
        {"name": "colored_noise", "prob": 0.5}
    ]


def test_patchout_alias_maps_to_passt_patchout():
    assert _normalize_spec_specs({"patchout": True}) == [{"name": "passt_patchout"}]
    assert _normalize_spec_specs("patchout") == [{"name": "passt_patchout"}]


@pytest.mark.parametrize(
    "alias,canonical", [("cutmix", "cutmix_spec"), ("mixstyle", "batch_mixstyle")]
)
def test_batch_aliases_normalize_canonically(alias, canonical):
    for source in (alias, {"name": alias}, {alias: True}):
        assert _normalize_batch_specs(source) == [{"name": canonical}]


@dataclass
class GateConfig:
    prob: float = 0.0


@pytest.mark.parametrize(
    "config", [{"prob": 0.0}, GateConfig(), RandomGainConfig(prob=0.0)]
)
def test_waveform_augmentation_overrides_win_over_mapping_and_dataclass_configs(config):
    x = np.arange(32, dtype=np.float32).reshape(4, 8)
    original = copy.deepcopy(config)

    disabled = random_gain(
        x, min_db=6.0, max_db=6.0, config=config, prob=None, seed=[7, 13]
    )
    np.testing.assert_array_equal(disabled, x)

    actual = random_gain(
        x, min_db=6.0, max_db=6.0, config=config, prob=1.0, seed=[7, 13]
    )
    expected = random_gain(
        x, min_db=6.0, max_db=6.0, config=None, prob=1.0, seed=[7, 13]
    )
    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual, x)
    assert config == original


def test_invalid_waveform_augmentation_config_raises_type_error():
    with pytest.raises(TypeError, match="config must be a"):
        random_gain(np.ones((4, 1), dtype=np.float32), config=object())
