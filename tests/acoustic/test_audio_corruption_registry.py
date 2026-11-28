from uuid import uuid4

import numpy as np
import pytest

from justdata.acoustic.corruptions import (
    apply_audio_corruption,
    get_audio_corruption,
    has_audio_corruption,
    list_audio_corruption_versions,
    list_audio_corruptions,
    register_audio_corruption,
)
from justdata.acoustic.host.corruptions import (
    DEFAULT_AUDIO_CORRUPTION_VERSION,
    AudioCorruptionTransform,
)
from justdata.core.registry import ACOUSTIC_CORRUPTION_REGISTRY


def test_register_audio_corruption_duplicate_raises():
    name = f"unit_audio_corruption_{uuid4().hex}"

    @register_audio_corruption(name)
    def first(audio_or_features, severity, seed, config=None):
        del severity, seed, config
        return audio_or_features

    with pytest.raises(ValueError, match="already registered"):

        @register_audio_corruption(name)
        def second(audio_or_features, severity, seed, config=None):
            del severity, seed, config
            return audio_or_features


def test_unknown_audio_corruption_raises():
    audio = np.zeros((16, 1), dtype=np.float32)

    with pytest.raises(
        ValueError, match="Audio corruption 'missing_corruption' not found"
    ):
        apply_audio_corruption(
            audio,
            "missing_corruption",
            severity=1,
            seed=(1, 2),
        )


def test_severity_rejected_out_of_range():
    audio = np.zeros((16, 1), dtype=np.float32)
    seed = (1, 2)

    with pytest.raises(ValueError, match="severity"):
        apply_audio_corruption(audio, "additive_white_noise", severity=0, seed=seed)

    with pytest.raises(ValueError, match="severity"):
        apply_audio_corruption(audio, "additive_white_noise", severity=6, seed=seed)


def test_audio_corruptions_registered():
    names = list_audio_corruptions()

    expected = {
        "identity",
        "additive_white_noise",
        "additive_pink_noise",
        "additive_brown_noise",
        "background_noise",
        "reverb_rir",
        "band_pass",
        "low_pass",
        "high_pass",
        "equalization_tilt",
        "clipping",
        "dynamic_range_compression",
        "codec_compression",
        "resampling_degradation",
        "time_stretch",
        "pitch_shift",
        "packet_dropout_gaps",
        "device_ir",
    }
    assert expected.issubset(set(names))
    assert names == tuple(sorted(names))
    for name in expected:
        assert list_audio_corruption_versions(name) == (
            DEFAULT_AUDIO_CORRUPTION_VERSION,
        )
        assert has_audio_corruption(name, version=DEFAULT_AUDIO_CORRUPTION_VERSION)
        assert ACOUSTIC_CORRUPTION_REGISTRY.has(name)
        assert ACOUSTIC_CORRUPTION_REGISTRY.has(
            f"{name}@{DEFAULT_AUDIO_CORRUPTION_VERSION}"
        )


def test_register_audio_corruption_versions_and_view_descriptor():
    name = f"unit_versioned_audio_{uuid4().hex}"

    @register_audio_corruption(name, version="1.0.0", uses_randomness=False)
    def v1(audio_or_features, severity, seed, config=None):
        del severity, seed, config
        return np.asarray(audio_or_features, dtype=np.float32) + np.float32(1.0)

    @register_audio_corruption(name, version="2.0.0", uses_randomness=False)
    def v2(audio_or_features, severity, seed, config=None):
        del severity, seed, config
        return np.asarray(audio_or_features, dtype=np.float32) + np.float32(2.0)

    assert list_audio_corruption_versions(name) == ("1.0.0", "2.0.0")
    assert get_audio_corruption(name) is v2
    assert get_audio_corruption(name, version="1.0.0") is v1
    assert get_audio_corruption(name, version="2.0.0") is v2

    audio = np.zeros((4, 1), dtype=np.float32)
    np.testing.assert_allclose(
        apply_audio_corruption(audio, name, 1, (1, 2), version="1.0.0"), 1.0
    )
    np.testing.assert_allclose(apply_audio_corruption(audio, name, 1, (1, 2)), 2.0)

    t_v1 = AudioCorruptionTransform(name=name, severity=2, version="1.0.0")
    t_default = AudioCorruptionTransform(name=name, severity=2)
    assert t_v1.view_descriptor() == {
        "corruption": name,
        "version": "1.0.0",
        "severity": 2,
        "corruption_domain": "waveform",
    }
    assert t_default.view_descriptor() == {
        "corruption": name,
        "version": "2.0.0",
        "severity": 2,
        "corruption_domain": "waveform",
    }

    with pytest.raises(ValueError, match="semantic X.Y.Z"):

        @register_audio_corruption(f"{name}_bad", version="v2")
        def _bad(audio_or_features, severity, seed, config=None):
            del severity, seed, config
            return audio_or_features

    with pytest.raises(ValueError, match=f"{name}@9.9.9"):
        get_audio_corruption(name, version="9.9.9")
