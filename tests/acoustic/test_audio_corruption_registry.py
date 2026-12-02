import hashlib
import pickle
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
    corruption_max_input_rank,
)
from justdata.core.cache import _describe_transform
from justdata.core.registry import ACOUSTIC_CORRUPTION_REGISTRY


def _seeded_offset(audio_or_features, severity, seed, config=None):
    del config
    noise = np.random.default_rng(list(seed)).uniform(
        0.0, 0.1, size=audio_or_features.shape
    )
    return audio_or_features + np.float32(severity) + noise.astype(np.float32)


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


@pytest.mark.parametrize("severity", [0, 6, 2.7, 3.0, "3", True])
def test_severity_rejected_out_of_range_or_non_integer(severity):
    audio = np.zeros((16, 1), dtype=np.float32)

    with pytest.raises(ValueError, match="severity"):
        apply_audio_corruption(
            audio, "additive_white_noise", severity=severity, seed=(1, 2)
        )
    with pytest.raises(ValueError, match="severity"):
        get_audio_corruption("identity")(audio, severity=severity, seed=(1, 2))


# Elementwise or whole-array operators; every other built-in works on [T] or [T, C].
_ANY_RANK_CORRUPTIONS = frozenset(
    {
        "identity",
        "additive_white_noise",
        "clipping",
        "dynamic_range_compression",
        "codec_compression",
    }
)
_BUILTIN_CORRUPTIONS = _ANY_RANK_CORRUPTIONS | {
    "additive_pink_noise",
    "additive_brown_noise",
    "background_noise",
    "reverb_rir",
    "band_pass",
    "low_pass",
    "high_pass",
    "equalization_tilt",
    "resampling_degradation",
    "time_stretch",
    "pitch_shift",
    "packet_dropout_gaps",
    "device_ir",
}


def test_audio_corruptions_registered():
    names = list_audio_corruptions()

    expected = _BUILTIN_CORRUPTIONS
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


@pytest.mark.parametrize("name", sorted(_BUILTIN_CORRUPTIONS))
def test_builtin_corruption_max_input_rank_matches_operator(name):
    features = np.linspace(-1.0, 1.0, 2 * 3 * 64, dtype=np.float32).reshape(2, 3, 64)

    if name in _ANY_RANK_CORRUPTIONS:
        assert corruption_max_input_rank(name) is None
        out = apply_audio_corruption(features, name, severity=3, seed=(1, 2))
        assert out.shape == features.shape
    else:
        assert corruption_max_input_rank(name) == 2
        with pytest.raises(ValueError, match=r"\[T\] or \[T, C\]"):
            apply_audio_corruption(features, name, severity=3, seed=(1, 2))


def test_register_audio_corruption_max_input_rank():
    name = f"unit_rank_audio_{uuid4().hex}"

    @register_audio_corruption(name, uses_randomness=False, max_input_rank=None)
    def _any_rank(audio_or_features, severity, seed, config=None):
        del severity, seed, config
        return audio_or_features

    register_audio_corruption(f"{name}_default", uses_randomness=False)(_any_rank)

    assert corruption_max_input_rank(name) is None
    assert corruption_max_input_rank(f"{name}_default") == 2

    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match="max_input_rank"):
            register_audio_corruption(f"{name}_bad", max_input_rank=bad)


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


def test_audio_corruption_transform_runs_where_the_registry_lacks_the_entry():
    # A spawned worker only sees registrations made by modules it imports.
    name = f"unit_worker_audio_{uuid4().hex}"
    register_audio_corruption(name)(_seeded_offset)
    sample = {"waveform": np.zeros((16, 1), dtype=np.float32), "sample_rate": 16000}
    try:
        op = AudioCorruptionTransform(name=name, severity=2)
        payload = pickle.dumps(op)
        expected = op(sample, np.random.Generator(np.random.PCG64(7)))["waveform"]
    finally:
        with ACOUSTIC_CORRUPTION_REGISTRY._lock:
            ACOUSTIC_CORRUPTION_REGISTRY._entries.pop(f"{name}@2.0.0")
            ACOUSTIC_CORRUPTION_REGISTRY._aliases.pop(name)

    worker_op = pickle.loads(payload)
    assert worker_op.is_stochastic is True
    corrupted = worker_op(sample, np.random.Generator(np.random.PCG64(7)))["waveform"]
    np.testing.assert_array_equal(corrupted, expected)
    assert np.all(corrupted >= 2.0)


def test_stochastic_audio_corruptions_draw_identity_salted_seeds():
    names = [f"unit_seed_audio_{uuid4().hex}" for _ in range(2)]
    received: dict[str, list[tuple[int, ...]]] = {name: [] for name in names}

    def _recorder(name):
        def _fn(audio_or_features, severity, seed, config=None):
            del severity, config
            received[name].append(tuple(seed))
            return audio_or_features

        return _fn

    sample = {"waveform": np.zeros((16, 1), dtype=np.float32), "sample_rate": 16000}
    words = np.random.Generator(np.random.PCG64(0)).integers(
        0, 2**31 - 1, size=2, dtype=np.int64
    )
    try:
        for name in names:
            register_audio_corruption(name)(_recorder(name))
            op = AudioCorruptionTransform(name=name, severity=1, salt=5)
            op(sample, np.random.Generator(np.random.PCG64(0)))
            op(sample, np.random.Generator(np.random.PCG64(0)))
    finally:
        with ACOUSTIC_CORRUPTION_REGISTRY._lock:
            for name in names:
                ACOUSTIC_CORRUPTION_REGISTRY._entries.pop(f"{name}@2.0.0", None)
                ACOUSTIC_CORRUPTION_REGISTRY._aliases.pop(name, None)

    for name in names:
        identity_salt = int(
            hashlib.sha256(f"{name}@2.0.0".encode()).digest()[:8].hex(), 16
        ) & ((1 << 63) - 1)
        expected = (int(words[0]), int(words[1]), (identity_salt + 5) % (2**31 - 1))
        assert received[name] == [expected, expected]
    assert received[names[0]][0] != received[names[1]][0]


def test_audio_corruption_transform_cache_description_is_pinned():
    op = AudioCorruptionTransform(name="additive_white_noise", severity=2)
    assert _describe_transform(op) == {
        "type": "justdata.acoustic.host.corruptions.registry.AudioCorruptionTransform",
        "is_stochastic": True,
        "config": {
            "name": "additive_white_noise",
            "severity": 2,
            "domain": "waveform",
            "input_key": "waveform",
            "config": None,
            "salt": 0,
            "version": "2.0.0",
        },
    }
