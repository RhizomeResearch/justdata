"""Pure-NumPy per-sample audio corruption operators and registry (JAX/SciPy/TF-free)."""

from __future__ import annotations

from justdata.acoustic.host.corruptions import (
    codec,
    device,
    dynamics,
    filters,
    noise,
    reverb,
    timefreq,
)
from justdata.acoustic.host.corruptions.registry import (
    DEFAULT_AUDIO_CORRUPTION_VERSION,
    AudioCorruptionFn,
    AudioCorruptionTransform,
    CorruptionDomain,
    RegisteredAudioCorruption,
    SeedKey,
    SeedLike,
    SeverityTable,
    apply_audio_corruption,
    corruption_uses_randomness,
    get_audio_corruption,
    has_audio_corruption,
    identity_corruption,
    list_audio_corruption_versions,
    list_audio_corruptions,
    register_audio_corruption,
    resolve_audio_corruption_version,
)

__all__ = [
    "AudioCorruptionFn",
    "AudioCorruptionTransform",
    "CorruptionDomain",
    "DEFAULT_AUDIO_CORRUPTION_VERSION",
    "RegisteredAudioCorruption",
    "SeedKey",
    "SeedLike",
    "SeverityTable",
    "apply_audio_corruption",
    "codec",
    "corruption_uses_randomness",
    "device",
    "dynamics",
    "filters",
    "get_audio_corruption",
    "has_audio_corruption",
    "identity_corruption",
    "list_audio_corruption_versions",
    "list_audio_corruptions",
    "noise",
    "register_audio_corruption",
    "resolve_audio_corruption_version",
    "reverb",
    "timefreq",
]
