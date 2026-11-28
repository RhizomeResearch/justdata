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
    AudioCorruptionFn,
    AudioCorruptionTransform,
    CorruptionDomain,
    SeedKey,
    SeedLike,
    SeverityTable,
    apply_audio_corruption,
    corruption_uses_randomness,
    get_audio_corruption,
    has_audio_corruption,
    identity_corruption,
    list_audio_corruptions,
    register_audio_corruption,
)

__all__ = [
    "AudioCorruptionFn",
    "AudioCorruptionTransform",
    "CorruptionDomain",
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
    "list_audio_corruptions",
    "noise",
    "register_audio_corruption",
    "reverb",
    "timefreq",
]
