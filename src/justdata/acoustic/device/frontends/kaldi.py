"""Pure-JAX Kaldi-compatible filterbank frontend."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import Any

import jax

from justdata.acoustic.device.frontends.log import compress_log
from justdata.acoustic.device.frontends.mel import mel_spectrogram
from justdata.acoustic.device.normalization import apply_feature_normalization


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_dict(obj: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(f"Expected a dataclass or mapping, got {type(obj).__name__}.")


def kaldi_fbank(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
) -> jax.Array:
    """Compute Kaldi-compatible log mel filterbank energies with optional feature norm."""
    mel_cfg = _get_field(config, "mel", None)
    if mel_cfg is None:
        raise ValueError("kaldi_fbank frontend requires config.mel")

    mel_dict = _as_dict(mel_cfg)
    mel_dict["filterbank_impl"] = "kaldi_compatible"
    mel_dict["mel_scale"] = "htk"
    mel_dict["mel_norm"] = "none"

    kaldi_config = {
        "name": _get_field(config, "name", "kaldi_fbank"),
        "stft": _get_field(config, "stft", None),
        "mel": mel_dict,
        "log": _get_field(config, "log", None),
        "norm": _get_field(config, "norm", None),
    }
    compression = _get_field(config, "log", None) or {"kind": "log"}
    features = compress_log(mel_spectrogram(audio, kaldi_config), compression)
    if not apply_norm:
        return features
    return apply_feature_normalization(features, _get_field(config, "norm", None))


__all__ = [
    "kaldi_fbank",
]
