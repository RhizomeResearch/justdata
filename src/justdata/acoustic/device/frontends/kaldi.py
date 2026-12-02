"""Pure-JAX Kaldi-compatible filterbank frontend."""

from __future__ import annotations

from typing import Any

import jax

from justdata.acoustic.configs import _as_dict_if_structured
from justdata.acoustic.device.frontends.log import compress_log
from justdata.acoustic.device.frontends.mel import mel_spectrogram
from justdata.acoustic.device.normalization import apply_feature_normalization
from justdata.core.specs import get_config_field as _get_field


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

    mel_dict = _as_dict_if_structured(mel_cfg)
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
