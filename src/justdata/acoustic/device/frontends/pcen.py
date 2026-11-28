"""Pure-JAX PCEN Mel frontend using ``jax.lax.scan``."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import Any

import jax

from justdata.acoustic.device.frontends.log import pcen_compression
from justdata.acoustic.device.frontends.mel import mel_spectrogram
from justdata.acoustic.device.normalization import apply_feature_normalization


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _pcen_log_dict(log_cfg: Any) -> dict[str, Any]:
    if log_cfg is None:
        return {"kind": "pcen"}
    if dataclasses.is_dataclass(log_cfg) and not isinstance(log_cfg, type):
        data = dataclasses.asdict(log_cfg)
    elif isinstance(log_cfg, Mapping):
        data = dict(log_cfg)
    else:
        data = {
            k: getattr(log_cfg, k)
            for k in ("amin", "alpha", "delta", "r", "smooth_coef", "eps")
            if hasattr(log_cfg, k)
        }
    data["kind"] = "pcen"
    return data


def pcen_mel(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
) -> jax.Array:
    """Compute PCEN mel spectrogram using ``jax.lax.scan`` with optional feature norm."""
    compression = _pcen_log_dict(_get_field(config, "log", None))
    features = pcen_compression(mel_spectrogram(audio, config), compression)
    if not apply_norm:
        return features
    return apply_feature_normalization(features, _get_field(config, "norm", None))


__all__ = [
    "pcen_compression",
    "pcen_mel",
]
