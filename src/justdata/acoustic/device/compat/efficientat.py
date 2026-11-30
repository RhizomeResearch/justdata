"""Pure-JAX EfficientAT / DyMN / PaSST log-mel frontend and DeviceOp."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from justdata.acoustic.device.frontends.log import compress_log
from justdata.acoustic.device.frontends.mel import (
    apply_mel_filterbank,
    mel_weight_matrix,
)
from justdata.acoustic.device.frontends.stft import stft_power_spectrogram
from justdata.acoustic.device.normalization import apply_feature_normalization
from justdata.core.executed_config import canonical_config_json
from justdata.core.protocols import OpScope


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Mapping):
        return {
            str(k): _to_plain_dict(v)
            if (
                isinstance(v, Mapping)
                or (dataclasses.is_dataclass(v) and not isinstance(v, type))
            )
            else v
            for k, v in obj.items()
        }
    raise TypeError(f"Expected a FrontendConfig or mapping, got {type(obj).__name__}.")


def efficientat_logmel(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
) -> jax.Array:
    """Compute EfficientAT/DyMN/PaSST log-mel spectrogram at ``Precision.HIGHEST``."""
    stft = _get_field(config, "stft", None)
    mel_cfg = _get_field(config, "mel", None)
    if stft is None or mel_cfg is None:
        raise ValueError("EfficientAT frontend requires STFT and mel configs")

    n_fft = int(_get_field(stft, "n_fft"))
    spectrogram = stft_power_spectrogram(
        audio,
        stft,
        preemphasis=0.97,
        frame_length=n_fft,
    )
    mel = apply_mel_filterbank(spectrogram, mel_weight_matrix(config))
    features = compress_log(mel, _get_field(config, "log", None))
    if not apply_norm:
        return features
    return apply_feature_normalization(features, _get_field(config, "norm", None))


@dataclass(frozen=True)
class EfficientATLogMelOp:
    """Deterministic per-sample EfficientAT/DyMN/PaSST log-mel ``DeviceOp``."""

    frontend: Any
    apply_norm: bool = False
    waveform_key: str = "waveform"
    output_key: str = "features"
    has_view_axis: bool = False
    cutpoint: str | None = "device_frontend"

    scope: OpScope = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        plain = _to_plain_dict(self.frontend)
        if plain.get("stft") is None or plain.get("mel") is None:
            raise ValueError("EfficientATLogMelOp requires STFT and mel configs")
        object.__setattr__(self, "frontend", plain)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frontend": self.frontend,
            "apply_norm": self.apply_norm,
            "waveform_key": self.waveform_key,
            "output_key": self.output_key,
            "has_view_axis": self.has_view_axis,
        }

    def __hash__(self) -> int:
        return hash(
            (
                canonical_config_json(self.frontend),
                self.apply_norm,
                self.waveform_key,
                self.output_key,
                self.has_view_axis,
                self.cutpoint,
                self.scope,
                self.is_stochastic,
            )
        )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.waveform_key not in batch:
            raise KeyError(
                f"EfficientATLogMelOp waveform key {self.waveform_key!r} not "
                f"found in device batch; available keys: {sorted(batch)}."
            )

        wf = jnp.asarray(batch[self.waveform_key], dtype=jnp.float32)
        cfg = self.frontend
        apply_norm = self.apply_norm

        def _single(x: jax.Array) -> jax.Array:
            return efficientat_logmel(x, cfg, apply_norm=apply_norm)

        if self.has_view_axis or wf.ndim == 4:
            if wf.ndim not in (3, 4):
                raise ValueError(
                    "Multi-view EfficientATLogMelOp expects waveform shape "
                    f"[B, V, T] or [B, V, T, C], got {wf.shape}."
                )
            features = jax.vmap(jax.vmap(_single))(wf)
        elif wf.ndim in (2, 3):
            features = jax.vmap(_single)(wf)
        else:
            raise ValueError(
                "EfficientATLogMelOp expects waveform shape [B, T], [B, T, C], "
                f"[B, V, T], or [B, V, T, C], got {wf.shape}."
            )

        out = dict(batch)
        out[self.output_key] = features
        return out


__all__ = [
    "EfficientATLogMelOp",
    "efficientat_logmel",
]
