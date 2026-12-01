"""Pure-JAX EfficientAT / DyMN / PaSST log-mel frontend and DeviceOp."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax

from justdata.acoustic.configs import _to_plain_dict
from justdata.acoustic.device.frontends.log import compress_log
from justdata.acoustic.device.frontends.mel import (
    apply_mel_filterbank,
    mel_weight_matrix,
)
from justdata.acoustic.device.frontends.stft import (
    _vmap_waveform_frontend,
    stft_power_spectrogram,
)
from justdata.acoustic.device.normalization import apply_feature_normalization
from justdata.core.executed_config import canonical_config_json
from justdata.core.protocols import OpScope
from justdata.core.specs import get_config_field as _get_field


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
        cfg = self.frontend
        apply_norm = self.apply_norm
        return _vmap_waveform_frontend(
            batch,
            op_name=type(self).__name__,
            waveform_key=self.waveform_key,
            output_key=self.output_key,
            has_view_axis=self.has_view_axis,
            fn=lambda x: efficientat_logmel(x, cfg, apply_norm=apply_norm),
        )


__all__ = [
    "EfficientATLogMelOp",
    "efficientat_logmel",
]
