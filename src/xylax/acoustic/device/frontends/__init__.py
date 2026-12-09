"""Pure-JAX acoustic frontends and unified ``AcousticFrontendOp``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax

from xylax.acoustic.configs import _reject_ast_frontend_norm, _to_plain_dict
from xylax.acoustic.device.compat.efficientat import efficientat_logmel
from xylax.acoustic.device.frontends.ast import ast_kaldi_fbank, beats_fbank
from xylax.acoustic.device.frontends.kaldi import kaldi_fbank
from xylax.acoustic.device.frontends.log import compress_log, logmel
from xylax.acoustic.device.frontends.mel import (
    apply_mel_filterbank,
    mel_power,
    mel_spectrogram,
    mel_weight_matrix,
)
from xylax.acoustic.device.frontends.mfcc import (
    mfcc,
    mfccs_from_log_mel_spectrograms,
)
from xylax.acoustic.device.frontends.pcen import pcen_compression, pcen_mel
from xylax.acoustic.device.frontends.stft import (
    _vmap_waveform_frontend,
    compute_num_frames,
    ensure_waveform_tc,
    frame_signal,
    precomputed_window,
    raw_waveform,
    reflect_or_constant_pad,
    stft_magnitude,
    stft_power_spectrogram,
)
from xylax.core.executed_config import canonical_config_json
from xylax.core.protocols import OpScope

DEVICE_FRONTENDS: dict[str, Callable[..., jax.Array]] = {
    "raw_waveform": raw_waveform,
    "ast_kaldi_fbank": ast_kaldi_fbank,
    "beats_fbank": beats_fbank,
    "whisper_logmel": logmel,
    "stft_magnitude": stft_magnitude,
    "mel_power": mel_power,
    "logmel": logmel,
    "efficientat_logmel": efficientat_logmel,
    "kaldi_fbank": kaldi_fbank,
    "mfcc": mfcc,
    "pcen_mel": pcen_mel,
}


def get_device_frontend(name: str) -> Callable[..., jax.Array]:
    """Look up a pure-JAX acoustic frontend callable by canonical name."""
    if name not in DEVICE_FRONTENDS:
        raise ValueError(
            f"Unknown acoustic device frontend: {name!r}. "
            f"Expected one of {sorted(DEVICE_FRONTENDS)}."
        )
    return DEVICE_FRONTENDS[name]


@dataclass(frozen=True)
class AcousticFrontendOp:
    """Deterministic per-sample acoustic frontend ``DeviceOp`` tagged with ``device_frontend``."""

    frontend: Any
    apply_norm: bool = False
    waveform_key: str = "waveform"
    waveform_length_key: str = "waveform_length"
    output_key: str = "features"
    has_view_axis: bool = False
    cutpoint: str | None = "device_frontend"

    scope: OpScope = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        plain = _to_plain_dict(self.frontend)
        name = plain.get("name")
        if not isinstance(name, str) or name not in DEVICE_FRONTENDS:
            raise ValueError(
                f"Unknown acoustic frontend name: {name!r}. "
                f"Expected one of {sorted(DEVICE_FRONTENDS)}."
            )
        if name == "ast_kaldi_fbank" and self.apply_norm:
            _reject_ast_frontend_norm(plain)
        object.__setattr__(self, "frontend", plain)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frontend": self.frontend,
            "apply_norm": self.apply_norm,
            "waveform_key": self.waveform_key,
            "waveform_length_key": self.waveform_length_key,
            "output_key": self.output_key,
            "has_view_axis": self.has_view_axis,
        }

    def __hash__(self) -> int:
        return hash(
            (
                canonical_config_json(self.frontend),
                self.apply_norm,
                self.waveform_key,
                self.waveform_length_key,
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
        name = str(cfg["name"])
        apply_norm = self.apply_norm
        if name == "ast_kaldi_fbank":
            return _vmap_waveform_frontend(
                batch,
                op_name=type(self).__name__,
                waveform_key=self.waveform_key,
                output_key=self.output_key,
                has_view_axis=self.has_view_axis,
                waveform_length_key=self.waveform_length_key,
                fn=lambda x, ln=None: ast_kaldi_fbank(
                    x, cfg, apply_norm=apply_norm, waveform_length=ln
                ),
            )
        fn = DEVICE_FRONTENDS[name]
        return _vmap_waveform_frontend(
            batch,
            op_name=type(self).__name__,
            waveform_key=self.waveform_key,
            output_key=self.output_key,
            has_view_axis=self.has_view_axis,
            fn=lambda x: fn(x, cfg, apply_norm=apply_norm),
        )


__all__ = [
    "DEVICE_FRONTENDS",
    "AcousticFrontendOp",
    "apply_mel_filterbank",
    "ast_kaldi_fbank",
    "compress_log",
    "compute_num_frames",
    "efficientat_logmel",
    "ensure_waveform_tc",
    "frame_signal",
    "get_device_frontend",
    "kaldi_fbank",
    "logmel",
    "mel_power",
    "mel_spectrogram",
    "mel_weight_matrix",
    "mfcc",
    "mfccs_from_log_mel_spectrograms",
    "pcen_compression",
    "pcen_mel",
    "precomputed_window",
    "raw_waveform",
    "reflect_or_constant_pad",
    "stft_magnitude",
    "stft_power_spectrogram",
]
