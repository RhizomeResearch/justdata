"""Pure-JAX acoustic frontends and unified ``AcousticFrontendOp``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from justdata.acoustic.device.compat.efficientat import efficientat_logmel
from justdata.acoustic.device.frontends.ast import ast_kaldi_fbank
from justdata.acoustic.device.frontends.kaldi import kaldi_fbank
from justdata.acoustic.device.frontends.log import compress_log, logmel
from justdata.acoustic.device.frontends.mel import (
    apply_mel_filterbank,
    mel_power,
    mel_spectrogram,
    mel_weight_matrix,
)
from justdata.acoustic.device.frontends.mfcc import (
    mfcc,
    mfccs_from_log_mel_spectrograms,
)
from justdata.acoustic.device.frontends.pcen import pcen_compression, pcen_mel
from justdata.acoustic.device.frontends.stft import (
    compute_num_frames,
    ensure_waveform_tc,
    frame_signal,
    precomputed_window,
    raw_waveform,
    reflect_or_constant_pad,
    stft_magnitude,
    stft_power_spectrogram,
)
from justdata.core.executed_config import canonical_config_json
from justdata.core.protocols import OpScope

DEVICE_FRONTENDS: dict[str, Callable[..., jax.Array]] = {
    "raw_waveform": raw_waveform,
    "ast_kaldi_fbank": ast_kaldi_fbank,
    "stft_magnitude": stft_magnitude,
    "mel_power": mel_power,
    "logmel": logmel,
    "efficientat_logmel": efficientat_logmel,
    "kaldi_fbank": kaldi_fbank,
    "mfcc": mfcc,
    "pcen_mel": pcen_mel,
}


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
        if self.waveform_key not in batch:
            raise KeyError(
                f"AcousticFrontendOp waveform key {self.waveform_key!r} not "
                f"found in device batch; available keys: {sorted(batch)}."
            )

        wf = jnp.asarray(batch[self.waveform_key], dtype=jnp.float32)
        cfg = self.frontend
        name = str(cfg["name"])
        fn = DEVICE_FRONTENDS[name]
        apply_norm = self.apply_norm

        if name == "ast_kaldi_fbank":
            wf_len = batch.get(self.waveform_length_key)
            if self.has_view_axis or wf.ndim == 4:
                if wf.ndim not in (3, 4):
                    raise ValueError(
                        "Multi-view AcousticFrontendOp expects waveform shape "
                        f"[B, V, T] or [B, V, T, C], got {wf.shape}."
                    )
                if wf_len is None:
                    features = jax.vmap(jax.vmap(lambda x: ast_kaldi_fbank(x, cfg)))(wf)
                else:
                    len_arr = jnp.asarray(wf_len, dtype=jnp.int32)
                    if len_arr.ndim == 2:
                        features = jax.vmap(
                            jax.vmap(
                                lambda x, ln: ast_kaldi_fbank(
                                    x, cfg, waveform_length=ln
                                )
                            )
                        )(wf, len_arr)
                    elif len_arr.ndim == 1:
                        features = jax.vmap(
                            lambda views, ln: jax.vmap(
                                lambda x: ast_kaldi_fbank(x, cfg, waveform_length=ln)
                            )(views)
                        )(wf, len_arr)
                    else:
                        raise ValueError(
                            f"Unsupported waveform_length shape {len_arr.shape}."
                        )
            elif wf.ndim in (2, 3):
                if wf_len is None:
                    features = jax.vmap(lambda x: ast_kaldi_fbank(x, cfg))(wf)
                else:
                    len_arr = jnp.asarray(wf_len, dtype=jnp.int32)
                    features = jax.vmap(
                        lambda x, ln: ast_kaldi_fbank(x, cfg, waveform_length=ln)
                    )(wf, len_arr)
            else:
                raise ValueError(
                    "AcousticFrontendOp expects waveform shape [B, T], [B, T, C], "
                    f"[B, V, T], or [B, V, T, C], got {wf.shape}."
                )
        else:

            def _single(x: jax.Array) -> jax.Array:
                return fn(x, cfg, apply_norm=apply_norm)

            if self.has_view_axis or wf.ndim == 4:
                if wf.ndim not in (3, 4):
                    raise ValueError(
                        "Multi-view AcousticFrontendOp expects waveform shape "
                        f"[B, V, T] or [B, V, T, C], got {wf.shape}."
                    )
                features = jax.vmap(jax.vmap(_single))(wf)
            elif wf.ndim in (2, 3):
                features = jax.vmap(_single)(wf)
            else:
                raise ValueError(
                    "AcousticFrontendOp expects waveform shape [B, T], [B, T, C], "
                    f"[B, V, T], or [B, V, T, C], got {wf.shape}."
                )

        out = dict(batch)
        out[self.output_key] = features
        return out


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
