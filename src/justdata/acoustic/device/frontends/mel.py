"""Pure-JAX Mel filterbank construction (host float64) and precision-enforced projection."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from justdata.acoustic.device.frontends.stft import stft_power_spectrogram
from justdata.acoustic.device.normalization import apply_feature_normalization


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _resolve_f_max(f_max_raw: float | None, sample_rate: int) -> float:
    nyquist = float(sample_rate) / 2.0
    f_max = nyquist if f_max_raw is None else float(f_max_raw)
    if f_max > nyquist:
        raise ValueError("f_max must not exceed Nyquist frequency")
    return f_max


def _kaldi_hz_to_mel_f64(frequencies: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log1p(np.asarray(frequencies, dtype=np.float64) / 700.0)


def _kaldi_mel_to_hz_f64(mels: np.ndarray | float) -> np.ndarray:
    return 700.0 * (np.exp(np.asarray(mels, dtype=np.float64) / 1127.0) - 1.0)


def _htk_hz_to_mel_f64(frequencies: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(frequencies, dtype=np.float64) / 700.0)


def _htk_mel_to_hz_f64(mels: np.ndarray | float) -> np.ndarray:
    return 700.0 * (np.power(10.0, np.asarray(mels, dtype=np.float64) / 2595.0) - 1.0)


def _slaney_hz_to_mel_f64(frequencies: np.ndarray | float) -> np.ndarray:
    freqs = np.asarray(frequencies, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        freqs >= min_log_hz,
        min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep,
        freqs / f_sp,
    )


def _slaney_mel_to_hz_f64(mels: np.ndarray | float) -> np.ndarray:
    mels_arr = np.asarray(mels, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        mels_arr >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels_arr - min_log_mel)),
        f_sp * mels_arr,
    )


def _triangular_hz_fbanks_f64(
    frequencies: np.ndarray,
    hz_points: np.ndarray,
    *,
    slaney_norm: bool,
) -> np.ndarray:
    """Build ``[num_bins, n_mels]`` triangular mel filterbank in host ``np.float64``."""
    lower = hz_points[:-2]
    center = hz_points[1:-1]
    upper = hz_points[2:]
    freqs_col = frequencies[:, None]
    lower_slope = (freqs_col - lower) / np.maximum(center - lower, 1e-12)
    upper_slope = (upper - freqs_col) / np.maximum(upper - center, 1e-12)
    weights = np.maximum(0.0, np.minimum(lower_slope, upper_slope))
    if slaney_norm:
        enorm = 2.0 / (upper - lower)
        weights = weights * enorm[None, :]
    return weights


@lru_cache(maxsize=64)
def _mel_weight_matrix_np(
    *,
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
    mel_scale: str,
    mel_norm: str,
    filterbank_impl: str,
) -> np.ndarray:
    """Precompute ``[num_bins, n_mels]`` mel filterbank in host ``np.float64`` -> ``np.float32``.

    Supports all v2 filterbank implementations:
    ``"kaldi_compatible"``, ``"slaney"``, ``"htk"``, ``"torchaudio"``, and
    ``"efficientat_kaldi"`` (plus compatibility aliases ``"tf"``, ``"librosa"``,
    and ``"torchaudio_or_kaldi_compatible"``).
    """
    num_bins = n_fft // 2 + 1

    if filterbank_impl == "slaney":
        frequencies = np.linspace(
            0.0, float(sample_rate) / 2.0, num_bins, dtype=np.float64
        )
        mel_points = np.linspace(
            float(_slaney_hz_to_mel_f64(f_min)),
            float(_slaney_hz_to_mel_f64(f_max)),
            n_mels + 2,
            dtype=np.float64,
        )
        hz_points = _slaney_mel_to_hz_f64(mel_points)
        weights = _triangular_hz_fbanks_f64(
            frequencies,
            hz_points,
            slaney_norm=True,
        )
        return np.ascontiguousarray(weights, dtype=np.float32)

    if filterbank_impl == "htk":
        frequencies = np.linspace(
            0.0, float(sample_rate) / 2.0, num_bins, dtype=np.float64
        )
        mel_points = np.linspace(
            float(_htk_hz_to_mel_f64(f_min)),
            float(_htk_hz_to_mel_f64(f_max)),
            n_mels + 2,
            dtype=np.float64,
        )
        hz_points = _htk_mel_to_hz_f64(mel_points)
        weights = _triangular_hz_fbanks_f64(
            frequencies,
            hz_points,
            slaney_norm=(mel_norm == "slaney"),
        )
        return np.ascontiguousarray(weights, dtype=np.float32)

    if filterbank_impl in {"kaldi_compatible", "torchaudio"}:
        if filterbank_impl == "torchaudio" and (
            mel_scale != "htk" or mel_norm != "none"
        ):
            raise ValueError(
                "The torchaudio-compatible mel path supports HTK scale "
                "without normalization"
            )
        mel_points = np.linspace(
            float(_kaldi_hz_to_mel_f64(f_min)),
            float(_kaldi_hz_to_mel_f64(f_max)),
            n_mels + 2,
            dtype=np.float64,
        )
        hz_points = _kaldi_mel_to_hz_f64(mel_points)
        frequencies = np.linspace(
            0.0, float(sample_rate) / 2.0, num_bins, dtype=np.float64
        )
        weights = _triangular_hz_fbanks_f64(frequencies, hz_points, slaney_norm=False)
        return np.ascontiguousarray(weights, dtype=np.float32)

    if filterbank_impl == "efficientat_kaldi":
        mel_points = np.linspace(
            float(_kaldi_hz_to_mel_f64(f_min)),
            float(_kaldi_hz_to_mel_f64(f_max)),
            n_mels + 2,
            dtype=np.float64,
        )
        hz_points = _kaldi_mel_to_hz_f64(mel_points)
        num_fft_bins = n_fft // 2
        frequencies = (
            np.arange(num_fft_bins, dtype=np.float64)
            * float(sample_rate)
            / float(n_fft)
        )
        weights = _triangular_hz_fbanks_f64(frequencies, hz_points, slaney_norm=False)
        weights = np.pad(weights, ((0, 1), (0, 0)), mode="constant")
        return np.ascontiguousarray(weights, dtype=np.float32)

    if filterbank_impl == "tf":
        if mel_scale != "htk" or mel_norm != "none":
            raise ValueError(
                "TF-compatible mel filters support HTK scale without Slaney normalization"
            )
        linear_freqs = np.linspace(
            0.0, float(sample_rate) / 2.0, num_bins, dtype=np.float64
        )[1:]
        spec_bins_mel = _kaldi_hz_to_mel_f64(linear_freqs)[:, None]
        mel_edges = np.linspace(
            float(_kaldi_hz_to_mel_f64(f_min)),
            float(_kaldi_hz_to_mel_f64(f_max)),
            n_mels + 2,
            dtype=np.float64,
        )
        lower = mel_edges[:-2]
        center = mel_edges[1:-1]
        upper = mel_edges[2:]
        lower_slope = (spec_bins_mel - lower) / np.maximum(center - lower, 1e-12)
        upper_slope = (upper - spec_bins_mel) / np.maximum(upper - center, 1e-12)
        weights = np.maximum(0.0, np.minimum(lower_slope, upper_slope))
        weights = np.pad(weights, ((1, 0), (0, 0)), mode="constant")
        return np.ascontiguousarray(weights, dtype=np.float32)

    if filterbank_impl in {"librosa", "torchaudio_or_kaldi_compatible"}:
        frequencies = np.linspace(
            0.0, float(sample_rate) / 2.0, num_bins, dtype=np.float64
        )
        if mel_scale == "htk":
            mel_points = np.linspace(
                float(_htk_hz_to_mel_f64(f_min)),
                float(_htk_hz_to_mel_f64(f_max)),
                n_mels + 2,
                dtype=np.float64,
            )
            hz_points = _htk_mel_to_hz_f64(mel_points)
        elif mel_scale == "slaney":
            mel_points = np.linspace(
                float(_slaney_hz_to_mel_f64(f_min)),
                float(_slaney_hz_to_mel_f64(f_max)),
                n_mels + 2,
                dtype=np.float64,
            )
            hz_points = _slaney_mel_to_hz_f64(mel_points)
        else:
            raise ValueError(f"Unknown mel_scale: {mel_scale!r}")

        weights = _triangular_hz_fbanks_f64(
            frequencies,
            hz_points,
            slaney_norm=(mel_norm == "slaney"),
        )
        return np.ascontiguousarray(weights, dtype=np.float32)

    raise ValueError(f"Unknown mel filterbank implementation: {filterbank_impl!r}")


def mel_weight_matrix(config: Any) -> jax.Array:
    """Return host-precomputed ``float32[num_bins, n_mels]`` mel filterbank matrix."""
    stft = _get_field(config, "stft", None)
    mel = _get_field(config, "mel", None)
    if stft is None:
        raise ValueError("Mel frontends require config.stft")
    if mel is None:
        raise ValueError("Mel frontends require config.mel")

    sample_rate = int(_get_field(stft, "sample_rate"))
    n_fft = int(_get_field(stft, "n_fft"))
    n_mels = int(_get_field(mel, "n_mels"))
    f_min = float(_get_field(mel, "f_min", 0.0))
    f_max_raw = _get_field(mel, "f_max", None)
    f_max = _resolve_f_max(f_max_raw, sample_rate)
    if f_max <= f_min:
        raise ValueError("f_max must be greater than f_min")
    mel_scale = str(_get_field(mel, "mel_scale", "htk"))
    mel_norm = str(_get_field(mel, "mel_norm", "none"))
    filterbank_impl = str(_get_field(mel, "filterbank_impl", "kaldi_compatible"))

    return jnp.asarray(
        _mel_weight_matrix_np(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            mel_scale=mel_scale,
            mel_norm=mel_norm,
            filterbank_impl=filterbank_impl,
        )
    )


def apply_mel_filterbank(spectrogram: jax.Array, weights: jax.Array) -> jax.Array:
    """Contract ``[T, F, C]`` spectrogram with ``[F, M]`` mel weights at ``Precision.HIGHEST``."""
    return jnp.einsum(
        "tfc,fm->tmc",
        spectrogram,
        weights,
        precision=jax.lax.Precision.HIGHEST,
    )


def mel_spectrogram(audio: jax.Array, config: Any) -> jax.Array:
    """Compute ``[T_frames, n_mels, C]`` mel spectrogram at ``Precision.HIGHEST``."""
    stft = _get_field(config, "stft", None)
    mel = _get_field(config, "mel", None)
    if stft is None:
        raise ValueError("Mel frontends require config.stft")
    if mel is None:
        raise ValueError("Mel frontends require config.mel")
    if not bool(_get_field(stft, "onesided", True)):
        raise ValueError("Mel frontends require onesided STFT bins")

    spectrogram = stft_power_spectrogram(audio, stft)
    weights = mel_weight_matrix(config)
    return apply_mel_filterbank(spectrogram, weights)


def mel_power(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
) -> jax.Array:
    """Compute mel power spectrogram with optional configured feature normalization."""
    features = mel_spectrogram(audio, config)
    if not apply_norm:
        return features
    return apply_feature_normalization(features, _get_field(config, "norm", None))


__all__ = [
    "apply_mel_filterbank",
    "mel_power",
    "mel_spectrogram",
    "mel_weight_matrix",
]
