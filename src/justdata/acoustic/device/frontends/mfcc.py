"""Pure-JAX MFCC frontend using host-float64 DCT-II basis and Precision.HIGHEST."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from justdata.acoustic.device.frontends.log import compress_log
from justdata.acoustic.device.frontends.mel import mel_spectrogram
from justdata.acoustic.device.normalization import apply_feature_normalization


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


@lru_cache(maxsize=64)
def _dct_ii_basis_np(num_mels: int, n_mfcc: int) -> np.ndarray:
    """Precompute ``M x K`` DCT-II basis in host ``np.float64`` cast to ``np.float32``.

    ``W[m, k] = sqrt(2.0 / M) * cos(pi * (m + 0.5) * k / M)`` for all ``k`` including ``k=0``.
    """
    k_dim = min(num_mels, n_mfcc)
    m = np.arange(num_mels, dtype=np.float64)[:, None]
    k = np.arange(k_dim, dtype=np.float64)[None, :]
    basis = np.sqrt(2.0 / float(num_mels)) * np.cos(
        np.pi * (m + 0.5) * k / float(num_mels)
    )
    return np.ascontiguousarray(basis, dtype=np.float32)


def mfccs_from_log_mel_spectrograms(
    log_mel: jax.Array,
    *,
    n_mfcc: int | None = None,
) -> jax.Array:
    """Compute MFCCs from ``[T, M, C]`` log-mel spectrogram at ``Precision.HIGHEST``."""
    arr = jnp.asarray(log_mel, dtype=jnp.float32)
    num_mels = arr.shape[1]
    k_dim = num_mels if n_mfcc is None else min(num_mels, int(n_mfcc))
    basis = jnp.asarray(_dct_ii_basis_np(num_mels, k_dim))
    return jnp.einsum(
        "tmc,mk->tkc",
        arr,
        basis,
        precision=jax.lax.Precision.HIGHEST,
    )


def mfcc(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
) -> jax.Array:
    """Compute MFCC frontend with optional configured feature normalization."""
    compression = _get_field(config, "log", None) or {"kind": "log"}
    n_mfcc = int(_get_field(config, "n_mfcc", 13))
    log_mel = compress_log(mel_spectrogram(audio, config), compression)
    coefficients = mfccs_from_log_mel_spectrograms(log_mel, n_mfcc=n_mfcc)
    if not apply_norm:
        return coefficients
    return apply_feature_normalization(coefficients, _get_field(config, "norm", None))


__all__ = [
    "mfcc",
    "mfccs_from_log_mel_spectrograms",
]
