"""Pure-JAX log, log10, dB, and PCEN spectrogram compression and log-mel frontend."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp

from justdata.acoustic.device.frontends.mel import mel_spectrogram
from justdata.acoustic.device.normalization import apply_feature_normalization


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _example_axes(x: jax.Array) -> tuple[int, ...]:
    if x.ndim >= 4:
        return tuple(range(1, x.ndim))
    return tuple(range(x.ndim))


def _ref_value(x: jax.Array, ref: float | str) -> jax.Array:
    if ref == "max":
        return jnp.maximum(
            jnp.max(x, axis=_example_axes(x), keepdims=True),
            jnp.float32(1e-30),
        )
    return jnp.float32(ref)


def pcen_compression(x: jax.Array, config: Any = None) -> jax.Array:
    """Per-Channel Energy Normalization using ``jax.lax.scan`` along time axis 0."""
    amin = float(_get_field(config, "amin", 1e-10))
    smooth_coef = float(_get_field(config, "smooth_coef", 0.025))
    eps = float(_get_field(config, "eps", 1e-6))
    alpha = float(_get_field(config, "alpha", 0.98))
    delta = float(_get_field(config, "delta", 2.0))
    r = float(_get_field(config, "r", 0.5))

    arr = jnp.asarray(x, dtype=jnp.float32)
    arr = jnp.maximum(arr, jnp.float32(amin))
    if arr.shape[0] == 0:
        return arr

    smooth = jnp.float32(smooth_coef)
    one_minus_smooth = jnp.float32(1.0) - smooth
    first = arr[0]

    def _scan_step(prev: jax.Array, current: jax.Array) -> tuple[jax.Array, jax.Array]:
        nxt = one_minus_smooth * prev + smooth * current
        return nxt, nxt

    if arr.shape[0] == 1:
        smoother = first[None, ...]
    else:
        _, rest = jax.lax.scan(_scan_step, first, arr[1:])
        smoother = jnp.concatenate([first[None, ...], rest], axis=0)

    pcen = jnp.power(
        arr / jnp.power(jnp.float32(eps) + smoother, jnp.float32(alpha))
        + jnp.float32(delta),
        jnp.float32(r),
    ) - jnp.power(jnp.float32(delta), jnp.float32(r))
    return jnp.maximum(pcen, jnp.float32(0.0))


def compress_log(x: jax.Array, config: Any = None) -> jax.Array:
    """Apply ``log``, ``log10``, ``db``, or ``pcen`` compression in pure JAX."""
    kind = str(_get_field(config, "kind", "log"))
    amin = float(_get_field(config, "amin", 1e-10))
    log_offset = float(_get_field(config, "log_offset", 0.0))
    ref = _get_field(config, "ref", 1.0)
    top_db = _get_field(config, "top_db", None)

    arr = jnp.asarray(x, dtype=jnp.float32)
    floor = jnp.maximum(arr, jnp.float32(amin))

    if kind == "log":
        return jnp.log(floor + jnp.float32(log_offset))

    if kind == "log10":
        return jnp.log10(floor + jnp.float32(log_offset))

    if kind == "db":
        ref_val = _ref_value(floor, ref)
        db = jnp.float32(10.0) * jnp.log10(floor / ref_val)
        if top_db is not None:
            peak = jnp.max(db, axis=_example_axes(db), keepdims=True)
            db = jnp.maximum(db, peak - jnp.float32(top_db))
        return db

    if kind == "pcen":
        return pcen_compression(floor, config)

    raise ValueError(f"Unknown log compression kind: {kind!r}")


def logmel(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
) -> jax.Array:
    """Compute log/dB/PCEN mel spectrogram with optional configured feature normalization."""
    compression = _get_field(config, "log", None) or {"kind": "log"}
    features = compress_log(mel_spectrogram(audio, config), compression)
    if not apply_norm:
        return features
    return apply_feature_normalization(features, _get_field(config, "norm", None))


__all__ = [
    "compress_log",
    "logmel",
    "pcen_compression",
]
