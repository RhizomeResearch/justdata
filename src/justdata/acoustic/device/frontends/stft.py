"""Pure-JAX STFT windowing, framing, power spectrogram, and raw-waveform frontends."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from justdata.acoustic.configs import compute_num_frames
from justdata.acoustic.device.normalization import apply_feature_normalization
from justdata.core.specs import get_config_field as _get_field


def _vmap_waveform_frontend(
    batch: Mapping[str, Any],
    *,
    op_name: str,
    waveform_key: str,
    output_key: str,
    has_view_axis: bool,
    fn: Callable[..., jax.Array],
    waveform_length_key: str | None = None,
) -> dict[str, Any]:
    """Run a per-sample waveform frontend across ``[B, ...]`` or ``[B, V, ...]`` batches."""
    if waveform_key not in batch:
        raise KeyError(
            f"{op_name} waveform key {waveform_key!r} not "
            f"found in device batch; available keys: {sorted(batch)}."
        )

    wf = jnp.asarray(batch[waveform_key], dtype=jnp.float32)
    wf_len = None if waveform_length_key is None else batch.get(waveform_length_key)

    if has_view_axis or wf.ndim == 4:
        if wf.ndim not in (3, 4):
            raise ValueError(
                f"Multi-view {op_name} expects waveform shape "
                f"[B, V, T] or [B, V, T, C], got {wf.shape}."
            )
        if wf_len is None:
            features = jax.vmap(jax.vmap(fn))(wf)
        else:
            len_arr = jnp.asarray(wf_len, dtype=jnp.int32)
            if len_arr.ndim == 2:
                features = jax.vmap(jax.vmap(fn))(wf, len_arr)
            elif len_arr.ndim == 1:
                features = jax.vmap(
                    lambda views, ln: jax.vmap(lambda x: fn(x, ln))(views)
                )(wf, len_arr)
            else:
                raise ValueError(f"Unsupported waveform_length shape {len_arr.shape}.")
    elif wf.ndim in (2, 3):
        if wf_len is None:
            features = jax.vmap(fn)(wf)
        else:
            len_arr = jnp.asarray(wf_len, dtype=jnp.int32)
            features = jax.vmap(fn)(wf, len_arr)
    else:
        raise ValueError(
            f"{op_name} expects waveform shape [B, T], [B, T, C], "
            f"[B, V, T], or [B, V, T, C], got {wf.shape}."
        )

    out = dict(batch)
    out[output_key] = features
    return out


def _extract_stft_params(
    config: Any,
) -> tuple[int, int, int, int, str, bool, bool, str, float, bool, bool, float]:
    if config is None:
        raise ValueError("STFT config must not be None")
    sample_rate = int(_get_field(config, "sample_rate"))
    n_fft = int(_get_field(config, "n_fft"))
    win_length = int(_get_field(config, "win_length"))
    hop_length = int(_get_field(config, "hop_length"))
    if sample_rate <= 0 or n_fft <= 0 or win_length <= 0 or hop_length <= 0:
        raise ValueError("STFT sample_rate, n_fft, win_length, hop_length must be > 0")
    if win_length > n_fft:
        raise ValueError("win_length must be <= n_fft")
    window = str(_get_field(config, "window", "hann"))
    periodic_alias = _get_field(config, "periodic", None)
    window_periodic = (
        bool(periodic_alias)
        if periodic_alias is not None
        else bool(_get_field(config, "window_periodic", True))
    )
    center = bool(_get_field(config, "center", True))
    pad_mode = str(_get_field(config, "pad_mode", "reflect"))
    power = float(_get_field(config, "power", 2.0))
    normalized = bool(_get_field(config, "normalized", False))
    onesided = bool(_get_field(config, "onesided", True))
    eps = float(_get_field(config, "eps", 1e-10))
    return (
        sample_rate,
        n_fft,
        win_length,
        hop_length,
        window,
        window_periodic,
        center,
        pad_mode,
        power,
        normalized,
        onesided,
        eps,
    )


def ensure_waveform_tc(audio: jax.Array) -> jax.Array:
    """Ensure unbatched waveform is ``float32`` with shape ``[T, C]``."""
    arr = jnp.asarray(audio, dtype=jnp.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(
            "Audio frontend input must be a waveform with shape [T] or [T, C]; "
            f"got shape {arr.shape}."
        )
    return arr


@lru_cache(maxsize=64)
def _precomputed_window_np(
    window: str,
    win_length: int,
    periodic: bool,
    frame_length: int,
) -> np.ndarray:
    """Precompute STFT window in host ``np.float64`` and cast to ``np.float32``."""
    if win_length == 1:
        base = np.ones((1,), dtype=np.float64)
    elif window == "rectangular":
        base = np.ones((win_length,), dtype=np.float64)
    else:
        n = np.arange(win_length, dtype=np.float64)
        denom = float(win_length if periodic else win_length - 1)
        if window == "hann":
            base = np.maximum(0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom), 0.0)
        elif window == "hamming":
            base = 0.54 - 0.46 * np.cos(2.0 * np.pi * n / denom)
        elif window == "povey":
            hann = np.maximum(0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom), 0.0)
            base = np.power(hann, 0.85)
        else:
            raise ValueError(f"Unknown STFT window: {window!r}")

    pad = frame_length - win_length
    if pad > 0:
        left = pad // 2
        base = np.pad(base, (left, pad - left), mode="constant")
    return np.ascontiguousarray(base, dtype=np.float32)


def precomputed_window(
    config: Any,
    *,
    frame_length: int | None = None,
) -> jax.Array:
    """Return host-precomputed ``float32`` STFT window for ``config``."""
    _, _, win_length, _, window, window_periodic, *_ = _extract_stft_params(config)
    resolved_frame_length = win_length if frame_length is None else int(frame_length)
    return jnp.asarray(
        _precomputed_window_np(
            window,
            win_length,
            window_periodic,
            resolved_frame_length,
        )
    )


def reflect_or_constant_pad(
    audio: jax.Array,
    pad: int,
    pad_mode: str,
) -> jax.Array:
    """Pad ``[T, C]`` waveform on both ends, falling back to constant if ``T <= pad``."""
    if pad <= 0:
        return audio

    paddings = ((pad, pad), (0, 0))
    if pad_mode == "constant":
        return jnp.pad(audio, paddings, mode="constant")
    if pad_mode != "reflect":
        raise ValueError(f"Unknown STFT pad_mode: {pad_mode!r}")

    if audio.shape[0] > pad:
        return jnp.pad(audio, paddings, mode="reflect")
    return jnp.pad(audio, paddings, mode="constant")


def frame_signal(
    signal: jax.Array,
    frame_length: int,
    frame_step: int,
) -> jax.Array:
    """Extract strided frames along axis 0 with ``pad_end=False``.

    Input shape: ``[T, ...]`` -> Output shape: ``[num_frames, frame_length, ...]``.
    """
    num_samples = signal.shape[0]
    if num_samples < frame_length:
        return jnp.zeros((0, frame_length) + signal.shape[1:], dtype=signal.dtype)
    num_frames = 1 + (num_samples - frame_length) // frame_step
    starts = jnp.arange(num_frames, dtype=jnp.int32) * jnp.int32(frame_step)
    return jax.vmap(
        lambda start: jax.lax.dynamic_slice_in_dim(signal, start, frame_length, axis=0)
    )(starts)


def _full_spectrum_from_onesided(spectrum: jax.Array, n_fft: int) -> jax.Array:
    if n_fft % 2 == 0:
        reflected = spectrum[:, 1:-1, :]
    else:
        reflected = spectrum[:, 1:, :]
    return jnp.concatenate([spectrum, reflected[:, ::-1, :]], axis=1)


def stft_power_spectrogram(
    audio: jax.Array,
    config: Any,
    *,
    preemphasis: float = 0.0,
    frame_length: int | None = None,
) -> jax.Array:
    """Compute ``[T_frames, F, C]`` STFT magnitude or power spectrogram in pure JAX."""
    (
        _sample_rate,
        n_fft,
        win_length,
        hop_length,
        window_name,
        window_periodic,
        center,
        pad_mode,
        power,
        normalized,
        onesided,
        eps,
    ) = _extract_stft_params(config)

    arr = ensure_waveform_tc(audio)

    if preemphasis:
        arr = arr[1:] - jnp.float32(preemphasis) * arr[:-1]

    if center:
        arr = reflect_or_constant_pad(arr, n_fft // 2, pad_mode)

    resolved_frame_length = win_length if frame_length is None else int(frame_length)
    frames = frame_signal(arr, resolved_frame_length, hop_length)
    window = jnp.asarray(
        _precomputed_window_np(
            window_name,
            win_length,
            window_periodic,
            resolved_frame_length,
        )
    )
    frames = frames * window[None, :, None]

    # Transpose to [num_frames, C, frame_length] for rfft on last axis, then back to [T, F, C].
    frames_tcf = jnp.transpose(frames, (0, 2, 1))
    complex_spec = jnp.fft.rfft(frames_tcf, n=n_fft, axis=-1)
    complex_spec = jnp.transpose(complex_spec, (0, 2, 1))

    if normalized:
        complex_spec = complex_spec / jnp.sqrt(jnp.float32(win_length))

    if power == 2.0:
        spectrogram = jnp.square(complex_spec.real) + jnp.square(complex_spec.imag)
    elif power == 1.0:
        spectrogram = jnp.abs(complex_spec)
    else:
        magnitude = jnp.abs(complex_spec)
        spectrogram = jnp.power(
            jnp.maximum(magnitude, jnp.float32(eps)),
            jnp.float32(power),
        )

    if not onesided:
        spectrogram = _full_spectrum_from_onesided(spectrogram, n_fft)

    return jnp.asarray(spectrogram, dtype=jnp.float32)


def raw_waveform(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
) -> jax.Array:
    """Return ``[T, C]`` float32 waveform with optional configured feature normalization."""
    waveform = ensure_waveform_tc(audio)
    if not apply_norm:
        return waveform
    return apply_feature_normalization(waveform, _get_field(config, "norm", None))


def stft_magnitude(
    audio: jax.Array,
    config: Any,
    *,
    apply_norm: bool = True,
) -> jax.Array:
    """Compute STFT spectrogram frontend with optional configured feature normalization."""
    stft_cfg = _get_field(config, "stft", None)
    if stft_cfg is None:
        raise ValueError("stft_magnitude frontend requires config.stft")
    features = stft_power_spectrogram(audio, stft_cfg)
    if not apply_norm:
        return features
    return apply_feature_normalization(features, _get_field(config, "norm", None))


__all__ = [
    "compute_num_frames",
    "ensure_waveform_tc",
    "frame_signal",
    "precomputed_window",
    "raw_waveform",
    "reflect_or_constant_pad",
    "stft_magnitude",
    "stft_power_spectrogram",
]
