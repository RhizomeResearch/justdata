"""Pure-JAX per-sample spectrogram augmentations (SpecAugment, roll, shift, erasing, EQ)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

from justdata.jax.prng import require_key

SpectrogramLayout = Literal["tf", "ft", "tfc", "cft"]
BatchSpectrogramLayout = Literal["tf", "ft", "tfc", "cft", "btf", "bft", "btfc", "bcft"]
FillValue = Literal["zero", "mean", "min"]

_VALID_SAMPLE_LAYOUTS: frozenset[str] = frozenset({"tf", "ft", "tfc", "cft"})
_VALID_BATCH_LAYOUTS: frozenset[str] = frozenset(
    {"tf", "ft", "tfc", "cft", "btf", "bft", "btfc", "bcft"}
)
_VALID_FILL_VALUES: frozenset[str] = frozenset({"zero", "mean", "min"})


def _validate_probability(value: float, *, name: str = "prob") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 <= float(value) <= 1.0)
    ):
        raise ValueError(f"`{name}` must be a finite float in [0, 1], got {value!r}.")
    return float(value)


def _validate_nonneg_int(value: int | None, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"`{name}` must be a non-negative int or None, got {value!r}.")
    return value


def _resolve_sample_keys(
    key: jax.Array | None,
    batch_size: int,
    op_name: str,
) -> jax.Array:
    """Accept either ``Key[B]`` from ``DeviceStage`` or a single scalar PRNG key."""
    resolved = require_key(key, op_name)
    if jax.dtypes.issubdtype(resolved.dtype, jax.dtypes.prng_key):
        if resolved.ndim == 0:
            return jax.random.split(resolved, batch_size)
        if resolved.ndim == 1 and resolved.shape[0] == batch_size:
            return resolved
        raise ValueError(
            f"{op_name} expected a scalar PRNG key or Key[{batch_size}], "
            f"got shape {resolved.shape}."
        )
    if resolved.ndim == 1 and resolved.shape == (2,):
        return jax.random.split(resolved, batch_size)
    if resolved.ndim == 2 and resolved.shape == (batch_size, 2):
        return resolved
    raise ValueError(
        f"{op_name} expected a PRNG key of shape (2,) or ({batch_size}, 2), "
        f"got shape {resolved.shape}."
    )


def _uniform_int_inclusive(
    key: jax.Array,
    minval: jax.Array | int,
    maxval: jax.Array | int,
) -> jax.Array:
    lo = jnp.asarray(minval, dtype=jnp.int32)
    hi = jnp.asarray(maxval, dtype=jnp.int32)
    span = jnp.maximum(hi - lo + jnp.int32(1), jnp.int32(1))
    u = jax.random.uniform(key, (), dtype=jnp.float32)
    offset = jnp.floor(u * span.astype(jnp.float32)).astype(jnp.int32)
    offset = jnp.clip(offset, jnp.int32(0), span - jnp.int32(1))
    return jnp.where(hi <= lo, lo, lo + offset)


def _uniform_float(key: jax.Array, minval: float, maxval: float) -> jax.Array:
    lo = jnp.float32(minval)
    hi = jnp.float32(maxval)
    return lo + jax.random.uniform(key, (), dtype=jnp.float32) * (hi - lo)


def _resolve_layout(
    x: jax.Array,
    layout: SpectrogramLayout | None,
) -> SpectrogramLayout:
    if layout is not None:
        if layout not in _VALID_SAMPLE_LAYOUTS:
            raise ValueError(
                f"layout must be one of {sorted(_VALID_SAMPLE_LAYOUTS)}, got {layout!r}"
            )
        return layout
    if x.ndim == 2:
        return "tf"
    if x.ndim == 3:
        return "tfc"
    raise ValueError(
        f"Spectrogram augment input must have rank 2 or 3, got shape {x.shape}."
    )


def _as_tfc(
    spectrogram: jax.Array,
    layout: SpectrogramLayout | None = None,
) -> tuple[jax.Array, SpectrogramLayout]:
    x = jnp.asarray(spectrogram)
    resolved = _resolve_layout(x, layout)
    if resolved == "tf":
        if x.ndim != 2:
            raise ValueError(f"layout='tf' expects shape [T, F], got {x.shape}.")
        return x[:, :, None], resolved
    if resolved == "ft":
        if x.ndim != 2:
            raise ValueError(f"layout='ft' expects shape [F, T], got {x.shape}.")
        return jnp.swapaxes(x, 0, 1)[:, :, None], resolved
    if resolved == "tfc":
        if x.ndim != 3:
            raise ValueError(f"layout='tfc' expects shape [T, F, C], got {x.shape}.")
        return x, resolved
    if resolved == "cft":
        if x.ndim != 3:
            raise ValueError(f"layout='cft' expects shape [C, F, T], got {x.shape}.")
        return jnp.transpose(x, (2, 1, 0)), resolved
    raise ValueError(f"Unsupported spectrogram layout: {resolved!r}")


def _restore_from_tfc(x: jax.Array, layout: SpectrogramLayout) -> jax.Array:
    if layout == "tf":
        return jnp.squeeze(x, axis=-1)
    if layout == "ft":
        return jnp.swapaxes(jnp.squeeze(x, axis=-1), 0, 1)
    if layout == "tfc":
        return x
    if layout == "cft":
        return jnp.transpose(x, (2, 1, 0))
    raise ValueError(f"Unsupported spectrogram layout: {layout!r}")


def _resolve_batch_layout(
    x: jax.Array,
    layout: BatchSpectrogramLayout | None,
) -> BatchSpectrogramLayout:
    if layout is not None:
        if layout not in _VALID_BATCH_LAYOUTS:
            raise ValueError(
                f"layout must be one of {sorted(_VALID_BATCH_LAYOUTS)}, got {layout!r}"
            )
        return layout
    if x.ndim == 2:
        return "tf"
    if x.ndim == 3:
        return "btf"
    if x.ndim == 4:
        return "btfc"
    raise ValueError(
        f"Batch spectrogram input must have rank 2, 3, or 4; got shape {x.shape}."
    )


def _as_btfc(
    spectrogram: jax.Array,
    layout: BatchSpectrogramLayout | None = None,
) -> tuple[jax.Array, BatchSpectrogramLayout]:
    x = jnp.asarray(spectrogram)
    resolved = _resolve_batch_layout(x, layout)
    if resolved in ("tf", "ft", "tfc", "cft"):
        sample, _ = _as_tfc(x, resolved)  # type: ignore[arg-type]
        return sample[None, ...], resolved
    if resolved == "btf":
        if x.ndim != 3:
            raise ValueError(f"layout='btf' expects shape [B, T, F], got {x.shape}.")
        return x[:, :, :, None], resolved
    if resolved == "bft":
        if x.ndim != 3:
            raise ValueError(f"layout='bft' expects shape [B, F, T], got {x.shape}.")
        return jnp.swapaxes(x, 1, 2)[:, :, :, None], resolved
    if resolved == "btfc":
        if x.ndim != 4:
            raise ValueError(
                f"layout='btfc' expects shape [B, T, F, C], got {x.shape}."
            )
        return x, resolved
    if resolved == "bcft":
        if x.ndim != 4:
            raise ValueError(
                f"layout='bcft' expects shape [B, C, F, T], got {x.shape}."
            )
        return jnp.transpose(x, (0, 3, 2, 1)), resolved
    raise ValueError(f"Unsupported batch spectrogram layout: {resolved!r}")


def _restore_from_btfc(x: jax.Array, layout: BatchSpectrogramLayout) -> jax.Array:
    if layout in ("tf", "ft", "tfc", "cft"):
        return _restore_from_tfc(x[0], layout)  # type: ignore[arg-type]
    if layout == "btf":
        return jnp.squeeze(x, axis=-1)
    if layout == "bft":
        return jnp.swapaxes(jnp.squeeze(x, axis=-1), 1, 2)
    if layout == "btfc":
        return x
    if layout == "bcft":
        return jnp.transpose(x, (0, 3, 2, 1))
    raise ValueError(f"Unsupported batch spectrogram layout: {layout!r}")


def _fill_scalar(x: jax.Array, fill_value: FillValue) -> jax.Array:
    if fill_value == "zero":
        return jnp.zeros((), dtype=x.dtype)
    if fill_value == "mean":
        return jnp.mean(x.astype(jnp.float32)).astype(x.dtype)
    if fill_value == "min":
        return jnp.min(x)
    raise ValueError("fill_value must be one of 'zero', 'mean', or 'min'")


def _sample_span(
    size: int,
    max_width: int | None,
    width_key: jax.Array,
    start_key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    if max_width is not None and max_width < 0:
        raise ValueError("mask width must be non-negative")
    limit = size if max_width is None else min(int(max_width), size)
    width = _uniform_int_inclusive(width_key, 0, limit)
    max_start = jnp.maximum(jnp.int32(size) - width, jnp.int32(0))
    start = _uniform_int_inclusive(start_key, 0, max_start)
    return start, width


def _apply_prob(
    orig: jax.Array,
    candidate: jax.Array,
    prob: float,
    gate_key: jax.Array,
) -> jax.Array:
    if prob <= 0.0:
        return orig
    if prob >= 1.0:
        return candidate
    should_apply = jax.random.uniform(gate_key, (), dtype=jnp.float32) < jnp.float32(
        prob
    )
    return jnp.where(should_apply, candidate, orig)


def frequency_mask(
    spectrogram: jax.Array,
    *,
    key: jax.Array,
    max_width: int = 0,
    fill_value: FillValue = "zero",
    prob: float = 1.0,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Mask a random contiguous frequency band on an unbatched spectrogram."""
    _validate_nonneg_int(max_width, name="max_width")
    _validate_probability(prob, name="prob")
    x, resolved_layout = _as_tfc(spectrogram, layout)
    if prob <= 0.0 or max_width <= 0:
        return _restore_from_tfc(x, resolved_layout)

    gate_key, width_key, start_key = jax.random.split(
        require_key(key, "frequency_mask"), 3
    )
    fill = _fill_scalar(x, fill_value)
    freq = x.shape[1]
    start, width = _sample_span(freq, max_width, width_key, start_key)
    positions = jnp.arange(freq, dtype=jnp.int32)
    mask = (positions >= start) & (positions < start + width)
    masked = jnp.where(mask[None, :, None], fill, x)
    return _restore_from_tfc(_apply_prob(x, masked, prob, gate_key), resolved_layout)


def time_mask(
    spectrogram: jax.Array,
    *,
    key: jax.Array,
    max_width: int = 0,
    fill_value: FillValue = "zero",
    prob: float = 1.0,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Mask a random contiguous time span on an unbatched spectrogram."""
    _validate_nonneg_int(max_width, name="max_width")
    _validate_probability(prob, name="prob")
    x, resolved_layout = _as_tfc(spectrogram, layout)
    if prob <= 0.0 or max_width <= 0:
        return _restore_from_tfc(x, resolved_layout)

    gate_key, width_key, start_key = jax.random.split(require_key(key, "time_mask"), 3)
    fill = _fill_scalar(x, fill_value)
    time = x.shape[0]
    start, width = _sample_span(time, max_width, width_key, start_key)
    positions = jnp.arange(time, dtype=jnp.int32)
    mask = (positions >= start) & (positions < start + width)
    masked = jnp.where(mask[:, None, None], fill, x)
    return _restore_from_tfc(_apply_prob(x, masked, prob, gate_key), resolved_layout)


def spec_augment(
    spectrogram: jax.Array,
    *,
    key: jax.Array,
    freq_mask_max_width: int = 0,
    time_mask_max_width: int = 0,
    num_freq_masks: int = 1,
    num_time_masks: int = 1,
    fill_value: FillValue = "zero",
    prob: float = 1.0,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Apply SpecAugment (``num_freq_masks`` frequency masks + ``num_time_masks`` time masks)."""
    _validate_nonneg_int(freq_mask_max_width, name="freq_mask_max_width")
    _validate_nonneg_int(time_mask_max_width, name="time_mask_max_width")
    _validate_nonneg_int(num_freq_masks, name="num_freq_masks")
    _validate_nonneg_int(num_time_masks, name="num_time_masks")
    _validate_probability(prob, name="prob")

    x, resolved_layout = _as_tfc(spectrogram, layout)
    if prob <= 0.0 or (
        (freq_mask_max_width <= 0 or num_freq_masks <= 0)
        and (time_mask_max_width <= 0 or num_time_masks <= 0)
    ):
        return _restore_from_tfc(x, resolved_layout)

    resolved_key = require_key(key, "spec_augment")
    gate_key, freq_root, time_root = jax.random.split(resolved_key, 3)
    fill = _fill_scalar(x, fill_value)
    cur = x

    if freq_mask_max_width > 0 and num_freq_masks > 0:
        freq = cur.shape[1]
        freq_positions = jnp.arange(freq, dtype=jnp.int32)
        for fk in jax.random.split(freq_root, num_freq_masks):
            wk, sk = jax.random.split(fk, 2)
            start, width = _sample_span(freq, freq_mask_max_width, wk, sk)
            mask = (freq_positions >= start) & (freq_positions < start + width)
            cur = jnp.where(mask[None, :, None], fill, cur)

    if time_mask_max_width > 0 and num_time_masks > 0:
        time = cur.shape[0]
        time_positions = jnp.arange(time, dtype=jnp.int32)
        for tk in jax.random.split(time_root, num_time_masks):
            wk, sk = jax.random.split(tk, 2)
            start, width = _sample_span(time, time_mask_max_width, wk, sk)
            mask = (time_positions >= start) & (time_positions < start + width)
            cur = jnp.where(mask[:, None, None], fill, cur)

    return _restore_from_tfc(_apply_prob(x, cur, prob, gate_key), resolved_layout)


def spectrogram_time_roll(
    spectrogram: jax.Array,
    *,
    key: jax.Array | None = None,
    max_shift: int = 0,
    shift: int | jax.Array | None = None,
    prob: float = 1.0,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Circularly roll an unbatched spectrogram along the time axis."""
    _validate_nonneg_int(max_shift, name="max_shift")
    _validate_probability(prob, name="prob")
    x, resolved_layout = _as_tfc(spectrogram, layout)
    if prob <= 0.0:
        return _restore_from_tfc(x, resolved_layout)

    if shift is None:
        gate_key, shift_key = jax.random.split(
            require_key(key, "spectrogram_time_roll"), 2
        )
        limit = min(int(max_shift), x.shape[0])
        sampled_shift = _uniform_int_inclusive(shift_key, -limit, limit)
    else:
        sampled_shift = jnp.asarray(shift, dtype=jnp.int32)
        gate_key = (
            jax.random.key(0)
            if (prob >= 1.0 and key is None)
            else require_key(key, "spectrogram_time_roll")
        )

    rolled = jnp.roll(x, shift=sampled_shift, axis=0)
    return _restore_from_tfc(_apply_prob(x, rolled, prob, gate_key), resolved_layout)


def _zero_shifted_frequency_edges(x: jax.Array, shift: jax.Array) -> jax.Array:
    freq = x.shape[1]
    clamped = jnp.clip(
        jnp.asarray(shift, dtype=jnp.int32), jnp.int32(-freq), jnp.int32(freq)
    )
    positions = jnp.arange(freq, dtype=jnp.int32)
    zero_pos = (clamped > jnp.int32(0)) & (positions < clamped)
    zero_neg = (clamped < jnp.int32(0)) & (positions >= jnp.int32(freq) + clamped)
    zero_mask = (zero_pos | zero_neg)[None, :, None]
    return jnp.where(zero_mask, jnp.zeros((), dtype=x.dtype), x)


def mel_bin_shift(
    spectrogram: jax.Array,
    *,
    key: jax.Array | None = None,
    max_bins: int = 0,
    shift: int | jax.Array | None = None,
    zero_pad: bool = True,
    prob: float = 1.0,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Shift frequency/mel bins with optional zero-padding of vacated edges."""
    _validate_nonneg_int(max_bins, name="max_bins")
    _validate_probability(prob, name="prob")
    x, resolved_layout = _as_tfc(spectrogram, layout)
    if prob <= 0.0:
        return _restore_from_tfc(x, resolved_layout)

    if shift is None:
        gate_key, shift_key = jax.random.split(require_key(key, "mel_bin_shift"), 2)
        limit = min(int(max_bins), x.shape[1])
        sampled_shift = _uniform_int_inclusive(shift_key, -limit, limit)
    else:
        sampled_shift = jnp.asarray(shift, dtype=jnp.int32)
        gate_key = (
            jax.random.key(0)
            if (prob >= 1.0 and key is None)
            else require_key(key, "mel_bin_shift")
        )

    shifted = jnp.roll(x, shift=sampled_shift, axis=1)
    if zero_pad:
        shifted = _zero_shifted_frequency_edges(shifted, sampled_shift)
    return _restore_from_tfc(_apply_prob(x, shifted, prob, gate_key), resolved_layout)


def time_frequency_erasing(
    spectrogram: jax.Array,
    *,
    key: jax.Array,
    max_time_width: int | None = None,
    max_freq_width: int | None = None,
    fill_value: FillValue = "zero",
    prob: float = 1.0,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Erase a random rectangular time-frequency patch on an unbatched spectrogram."""
    _validate_nonneg_int(max_time_width, name="max_time_width")
    _validate_nonneg_int(max_freq_width, name="max_freq_width")
    _validate_probability(prob, name="prob")
    x, resolved_layout = _as_tfc(spectrogram, layout)
    if prob <= 0.0:
        return _restore_from_tfc(x, resolved_layout)

    gate_key, t_wk, t_sk, f_wk, f_sk = jax.random.split(
        require_key(key, "time_frequency_erasing"), 5
    )
    fill = _fill_scalar(x, fill_value)
    time, freq = x.shape[0], x.shape[1]
    t_start, t_width = _sample_span(time, max_time_width, t_wk, t_sk)
    f_start, f_width = _sample_span(freq, max_freq_width, f_wk, f_sk)
    t_pos = jnp.arange(time, dtype=jnp.int32)
    f_pos = jnp.arange(freq, dtype=jnp.int32)
    t_mask = (t_pos >= t_start) & (t_pos < t_start + t_width)
    f_mask = (f_pos >= f_start) & (f_pos < f_start + f_width)
    mask = t_mask[:, None] & f_mask[None, :]
    erased = jnp.where(mask[:, :, None], fill, x)
    return _restore_from_tfc(_apply_prob(x, erased, prob, gate_key), resolved_layout)


def random_eq(
    spectrogram: jax.Array,
    *,
    key: jax.Array,
    num_bands: int = 1,
    min_db: float = -6.0,
    max_db: float = 6.0,
    min_band_width: int = 1,
    max_band_width: int | None = None,
    prob: float = 1.0,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Apply multiplicative random dB equalization across random frequency bands."""
    if isinstance(num_bands, bool) or num_bands < 0:
        raise ValueError("num_bands must be non-negative")
    if isinstance(min_band_width, bool) or min_band_width <= 0:
        raise ValueError("min_band_width must be positive")
    if min_db > max_db:
        raise ValueError("min_db must be <= max_db")
    _validate_nonneg_int(max_band_width, name="max_band_width")
    _validate_probability(prob, name="prob")

    x, resolved_layout = _as_tfc(spectrogram, layout)
    if prob <= 0.0 or num_bands == 0:
        return _restore_from_tfc(x, resolved_layout)

    keys = jax.random.split(require_key(key, "random_eq"), 1 + num_bands * 3)
    gate_key = keys[0]
    band_keys = keys[1:]
    freq = x.shape[1]
    positions = jnp.arange(freq, dtype=jnp.int32)
    gains = jnp.ones((freq,), dtype=jnp.float32)
    width_max = freq if max_band_width is None else min(int(max_band_width), freq)
    width_min = min(int(min_band_width), width_max)

    for band_idx in range(num_bands):
        wk = band_keys[band_idx * 3]
        sk = band_keys[band_idx * 3 + 1]
        gk = band_keys[band_idx * 3 + 2]
        width = _uniform_int_inclusive(wk, width_min, width_max)
        max_start = jnp.maximum(jnp.int32(freq) - width, jnp.int32(0))
        start = _uniform_int_inclusive(sk, 0, max_start)
        gain_db = _uniform_float(gk, min_db, max_db)
        gain = jnp.power(jnp.float32(10.0), gain_db / jnp.float32(20.0))
        mask = (positions >= start) & (positions < start + width)
        gains = jnp.where(mask, gains * gain, gains)

    equalized = (x.astype(jnp.float32) * gains[None, :, None]).astype(x.dtype)
    return _restore_from_tfc(_apply_prob(x, equalized, prob, gate_key), resolved_layout)


def _apply_per_sample_masked(
    batch: dict[str, Any],
    feature_key: str,
    key: jax.Array | None,
    op_name: str,
    fn: Any,
) -> dict[str, Any]:
    if feature_key not in batch:
        return dict(batch)
    arr = jnp.asarray(batch[feature_key])
    sample_keys = _resolve_sample_keys(key, arr.shape[0], op_name)
    augmented = jax.vmap(fn)(arr, sample_keys)
    if "padding_mask" in batch:
        mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
        bcast = (mask.shape[0],) + (1,) * (arr.ndim - 1)
        augmented = jnp.where(mask.reshape(bcast), augmented, arr)
    out = dict(batch)
    out[feature_key] = augmented
    return out


@dataclass(frozen=True)
class SpecAugment:
    """Per-sample pure-JAX SpecAugment ``DeviceOp`` (frequency + time masking)."""

    freq_mask_max_width: int = 0
    time_mask_max_width: int = 0
    num_freq_masks: int = 1
    num_time_masks: int = 1
    fill_value: FillValue = "zero"
    prob: float = 1.0
    feature_key: str = "features"
    layout: SpectrogramLayout | None = None
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.freq_mask_max_width, name="freq_mask_max_width")
        _validate_nonneg_int(self.time_mask_max_width, name="time_mask_max_width")
        _validate_nonneg_int(self.num_freq_masks, name="num_freq_masks")
        _validate_nonneg_int(self.num_time_masks, name="num_time_masks")
        if self.fill_value not in _VALID_FILL_VALUES:
            raise ValueError(
                f"fill_value must be one of {sorted(_VALID_FILL_VALUES)}, got {self.fill_value!r}"
            )
        if self.layout is not None and self.layout not in _VALID_SAMPLE_LAYOUTS:
            raise ValueError(
                f"layout must be one of {sorted(_VALID_SAMPLE_LAYOUTS)}, got {self.layout!r}"
            )
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(batch)
        return _apply_per_sample_masked(
            batch,
            self.feature_key,
            key,
            type(self).__name__,
            lambda x, k: spec_augment(
                x,
                key=k,
                freq_mask_max_width=self.freq_mask_max_width,
                time_mask_max_width=self.time_mask_max_width,
                num_freq_masks=self.num_freq_masks,
                num_time_masks=self.num_time_masks,
                fill_value=self.fill_value,
                prob=self.prob,
                layout=self.layout,
            ),
        )


SpecAugmentOp = SpecAugment


@dataclass(frozen=True)
class FrequencyMaskOp:
    """Per-sample pure-JAX frequency masking ``DeviceOp``."""

    max_width: int = 0
    fill_value: FillValue = "zero"
    prob: float = 1.0
    feature_key: str = "features"
    layout: SpectrogramLayout | None = None
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.max_width, name="max_width")
        if self.fill_value not in _VALID_FILL_VALUES:
            raise ValueError(f"Unsupported fill_value: {self.fill_value!r}")
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(batch)
        return _apply_per_sample_masked(
            batch,
            self.feature_key,
            key,
            type(self).__name__,
            lambda x, k: frequency_mask(
                x,
                key=k,
                max_width=self.max_width,
                fill_value=self.fill_value,
                prob=self.prob,
                layout=self.layout,
            ),
        )


@dataclass(frozen=True)
class TimeMaskOp:
    """Per-sample pure-JAX time masking ``DeviceOp``."""

    max_width: int = 0
    fill_value: FillValue = "zero"
    prob: float = 1.0
    feature_key: str = "features"
    layout: SpectrogramLayout | None = None
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.max_width, name="max_width")
        if self.fill_value not in _VALID_FILL_VALUES:
            raise ValueError(f"Unsupported fill_value: {self.fill_value!r}")
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(batch)
        return _apply_per_sample_masked(
            batch,
            self.feature_key,
            key,
            type(self).__name__,
            lambda x, k: time_mask(
                x,
                key=k,
                max_width=self.max_width,
                fill_value=self.fill_value,
                prob=self.prob,
                layout=self.layout,
            ),
        )


@dataclass(frozen=True)
class SpectrogramTimeRollOp:
    """Per-sample pure-JAX circular spectrogram time roll ``DeviceOp``."""

    max_shift: int = 0
    shift: int | None = None
    prob: float = 1.0
    feature_key: str = "features"
    layout: SpectrogramLayout | None = None
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.max_shift, name="max_shift")
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(batch)
        return _apply_per_sample_masked(
            batch,
            self.feature_key,
            key,
            type(self).__name__,
            lambda x, k: spectrogram_time_roll(
                x,
                key=k,
                max_shift=self.max_shift,
                shift=self.shift,
                prob=self.prob,
                layout=self.layout,
            ),
        )


@dataclass(frozen=True)
class MelBinShiftOp:
    """Per-sample pure-JAX mel-bin shift ``DeviceOp``."""

    max_bins: int = 0
    shift: int | None = None
    zero_pad: bool = True
    prob: float = 1.0
    feature_key: str = "features"
    layout: SpectrogramLayout | None = None
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.max_bins, name="max_bins")
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(batch)
        return _apply_per_sample_masked(
            batch,
            self.feature_key,
            key,
            type(self).__name__,
            lambda x, k: mel_bin_shift(
                x,
                key=k,
                max_bins=self.max_bins,
                shift=self.shift,
                zero_pad=self.zero_pad,
                prob=self.prob,
                layout=self.layout,
            ),
        )


@dataclass(frozen=True)
class TimeFrequencyErasingOp:
    """Per-sample pure-JAX rectangular time-frequency erasing ``DeviceOp``."""

    max_time_width: int | None = None
    max_freq_width: int | None = None
    fill_value: FillValue = "zero"
    prob: float = 1.0
    feature_key: str = "features"
    layout: SpectrogramLayout | None = None
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.max_time_width, name="max_time_width")
        _validate_nonneg_int(self.max_freq_width, name="max_freq_width")
        if self.fill_value not in _VALID_FILL_VALUES:
            raise ValueError(f"Unsupported fill_value: {self.fill_value!r}")
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(batch)
        return _apply_per_sample_masked(
            batch,
            self.feature_key,
            key,
            type(self).__name__,
            lambda x, k: time_frequency_erasing(
                x,
                key=k,
                max_time_width=self.max_time_width,
                max_freq_width=self.max_freq_width,
                fill_value=self.fill_value,
                prob=self.prob,
                layout=self.layout,
            ),
        )


@dataclass(frozen=True)
class RandomEQOp:
    """Per-sample pure-JAX random frequency-band equalization ``DeviceOp``."""

    num_bands: int = 1
    min_db: float = -6.0
    max_db: float = 6.0
    min_band_width: int = 1
    max_band_width: int | None = None
    prob: float = 1.0
    feature_key: str = "features"
    layout: SpectrogramLayout | None = None
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        if isinstance(self.num_bands, bool) or self.num_bands < 0:
            raise ValueError("num_bands must be non-negative")
        if isinstance(self.min_band_width, bool) or self.min_band_width <= 0:
            raise ValueError("min_band_width must be positive")
        if self.min_db > self.max_db:
            raise ValueError("min_db must be <= max_db")
        _validate_nonneg_int(self.max_band_width, name="max_band_width")
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(batch)
        return _apply_per_sample_masked(
            batch,
            self.feature_key,
            key,
            type(self).__name__,
            lambda x, k: random_eq(
                x,
                key=k,
                num_bands=self.num_bands,
                min_db=self.min_db,
                max_db=self.max_db,
                min_band_width=self.min_band_width,
                max_band_width=self.max_band_width,
                prob=self.prob,
                layout=self.layout,
            ),
        )


__all__ = [
    "BatchSpectrogramLayout",
    "FillValue",
    "FrequencyMaskOp",
    "MelBinShiftOp",
    "RandomEQOp",
    "SpecAugment",
    "SpecAugmentOp",
    "SpectrogramLayout",
    "SpectrogramTimeRollOp",
    "TimeFrequencyErasingOp",
    "TimeMaskOp",
    "frequency_mask",
    "mel_bin_shift",
    "random_eq",
    "spec_augment",
    "spectrogram_time_roll",
    "time_frequency_erasing",
    "time_mask",
]
