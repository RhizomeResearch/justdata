"""Pure-JAX static-shape structured and unstructured Patchout functions and DeviceOp."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from justdata.acoustic.device.augment.spectrogram import (
    SpectrogramLayout,
    _as_tfc,
    _resolve_sample_keys,
    _restore_from_tfc,
)
from justdata.core.protocols import OpScope
from justdata.jax.prng import require_key


def _validate_count(name: str, value: int | None) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}.")
    return value


def _drop_axis(
    x: jax.Array,
    *,
    axis: int,
    count: int,
    key: jax.Array,
    active: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Deterministically drop ``min(count, size)`` indices along ``axis`` with static shape."""
    size = x.shape[axis]
    clamped = min(max(int(count), 0), size)
    if clamped == 0:
        return x, jnp.zeros((0,), dtype=jnp.int32)

    keep_count = size - clamped
    perm = jnp.argsort(jax.random.uniform(key, (size,), dtype=jnp.float32)).astype(
        jnp.int32
    )
    dropped = jnp.sort(perm[:clamped])
    kept = jnp.sort(perm[clamped:])

    if active is not None:
        is_valid = jnp.asarray(active, dtype=jnp.bool_)
        kept = jnp.where(is_valid, kept, jnp.arange(keep_count, dtype=jnp.int32))
        dropped = jnp.where(
            is_valid, dropped, jnp.full((clamped,), -1, dtype=jnp.int32)
        )

    return jnp.take(x, kept, axis=axis), dropped


def _structured_patchout_frequency_with_indices(
    x: jax.Array,
    n_freq_patches: int,
    key: jax.Array,
    *,
    layout: SpectrogramLayout | None = None,
    active: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    grid, resolved_layout = _as_tfc(x, layout)
    dropped_grid, dropped = _drop_axis(
        grid,
        axis=1,
        count=n_freq_patches,
        key=require_key(key, "structured_patchout_frequency"),
        active=active,
    )
    return _restore_from_tfc(dropped_grid, resolved_layout), dropped


def _structured_patchout_time_with_indices(
    x: jax.Array,
    n_time_patches: int,
    key: jax.Array,
    *,
    layout: SpectrogramLayout | None = None,
    active: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    grid, resolved_layout = _as_tfc(x, layout)
    dropped_grid, dropped = _drop_axis(
        grid,
        axis=0,
        count=n_time_patches,
        key=require_key(key, "structured_patchout_time"),
        active=active,
    )
    return _restore_from_tfc(dropped_grid, resolved_layout), dropped


def _unstructured_patchout_with_indices(
    x: jax.Array,
    n_patches: int,
    key: jax.Array,
    *,
    layout: SpectrogramLayout | None = None,
    active: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    arr = jnp.asarray(x)
    grid, _ = _as_tfc(arr, layout)
    time, freq, channels = grid.shape
    flat = grid.reshape((time * freq, channels))
    dropped_flat, dropped = _drop_axis(
        flat,
        axis=0,
        count=n_patches,
        key=require_key(key, "unstructured_patchout"),
        active=active,
    )
    if arr.ndim == 2:
        return jnp.squeeze(dropped_flat, axis=-1), dropped
    return dropped_flat, dropped


def structured_patchout_frequency(
    x: jax.Array,
    n_freq_patches: int,
    key: jax.Array,
    *,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Drop ``n_freq_patches`` random frequency rows/columns from an unbatched spectrogram."""
    count = _validate_count("n_freq_patches", n_freq_patches)
    result, _ = _structured_patchout_frequency_with_indices(
        x, count, key, layout=layout
    )
    return result


def structured_patchout_time(
    x: jax.Array,
    n_time_patches: int,
    key: jax.Array,
    *,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Drop ``n_time_patches`` random time slices from an unbatched spectrogram."""
    count = _validate_count("n_time_patches", n_time_patches)
    result, _ = _structured_patchout_time_with_indices(x, count, key, layout=layout)
    return result


def unstructured_patchout(
    x: jax.Array,
    n_patches: int,
    key: jax.Array,
    *,
    layout: SpectrogramLayout | None = None,
) -> jax.Array:
    """Flatten time-frequency patches and drop ``n_patches`` random tokens."""
    count = _validate_count("n_patches", n_patches)
    if count == 0:
        return jnp.asarray(x)
    result, _ = _unstructured_patchout_with_indices(x, count, key, layout=layout)
    return result


def _patchout_single(
    x: jax.Array,
    *,
    key: jax.Array,
    n_freq_patches: int,
    n_time_patches: int,
    n_patches: int,
    layout: SpectrogramLayout | None,
    active: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    freq_key, time_key, unstruct_key = jax.random.split(
        require_key(key, "passt_patchout"), 3
    )
    result, dropped_freq = _structured_patchout_frequency_with_indices(
        x,
        n_freq_patches,
        freq_key,
        layout=layout,
        active=active,
    )
    result, dropped_time = _structured_patchout_time_with_indices(
        result,
        n_time_patches,
        time_key,
        layout=layout,
        active=active,
    )
    dropped_unstructured = jnp.zeros((0,), dtype=jnp.int32)
    if n_patches > 0:
        result, dropped_unstructured = _unstructured_patchout_with_indices(
            result,
            n_patches,
            unstruct_key,
            layout=layout,
            active=active,
        )
    return result, {
        "structured_frequency": dropped_freq,
        "structured_time": dropped_time,
        "unstructured": dropped_unstructured,
    }


def passt_patchout(
    x: jax.Array,
    *,
    key: jax.Array,
    n_freq_patches: int | None = None,
    n_time_patches: int | None = None,
    n_patches: int | None = None,
    structured_frequency: int | None = None,
    structured_time: int | None = None,
    unstructured: int | None = None,
    layout: SpectrogramLayout | None = None,
    debug: bool = False,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Apply PaSST structured (frequency, time) and optional unstructured Patchout."""
    freq_count = _validate_count(
        "structured_frequency",
        n_freq_patches if n_freq_patches is not None else structured_frequency,
    )
    time_count = _validate_count(
        "structured_time",
        n_time_patches if n_time_patches is not None else structured_time,
    )
    unstruct_count = _validate_count(
        "unstructured",
        n_patches if n_patches is not None else unstructured,
    )
    patched, dropped = _patchout_single(
        x,
        key=key,
        n_freq_patches=freq_count,
        n_time_patches=time_count,
        n_patches=unstruct_count,
        layout=layout,
    )
    if debug:
        return patched, dropped
    return patched


@dataclass(frozen=True)
class Patchout:
    """Per-sample pure-JAX PaSST Patchout ``DeviceOp`` (static-shape JIT/vmap safe)."""

    structured_frequency: int = 0
    structured_time: int = 0
    unstructured: int = 0
    feature_key: str = "features"
    layout: SpectrogramLayout | None = None
    debug: bool = False
    cutpoint: str | None = None

    scope: OpScope = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "structured_frequency",
            _validate_count("structured_frequency", self.structured_frequency),
        )
        object.__setattr__(
            self,
            "structured_time",
            _validate_count("structured_time", self.structured_time),
        )
        object.__setattr__(
            self,
            "unstructured",
            _validate_count("unstructured", self.unstructured),
        )
        if not isinstance(self.debug, bool):
            raise TypeError("debug must be a bool")

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.feature_key not in batch:
            return dict(batch)

        arr = jnp.asarray(batch[self.feature_key])
        sample_keys = _resolve_sample_keys(key, arr.shape[0], type(self).__name__)
        mask = (
            jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
            if "padding_mask" in batch
            else jnp.ones((arr.shape[0],), dtype=jnp.bool_)
        )

        patched, dropped = jax.vmap(
            lambda x, k, valid: _patchout_single(
                x,
                key=k,
                n_freq_patches=self.structured_frequency,
                n_time_patches=self.structured_time,
                n_patches=self.unstructured,
                layout=self.layout,
                active=valid,
            )
        )(arr, sample_keys, mask)

        out = dict(batch)
        out[self.feature_key] = patched
        if self.debug:
            existing_meta = batch.get("metadata")
            meta = dict(existing_meta) if isinstance(existing_meta, Mapping) else {}
            meta["patchout"] = dropped
            out["metadata"] = meta
        return out


PatchoutOp = Patchout


__all__ = [
    "Patchout",
    "PatchoutOp",
    "passt_patchout",
    "structured_patchout_frequency",
    "structured_patchout_time",
    "unstructured_patchout",
]
