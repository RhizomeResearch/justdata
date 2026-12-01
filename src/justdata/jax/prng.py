"""Coordinate-addressed deterministic JAX PRNG key folding."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeAlias

import jax
import jax.numpy as jnp
import numpy as np

IntLike: TypeAlias = int | np.integer | np.ndarray | jax.Array

# Disjoint domain tags prevent any collision between per-sample and per-batch streams.
_SAMPLE_KEY_DOMAIN: int = 0x53414D50  # "SAMP"
_BATCH_KEY_DOMAIN: int = 0x42415443  # "BATC"
_U32_MASK: int = 0xFFFFFFFF
_U64_MASK: int = 0xFFFFFFFFFFFFFFFF


def require_key(
    key: jax.Array | None,
    op_names: str | Iterable[str],
) -> jax.Array:
    """Validate that a JAX PRNG key is provided for active stochastic device ops."""
    if key is not None:
        return key

    if isinstance(op_names, str):
        names = [op_names] if op_names else []
    else:
        names = [str(name) for name in op_names if str(name)]

    op_desc = ", ".join(names) if names else "stochastic device op(s)"
    raise ValueError(
        f"A JAX PRNG key is required for active stochastic op(s): {op_desc}. "
        "Pass `key=bundle.run_key` or an explicit `jax.random.key(...)`."
    )


def _split_int64_words(
    value: IntLike,
    *,
    name: str,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Encode an integer or integer array into collision-free `(is_neg, hi, lo)` uint32 words.

    Using explicit `(is_neg, hi, lo)` words ensures:
    - Negative sentinels (e.g. `-1`) never collide with any non-negative `int32`/`int64`/`uint32`/`uint64`.
    - `int32`, `int64`, and Python `int` representations of the same value fold identically
      regardless of `jax_enable_x64`.
    - Only unsigned `uint32` scalars are passed to `jax.random.fold_in`.
    """
    if isinstance(value, bool):
        raise TypeError(f"`{name}` must be an integer, got bool.")

    if isinstance(value, (int, np.integer)):
        py_val = int(value)
        is_neg = jnp.uint32(1 if py_val < 0 else 0)
        u64 = py_val & _U64_MASK
        hi = jnp.uint32((u64 >> 32) & _U32_MASK)
        lo = jnp.uint32(u64 & _U32_MASK)
        return is_neg, hi, lo

    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.integer):
            raise TypeError(
                f"`{name}` must have an integer dtype, got {value.dtype!r}."
            )
        if value.dtype.itemsize == 8:
            if np.issubdtype(value.dtype, np.signedinteger):
                is_neg_np = (value < 0).astype(np.uint32)
                u64_np = value.astype(np.uint64)
            else:
                is_neg_np = np.zeros(value.shape, dtype=np.uint32)
                u64_np = value
            hi_np = (u64_np >> np.uint64(32)).astype(np.uint32)
            lo_np = (u64_np & np.uint64(_U32_MASK)).astype(np.uint32)
        elif np.issubdtype(value.dtype, np.signedinteger):
            i32_np = value.astype(np.int32)
            is_neg_np = (i32_np < 0).astype(np.uint32)
            hi_np = np.where(i32_np < 0, np.uint32(_U32_MASK), np.uint32(0))
            lo_np = i32_np.astype(np.uint32)
        else:
            is_neg_np = np.zeros(value.shape, dtype=np.uint32)
            hi_np = np.zeros(value.shape, dtype=np.uint32)
            lo_np = value.astype(np.uint32)
        return jnp.asarray(is_neg_np), jnp.asarray(hi_np), jnp.asarray(lo_np)

    arr = jnp.asarray(value)
    if jnp.issubdtype(arr.dtype, jnp.bool_) or not jnp.issubdtype(
        arr.dtype, jnp.integer
    ):
        raise TypeError(f"`{name}` must have an integer dtype, got {arr.dtype!r}.")

    if arr.dtype.itemsize == 8:
        if jnp.issubdtype(arr.dtype, jnp.signedinteger):
            is_neg = (arr < 0).astype(jnp.uint32)
            u64 = arr.astype(jnp.uint64)
        else:
            is_neg = jnp.zeros(arr.shape, dtype=jnp.uint32)
            u64 = arr
        hi = (u64 >> jnp.uint64(32)).astype(jnp.uint32)
        lo = (u64 & jnp.uint64(_U32_MASK)).astype(jnp.uint32)
        return is_neg, hi, lo

    if jnp.issubdtype(arr.dtype, jnp.signedinteger):
        i32 = arr.astype(jnp.int32)
        is_neg = (i32 < 0).astype(jnp.uint32)
        hi = jnp.where(i32 < 0, jnp.uint32(_U32_MASK), jnp.uint32(0))
        lo = i32.astype(jnp.uint32)
        return is_neg, hi, lo

    is_neg = jnp.zeros(arr.shape, dtype=jnp.uint32)
    hi = jnp.zeros(arr.shape, dtype=jnp.uint32)
    lo = arr.astype(jnp.uint32)
    return is_neg, hi, lo


def _fold_words(
    key: jax.Array,
    is_neg: jax.Array,
    hi: jax.Array,
    lo: jax.Array,
) -> jax.Array:
    folded = jax.random.fold_in(key, is_neg)
    folded = jax.random.fold_in(folded, hi)
    return jax.random.fold_in(folded, lo)


def _fold_scalar_coord(key: jax.Array, value: IntLike, *, name: str) -> jax.Array:
    is_neg, hi, lo = _split_int64_words(value, name=name)
    if lo.ndim != 0:
        raise ValueError(
            f"`{name}` must be a scalar integer (rank 0), got shape {lo.shape}."
        )
    return _fold_words(key, is_neg, hi, lo)


def fold_sample_keys(
    key: jax.Array,
    epoch: IntLike,
    view: IntLike,
    global_record_index: IntLike,
    repetition_index: IntLike | None = None,
    op_index: IntLike = 0,
) -> jax.Array:
    """Fold per-sample deterministic JAX PRNG keys from record coordinates.

    Produces a key per element of ``global_record_index`` (typically ``Key[B]``) that is
    bit-identical across any device or host count, independent across ``op_index``, and
    collision-free between negative sentinel indices (such as ``-1``) and valid ``>= 0``
    record indices.
    """
    key = require_key(key, "fold_sample_keys")

    base_key = jax.random.fold_in(key, jnp.uint32(_SAMPLE_KEY_DOMAIN))
    base_key = _fold_scalar_coord(base_key, epoch, name="epoch")
    base_key = _fold_scalar_coord(base_key, view, name="view")
    base_key = _fold_scalar_coord(base_key, op_index, name="op_index")

    rec_neg, rec_hi, rec_lo = _split_int64_words(
        global_record_index, name="global_record_index"
    )
    if repetition_index is None:
        zero = jnp.zeros(rec_lo.shape, dtype=jnp.uint32)
        rep_neg, rep_hi, rep_lo = zero, zero, zero
    else:
        rep_neg, rep_hi, rep_lo = _split_int64_words(
            repetition_index, name="repetition_index"
        )
        if rep_lo.shape != rec_lo.shape:
            raise ValueError(
                "`repetition_index` shape must match `global_record_index` shape: "
                f"got {rep_lo.shape} vs {rec_lo.shape}."
            )

    def _fold_one(
        rn: jax.Array,
        rh: jax.Array,
        rl: jax.Array,
        pn: jax.Array,
        ph: jax.Array,
        pl: jax.Array,
    ) -> jax.Array:
        k = _fold_words(base_key, rn, rh, rl)
        return _fold_words(k, pn, ph, pl)

    fn = _fold_one
    for _ in range(rec_lo.ndim):
        fn = jax.vmap(fn)
    return fn(rec_neg, rec_hi, rec_lo, rep_neg, rep_hi, rep_lo)


def fold_batch_key(
    key: jax.Array,
    epoch: IntLike,
    view: IntLike,
    batch_index: IntLike,
    shard_id: IntLike = 0,
    op_index: IntLike = 0,
) -> jax.Array:
    """Fold a deterministic batch/shard JAX PRNG key from batch coordinates."""
    key = require_key(key, "fold_batch_key")

    folded = jax.random.fold_in(key, jnp.uint32(_BATCH_KEY_DOMAIN))
    folded = _fold_scalar_coord(folded, epoch, name="epoch")
    folded = _fold_scalar_coord(folded, view, name="view")
    folded = _fold_scalar_coord(folded, batch_index, name="batch_index")
    folded = _fold_scalar_coord(folded, shard_id, name="shard_id")
    return _fold_scalar_coord(folded, op_index, name="op_index")


__all__ = [
    "IntLike",
    "fold_batch_key",
    "fold_sample_keys",
    "require_key",
]
