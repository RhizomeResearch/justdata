"""Pure-JAX DINOv2 / iBOT rectangular block masking with shard-local stratification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, get_args

import jax
import jax.numpy as jnp

from xylax.core.protocols import MixingScope, OpScope
from xylax.jax.prng import fold_batch_key, require_key, resolve_sample_keys
from xylax.vision.device.photometric import _validate_probability

_MAX_CONSECUTIVE_FAILURES: int = 10
_MIN_PROPOSALS: int = 64
_MAX_PROPOSALS: int = 512


def _validate_positive_int(value: Any, *, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"`{name}` must be an int >= {minimum}, got {value!r}.")
    return int(value)


def _validate_grid_size(grid_size: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(grid_size, int) and not isinstance(grid_size, bool):
        side = _validate_positive_int(grid_size, name="grid_size", minimum=2)
        return (side, side)
    if (
        isinstance(grid_size, (str, bytes))
        or not isinstance(grid_size, Sequence)
        or len(grid_size) != 2
    ):
        raise ValueError(
            f"`grid_size` must be an int >= 2 or a (H, W) pair of ints >= 2, got {grid_size!r}."
        )
    h = _validate_positive_int(grid_size[0], name="grid_size[0]", minimum=2)
    w = _validate_positive_int(grid_size[1], name="grid_size[1]", minimum=2)
    return (h, w)


def _validate_ratio_range(values: Sequence[float]) -> tuple[float, float]:
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or len(values) != 2
    ):
        raise ValueError(
            f"`mask_ratio_min_max` must be a 2-tuple of floats in [0, 1], got {values!r}."
        )
    lo = _validate_probability(values[0], name="mask_ratio_min_max[0]")
    hi = _validate_probability(values[1], name="mask_ratio_min_max[1]")
    if lo > hi:
        raise ValueError(
            f"`mask_ratio_min_max` must be ordered (lo <= hi), got ({lo!r}, {hi!r})."
        )
    return (lo, hi)


def _validate_aspect_bounds(
    min_aspect: float, max_aspect: float | None
) -> tuple[float, float]:
    if (
        isinstance(min_aspect, bool)
        or not isinstance(min_aspect, (int, float))
        or not math.isfinite(min_aspect)
        or float(min_aspect) <= 0.0
    ):
        raise ValueError(
            f"`min_aspect` must be a finite number > 0, got {min_aspect!r}."
        )
    lo = float(min_aspect)
    if max_aspect is None:
        if lo > 1.0:
            raise ValueError(
                "`min_aspect` must be <= 1.0 when `max_aspect` is None "
                f"(implied max_aspect = 1 / min_aspect), got {lo!r}."
            )
        hi = 1.0 / lo
    else:
        if (
            isinstance(max_aspect, bool)
            or not isinstance(max_aspect, (int, float))
            or not math.isfinite(max_aspect)
            or float(max_aspect) < lo
        ):
            raise ValueError(
                f"`max_aspect` must be a finite number >= min_aspect ({lo!r}), "
                f"got {max_aspect!r}."
            )
        hi = float(max_aspect)
    return (lo, hi)


def _validate_block_params(
    grid_h: int,
    grid_w: int,
    *,
    min_num_patches: int,
    max_num_patches: int | None,
    min_aspect: float,
    max_aspect: float | None,
) -> tuple[int, int | None, float, float]:
    min_p = _validate_positive_int(min_num_patches, name="min_num_patches", minimum=1)
    max_block_area = (grid_h - 1) * (grid_w - 1)
    if min_p > max_block_area:
        raise ValueError(
            f"`min_num_patches` ({min_p}) exceeds largest strict sub-block "
            f"({grid_h - 1}x{grid_w - 1} = {max_block_area}) on a {grid_h}x{grid_w} grid."
        )
    total_patches = grid_h * grid_w
    max_p: int | None = None
    if max_num_patches is not None:
        max_p = _validate_positive_int(
            max_num_patches, name="max_num_patches", minimum=min_p
        )
        if max_p > total_patches:
            raise ValueError(
                f"`max_num_patches` ({max_p}) exceeds total patches ({total_patches}) "
                f"on a {grid_h}x{grid_w} grid."
            )
    lo_asp, hi_asp = _validate_aspect_bounds(min_aspect, max_aspect)
    return min_p, max_p, lo_asp, hi_asp


def _resolve_max_proposals(
    max_target: int,
    eff_max_num_patches: int,
    max_proposals: int | None,
) -> int:
    if max_proposals is not None:
        return _validate_positive_int(max_proposals, name="max_proposals", minimum=1)
    min_blocks = math.ceil(max(max_target, 0) / max(eff_max_num_patches, 1))
    return max(_MIN_PROPOSALS, min(_MAX_PROPOSALS, 4 * min_blocks + 32))


def compute_ibot_mask_weights(masks: jax.Array) -> jax.Array:
    """Compute per-patch inverse-count iBOT weights ``1 / max(1, count)`` on masked patches.

    Every crop with at least one masked patch sums to ``1.0`` across its trailing
    ``(H_p, W_p)`` axes; unmasked patches and all-False crops receive ``0.0``.
    """
    arr = jnp.asarray(masks, dtype=jnp.bool_)
    if arr.ndim < 2:
        raise ValueError(
            f"`masks` must have rank >= 2 ([..., H_p, W_p]), got shape {arr.shape}."
        )
    counts = jnp.sum(arr, axis=(-2, -1), keepdims=True, dtype=jnp.float32)
    inv_count = jnp.float32(1.0) / jnp.maximum(counts, jnp.float32(1.0))
    return jnp.where(arr, inv_count, jnp.float32(0.0))


def _sample_single_block_mask(
    key: jax.Array,
    target_patches: jax.Array,
    *,
    grid_h: int,
    grid_w: int,
    min_num_patches: int,
    eff_max_num_patches: int,
    log_min_aspect: float,
    log_aspect_span: float,
    max_proposals: int,
    ys: jax.Array,
    xs: jax.Array,
) -> jax.Array:
    """Fixed-iteration ``lax.scan`` BEiT/iBOT block mask kernel (zero ``while_loop``)."""
    target = jnp.asarray(target_patches, dtype=jnp.int32)
    min_p_f = jnp.float32(min_num_patches)
    max_p_i = jnp.int32(eff_max_num_patches)
    log_lo = jnp.float32(log_min_aspect)
    log_span = jnp.float32(log_aspect_span)
    grid_h_i = jnp.int32(grid_h)
    grid_w_i = jnp.int32(grid_w)
    max_h_i = jnp.int32(grid_h - 1)
    max_w_i = jnp.int32(grid_w - 1)
    max_fails = jnp.int32(_MAX_CONSECUTIVE_FAILURES)

    # Draw all proposal uniforms up front in a single vectorized Threefry call.
    uniforms = jax.random.uniform(key, (max_proposals, 4), dtype=jnp.float32)

    def _step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        u: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        mask, mask_count, consec_fails = carry
        max_mask_patches = jnp.minimum(target - mask_count, max_p_i)
        rem_f = jnp.maximum(max_mask_patches, jnp.int32(1)).astype(jnp.float32)
        area_lo = jnp.minimum(min_p_f, rem_f)
        area_hi = jnp.maximum(min_p_f, rem_f)
        target_area = area_lo + u[0] * (area_hi - area_lo)
        aspect_ratio = jnp.exp(log_lo + u[1] * log_span)

        h = jnp.rint(jnp.sqrt(target_area * aspect_ratio)).astype(jnp.int32)
        w = jnp.rint(jnp.sqrt(target_area / aspect_ratio)).astype(jnp.int32)
        dims_ok = (
            (h > jnp.int32(0)) & (h < grid_h_i) & (w > jnp.int32(0)) & (w < grid_w_i)
        )

        safe_h = jnp.clip(h, jnp.int32(1), max_h_i)
        safe_w = jnp.clip(w, jnp.int32(1), max_w_i)
        max_top = grid_h_i - safe_h
        max_left = grid_w_i - safe_w
        top = jnp.minimum(
            jnp.floor(u[2] * (max_top + jnp.int32(1)).astype(jnp.float32)).astype(
                jnp.int32
            ),
            max_top,
        )
        left = jnp.minimum(
            jnp.floor(u[3] * (max_left + jnp.int32(1)).astype(jnp.float32)).astype(
                jnp.int32
            ),
            max_left,
        )

        block = (ys >= top) & (ys < top + safe_h) & (xs >= left) & (xs < left + safe_w)
        delta = jnp.sum(block & (~mask), dtype=jnp.int32)

        active = (mask_count < target) & (consec_fails < max_fails)
        accept = active & dims_ok & (delta > jnp.int32(0)) & (delta <= max_mask_patches)

        next_mask = jnp.where(accept, mask | block, mask)
        next_count = jnp.where(accept, mask_count + delta, mask_count)
        next_fails = jnp.where(
            active,
            jnp.where(accept, jnp.int32(0), consec_fails + jnp.int32(1)),
            consec_fails,
        )
        return (next_mask, next_count, next_fails), None

    init_carry = (
        jnp.zeros((grid_h, grid_w), dtype=jnp.bool_),
        jnp.int32(0),
        jnp.int32(0),
    )
    (final_mask, _, _), _ = jax.lax.scan(_step, init_carry, uniforms)
    return final_mask


def sample_ibot_block_mask(
    key: jax.Array,
    grid_size: int | Sequence[int],
    target_patches: int | jax.Array,
    *,
    min_num_patches: int = 4,
    max_num_patches: int | None = None,
    min_aspect: float = 0.3,
    max_aspect: float | None = None,
    max_proposals: int | None = None,
) -> jax.Array:
    """Sample a single 2D ``bool[grid_h, grid_w]`` BEiT/iBOT block mask in pure JAX.

    Faithfully mirrors ``dinov2/data/masking.py:MaskingGenerator`` without
    ``lax.while_loop``, halting once ``target_patches`` are covered or after 10
    consecutive failed block proposals.
    """
    key = require_key(key, "sample_ibot_block_mask")
    grid_h, grid_w = _validate_grid_size(grid_size)
    min_p, max_p, lo_asp, hi_asp = _validate_block_params(
        grid_h,
        grid_w,
        min_num_patches=min_num_patches,
        max_num_patches=max_num_patches,
        min_aspect=min_aspect,
        max_aspect=max_aspect,
    )
    total_patches = grid_h * grid_w
    eff_max_p = total_patches if max_p is None else max_p
    proposals = _resolve_max_proposals(total_patches, eff_max_p, max_proposals)
    ys = jnp.arange(grid_h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(grid_w, dtype=jnp.int32)[None, :]
    return _sample_single_block_mask(
        key,
        jnp.asarray(target_patches, dtype=jnp.int32),
        grid_h=grid_h,
        grid_w=grid_w,
        min_num_patches=min_p,
        eff_max_num_patches=eff_max_p,
        log_min_aspect=math.log(lo_asp),
        log_aspect_span=math.log(hi_asp) - math.log(lo_asp),
        max_proposals=proposals,
        ys=ys,
        xs=xs,
    )


def _sample_shard_masks(
    shard_key: jax.Array,
    *,
    batch_size: int,
    n_global_crops: int,
    grid_h: int,
    grid_w: int,
    mask_probability: float,
    mask_ratio_min_max: tuple[float, float],
    min_num_patches: int,
    eff_max_num_patches: int,
    log_min_aspect: float,
    log_aspect_span: float,
    max_proposals: int,
    padding_mask: jax.Array | None,
) -> jax.Array:
    """Stratified per-shard iBOT mask generation matching ``dinov2/data/collate.py``."""
    num_crops = batch_size * n_global_crops
    total_patches = grid_h * grid_w
    if mask_probability <= 0.0 or mask_ratio_min_max[1] <= 0.0:
        return jnp.zeros((batch_size, n_global_crops, grid_h, grid_w), dtype=jnp.bool_)

    k_round, k_ratio, k_shuf, k_blocks = jax.random.split(shard_key, 4)

    if padding_mask is None:
        valid_crops = jnp.ones((num_crops,), dtype=jnp.bool_)
    else:
        row_valid = jnp.asarray(padding_mask, dtype=jnp.bool_)
        valid_crops = jnp.repeat(row_valid, n_global_crops)

    valid_count = jnp.sum(valid_crops, dtype=jnp.int32)
    expected_masked = valid_count.astype(jnp.float32) * jnp.float32(mask_probability)
    floored = jnp.floor(expected_masked).astype(jnp.int32)
    # Match int(valid_count * p) when >= 1, while letting 1-crop shards still sample with p.
    bernoulli_one = (
        jax.random.uniform(k_round, (), dtype=jnp.float32) < expected_masked
    ).astype(jnp.int32)
    n_masked = jnp.where(
        (floored == jnp.int32(0)) & (expected_masked > jnp.float32(0.0)),
        bernoulli_one,
        floored,
    )

    min_r, max_r = mask_ratio_min_max
    denom = jnp.maximum(n_masked, jnp.int32(1)).astype(jnp.float32)
    ranks_grid = jnp.arange(num_crops, dtype=jnp.float32)
    span = jnp.float32(max_r - min_r)
    bin_lo = jnp.float32(min_r) + span * (ranks_grid / denom)
    bin_hi = jnp.float32(min_r) + span * ((ranks_grid + jnp.float32(1.0)) / denom)
    u_ratio = jax.random.uniform(k_ratio, (num_crops,), dtype=jnp.float32)
    ratios = bin_lo + u_ratio * (bin_hi - bin_lo)
    targets_by_rank = jnp.where(
        jnp.arange(num_crops, dtype=jnp.int32) < n_masked,
        jnp.floor(jnp.float32(total_patches) * ratios).astype(jnp.int32),
        jnp.int32(0),
    )

    # Permute ranks across valid crops only; padded crops sort to the tail (target=0).
    u_shuf = jax.random.uniform(k_shuf, (num_crops,), dtype=jnp.float32)
    sort_keys = jnp.where(valid_crops, u_shuf, jnp.float32(2.0))
    order = jnp.argsort(sort_keys)
    crop_ranks = jnp.argsort(order)
    crop_targets = targets_by_rank[crop_ranks]

    ys = jnp.arange(grid_h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(grid_w, dtype=jnp.int32)[None, :]
    crop_keys = jax.random.split(k_blocks, num_crops)
    masks_flat = jax.vmap(
        lambda k, t: _sample_single_block_mask(
            k,
            t,
            grid_h=grid_h,
            grid_w=grid_w,
            min_num_patches=min_num_patches,
            eff_max_num_patches=eff_max_num_patches,
            log_min_aspect=log_min_aspect,
            log_aspect_span=log_aspect_span,
            max_proposals=max_proposals,
            ys=ys,
            xs=xs,
        )
    )(crop_keys, crop_targets)
    return masks_flat.reshape((batch_size, n_global_crops, grid_h, grid_w))


def sample_ibot_block_masks_batch(
    key: jax.Array,
    batch_size: int,
    n_global_crops: int,
    grid_size: int | Sequence[int],
    *,
    mask_probability: float = 0.5,
    mask_ratio_min_max: tuple[float, float] = (0.1, 0.5),
    min_num_patches: int = 4,
    max_num_patches: int | None = None,
    min_aspect: float = 0.3,
    max_aspect: float | None = None,
    padding_mask: jax.Array | None = None,
    max_proposals: int | None = None,
) -> jax.Array:
    """Sample stratified ``bool[B, n_global_crops, H_p, W_p]`` iBOT block masks in pure JAX."""
    key = require_key(key, "sample_ibot_block_masks_batch")
    b = _validate_positive_int(batch_size, name="batch_size", minimum=1)
    n_g = _validate_positive_int(n_global_crops, name="n_global_crops", minimum=1)
    grid_h, grid_w = _validate_grid_size(grid_size)
    prob = _validate_probability(mask_probability, name="mask_probability")
    ratio_range = _validate_ratio_range(mask_ratio_min_max)
    min_p, max_p, lo_asp, hi_asp = _validate_block_params(
        grid_h,
        grid_w,
        min_num_patches=min_num_patches,
        max_num_patches=max_num_patches,
        min_aspect=min_aspect,
        max_aspect=max_aspect,
    )
    if padding_mask is not None:
        pm = jnp.asarray(padding_mask, dtype=jnp.bool_)
        if pm.ndim != 1 or pm.shape[0] != b:
            raise ValueError(f"`padding_mask` must have shape ({b},), got {pm.shape}.")
    else:
        pm = None

    total_patches = grid_h * grid_w
    eff_max_p = (
        max(min_p, int(ratio_range[1] * total_patches)) if max_p is None else max_p
    )
    max_target = int(math.floor(ratio_range[1] * total_patches))
    proposals = _resolve_max_proposals(max_target, eff_max_p, max_proposals)
    return _sample_shard_masks(
        key,
        batch_size=b,
        n_global_crops=n_g,
        grid_h=grid_h,
        grid_w=grid_w,
        mask_probability=prob,
        mask_ratio_min_max=ratio_range,
        min_num_patches=min_p,
        eff_max_num_patches=eff_max_p,
        log_min_aspect=math.log(lo_asp),
        log_aspect_span=math.log(hi_asp) - math.log(lo_asp),
        max_proposals=proposals,
        padding_mask=pm,
    )


@dataclass(frozen=True)
class IBOTBlockMaskOp:
    """Zero-collective stratified DINOv2 / iBOT rectangular block masking ``DeviceOp``.

    Emits static-shape ``ibot_masks: bool[B, n_global, H_p, W_p]`` and (when
    ``weights_key`` is set) ``ibot_mask_weights: float32[B, n_global, H_p, W_p]``
    on ``global_crops``. Under ``mixing_scope == "per_device"``, stratifies and
    shuffles mask ratios independently inside each of the ``data_shards`` shards
    via ``jax.vmap`` with zero cross-device collectives; padded rows
    (``padding_mask == False``) always receive all-False masks and zero weights.
    """

    grid_size: tuple[int, int] = (16, 16)
    mask_probability: float = 0.5
    mask_ratio_min_max: tuple[float, float] = (0.1, 0.5)
    min_num_patches: int = 4
    max_num_patches: int | None = None
    min_aspect: float = 0.3
    max_aspect: float | None = None
    mixing_scope: MixingScope = "per_device"
    data_shards: int = 1
    global_key: str = "global_crops"
    masks_key: str = "ibot_masks"
    weights_key: str | None = "ibot_mask_weights"
    independent_crops: bool = False
    cutpoint: str | None = None

    scope: OpScope = "per_batch"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        if self.independent_crops:
            object.__setattr__(self, "scope", "per_sample")
        grid_h, grid_w = _validate_grid_size(self.grid_size)
        object.__setattr__(self, "grid_size", (grid_h, grid_w))
        object.__setattr__(
            self,
            "mask_probability",
            _validate_probability(self.mask_probability, name="mask_probability"),
        )
        object.__setattr__(
            self, "mask_ratio_min_max", _validate_ratio_range(self.mask_ratio_min_max)
        )
        min_p, max_p, lo_asp, hi_asp = _validate_block_params(
            grid_h,
            grid_w,
            min_num_patches=self.min_num_patches,
            max_num_patches=self.max_num_patches,
            min_aspect=self.min_aspect,
            max_aspect=self.max_aspect,
        )
        object.__setattr__(self, "min_num_patches", min_p)
        object.__setattr__(self, "max_num_patches", max_p)
        object.__setattr__(self, "min_aspect", lo_asp)
        if self.max_aspect is not None:
            object.__setattr__(self, "max_aspect", hi_asp)
        if self.mixing_scope not in get_args(MixingScope):
            raise ValueError(
                f"Unsupported `mixing_scope`: {self.mixing_scope!r}. "
                "Expected 'per_device' or 'global'."
            )
        object.__setattr__(
            self,
            "data_shards",
            _validate_positive_int(self.data_shards, name="data_shards", minimum=1),
        )
        for field_name, val in (
            ("global_key", self.global_key),
            ("masks_key", self.masks_key),
        ):
            if not isinstance(val, str) or not val:
                raise ValueError(f"`{field_name}` must be a non-empty string.")
        if self.weights_key is not None and (
            not isinstance(self.weights_key, str) or not self.weights_key
        ):
            raise ValueError("`weights_key` must be a non-empty string or None.")

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.global_key not in batch:
            return dict(batch)

        base_key = require_key(key, type(self).__name__)
        crops = jnp.asarray(batch[self.global_key])
        if crops.ndim != 5:
            raise ValueError(
                f"`{self.global_key}` must have shape [B, n_global, ...], got {crops.shape}."
            )
        b_global = int(crops.shape[0])
        n_global = int(crops.shape[1])

        raw_padding = batch.get("padding_mask")
        if raw_padding is not None:
            padding_mask = jnp.asarray(raw_padding, dtype=jnp.bool_)
            if padding_mask.ndim != 1 or int(padding_mask.shape[0]) != b_global:
                raise ValueError(
                    f"`padding_mask` must have shape ({b_global},), "
                    f"got {padding_mask.shape}."
                )
        else:
            padding_mask = None

        grid_h, grid_w = self.grid_size
        total_patches = grid_h * grid_w
        eff_max_p = (
            max(self.min_num_patches, int(self.mask_ratio_min_max[1] * total_patches))
            if self.max_num_patches is None
            else self.max_num_patches
        )
        max_target = int(math.floor(self.mask_ratio_min_max[1] * total_patches))
        proposals = _resolve_max_proposals(max_target, eff_max_p, None)
        hi_asp = 1.0 / self.min_aspect if self.max_aspect is None else self.max_aspect
        log_lo = math.log(self.min_aspect)
        log_span = math.log(hi_asp) - log_lo

        epoch = batch.get("epoch", 0)
        view = batch.get("view", 0)
        batch_index = batch.get("batch_index", 0)

        def _run_shard(
            shard_key: jax.Array,
            local_batch_size: int,
            local_padding: jax.Array | None,
        ) -> jax.Array:
            return _sample_shard_masks(
                shard_key,
                batch_size=local_batch_size,
                n_global_crops=n_global,
                grid_h=grid_h,
                grid_w=grid_w,
                mask_probability=self.mask_probability,
                mask_ratio_min_max=self.mask_ratio_min_max,
                min_num_patches=self.min_num_patches,
                eff_max_num_patches=eff_max_p,
                log_min_aspect=log_lo,
                log_aspect_span=log_span,
                max_proposals=proposals,
                padding_mask=local_padding,
            )

        if self.independent_crops:
            sample_keys = resolve_sample_keys(base_key, b_global, type(self).__name__)
            lo, hi = self.mask_ratio_min_max

            def sample_crop(k: jax.Array) -> jax.Array:
                gate_key, ratio_key, block_key = jax.random.split(k, 3)
                ratio = jax.random.uniform(ratio_key, (), minval=lo, maxval=hi)
                count = jnp.where(
                    jax.random.bernoulli(gate_key, self.mask_probability),
                    ratio * total_patches,
                    0,
                )
                return sample_ibot_block_mask(
                    block_key,
                    self.grid_size,
                    count.astype(jnp.int32),
                    min_num_patches=self.min_num_patches,
                    max_num_patches=eff_max_p,
                    min_aspect=self.min_aspect,
                    max_aspect=hi_asp,
                    max_proposals=proposals,
                )

            masks = jax.vmap(
                lambda k: jax.vmap(sample_crop)(jax.random.split(k, n_global))
            )(sample_keys)
            if padding_mask is not None:
                masks &= padding_mask[:, None, None, None]
        elif self.mixing_scope == "global":
            shard_key = fold_batch_key(
                base_key, epoch, view, batch_index, shard_id=0, op_index=0
            )
            masks = _run_shard(shard_key, b_global, padding_mask)
        else:
            if b_global % self.data_shards != 0:
                raise ValueError(
                    f"Global batch size {b_global} must be divisible by "
                    f"`data_shards` ({self.data_shards})."
                )
            b_local = b_global // self.data_shards
            shard_ids = jnp.arange(self.data_shards, dtype=jnp.int32)
            split_padding = (
                None
                if padding_mask is None
                else padding_mask.reshape((self.data_shards, b_local))
            )

            def _per_shard(
                shard_id: jax.Array, local_padding: jax.Array | None
            ) -> jax.Array:
                shard_key = fold_batch_key(
                    base_key, epoch, view, batch_index, shard_id, op_index=0
                )
                return _run_shard(shard_key, b_local, local_padding)

            in_axes = (0, None) if split_padding is None else (0, 0)
            sharded = jax.vmap(_per_shard, in_axes=in_axes)(shard_ids, split_padding)
            masks = sharded.reshape((b_global, n_global, grid_h, grid_w))

        out = dict(batch)
        out[self.masks_key] = masks
        if self.weights_key is not None:
            out[self.weights_key] = compute_ibot_mask_weights(masks)
        return out


__all__ = [
    "IBOTBlockMaskOp",
    "compute_ibot_mask_weights",
    "sample_ibot_block_mask",
    "sample_ibot_block_masks_batch",
]
