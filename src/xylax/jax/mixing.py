"""Mesh-agnostic padding-mask-aware batch mixing and label smoothing in pure JAX."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Self, get_args

import jax
import jax.numpy as jnp

from xylax.core.protocols import LabelMixMode, MixingScope, OpScope
from xylax.jax.prng import fold_batch_key, require_key

if TYPE_CHECKING:
    from xylax.core.labels import CompiledLabelContract

_GAMMA_FIXED_STEPS: int = 16
_VALID_LABEL_MODES: frozenset[str] = frozenset(get_args(LabelMixMode))


def _validate_probability(value: float, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"`{name}` must be a finite number in [0, 1], got {value!r}.")
    fval = float(value)
    if not (0.0 <= fval <= 1.0):
        raise ValueError(f"`{name}` must be in [0, 1], got {fval!r}.")
    return fval


def _sample_log_gamma_fixed(
    key: jax.Array,
    alpha: jax.Array,
    shape: tuple[int, ...],
) -> jax.Array:
    """Fixed-iteration Marsaglia-Tsang log-Gamma sampler (zero while_loop / zero collectives).

    Uses Ahrens-Dieter boosting for ``alpha < 1`` in log-space so small alphas (e.g. 0.1)
    never underflow to zero in float32. Over 16 trials with ``alpha_eff >= 1``, per-element
    rejection probability is below ``2e-21``.
    """
    tiny = jnp.float32(jnp.finfo(jnp.float32).tiny)
    needs_boost = alpha < jnp.float32(1.0)
    alpha_eff = jnp.where(needs_boost, alpha + jnp.float32(1.0), alpha)
    d = alpha_eff - jnp.float32(1.0 / 3.0)
    c = jnp.float32(1.0) / jnp.sqrt(jnp.float32(9.0) * d)

    key_loop, key_boost = jax.random.split(key)
    step_keys = jax.random.split(key_loop, _GAMMA_FIXED_STEPS)

    def _step(
        carry: tuple[jax.Array, jax.Array],
        step_key: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        accepted, value = carry
        kz, ku = jax.random.split(step_key)
        z = jax.random.normal(kz, shape=shape, dtype=jnp.float32)
        u = jax.random.uniform(ku, shape=shape, dtype=jnp.float32, minval=tiny)
        v_base = jnp.float32(1.0) + c * z
        v = v_base * v_base * v_base
        log_accept = jnp.float32(0.5) * z * z + d * (
            jnp.float32(1.0) - v + jnp.log(jnp.maximum(v, tiny))
        )
        ok = (v_base > jnp.float32(0.0)) & (jnp.log(u) < log_accept)
        take = (~accepted) & ok
        value = jnp.where(take, d * v, value)
        accepted = accepted | ok
        return (accepted, value), None

    init_carry = (
        jnp.zeros(shape, dtype=jnp.bool_),
        jnp.broadcast_to(d, shape).astype(jnp.float32),
    )
    (_, gamma_eff), _ = jax.lax.scan(_step, init_carry, step_keys)
    log_gamma = jnp.log(jnp.maximum(gamma_eff, tiny))

    u_boost = jax.random.uniform(key_boost, shape=shape, dtype=jnp.float32, minval=tiny)
    safe_alpha = jnp.maximum(alpha, tiny)
    return jnp.where(needs_boost, log_gamma + jnp.log(u_boost) / safe_alpha, log_gamma)


def sample_beta(
    key: jax.Array,
    a: float | jax.Array,
    b: float | jax.Array | None = None,
    *,
    shape: tuple[int, ...] = (),
    dtype: Any = jnp.float32,
) -> jax.Array:
    """Sample ``Beta(a, b)`` without ``lax.while_loop`` so GSPMD ``vmap`` emits zero collectives.

    ``jax.random.beta`` lowers through ``jax.random.gamma``'s rejection-sampling
    ``while_loop``, whose batched stopping predicate inserts cross-device ``all-reduce``
    collectives under ``per_device`` ``vmap``. This fixed-step log-space sampler produces
    exact float32 ``Beta(a, b)`` draws with zero collectives and no small-alpha underflow.
    """
    key = require_key(key, "sample_beta")
    if isinstance(a, (int, float)) and not isinstance(a, bool) and a <= 0.0:
        raise ValueError(f"`a` must be > 0, got {a!r}.")
    if (
        b is not None
        and isinstance(b, (int, float))
        and not isinstance(b, bool)
        and b <= 0.0
    ):
        raise ValueError(f"`b` must be > 0, got {b!r}.")

    a_arr = jnp.asarray(a, dtype=jnp.float32)
    b_arr = a_arr if b is None else jnp.asarray(b, dtype=jnp.float32)
    k1, k2 = jax.random.split(key)
    log_g1 = _sample_log_gamma_fixed(k1, a_arr, shape)
    log_g2 = _sample_log_gamma_fixed(k2, b_arr, shape)
    return jax.nn.sigmoid(log_g1 - log_g2).astype(dtype)


def validate_num_classes(num_classes: int | None) -> int | None:
    """Validate optional ``num_classes`` is ``None`` or a positive integer."""
    if num_classes is None:
        return None
    if (
        isinstance(num_classes, bool)
        or not isinstance(num_classes, int)
        or num_classes < 1
    ):
        raise ValueError(
            f"`num_classes` must be a positive integer or None, got {num_classes!r}."
        )
    return num_classes


def is_sparse_int_labels(labels: jax.Array, num_classes: int | None) -> bool:
    """Return True when ``labels`` encodes sparse class indices ``[B]`` or ``[B, 1]``."""
    if not (
        jnp.issubdtype(labels.dtype, jnp.integer)
        or jnp.issubdtype(labels.dtype, jnp.bool_)
    ):
        return False
    if labels.ndim == 1:
        return True
    if labels.ndim == 2 and labels.shape[-1] == 1:
        return num_classes != 1
    return False


def broadcast_mix_coefficient(
    coefficient: jax.Array | float,
    target: jax.Array,
) -> jax.Array:
    """Broadcast a scalar or leading-batch mix coefficient to match ``target`` rank."""
    coeff = jnp.asarray(coefficient, dtype=jnp.float32)
    if coeff.ndim == 0 or coeff.ndim >= target.ndim:
        return coeff
    return coeff.reshape(coeff.shape + (1,) * (target.ndim - coeff.ndim))


def blend_prepared_labels(
    labels: jax.Array,
    partner_labels: jax.Array,
    coefficient: jax.Array | float,
    *,
    bce_target: bool = False,
) -> jax.Array:
    """Linearly interpolate dense labels or compute elementwise union for ``bce_target``."""
    lhs = jnp.asarray(labels, dtype=jnp.float32)
    rhs = jnp.asarray(partner_labels, dtype=jnp.float32)
    if bce_target:
        return jnp.maximum(lhs, rhs)
    coeff = broadcast_mix_coefficient(coefficient, lhs)
    return coeff * lhs + (jnp.float32(1.0) - coeff) * rhs


def mask_prepared_labels(
    raw_labels: jax.Array,
    prepared: jax.Array,
    padding_mask: jax.Array | None,
    *,
    was_sparse: bool,
) -> jax.Array:
    """Keep padded rows zeroed (for sparse->dense) or preserved when ``padding_mask`` is set."""
    if padding_mask is None:
        return prepared
    mask = jnp.asarray(padding_mask, dtype=jnp.bool_)
    broadcast = (mask.shape[0],) + (1,) * (prepared.ndim - 1)
    if was_sparse:
        return jnp.where(mask.reshape(broadcast), prepared, jnp.zeros_like(prepared))
    if raw_labels.shape == prepared.shape and raw_labels.dtype == prepared.dtype:
        return jnp.where(mask.reshape(broadcast), prepared, raw_labels)
    return prepared


def record_hard_label_metadata(
    batch: dict[str, Any],
    raw_labels: jax.Array,
    *,
    num_classes: int | None,
) -> None:
    """Attach sparse integer ``hard_label`` to ``batch['metadata']`` when applicable."""
    if not is_sparse_int_labels(raw_labels, num_classes):
        return
    hard = jnp.squeeze(raw_labels, axis=-1) if raw_labels.ndim == 2 else raw_labels
    existing_meta = batch.get("metadata")
    meta = dict(existing_meta) if isinstance(existing_meta, Mapping) else {}
    meta["hard_label"] = hard
    batch["metadata"] = meta


def smooth_labels(
    labels: jax.Array,
    *,
    num_classes: int,
    label_smoothing: float = 0.0,
    bce_target: bool = False,
    one_hot: bool = False,
) -> jax.Array:
    """Convert and/or smooth sparse class indices or dense float/one-hot targets.

    - Sparse integer indices (``[...]`` or ``[B, 1]`` when ``num_classes > 1``) are kept
      unchanged when ``label_smoothing == 0.0``, ``one_hot=False``, and ``bce_target=False``;
      otherwise they are converted to ``float32`` one-hot targets ``[..., num_classes]``.
    - Dense targets (floating ``[..., num_classes]`` or rank ``>= 2`` integer/bool with
      trailing dim ``num_classes``) are cast to ``float32``.
    - When ``label_smoothing > 0.0``, applies ``targets * (1 - eps) + eps / num_classes``.
    """
    if (
        isinstance(num_classes, bool)
        or not isinstance(num_classes, int)
        or num_classes < 1
    ):
        raise ValueError(
            f"`num_classes` must be a positive integer, got {num_classes!r}."
        )
    if not (0.0 <= label_smoothing <= 1.0):
        raise ValueError(
            f"`label_smoothing` must be in [0.0, 1.0], got {label_smoothing!r}."
        )

    arr = jnp.asarray(labels)

    if jnp.issubdtype(arr.dtype, jnp.floating):
        if arr.ndim == 0 or arr.shape[-1] != num_classes:
            raise ValueError(
                "Floating-point labels must have trailing dimension equal to "
                f"`num_classes` ({num_classes}), got shape {arr.shape}."
            )
        dense = arr.astype(jnp.float32)
    elif jnp.issubdtype(arr.dtype, jnp.integer) or jnp.issubdtype(arr.dtype, jnp.bool_):
        is_dense = arr.ndim >= 2 and arr.shape[-1] == num_classes
        if is_dense:
            dense = arr.astype(jnp.float32)
        else:
            is_column_indices = arr.ndim == 2 and arr.shape[-1] == 1
            if arr.ndim >= 2 and not is_column_indices:
                raise ValueError(
                    "Integer labels with rank >= 2 must have trailing dimension "
                    f"1 or `num_classes` ({num_classes}), got shape {arr.shape}."
                )
            if label_smoothing == 0.0 and not one_hot and not bce_target:
                return arr
            indices = jnp.squeeze(arr, axis=-1) if is_column_indices else arr
            dense = jax.nn.one_hot(
                indices.astype(jnp.int32), num_classes, dtype=jnp.float32
            )
    else:
        raise TypeError(
            f"`labels` must have an integer, bool, or floating dtype, got {arr.dtype!r}."
        )

    if label_smoothing > 0.0:
        eps = jnp.float32(label_smoothing)
        off_value = eps / jnp.float32(num_classes)
        return dense * (jnp.float32(1.0) - eps) + off_value

    return dense


def _prepare_target_labels(
    labels: jax.Array,
    *,
    label_mode: LabelMixMode,
    num_classes: int | None,
    label_smoothing: float,
    bce_target: bool,
    one_hot_labels: bool,
    force_dense: bool,
) -> tuple[jax.Array, bool]:
    """Prepare target labels and report whether sparse->dense conversion occurred."""
    arr = jnp.asarray(labels)
    if label_mode == "single_label":
        was_sparse = is_sparse_int_labels(arr, num_classes)
        needs_dense = (
            force_dense or one_hot_labels or label_smoothing > 0.0 or bce_target
        )
        if not needs_dense:
            return arr, False
        if num_classes is None:
            raise ValueError(
                "`num_classes` must be provided for single-label one-hot/smoothing/mixing."
            )
        dense = smooth_labels(
            arr,
            num_classes=num_classes,
            label_smoothing=label_smoothing,
            bce_target=bce_target,
            one_hot=one_hot_labels or force_dense,
        )
        return dense, was_sparse

    if label_mode in ("multi_label", "event_frames"):
        if (
            force_dense
            or one_hot_labels
            or bce_target
            or jnp.issubdtype(arr.dtype, jnp.floating)
        ):
            return arr.astype(jnp.float32), False
        return arr, False

    raise ValueError(f"Unsupported `label_mode`: {label_mode!r}.")


@dataclass(frozen=True)
class PrepareLabelsOp:
    """Deterministic per-sample label conversion, smoothing, and hard-label metadata op."""

    num_classes: int | None = None
    one_hot_labels: bool = False
    label_smoothing: float = 0.0
    bce_target: bool = False
    label_mode: LabelMixMode = "single_label"
    keep_hard_label_in_metadata: bool = True
    label_key: str = "label"
    cutpoint: str | None = None

    scope: OpScope = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "num_classes", validate_num_classes(self.num_classes))
        if self.label_mode not in _VALID_LABEL_MODES:
            raise ValueError(
                f"Unsupported `label_mode`: {self.label_mode!r}. "
                f"Expected one of {sorted(_VALID_LABEL_MODES)}."
            )
        object.__setattr__(
            self,
            "label_smoothing",
            _validate_probability(self.label_smoothing, name="label_smoothing"),
        )
        if (
            self.label_mode == "single_label"
            and (self.one_hot_labels or self.label_smoothing > 0.0 or self.bce_target)
            and self.num_classes is None
        ):
            raise ValueError(
                "`num_classes` must be provided when `one_hot_labels`, `label_smoothing`, "
                "or `bce_target` is enabled for `label_mode='single_label'`."
            )

    @classmethod
    def from_contract(cls, contract: CompiledLabelContract) -> Self | None:
        """Build a ``PrepareLabelsOp`` from a ``CompiledLabelContract`` when needed."""
        if not contract.needs_prepare_labels:
            return None
        return cls(
            num_classes=contract.num_classes,
            one_hot_labels=contract.one_hot_labels,
            label_smoothing=contract.effective_smoothing,
            bce_target=False,
            label_mode=contract.label_mode,
            keep_hard_label_in_metadata=contract.keep_hard_label_in_metadata,
            label_key=contract.label_key,
        )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.label_key not in batch:
            return dict(batch)

        raw = jnp.asarray(batch[self.label_key])
        out = dict(batch)
        if self.keep_hard_label_in_metadata and self.label_mode == "single_label":
            record_hard_label_metadata(out, raw, num_classes=self.num_classes)

        prepared, was_sparse = _prepare_target_labels(
            raw,
            label_mode=self.label_mode,
            num_classes=self.num_classes,
            label_smoothing=self.label_smoothing,
            bce_target=self.bce_target,
            one_hot_labels=self.one_hot_labels,
            force_dense=False,
        )
        if was_sparse:
            prepared = mask_prepared_labels(
                raw, prepared, batch.get("padding_mask"), was_sparse=True
            )
        out[self.label_key] = prepared
        return out


def sample_valid_partner_indices(
    padding_mask: jax.Array,
    key: jax.Array,
) -> jax.Array:
    """Sample a partner row index for each row strictly from ``padding_mask == True`` rows.

    - Valid rows (``padding_mask == True``) receive a random permutation of the valid row
      indices (with a cyclic shift if the draw happens to be the full identity when
      ``valid_count >= 2``).
    - Padded rows (``padding_mask == False``) map to themselves and are never selected as
      mix partners for any valid row.
    - Shards with ``valid_count <= 1`` execute an exact identity fallback, with
      ``jnp.maximum(valid_count, 1)`` guards keeping the inactive branch NaN- and OOB-free
      even when ``valid_count == 0``.
    """
    key = require_key(key, "sample_valid_partner_indices")
    mask = jnp.asarray(padding_mask, dtype=jnp.bool_)
    if mask.ndim != 1:
        raise ValueError(
            f"`padding_mask` must be a 1D array of shape [B], got shape {mask.shape}."
        )

    batch_size = mask.shape[0]
    identity = jnp.arange(batch_size, dtype=jnp.int32)
    if batch_size <= 1:
        return identity

    valid_count = jnp.sum(mask, dtype=jnp.int32)
    safe_valid_count = jnp.maximum(valid_count, jnp.int32(1))

    # Valid rows get uniform keys in [0, 1); padded rows get 2.0 so argsort packs
    # a uniform permutation of valid indices into the prefix [0:valid_count].
    noise = jax.random.uniform(key, shape=(batch_size,), dtype=jnp.float32)
    sort_keys = jnp.where(mask, noise, jnp.float32(2.0))
    shuffled_valid = jnp.argsort(sort_keys).astype(jnp.int32)

    valid_rank = jnp.cumsum(mask.astype(jnp.int32)) - jnp.int32(1)
    safe_rank = jnp.clip(valid_rank, jnp.int32(0), safe_valid_count - jnp.int32(1))

    partners = jnp.where(mask, shuffled_valid[safe_rank], identity)

    # Avoid an accidental full-identity permutation when valid_count >= 2.
    all_valid_identity = jnp.all(jnp.where(mask, partners == identity, True))
    shifted_rank = (safe_rank + jnp.int32(1)) % safe_valid_count
    shifted_partners = jnp.where(mask, shuffled_valid[shifted_rank], identity)
    partners = jnp.where(all_valid_identity, shifted_partners, partners)

    return jnp.where(valid_count <= jnp.int32(1), identity, partners)


def _apply_row_mask(orig: Any, mixed: Any, row_active: jax.Array) -> Any:
    if mixed is orig:
        return orig

    if isinstance(orig, Mapping) and isinstance(mixed, Mapping):
        return {
            k: (_apply_row_mask(orig[k], v, row_active) if k in orig else v)
            for k, v in mixed.items()
        }

    if isinstance(orig, list) and isinstance(mixed, list) and len(orig) == len(mixed):
        return [_apply_row_mask(o, m, row_active) for o, m in zip(orig, mixed)]

    if isinstance(orig, tuple) and isinstance(mixed, tuple) and len(orig) == len(mixed):
        items = [_apply_row_mask(o, m, row_active) for o, m in zip(orig, mixed)]
        if hasattr(mixed, "_fields"):
            return type(mixed)(*items)
        return tuple(items)

    if orig is None or mixed is None:
        return mixed

    orig_arr = jnp.asarray(orig)
    mixed_arr = jnp.asarray(mixed)
    if (
        orig_arr.ndim >= 1
        and mixed_arr.shape == orig_arr.shape
        and mixed_arr.dtype == orig_arr.dtype
        and orig_arr.shape[0] == row_active.shape[0]
    ):
        broadcast_shape = (row_active.shape[0],) + (1,) * (orig_arr.ndim - 1)
        return jnp.where(row_active.reshape(broadcast_shape), mixed_arr, orig_arr)

    return mixed


def _invoke_local_with_mask_guard(
    local_batch: dict[str, Any],
    local_key: jax.Array,
    mix_local_fn: Callable[[dict[str, Any], jax.Array], dict[str, Any]],
) -> dict[str, Any]:
    mixed = mix_local_fn(local_batch, local_key)
    if "padding_mask" not in local_batch:
        return mixed

    mask = jnp.asarray(local_batch["padding_mask"], dtype=jnp.bool_)
    valid_count = jnp.sum(mask, dtype=jnp.int32)
    row_active = mask & (valid_count > jnp.int32(1))
    return _apply_row_mask(local_batch, mixed, row_active)


def apply_scoped_batch_mix(
    batch: Mapping[str, Any],
    key: jax.Array,
    *,
    op_index: int = 0,
    mixing_scope: MixingScope = "per_device",
    data_shards: int = 1,
    mix_local_fn: Callable[[dict[str, Any], jax.Array], dict[str, Any]],
) -> dict[str, Any]:
    """Apply a batch-level mixer under ``per_device`` or ``global`` scope without Mesh/shard_map.

    - ``mixing_scope == "per_device"`` reshapes batched ``[B_global, ...]`` leaves to
      ``[D, B_local, ...]`` (``D = data_shards``) while keeping rank-0 scalars unchanged,
      ``jax.vmap``s ``mix_local_fn(local_batch, shard_key)`` over
      ``shard_id = jnp.arange(D, dtype=jnp.int32)`` with coordinate-folded keys, and
      reshapes batched outputs back to ``[B_global, ...]``.
    - ``mixing_scope == "global"`` folds ``shard_id=0`` and invokes ``mix_local_fn`` directly
      on the full batch.
    - When ``"padding_mask"`` is present, padded rows and shards with ``<= 1`` valid row
      preserve their original values exactly for shape/dtype-preserving leaves.
    """
    key = require_key(key, "apply_scoped_batch_mix")
    if mixing_scope not in get_args(MixingScope):
        raise ValueError(
            f"Unsupported `mixing_scope`: {mixing_scope!r}. "
            "Expected 'per_device' or 'global'."
        )
    if (
        isinstance(data_shards, bool)
        or not isinstance(data_shards, int)
        or data_shards < 1
    ):
        raise ValueError(
            f"`data_shards` must be a positive integer, got {data_shards!r}."
        )

    batch_dict: dict[str, Any] = dict(batch)
    if "padding_mask" in batch_dict:
        padding_mask = jnp.asarray(batch_dict["padding_mask"], dtype=jnp.bool_)
        if padding_mask.ndim != 1:
            raise ValueError(
                "`padding_mask` must be a 1D array of shape [B], "
                f"got shape {padding_mask.shape}."
            )

    epoch = batch_dict.get("epoch", 0)
    view = batch_dict.get("view", 0)
    batch_index = batch_dict.get("batch_index", 0)

    if mixing_scope == "global":
        batch_key = fold_batch_key(
            key, epoch, view, batch_index, shard_id=0, op_index=op_index
        )
        return _invoke_local_with_mask_guard(batch_dict, batch_key, mix_local_fn)

    expected_global_batch: int | None = None

    def _split_leaf(leaf: Any) -> jax.Array:
        nonlocal expected_global_batch
        arr = jnp.asarray(leaf)
        if arr.ndim == 0:
            return arr
        b_global = arr.shape[0]
        if expected_global_batch is None:
            expected_global_batch = b_global
        elif b_global != expected_global_batch:
            raise ValueError(
                "All batched leaves must share the same leading dimension: "
                f"got {b_global} vs {expected_global_batch}."
            )
        if b_global % data_shards != 0:
            raise ValueError(
                f"Global batch size {b_global} must be divisible by "
                f"`data_shards` ({data_shards})."
            )
        b_local = b_global // data_shards
        return arr.reshape((data_shards, b_local, *arr.shape[1:]))

    split_batch = jax.tree_util.tree_map(_split_leaf, batch_dict)
    in_axes = jax.tree_util.tree_map(lambda x: None if x.ndim == 0 else 0, split_batch)
    shard_ids = jnp.arange(data_shards, dtype=jnp.int32)

    def _per_shard(local_batch: dict[str, Any], shard_id: jax.Array) -> dict[str, Any]:
        shard_key = fold_batch_key(key, epoch, view, batch_index, shard_id, op_index)
        return _invoke_local_with_mask_guard(local_batch, shard_key, mix_local_fn)

    # Infer rank-0 vs batched output axes abstractly so scalar leaves stay unmapped.
    sample_local_spec = jax.tree_util.tree_map(
        lambda x, ax: (
            jax.ShapeDtypeStruct(x.shape, x.dtype)
            if ax is None
            else jax.ShapeDtypeStruct(x.shape[1:], x.dtype)
        ),
        split_batch,
        in_axes,
    )
    out_struct = jax.eval_shape(
        _per_shard, sample_local_spec, jax.ShapeDtypeStruct((), jnp.int32)
    )
    out_axes = jax.tree_util.tree_map(lambda x: None if x.ndim == 0 else 0, out_struct)

    mixed_sharded = jax.vmap(
        _per_shard,
        in_axes=(in_axes, 0),
        out_axes=out_axes,
    )(split_batch, shard_ids)

    return jax.tree_util.tree_map(
        lambda x, ax: (
            x if ax is None else x.reshape((x.shape[0] * x.shape[1], *x.shape[2:]))
        ),
        mixed_sharded,
        out_axes,
    )


__all__ = [
    "LabelMixMode",
    "MixingScope",
    "PrepareLabelsOp",
    "_prepare_target_labels",
    "apply_scoped_batch_mix",
    "blend_prepared_labels",
    "broadcast_mix_coefficient",
    "is_sparse_int_labels",
    "mask_prepared_labels",
    "record_hard_label_metadata",
    "sample_beta",
    "sample_valid_partner_indices",
    "smooth_labels",
    "validate_num_classes",
]
