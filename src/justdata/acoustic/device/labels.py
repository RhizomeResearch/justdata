"""Pure-JAX acoustic label preparation, smoothing, and mixing helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

from justdata.jax.mixing import smooth_labels

LabelMixMode = Literal["single_label", "multi_label", "event_frames"]
AudioLabelMode = Literal["index", "one_hot", "multi_hot", "event_frames", "text"]

_VALID_LABEL_MIX_MODES: frozenset[str] = frozenset(
    {"single_label", "multi_label", "event_frames"}
)
_VALID_AUDIO_LABEL_MODES: frozenset[str] = frozenset(
    {"index", "one_hot", "multi_hot", "event_frames", "text"}
)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _validate_num_classes(num_classes: int | None) -> int | None:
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


def _validate_smoothing(smoothing: float) -> float:
    if (
        isinstance(smoothing, bool)
        or not isinstance(smoothing, (int, float))
        or not math.isfinite(smoothing)
        or not (0.0 <= float(smoothing) < 1.0)
    ):
        raise ValueError(
            f"`smoothing` must be a finite float in [0, 1), got {smoothing!r}."
        )
    return float(smoothing)


def label_mode_from_transform(label_transform: Any) -> str | None:
    """Map an ``AudioPreset.label_transform`` config to a batch label-mixing mode."""
    if label_transform is None:
        return None
    mode = _get_field(label_transform, "mode", None)
    if mode in ("index", "one_hot"):
        return "single_label"
    if mode == "multi_hot":
        return "multi_label"
    if mode == "event_frames":
        return "event_frames"
    if mode == "text":
        return "text"
    return None


def num_classes_from_transform(label_transform: Any) -> int | None:
    """Extract ``num_classes`` from a ``LabelTransformConfig`` or mapping."""
    if label_transform is None:
        return None
    val = _get_field(label_transform, "num_classes", None)
    return None if val is None else int(val)


def is_sparse_int_labels(labels: jax.Array, num_classes: int | None) -> bool:
    """Return True when ``labels`` encodes sparse integer class indices ``[B]`` or ``[B, 1]``."""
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


def _scatter_multi_hot_single(indices: jax.Array, num_classes: int) -> jax.Array:
    """Scatter 1D integer class indices (ignoring ``< 0`` sentinels) to ``float32[C]``."""
    idx = jnp.asarray(indices, dtype=jnp.int32).reshape((-1,))
    valid = (idx >= jnp.int32(0)) & (idx < jnp.int32(num_classes))
    safe_idx = jnp.where(valid, idx, jnp.int32(0))
    one_hots = jax.nn.one_hot(safe_idx, num_classes, dtype=jnp.float32)
    masked = jnp.where(valid[:, None], one_hots, jnp.float32(0.0))
    return jnp.max(masked, axis=0)


def _to_multi_hot_batch(labels: jax.Array, num_classes: int | None) -> jax.Array:
    arr = jnp.asarray(labels)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return arr.astype(jnp.float32)
    if num_classes is None:
        return arr.astype(jnp.float32)
    if arr.ndim >= 2 and arr.shape[-1] == num_classes:
        if jnp.issubdtype(arr.dtype, jnp.bool_):
            return arr.astype(jnp.float32)
        is_binary = jnp.all((arr == 0) | (arr == 1))
        scattered = jax.vmap(lambda row: _scatter_multi_hot_single(row, num_classes))(
            arr
        )
        return jnp.where(is_binary, arr.astype(jnp.float32), scattered)
    if arr.ndim == 1:
        return (
            jax.nn.one_hot(
                jnp.clip(arr.astype(jnp.int32), 0, num_classes - 1),
                num_classes,
                dtype=jnp.float32,
            )
            * ((arr >= 0) & (arr < num_classes)).astype(jnp.float32)[:, None]
        )
    if arr.ndim == 2:
        return jax.vmap(lambda row: _scatter_multi_hot_single(row, num_classes))(arr)
    raise ValueError(
        f"Unsupported multi_hot label shape {arr.shape} for num_classes={num_classes}."
    )


def prepare_labels_for_mixing(
    labels: jax.Array,
    *,
    label_mode: LabelMixMode,
    num_classes: int | None = None,
    label_smoothing: float = 0.0,
    bce_target: bool = False,
) -> jax.Array:
    """Convert acoustic batch labels into dense ``float32`` targets ready for mixing."""
    if label_mode not in _VALID_LABEL_MIX_MODES:
        raise ValueError(f"Unsupported label mixing mode: {label_mode!r}")

    arr = jnp.asarray(labels)
    if label_mode == "single_label":
        if num_classes is None:
            raise ValueError("`num_classes` is required for single-label mixing.")
        return smooth_labels(
            arr,
            num_classes=num_classes,
            label_smoothing=label_smoothing,
            bce_target=bce_target,
            one_hot=True,
        )

    if label_mode == "multi_label":
        return _to_multi_hot_batch(arr, num_classes)

    return arr.astype(jnp.float32)


def broadcast_mix_coefficient(
    coefficient: jax.Array | float,
    labels: jax.Array,
) -> jax.Array:
    """Broadcast a scalar or ``[B]`` mix coefficient to match ``labels`` rank."""
    coeff = jnp.asarray(coefficient, dtype=jnp.float32)
    if coeff.ndim == 0:
        return coeff
    if coeff.ndim >= labels.ndim:
        return coeff
    target_shape = coeff.shape + (1,) * (labels.ndim - coeff.ndim)
    return coeff.reshape(target_shape)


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


def mix_labels(
    labels: jax.Array,
    partner_labels: jax.Array,
    coefficient: jax.Array | float,
    *,
    label_mode: LabelMixMode,
    num_classes: int | None = None,
    label_smoothing: float = 0.0,
    bce_target: bool = False,
) -> jax.Array:
    """Prepare and blend primary and partner acoustic labels in pure JAX."""
    prepared_lhs = prepare_labels_for_mixing(
        labels,
        label_mode=label_mode,
        num_classes=num_classes,
        label_smoothing=label_smoothing,
        bce_target=bce_target,
    )
    prepared_rhs = prepare_labels_for_mixing(
        partner_labels,
        label_mode=label_mode,
        num_classes=num_classes,
        label_smoothing=label_smoothing,
        bce_target=bce_target,
    )
    return blend_prepared_labels(
        prepared_lhs,
        prepared_rhs,
        coefficient,
        bce_target=bce_target,
    )


def transform_audio_labels(
    labels: jax.Array,
    *,
    mode: Literal["index", "one_hot", "multi_hot", "event_frames"],
    num_classes: int | None = None,
    smoothing: float = 0.0,
    bce_target: bool = False,
) -> jax.Array:
    """Apply pure-JAX batched acoustic label transform matching ``LabelTransformConfig``."""
    arr = jnp.asarray(labels)
    if mode == "index":
        if arr.ndim == 2 and arr.shape[-1] == 1:
            arr = jnp.squeeze(arr, axis=-1)
        return arr.astype(jnp.int32 if arr.dtype == jnp.int32 else jnp.int64)

    if mode == "one_hot":
        if num_classes is None:
            raise ValueError("`num_classes` is required for label mode 'one_hot'.")
        if jnp.issubdtype(arr.dtype, jnp.floating):
            return arr.astype(jnp.float32)
        return smooth_labels(
            arr,
            num_classes=num_classes,
            label_smoothing=smoothing,
            bce_target=bce_target,
            one_hot=True,
        )

    if mode == "multi_hot":
        if num_classes is None and not jnp.issubdtype(arr.dtype, jnp.floating):
            raise ValueError("`num_classes` is required for label mode 'multi_hot'.")
        return _to_multi_hot_batch(arr, num_classes)

    if mode == "event_frames":
        return arr.astype(jnp.float32)

    raise ValueError(f"Unsupported pure-JAX label transform mode: {mode!r}")


@dataclass(frozen=True)
class PrepareAudioLabelsOp:
    """Deterministic per-sample pure-JAX acoustic label preparation ``DeviceOp``."""

    mode: AudioLabelMode = "index"
    num_classes: int | None = None
    smoothing: float = 0.0
    bce_target: bool = False
    keep_hard_label_in_metadata: bool = True
    label_key: str = "label"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _VALID_AUDIO_LABEL_MODES:
            raise ValueError(
                f"Unsupported acoustic label mode: {self.mode!r}. "
                f"Expected one of {sorted(_VALID_AUDIO_LABEL_MODES)}."
            )
        object.__setattr__(self, "num_classes", _validate_num_classes(self.num_classes))
        object.__setattr__(self, "smoothing", _validate_smoothing(self.smoothing))
        if self.mode == "one_hot" and self.num_classes is None:
            raise ValueError("`num_classes` is required for label mode 'one_hot'.")

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        apply_smoothing: bool = True,
        bce_target: bool = False,
        label_key: str = "label",
        cutpoint: str | None = None,
    ) -> PrepareAudioLabelsOp:
        """Build a ``PrepareAudioLabelsOp`` from a ``LabelTransformConfig`` or mapping."""
        mode = _get_field(config, "mode", "index")
        num_classes = _get_field(config, "num_classes", None)
        smoothing = float(_get_field(config, "smoothing", 0.0))
        keep_hard = bool(_get_field(config, "keep_hard_label_in_metadata", True))
        return cls(
            mode=mode,
            num_classes=None if num_classes is None else int(num_classes),
            smoothing=smoothing if apply_smoothing else 0.0,
            bce_target=bce_target,
            keep_hard_label_in_metadata=keep_hard,
            label_key=label_key,
            cutpoint=cutpoint,
        )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.mode == "text" or self.label_key not in batch:
            return dict(batch)

        raw = jnp.asarray(batch[self.label_key])
        out = dict(batch)
        was_sparse = is_sparse_int_labels(raw, self.num_classes)

        if self.keep_hard_label_in_metadata and was_sparse:
            hard = jnp.squeeze(raw, axis=-1) if raw.ndim == 2 else raw
            existing_meta = batch.get("metadata")
            meta = dict(existing_meta) if isinstance(existing_meta, Mapping) else {}
            meta["hard_label"] = hard
            out["metadata"] = meta

        prepared = transform_audio_labels(
            raw,
            mode=self.mode,
            num_classes=self.num_classes,
            smoothing=self.smoothing,
            bce_target=self.bce_target,
        )

        if was_sparse and self.mode != "index" and "padding_mask" in batch:
            mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
            broadcast = (mask.shape[0],) + (1,) * (prepared.ndim - 1)
            prepared = jnp.where(
                mask.reshape(broadcast), prepared, jnp.zeros_like(prepared)
            )

        out[self.label_key] = prepared
        return out


__all__ = [
    "AudioLabelMode",
    "LabelMixMode",
    "PrepareAudioLabelsOp",
    "blend_prepared_labels",
    "broadcast_mix_coefficient",
    "is_sparse_int_labels",
    "label_mode_from_transform",
    "mix_labels",
    "num_classes_from_transform",
    "prepare_labels_for_mixing",
    "smooth_labels",
    "transform_audio_labels",
]
