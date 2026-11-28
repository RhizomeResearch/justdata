"""Pure-JAX RandomErasing, label preparation, and scoped padding-aware Mixup/CutMix."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

from justdata.jax.mixing import (
    MixingScope,
    apply_scoped_batch_mix,
    sample_beta,
    sample_valid_partner_indices,
    smooth_labels,
)
from justdata.jax.prng import require_key
from justdata.vision.device.photometric import (
    _resolve_sample_keys,
    _validate_nonnegative,
    _validate_probability,
)

LabelMixMode = Literal["single_label", "multi_label", "event_frames"]
_VALID_LABEL_MODES: frozenset[str] = frozenset(
    {"single_label", "multi_label", "event_frames"}
)


def _validate_positive_range(
    values: Sequence[float],
    *,
    name: str,
) -> tuple[float, float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"`{name}` must be a 2-tuple of positive floats.")
    if len(values) != 2:
        raise ValueError(f"`{name}` must have length 2, got {len(values)}.")
    lo = _validate_nonnegative(values[0], name=f"{name}[0]")
    hi = _validate_nonnegative(values[1], name=f"{name}[1]")
    if lo <= 0.0 or hi <= 0.0 or lo > hi:
        raise ValueError(f"`{name}` must satisfy 0 < lo <= hi, got ({lo!r}, {hi!r}).")
    return (lo, hi)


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


def _is_sparse_int_labels(labels: jax.Array, num_classes: int | None) -> bool:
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
        was_sparse = _is_sparse_int_labels(arr, num_classes)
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


def _random_erasing_single(
    image: jax.Array,
    sample_key: jax.Array,
    *,
    prob: float,
    scale: tuple[float, float],
    ratio: tuple[float, float],
    replace: float,
    channels_first: bool,
) -> jax.Array:
    k_apply, k_scale, k_ratio, k_y, k_x = jax.random.split(sample_key, 5)
    apply_cond = jax.random.uniform(k_apply, (), dtype=jnp.float32) < jnp.float32(prob)

    if channels_first:
        height, width = image.shape[1], image.shape[2]
    else:
        height, width = image.shape[0], image.shape[1]

    area = jnp.float32(height * width)
    target_area = (
        jax.random.uniform(
            k_scale, (), dtype=jnp.float32, minval=scale[0], maxval=scale[1]
        )
        * area
    )
    aspect_ratio = jax.random.uniform(
        k_ratio, (), dtype=jnp.float32, minval=ratio[0], maxval=ratio[1]
    )

    h = jnp.clip(
        jnp.round(jnp.sqrt(target_area * aspect_ratio)).astype(jnp.int32),
        jnp.int32(1),
        jnp.int32(height),
    )
    w = jnp.clip(
        jnp.round(jnp.sqrt(target_area / aspect_ratio)).astype(jnp.int32),
        jnp.int32(1),
        jnp.int32(width),
    )

    max_y = jnp.int32(height) - h
    max_x = jnp.int32(width) - w
    y = jnp.floor(
        jax.random.uniform(k_y, (), dtype=jnp.float32)
        * (max_y + jnp.int32(1)).astype(jnp.float32)
    ).astype(jnp.int32)
    y = jnp.clip(y, jnp.int32(0), max_y)
    x = jnp.floor(
        jax.random.uniform(k_x, (), dtype=jnp.float32)
        * (max_x + jnp.int32(1)).astype(jnp.float32)
    ).astype(jnp.int32)
    x = jnp.clip(x, jnp.int32(0), max_x)

    ys = jnp.arange(height, dtype=jnp.int32)[:, None]
    xs = jnp.arange(width, dtype=jnp.int32)[None, :]
    erase_mask = (ys >= y) & (ys < y + h) & (xs >= x) & (xs < x + w) & apply_cond

    if channels_first:
        erase_mask = erase_mask[None, :, :]
    else:
        erase_mask = erase_mask[:, :, None]

    return jnp.where(erase_mask, jnp.asarray(replace, dtype=image.dtype), image)


def random_erasing_batch(
    images: jax.Array,
    key: jax.Array,
    *,
    prob: float = 0.25,
    scale: tuple[float, float] = (0.02, 0.33),
    ratio: tuple[float, float] = (0.3, 3.3),
    replace: float = 0.0,
    channels_first: bool = False,
    padding_mask: jax.Array | None = None,
) -> jax.Array:
    """Apply pure-JAX per-sample RandomErasing over a 4D NHWC or NCHW batch."""
    arr = jnp.asarray(images)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D image batch, got shape {arr.shape}.")
    sample_keys = _resolve_sample_keys(key, arr.shape[0], "random_erasing_batch")
    if prob <= 0.0:
        return arr

    erased = jax.vmap(
        lambda img, k: _random_erasing_single(
            img,
            k,
            prob=prob,
            scale=scale,
            ratio=ratio,
            replace=replace,
            channels_first=channels_first,
        )
    )(arr, sample_keys)

    if padding_mask is not None:
        mask = jnp.asarray(padding_mask, dtype=jnp.bool_)
        erased = jnp.where(mask[:, None, None, None], erased, arr)
    return erased


@dataclass(frozen=True)
class RandomErasingOp:
    """Per-sample pure-JAX RandomErasing / Cutout ``DeviceOp`` (NHWC or NCHW)."""

    prob: float = 0.25
    scale: tuple[float, float] = (0.02, 0.33)
    ratio: tuple[float, float] = (0.3, 3.3)
    replace: float = 0.0
    channels_first: bool = False
    image_key: str = "image"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))
        object.__setattr__(
            self, "scale", _validate_positive_range(self.scale, name="scale")
        )
        object.__setattr__(
            self, "ratio", _validate_positive_range(self.ratio, name="ratio")
        )
        if (
            isinstance(self.replace, bool)
            or not isinstance(self.replace, (int, float))
            or not math.isfinite(self.replace)
        ):
            raise ValueError(
                f"`replace` must be a finite number, got {self.replace!r}."
            )
        object.__setattr__(self, "replace", float(self.replace))
        if not isinstance(self.channels_first, bool):
            raise TypeError("`channels_first` must be a bool.")

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.image_key not in batch:
            return dict(batch)
        out = dict(batch)
        out[self.image_key] = random_erasing_batch(
            batch[self.image_key],
            key,
            prob=self.prob,
            scale=self.scale,
            ratio=self.ratio,
            replace=self.replace,
            channels_first=self.channels_first,
            padding_mask=batch.get("padding_mask"),
        )
        return out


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

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "num_classes", _validate_num_classes(self.num_classes))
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

        if (
            self.keep_hard_label_in_metadata
            and self.label_mode == "single_label"
            and _is_sparse_int_labels(raw, self.num_classes)
        ):
            hard = jnp.squeeze(raw, axis=-1) if raw.ndim == 2 else raw
            existing_meta = batch.get("metadata")
            meta = dict(existing_meta) if isinstance(existing_meta, Mapping) else {}
            meta["hard_label"] = hard
            out["metadata"] = meta

        prepared, was_sparse = _prepare_target_labels(
            raw,
            label_mode=self.label_mode,
            num_classes=self.num_classes,
            label_smoothing=self.label_smoothing,
            bce_target=self.bce_target,
            one_hot_labels=self.one_hot_labels,
            force_dense=False,
        )
        if was_sparse and "padding_mask" in batch:
            mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
            broadcast = (mask.shape[0],) + (1,) * (prepared.ndim - 1)
            prepared = jnp.where(
                mask.reshape(broadcast), prepared, jnp.zeros_like(prepared)
            )
        out[self.label_key] = prepared
        return out


@dataclass(frozen=True)
class MixupCutMixOp:
    """Mesh-agnostic padding-mask-aware Mixup/CutMix ``DeviceOp`` (zero collectives)."""

    mixup_alpha: float = 0.8
    cutmix_alpha: float = 1.0
    mix_prob: float = 1.0
    switch_prob: float = 0.5
    label_smoothing: float = 0.0
    bce_target: bool = False
    label_mode: LabelMixMode = "single_label"
    num_classes: int | None = None
    mixing_scope: MixingScope = "per_device"
    data_shards: int = 1
    channels_first: bool = False
    keep_hard_label_in_metadata: bool = True
    image_key: str = "image"
    label_key: str = "label"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_batch"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "mixup_alpha",
            _validate_nonnegative(self.mixup_alpha, name="mixup_alpha"),
        )
        object.__setattr__(
            self,
            "cutmix_alpha",
            _validate_nonnegative(self.cutmix_alpha, name="cutmix_alpha"),
        )
        object.__setattr__(
            self, "mix_prob", _validate_probability(self.mix_prob, name="mix_prob")
        )
        object.__setattr__(
            self,
            "switch_prob",
            _validate_probability(self.switch_prob, name="switch_prob"),
        )
        object.__setattr__(
            self,
            "label_smoothing",
            _validate_probability(self.label_smoothing, name="label_smoothing"),
        )
        if self.label_mode not in _VALID_LABEL_MODES:
            raise ValueError(
                f"Unsupported `label_mode`: {self.label_mode!r}. "
                f"Expected one of {sorted(_VALID_LABEL_MODES)}."
            )
        object.__setattr__(self, "num_classes", _validate_num_classes(self.num_classes))
        if self.label_mode == "single_label" and self.num_classes is None:
            raise ValueError(
                "`num_classes` must be provided for MixupCutMixOp when `label_mode='single_label'`."
            )
        if self.mixing_scope not in ("per_device", "global"):
            raise ValueError(
                f"Unsupported `mixing_scope`: {self.mixing_scope!r}. "
                "Expected 'per_device' or 'global'."
            )
        if (
            isinstance(self.data_shards, bool)
            or not isinstance(self.data_shards, int)
            or self.data_shards < 1
        ):
            raise ValueError(
                f"`data_shards` must be a positive integer, got {self.data_shards!r}."
            )
        if not isinstance(self.channels_first, bool):
            raise TypeError("`channels_first` must be a bool.")
        if not isinstance(self.keep_hard_label_in_metadata, bool):
            raise TypeError("`keep_hard_label_in_metadata` must be a bool.")

    def _blend_labels(
        self,
        labels: jax.Array,
        partner_labels: jax.Array,
        lam: jax.Array,
    ) -> jax.Array:
        if self.bce_target:
            return jnp.maximum(labels, partner_labels)
        lam_b = lam.reshape((labels.shape[0],) + (1,) * (labels.ndim - 1))
        return lam_b * labels + (jnp.float32(1.0) - lam_b) * partner_labels

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.image_key not in batch or self.label_key not in batch:
            return dict(batch)

        key = require_key(key, type(self).__name__)
        raw_labels = jnp.asarray(batch[self.label_key])
        prepared_labels, was_sparse = _prepare_target_labels(
            raw_labels,
            label_mode=self.label_mode,
            num_classes=self.num_classes,
            label_smoothing=self.label_smoothing
            if self.label_mode == "single_label"
            else 0.0,
            bce_target=self.bce_target,
            one_hot_labels=True,
            force_dense=True,
        )

        # Keep padded rows cleanly zeroed when converting sparse indices or smoothing dense rows,
        # while preserving original padded float rows bit-identically when already dense & unsmoothed.
        if "padding_mask" in batch:
            mask_global = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
            broadcast = (mask_global.shape[0],) + (1,) * (prepared_labels.ndim - 1)
            if was_sparse:
                prepared_labels = jnp.where(
                    mask_global.reshape(broadcast),
                    prepared_labels,
                    jnp.zeros_like(prepared_labels),
                )
            elif (
                raw_labels.shape == prepared_labels.shape
                and raw_labels.dtype == prepared_labels.dtype
            ):
                prepared_labels = jnp.where(
                    mask_global.reshape(broadcast),
                    prepared_labels,
                    raw_labels,
                )

        prepared_batch = dict(batch)
        if (
            self.keep_hard_label_in_metadata
            and self.label_mode == "single_label"
            and _is_sparse_int_labels(raw_labels, self.num_classes)
        ):
            hard = (
                jnp.squeeze(raw_labels, axis=-1) if raw_labels.ndim == 2 else raw_labels
            )
            existing_meta = batch.get("metadata")
            meta = dict(existing_meta) if isinstance(existing_meta, Mapping) else {}
            meta["hard_label"] = hard
            prepared_batch["metadata"] = meta
        prepared_batch[self.label_key] = prepared_labels

        if (
            self.mixup_alpha <= 0.0 and self.cutmix_alpha <= 0.0
        ) or self.mix_prob <= 0.0:
            return prepared_batch

        image_key = self.image_key
        label_key = self.label_key
        channels_first = self.channels_first
        mixup_alpha = self.mixup_alpha
        cutmix_alpha = self.cutmix_alpha
        mix_prob = self.mix_prob
        switch_prob = self.switch_prob

        def _mix_local(
            local_batch: dict[str, Any],
            shard_key: jax.Array,
        ) -> dict[str, Any]:
            imgs = jnp.asarray(local_batch[image_key])
            if imgs.ndim != 4:
                raise ValueError(
                    f"MixupCutMixOp expects 4D image batch, got shape {imgs.shape}."
                )
            lbls = jnp.asarray(local_batch[label_key], dtype=jnp.float32)
            b_local = imgs.shape[0]

            k_prob, k_partner, k_mix_lam, k_cut_lam, k_cy, k_cx, k_switch = (
                jax.random.split(shard_key, 7)
            )
            apply_mix = jax.random.uniform(k_prob, (), dtype=jnp.float32) < jnp.float32(
                mix_prob
            )

            if "padding_mask" in local_batch:
                mask = jnp.asarray(local_batch["padding_mask"], dtype=jnp.bool_)
            else:
                mask = jnp.ones((b_local,), dtype=jnp.bool_)

            partners = sample_valid_partner_indices(mask, k_partner)
            partner_imgs = imgs[partners]
            partner_lbls = lbls[partners]

            def _do_mixup() -> tuple[jax.Array, jax.Array]:
                lam = sample_beta(k_mix_lam, mixup_alpha, shape=(b_local,))
                lam_img = lam.reshape((b_local, 1, 1, 1))
                mixed_f = lam_img * imgs.astype(jnp.float32) + (
                    jnp.float32(1.0) - lam_img
                ) * partner_imgs.astype(jnp.float32)
                return mixed_f.astype(imgs.dtype), self._blend_labels(
                    lbls, partner_lbls, lam
                )

            def _do_cutmix() -> tuple[jax.Array, jax.Array]:
                lam = sample_beta(k_cut_lam, cutmix_alpha, shape=(b_local,))
                height = imgs.shape[2] if channels_first else imgs.shape[1]
                width = imgs.shape[3] if channels_first else imgs.shape[2]

                ratio = jnp.sqrt(jnp.maximum(jnp.float32(1.0) - lam, jnp.float32(0.0)))
                cut_h = (ratio * jnp.float32(height)).astype(jnp.int32)
                cut_w = (ratio * jnp.float32(width)).astype(jnp.int32)

                center_y = jax.random.randint(k_cy, (b_local,), 0, height)
                center_x = jax.random.randint(k_cx, (b_local,), 0, width)

                min_y = jnp.clip(center_y - cut_h // jnp.int32(2), 0, height)
                max_y = jnp.clip(center_y + cut_h // jnp.int32(2), 0, height)
                min_x = jnp.clip(center_x - cut_w // jnp.int32(2), 0, width)
                max_x = jnp.clip(center_x + cut_w // jnp.int32(2), 0, width)

                y_coords = jnp.arange(height, dtype=jnp.int32)[None, :, None]
                x_coords = jnp.arange(width, dtype=jnp.int32)[None, None, :]
                inside_box = (
                    (y_coords >= min_y[:, None, None])
                    & (y_coords < max_y[:, None, None])
                    & (x_coords >= min_x[:, None, None])
                    & (x_coords < max_x[:, None, None])
                )
                keep_mask = ~inside_box
                if channels_first:
                    keep_mask = keep_mask[:, None, :, :]
                else:
                    keep_mask = keep_mask[..., None]

                mixed_imgs = jnp.where(keep_mask, imgs, partner_imgs)
                bbox_area = ((max_y - min_y) * (max_x - min_x)).astype(jnp.float32)
                lam_adj = jnp.float32(1.0) - bbox_area / jnp.float32(height * width)
                return mixed_imgs, self._blend_labels(lbls, partner_lbls, lam_adj)

            if mixup_alpha > 0.0 and cutmix_alpha > 0.0:
                use_cutmix = jax.random.uniform(
                    k_switch, (), dtype=jnp.float32
                ) < jnp.float32(switch_prob)
                mix_imgs, mix_lbls = _do_mixup()
                cut_imgs, cut_lbls = _do_cutmix()
                cand_imgs = jnp.where(use_cutmix, cut_imgs, mix_imgs)
                cand_lbls = jnp.where(use_cutmix, cut_lbls, mix_lbls)
            elif mixup_alpha > 0.0:
                cand_imgs, cand_lbls = _do_mixup()
            else:
                cand_imgs, cand_lbls = _do_cutmix()

            out_imgs = jnp.where(apply_mix, cand_imgs, imgs)
            out_lbls = jnp.where(apply_mix, cand_lbls, lbls)
            out = dict(local_batch)
            out[image_key] = out_imgs
            out[label_key] = out_lbls
            return out

        return apply_scoped_batch_mix(
            prepared_batch,
            key,
            op_index=0,
            mixing_scope=self.mixing_scope,
            data_shards=self.data_shards,
            mix_local_fn=_mix_local,
        )


__all__ = [
    "LabelMixMode",
    "MixupCutMixOp",
    "PrepareLabelsOp",
    "RandomErasingOp",
    "random_erasing_batch",
]
