"""Mesh-agnostic, padding-mask-aware acoustic batch mixers with zero GSPMD collectives."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

from justdata.acoustic.device.augment.spectrogram import (
    BatchSpectrogramLayout,
    _as_btfc,
    _restore_from_btfc,
    _validate_probability,
)
from justdata.acoustic.device.labels import (
    LabelMixMode,
    blend_prepared_labels,
    is_sparse_int_labels,
    prepare_labels_for_mixing,
)
from justdata.jax.mixing import (
    MixingScope,
    apply_scoped_batch_mix,
    sample_beta,
    sample_valid_partner_indices,
)
from justdata.jax.prng import require_key

CutMixAxes = Literal["time", "frequency", "time_frequency"]
MixStyleMode = Literal["global", "frequency", "channel"]

_VALID_CUTMIX_AXES: frozenset[str] = frozenset({"time", "frequency", "time_frequency"})
_VALID_MIXSTYLE_MODES: frozenset[str] = frozenset({"global", "frequency", "channel"})
_MIXSTYLE_STAT_AXES: dict[str, tuple[int, ...]] = {
    "global": (1, 2, 3),
    "frequency": (1, 3),
    "channel": (1, 2),
}


def _validate_positive_float(value: float, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(f"`{name}` must be a positive finite float, got {value!r}.")
    return float(value)


def _validate_scope_and_shards(
    mixing_scope: MixingScope,
    data_shards: int,
) -> None:
    if mixing_scope not in ("per_device", "global"):
        raise ValueError(
            f"Unsupported `mixing_scope`: {mixing_scope!r}. Expected 'per_device' or 'global'."
        )
    if (
        isinstance(data_shards, bool)
        or not isinstance(data_shards, int)
        or data_shards < 1
    ):
        raise ValueError(
            f"`data_shards` must be a positive integer, got {data_shards!r}."
        )


def _prepare_batch_labels(
    batch: dict[str, Any],
    *,
    label_key: str,
    label_mode: LabelMixMode,
    num_classes: int | None,
    label_smoothing: float,
    bce_target: bool,
) -> dict[str, Any]:
    if label_key not in batch:
        return dict(batch)

    raw_labels = jnp.asarray(batch[label_key])
    was_sparse = is_sparse_int_labels(raw_labels, num_classes)
    prepared = prepare_labels_for_mixing(
        raw_labels,
        label_mode=label_mode,
        num_classes=num_classes,
        label_smoothing=label_smoothing if label_mode == "single_label" else 0.0,
        bce_target=bce_target,
    )
    if "padding_mask" in batch:
        mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
        broadcast = (mask.shape[0],) + (1,) * (prepared.ndim - 1)
        if was_sparse:
            prepared = jnp.where(
                mask.reshape(broadcast), prepared, jnp.zeros_like(prepared)
            )
        elif raw_labels.shape == prepared.shape and raw_labels.dtype == prepared.dtype:
            prepared = jnp.where(mask.reshape(broadcast), prepared, raw_labels)

    out = dict(batch)
    out[label_key] = prepared
    return out


def _sample_mix_lambdas(
    key: jax.Array,
    alpha: float,
    batch_size: int,
    *,
    keep_max_lambda: bool,
) -> jax.Array:
    lam = sample_beta(key, alpha, shape=(batch_size,))
    if keep_max_lambda:
        lam = jnp.maximum(lam, jnp.float32(1.0) - lam)
    return lam


def _selected_width(size: int, fraction: jax.Array) -> jax.Array:
    width = jnp.round(jnp.float32(size) * fraction).astype(jnp.int32)
    width = jnp.clip(width, jnp.int32(0), jnp.int32(size))
    if size > 0:
        width = jnp.maximum(width, jnp.int32(1))
    return width


def _cutmix_widths(
    time: int,
    frequency: int,
    lam: jax.Array,
    axes: CutMixAxes,
) -> tuple[jax.Array, jax.Array]:
    cut_fraction = jnp.maximum(jnp.float32(1.0) - lam, jnp.float32(0.0))
    if axes == "time":
        return (
            _selected_width(time, cut_fraction),
            jnp.full(lam.shape, frequency, dtype=jnp.int32),
        )
    if axes == "frequency":
        return (
            jnp.full(lam.shape, time, dtype=jnp.int32),
            _selected_width(frequency, cut_fraction),
        )
    if axes == "time_frequency":
        side = jnp.sqrt(cut_fraction)
        return _selected_width(time, side), _selected_width(frequency, side)
    raise ValueError("axes must be one of 'time', 'frequency', or 'time_frequency'")


def _sample_row_starts(
    key: jax.Array,
    axis_size: int,
    widths: jax.Array,
) -> jax.Array:
    max_starts = jnp.maximum(jnp.int32(axis_size) - widths, jnp.int32(0))
    spans = max_starts + jnp.int32(1)
    u = jax.random.uniform(key, shape=widths.shape, dtype=jnp.float32)
    starts = jnp.floor(u * spans.astype(jnp.float32)).astype(jnp.int32)
    return jnp.clip(starts, jnp.int32(0), max_starts)


@dataclass(frozen=True)
class WavMix:
    """Pre-STFT scoped waveform mixer updating ``waveform_length = maximum(len_a, len_b)``.

    Executes before STFT/fbank with ``is_stochastic=True`` so ``CachePolicy(cutpoint='auto')``
    automatically refuses to freeze pre-STFT mixing at ``'device_frontend'``.
    Uses ``apply_scoped_batch_mix``, ``sample_valid_partner_indices``, and ``sample_beta``
    for zero cross-device collectives on multi-device meshes.
    """

    alpha: float = 0.8
    prob: float = 1.0
    label_mode: LabelMixMode = "single_label"
    num_classes: int | None = None
    label_smoothing: float = 0.0
    bce_target: bool = False
    keep_max_lambda: bool = True
    mixing_scope: MixingScope = "per_device"
    data_shards: int = 1
    input_key: str = "waveform"
    waveform_length_key: str = "waveform_length"
    label_key: str = "label"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_batch"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "alpha", _validate_positive_float(self.alpha, name="alpha")
        )
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))
        object.__setattr__(
            self,
            "label_smoothing",
            _validate_probability(self.label_smoothing, name="label_smoothing"),
        )
        _validate_scope_and_shards(self.mixing_scope, self.data_shards)

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.input_key not in batch:
            return dict(batch)

        wf_check = jnp.asarray(batch[self.input_key])
        if wf_check.ndim not in (2, 3):
            raise ValueError(
                f"WavMix input must have shape [B, T] or [B, T, C]; got {wf_check.shape}."
            )
        if self.prob <= 0.0:
            return dict(batch)

        resolved_key = require_key(key, type(self).__name__)
        prepared_batch = _prepare_batch_labels(
            batch,
            label_key=self.label_key,
            label_mode=self.label_mode,
            num_classes=self.num_classes,
            label_smoothing=self.label_smoothing,
            bce_target=self.bce_target,
        )

        input_key = self.input_key
        len_key = self.waveform_length_key
        label_key = self.label_key
        alpha = self.alpha
        prob = self.prob
        keep_max_lambda = self.keep_max_lambda
        bce_target = self.bce_target

        def _mix_local(
            local_batch: dict[str, Any],
            shard_key: jax.Array,
        ) -> dict[str, Any]:
            x = jnp.asarray(local_batch[input_key])
            b_local = x.shape[0]
            k_prob, k_partner, k_beta = jax.random.split(shard_key, 3)

            apply_mix = jax.random.uniform(k_prob, (), dtype=jnp.float32) < jnp.float32(
                prob
            )
            mask = (
                jnp.asarray(local_batch["padding_mask"], dtype=jnp.bool_)
                if "padding_mask" in local_batch
                else jnp.ones((b_local,), dtype=jnp.bool_)
            )

            partners = sample_valid_partner_indices(mask, k_partner)
            lam = _sample_mix_lambdas(
                k_beta, alpha, b_local, keep_max_lambda=keep_max_lambda
            )
            lam_x = lam.reshape((b_local,) + (1,) * (x.ndim - 1))
            mixed_x = (
                lam_x * x.astype(jnp.float32)
                + (jnp.float32(1.0) - lam_x) * x[partners].astype(jnp.float32)
            ).astype(x.dtype)

            out = dict(local_batch)
            out[input_key] = jnp.where(apply_mix, mixed_x, x)

            if len_key in local_batch:
                len_a = jnp.asarray(local_batch[len_key], dtype=jnp.int32)
                len_b = len_a[partners]
                out[len_key] = jnp.where(apply_mix, jnp.maximum(len_a, len_b), len_a)

            if label_key in local_batch:
                lbls = jnp.asarray(local_batch[label_key], dtype=jnp.float32)
                mixed_lbls = blend_prepared_labels(
                    lbls, lbls[partners], lam, bce_target=bce_target
                )
                out[label_key] = jnp.where(apply_mix, mixed_lbls, lbls)
            return out

        return apply_scoped_batch_mix(
            prepared_batch,
            resolved_key,
            op_index=0,
            mixing_scope=self.mixing_scope,
            data_shards=self.data_shards,
            mix_local_fn=_mix_local,
        )


WavMixOp = WavMix


@dataclass(frozen=True)
class AudioMixup:
    """Mesh-agnostic, padding-mask-aware acoustic Mixup ``DeviceOp`` (zero collectives)."""

    alpha: float = 0.8
    prob: float = 1.0
    label_mode: LabelMixMode = "single_label"
    num_classes: int | None = None
    label_smoothing: float = 0.0
    bce_target: bool = False
    keep_max_lambda: bool = True
    mixing_scope: MixingScope = "per_device"
    data_shards: int = 1
    input_key: str = "features"
    label_key: str = "label"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_batch"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "alpha", _validate_positive_float(self.alpha, name="alpha")
        )
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))
        object.__setattr__(
            self,
            "label_smoothing",
            _validate_probability(self.label_smoothing, name="label_smoothing"),
        )
        _validate_scope_and_shards(self.mixing_scope, self.data_shards)

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.input_key not in batch:
            return dict(batch)
        if self.prob <= 0.0:
            return dict(batch)

        resolved_key = require_key(key, type(self).__name__)
        prepared_batch = _prepare_batch_labels(
            batch,
            label_key=self.label_key,
            label_mode=self.label_mode,
            num_classes=self.num_classes,
            label_smoothing=self.label_smoothing,
            bce_target=self.bce_target,
        )

        input_key = self.input_key
        label_key = self.label_key
        alpha = self.alpha
        prob = self.prob
        keep_max_lambda = self.keep_max_lambda
        bce_target = self.bce_target

        def _mix_local(
            local_batch: dict[str, Any],
            shard_key: jax.Array,
        ) -> dict[str, Any]:
            x = jnp.asarray(local_batch[input_key])
            b_local = x.shape[0]
            k_prob, k_partner, k_beta = jax.random.split(shard_key, 3)

            apply_mix = jax.random.uniform(k_prob, (), dtype=jnp.float32) < jnp.float32(
                prob
            )
            mask = (
                jnp.asarray(local_batch["padding_mask"], dtype=jnp.bool_)
                if "padding_mask" in local_batch
                else jnp.ones((b_local,), dtype=jnp.bool_)
            )

            partners = sample_valid_partner_indices(mask, k_partner)
            lam = _sample_mix_lambdas(
                k_beta, alpha, b_local, keep_max_lambda=keep_max_lambda
            )
            lam_x = lam.reshape((b_local,) + (1,) * (x.ndim - 1))
            mixed_x = (
                lam_x * x.astype(jnp.float32)
                + (jnp.float32(1.0) - lam_x) * x[partners].astype(jnp.float32)
            ).astype(x.dtype)

            out = dict(local_batch)
            out[input_key] = jnp.where(apply_mix, mixed_x, x)

            if label_key in local_batch:
                lbls = jnp.asarray(local_batch[label_key], dtype=jnp.float32)
                mixed_lbls = blend_prepared_labels(
                    lbls, lbls[partners], lam, bce_target=bce_target
                )
                out[label_key] = jnp.where(apply_mix, mixed_lbls, lbls)
            return out

        return apply_scoped_batch_mix(
            prepared_batch,
            resolved_key,
            op_index=0,
            mixing_scope=self.mixing_scope,
            data_shards=self.data_shards,
            mix_local_fn=_mix_local,
        )


AudioMixupOp = AudioMixup


@dataclass(frozen=True)
class AudioCutMix:
    """Mesh-agnostic, padding-mask-aware spectrogram CutMix ``DeviceOp`` (zero collectives)."""

    alpha: float = 1.0
    prob: float = 1.0
    axes: CutMixAxes = "time_frequency"
    label_mode: LabelMixMode = "single_label"
    num_classes: int | None = None
    label_smoothing: float = 0.0
    bce_target: bool = False
    keep_max_lambda: bool = True
    layout: BatchSpectrogramLayout | None = None
    mixing_scope: MixingScope = "per_device"
    data_shards: int = 1
    input_key: str = "features"
    label_key: str = "label"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_batch"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "alpha", _validate_positive_float(self.alpha, name="alpha")
        )
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))
        object.__setattr__(
            self,
            "label_smoothing",
            _validate_probability(self.label_smoothing, name="label_smoothing"),
        )
        if self.axes not in _VALID_CUTMIX_AXES:
            raise ValueError(
                f"axes must be one of {sorted(_VALID_CUTMIX_AXES)}, got {self.axes!r}"
            )
        _validate_scope_and_shards(self.mixing_scope, self.data_shards)

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.input_key not in batch:
            return dict(batch)
        if self.prob <= 0.0:
            return dict(batch)

        resolved_key = require_key(key, type(self).__name__)
        x_check, _ = _as_btfc(jnp.asarray(batch[self.input_key]), self.layout)
        if self.label_mode == "event_frames" and self.label_key in batch:
            lbl_arr = jnp.asarray(batch[self.label_key])
            if lbl_arr.ndim != 3:
                raise ValueError(
                    "event_frames labels must have shape [B, T_frames, C]."
                )
            if lbl_arr.shape[1] != x_check.shape[1]:
                raise ValueError(
                    "CutMixSpec event-frame labels must match spectrogram time bins "
                    f"({lbl_arr.shape[1]} != {x_check.shape[1]})."
                )

        prepared_batch = _prepare_batch_labels(
            batch,
            label_key=self.label_key,
            label_mode=self.label_mode,
            num_classes=self.num_classes,
            label_smoothing=self.label_smoothing,
            bce_target=self.bce_target,
        )

        input_key = self.input_key
        label_key = self.label_key
        alpha = self.alpha
        prob = self.prob
        axes = self.axes
        layout = self.layout
        keep_max_lambda = self.keep_max_lambda
        label_mode = self.label_mode
        bce_target = self.bce_target

        def _mix_local(
            local_batch: dict[str, Any],
            shard_key: jax.Array,
        ) -> dict[str, Any]:
            orig = jnp.asarray(local_batch[input_key])
            x, resolved_layout = _as_btfc(orig, layout)
            b_local, time, freq, _channels = x.shape

            k_prob, k_partner, k_beta, k_time, k_freq = jax.random.split(shard_key, 5)
            apply_mix = jax.random.uniform(k_prob, (), dtype=jnp.float32) < jnp.float32(
                prob
            )
            mask = (
                jnp.asarray(local_batch["padding_mask"], dtype=jnp.bool_)
                if "padding_mask" in local_batch
                else jnp.ones((b_local,), dtype=jnp.bool_)
            )

            partners = sample_valid_partner_indices(mask, k_partner)
            lam = _sample_mix_lambdas(
                k_beta, alpha, b_local, keep_max_lambda=keep_max_lambda
            )
            time_widths, freq_widths = _cutmix_widths(time, freq, lam, axes)
            time_starts = _sample_row_starts(k_time, time, time_widths)
            freq_starts = _sample_row_starts(k_freq, freq, freq_widths)

            t_pos = jnp.arange(time, dtype=jnp.int32)[None, :]
            f_pos = jnp.arange(freq, dtype=jnp.int32)[None, :]
            time_mask = (t_pos >= time_starts[:, None]) & (
                t_pos < (time_starts + time_widths)[:, None]
            )
            freq_mask = (f_pos >= freq_starts[:, None]) & (
                f_pos < (freq_starts + freq_widths)[:, None]
            )
            cut_mask = time_mask[:, :, None] & freq_mask[:, None, :]

            mixed_btfc = jnp.where(cut_mask[:, :, :, None], x[partners], x)
            mixed_x = _restore_from_btfc(mixed_btfc, resolved_layout)

            out = dict(local_batch)
            out[input_key] = jnp.where(apply_mix, mixed_x, orig)

            if label_key in local_batch:
                lbls = jnp.asarray(local_batch[label_key], dtype=jnp.float32)
                partner_lbls = lbls[partners]
                if label_mode == "event_frames" and axes == "time":
                    mixed_lbls = jnp.where(time_mask[:, :, None], partner_lbls, lbls)
                else:
                    total_area = jnp.float32(max(time * freq, 1))
                    replaced_area = (time_widths * freq_widths).astype(jnp.float32)
                    lam_eff = jnp.where(
                        jnp.int32(time * freq) > jnp.int32(0),
                        jnp.float32(1.0) - replaced_area / total_area,
                        jnp.float32(1.0),
                    )
                    mixed_lbls = blend_prepared_labels(
                        lbls, partner_lbls, lam_eff, bce_target=bce_target
                    )
                out[label_key] = jnp.where(apply_mix, mixed_lbls, lbls)
            return out

        return apply_scoped_batch_mix(
            prepared_batch,
            resolved_key,
            op_index=0,
            mixing_scope=self.mixing_scope,
            data_shards=self.data_shards,
            mix_local_fn=_mix_local,
        )


AudioCutMixOp = AudioCutMix
AudioCutMixSpecOp = AudioCutMix


@dataclass(frozen=True)
class BatchMixStyle:
    """Mesh-agnostic, padding-mask-aware spectrogram MixStyle ``DeviceOp`` (zero collectives)."""

    alpha: float = 0.1
    prob: float = 1.0
    mix: MixStyleMode = "global"
    layout: BatchSpectrogramLayout | None = None
    eps: float = 1e-6
    mixing_scope: MixingScope = "per_device"
    data_shards: int = 1
    input_key: str = "features"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_batch"

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "alpha", _validate_positive_float(self.alpha, name="alpha")
        )
        object.__setattr__(self, "prob", _validate_probability(self.prob, name="prob"))
        object.__setattr__(self, "eps", _validate_positive_float(self.eps, name="eps"))
        if self.mix not in _VALID_MIXSTYLE_MODES:
            raise ValueError(
                f"mix must be one of {sorted(_VALID_MIXSTYLE_MODES)}, got {self.mix!r}"
            )
        _validate_scope_and_shards(self.mixing_scope, self.data_shards)

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.input_key not in batch:
            return dict(batch)
        if self.prob <= 0.0:
            return dict(batch)

        resolved_key = require_key(key, type(self).__name__)
        input_key = self.input_key
        alpha = self.alpha
        prob = self.prob
        layout = self.layout
        eps = self.eps
        stat_axes = _MIXSTYLE_STAT_AXES[self.mix]

        def _mix_local(
            local_batch: dict[str, Any],
            shard_key: jax.Array,
        ) -> dict[str, Any]:
            orig = jnp.asarray(local_batch[input_key])
            x, resolved_layout = _as_btfc(orig, layout)
            b_local = x.shape[0]
            if b_local <= 1:
                return dict(local_batch)

            k_prob, k_partner, k_beta = jax.random.split(shard_key, 3)
            apply_mix = jax.random.uniform(k_prob, (), dtype=jnp.float32) < jnp.float32(
                prob
            )
            mask = (
                jnp.asarray(local_batch["padding_mask"], dtype=jnp.bool_)
                if "padding_mask" in local_batch
                else jnp.ones((b_local,), dtype=jnp.bool_)
            )

            x_f32 = x.astype(jnp.float32)
            mean = jnp.mean(x_f32, axis=stat_axes, keepdims=True)
            var = jnp.mean(jnp.square(x_f32 - mean), axis=stat_axes, keepdims=True)
            std = jnp.sqrt(var + jnp.float32(eps))

            partners = sample_valid_partner_indices(mask, k_partner)
            partner_mean = mean[partners]
            partner_std = std[partners]

            lam = sample_beta(k_beta, alpha, shape=(b_local,)).reshape(
                (b_local, 1, 1, 1)
            )
            mixed_mean = lam * mean + (jnp.float32(1.0) - lam) * partner_mean
            mixed_std = lam * std + (jnp.float32(1.0) - lam) * partner_std
            mixed_btfc = ((x_f32 - mean) / std * mixed_std + mixed_mean).astype(x.dtype)
            mixed_x = _restore_from_btfc(mixed_btfc, resolved_layout)

            out = dict(local_batch)
            out[input_key] = jnp.where(apply_mix, mixed_x, orig)
            return out

        return apply_scoped_batch_mix(
            batch,
            resolved_key,
            op_index=0,
            mixing_scope=self.mixing_scope,
            data_shards=self.data_shards,
            mix_local_fn=_mix_local,
        )


BatchMixStyleOp = BatchMixStyle


def audio_wavmix(
    waveform: jax.Array,
    labels: jax.Array | None = None,
    *,
    key: jax.Array,
    alpha: float = 0.8,
    prob: float = 1.0,
    label_mode: LabelMixMode = "single_label",
    num_classes: int | None = None,
    label_smoothing: float = 0.0,
    bce_target: bool = False,
    input_kind: Literal["waveform", "spectrogram"] = "waveform",
    keep_max_lambda: bool = True,
    padding_mask: jax.Array | None = None,
    waveform_length: jax.Array | None = None,
    mixing_scope: MixingScope = "global",
    data_shards: int = 1,
) -> Any:
    """Functional wrapper around ``WavMix`` for direct array invocations."""
    if input_kind != "waveform":
        raise ValueError(
            "WavMix only supports waveform inputs; got input_kind != 'waveform'."
        )
    batch: dict[str, Any] = {"waveform": waveform}
    if labels is not None:
        batch["label"] = labels
    if padding_mask is not None:
        batch["padding_mask"] = padding_mask
    if waveform_length is not None:
        batch["waveform_length"] = waveform_length

    op = WavMix(
        alpha=alpha,
        prob=prob,
        label_mode=label_mode,
        num_classes=num_classes,
        label_smoothing=label_smoothing,
        bce_target=bce_target,
        keep_max_lambda=keep_max_lambda,
        mixing_scope=mixing_scope,
        data_shards=data_shards,
    )
    out = op(batch, key)
    if labels is not None:
        return out["waveform"], out["label"]
    return out["waveform"]


def audio_mixup(
    inputs: jax.Array,
    labels: jax.Array,
    *,
    key: jax.Array,
    alpha: float = 0.8,
    prob: float = 1.0,
    label_mode: LabelMixMode = "single_label",
    num_classes: int | None = None,
    label_smoothing: float = 0.0,
    bce_target: bool = False,
    keep_max_lambda: bool = True,
    padding_mask: jax.Array | None = None,
    mixing_scope: MixingScope = "global",
    data_shards: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Functional wrapper around ``AudioMixup`` for direct array invocations."""
    batch: dict[str, Any] = {"features": inputs, "label": labels}
    if padding_mask is not None:
        batch["padding_mask"] = padding_mask

    op = AudioMixup(
        alpha=alpha,
        prob=prob,
        label_mode=label_mode,
        num_classes=num_classes,
        label_smoothing=label_smoothing,
        bce_target=bce_target,
        keep_max_lambda=keep_max_lambda,
        mixing_scope=mixing_scope,
        data_shards=data_shards,
    )
    out = op(batch, key)
    return out["features"], out["label"]


def audio_cutmix_spec(
    spectrogram: jax.Array,
    labels: jax.Array,
    *,
    key: jax.Array,
    alpha: float = 1.0,
    prob: float = 1.0,
    axes: CutMixAxes = "time_frequency",
    label_mode: LabelMixMode = "single_label",
    num_classes: int | None = None,
    label_smoothing: float = 0.0,
    bce_target: bool = False,
    layout: BatchSpectrogramLayout | None = None,
    input_kind: Literal["waveform", "spectrogram"] = "spectrogram",
    keep_max_lambda: bool = True,
    padding_mask: jax.Array | None = None,
    mixing_scope: MixingScope = "global",
    data_shards: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Functional wrapper around ``AudioCutMix`` for direct array invocations."""
    if input_kind != "spectrogram":
        raise ValueError("CutMixSpec only supports spectrogram inputs.")
    batch: dict[str, Any] = {"features": spectrogram, "label": labels}
    if padding_mask is not None:
        batch["padding_mask"] = padding_mask

    op = AudioCutMix(
        alpha=alpha,
        prob=prob,
        axes=axes,
        label_mode=label_mode,
        num_classes=num_classes,
        label_smoothing=label_smoothing,
        bce_target=bce_target,
        keep_max_lambda=keep_max_lambda,
        layout=layout,
        mixing_scope=mixing_scope,
        data_shards=data_shards,
    )
    out = op(batch, key)
    return out["features"], out["label"]


def audio_batch_mixstyle(
    spectrogram: jax.Array,
    labels: jax.Array | None = None,
    *,
    key: jax.Array,
    alpha: float = 0.1,
    prob: float = 1.0,
    mix: MixStyleMode = "global",
    layout: BatchSpectrogramLayout | None = None,
    input_kind: Literal["waveform", "spectrogram"] = "spectrogram",
    padding_mask: jax.Array | None = None,
    mixing_scope: MixingScope = "global",
    data_shards: int = 1,
) -> Any:
    """Functional wrapper around ``BatchMixStyle`` for direct array invocations."""
    if input_kind != "spectrogram":
        raise ValueError("Batch MixStyle only supports spectrogram inputs.")
    batch: dict[str, Any] = {"features": spectrogram}
    if padding_mask is not None:
        batch["padding_mask"] = padding_mask

    op = BatchMixStyle(
        alpha=alpha,
        prob=prob,
        mix=mix,
        layout=layout,
        mixing_scope=mixing_scope,
        data_shards=data_shards,
    )
    out = op(batch, key)
    if labels is not None:
        return out["features"], labels
    return out["features"]


def mixstyle(
    spectrogram: jax.Array,
    *,
    key: jax.Array,
    alpha: float = 0.1,
    prob: float = 1.0,
    layout: BatchSpectrogramLayout | None = None,
    padding_mask: jax.Array | None = None,
) -> jax.Array:
    """Apply global MixStyle across a spectrogram batch using ``sample_beta``."""
    return audio_batch_mixstyle(
        spectrogram,
        key=key,
        alpha=alpha,
        prob=prob,
        mix="global",
        layout=layout,
        padding_mask=padding_mask,
    )


def frequency_mixstyle(
    spectrogram: jax.Array,
    *,
    key: jax.Array,
    alpha: float = 0.1,
    prob: float = 1.0,
    layout: BatchSpectrogramLayout | None = None,
    padding_mask: jax.Array | None = None,
) -> jax.Array:
    """Apply frequency-wise MixStyle across a spectrogram batch using ``sample_beta``."""
    return audio_batch_mixstyle(
        spectrogram,
        key=key,
        alpha=alpha,
        prob=prob,
        mix="frequency",
        layout=layout,
        padding_mask=padding_mask,
    )


wavmix = audio_wavmix
mixup = audio_mixup
cutmix_spec = audio_cutmix_spec
batch_mixstyle = audio_batch_mixstyle


__all__ = [
    "AudioCutMix",
    "AudioCutMixOp",
    "AudioCutMixSpecOp",
    "AudioMixup",
    "AudioMixupOp",
    "BatchMixStyle",
    "BatchMixStyleOp",
    "CutMixAxes",
    "MixStyleMode",
    "WavMix",
    "WavMixOp",
    "audio_batch_mixstyle",
    "audio_cutmix_spec",
    "audio_mixup",
    "audio_wavmix",
    "batch_mixstyle",
    "cutmix_spec",
    "frequency_mixstyle",
    "mixstyle",
    "mixup",
    "wavmix",
]
