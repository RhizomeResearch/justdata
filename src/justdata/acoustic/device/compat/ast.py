"""Pure-JAX AST device ops: waveform mixup, fbank, pad/crop, SpecAugment, norm, noise+roll."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import dataclasses
import json
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

from justdata.acoustic.device.frontends.ast import ast_kaldi_fbank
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

AST_MIX_WAVEFORM: str = "ast_mix_waveform"
AST_MIX_LABEL: str = "ast_mix_label"
AST_MIX_LAMBDA: str = "ast_mix_lambda"


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Mapping):
        return {
            str(k): _to_plain_dict(v)
            if (
                isinstance(v, Mapping)
                or (dataclasses.is_dataclass(v) and not isinstance(v, type))
            )
            else v
            for k, v in obj.items()
        }
    raise TypeError(f"Expected a FrontendConfig or mapping, got {type(obj).__name__}.")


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


def ast_waveform_buffer_length(
    input_duration: float,
    sample_rate: int,
    target_length: int,
    *,
    hop_length: int = 160,
    win_length: int = 400,
) -> int:
    """Static waveform buffer length ``T`` covering all ``target_length`` Kaldi frames."""
    return max(
        int(round(input_duration * sample_rate)),
        (target_length - 1) * hop_length + win_length,
    )


def ast_pad_or_crop_fbank(fbank: jax.Array, target_length: int) -> jax.Array:
    """Right-pad with zeros or front-crop ``[T, F, C]`` AST fbank to ``target_length``."""
    arr = jnp.asarray(fbank)
    current = arr.shape[0]
    if current >= target_length:
        return arr[:target_length]
    return jnp.pad(
        arr,
        ((0, target_length - current), (0, 0), (0, 0)),
        mode="constant",
    )


def ast_normalize_fbank(fbank: jax.Array, mean: float, std: float) -> jax.Array:
    """Normalize AST fbank via ``(fbank - mean) / (std * 2.0)`` without epsilon."""
    arr = jnp.asarray(fbank, dtype=jnp.float32)
    return (arr - jnp.float32(mean)) / (jnp.float32(std) * jnp.float32(2.0))


def _sample_mask_span(
    axis_size: int,
    max_width: int,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    width_key, start_key = jax.random.split(key, 2)
    limit = min(max_width, axis_size)
    if limit <= 0:
        return jnp.int32(0), jnp.int32(0)
    width = jax.random.randint(width_key, (), 0, limit, dtype=jnp.int32)
    max_start = jnp.maximum(jnp.int32(axis_size) - width, jnp.int32(0))
    span = max_start + jnp.int32(1)
    u = jax.random.uniform(start_key, (), dtype=jnp.float32)
    start = jnp.clip(
        jnp.floor(u * span.astype(jnp.float32)).astype(jnp.int32),
        jnp.int32(0),
        max_start,
    )
    return start, width


def ast_frequency_mask(
    fbank: jax.Array,
    *,
    max_width: int,
    key: jax.Array | None = None,
    start: int | jax.Array | None = None,
    width: int | jax.Array | None = None,
) -> jax.Array:
    """Zero-mask a contiguous frequency span on ``[T, F, C]`` AST fbank."""
    arr = jnp.asarray(fbank)
    if max_width <= 0:
        return arr
    freq = arr.shape[1]
    if start is None or width is None:
        if key is None:
            raise ValueError("key is required when start/width are not specified")
        sampled_start, sampled_width = _sample_mask_span(freq, max_width, key)
    else:
        sampled_start = jnp.asarray(start, dtype=jnp.int32)
        sampled_width = jnp.asarray(width, dtype=jnp.int32)
    positions = jnp.arange(freq, dtype=jnp.int32)
    mask = (positions >= sampled_start) & (positions < sampled_start + sampled_width)
    return jnp.where(mask[None, :, None], jnp.zeros((), dtype=arr.dtype), arr)


def ast_time_mask(
    fbank: jax.Array,
    *,
    max_width: int,
    key: jax.Array | None = None,
    start: int | jax.Array | None = None,
    width: int | jax.Array | None = None,
) -> jax.Array:
    """Zero-mask a contiguous time span on ``[T, F, C]`` AST fbank."""
    arr = jnp.asarray(fbank)
    if max_width <= 0:
        return arr
    time = arr.shape[0]
    if start is None or width is None:
        if key is None:
            raise ValueError("key is required when start/width are not specified")
        sampled_start, sampled_width = _sample_mask_span(time, max_width, key)
    else:
        sampled_start = jnp.asarray(start, dtype=jnp.int32)
        sampled_width = jnp.asarray(width, dtype=jnp.int32)
    positions = jnp.arange(time, dtype=jnp.int32)
    mask = (positions >= sampled_start) & (positions < sampled_start + sampled_width)
    return jnp.where(mask[:, None, None], jnp.zeros((), dtype=arr.dtype), arr)


def ast_specaugment(
    fbank: jax.Array,
    *,
    freqm: int,
    timem: int,
    key: jax.Array,
) -> jax.Array:
    """Apply AST frequency masking followed by time masking to ``[T, F, C]`` fbank."""
    freq_key, time_key = jax.random.split(key, 2)
    masked = ast_frequency_mask(fbank, max_width=freqm, key=freq_key)
    return ast_time_mask(masked, max_width=timem, key=time_key)


def ast_add_noise_and_roll(
    fbank: jax.Array,
    *,
    key: jax.Array | None = None,
    noise_scale: float | jax.Array | None = None,
    roll_shift: int | jax.Array | None = None,
) -> jax.Array:
    """Add uniform spectrogram noise and circularly roll ``[T, F, C]`` AST fbank along time."""
    arr = jnp.asarray(fbank)
    if key is not None:
        scale_key, noise_key, roll_key = jax.random.split(key, 3)
    else:
        scale_key = noise_key = roll_key = None

    if noise_scale is None:
        if scale_key is None:
            raise ValueError("key is required when noise_scale is None")
        scale = jax.random.uniform(
            scale_key, (), minval=0.0, maxval=0.1, dtype=jnp.float32
        )
    else:
        scale = jnp.asarray(noise_scale, dtype=jnp.float32)

    if noise_key is not None:
        noise = jax.random.uniform(noise_key, arr.shape, dtype=jnp.float32)
        arr = arr + (noise * scale).astype(arr.dtype)
    elif noise_scale is None:
        raise ValueError("key is required to sample noise")

    if roll_shift is None:
        if roll_key is None:
            raise ValueError("key is required when roll_shift is None")
        shift = jax.random.randint(roll_key, (), -10, 10, dtype=jnp.int32)
    else:
        shift = jnp.asarray(roll_shift, dtype=jnp.int32)

    return jnp.roll(arr, shift=shift, axis=0)


def _masked_zero_mean(waveform: jax.Array, length: jax.Array) -> jax.Array:
    buffer_len = waveform.shape[0]
    wf_len = jnp.clip(
        jnp.asarray(length, dtype=jnp.int32), jnp.int32(0), jnp.int32(buffer_len)
    )
    mask = (jnp.arange(buffer_len, dtype=jnp.int32) < wf_len)[:, None]
    count = (jnp.maximum(wf_len, jnp.int32(1)) * jnp.int32(waveform.shape[1])).astype(
        jnp.float32
    )
    mean = jnp.sum(jnp.where(mask, waveform, jnp.float32(0.0))) / count
    return jnp.where(mask, waveform - mean, jnp.float32(0.0))


def ast_mix_waveforms(
    waveform: jax.Array,
    partner_waveform: jax.Array,
    mix_lambda: jax.Array | float,
    *,
    waveform_length: jax.Array | int | None = None,
    partner_length: jax.Array | int | None = None,
) -> jax.Array:
    """AST waveform mix preserving primary ``len_a`` span and masked zero-mean subtraction.

    Subtracts each clip's valid-span mean before mixing, pads/crops partner to the
    primary clip's valid span ``[0, len_a)``, linearly mixes, and subtracts the valid
    primary-span mean after mixing while keeping tail samples ``>= len_a`` strictly ``0.0``.
    """
    wf = jnp.asarray(waveform, dtype=jnp.float32)
    if wf.ndim == 1:
        wf = wf[:, None]
    pt = jnp.asarray(partner_waveform, dtype=jnp.float32)
    if pt.ndim == 1:
        pt = pt[:, None]

    target_buf = wf.shape[0]
    if pt.shape[0] < target_buf:
        pt = jnp.pad(pt, ((0, target_buf - pt.shape[0]), (0, 0)), mode="constant")
    elif pt.shape[0] > target_buf:
        pt = pt[:target_buf]

    len_a = (
        jnp.int32(target_buf)
        if waveform_length is None
        else jnp.clip(
            jnp.asarray(waveform_length, dtype=jnp.int32),
            jnp.int32(0),
            jnp.int32(target_buf),
        )
    )
    len_b = (
        jnp.int32(min(partner_waveform.shape[0], target_buf))
        if partner_length is None
        else jnp.clip(
            jnp.asarray(partner_length, dtype=jnp.int32),
            jnp.int32(0),
            jnp.int32(target_buf),
        )
    )

    wf_centered = _masked_zero_mean(wf, len_a)
    pt_centered = _masked_zero_mean(pt, len_b)

    primary_mask = (jnp.arange(target_buf, dtype=jnp.int32) < len_a)[:, None]
    pt_aligned = jnp.where(primary_mask, pt_centered, jnp.float32(0.0))

    lam = jnp.asarray(mix_lambda, dtype=jnp.float32)
    mixed = lam * wf_centered + (jnp.float32(1.0) - lam) * pt_aligned
    return _masked_zero_mean(mixed, len_a)


@dataclass(frozen=True)
class ASTMixWaveformsOp:
    """Pre-STFT scoped AST waveform mixup ``DeviceOp`` (zero cross-device collectives).

    - When explicit partner keys (``ast_mix_waveform``) are present in the batch,
      mixes each example with its explicit partner while preserving primary ``waveform_length``.
    - Otherwise applies shard-local/global scoped batch mixing via ``apply_scoped_batch_mix``,
      ``sample_valid_partner_indices``, and ``sample_beta``,
      preserving primary ``waveform_length`` and honoring ``padding_mask``.
    """

    mixup_prob: float = 0.5
    alpha: float = 10.0
    label_mode: LabelMixMode = "multi_label"
    num_classes: int | None = None
    label_smoothing: float = 0.0
    bce_target: bool = False
    mixing_scope: MixingScope = "per_device"
    data_shards: int = 1
    waveform_key: str = "waveform"
    waveform_length_key: str = "waveform_length"
    label_key: str = "label"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_batch"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.mixup_prob, bool)
            or not isinstance(self.mixup_prob, (int, float))
            or not math.isfinite(self.mixup_prob)
            or not (0.0 <= float(self.mixup_prob) <= 1.0)
        ):
            raise ValueError(
                f"mixup_prob must be a finite float in [0, 1], got {self.mixup_prob!r}."
            )
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, (int, float))
            or not math.isfinite(self.alpha)
            or float(self.alpha) <= 0.0
        ):
            raise ValueError(f"alpha must be > 0, got {self.alpha!r}.")
        if self.mixing_scope not in ("per_device", "global"):
            raise ValueError(
                f"Unsupported mixing_scope: {self.mixing_scope!r}; expected 'per_device' or 'global'."
            )
        if (
            isinstance(self.data_shards, bool)
            or not isinstance(self.data_shards, int)
            or self.data_shards < 1
        ):
            raise ValueError(
                f"data_shards must be a positive int, got {self.data_shards!r}."
            )
        object.__setattr__(self, "mixup_prob", float(self.mixup_prob))
        object.__setattr__(self, "alpha", float(self.alpha))

    def _prepare_batch_labels(self, batch: dict[str, Any]) -> dict[str, Any]:
        if self.label_key not in batch:
            return dict(batch)
        raw_labels = jnp.asarray(batch[self.label_key])
        was_sparse = is_sparse_int_labels(raw_labels, self.num_classes)
        prepared = prepare_labels_for_mixing(
            raw_labels,
            label_mode=self.label_mode,
            num_classes=self.num_classes,
            label_smoothing=self.label_smoothing
            if self.label_mode == "single_label"
            else 0.0,
            bce_target=self.bce_target,
        )
        if "padding_mask" in batch:
            mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
            broadcast = (mask.shape[0],) + (1,) * (prepared.ndim - 1)
            if was_sparse:
                prepared = jnp.where(
                    mask.reshape(broadcast), prepared, jnp.zeros_like(prepared)
                )
            elif (
                raw_labels.shape == prepared.shape
                and raw_labels.dtype == prepared.dtype
            ):
                prepared = jnp.where(mask.reshape(broadcast), prepared, raw_labels)
        out = dict(batch)
        out[self.label_key] = prepared
        return out

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.waveform_key not in batch:
            return dict(batch)

        wf_key = self.waveform_key
        len_key = self.waveform_length_key
        lbl_key = self.label_key

        # Explicit partner path (preserves v1 AST_MIX_WAVEFORM / AST_MIX_LABEL / AST_MIX_LAMBDA contract).
        if AST_MIX_WAVEFORM in batch:
            wf = jnp.asarray(batch[wf_key], dtype=jnp.float32)
            partner_wf = jnp.asarray(batch[AST_MIX_WAVEFORM], dtype=jnp.float32)
            squeeze_channel = wf.ndim == 2
            b_size = wf.shape[0]
            if AST_MIX_LAMBDA in batch and batch[AST_MIX_LAMBDA] is not None:
                lam = jnp.broadcast_to(
                    jnp.asarray(batch[AST_MIX_LAMBDA], dtype=jnp.float32),
                    (b_size,),
                )
            else:
                resolved_key = require_key(key, type(self).__name__)
                lam = sample_beta(resolved_key, self.alpha, shape=(b_size,))

            wf_lens = batch.get(len_key)
            if wf_lens is not None:
                lens_arr = jnp.asarray(wf_lens, dtype=jnp.int32)
                mixed_wf = jax.vmap(
                    lambda a, b, l_val, ln: ast_mix_waveforms(
                        a, b, l_val, waveform_length=ln
                    )
                )(wf, partner_wf, lam, lens_arr)
            else:
                mixed_wf = jax.vmap(ast_mix_waveforms)(wf, partner_wf, lam)

            if squeeze_channel:
                mixed_wf = jnp.squeeze(mixed_wf, axis=-1)

            out = self._prepare_batch_labels(batch)
            if "padding_mask" in batch:
                mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
                bcast = (mask.shape[0],) + (1,) * (wf.ndim - 1)
                mixed_wf = jnp.where(mask.reshape(bcast), mixed_wf, wf)
            out[wf_key] = mixed_wf

            if lbl_key in out and AST_MIX_LABEL in batch:
                partner_lbl = prepare_labels_for_mixing(
                    jnp.asarray(batch[AST_MIX_LABEL]),
                    label_mode=self.label_mode,
                    num_classes=self.num_classes,
                    label_smoothing=self.label_smoothing
                    if self.label_mode == "single_label"
                    else 0.0,
                    bce_target=self.bce_target,
                )
                blended = blend_prepared_labels(
                    out[lbl_key], partner_lbl, lam, bce_target=self.bce_target
                )
                if "padding_mask" in batch:
                    mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
                    bcast_l = (mask.shape[0],) + (1,) * (blended.ndim - 1)
                    blended = jnp.where(mask.reshape(bcast_l), blended, out[lbl_key])
                out[lbl_key] = blended
            return out

        if self.mixup_prob <= 0.0:
            return self._prepare_batch_labels(batch)

        resolved_key = require_key(key, type(self).__name__)
        prepared_batch = self._prepare_batch_labels(batch)
        mixup_prob = self.mixup_prob
        alpha = self.alpha
        bce_target = self.bce_target

        def _mix_local(
            local_batch: dict[str, Any],
            shard_key: jax.Array,
        ) -> dict[str, Any]:
            wf = jnp.asarray(local_batch[wf_key], dtype=jnp.float32)
            if wf.ndim not in (2, 3):
                raise ValueError(
                    f"ASTMixWaveformsOp expects waveform shape [B, T] or [B, T, C], got {wf.shape}."
                )
            squeeze_channel = wf.ndim == 2
            b_local = wf.shape[0]
            k_prob, k_partner, k_beta = jax.random.split(shard_key, 3)

            if "padding_mask" in local_batch:
                mask = jnp.asarray(local_batch["padding_mask"], dtype=jnp.bool_)
            else:
                mask = jnp.ones((b_local,), dtype=jnp.bool_)

            partners = sample_valid_partner_indices(mask, k_partner)
            do_mix = jax.random.uniform(
                k_prob, shape=(b_local,), dtype=jnp.float32
            ) < jnp.float32(mixup_prob)
            lam = sample_beta(k_beta, alpha, shape=(b_local,))

            partner_wf = wf[partners]
            if len_key in local_batch:
                len_a = jnp.asarray(local_batch[len_key], dtype=jnp.int32)
                len_b = len_a[partners]
                mixed_cand = jax.vmap(
                    lambda a, b, l_val, la, lb: ast_mix_waveforms(
                        a, b, l_val, waveform_length=la, partner_length=lb
                    )
                )(wf, partner_wf, lam, len_a, len_b)
            else:
                mixed_cand = jax.vmap(ast_mix_waveforms)(wf, partner_wf, lam)

            if squeeze_channel:
                mixed_cand = jnp.squeeze(mixed_cand, axis=-1)

            wf_bcast = (b_local,) + (1,) * (wf.ndim - 1)
            out_wf = jnp.where(do_mix.reshape(wf_bcast), mixed_cand, wf)

            out_local = dict(local_batch)
            out_local[wf_key] = out_wf

            if lbl_key in local_batch:
                lbls = jnp.asarray(local_batch[lbl_key], dtype=jnp.float32)
                partner_lbls = lbls[partners]
                blended_lbls = blend_prepared_labels(
                    lbls, partner_lbls, lam, bce_target=bce_target
                )
                lbl_bcast = (b_local,) + (1,) * (lbls.ndim - 1)
                out_local[lbl_key] = jnp.where(
                    do_mix.reshape(lbl_bcast), blended_lbls, lbls
                )
            return out_local

        return apply_scoped_batch_mix(
            prepared_batch,
            resolved_key,
            op_index=0,
            mixing_scope=self.mixing_scope,
            data_shards=self.data_shards,
            mix_local_fn=_mix_local,
        )


@dataclass(frozen=True)
class ASTKaldiFbankOp:
    """Deterministic per-sample AST Kaldi fbank ``DeviceOp`` (pre-pad/crop)."""

    frontend: Any
    waveform_key: str = "waveform"
    waveform_length_key: str = "waveform_length"
    output_key: str = "features"
    has_view_axis: bool = False
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        plain = _to_plain_dict(self.frontend)
        if plain.get("stft") is None or plain.get("mel") is None:
            raise ValueError("ASTKaldiFbankOp requires STFT and mel configs")
        object.__setattr__(self, "frontend", plain)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frontend": self.frontend,
            "waveform_key": self.waveform_key,
            "waveform_length_key": self.waveform_length_key,
            "output_key": self.output_key,
            "has_view_axis": self.has_view_axis,
        }

    def __hash__(self) -> int:
        return hash(
            (
                json.dumps(self.frontend, sort_keys=True, separators=(",", ":")),
                self.waveform_key,
                self.waveform_length_key,
                self.output_key,
                self.has_view_axis,
                self.cutpoint,
                self.scope,
                self.is_stochastic,
            )
        )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.waveform_key not in batch:
            return dict(batch)

        wf = jnp.asarray(batch[self.waveform_key], dtype=jnp.float32)
        wf_len = batch.get(self.waveform_length_key)
        cfg = self.frontend

        if self.has_view_axis or wf.ndim == 4:
            if wf.ndim not in (3, 4):
                raise ValueError(
                    "Multi-view ASTKaldiFbankOp expects waveform shape "
                    f"[B, V, T] or [B, V, T, C], got {wf.shape}."
                )
            if wf_len is None:
                features = jax.vmap(jax.vmap(lambda x: ast_kaldi_fbank(x, cfg)))(wf)
            else:
                len_arr = jnp.asarray(wf_len, dtype=jnp.int32)
                if len_arr.ndim == 2:
                    features = jax.vmap(
                        jax.vmap(
                            lambda x, ln: ast_kaldi_fbank(x, cfg, waveform_length=ln)
                        )
                    )(wf, len_arr)
                elif len_arr.ndim == 1:
                    features = jax.vmap(
                        lambda views, ln: jax.vmap(
                            lambda x: ast_kaldi_fbank(x, cfg, waveform_length=ln)
                        )(views)
                    )(wf, len_arr)
                else:
                    raise ValueError(
                        f"Unsupported waveform_length shape {len_arr.shape} for multi-view AST."
                    )
        elif wf.ndim in (2, 3):
            if wf_len is None:
                features = jax.vmap(lambda x: ast_kaldi_fbank(x, cfg))(wf)
            else:
                len_arr = jnp.asarray(wf_len, dtype=jnp.int32)
                features = jax.vmap(
                    lambda x, ln: ast_kaldi_fbank(x, cfg, waveform_length=ln)
                )(wf, len_arr)
        else:
            raise ValueError(
                "ASTKaldiFbankOp expects waveform shape [B, T], [B, T, C], "
                f"[B, V, T], or [B, V, T, C], got {wf.shape}."
            )

        out = dict(batch)
        out[self.output_key] = features
        return out


@dataclass(frozen=True)
class ASTPadOrCropFbankOp:
    """Deterministic AST fbank right-pad/front-crop ``DeviceOp`` tagged with ``device_frontend``."""

    target_length: int
    feature_key: str = "features"
    cutpoint: str | None = "device_frontend"

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.target_length, bool)
            or not isinstance(self.target_length, int)
            or self.target_length <= 0
        ):
            raise ValueError(
                f"target_length must be a positive int, got {self.target_length!r}."
            )

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.feature_key not in batch:
            return dict(batch)

        arr = jnp.asarray(batch[self.feature_key])
        target = self.target_length
        if arr.ndim == 4:
            padded = jax.vmap(lambda x: ast_pad_or_crop_fbank(x, target))(arr)
        elif arr.ndim == 5:
            padded = jax.vmap(jax.vmap(lambda x: ast_pad_or_crop_fbank(x, target)))(arr)
        else:
            raise ValueError(
                "ASTPadOrCropFbankOp expects shape [B, T, F, C] or [B, V, T, F, C], "
                f"got {arr.shape}."
            )
        out = dict(batch)
        out[self.feature_key] = padded
        return out


@dataclass(frozen=True)
class ASTSpecAugmentOp:
    """Per-sample AST SpecAugment ``DeviceOp`` (frequency + time zero-masking)."""

    freqm: int = 0
    timem: int = 0
    feature_key: str = "features"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.freqm, bool) or self.freqm < 0:
            raise ValueError(f"freqm must be non-negative, got {self.freqm!r}.")
        if isinstance(self.timem, bool) or self.timem < 0:
            raise ValueError(f"timem must be non-negative, got {self.timem!r}.")

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.feature_key not in batch:
            return dict(batch)
        arr = jnp.asarray(batch[self.feature_key])
        if self.freqm == 0 and self.timem == 0:
            return dict(batch)
        sample_keys = _resolve_sample_keys(key, arr.shape[0], type(self).__name__)
        freqm = self.freqm
        timem = self.timem
        augmented = jax.vmap(
            lambda x, k: ast_specaugment(x, freqm=freqm, timem=timem, key=k)
        )(arr, sample_keys)
        if "padding_mask" in batch:
            mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
            bcast = (mask.shape[0],) + (1,) * (arr.ndim - 1)
            augmented = jnp.where(mask.reshape(bcast), augmented, arr)
        out = dict(batch)
        out[self.feature_key] = augmented
        return out


@dataclass(frozen=True)
class ASTNormalizeFbankOp:
    """Deterministic AST normalization ``DeviceOp``: ``(x - mean) / (std * 2.0)``."""

    mean: float = -4.2677393
    std: float = 4.5689974
    feature_key: str = "features"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.std, bool)
            or not isinstance(self.std, (int, float))
            or not math.isfinite(self.std)
            or float(self.std) <= 0.0
        ):
            raise ValueError(f"AST std must be positive and finite, got {self.std!r}.")
        if (
            isinstance(self.mean, bool)
            or not isinstance(self.mean, (int, float))
            or not math.isfinite(self.mean)
        ):
            raise ValueError(f"AST mean must be finite, got {self.mean!r}.")
        object.__setattr__(self, "mean", float(self.mean))
        object.__setattr__(self, "std", float(self.std))

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.feature_key not in batch:
            return dict(batch)
        arr = jnp.asarray(batch[self.feature_key], dtype=jnp.float32)
        out = dict(batch)
        out[self.feature_key] = ast_normalize_fbank(arr, self.mean, self.std)
        return out


@dataclass(frozen=True)
class ASTAddNoiseAndRollOp:
    """Per-sample AST uniform spectrogram noise + circular time roll ``DeviceOp``."""

    feature_key: str = "features"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = True

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        if self.feature_key not in batch:
            return dict(batch)
        arr = jnp.asarray(batch[self.feature_key])
        sample_keys = _resolve_sample_keys(key, arr.shape[0], type(self).__name__)
        augmented = jax.vmap(lambda x, k: ast_add_noise_and_roll(x, key=k))(
            arr, sample_keys
        )
        if "padding_mask" in batch:
            mask = jnp.asarray(batch["padding_mask"], dtype=jnp.bool_)
            bcast = (mask.shape[0],) + (1,) * (arr.ndim - 1)
            augmented = jnp.where(mask.reshape(bcast), augmented, arr)
        out = dict(batch)
        out[self.feature_key] = augmented
        return out


__all__ = [
    "AST_MIX_LABEL",
    "AST_MIX_LAMBDA",
    "AST_MIX_WAVEFORM",
    "ASTAddNoiseAndRollOp",
    "ASTKaldiFbankOp",
    "ASTMixWaveformsOp",
    "ASTNormalizeFbankOp",
    "ASTPadOrCropFbankOp",
    "ASTSpecAugmentOp",
    "ast_add_noise_and_roll",
    "ast_frequency_mask",
    "ast_kaldi_fbank",
    "ast_mix_waveforms",
    "ast_normalize_fbank",
    "ast_pad_or_crop_fbank",
    "ast_specaugment",
    "ast_time_mask",
    "ast_waveform_buffer_length",
]
