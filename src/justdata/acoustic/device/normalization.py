"""Pure-JAX acoustic feature normalization functions and DeviceOp."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

FeatureNormKind = Literal[
    "none",
    "dataset_mean_std",
    "per_clip_mean_std",
    "per_frequency_mean_std",
    "kaldi_cmvn",
    "checkpoint_mean_std",
    "affine",
]

_VALID_NORM_KINDS: frozenset[str] = frozenset(
    {
        "none",
        "dataset_mean_std",
        "per_clip_mean_std",
        "per_frequency_mean_std",
        "kaldi_cmvn",
        "checkpoint_mean_std",
        "affine",
    }
)

_AXES_BY_RANK: dict[int, dict[str, int]] = {
    2: {"time": 0, "channel": 1},
    3: {"time": 0, "frequency": 1, "channel": 2},
}


def _get_field(config: Any, name: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _normalize_optional_stat(
    value: Any,
    field_name: str,
    *,
    allow_scalar: bool,
) -> tuple[float, ...] | float | str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must not be a bool.")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"{field_name} must be finite, got {value!r}.")
        return fval if allow_scalar else (fval,)
    if isinstance(value, (tuple, list)):
        out: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(
                    f"{field_name} entries must be finite floats, got {item!r}."
                )
            fval = float(item)
            if not math.isfinite(fval):
                raise ValueError(
                    f"{field_name} entries must be finite floats, got {item!r}."
                )
            out.append(fval)
        return tuple(out)
    raise ValueError(
        f"{field_name} must be a float, tuple of floats, or None; got {type(value).__name__}."
    )


def _normalize_axes(axes: Any) -> tuple[str, ...]:
    if axes is None:
        return ()
    if isinstance(axes, (str, bytes)):
        raise ValueError("axes must be a sequence of axis names, not a string.")
    return tuple(str(a) for a in axes)


def _parse_norm_config(
    config: Any,
) -> tuple[
    str,
    tuple[float, ...] | float | str | None,
    tuple[float, ...] | float | str | None,
    tuple[float, ...] | float | None,
    tuple[float, ...] | float | None,
    tuple[str, ...],
    float,
]:
    kind = str(_get_field(config, "kind", "none"))
    if kind not in _VALID_NORM_KINDS:
        raise ValueError(f"Unknown feature normalization kind: {kind!r}")
    mean = _normalize_optional_stat(
        _get_field(config, "mean", None), "mean", allow_scalar=True
    )
    std = _normalize_optional_stat(
        _get_field(config, "std", None), "std", allow_scalar=True
    )
    raw_scale = _normalize_optional_stat(
        _get_field(config, "scale", None), "scale", allow_scalar=True
    )
    raw_bias = _normalize_optional_stat(
        _get_field(config, "bias", None), "bias", allow_scalar=True
    )
    if isinstance(raw_scale, str) or isinstance(raw_bias, str):
        raise ValueError("scale and bias must be numeric scalars or tuples, not str.")
    axes = _normalize_axes(_get_field(config, "axes", ()))
    eps = float(_get_field(config, "eps", 1e-6))
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be positive and finite, got {eps!r}.")
    return kind, mean, std, raw_scale, raw_bias, axes, eps


def _rank(x: jax.Array) -> int:
    if x.ndim not in _AXES_BY_RANK:
        raise ValueError("Feature normalization expects rank-2 or rank-3 tensors")
    return x.ndim


def _axes_from_names(x: jax.Array, names: tuple[str, ...]) -> tuple[int, ...]:
    rank = _rank(x)
    if not names:
        return tuple(range(rank))
    axes: list[int] = []
    for name in names:
        if name not in _AXES_BY_RANK[rank]:
            raise ValueError(
                f"Unknown normalization axis {name!r} for rank-{rank} tensor"
            )
        axes.append(_AXES_BY_RANK[rank][name])
    return tuple(axes)


def _as_float_array(value: Any, field_name: str) -> jax.Array:
    if isinstance(value, str):
        raise ValueError(
            f"{field_name} path references are not loaded by the built-in normalizer"
        )
    return jnp.asarray(value, dtype=jnp.float32)


def _broadcast_vector(
    x: jax.Array, values: tuple[float, ...], field_name: str
) -> jax.Array:
    rank = _rank(x)
    arr = _as_float_array(values, field_name)
    length = len(values)

    if length == 1:
        return arr.reshape((1,) * rank)

    if rank == 2:
        channels = x.shape[1]
        if length != channels:
            raise ValueError(
                f"{field_name} length {length} does not match channel dimension {channels}"
            )
        return arr.reshape((1, length))

    frequency, channels = x.shape[1], x.shape[2]
    if length == frequency:
        return arr.reshape((1, length, 1))
    if length == channels:
        return arr.reshape((1, 1, length))
    raise ValueError(
        f"{field_name} length {length} must match {frequency} or {channels}"
    )


def _broadcast_stat(
    x: jax.Array,
    value: tuple[float, ...] | float | str | None,
    field_name: str,
    default: float,
) -> jax.Array:
    if value is None:
        return jnp.float32(default)
    if isinstance(value, (int, float)):
        return jnp.float32(value)
    if isinstance(value, tuple):
        return _broadcast_vector(x, value, field_name)
    return _as_float_array(value, field_name)


def _mean_std(x: jax.Array, axes: tuple[int, ...], eps: float) -> jax.Array:
    mean = jnp.mean(x, axis=axes, keepdims=True)
    variance = jnp.mean(jnp.square(x - mean), axis=axes, keepdims=True)
    return (x - mean) / jnp.sqrt(variance + jnp.float32(eps))


def normalize_none(x: jax.Array, config: Any = None) -> jax.Array:
    """Return ``x`` as a JAX array without modifying values."""
    del config
    return jnp.asarray(x)


def normalize_dataset_mean_std(x: jax.Array, config: Any = None) -> jax.Array:
    """Standardize ``x`` using fixed dataset ``mean`` and ``std``."""
    _, mean_val, std_val, _, _, _, eps = _parse_norm_config(config)
    arr = jnp.asarray(x, dtype=jnp.float32)
    mean = _broadcast_stat(arr, mean_val, "mean", 0.0)
    std = _broadcast_stat(arr, std_val, "std", 1.0)
    return (arr - mean) / (std + jnp.float32(eps))


def normalize_checkpoint_mean_std(x: jax.Array, config: Any = None) -> jax.Array:
    """Standardize ``x`` using fixed checkpoint ``mean`` and ``std``."""
    return normalize_dataset_mean_std(x, config)


def normalize_per_clip_mean_std(x: jax.Array, config: Any = None) -> jax.Array:
    """Standardize each clip independently over configured axes (default all axes)."""
    _, _, _, _, _, axes, eps = _parse_norm_config(config)
    arr = jnp.asarray(x, dtype=jnp.float32)
    return _mean_std(arr, _axes_from_names(arr, axes), eps)


def normalize_per_frequency_mean_std(x: jax.Array, config: Any = None) -> jax.Array:
    """Standardize each frequency bin independently along the time axis."""
    _, _, _, _, _, _, eps = _parse_norm_config(config)
    arr = jnp.asarray(x, dtype=jnp.float32)
    _rank(arr)
    return _mean_std(arr, (0,), eps)


def normalize_kaldi_cmvn(x: jax.Array, config: Any = None) -> jax.Array:
    """Apply Kaldi-style utterance cepstral mean and variance normalization."""
    _, _, _, _, _, axes, eps = _parse_norm_config(config)
    arr = jnp.asarray(x, dtype=jnp.float32)
    resolved_axes = _axes_from_names(arr, axes or ("time",))
    return _mean_std(arr, resolved_axes, eps)


def normalize_affine(x: jax.Array, config: Any = None) -> jax.Array:
    """Apply elementwise affine transform ``x * scale + bias``."""
    _, _, _, scale_val, bias_val, _, _ = _parse_norm_config(config)
    arr = jnp.asarray(x, dtype=jnp.float32)
    scale = _broadcast_stat(arr, scale_val, "scale", 1.0)
    bias = _broadcast_stat(arr, bias_val, "bias", 0.0)
    return arr * scale + bias


_NORMALIZERS: dict[str, Callable[[jax.Array, Any], jax.Array]] = {
    "none": normalize_none,
    "dataset_mean_std": normalize_dataset_mean_std,
    "checkpoint_mean_std": normalize_checkpoint_mean_std,
    "per_clip_mean_std": normalize_per_clip_mean_std,
    "per_frequency_mean_std": normalize_per_frequency_mean_std,
    "kaldi_cmvn": normalize_kaldi_cmvn,
    "affine": normalize_affine,
}


def apply_feature_normalization(x: jax.Array, config: Any) -> jax.Array:
    """Apply configured pure-JAX normalization to unbatched ``[T, C]`` or ``[T, F, C]``."""
    kind = str(_get_field(config, "kind", "none"))
    if kind not in _NORMALIZERS:
        raise ValueError(f"Unknown feature normalization kind: {kind!r}")
    return _NORMALIZERS[kind](x, config)


@dataclass(frozen=True)
class FeatureNormalizationOp:
    """Deterministic per-sample acoustic feature normalization ``DeviceOp``."""

    kind: str = "none"
    mean: tuple[float, ...] | float | None = None
    std: tuple[float, ...] | float | None = None
    scale: tuple[float, ...] | float | None = None
    bias: tuple[float, ...] | float | None = None
    axes: tuple[str, ...] = ()
    eps: float = 1e-6
    feature_key: str = "features"
    output_kind: Literal["waveform", "features"] = "features"
    cutpoint: str | None = None

    scope: Literal["per_sample", "per_batch"] = "per_sample"
    is_stochastic: bool = False

    def __post_init__(self) -> None:
        kind, mean, std, scale, bias, axes, eps = _parse_norm_config(
            {
                "kind": self.kind,
                "mean": self.mean,
                "std": self.std,
                "scale": self.scale,
                "bias": self.bias,
                "axes": self.axes,
                "eps": self.eps,
            }
        )
        if isinstance(mean, str) or isinstance(std, str):
            raise ValueError(
                "mean/std path references are not loaded by FeatureNormalizationOp"
            )
        if self.output_kind not in ("waveform", "features"):
            raise ValueError(
                f"output_kind must be 'waveform' or 'features', got {self.output_kind!r}."
            )
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "eps", eps)

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        feature_key: str = "features",
        output_kind: Literal["waveform", "features"] = "features",
        cutpoint: str | None = None,
    ) -> FeatureNormalizationOp:
        """Build a ``FeatureNormalizationOp`` from a ``FeatureNormConfig`` or mapping."""
        kind, mean, std, scale, bias, axes, eps = _parse_norm_config(config)
        if isinstance(mean, str) or isinstance(std, str):
            raise ValueError(
                "mean/std path references are not loaded by FeatureNormalizationOp"
            )
        return cls(
            kind=kind,
            mean=mean,
            std=std,
            scale=scale,
            bias=bias,
            axes=axes,
            eps=eps,
            feature_key=feature_key,
            output_kind=output_kind,
            cutpoint=cutpoint,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "mean": list(self.mean) if isinstance(self.mean, tuple) else self.mean,
            "std": list(self.std) if isinstance(self.std, tuple) else self.std,
            "scale": list(self.scale) if isinstance(self.scale, tuple) else self.scale,
            "bias": list(self.bias) if isinstance(self.bias, tuple) else self.bias,
            "axes": list(self.axes),
            "eps": self.eps,
            "feature_key": self.feature_key,
            "output_kind": self.output_kind,
        }

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]:
        del key
        if self.kind == "none" or self.feature_key not in batch:
            return dict(batch)

        arr = jnp.asarray(batch[self.feature_key])
        sample_rank = 2 if self.output_kind == "waveform" else 3

        def _norm_one(sample: jax.Array) -> jax.Array:
            return apply_feature_normalization(sample, self)

        if arr.ndim == sample_rank + 1:
            normalized = jax.vmap(_norm_one)(arr)
        elif arr.ndim == sample_rank + 2:
            normalized = jax.vmap(jax.vmap(_norm_one))(arr)
        else:
            raise ValueError(
                f"FeatureNormalizationOp(output_kind={self.output_kind!r}) expected "
                f"rank-{sample_rank + 1} [B, ...] or rank-{sample_rank + 2} [B, V, ...], "
                f"got shape {arr.shape}."
            )

        out = dict(batch)
        out[self.feature_key] = normalized
        return out


__all__ = [
    "FeatureNormKind",
    "FeatureNormalizationOp",
    "apply_feature_normalization",
    "normalize_affine",
    "normalize_checkpoint_mean_std",
    "normalize_dataset_mean_std",
    "normalize_kaldi_cmvn",
    "normalize_none",
    "normalize_per_clip_mean_std",
    "normalize_per_frequency_mean_std",
]
