"""Pure-NumPy deterministic acoustic waveform preprocessing and HostTransform."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from typing import Any, get_args

import numpy as np

from xylax.acoustic.configs import WaveformNormMode
from xylax.acoustic.host.adapters import (
    AUDIO,
    DURATION,
    END_TIME,
    FILENAME,
    LABEL,
    METADATA,
    ORIGINAL_SAMPLE_RATE,
    PATH,
    SAMPLE_RATE,
    START_TIME,
    WAVEFORM,
    LayoutHint,
    _basename,
    _load_canonical_waveform,
    _window_metadata_value,
    infer_duration,
)
from xylax.acoustic.host.channel import (
    VALID_CHANNEL_STRATEGIES,
    apply_channel_strategy,
)
from xylax.acoustic.host.decoding import (
    _MAX_DECODED_AUDIO_SAMPLES,
    _resolve_max_samples,
)
from xylax.acoustic.host.resampling import (
    VALID_RESAMPLE_METHODS,
    ResampleMethod,
    resample_waveform,
)
from xylax.acoustic.schema import AST_MIX_LABEL
from xylax.core.specs import get_config_field as _get_field

_EPS = 1e-8
# Transport keys consumed (or moved into metadata) by PreprocessWaveformTransform;
# every other top-level key passes through unchanged.
_CONSUMED_KEYS = frozenset(
    {
        AUDIO,
        WAVEFORM,
        PATH,
        START_TIME,
        END_TIME,
        SAMPLE_RATE,
        "sampling_rate",
        ORIGINAL_SAMPLE_RATE,
        DURATION,
        METADATA,
        LABEL,
    }
)
_LABEL_HINT = "map string labels to ids with project(..., class_to_index=...)"


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _finite_float32(values: Any) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Acoustic label contains NaN or Inf values.")
    return arr


def _normalize_acoustic_label(label: Any) -> Any:
    """Normalize a scalar or multi-label target to ``int64`` / ``float32`` NumPy values.

    Integers become ``np.int64``, floats ``np.float32`` (non-finite values raise
    ``ValueError``); 1-D lists/tuples and arrays keep their shape with the same
    dtype rule (an empty sequence is an empty ``int64`` array). ``bool``, string,
    bytes, nested, and object labels raise ``TypeError``.
    """
    if isinstance(label, (bool, np.bool_)):
        raise TypeError(f"Acoustic label must not be a bool; {_LABEL_HINT}.")
    if _is_strict_int(label):
        return np.int64(label)
    if isinstance(label, (float, np.floating)):
        if not math.isfinite(float(label)):
            raise ValueError("Acoustic label contains NaN or Inf values.")
        return np.float32(label)
    if isinstance(label, np.ndarray):
        if np.issubdtype(label.dtype, np.integer):
            return np.ascontiguousarray(label, dtype=np.int64)
        if np.issubdtype(label.dtype, np.floating):
            return _finite_float32(label)
        raise TypeError(
            f"Acoustic label array must have an integer or floating dtype; got "
            f"{label.dtype} ({_LABEL_HINT})."
        )
    if isinstance(label, (list, tuple)):
        if not label:
            return np.empty((0,), dtype=np.int64)
        if all(_is_strict_int(item) for item in label):
            return np.asarray(label, dtype=np.int64)
        if all(
            _is_strict_int(item) or isinstance(item, (float, np.floating))
            for item in label
        ):
            return _finite_float32(label)
        raise TypeError(
            f"Acoustic multi-label sequences must hold only ints or floats ({_LABEL_HINT})."
        )
    raise TypeError(
        f"Unsupported acoustic label type {type(label).__name__}; {_LABEL_HINT}."
    )


@dataclass(frozen=True)
class EncodeMultiHotLabels:
    """Encode variable-length tag lists before Grain stacks records."""

    num_classes: int
    is_stochastic = False

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None = None
    ) -> dict[str, Any]:
        out = dict(sample)
        for key in (LABEL, AST_MIX_LABEL):
            if key not in sample:
                continue
            labels = np.asarray(sample[key])
            # Scalar class IDs already batch cleanly; keep the cheaper device
            # one-hot path and its sparse hard_label / padded-row semantics.
            if labels.ndim == 0 and labels.dtype.kind in "iu":
                continue
            if labels.ndim > 1:
                raise ValueError(
                    f"{key} must be a scalar index, tag list, or class vector"
                )
            dense_shape = labels.shape == (self.num_classes,)
            if labels.dtype.kind == "f" or (
                dense_shape and np.all((labels == 0) | (labels == 1))
            ):
                if not dense_shape:
                    raise ValueError(
                        f"dense {key} must have {self.num_classes} entries"
                    )
                out[key] = labels.astype(np.float32, copy=False)
            else:
                indices = labels.reshape(-1)
                if indices.dtype.kind not in "iu" or np.any(
                    indices >= self.num_classes
                ):
                    raise ValueError(
                        f"{key} must contain integer class indices below {self.num_classes}"
                    )
                dense = np.zeros(self.num_classes, dtype=np.float32)
                dense[indices[indices >= 0]] = 1.0
                out[key] = dense
        return out


def remove_dc_offset(audio: Any) -> np.ndarray:
    """Subtract the per-channel mean along axis 0 of a float32 waveform."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.shape[0] == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    mean = np.mean(arr, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    return np.ascontiguousarray(arr - mean, dtype=np.float32)


def normalize_waveform(audio: Any, mode: str) -> np.ndarray:
    """Deterministically normalize a float32 waveform (``'none'``, ``'peak'``, ``'rms'``)."""
    arr = np.asarray(audio, dtype=np.float32)
    if mode == "none":
        return np.ascontiguousarray(arr, dtype=np.float32)
    if mode == "peak":
        if arr.size == 0:
            return np.ascontiguousarray(arr, dtype=np.float32)
        peak = float(np.max(np.abs(arr)))
        denom = max(peak, _EPS)
        return np.ascontiguousarray(arr / np.float32(denom), dtype=np.float32)
    if mode == "rms":
        if arr.size == 0:
            return np.ascontiguousarray(arr, dtype=np.float32)
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        denom = max(rms, _EPS)
        return np.ascontiguousarray(arr / np.float32(denom), dtype=np.float32)
    if mode == "lufs":
        raise ValueError(
            "normalize_waveform='lufs' requires an explicit loudness target; "
            "use 'peak' or 'rms' for built-in deterministic normalization."
        )
    raise ValueError(f"Unknown waveform normalization mode: {mode!r}")


def clip_value(audio: Any, value: float | None) -> np.ndarray:
    """Symmetrically clip a float32 waveform to ``[-value, value]`` when set."""
    arr = np.asarray(audio, dtype=np.float32)
    if value is None:
        return np.ascontiguousarray(arr, dtype=np.float32)
    limit = float(value)
    if limit <= 0.0:
        raise ValueError("clip_value must be positive when set.")
    limit_f32 = np.float32(limit)
    return np.ascontiguousarray(np.clip(arr, -limit_f32, limit_f32), dtype=np.float32)


@dataclass(frozen=True)
class PreprocessWaveformTransform:
    """Picklable deterministic ``HostTransform`` for acoustic waveform preprocessing."""

    target_sample_rate: int
    resampler: ResampleMethod = "soxr"
    channel_strategy: str = "mono_mean"
    channel_index: int | None = None
    remove_dc_offset: bool = False
    normalize_waveform: str = "none"
    clip_value: float | None = None
    layout_hint: LayoutHint = "auto"
    max_samples: int = _MAX_DECODED_AUDIO_SAMPLES
    allow_ffmpeg: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.target_sample_rate, bool)
            or not isinstance(self.target_sample_rate, int)
            or self.target_sample_rate <= 0
        ):
            raise ValueError(
                f"target_sample_rate must be a positive integer; got {self.target_sample_rate!r}."
            )
        if self.resampler not in VALID_RESAMPLE_METHODS:
            raise ValueError(
                f"Unknown resampling method: {self.resampler!r}. "
                f"Expected one of {sorted(VALID_RESAMPLE_METHODS)}."
            )
        if self.channel_strategy not in VALID_CHANNEL_STRATEGIES:
            raise ValueError(f"Unknown channel strategy: {self.channel_strategy!r}")
        if self.channel_strategy == "index" and self.channel_index is None:
            raise ValueError("channel_strategy='index' requires channel_index.")
        if self.normalize_waveform == "lufs":
            raise ValueError(
                "normalize_waveform='lufs' requires an explicit loudness target; "
                "use 'peak' or 'rms' for built-in deterministic normalization."
            )
        if self.normalize_waveform not in get_args(WaveformNormMode):
            raise ValueError(
                f"Unknown waveform normalization mode: {self.normalize_waveform!r}"
            )
        if self.clip_value is not None and self.clip_value <= 0:
            raise ValueError("clip_value must be positive when set.")
        if self.layout_hint not in get_args(LayoutHint):
            raise ValueError(f"Unknown audio layout_hint: {self.layout_hint!r}")
        object.__setattr__(self, "max_samples", _resolve_max_samples(self.max_samples))

    @classmethod
    def from_config(cls, config: Any) -> PreprocessWaveformTransform:
        """Build a ``PreprocessWaveformTransform`` from an ``AudioPreprocessConfig`` or mapping."""
        if isinstance(config, cls):
            return config
        return cls(
            target_sample_rate=int(_get_field(config, "target_sample_rate")),
            resampler=_get_field(config, "resampler", "soxr"),
            channel_strategy=_get_field(config, "channel_strategy", "mono_mean"),
            channel_index=_get_field(config, "channel_index", None),
            remove_dc_offset=bool(_get_field(config, "remove_dc_offset", False)),
            normalize_waveform=_get_field(config, "normalize_waveform", "none"),
            clip_value=_get_field(config, "clip_value", None),
        )

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        audio, sample_rate, original_sample_rate = _load_canonical_waveform(
            sample,
            audio_key=AUDIO,
            path_key=PATH,
            sample_rate_key=SAMPLE_RATE,
            layout_hint=self.layout_hint,
            max_samples=self.max_samples,
            allow_ffmpeg=self.allow_ffmpeg,
        )

        original_duration = infer_duration(int(audio.shape[0]), sample_rate)

        audio = resample_waveform(
            audio,
            sample_rate,
            self.target_sample_rate,
            method=self.resampler,
        )
        sample_rate = self.target_sample_rate

        audio = apply_channel_strategy(
            audio,
            self.channel_strategy,
            channel_index=self.channel_index,
        )

        if self.remove_dc_offset:
            audio = remove_dc_offset(audio)

        audio = normalize_waveform(audio, self.normalize_waveform)
        audio = clip_value(audio, self.clip_value)

        duration = infer_duration(int(audio.shape[0]), sample_rate)

        raw_metadata = sample.get(METADATA)
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        metadata[ORIGINAL_SAMPLE_RATE] = np.int32(original_sample_rate)
        metadata["original_duration"] = original_duration
        metadata["num_channels"] = np.int32(audio.shape[-1])
        metadata["channel_strategy"] = self.channel_strategy
        metadata[DURATION] = duration
        for key in (START_TIME, END_TIME):
            bound = _window_metadata_value(sample, key)
            if bound is not None and metadata.get(key) is None:
                metadata[key] = float(bound)
        raw_path = sample.get(PATH)
        audio_payload = sample.get(AUDIO)
        if raw_path is None and isinstance(audio_payload, Mapping):
            raw_path = audio_payload.get("path")
        if isinstance(raw_path, (str, os.PathLike)):
            metadata.setdefault(PATH, os.fspath(raw_path))
            metadata.setdefault(FILENAME, _basename(raw_path))

        result: dict[str, Any] = {
            key: value for key, value in sample.items() if key not in _CONSUMED_KEYS
        }
        label = sample.get(LABEL)
        if label is not None:
            result[LABEL] = _normalize_acoustic_label(label)
        result[WAVEFORM] = audio
        result[SAMPLE_RATE] = np.int32(sample_rate)
        result[DURATION] = duration
        result[METADATA] = metadata
        return result


def make_preprocessing(config: Any) -> PreprocessWaveformTransform:
    """Create a picklable ``PreprocessWaveformTransform`` from a config or mapping."""
    return PreprocessWaveformTransform.from_config(config)


__all__ = [
    "PreprocessWaveformTransform",
    "WaveformNormMode",
    "clip_value",
    "make_preprocessing",
    "normalize_waveform",
    "remove_dc_offset",
]
