"""Pure-NumPy deterministic acoustic waveform preprocessing and HostTransform."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from typing import Any, Literal, get_args

import numpy as np

from justdata.acoustic.host.adapters import (
    AUDIO,
    DURATION,
    METADATA,
    ORIGINAL_SAMPLE_RATE,
    PATH,
    SAMPLE_RATE,
    WAVEFORM,
    LayoutHint,
    _resolve_sample_rate,
    infer_duration,
    standardize_waveform_layout,
    to_float32_waveform,
)
from justdata.acoustic.host.channel import (
    VALID_CHANNEL_STRATEGIES,
    apply_channel_strategy,
)
from justdata.acoustic.host.decoding import (
    _MAX_DECODED_AUDIO_SAMPLES,
    _resolve_max_samples,
)
from justdata.acoustic.host.resampling import (
    VALID_RESAMPLE_METHODS,
    ResampleMethod,
    resample_waveform,
)

WaveformNormMode = Literal["none", "peak", "rms"]
_EPS = 1e-8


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


def _get_field(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _extract_audio(
    sample: Mapping[str, Any],
    *,
    max_samples: int,
    allow_ffmpeg: bool,
) -> tuple[np.ndarray, int | None, LayoutHint | None]:
    """Return ``(waveform, decoded_sr, layout)``; ``decoded_sr`` is ``None`` for raw arrays."""
    if WAVEFORM in sample and sample[WAVEFORM] is not None:
        raw = sample[WAVEFORM]
        if isinstance(raw, (bytes, bytearray, memoryview, str, os.PathLike)):
            from justdata.acoustic.host.decoding import AudioDecoder

            waveform, sr = AudioDecoder(
                max_samples=max_samples, allow_ffmpeg=allow_ffmpeg
            ).decode_payload(raw)
            return waveform, int(sr), "tc"
        return np.asarray(raw), None, None

    audio_payload = sample.get(AUDIO)
    if isinstance(audio_payload, Mapping):
        waveform = audio_payload.get("array", audio_payload.get(WAVEFORM))
        sr = audio_payload.get(SAMPLE_RATE, audio_payload.get("sampling_rate"))
        if waveform is not None:
            return np.asarray(waveform), None, None
        if (
            audio_payload.get("bytes") is not None
            or audio_payload.get("path") is not None
        ):
            from justdata.acoustic.host.decoding import AudioDecoder

            decoded, decoded_sr = AudioDecoder(
                max_samples=max_samples, allow_ffmpeg=allow_ffmpeg
            ).decode_payload(audio_payload, fallback_sample_rate=sr)
            return decoded, int(decoded_sr), "tc"
    if audio_payload is not None:
        if isinstance(audio_payload, (bytes, bytearray, memoryview, str, os.PathLike)):
            from justdata.acoustic.host.decoding import AudioDecoder

            decoded, decoded_sr = AudioDecoder(
                max_samples=max_samples, allow_ffmpeg=allow_ffmpeg
            ).decode_payload(audio_payload)
            return decoded, int(decoded_sr), "tc"
        return np.asarray(audio_payload), None, None

    if PATH in sample and sample[PATH] is not None:
        from justdata.acoustic.host.decoding import AudioDecoder

        decoded, decoded_sr = AudioDecoder(
            max_samples=max_samples, allow_ffmpeg=allow_ffmpeg
        ).decode_file(sample[PATH])
        return decoded, int(decoded_sr), "tc"

    raise ValueError(
        f"Acoustic sample must contain '{WAVEFORM}', '{AUDIO}', or '{PATH}'."
    )


def _extract_sample_rate(
    sample: Mapping[str, Any],
    audio_payload: Any,
    decoded_sr: int | None,
) -> int:
    record_sr = sample.get(SAMPLE_RATE)
    if record_sr is None:
        record_sr = sample.get("sampling_rate")
    payload_sr = None
    if isinstance(audio_payload, Mapping):
        payload_sr = audio_payload.get(SAMPLE_RATE, audio_payload.get("sampling_rate"))
    sr = _resolve_sample_rate(decoded_sr, record_sr, payload_sr)
    if sr is None:
        raise ValueError("Acoustic sample is missing a sample rate.")
    return sr


def _extract_original_sample_rate(sample: Mapping[str, Any], sample_rate: int) -> int:
    metadata = sample.get(METADATA)
    orig = sample.get(ORIGINAL_SAMPLE_RATE)
    if orig is None and isinstance(metadata, Mapping):
        orig = metadata.get(ORIGINAL_SAMPLE_RATE)
    return sample_rate if orig is None else int(orig)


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
        raw_waveform, decoded_sr, detected_layout = _extract_audio(
            sample,
            max_samples=self.max_samples,
            allow_ffmpeg=self.allow_ffmpeg,
        )
        audio_payload = sample.get(AUDIO)
        sample_rate = _extract_sample_rate(sample, audio_payload, decoded_sr)
        original_sample_rate = _extract_original_sample_rate(sample, sample_rate)

        effective_layout: LayoutHint = (
            detected_layout
            if self.layout_hint == "auto" and detected_layout is not None
            else self.layout_hint
        )
        audio = to_float32_waveform(raw_waveform, input_dtype=raw_waveform.dtype)
        audio = standardize_waveform_layout(audio, layout_hint=effective_layout)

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

        result: dict[str, Any] = {
            key: value
            for key, value in sample.items()
            if key not in {AUDIO, WAVEFORM, SAMPLE_RATE, DURATION, METADATA}
        }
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
