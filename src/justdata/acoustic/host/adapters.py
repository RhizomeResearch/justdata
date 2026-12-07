"""Pure-NumPy acoustic record adapters, schema constants, and HostTransforms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

import numpy as np

from justdata.acoustic.schema import (
    AUDIO,
    CLIP_ID,
    DATASET,
    DURATION,
    END_TIME,
    EXAMPLE_ID,
    FEATURES,
    FILENAME,
    LABEL,
    METADATA,
    ORIGINAL_SAMPLE_RATE,
    PATH,
    SAMPLE_RATE,
    SOURCE_ID,
    SPLIT,
    START_TIME,
    WAVEFORM,
    WAVEFORM_LENGTH,
)

LayoutHint = Literal["tc", "ct", "t", "auto"]
# Encoded-audio mapping key carrying a dataset-declared rate that only applies when the
# container header exposes none (headers stay authoritative).
FALLBACK_SAMPLE_RATE = "fallback_sample_rate"


class AcousticAdapter(Protocol):
    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]: ...


# Integer PCM dtype -> (zero offset, full-scale divisor) for float32 conversion.
_PCM_SCALES: dict[np.dtype[Any], tuple[float, float]] = {
    np.dtype(np.int16): (0.0, 32768.0),
    np.dtype(np.int32): (0.0, 2147483648.0),
    np.dtype(np.uint8): (128.0, 128.0),
}


def ensure_audio_rank(audio: Any) -> np.ndarray:
    """Validate that an audio array has rank 1 ``[T]`` or rank 2 ``[T, C]``."""
    arr = np.asarray(audio)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Audio array must have rank 1 or 2; got rank {arr.ndim}.")
    return arr


def to_float32_waveform(
    audio: Any,
    input_dtype: np.dtype[Any] | type[Any] | str | None = None,
    *,
    clip_value: float | None = None,
) -> np.ndarray:
    """Convert raw PCM or floating audio to a contiguous owned ``float32`` array.

    Integer input must be ``int16``, ``int32``, or ``uint8`` PCM; other integer dtypes
    (including unscaled ``int64``) have no defined full-scale value and raise.
    """
    arr = np.asarray(audio)
    dtype = np.dtype(input_dtype) if input_dtype is not None else arr.dtype
    if np.issubdtype(dtype, np.integer) and dtype not in _PCM_SCALES:
        raise ValueError(
            f"Unsupported integer audio dtype {dtype}; expected int16, int32, or uint8 "
            "PCM, or floating-point samples."
        )
    # The single owned C-order copy; scaling and clipping then run in place on it.
    out = arr.astype(np.float32, order="C", copy=True)

    if dtype in _PCM_SCALES:
        offset, scale = _PCM_SCALES[dtype]
        np.subtract(out, np.float32(offset), out=out)
        np.divide(out, np.float32(scale), out=out)

    if clip_value is not None:
        limit = np.float32(clip_value)
        np.clip(out, -limit, limit, out=out)

    # No-op for rank >= 1; keeps the rank-0 -> shape (1,) promotion.
    return np.ascontiguousarray(out)


def standardize_waveform_layout(
    audio: Any,
    layout_hint: LayoutHint = "auto",
) -> np.ndarray:
    """Standardize a rank-1 or rank-2 audio array to contiguous ``[T, C]`` layout."""
    arr = ensure_audio_rank(audio)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr[:, np.newaxis])

    if layout_hint == "ct":
        return np.ascontiguousarray(arr.T)
    if layout_hint in {"tc", "t"}:
        return np.ascontiguousarray(arr)
    if layout_hint != "auto":
        raise ValueError(f"Unknown audio layout_hint: {layout_hint!r}")

    if arr.shape[0] <= 8 and arr.shape[-1] > 8:
        return np.ascontiguousarray(arr.T)
    return np.ascontiguousarray(arr)


def infer_duration(num_samples: int, sample_rate: int) -> np.float32:
    """Compute clip duration in seconds, returning ``0.0`` when ``sample_rate <= 0``."""
    sr = int(sample_rate)
    if sr <= 0:
        return np.float32(0.0)
    return np.float32(np.float32(int(num_samples)) / np.float32(sr))


def make_audio_metadata(
    *,
    dataset: Any | None = None,
    split: Any | None = None,
    example_id: Any | None = None,
    filename: Any | None = None,
    path: Any | None = None,
    clip_id: Any | None = None,
    source_id: Any | None = None,
    start_time: Any | None = None,
    end_time: Any | None = None,
    original_sample_rate: Any | None = None,
    duration: Any | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Assemble canonical acoustic metadata, omitting ``None`` entries."""
    fields = {
        DATASET: dataset,
        SPLIT: split,
        EXAMPLE_ID: example_id,
        FILENAME: filename,
        PATH: path,
        CLIP_ID: clip_id,
        SOURCE_ID: source_id,
        START_TIME: start_time,
        END_TIME: end_time,
        ORIGINAL_SAMPLE_RATE: original_sample_rate,
        DURATION: duration,
        **extra,
    }
    return {key: value for key, value in fields.items() if value is not None}


def _get(sample: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    # A key that is present but ``None`` must not stop the fallback chain.
    for key in keys:
        value = sample.get(key)
        if value is not None:
            return value
    return default


def _window_metadata_value(sample: Mapping[str, Any], key: str) -> Any | None:
    """Return a window bound for metadata, encoding a present-but-null bound as ``0.0``.

    Tabular window columns hold ``None`` for open bounds; ``0.0`` is the unbounded
    encoding ``resolve_audio_window`` already accepts, and keeping the key on every
    record of a windowed source keeps batched metadata keys uniform.
    """
    if key not in sample:
        return None
    value = sample[key]
    return 0.0 if value is None else value


def _basename(path: Any | None) -> str | None:
    if path is None:
        return None
    if isinstance(path, bytes):
        path_str = path.decode("utf-8")
    elif isinstance(path, os.PathLike):
        path_str = os.fspath(path)
    else:
        path_str = str(path)
    if not path_str:
        return ""
    # Handle both POSIX and Windows separators portably.
    return Path(path_str.replace("\\", "/")).name


def _audio_payload(
    sample: Mapping[str, Any], audio_key: str
) -> tuple[Any | None, Any | None, LayoutHint | None]:
    if WAVEFORM in sample and sample[WAVEFORM] is not None:
        return sample[WAVEFORM], None, None

    audio = sample.get(audio_key)
    if isinstance(audio, Mapping):
        sample_rate = _get(audio, SAMPLE_RATE, "sampling_rate")
        array = _get(audio, "array", WAVEFORM)
        if array is not None:
            return array, sample_rate, None
        return audio, sample_rate, None

    if audio is not None and not isinstance(
        audio, (np.ndarray, bytes, bytearray, str, os.PathLike)
    ):
        try:
            array = audio["array"]
        except (KeyError, TypeError, IndexError):
            pass
        else:
            sr = None
            try:
                sr = audio["sampling_rate"]
            except (KeyError, TypeError, IndexError):
                pass
            return array, sr, "ct"

    return audio, None, None


def _resolve_sample_rate(decoded_sr: int | None, *declared_srs: Any) -> int | None:
    """Return the decoded header rate, or the first declared rate for raw arrays.

    A container header describes the samples actually decoded, so a declared rate
    that disagrees with it would mislabel the audio and is rejected.
    """
    if decoded_sr is None:
        return next((int(sr) for sr in declared_srs if sr is not None), None)
    for sr in declared_srs:
        if sr is not None and int(sr) != decoded_sr:
            raise ValueError(
                f"Declared sample rate {int(sr)} contradicts the decoded audio "
                f"header sample rate {decoded_sr}."
            )
    return decoded_sr


def _resolve_original_sample_rate(sample: Mapping[str, Any], sample_rate: int) -> int:
    raw_orig_sr = _get(sample, ORIGINAL_SAMPLE_RATE)
    if raw_orig_sr is None and isinstance(sample.get(METADATA), Mapping):
        raw_orig_sr = sample[METADATA].get(ORIGINAL_SAMPLE_RATE)
    return sample_rate if raw_orig_sr is None else int(raw_orig_sr)


def _window_seconds(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"{name} must be a number of seconds or None; got {type(value).__name__}."
        )
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0.0:
        raise ValueError(
            f"{name} must be a finite non-negative number of seconds; got {value!r}."
        )
    return seconds


def resolve_audio_window(
    start_time: Any, end_time: Any
) -> tuple[float, float | None] | None:
    """Validate an audio ``[start_time, end_time)`` window in seconds.

    Returns ``None`` for the full clip (both bounds ``None`` or ``0``), else
    ``(start, end)`` with ``start`` defaulting to ``0.0`` and ``end=None`` meaning
    "to the end of the clip". Inverted or zero-width windows raise ``ValueError``.
    """
    start = _window_seconds(start_time, START_TIME)
    end = _window_seconds(end_time, END_TIME)
    # Float window columns cannot hold None, so manifests and sources encode a
    # missing end as 0.0; no real window can end at 0, so treat it as unbounded.
    if end == 0.0:
        end = None
    if not start and end is None:
        return None
    start = 0.0 if start is None else start
    if end is not None and end <= start:
        raise ValueError(
            f"Audio window {END_TIME}={end} must be greater than {START_TIME}={start}."
        )
    return start, end


def audio_window_frames(
    window: tuple[float, float | None],
    sample_rate: int,
    total_frames: int,
) -> tuple[int, int]:
    """Convert a resolved window to ``[start, end)`` frames clamped to ``[0, total]``."""
    start_s, end_s = window
    sr = float(sample_rate)
    total = int(total_frames)
    start = min(max(int(round(start_s * sr)), 0), total)
    end = total if end_s is None else min(max(int(round(end_s * sr)), start), total)
    return start, end


def _decode_or_get_waveform(
    sample: Mapping[str, Any],
    *,
    audio_key: str,
    path_key: str,
    max_samples: int | None = None,
    allow_ffmpeg: bool = True,
    start_time: Any = None,
    end_time: Any = None,
    record_sample_rate: Any = None,
) -> tuple[np.ndarray, int | None, Any | None, LayoutHint | None, bool]:
    """Return ``(waveform, decoded_sr, payload_sr, layout, already_windowed)``.

    ``record_sample_rate`` (the sample's own rate field) is the last fallback for
    encoded audio whose container declares no rate.

    Encoded bytes/paths decode only the ``[start_time, end_time)`` window, so
    ``already_windowed`` is ``True``; in-memory arrays come back whole for the caller
    to slice. ``decoded_sr`` is set only when the waveform was decoded from bytes or a
    path; ``payload_sr`` is the rate declared by the audio payload itself.
    """
    from justdata.acoustic.host.decoding import (
        AudioDecoder,
        _is_encoded_payload,
        _resolve_max_samples,
    )

    payload, payload_sr, detected_layout = _audio_payload(sample, audio_key)
    if payload is not None:
        if not _is_encoded_payload(payload):
            array = np.asarray(payload)
            # Arrays are converted to float32 whole before windowing, so the decode
            # budget bounds the full array, not just the requested window.
            budget = _resolve_max_samples(max_samples)
            if int(array.size) > budget:
                raise ValueError(
                    f"In-memory audio array has {int(array.size)} samples, exceeding "
                    f"the budget of {budget} samples."
                )
            return array, None, payload_sr, detected_layout, False
        fallback_sr = (
            payload.get(FALLBACK_SAMPLE_RATE) if isinstance(payload, Mapping) else None
        )
        fallback = next(
            (
                sr
                for sr in (payload_sr, fallback_sr, record_sample_rate)
                if sr is not None
            ),
            None,
        )
        decoder = AudioDecoder(max_samples=max_samples, allow_ffmpeg=allow_ffmpeg)
        waveform, sr = decoder.decode_window(
            payload,
            start_time=start_time,
            end_time=end_time,
            fallback_sample_rate=fallback,
        )
        return waveform, int(sr), payload_sr, "tc", True

    path = sample.get(path_key)
    if path is None:
        raise ValueError(
            f"Acoustic sample must contain '{WAVEFORM}', '{audio_key}', or '{path_key}'."
        )

    decoder = AudioDecoder(max_samples=max_samples, allow_ffmpeg=allow_ffmpeg)
    waveform, decoded_sr = decoder.decode_window(
        path,
        start_time=start_time,
        end_time=end_time,
        fallback_sample_rate=record_sample_rate,
    )
    return waveform, int(decoded_sr), None, "tc", True


def _load_canonical_waveform(
    sample: Mapping[str, Any],
    *,
    audio_key: str,
    path_key: str,
    sample_rate_key: str,
    layout_hint: LayoutHint,
    max_samples: int | None,
    allow_ffmpeg: bool,
    default_sample_rate: int | None = None,
    clip_value: float | None = None,
) -> tuple[np.ndarray, int, int]:
    """Return ``(waveform_tc, sample_rate, original_sample_rate)`` for one record.

    The waveform is owned ``float32`` ``[T, C]`` cut to the record's window.
    ``layout_hint`` only describes in-memory arrays: decoded bytes/paths are already
    canonical ``[T, C]``, so an explicit hint never transposes them.
    """
    start_time = sample.get(START_TIME)
    end_time = sample.get(END_TIME)
    record_sr = _get(sample, sample_rate_key, "sampling_rate")
    waveform, decoded_sr, payload_sr, detected_layout, already_windowed = (
        _decode_or_get_waveform(
            sample,
            audio_key=audio_key,
            path_key=path_key,
            max_samples=max_samples,
            allow_ffmpeg=allow_ffmpeg,
            start_time=start_time,
            end_time=end_time,
            record_sample_rate=record_sr,
        )
    )
    raw_sr = _resolve_sample_rate(decoded_sr, record_sr, payload_sr)
    if raw_sr is None:
        raw_sr = default_sample_rate
    if raw_sr is None:
        raise ValueError("Acoustic sample is missing a sample rate.")
    sample_rate = int(raw_sr)
    original_sample_rate = _resolve_original_sample_rate(sample, sample_rate)

    effective_layout: LayoutHint = (
        detected_layout
        if detected_layout is not None and (already_windowed or layout_hint == "auto")
        else layout_hint
    )
    waveform_tc = standardize_waveform_layout(
        to_float32_waveform(
            waveform, input_dtype=waveform.dtype, clip_value=clip_value
        ),
        layout_hint=effective_layout,
    )
    if not already_windowed:
        waveform_tc = slice_waveform_window(
            waveform_tc, sample_rate, start_time, end_time
        )
    return waveform_tc, sample_rate, original_sample_rate


def slice_waveform_window(
    waveform: np.ndarray,
    sample_rate: int,
    start_time: float | None,
    end_time: float | None,
) -> np.ndarray:
    """Slice a ``[T, ...]`` waveform to the validated ``[start_time, end_time)`` window."""
    window = resolve_audio_window(start_time, end_time)
    if window is None:
        return waveform
    start, end = audio_window_frames(window, int(sample_rate), int(waveform.shape[0]))
    return np.ascontiguousarray(waveform[start:end])


def adapt_acoustic_sample(
    sample: Mapping[str, Any],
    *,
    dataset: str | None = None,
    audio_key: str = AUDIO,
    label_key: str | None = LABEL,
    sample_rate_key: str = SAMPLE_RATE,
    path_key: str = PATH,
    layout_hint: LayoutHint = "auto",
    clip_value: float | None = None,
    default_sample_rate: int | None = None,
    max_samples: int | None = None,
    allow_ffmpeg: bool = True,
) -> dict[str, Any]:
    """Normalize a raw acoustic record into canonical pure-NumPy ``[T, C]`` form."""
    waveform_tc, raw_sr, raw_original_sr = _load_canonical_waveform(
        sample,
        audio_key=audio_key,
        path_key=path_key,
        sample_rate_key=sample_rate_key,
        layout_hint=layout_hint,
        max_samples=max_samples,
        allow_ffmpeg=allow_ffmpeg,
        default_sample_rate=default_sample_rate,
        clip_value=clip_value,
    )
    sample_rate = np.int32(raw_sr)
    original_sample_rate = np.int32(raw_original_sr)

    duration = infer_duration(int(waveform_tc.shape[0]), raw_sr)

    result: dict[str, Any] = {
        WAVEFORM: waveform_tc,
        SAMPLE_RATE: sample_rate,
        DURATION: duration,
    }
    if label_key is not None and label_key in sample and sample[label_key] is not None:
        result[LABEL] = sample[label_key]

    metadata: dict[str, Any] = {}
    if isinstance(sample.get(METADATA), Mapping):
        metadata.update(sample[METADATA])

    path = sample.get(path_key)
    clip_id = _get(sample, CLIP_ID)
    example_id = _get(sample, EXAMPLE_ID)
    if example_id is None:
        example_id = clip_id
    filename = _get(sample, FILENAME)
    if filename is None:
        filename = _basename(path)

    metadata.update(
        make_audio_metadata(
            dataset=sample[DATASET] if DATASET in sample else dataset,
            split=_get(sample, SPLIT),
            example_id=example_id,
            filename=filename,
            path=path,
            clip_id=clip_id,
            source_id=_get(sample, SOURCE_ID),
            start_time=_window_metadata_value(sample, START_TIME),
            end_time=_window_metadata_value(sample, END_TIME),
            original_sample_rate=original_sample_rate,
            duration=duration,
        )
    )
    result[METADATA] = metadata
    return result


def acoustic_source_adapter(sample: Mapping[str, Any]) -> dict[str, Any]:
    return adapt_acoustic_sample(sample)


def esc50_adapter(sample: Mapping[str, Any]) -> dict[str, Any]:
    return adapt_acoustic_sample(sample, dataset="esc50")


def speech_commands_adapter(sample: Mapping[str, Any]) -> dict[str, Any]:
    return adapt_acoustic_sample(
        sample,
        dataset="speech_commands",
        default_sample_rate=16000,
    )


def audioset_adapter(sample: Mapping[str, Any]) -> dict[str, Any]:
    return adapt_acoustic_sample(sample, dataset="audioset")


@dataclass(frozen=True)
class AdaptAcousticRecordTransform:
    """Picklable deterministic ``HostTransform`` normalizing raw acoustic records."""

    dataset: str | None = None
    audio_key: str = AUDIO
    label_key: str | None = LABEL
    sample_rate_key: str = SAMPLE_RATE
    path_key: str = PATH
    layout_hint: LayoutHint = "auto"
    clip_value: float | None = None
    default_sample_rate: int | None = None
    max_samples: int | None = None
    allow_ffmpeg: bool = True

    def __post_init__(self) -> None:
        if self.layout_hint not in get_args(LayoutHint):
            raise ValueError(f"Unknown audio layout_hint: {self.layout_hint!r}")
        if self.clip_value is not None and self.clip_value <= 0:
            raise ValueError("clip_value must be positive when set.")
        if self.default_sample_rate is not None and self.default_sample_rate <= 0:
            raise ValueError("default_sample_rate must be positive when set.")
        # Lazy: decoding imports this module at load time.
        from justdata.acoustic.host.decoding import _resolve_max_samples

        _resolve_max_samples(self.max_samples)

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        return adapt_acoustic_sample(
            sample,
            dataset=self.dataset,
            audio_key=self.audio_key,
            label_key=self.label_key,
            sample_rate_key=self.sample_rate_key,
            path_key=self.path_key,
            layout_hint=self.layout_hint,
            clip_value=self.clip_value,
            default_sample_rate=self.default_sample_rate,
            max_samples=self.max_samples,
            allow_ffmpeg=self.allow_ffmpeg,
        )


NormalizeAcousticRecord = AdaptAcousticRecordTransform


__all__ = [
    "AUDIO",
    "CLIP_ID",
    "DATASET",
    "DURATION",
    "END_TIME",
    "EXAMPLE_ID",
    "FEATURES",
    "FILENAME",
    "LABEL",
    "METADATA",
    "FALLBACK_SAMPLE_RATE",
    "ORIGINAL_SAMPLE_RATE",
    "PATH",
    "SAMPLE_RATE",
    "SOURCE_ID",
    "SPLIT",
    "START_TIME",
    "WAVEFORM",
    "WAVEFORM_LENGTH",
    "AcousticAdapter",
    "AdaptAcousticRecordTransform",
    "LayoutHint",
    "NormalizeAcousticRecord",
    "acoustic_source_adapter",
    "adapt_acoustic_sample",
    "audio_window_frames",
    "audioset_adapter",
    "ensure_audio_rank",
    "esc50_adapter",
    "infer_duration",
    "make_audio_metadata",
    "resolve_audio_window",
    "slice_waveform_window",
    "speech_commands_adapter",
    "standardize_waveform_layout",
    "to_float32_waveform",
]
