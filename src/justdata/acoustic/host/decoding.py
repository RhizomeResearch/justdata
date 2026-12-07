"""Host-side audio decoding via ``soundfile`` and optional ``av`` with sample budgets.

Enforces a 256 MiB (67,108,864 ``float32`` samples) decoded-audio budget through
header inspection and bounded chunk reads; input over the budget raises
``ValueError`` and is never truncated. ``max_samples`` may only lower the budget.
Imports ``soundfile`` and ``av`` lazily so host packages remain light and optional
extras remain isolated.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import io
import os
from pathlib import Path
from typing import Any

import numpy as np

from justdata.acoustic.host.adapters import (
    AUDIO,
    FALLBACK_SAMPLE_RATE,
    PATH,
    SAMPLE_RATE,
    WAVEFORM,
    LayoutHint,
    _get,
    audio_window_frames,
    resolve_audio_window,
    standardize_waveform_layout,
    to_float32_waveform,
)

_MAX_DECODED_AUDIO_BYTES = 256 * 1024**2
_MAX_DECODED_AUDIO_SAMPLES = _MAX_DECODED_AUDIO_BYTES // np.dtype(np.float32).itemsize
MAX_DECODED_AUDIO_BYTES = _MAX_DECODED_AUDIO_BYTES
MAX_DECODED_AUDIO_SAMPLES = _MAX_DECODED_AUDIO_SAMPLES

_CHUNK_FRAMES = 65_536
# Floor of the PyAV pre-roll discard ceiling: decoding from a keyframe before a window
# start may discard up to max(max_samples, this) samples (capped by the global budget)
# so a hostile keyframe layout cannot force unbounded decode work.
_MIN_PREROLL_DISCARD_SAMPLES = 2_000_000

AudioWindow = tuple[float, float | None]

SOUNDFILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".flac",
        ".ogg",
        ".oga",
        ".aif",
        ".aiff",
        ".aifc",
        ".au",
        ".caf",
        ".rf64",
        ".w64",
    }
)
AV_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".m4a",
        ".aac",
        ".webm",
        ".opus",
        ".mkv",
        ".mka",
        ".wma",
        ".mov",
    }
)


def _is_encoded_payload(payload: Any) -> bool:
    return isinstance(payload, (bytes, bytearray, memoryview, str, os.PathLike)) or (
        isinstance(payload, Mapping)
        and (payload.get("bytes") is not None or payload.get("path") is not None)
    )


def _reject_contradicting_rate(declared: Any, decoded: Any, *, source: str) -> None:
    # The decoded rate is the container header's when it has one, so a declared rate
    # that disagrees would mislabel the samples.
    if declared is not None and int(declared) != int(decoded):
        raise ValueError(
            f"{source} declares sample rate {int(declared)}, which contradicts the "
            f"decoded audio header sample rate {int(decoded)}."
        )


def _import_soundfile() -> Any:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError(
            "The 'soundfile' package is required for host audio decoding. "
            "Install justdata with the acoustic extra."
        ) from exc
    return sf


def _import_av() -> Any:
    try:
        import av
    except ImportError as exc:
        raise ImportError(
            "The 'av' (PyAV) package is required to decode MP4/M4A/AAC/WebM "
            "audio containers. Install justdata with the acoustic-ffmpeg extra."
        ) from exc
    return av


def _resolve_max_samples(max_samples: int | None) -> int:
    if max_samples is None:
        return _MAX_DECODED_AUDIO_SAMPLES
    if (
        isinstance(max_samples, bool)
        or not isinstance(max_samples, int)
        or not 0 < max_samples <= _MAX_DECODED_AUDIO_SAMPLES
    ):
        raise ValueError(
            "max_samples must be a positive integer no greater than "
            f"{_MAX_DECODED_AUDIO_SAMPLES} (it may only lower the default budget); "
            f"got {max_samples!r}."
        )
    return max_samples


def _resolve_desired_channels(desired_channels: int | None) -> int | None:
    if desired_channels is None:
        return None
    if (
        isinstance(desired_channels, bool)
        or not isinstance(desired_channels, int)
        or desired_channels <= 0
    ):
        raise ValueError(
            f"desired_channels must be a positive integer or None; got {desired_channels!r}."
        )
    return desired_channels


def _normalize_format_hint(format_hint: str | None) -> str | None:
    if format_hint is None:
        return None
    text = format_hint.strip().lower()
    if not text:
        return None
    return text if text.startswith(".") else f".{text}"


def _sniff_container_magic(contents: bytes | bytearray | memoryview) -> str | None:
    header = bytes(contents[:16])
    if (
        len(header) >= 12
        and header[:4] in {b"RIFF", b"RF64"}
        and header[8:12] == b"WAVE"
    ):
        return ".wav"
    if header.startswith(b"fLaC"):
        return ".flac"
    if header.startswith(b"OggS"):
        return ".ogg"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return ".mp4"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xF0) == 0xF0:
        return ".aac"
    return None


def _apply_desired_channels(
    waveform: np.ndarray, desired_channels: int | None
) -> np.ndarray:
    if desired_channels is None:
        return np.ascontiguousarray(waveform, dtype=np.float32)
    channels = int(waveform.shape[1])
    if channels == desired_channels:
        return np.ascontiguousarray(waveform, dtype=np.float32)
    if channels > desired_channels:
        return np.ascontiguousarray(waveform[:, :desired_channels], dtype=np.float32)
    pad_channels = desired_channels - channels
    return np.ascontiguousarray(
        np.pad(waveform, ((0, 0), (0, pad_channels)), mode="constant"),
        dtype=np.float32,
    )


class _UnseekableWindowError(ValueError):
    """libsndfile cannot seek this file to a time window; PyAV may still decode it."""


def _decode_soundfile(
    source: str | os.PathLike[str] | io.BytesIO,
    *,
    label: str,
    max_samples: int,
    desired_channels: int | None,
    window: AudioWindow | None = None,
) -> tuple[np.ndarray, np.int32]:
    sf = _import_soundfile()
    with sf.SoundFile(source, mode="r") as handle:
        sample_rate = int(handle.samplerate)
        channels = int(handle.channels)
        header_frames = int(handle.frames)
        if sample_rate <= 0 or channels <= 0:
            raise ValueError(
                f"{label} has invalid audio header: sample_rate={sample_rate}, channels={channels}."
            )
        remaining: int | None = None
        if window is None:
            if header_frames > 0 and header_frames * channels > max_samples:
                raise ValueError(
                    f"{label} header declares {header_frames * channels} float32 samples "
                    f"({header_frames} frames x {channels} channels), exceeding the budget "
                    f"of {max_samples} samples."
                )
        else:
            if header_frames <= 0 or not handle.seekable():
                raise _UnseekableWindowError(
                    f"{label} has no seekable frame count, so a time window cannot be read."
                )
            start, end = audio_window_frames(window, sample_rate, header_frames)
            remaining = end - start
            # Only the requested window counts against the budget, not the whole file.
            if remaining * channels > max_samples:
                raise ValueError(
                    f"{label} window spans {remaining * channels} float32 samples "
                    f"({remaining} frames x {channels} channels), exceeding the budget "
                    f"of {max_samples} samples."
                )
            if remaining > 0:
                handle.seek(start)

        chunk_frames = max(1, min(_CHUNK_FRAMES, max_samples // channels + 1))
        # A known, budget-checked frame count is read in one call (one allocation, no
        # concatenate copy); bounded chunks only cover headers that understate length.
        read_frames = header_frames if remaining is None else remaining
        if read_frames <= 0:
            read_frames = chunk_frames
        chunks: list[np.ndarray] = []
        total_samples = 0
        while remaining is None or remaining > 0:
            frames = read_frames if remaining is None else min(read_frames, remaining)
            read_frames = chunk_frames
            chunk = handle.read(
                frames=frames,
                dtype="float32",
                always_2d=True,
            )
            if chunk.size == 0:
                break
            if remaining is not None:
                remaining -= int(chunk.shape[0])
            total_samples += int(chunk.size)
            if total_samples > max_samples:
                raise ValueError(
                    f"{label} decoded audio exceeded the budget of {max_samples} "
                    "float32 samples."
                )
            chunks.append(np.ascontiguousarray(chunk, dtype=np.float32))

    # A lone chunk is soundfile's own fresh buffer unless a short read sliced it.
    if len(chunks) == 1 and chunks[0].base is None:
        waveform = chunks[0]
    elif chunks:
        waveform = np.concatenate(chunks, axis=0)
    else:
        waveform = np.zeros((0, channels), dtype=np.float32)
    waveform = _apply_desired_channels(waveform, desired_channels)
    return waveform, np.int32(sample_rate)


def _av_frame_to_float32_tc(frame: Any) -> np.ndarray:
    arr = frame.to_ndarray()
    num_channels = len(frame.layout.channels)
    num_samples = int(frame.samples)
    if frame.format.is_planar:
        tc = arr.T
    else:
        tc = arr.reshape(num_samples, num_channels)
    return to_float32_waveform(tc, input_dtype=arr.dtype)


def _decode_av(
    source: str | os.PathLike[str] | io.BytesIO,
    *,
    label: str,
    max_samples: int,
    desired_channels: int | None,
    fallback_sample_rate: int | None = None,
) -> tuple[np.ndarray, np.int32]:
    av = _import_av()
    chunks: list[np.ndarray] = []
    sample_rate = 0
    channels = 0

    with av.open(source, mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"{label} contains no audio streams.")
        stream = audio_streams[0]
        if getattr(stream, "rate", None):
            sample_rate = int(stream.rate)
        if getattr(stream, "channels", None):
            channels = int(stream.channels)

        duration = getattr(stream, "duration", None)
        time_base = getattr(stream, "time_base", None)
        if (
            duration is not None
            and time_base is not None
            and sample_rate > 0
            and channels > 0
        ):
            est_frames = int(float(duration * time_base) * sample_rate)
            if est_frames > 0 and est_frames * channels > max_samples:
                raise ValueError(
                    f"{label} header declares ~{est_frames * channels} float32 samples, "
                    f"exceeding the budget of {max_samples} samples."
                )

        total_samples = 0
        for frame in container.decode(stream):
            if sample_rate <= 0 and getattr(frame, "sample_rate", None):
                sample_rate = int(frame.sample_rate)
            chunk = _av_frame_to_float32_tc(frame)
            if channels <= 0:
                channels = int(chunk.shape[1])
            total_samples += int(chunk.size)
            if total_samples > max_samples:
                raise ValueError(
                    f"{label} decoded audio exceeded the budget of {max_samples} "
                    "float32 samples."
                )
            if chunk.size > 0:
                chunks.append(chunk)

    sample_rate = _resolve_av_sample_rate(
        sample_rate, fallback_sample_rate, label=label
    )
    if chunks:
        waveform = np.concatenate(chunks, axis=0)
    else:
        waveform = np.zeros((0, max(channels, 1)), dtype=np.float32)
    waveform = _apply_desired_channels(waveform, desired_channels)
    return waveform, np.int32(sample_rate)


def _resolve_av_sample_rate(
    header_rate: int, fallback_sample_rate: int | None, *, label: str
) -> int:
    if header_rate > 0:
        return header_rate
    if fallback_sample_rate is not None and int(fallback_sample_rate) > 0:
        return int(fallback_sample_rate)
    raise ValueError(f"{label} did not expose a valid audio sample rate.")


def _decode_av_window(
    source: str | os.PathLike[str] | io.BytesIO,
    *,
    label: str,
    max_samples: int,
    desired_channels: int | None,
    window: AudioWindow,
    fallback_sample_rate: int | None,
    max_preroll_samples: int,
) -> tuple[np.ndarray, np.int32]:
    """Decode only ``window`` from the first audio stream via a bounded seek."""
    av = _import_av()
    start_s, end_s = window
    kept: list[np.ndarray] = []
    kept_samples = 0
    discarded_samples = 0

    with av.open(source, mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"{label} contains no audio streams.")
        stream = audio_streams[0]
        header_rate = int(getattr(stream, "rate", None) or 0)
        channels = int(getattr(stream, "channels", None) or 0)
        time_base = getattr(stream, "time_base", None)
        stream_origin = (
            float(stream.start_time * time_base)
            if time_base is not None and stream.start_time is not None
            else 0.0
        )

        seeked = False
        if start_s > 0.0 and time_base:
            # Seeks to the keyframe at or before the window start; pre-roll frames are
            # decoded and discarded below under max_preroll_samples.
            container.seek(
                int((start_s + stream_origin) / time_base),
                stream=stream,
                backward=True,
                any_frame=False,
            )
            seeked = True
        # Without timestamps, frames are positioned by a running sample counter, which
        # is only anchored when decoding starts at the beginning of the stream; after a
        # seek, every frame must carry its own timestamp.
        position = 0
        sample_rate = 0
        done = False
        # demux(stream) yields only the selected stream's packets; others are dropped.
        for packet in container.demux(stream):
            for frame in packet.decode():
                if sample_rate <= 0:
                    sample_rate = _resolve_av_sample_rate(
                        header_rate or int(getattr(frame, "sample_rate", None) or 0),
                        fallback_sample_rate,
                        label=label,
                    )
                chunk = _av_frame_to_float32_tc(frame)
                frame_len = int(chunk.shape[0])
                if channels <= 0:
                    channels = int(chunk.shape[1])
                if frame.pts is not None and frame.time_base is not None:
                    frame_seconds = float(frame.pts * frame.time_base) - stream_origin
                    frame_start = int(round(frame_seconds * sample_rate))
                elif not seeked:
                    frame_start = position
                else:
                    raise ValueError(
                        f"{label} decoded a frame without a timestamp after seeking, so "
                        "the time window cannot be aligned."
                    )
                position = frame_start + frame_len

                start_frame = int(round(start_s * sample_rate))
                end_frame = None if end_s is None else int(round(end_s * sample_rate))
                lo = min(max(start_frame - frame_start, 0), frame_len)
                hi = (
                    frame_len
                    if end_frame is None
                    else min(end_frame - frame_start, frame_len)
                )
                discarded_samples += lo * int(chunk.shape[1])
                if discarded_samples > max_preroll_samples:
                    raise ValueError(
                        f"{label} discarded more than {max_preroll_samples} pre-roll "
                        "samples before the window start."
                    )
                if hi > lo:
                    piece = chunk[lo:hi]
                    kept_samples += int(piece.size)
                    if kept_samples > max_samples:
                        raise ValueError(
                            f"{label} decoded window exceeded the budget of "
                            f"{max_samples} float32 samples."
                        )
                    kept.append(piece)
                if end_frame is not None and frame_start + frame_len >= end_frame:
                    done = True
                    break
            if done:
                break
        if sample_rate <= 0:
            sample_rate = _resolve_av_sample_rate(
                header_rate, fallback_sample_rate, label=label
            )

    if kept:
        waveform = np.concatenate(kept, axis=0)
    else:
        waveform = np.zeros((0, max(channels, 1)), dtype=np.float32)
    waveform = _apply_desired_channels(waveform, desired_channels)
    return waveform, np.int32(sample_rate)


@dataclass(frozen=True)
class AudioDecoder:
    """Bounded host audio decoder routing WAV/FLAC/OGG via ``soundfile`` and containers via ``av``."""

    max_samples: int | None = _MAX_DECODED_AUDIO_SAMPLES
    desired_channels: int | None = None
    allow_ffmpeg: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_samples", _resolve_max_samples(self.max_samples))
        object.__setattr__(
            self,
            "desired_channels",
            _resolve_desired_channels(self.desired_channels),
        )
        if not isinstance(self.allow_ffmpeg, bool):
            raise TypeError("allow_ffmpeg must be a boolean.")

    def _should_use_av(
        self,
        *,
        ext: str | None,
        magic: str | None,
    ) -> bool:
        return ext in AV_EXTENSIONS or magic in AV_EXTENSIONS

    def _decode_av_source(
        self,
        source: str | os.PathLike[str] | io.BytesIO,
        *,
        label: str,
        window: AudioWindow | None,
        fallback_sample_rate: int | None,
    ) -> tuple[np.ndarray, np.int32]:
        assert self.max_samples is not None
        if window is None:
            return _decode_av(
                source,
                label=label,
                max_samples=self.max_samples,
                desired_channels=self.desired_channels,
                fallback_sample_rate=fallback_sample_rate,
            )
        return _decode_av_window(
            source,
            label=label,
            max_samples=self.max_samples,
            desired_channels=self.desired_channels,
            window=window,
            fallback_sample_rate=fallback_sample_rate,
            max_preroll_samples=min(
                _MAX_DECODED_AUDIO_SAMPLES,
                max(self.max_samples, _MIN_PREROLL_DISCARD_SAMPLES),
            ),
        )

    def _decode_with_fallback(
        self,
        source_factory: Callable[[], str | os.PathLike[str] | io.BytesIO],
        *,
        ext: str | None,
        magic: str | None,
        label: str,
        window: AudioWindow | None = None,
        fallback_sample_rate: int | None = None,
    ) -> tuple[np.ndarray, np.int32]:
        assert self.max_samples is not None
        if self._should_use_av(ext=ext, magic=magic):
            if not self.allow_ffmpeg:
                raise ValueError(
                    f"{label} requires the optional acoustic-ffmpeg (av) decoder, "
                    "which is disabled on this AudioDecoder."
                )
            return self._decode_av_source(
                source_factory(),
                label=label,
                window=window,
                fallback_sample_rate=fallback_sample_rate,
            )

        sf = _import_soundfile()
        try:
            return _decode_soundfile(
                source_factory(),
                label=label,
                max_samples=self.max_samples,
                desired_channels=self.desired_channels,
                window=window,
            )
        except (sf.LibsndfileError, _UnseekableWindowError) as exc:
            if not self.allow_ffmpeg:
                if isinstance(exc, _UnseekableWindowError):
                    raise
                raise ValueError(f"Failed to decode {label}: {exc}") from exc
            try:
                return self._decode_av_source(
                    source_factory(),
                    label=label,
                    window=window,
                    fallback_sample_rate=fallback_sample_rate,
                )
            except ImportError:
                raise ValueError(
                    f"Failed to decode {label} with soundfile ({exc}); "
                    "install the acoustic-ffmpeg extra (av) for MP4/M4A/AAC/WebM containers."
                ) from exc

    def _decode_encoded_bytes(
        self,
        contents: bytes | bytearray | memoryview,
        *,
        format_hint: str | None,
        source: str,
        window: AudioWindow | None,
        fallback_sample_rate: int | None,
    ) -> tuple[np.ndarray, np.int32]:
        if not isinstance(contents, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"{source} contents must be bytes-like; got {type(contents).__name__}."
            )
        if len(contents) == 0:
            raise ValueError(f"{source} audio bytes are empty.")

        return self._decode_with_fallback(
            lambda: io.BytesIO(contents),
            ext=_normalize_format_hint(format_hint),
            magic=_sniff_container_magic(contents),
            label=source,
            window=window,
            fallback_sample_rate=fallback_sample_rate,
        )

    def _decode_encoded_file(
        self,
        path: str | os.PathLike[str],
        *,
        format_hint: str | None,
        window: AudioWindow | None,
        fallback_sample_rate: int | None,
    ) -> tuple[np.ndarray, np.int32]:
        file_path = Path(path)
        label = f"Audio {file_path}"
        if not file_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        ext = _normalize_format_hint(format_hint) or _normalize_format_hint(
            file_path.suffix
        )
        magic: str | None = None
        if ext is None or ext not in SOUNDFILE_EXTENSIONS:
            with file_path.open("rb") as handle:
                magic = _sniff_container_magic(handle.read(16))

        file_str = os.fspath(file_path)
        return self._decode_with_fallback(
            lambda: file_str,
            ext=ext,
            magic=magic,
            label=label,
            window=window,
            fallback_sample_rate=fallback_sample_rate,
        )

    def decode_bytes(
        self,
        contents: bytes | bytearray | memoryview,
        *,
        format_hint: str | None = None,
        source: str = "audio",
        fallback_sample_rate: int | None = None,
    ) -> tuple[np.ndarray, np.int32]:
        """Decode encoded audio bytes into contiguous ``float32 [T, C]`` and ``int32`` sample rate.

        ``fallback_sample_rate`` applies only when the container exposes no rate.
        """
        return self._decode_encoded_bytes(
            contents,
            format_hint=format_hint,
            source=source,
            window=None,
            fallback_sample_rate=fallback_sample_rate,
        )

    def decode_file(
        self,
        path: str | os.PathLike[str],
        *,
        format_hint: str | None = None,
        fallback_sample_rate: int | None = None,
    ) -> tuple[np.ndarray, np.int32]:
        """Decode an audio file on disk with header inspection and bounded chunk reads.

        ``fallback_sample_rate`` applies only when the container exposes no rate.
        """
        return self._decode_encoded_file(
            path,
            format_hint=format_hint,
            window=None,
            fallback_sample_rate=fallback_sample_rate,
        )

    def decode_window(
        self,
        payload: Any,
        *,
        start_time: float | None = None,
        end_time: float | None = None,
        fallback_sample_rate: int | None = None,
        format_hint: str | None = None,
        source: str = "audio",
    ) -> tuple[np.ndarray, np.int32]:
        """Decode only the ``[start_time, end_time)`` window (seconds) of encoded audio.

        Accepts encoded bytes, a file path, or a ``{"bytes", "path"}`` mapping. Full-clip
        windows (both bounds ``None`` or ``0``) delegate to ``decode_file`` /
        ``decode_bytes``; other windows seek (``soundfile``) or seek and discard a
        bounded pre-roll (PyAV), checking only the window against ``max_samples``.
        Windows past the end of the clip return ``(0, C)`` audio.
        """
        window = resolve_audio_window(start_time, end_time)
        hint = format_hint
        if isinstance(payload, Mapping):
            raw_bytes = payload.get("bytes")
            raw_path = payload.get("path")
            if hint is None and raw_path:
                hint = Path(str(raw_path)).suffix
            if raw_bytes is not None:
                payload = raw_bytes
            elif raw_path is not None:
                payload = raw_path
            else:
                raise ValueError(
                    f"{source} payload mapping must contain non-null 'bytes' or 'path'."
                )

        if isinstance(payload, (bytes, bytearray, memoryview)):
            if window is None:
                return self.decode_bytes(
                    payload,
                    format_hint=hint,
                    source=source,
                    fallback_sample_rate=fallback_sample_rate,
                )
            return self._decode_encoded_bytes(
                payload,
                format_hint=hint,
                source=source,
                window=window,
                fallback_sample_rate=fallback_sample_rate,
            )
        if isinstance(payload, (str, os.PathLike)):
            if window is None:
                return self.decode_file(
                    payload,
                    format_hint=hint,
                    fallback_sample_rate=fallback_sample_rate,
                )
            return self._decode_encoded_file(
                payload,
                format_hint=hint,
                window=window,
                fallback_sample_rate=fallback_sample_rate,
            )
        raise TypeError(
            f"{source} must be encoded bytes, a path, or a {{'bytes', 'path'}} mapping "
            f"for windowed decoding; got {type(payload).__name__}."
        )

    def decode_payload(
        self,
        payload: Any,
        *,
        fallback_sample_rate: int | None = None,
        format_hint: str | None = None,
        source: str = "audio",
    ) -> tuple[np.ndarray, np.int32]:
        """Decode bytes, file paths, HF ``Audio(decode=False)`` dicts, or raw arrays.

        When an encoded container exposes no rate of its own, a mapping's declared
        ``"sampling_rate"`` / ``"sample_rate"`` applies, then its
        ``"fallback_sample_rate"``, then ``fallback_sample_rate``. A declared mapping
        rate that contradicts the container header raises ``ValueError``.
        """
        if isinstance(payload, (bytes, bytearray, memoryview)):
            return self.decode_bytes(
                payload,
                format_hint=format_hint,
                fallback_sample_rate=fallback_sample_rate,
                source=source,
            )
        if isinstance(payload, (str, os.PathLike)):
            return self.decode_file(
                payload,
                format_hint=format_hint,
                fallback_sample_rate=fallback_sample_rate,
            )

        if isinstance(payload, Mapping):
            raw_bytes = payload.get("bytes")
            raw_path = payload.get("path")
            hint = format_hint or (Path(str(raw_path)).suffix if raw_path else None)
            declared_sr = _get(payload, "sampling_rate", SAMPLE_RATE)
            encoded_fallback = _get(
                payload,
                "sampling_rate",
                SAMPLE_RATE,
                FALLBACK_SAMPLE_RATE,
                default=fallback_sample_rate,
            )
            if raw_bytes is not None or (
                raw_path is not None
                and payload.get("array") is None
                and payload.get(WAVEFORM) is None
            ):
                if raw_bytes is not None:
                    waveform, decoded_sr = self.decode_bytes(
                        raw_bytes,
                        format_hint=hint,
                        fallback_sample_rate=encoded_fallback,
                        source=source,
                    )
                else:
                    waveform, decoded_sr = self.decode_file(
                        raw_path,
                        format_hint=hint,
                        fallback_sample_rate=encoded_fallback,
                    )
                _reject_contradicting_rate(declared_sr, decoded_sr, source=source)
                return waveform, decoded_sr
            array = _get(payload, "array", WAVEFORM)
            sr = _get(
                payload, "sampling_rate", SAMPLE_RATE, default=fallback_sample_rate
            )
            if array is None:
                raise ValueError(
                    f"{source} payload mapping must contain 'bytes', 'path', 'array', or 'waveform'."
                )
            if sr is None:
                raise ValueError(f"{source} array payload is missing a sample rate.")
            waveform = self._validate_array(array, source=source)
            return waveform, np.int32(int(sr))

        # Duck-type HF decoder-like objects exposing ``["array"]`` and ``["sampling_rate"]``.
        if not isinstance(payload, np.ndarray):
            try:
                array = payload["array"]
            except (KeyError, TypeError, IndexError):
                array = payload
            else:
                try:
                    sr = payload["sampling_rate"]
                except (KeyError, TypeError, IndexError):
                    sr = None
                if sr is None:
                    sr = fallback_sample_rate
                if sr is None:
                    raise ValueError(
                        f"{source} decoder payload is missing a sample rate."
                    )
                waveform = self._validate_array(array, source=source, layout_hint="ct")
                return waveform, np.int32(int(sr))

        if fallback_sample_rate is None:
            raise ValueError(f"{source} array payload is missing a sample rate.")
        waveform = self._validate_array(payload, source=source)
        return waveform, np.int32(int(fallback_sample_rate))

    def _validate_array(
        self,
        array: Any,
        *,
        source: str,
        layout_hint: LayoutHint = "auto",
    ) -> np.ndarray:
        assert self.max_samples is not None
        raw = np.asarray(array)
        if int(raw.size) > self.max_samples:
            raise ValueError(
                f"{source} array has {int(raw.size)} samples, exceeding the budget "
                f"of {self.max_samples} samples."
            )
        waveform = to_float32_waveform(raw, input_dtype=raw.dtype)
        waveform = standardize_waveform_layout(waveform, layout_hint=layout_hint)
        return _apply_desired_channels(waveform, self.desired_channels)


def decode_wav_bytes(
    contents: bytes | bytearray | memoryview,
    *,
    desired_channels: int | None = None,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.int32]:
    """Decode WAV bytes to contiguous ``float32 [T, C]`` and ``int32`` sample rate."""
    decoder = AudioDecoder(
        max_samples=max_samples,
        desired_channels=desired_channels,
        allow_ffmpeg=False,
    )
    return decoder.decode_bytes(contents, format_hint=".wav", source="wav")


def decode_wav_file(
    path: str | os.PathLike[str],
    *,
    desired_channels: int | None = None,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.int32]:
    """Decode a WAV file on disk to contiguous ``float32 [T, C]`` and ``int32`` sample rate."""
    decoder = AudioDecoder(
        max_samples=max_samples,
        desired_channels=desired_channels,
        allow_ffmpeg=False,
    )
    return decoder.decode_file(path, format_hint=".wav")


def decode_audio_bytes(
    contents: bytes | bytearray | memoryview,
    *,
    format_hint: str | None = None,
    desired_channels: int | None = None,
    max_samples: int | None = None,
    allow_ffmpeg: bool = True,
) -> tuple[np.ndarray, np.int32]:
    """Decode encoded audio bytes using ``AudioDecoder``."""
    decoder = AudioDecoder(
        max_samples=max_samples,
        desired_channels=desired_channels,
        allow_ffmpeg=allow_ffmpeg,
    )
    return decoder.decode_bytes(contents, format_hint=format_hint)


def decode_audio_file(
    path: str | os.PathLike[str],
    *,
    format_hint: str | None = None,
    desired_channels: int | None = None,
    max_samples: int | None = None,
    allow_ffmpeg: bool = True,
) -> tuple[np.ndarray, np.int32]:
    """Decode an audio file on disk using ``AudioDecoder``."""
    decoder = AudioDecoder(
        max_samples=max_samples,
        desired_channels=desired_channels,
        allow_ffmpeg=allow_ffmpeg,
    )
    return decoder.decode_file(path, format_hint=format_hint)


def decode_audio_payload(
    payload: Any,
    *,
    fallback_sample_rate: int | None = None,
    format_hint: str | None = None,
    desired_channels: int | None = None,
    max_samples: int | None = None,
    allow_ffmpeg: bool = True,
    source: str = "audio",
) -> tuple[np.ndarray, np.int32]:
    """Decode any supported audio payload via ``AudioDecoder``."""
    decoder = AudioDecoder(
        max_samples=max_samples,
        desired_channels=desired_channels,
        allow_ffmpeg=allow_ffmpeg,
    )
    return decoder.decode_payload(
        payload,
        fallback_sample_rate=fallback_sample_rate,
        format_hint=format_hint,
        source=source,
    )


@dataclass(frozen=True)
class DecodeAudioTransform:
    """Picklable deterministic ``HostTransform`` decoding encoded audio into ``float32 [T, C]``."""

    audio_key: str = AUDIO
    path_key: str = PATH
    output_key: str = WAVEFORM
    sample_rate_key: str = SAMPLE_RATE
    max_samples: int | None = _MAX_DECODED_AUDIO_SAMPLES
    desired_channels: int | None = None
    allow_ffmpeg: bool = True
    format_hint: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("audio_key", "path_key", "output_key", "sample_rate_key"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val:
                raise ValueError(f"{field_name} must be a non-empty string.")
        object.__setattr__(self, "max_samples", _resolve_max_samples(self.max_samples))
        object.__setattr__(
            self,
            "desired_channels",
            _resolve_desired_channels(self.desired_channels),
        )
        if not isinstance(self.allow_ffmpeg, bool):
            raise TypeError("allow_ffmpeg must be a boolean.")

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        decoder = AudioDecoder(
            max_samples=self.max_samples,
            desired_channels=self.desired_channels,
            allow_ffmpeg=self.allow_ffmpeg,
        )
        fallback_sr = _get(sample, self.sample_rate_key, "sampling_rate")
        payload_key = next(
            (
                key
                for key in (self.output_key, self.audio_key)
                if sample.get(key) is not None
            ),
            None,
        )
        if payload_key is not None:
            payload = sample[payload_key]
            waveform, sample_rate = decoder.decode_payload(
                payload,
                fallback_sample_rate=fallback_sr,
                format_hint=self.format_hint,
                source=payload_key,
            )
            if _is_encoded_payload(payload):
                _reject_contradicting_rate(fallback_sr, sample_rate, source="sample")
        elif self.path_key in sample and sample[self.path_key] is not None:
            waveform, sample_rate = decoder.decode_file(
                sample[self.path_key],
                format_hint=self.format_hint,
                fallback_sample_rate=fallback_sr,
            )
            _reject_contradicting_rate(fallback_sr, sample_rate, source="sample")
        else:
            raise ValueError(
                f"Sample must contain '{self.output_key}', '{self.audio_key}', "
                f"or '{self.path_key}' for DecodeAudioTransform."
            )

        result = dict(sample)
        if self.audio_key != self.output_key:
            result.pop(self.audio_key, None)
        result[self.output_key] = waveform
        result[self.sample_rate_key] = sample_rate
        return result


__all__ = [
    "AV_EXTENSIONS",
    "MAX_DECODED_AUDIO_BYTES",
    "MAX_DECODED_AUDIO_SAMPLES",
    "SOUNDFILE_EXTENSIONS",
    "_MAX_DECODED_AUDIO_BYTES",
    "_MAX_DECODED_AUDIO_SAMPLES",
    "AudioDecoder",
    "DecodeAudioTransform",
    "decode_audio_bytes",
    "decode_audio_file",
    "decode_audio_payload",
    "decode_wav_bytes",
    "decode_wav_file",
]
