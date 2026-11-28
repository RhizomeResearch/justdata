"""Pure-NumPy waveform segmentation, padding, AST static sizing, and HostTransform."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from justdata.acoustic.host.adapters import (
    AUDIO,
    DURATION,
    METADATA,
    SAMPLE_RATE,
    WAVEFORM,
    WAVEFORM_LENGTH,
    infer_duration,
)

SegmentPadMode = Literal["zero", "repeat", "reflect"]
PadPosition = Literal["right", "center", "random"]
TrainSegmentMode = Literal[
    "random_crop", "center_crop", "full", "sliding", "pad_or_crop"
]
EvalSegmentMode = Literal["center_crop", "full", "sliding", "multi_crop"]
DurationPolicy = Literal[
    "keep_1s",
    "pad_to_model_duration",
    "tile_to_model_duration",
    "repeat_pad_to_model_duration",
    "sliding_windows",
    "none",
]
SeedLike = (
    int
    | np.integer[Any]
    | Sequence[int]
    | np.ndarray
    | np.random.SeedSequence
    | np.random.Generator
)

VALID_PAD_MODES: frozenset[str] = frozenset({"zero", "repeat", "reflect"})
VALID_PAD_POSITIONS: frozenset[str] = frozenset({"right", "center", "random"})
VALID_TRAIN_MODES: frozenset[str] = frozenset(
    {"random_crop", "center_crop", "full", "sliding", "pad_or_crop"}
)
VALID_EVAL_MODES: frozenset[str] = frozenset(
    {"center_crop", "full", "sliding", "multi_crop"}
)
VALID_DURATION_POLICIES: frozenset[str] = frozenset(
    {
        "keep_1s",
        "pad_to_model_duration",
        "tile_to_model_duration",
        "repeat_pad_to_model_duration",
        "sliding_windows",
        "none",
    }
)


def _resolve_rng(
    rng: np.random.Generator | None,
    seed: SeedLike | None,
    *,
    required_for: str | None = None,
) -> np.random.Generator:
    if rng is not None:
        return rng
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, np.random.SeedSequence):
        return np.random.Generator(np.random.PCG64(seed))
    if seed is not None:
        if isinstance(seed, (bool, np.bool_)):
            raise TypeError("seed must be an integer, integer sequence, or Generator.")
        if isinstance(seed, (int, np.integer)):
            return np.random.Generator(np.random.PCG64(int(seed)))
        arr = np.asarray(seed)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise TypeError("seed array must have an integer dtype.")
        entropy = [int(v) & 0xFFFFFFFF for v in arr.reshape(-1).tolist()]
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
    if required_for is not None:
        raise ValueError(
            f"{required_for} is stochastic and requires a record-addressed PCG64 rng."
        )
    return np.random.Generator(np.random.PCG64(0))


def _get_field(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _as_tc(audio: Any) -> tuple[np.ndarray, int]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, np.newaxis], 1
    if arr.ndim == 2:
        return arr, 2
    raise ValueError(
        f"Waveform segmentation expects rank-1 [T] or rank-2 [T, C] audio; "
        f"got shape {tuple(arr.shape)}."
    )


def _restore_rank(
    audio: np.ndarray, rank: int, *, squeeze_mono: bool = False
) -> np.ndarray:
    if rank == 1 or (squeeze_mono and audio.shape[-1] == 1):
        return np.ascontiguousarray(audio[..., 0], dtype=np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def min_reflect_stft_length(n_fft: int) -> int:
    """Minimum waveform length required so center-reflect STFT padding never fails."""
    if isinstance(n_fft, bool) or not isinstance(n_fft, int) or n_fft <= 0:
        raise ValueError(f"n_fft must be a positive integer; got {n_fft!r}.")
    return n_fft // 2 + 1


def ensure_min_reflect_length(audio: np.ndarray, n_fft: int) -> np.ndarray:
    """Zero-pad short clips ``<= n_fft // 2`` on the right up to ``n_fft // 2 + 1``."""
    min_len = min_reflect_stft_length(n_fft)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim not in (1, 2, 3):
        raise ValueError(
            f"ensure_min_reflect_length expects rank 1, 2, or 3 audio; "
            f"got shape {tuple(arr.shape)}."
        )
    time_axis = 1 if arr.ndim == 3 else 0
    current = int(arr.shape[time_axis])
    if current >= min_len:
        return np.ascontiguousarray(arr, dtype=np.float32)
    pad_width = [(0, 0)] * arr.ndim
    pad_width[time_axis] = (0, min_len - current)
    return np.ascontiguousarray(
        np.pad(arr, pad_width, mode="constant"), dtype=np.float32
    )


def ast_waveform_buffer_length(
    input_duration: float,
    sample_rate: int,
    *,
    target_length: int,
    hop_length: int = 160,
    win_length: int = 400,
) -> int:
    """Compute the AST static waveform buffer length covering all ``target_length`` frames.

    Returns ``max(int(round(input_duration * sample_rate)), (target_length - 1) * hop_length + win_length)``.
    """
    if isinstance(input_duration, bool) or input_duration <= 0:
        raise ValueError(f"input_duration must be positive; got {input_duration!r}.")
    for name, val in (
        ("sample_rate", sample_rate),
        ("target_length", target_length),
        ("hop_length", hop_length),
        ("win_length", win_length),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{name} must be a positive integer; got {val!r}.")
    duration_samples = int(round(float(input_duration) * int(sample_rate)))
    frame_span = (int(target_length) - 1) * int(hop_length) + int(win_length)
    return max(duration_samples, frame_span)


def _padding_counts(
    current_length: int,
    target_samples: int,
    pad_position: str,
    rng: np.random.Generator | None,
    seed: SeedLike | None,
) -> tuple[int, int]:
    deficit = max(int(target_samples) - int(current_length), 0)
    if pad_position == "right":
        before = 0
    elif pad_position == "center":
        before = deficit // 2
    elif pad_position == "random":
        if deficit > 0:
            gen = _resolve_rng(rng, seed)
            before = int(gen.integers(0, deficit + 1))
        else:
            before = 0
    else:
        raise ValueError(f"Unknown audio pad_position: {pad_position!r}")
    return before, deficit - before


def _pad_zero(
    audio: np.ndarray,
    target_samples: int,
    before: int,
    after: int,
) -> np.ndarray:
    padded = np.pad(audio, ((before, after), (0, 0)), mode="constant")
    return np.ascontiguousarray(padded[:target_samples], dtype=np.float32)


def _pad_repeat(
    audio: np.ndarray,
    target_samples: int,
    before: int,
    after: int,
) -> np.ndarray:
    t = int(audio.shape[0])
    channels = int(audio.shape[1])
    if t == 0:
        return np.zeros((target_samples, channels), dtype=np.float32)
    indices = np.arange(-before, t + after, dtype=np.int64) % t
    return np.ascontiguousarray(audio[indices][:target_samples], dtype=np.float32)


def _pad_reflect(
    audio: np.ndarray,
    target_samples: int,
    before: int,
    after: int,
) -> np.ndarray:
    t = int(audio.shape[0])
    if t <= 1:
        return _pad_zero(audio, target_samples, before, after)
    period = 2 * t - 2
    indices = np.arange(-before, t + after, dtype=np.int64) % period
    indices = np.where(indices < t, indices, period - indices)
    return np.ascontiguousarray(audio[indices][:target_samples], dtype=np.float32)


def pad_waveform(
    audio: Any,
    target_samples: int,
    pad_mode: str = "zero",
    *,
    pad_position: str = "right",
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
) -> np.ndarray:
    """Pad a ``[T]`` or ``[T, C]`` waveform to ``target_samples`` using zero/repeat/reflect."""
    arr, rank = _as_tc(audio)
    target = max(int(target_samples), 1)
    before, after = _padding_counts(int(arr.shape[0]), target, pad_position, rng, seed)
    if pad_mode == "zero":
        out = _pad_zero(arr, target, before, after)
    elif pad_mode == "repeat":
        out = _pad_repeat(arr, target, before, after)
    elif pad_mode == "reflect":
        out = _pad_reflect(arr, target, before, after)
    else:
        raise ValueError(f"Unknown audio pad_mode: {pad_mode!r}")
    return _restore_rank(out, rank)


def _crop_or_pad(
    audio: np.ndarray,
    start: int,
    target_samples: int,
    pad_mode: str,
    pad_position: str,
    rng: np.random.Generator | None,
    seed: SeedLike | None,
) -> tuple[np.ndarray, int]:
    t = int(audio.shape[0])
    clipped_start = min(max(int(start), 0), max(t - 1, 0))
    available = min(target_samples, max(t - clipped_start, 0))
    cropped = audio[clipped_start : clipped_start + available]

    if int(cropped.shape[0]) < target_samples:
        padded = pad_waveform(
            cropped,
            target_samples,
            pad_mode,
            pad_position=pad_position,
            rng=rng,
            seed=seed,
        )
        valid_len = (
            available if pad_mode == "zero" else (target_samples if t > 0 else 0)
        )
        return padded, valid_len

    return np.ascontiguousarray(
        cropped[:target_samples], dtype=np.float32
    ), target_samples


def _center_start(t: int, target_samples: int) -> int:
    return max((t - target_samples) // 2, 0)


def _random_start(
    t: int,
    target_samples: int,
    rng: np.random.Generator | None,
    seed: SeedLike | None,
) -> int:
    max_start = max(t - target_samples, 0)
    if max_start <= 0:
        return 0
    gen = _resolve_rng(rng, seed)
    return int(gen.integers(0, max_start + 1))


def _multi_crop_starts(t: int, target_samples: int, num_views: int) -> np.ndarray:
    if num_views == 1:
        return np.array([_center_start(t, target_samples)], dtype=np.int32)
    max_start = max(t - target_samples, 0)
    starts = np.round(np.linspace(0.0, float(max_start), num_views))
    return starts.astype(np.int32)


def _sliding_starts(
    t: int,
    target_samples: int,
    sample_rate: int,
    *,
    clip_duration: float,
    sliding_hop_duration: float | None,
) -> np.ndarray:
    max_start = max(t - target_samples, 0)
    hop_duration = (
        float(sliding_hop_duration)
        if sliding_hop_duration is not None
        else float(clip_duration)
    )
    hop = max(int(round(hop_duration * float(sample_rate))), 1)
    starts = np.arange(0, max_start + 1, hop, dtype=np.int32)
    if starts.size == 0 or int(starts[-1]) != max_start:
        starts = np.concatenate([starts, np.array([max_start], dtype=np.int32)])
    return starts


def _view_metadata(
    starts: np.ndarray,
    lengths: np.ndarray,
    sample_rate: int,
) -> dict[str, np.ndarray]:
    sr = np.float32(sample_rate)
    starts_i32 = np.asarray(starts, dtype=np.int32)
    lengths_i32 = np.asarray(lengths, dtype=np.int32)
    return {
        "view_start_time": (starts_i32.astype(np.float32) / sr).astype(np.float32),
        "view_end_time": ((starts_i32 + lengths_i32).astype(np.float32) / sr).astype(
            np.float32
        ),
        "view_index": np.arange(starts_i32.shape[0], dtype=np.int32),
    }


def _resolve_effective_mode_and_pad(
    *,
    is_training: bool,
    train_mode: str,
    eval_mode: str,
    pad_mode: str,
    duration_policy: str,
    allow_train_sliding: bool,
) -> tuple[str, str]:
    mode = train_mode if is_training else eval_mode
    resolved_pad = pad_mode

    if duration_policy == "keep_1s":
        return "full", resolved_pad
    if duration_policy == "pad_to_model_duration":
        mode = "pad_or_crop"
        resolved_pad = "zero"
    elif duration_policy in {"tile_to_model_duration", "repeat_pad_to_model_duration"}:
        mode = "pad_or_crop"
        resolved_pad = "repeat"
    elif duration_policy == "sliding_windows":
        mode = "sliding"
    elif duration_policy != "none":
        raise ValueError(f"Unknown duration_policy: {duration_policy!r}")

    if is_training and mode == "sliding" and not allow_train_sliding:
        raise ValueError(
            "sliding segmentation is not allowed during training unless "
            "allow_train_sliding=True"
        )
    return mode, resolved_pad


def _validate_segment_fields(
    *,
    clip_duration: float,
    train_mode: str,
    eval_mode: str,
    pad_mode: str,
    pad_position: str,
    num_views: int,
    sliding_hop_duration: float | None,
    duration_policy: str,
    drop_short: bool,
    min_duration: float | None,
) -> None:
    if isinstance(clip_duration, bool) or clip_duration <= 0:
        raise ValueError(f"clip_duration must be positive; got {clip_duration!r}")
    if train_mode not in VALID_TRAIN_MODES:
        raise ValueError(f"Unknown train_mode: {train_mode!r}")
    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError(f"Unknown eval_mode: {eval_mode!r}")
    if pad_mode not in VALID_PAD_MODES:
        raise ValueError(f"Unknown audio pad_mode: {pad_mode!r}")
    if pad_position not in VALID_PAD_POSITIONS:
        raise ValueError(f"Unknown audio pad_position: {pad_position!r}")
    if isinstance(num_views, bool) or not isinstance(num_views, int) or num_views <= 0:
        raise ValueError(f"num_views must be positive; got {num_views!r}")
    if sliding_hop_duration is not None and (
        isinstance(sliding_hop_duration, bool) or sliding_hop_duration <= 0
    ):
        raise ValueError(
            f"sliding_hop_duration must be positive; got {sliding_hop_duration!r}"
        )
    if duration_policy not in VALID_DURATION_POLICIES:
        raise ValueError(f"Unknown duration_policy: {duration_policy!r}")
    if drop_short:
        raise ValueError(
            "drop_short is not supported because dataset-level filtering "
            "is not implemented"
        )
    if min_duration is not None:
        raise ValueError(
            "min_duration is not supported because dataset-level filtering "
            "is not implemented"
        )


def segment_waveform(
    audio: Any,
    sample_rate: int | np.integer[Any],
    config: Any,
    *,
    is_training: bool,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    static_length: int | None = None,
    min_reflect_n_fft: int | None = None,
    squeeze_mono: bool = False,
) -> dict[str, Any]:
    """Segment or pad a ``[T]`` or ``[T, C]`` waveform, returning audio, length, and view metadata."""
    clip_duration = float(_get_field(config, "clip_duration"))
    train_mode = str(_get_field(config, "train_mode", "random_crop"))
    eval_mode = str(_get_field(config, "eval_mode", "center_crop"))
    pad_mode = str(_get_field(config, "pad_mode", "zero"))
    pad_position = str(_get_field(config, "pad_position", "right"))
    num_views = int(_get_field(config, "num_views", 1))
    sliding_hop_duration = _get_field(config, "sliding_hop_duration", None)
    allow_train_sliding = bool(_get_field(config, "allow_train_sliding", False))
    drop_short = bool(_get_field(config, "drop_short", False))
    min_duration = _get_field(config, "min_duration", None)
    duration_policy = str(_get_field(config, "duration_policy", "none"))

    _validate_segment_fields(
        clip_duration=clip_duration,
        train_mode=train_mode,
        eval_mode=eval_mode,
        pad_mode=pad_mode,
        pad_position=pad_position,
        num_views=num_views,
        sliding_hop_duration=sliding_hop_duration,
        duration_policy=duration_policy,
        drop_short=drop_short,
        min_duration=min_duration,
    )

    arr, input_rank = _as_tc(audio)
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive; got {sr}.")
    raw_len = int(arr.shape[0])
    target_samples = (
        max(int(static_length), 1)
        if static_length is not None
        else max(int(round(clip_duration * float(sr))), 1)
    )
    mode, resolved_pad = _resolve_effective_mode_and_pad(
        is_training=is_training,
        train_mode=train_mode,
        eval_mode=eval_mode,
        pad_mode=pad_mode,
        duration_policy=duration_policy,
        allow_train_sliding=allow_train_sliding,
    )

    if mode == "full":
        if static_length is not None:
            out_tc, _ = _crop_or_pad(
                arr,
                0,
                target_samples,
                resolved_pad,
                pad_position,
                rng,
                seed,
            )
            valid_len = min(raw_len, target_samples)
        else:
            out_tc = np.ascontiguousarray(arr, dtype=np.float32)
            valid_len = raw_len
        if min_reflect_n_fft is not None:
            out_tc = ensure_min_reflect_length(out_tc, min_reflect_n_fft)
        starts = np.array([0], dtype=np.int32)
        lengths = np.array([int(out_tc.shape[0])], dtype=np.int32)
        return {
            AUDIO: _restore_rank(out_tc, input_rank, squeeze_mono=squeeze_mono),
            WAVEFORM_LENGTH: np.int32(valid_len),
            METADATA: _view_metadata(starts, lengths, sr),
        }

    if mode in {"random_crop", "center_crop", "pad_or_crop"}:
        start = (
            _random_start(raw_len, target_samples, rng, seed)
            if mode == "random_crop"
            else _center_start(raw_len, target_samples)
        )
        view_tc, valid_len = _crop_or_pad(
            arr, start, target_samples, resolved_pad, pad_position, rng, seed
        )
        if min_reflect_n_fft is not None:
            view_tc = ensure_min_reflect_length(view_tc, min_reflect_n_fft)
        starts = np.array([start], dtype=np.int32)
        lengths = np.array([int(view_tc.shape[0])], dtype=np.int32)
        return {
            AUDIO: _restore_rank(view_tc, input_rank, squeeze_mono=squeeze_mono),
            WAVEFORM_LENGTH: np.int32(valid_len),
            METADATA: _view_metadata(starts, lengths, sr),
        }

    if mode in {"multi_crop", "sliding"}:
        starts = (
            _multi_crop_starts(raw_len, target_samples, num_views)
            if mode == "multi_crop"
            else _sliding_starts(
                raw_len,
                target_samples,
                sr,
                clip_duration=clip_duration,
                sliding_hop_duration=sliding_hop_duration,
            )
        )
        views_list: list[np.ndarray] = []
        valid_len = 0
        for s in starts.tolist():
            view_tc, view_valid = _crop_or_pad(
                arr, int(s), target_samples, resolved_pad, pad_position, rng, seed
            )
            if min_reflect_n_fft is not None:
                view_tc = ensure_min_reflect_length(view_tc, min_reflect_n_fft)
            views_list.append(view_tc)
            valid_len = max(valid_len, view_valid)
        stacked = np.stack(views_list, axis=0)
        lengths = np.full(starts.shape, int(stacked.shape[1]), dtype=np.int32)
        return {
            AUDIO: _restore_rank(stacked, input_rank, squeeze_mono=squeeze_mono),
            WAVEFORM_LENGTH: np.int32(valid_len),
            METADATA: _view_metadata(starts, lengths, sr),
        }

    raise ValueError(f"Unknown segment mode: {mode!r}")


@dataclass(frozen=True)
class SegmentWaveformTransform:
    """Picklable ``HostTransform`` segmenting/padding waveforms and emitting ``waveform_length``."""

    clip_duration: float
    train_mode: TrainSegmentMode = "random_crop"
    eval_mode: EvalSegmentMode = "center_crop"
    pad_mode: SegmentPadMode = "zero"
    pad_position: PadPosition = "right"
    num_views: int = 1
    sliding_hop_duration: float | None = None
    allow_train_sliding: bool = False
    duration_policy: DurationPolicy = "none"
    is_training: bool = True
    static_length: int | None = None
    min_reflect_n_fft: int | None = None
    audio_key: str = WAVEFORM
    squeeze_mono: bool = False
    allow_sliding: bool = False

    def __post_init__(self) -> None:
        _validate_segment_fields(
            clip_duration=self.clip_duration,
            train_mode=self.train_mode,
            eval_mode=self.eval_mode,
            pad_mode=self.pad_mode,
            pad_position=self.pad_position,
            num_views=self.num_views,
            sliding_hop_duration=self.sliding_hop_duration,
            duration_policy=self.duration_policy,
            drop_short=False,
            min_duration=None,
        )
        if self.static_length is not None and (
            isinstance(self.static_length, bool)
            or not isinstance(self.static_length, int)
            or self.static_length <= 0
        ):
            raise ValueError(
                f"static_length must be a positive integer or None; got {self.static_length!r}."
            )
        if self.min_reflect_n_fft is not None:
            min_reflect_stft_length(self.min_reflect_n_fft)
        if not isinstance(self.audio_key, str) or not self.audio_key:
            raise ValueError("audio_key must be a non-empty string.")
        mode, _ = _resolve_effective_mode_and_pad(
            is_training=self.is_training,
            train_mode=self.train_mode,
            eval_mode=self.eval_mode,
            pad_mode=self.pad_mode,
            duration_policy=self.duration_policy,
            allow_train_sliding=self.allow_train_sliding,
        )
        if mode == "sliding" and not self.allow_sliding:
            raise ValueError(
                "sliding segmentation has a data-dependent number of views and "
                "cannot be assigned a fixed shape or batched; use generate_eval_views directly."
            )

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        is_training: bool,
        static_length: int | None = None,
        min_reflect_n_fft: int | None = None,
        audio_key: str = WAVEFORM,
        squeeze_mono: bool = False,
        allow_sliding: bool = False,
    ) -> SegmentWaveformTransform:
        """Build a ``SegmentWaveformTransform`` from a ``SegmentStrategyConfig`` or mapping."""
        if _get_field(config, "drop_short", False):
            raise ValueError(
                "drop_short is not supported because dataset-level filtering "
                "is not implemented"
            )
        if _get_field(config, "min_duration", None) is not None:
            raise ValueError(
                "min_duration is not supported because dataset-level filtering "
                "is not implemented"
            )
        return cls(
            clip_duration=float(_get_field(config, "clip_duration")),
            train_mode=_get_field(config, "train_mode", "random_crop"),
            eval_mode=_get_field(config, "eval_mode", "center_crop"),
            pad_mode=_get_field(config, "pad_mode", "zero"),
            pad_position=_get_field(config, "pad_position", "right"),
            num_views=int(_get_field(config, "num_views", 1)),
            sliding_hop_duration=_get_field(config, "sliding_hop_duration", None),
            allow_train_sliding=bool(_get_field(config, "allow_train_sliding", False)),
            duration_policy=_get_field(config, "duration_policy", "none"),
            is_training=is_training,
            static_length=static_length,
            min_reflect_n_fft=min_reflect_n_fft,
            audio_key=audio_key,
            squeeze_mono=squeeze_mono,
            allow_sliding=allow_sliding,
        )

    @property
    def effective_mode(self) -> str:
        mode, _ = _resolve_effective_mode_and_pad(
            is_training=self.is_training,
            train_mode=self.train_mode,
            eval_mode=self.eval_mode,
            pad_mode=self.pad_mode,
            duration_policy=self.duration_policy,
            allow_train_sliding=self.allow_train_sliding,
        )
        return mode

    @property
    def is_stochastic(self) -> bool:
        mode = self.effective_mode
        if mode == "random_crop":
            return True
        if self.pad_position == "random" and (
            mode != "full" or self.static_length is not None
        ):
            return True
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if self.is_stochastic and rng is None:
            raise ValueError(
                f"SegmentWaveformTransform(mode={self.effective_mode!r}, "
                f"pad_position={self.pad_position!r}) is stochastic and requires "
                "a record-addressed PCG64 rng."
            )
        sample_rate = int(sample[SAMPLE_RATE])
        segmented = segment_waveform(
            sample[self.audio_key],
            sample_rate,
            self,
            is_training=self.is_training,
            rng=rng,
            static_length=self.static_length,
            min_reflect_n_fft=self.min_reflect_n_fft,
            squeeze_mono=self.squeeze_mono,
        )

        raw_metadata = sample.get(METADATA)
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        if "original_duration" not in metadata and DURATION in sample:
            metadata["original_duration"] = sample[DURATION]
        view_meta = segmented[METADATA]

        out_audio = segmented[AUDIO]
        is_multi_view = self.effective_mode in {"multi_crop", "sliding"}
        if is_multi_view:
            time_axis = 1
        else:
            time_axis = 0
            # Keep sample["metadata"] strictly scalar for ArrowRecordWriter compatibility.
            metadata["view_start_time"] = np.float32(view_meta["view_start_time"][0])
            metadata["view_end_time"] = np.float32(view_meta["view_end_time"][0])
            metadata["view_index"] = np.int32(view_meta["view_index"][0])
        duration = infer_duration(int(out_audio.shape[time_axis]), sample_rate)
        metadata[DURATION] = duration

        result = dict(sample)
        result[self.audio_key] = out_audio
        result[WAVEFORM_LENGTH] = segmented[WAVEFORM_LENGTH]
        result[DURATION] = duration
        result[METADATA] = metadata
        if is_multi_view:
            result["view_metadata"] = view_meta
        return result


__all__ = [
    "DurationPolicy",
    "EvalSegmentMode",
    "PadPosition",
    "SegmentPadMode",
    "SegmentWaveformTransform",
    "TrainSegmentMode",
    "VALID_DURATION_POLICIES",
    "VALID_EVAL_MODES",
    "VALID_PAD_MODES",
    "VALID_PAD_POSITIONS",
    "VALID_TRAIN_MODES",
    "ast_waveform_buffer_length",
    "ensure_min_reflect_length",
    "min_reflect_stft_length",
    "pad_waveform",
    "segment_waveform",
]
