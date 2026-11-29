"""Deterministic acoustic evaluation views (``multi_crop`` HostTransform + ``sliding`` helper)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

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
from justdata.acoustic.host.segment import (
    DurationPolicy,
    SegmentPadMode,
    min_reflect_stft_length,
    segment_waveform,
)

StaticEvalMode = Literal["center_crop", "full", "multi_crop"]
StaticPadPosition = Literal["right", "center"]


def _get_field(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def validate_static_eval_views(config: Any) -> int | None:
    """Reject ``sliding`` for static batched pipelines and return fixed view count ``V`` if multi-crop."""
    duration_policy = str(_get_field(config, "duration_policy", "none"))
    if duration_policy == "sliding_windows":
        raise ValueError(
            "sliding segmentation has a data-dependent number of views and "
            "cannot be assigned a fixed shape or batched"
        )
    if duration_policy != "none":
        return None
    eval_mode = str(_get_field(config, "eval_mode", "center_crop"))
    if eval_mode == "sliding":
        raise ValueError(
            "sliding segmentation has a data-dependent number of views and "
            "cannot be assigned a fixed shape or batched"
        )
    if eval_mode == "multi_crop":
        num_views = int(_get_field(config, "num_views", 1))
        if num_views <= 0:
            raise ValueError(f"num_views must be positive; got {num_views}.")
        return num_views
    return None


def generate_eval_views(
    audio: Any,
    sample_rate: int | np.integer[Any],
    config: Any,
    *,
    static_length: int | None = None,
    min_reflect_n_fft: int | None = None,
    squeeze_mono: bool = False,
) -> dict[str, Any]:
    """Direct host helper generating evaluation views (including data-dependent ``sliding``)."""
    return segment_waveform(
        audio,
        sample_rate,
        config,
        is_training=False,
        rng=None,
        seed=None,
        static_length=static_length,
        min_reflect_n_fft=min_reflect_n_fft,
        squeeze_mono=squeeze_mono,
    )


@dataclass(frozen=True)
class AudioEvalViewsTransform:
    """Picklable deterministic ``HostTransform`` emitting static eval views (``[V, T]`` / ``[V, T, C]``).

    Unconditionally rejects ``sliding`` and ``duration_policy='sliding_windows'`` because
    variable view counts cannot be statically batched. Use ``generate_eval_views`` directly
    for unbatched sliding-window evaluation.
    """

    clip_duration: float
    eval_mode: StaticEvalMode = "multi_crop"
    pad_mode: SegmentPadMode = "zero"
    pad_position: StaticPadPosition = "right"
    num_views: int = 1
    duration_policy: DurationPolicy = "none"
    static_length: int | None = None
    min_reflect_n_fft: int | None = None
    audio_key: str = WAVEFORM
    squeeze_mono: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.clip_duration, bool) or self.clip_duration <= 0:
            raise ValueError(
                f"clip_duration must be positive; got {self.clip_duration!r}."
            )
        validate_static_eval_views(self)
        if self.eval_mode not in get_args(StaticEvalMode):
            raise ValueError(
                f"Unsupported static eval_mode: {self.eval_mode!r}; "
                "expected 'center_crop', 'full', or 'multi_crop'."
            )
        if self.pad_mode not in get_args(SegmentPadMode):
            raise ValueError(f"Unknown audio pad_mode: {self.pad_mode!r}")
        if self.pad_position not in get_args(StaticPadPosition):
            raise ValueError(
                f"Evaluation views require deterministic pad_position ('right' or 'center'); "
                f"got {self.pad_position!r}."
            )
        if (
            isinstance(self.num_views, bool)
            or not isinstance(self.num_views, int)
            or self.num_views <= 0
        ):
            raise ValueError(f"num_views must be positive; got {self.num_views!r}.")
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

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        audio_key: str = WAVEFORM,
        static_length: int | None = None,
        min_reflect_n_fft: int | None = None,
        squeeze_mono: bool = False,
    ) -> AudioEvalViewsTransform:
        """Build a static ``AudioEvalViewsTransform`` from a ``SegmentStrategyConfig`` or mapping."""
        validate_static_eval_views(config)
        return cls(
            clip_duration=float(_get_field(config, "clip_duration")),
            eval_mode=_get_field(config, "eval_mode", "center_crop"),
            pad_mode=_get_field(config, "pad_mode", "zero"),
            pad_position=_get_field(config, "pad_position", "right"),
            num_views=int(_get_field(config, "num_views", 1)),
            duration_policy=_get_field(config, "duration_policy", "none"),
            static_length=static_length,
            min_reflect_n_fft=min_reflect_n_fft,
            audio_key=audio_key,
            squeeze_mono=squeeze_mono,
        )

    @property
    def is_stochastic(self) -> bool:
        return False

    @property
    def emits_multi_view(self) -> bool:
        return self.duration_policy == "none" and self.eval_mode == "multi_crop"

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        sample_rate = int(sample[SAMPLE_RATE])
        views = generate_eval_views(
            sample[self.audio_key],
            sample_rate,
            self,
            static_length=self.static_length,
            min_reflect_n_fft=self.min_reflect_n_fft,
            squeeze_mono=self.squeeze_mono,
        )
        raw_metadata = sample.get(METADATA)
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        if "original_duration" not in metadata and DURATION in sample:
            metadata["original_duration"] = sample[DURATION]
        view_meta = views[METADATA]

        out_audio = views[AUDIO]
        time_axis = 1 if self.emits_multi_view else 0
        if not self.emits_multi_view:
            metadata["view_start_time"] = np.float32(view_meta["view_start_time"][0])
            metadata["view_end_time"] = np.float32(view_meta["view_end_time"][0])
            metadata["view_index"] = np.int32(view_meta["view_index"][0])
        duration = infer_duration(int(out_audio.shape[time_axis]), sample_rate)
        metadata[DURATION] = duration

        result = dict(sample)
        result[self.audio_key] = out_audio
        result[WAVEFORM_LENGTH] = views[WAVEFORM_LENGTH]
        result[DURATION] = duration
        result[METADATA] = metadata
        if self.emits_multi_view:
            result["view_metadata"] = view_meta
        return result


EvalViewsTransform = AudioEvalViewsTransform
MultiCropEvalViewsTransform = AudioEvalViewsTransform


def make_eval_views(
    config: Any,
    *,
    audio_key: str = WAVEFORM,
    static_length: int | None = None,
    min_reflect_n_fft: int | None = None,
    squeeze_mono: bool = False,
    allow_sliding: bool = False,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a sample-level eval views transform (rejecting ``sliding`` unless opted in)."""
    if not allow_sliding:
        return AudioEvalViewsTransform.from_config(
            config,
            audio_key=audio_key,
            static_length=static_length,
            min_reflect_n_fft=min_reflect_n_fft,
            squeeze_mono=squeeze_mono,
        )

    def _eval_views(sample: dict[str, Any]) -> dict[str, Any]:
        sample_rate = int(sample[SAMPLE_RATE])
        views = generate_eval_views(
            sample[audio_key],
            sample_rate,
            config,
            static_length=static_length,
            min_reflect_n_fft=min_reflect_n_fft,
            squeeze_mono=squeeze_mono,
        )
        raw_metadata = sample.get(METADATA)
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        metadata.update(views[METADATA])
        result = dict(sample)
        result[audio_key] = views[AUDIO]
        result[WAVEFORM_LENGTH] = views[WAVEFORM_LENGTH]
        result[METADATA] = metadata
        return result

    return _eval_views


__all__ = [
    "AudioEvalViewsTransform",
    "EvalViewsTransform",
    "MultiCropEvalViewsTransform",
    "StaticEvalMode",
    "StaticPadPosition",
    "generate_eval_views",
    "make_eval_views",
    "validate_static_eval_views",
]
