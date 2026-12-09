"""JAX-free declarative acoustic configs, augmentation configs, and ``AudioPreset`` spec."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
import math
from types import MappingProxyType
from typing import Any, Literal, Self, get_args

from xylax.acoustic.schema import (
    AST_MIX_LABEL,
    AST_MIX_LAMBDA,
    AST_MIX_WAVEFORM,
    AUDIO,
    DURATION,
    END_TIME,
    FEATURES,
    LABEL,
    METADATA,
    ORIGINAL_SAMPLE_RATE,
    PATH,
    SAMPLE_RATE,
    START_TIME,
    WAVEFORM,
)
from xylax.core.protocols import (
    ArraySpec,
    BatchSchema,
    HostTransform,
    LabelMixMode,
    MixingScope,
    PipelineMode,
    ResolvedCutpoint,
)
from xylax.core.specs import (
    HostStage,
    PipelinePlan,
    PipelineSpec,
    SelectInputKeys,
    _SerializableConfig,
    coordinate_schema_fields,
    get_config_field as _get_field,
)

# Top-level source keys a full (uncached) AudioPreset plan consumes; SelectInputKeys
# strips the rest at HostStage.preprocess[0].
_AUDIO_INPUT_KEYS: tuple[str, ...] = (
    AUDIO,
    DURATION,
    END_TIME,
    LABEL,
    METADATA,
    ORIGINAL_SAMPLE_RATE,
    PATH,
    SAMPLE_RATE,
    "sampling_rate",
    START_TIME,
    WAVEFORM,
)
_AST_MIX_INPUT_KEYS: tuple[str, ...] = (AST_MIX_LABEL, AST_MIX_LAMBDA, AST_MIX_WAVEFORM)
_AUDIO_REQUIRED_INPUT_KEYS: tuple[tuple[str, ...], ...] = ((WAVEFORM, AUDIO, PATH),)

WaveformLayout = Literal["bt", "btc"]
FeatureLayout = Literal["btf", "bft", "bcft", "btfc"]
AudioLayout = Literal[WaveformLayout, FeatureLayout]
OutputKind = Literal["waveform", "features"]
AudioDtype = Literal["float32", "float16", "bfloat16"]
SegmentPadMode = Literal["zero", "repeat", "reflect"]
DurationPolicy = Literal[
    "keep_1s",
    "pad_to_model_duration",
    "tile_to_model_duration",
    "repeat_pad_to_model_duration",
    "sliding_windows",
    "none",
]
# "text" labels have no array encoding, so device label transforms take only these modes.
ArrayLabelMode = Literal["index", "one_hot", "multi_hot", "event_frames"]
LabelTransformMode = Literal[ArrayLabelMode, "text"]
ResamplerMode = Literal["soxr", "identity"]
ResampleQuality = Literal["QQ", "LQ", "MQ", "HQ", "VHQ"]
FilterbankImpl = Literal[
    "kaldi_compatible",
    "slaney",
    "htk",
    "torchaudio",
    "efficientat_kaldi",
]
AudioDomain = Literal["waveform", "spectrogram"]
ShiftMode = Literal["roll", "zero"]
NoiseKind = Literal["white", "pink", "brown"]
CodecKind = Literal["mulaw", "alaw", "mp3_proxy"]
WaveformAugmentName = Literal[
    "random_gain",
    "time_shift",
    "random_time_shift",
    "random_crop",
    "additive_noise",
    "colored_noise",
    "polarity_inversion",
    "random_clipping",
    "dynamic_range_compression",
    "rir_convolution",
    "speed_perturb",
    "codec_simulation",
]
CutMixAxes = Literal["time", "frequency", "time_frequency"]
MixStyleMode = Literal["global", "frequency", "channel"]
TrainSegmentMode = Literal[
    "random_crop", "center_crop", "full", "sliding", "pad_or_crop"
]
EvalSegmentMode = Literal["center_crop", "full", "sliding", "multi_crop"]
PadPosition = Literal["right", "center", "random"]
PresetChannelStrategy = Literal["mono_mean", "mono_left", "mono_right", "keep"]
# "lufs" needs a loudness target the host preprocessing transform does not take.
WaveformNormMode = Literal["none", "peak", "rms"]
WaveformNormalization = Literal[WaveformNormMode, "lufs"]
WindowKind = Literal["hann", "hamming", "povey", "rectangular"]
STFTPadMode = Literal["reflect", "constant"]
MelScale = Literal["htk", "slaney"]
MelNorm = Literal["none", "slaney"]
LogKind = Literal["log", "log10", "db", "pcen"]
FrontendName = Literal[
    "raw_waveform",
    "ast_kaldi_fbank",
    "beats_fbank",
    "whisper_logmel",
    "stft_magnitude",
    "mel_power",
    "logmel",
    "efficientat_logmel",
    "kaldi_fbank",
    "mfcc",
    "pcen_mel",
]
FeatureNormKind = Literal[
    "none",
    "dataset_mean_std",
    "per_clip_mean_std",
    "per_frequency_mean_std",
    "kaldi_cmvn",
    "checkpoint_mean_std",
    "affine",
]

_SUPPORTED_CUTPOINTS: tuple[str, ...] = get_args(ResolvedCutpoint)
_VALID_START_CUTPOINTS: frozenset[str | None] = frozenset({None, *_SUPPORTED_CUTPOINTS})
_AST_TIME_AXIS: dict[str, int] = {"btf": 0, "bft": 1, "bcft": 2, "btfc": 0}
_WAVEFORM_AUG_NAMES: frozenset[str] = frozenset(get_args(WaveformAugmentName))
# Each filterbank hard-codes its mel scale and normalization; only `htk` reads
# `mel_norm`, so any other combination would be hashed but silently ignored.
_FILTERBANK_SCALE_AND_NORMS: dict[
    FilterbankImpl, tuple[MelScale, tuple[MelNorm, ...]]
] = {
    "slaney": ("slaney", ("slaney",)),
    "htk": ("htk", get_args(MelNorm)),
    "kaldi_compatible": ("htk", ("none",)),
    "torchaudio": ("htk", ("none",)),
    "efficientat_kaldi": ("htk", ("none",)),
}


def _ensure_literal(field_name: str, value: Any, allowed: set[Any]) -> None:
    if value not in allowed:
        choices = ", ".join(repr(v) for v in sorted(allowed, key=str))
        raise ValueError(f"{field_name} must be one of {choices}; got {value!r}")


def _ensure_positive(field_name: str, value: int | float | None) -> None:
    if (
        value is None
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{field_name} must be positive; got {value!r}")


def _ensure_probability(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 <= value <= 1.0)
    ):
        raise ValueError(f"{name} must be in [0, 1]; got {value!r}")


def _ensure_order(
    name_min: str, min_value: float, name_max: str, max_value: float
) -> None:
    if min_value > max_value:
        raise ValueError(f"{name_min} must be <= {name_max}")


def _tuple_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    return value


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, Mapping):
        return {
            str(k): _to_plain_dict(v)
            if (isinstance(v, Mapping) or (is_dataclass(v) and not isinstance(v, type)))
            else v
            for k, v in obj.items()
        }
    raise TypeError(f"Expected a FrontendConfig or mapping, got {type(obj).__name__}.")


_SPECTROGRAM_AUG_NAMES: frozenset[str] = frozenset(
    {
        "spec_augment",
        "specaugment",
        "frequency_mask",
        "time_mask",
        "spectrogram_time_roll",
        "mel_bin_shift",
        "time_frequency_erasing",
        "random_eq",
        "patchout",
        "passt_patchout",
    }
)
_BATCH_AUG_NAMES: frozenset[str] = frozenset(
    {
        "wavmix",
        "mixup",
        "cutmix",
        "cutmix_spec",
        "batch_mixstyle",
        "mixstyle",
        "frequency_mixstyle",
    }
)
_BATCH_ALIASES: dict[str, str] = {
    "cutmix": "cutmix_spec",
    "mixstyle": "batch_mixstyle",
}


def _as_dict_if_structured(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Expected a dataclass or mapping, got {type(value).__name__}.")


def _normalize_aug_specs(
    raw: Any,
    *,
    canonical: Mapping[str, str] | None = None,
    expand_dataclasses: bool = True,
) -> list[dict[str, Any]]:
    if raw is None or raw is False:
        return []
    alias = canonical or {}
    if isinstance(raw, str):
        return [{"name": alias.get(raw, raw)}]
    if isinstance(raw, Mapping):
        if "name" in raw:
            spec = dict(raw)
            name = str(spec["name"])
            spec["name"] = alias.get(name, name)
            return [spec]
        specs: list[dict[str, Any]] = []
        for raw_name, val in raw.items():
            if val is None or val is False:
                continue
            name = alias.get(str(raw_name), str(raw_name))
            if val is True:
                specs.append({"name": name})
            elif isinstance(val, Mapping):
                specs.append({"name": name, **dict(val)})
            elif expand_dataclasses and is_dataclass(val) and not isinstance(val, type):
                specs.append({"name": name, **asdict(val)})
            else:
                specs.append({"name": name, "config": val})
        return specs
    if isinstance(raw, Sequence):
        specs = []
        for item in raw:
            specs.extend(
                _normalize_aug_specs(
                    item,
                    canonical=alias,
                    expand_dataclasses=expand_dataclasses,
                )
            )
        return specs
    raise TypeError(
        f"Unsupported augmentation specification type: {type(raw).__name__}"
    )


def _unwrap_spec_kwargs(spec: Mapping[str, Any]) -> dict[str, Any]:
    kwargs = dict(spec)
    kwargs.pop("name", None)
    nested = kwargs.pop("config", None)
    if nested is not None:
        merged = _as_dict_if_structured(nested)
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        return merged
    return kwargs


def _extract_device_aug_specs(
    preset: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(spectrogram_specs, batch_specs)`` extracted from ``preset``."""
    train_augment = _get_field(preset, "train_augment", None) or {}
    if not isinstance(train_augment, Mapping):
        train_augment = {}

    raw_spec = _get_field(preset, "spectrogram_augmentations", None)
    if raw_spec is None:
        if "spectrogram" in train_augment:
            raw_spec = train_augment["spectrogram"]
        else:
            raw_spec = {
                k: v for k, v in train_augment.items() if k in _SPECTROGRAM_AUG_NAMES
            }

    raw_batch = _get_field(preset, "batch_augmentations", None)
    if raw_batch is None:
        if "batch" in train_augment:
            raw_batch = train_augment["batch"]
        else:
            raw_batch = {
                k: v for k, v in train_augment.items() if k in _BATCH_AUG_NAMES
            }

    spec_specs = _normalize_aug_specs(
        raw_spec, canonical={"patchout": "passt_patchout"}
    )
    batch_specs = _normalize_aug_specs(raw_batch, canonical=_BATCH_ALIASES)

    # Promote batch-level mixstyle specs declared under spectrogram augmentations.
    kept_spec_specs: list[dict[str, Any]] = []
    for spec in spec_specs:
        name = spec["name"]
        if name == "none":
            continue
        if name == "mixstyle":
            promoted = dict(spec)
            promoted["name"] = "batch_mixstyle"
            promoted.setdefault("mix", "global")
            batch_specs.append(promoted)
        elif name == "frequency_mixstyle":
            promoted = dict(spec)
            promoted["name"] = "batch_mixstyle"
            promoted.setdefault("mix", "frequency")
            batch_specs.append(promoted)
        else:
            kept_spec_specs.append(spec)

    filtered_batch = [s for s in batch_specs if s["name"] != "none"]
    return kept_spec_specs, filtered_batch


def _collect_acoustic_backend_versions() -> dict[str, str]:
    """Return installed audio backend versions without importing JAX or C extensions."""
    versions: dict[str, str] = {}
    for pkg in ("soundfile", "soxr", "av"):
        try:
            versions[pkg] = package_version(pkg)
        except PackageNotFoundError:
            continue
    return dict(sorted(versions.items()))


def _validate_acoustic_compile_args(
    mode: PipelineMode,
    start_cutpoint: str | None,
    mixing_scope: MixingScope,
    data_shards: int,
) -> None:
    if mode not in get_args(PipelineMode):
        raise ValueError(f"`mode` must be 'train' or 'eval'; got {mode!r}.")
    if start_cutpoint not in _VALID_START_CUTPOINTS:
        raise ValueError(
            f"Unsupported `start_cutpoint`: {start_cutpoint!r}. "
            f"Expected one of {sorted(str(c) for c in _VALID_START_CUTPOINTS if c is not None)} or None."
        )
    if mixing_scope not in get_args(MixingScope):
        raise ValueError(
            f"Unsupported `mixing_scope`: {mixing_scope!r}; expected 'per_device' or 'global'."
        )
    if (
        isinstance(data_shards, bool)
        or not isinstance(data_shards, int)
        or data_shards < 1
    ):
        raise ValueError(
            f"`data_shards` must be a positive integer; got {data_shards!r}."
        )


def _resolve_static_segment_views(
    segment: Any,
    *,
    mode: PipelineMode = "eval",
    default_eval_mode: str | None = None,
) -> int | None:
    """Reject sliding segmentation for static pipelines and return multi-crop view count."""
    if segment is None:
        return None
    duration_policy = _get_field(segment, "duration_policy", "none")
    if duration_policy == "sliding_windows":
        raise ValueError(
            "sliding segmentation has a data-dependent number of views and "
            "cannot be assigned a fixed shape or batched; use generate_eval_views directly."
        )
    if duration_policy not in (None, "none"):
        return None
    eval_mode = _get_field(segment, "eval_mode", default_eval_mode)
    active_mode = (
        eval_mode if mode == "eval" else _get_field(segment, "train_mode", None)
    )
    if active_mode == "sliding":
        raise ValueError(
            "sliding segmentation has a data-dependent number of views and "
            "cannot be assigned a fixed shape or batched; use generate_eval_views directly."
        )
    if mode == "eval" and eval_mode == "multi_crop":
        num_views = int(_get_field(segment, "num_views", 1))
        if num_views <= 0:
            raise ValueError(f"num_views must be positive; got {num_views}.")
        return num_views
    return None


def compute_num_frames(
    num_samples: int,
    *,
    n_fft: int,
    win_length: int,
    hop_length: int,
    center: bool,
) -> int:
    """Compute the number of STFT frames for ``pad_end=False`` framing."""
    pad = n_fft // 2 if center else 0
    numerator = num_samples + 2 * pad - win_length
    if numerator < 0:
        return 0
    return 1 + numerator // hop_length


def unbatched_shape_for_layout(
    layout: AudioLayout,
    *,
    output_kind: OutputKind,
    time: int | None,
    frequency: int | None = None,
    channels: int | None = None,
) -> tuple[int | None, ...]:
    """Return unbatched model input shape for ``layout`` and ``output_kind``."""
    if output_kind == "waveform":
        if layout == "bt":
            return (time,)
        if layout == "btc":
            return (time, channels)
        raise ValueError(f"Layout {layout!r} is not valid for waveform output")

    if output_kind != "features":
        raise ValueError(f"Unknown acoustic output kind: {output_kind!r}")

    if layout == "btf":
        return (time, frequency)
    if layout == "bft":
        return (frequency, time)
    if layout == "bcft":
        return (channels, frequency, time)
    if layout == "btfc":
        return (time, frequency, channels)
    raise ValueError(f"Layout {layout!r} is not valid for feature output")


@dataclass(frozen=True)
class RandomGainConfig(_SerializableConfig):
    prob: float = 0.5
    min_db: float = -12.0
    max_db: float = 12.0

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        _ensure_order("min_db", self.min_db, "max_db", self.max_db)
        return self


@dataclass(frozen=True)
class RandomTimeShiftConfig(_SerializableConfig):
    prob: float = 0.5
    max_shift_seconds: float = 0.5
    mode: ShiftMode = "roll"

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        if self.max_shift_seconds < 0:
            raise ValueError("max_shift_seconds must be non-negative")
        if self.mode not in get_args(ShiftMode):
            raise ValueError("mode must be one of 'roll' or 'zero'")
        return self


@dataclass(frozen=True)
class AdditiveNoiseConfig(_SerializableConfig):
    prob: float = 0.5
    snr_db_min: float = 5.0
    snr_db_max: float = 30.0
    noise_kind: NoiseKind = "white"

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        _ensure_order("snr_db_min", self.snr_db_min, "snr_db_max", self.snr_db_max)
        if self.noise_kind not in get_args(NoiseKind):
            raise ValueError("noise_kind must be one of 'white', 'pink', or 'brown'")
        return self


@dataclass(frozen=True)
class RandomClippingConfig(_SerializableConfig):
    prob: float = 0.2
    min_threshold: float = 0.2
    max_threshold: float = 1.0

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        if self.min_threshold <= 0 or self.max_threshold <= 0:
            raise ValueError("clipping thresholds must be positive")
        _ensure_order(
            "min_threshold",
            self.min_threshold,
            "max_threshold",
            self.max_threshold,
        )
        return self


@dataclass(frozen=True)
class DynamicRangeCompressionConfig(_SerializableConfig):
    prob: float = 0.3
    threshold_db_min: float = -30.0
    threshold_db_max: float = -6.0
    ratio_min: float = 2.0
    ratio_max: float = 8.0

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        _ensure_order(
            "threshold_db_min",
            self.threshold_db_min,
            "threshold_db_max",
            self.threshold_db_max,
        )
        if self.ratio_min < 1.0 or self.ratio_max < 1.0:
            raise ValueError("compression ratios must be >= 1")
        _ensure_order("ratio_min", self.ratio_min, "ratio_max", self.ratio_max)
        return self


@dataclass(frozen=True)
class RIRConvolutionConfig(_SerializableConfig):
    prob: float = 0.3
    rir_dataset: str | None = None
    normalize_ir: bool = True
    compensate_delay: bool = True

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        if self.rir_dataset is not None:
            raise ValueError(
                "rir_dataset loading is not implemented; pass an explicit rir array "
                "to RIRConvolution"
            )
        return self


@dataclass(frozen=True)
class SpeedPerturbConfig(_SerializableConfig):
    prob: float = 0.3
    rates: tuple[float, ...] = (0.9, 1.0, 1.1)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rates", tuple(self.rates))
        self.validate()

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        if not self.rates:
            raise ValueError("rates must be non-empty")
        if any(rate <= 0 for rate in self.rates):
            raise ValueError("all speed perturb rates must be positive")
        return self


@dataclass(frozen=True)
class CodecSimulationConfig(_SerializableConfig):
    prob: float = 0.2
    codec: CodecKind = "mulaw"

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        if self.codec not in get_args(CodecKind):
            raise ValueError("codec must be one of 'mulaw', 'alaw', or 'mp3_proxy'")
        return self


@dataclass(frozen=True)
class AudioMixupConfig(_SerializableConfig):
    alpha: float
    prob: float
    label_mode: LabelMixMode

    def validate(self) -> Self:
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        _ensure_probability("prob", self.prob)
        if self.label_mode not in get_args(LabelMixMode):
            raise ValueError(
                "label_mode must be one of 'single_label', 'multi_label', or "
                "'event_frames'"
            )
        return self


@dataclass(frozen=True)
class AudioCutMixSpecConfig(_SerializableConfig):
    alpha: float
    prob: float
    axes: CutMixAxes

    def validate(self) -> Self:
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        _ensure_probability("prob", self.prob)
        if self.axes not in get_args(CutMixAxes):
            raise ValueError(
                "axes must be one of 'time', 'frequency', or 'time_frequency'"
            )
        return self


@dataclass(frozen=True)
class AudioWavMixConfig(_SerializableConfig):
    alpha: float
    prob: float

    def validate(self) -> Self:
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        _ensure_probability("prob", self.prob)
        return self


@dataclass(frozen=True)
class AudioBatchMixStyleConfig(_SerializableConfig):
    prob: float
    mix: MixStyleMode

    def validate(self) -> Self:
        _ensure_probability("prob", self.prob)
        if self.mix not in get_args(MixStyleMode):
            raise ValueError("mix must be one of 'global', 'frequency', or 'channel'")
        return self


@dataclass(frozen=True)
class AudioPreprocessConfig(_SerializableConfig):
    target_sample_rate: int
    dtype: Literal["float32"] = "float32"
    waveform_range: Literal["[-1,1]"] = "[-1,1]"
    channel_strategy: PresetChannelStrategy = "mono_mean"
    resampler: ResamplerMode = "soxr"
    normalize_waveform: WaveformNormalization = "none"
    remove_dc_offset: bool = False
    clip_value: float | None = None
    cache_after_resample: bool = True

    def validate(self) -> Self:
        _ensure_positive("target_sample_rate", self.target_sample_rate)
        _ensure_literal("dtype", self.dtype, {"float32"})
        _ensure_literal("waveform_range", self.waveform_range, {"[-1,1]"})
        _ensure_literal(
            "channel_strategy",
            self.channel_strategy,
            set(get_args(PresetChannelStrategy)),
        )
        _ensure_literal("resampler", self.resampler, set(get_args(ResamplerMode)))
        _ensure_literal(
            "normalize_waveform",
            self.normalize_waveform,
            set(get_args(WaveformNormalization)),
        )
        if self.clip_value is not None and self.clip_value <= 0:
            raise ValueError("clip_value must be positive when set")
        if self.cache_after_resample is not True:
            raise ValueError(
                "cache_after_resample must be True; it is a hash-only field "
                "(caching is controlled by CachePolicy) kept so preset hashes stay "
                f"stable; got {self.cache_after_resample!r}"
            )
        return self


@dataclass(frozen=True)
class SegmentStrategyConfig(_SerializableConfig):
    clip_duration: float
    train_mode: TrainSegmentMode
    eval_mode: EvalSegmentMode
    pad_mode: SegmentPadMode
    pad_position: PadPosition
    num_views: int = 1
    sliding_hop_duration: float | None = None
    allow_train_sliding: bool = False
    drop_short: bool = False
    min_duration: float | None = None
    duration_policy: DurationPolicy = "none"

    def validate(self) -> Self:
        _ensure_positive("clip_duration", self.clip_duration)
        _ensure_literal("train_mode", self.train_mode, set(get_args(TrainSegmentMode)))
        _ensure_literal("eval_mode", self.eval_mode, set(get_args(EvalSegmentMode)))
        _ensure_literal("pad_mode", self.pad_mode, set(get_args(SegmentPadMode)))
        _ensure_literal("pad_position", self.pad_position, set(get_args(PadPosition)))
        _ensure_positive("num_views", self.num_views)
        if self.sliding_hop_duration is not None:
            _ensure_positive("sliding_hop_duration", self.sliding_hop_duration)
        _ensure_literal(
            "duration_policy",
            self.duration_policy,
            set(get_args(DurationPolicy)),
        )
        if self.drop_short:
            raise ValueError(
                "drop_short is not supported because dataset-level filtering "
                "is not implemented"
            )
        if self.min_duration is not None:
            raise ValueError(
                "min_duration is not supported because dataset-level filtering "
                "is not implemented"
            )
        return self


@dataclass(frozen=True)
class STFTConfig(_SerializableConfig):
    sample_rate: int
    n_fft: int
    win_length: int
    hop_length: int
    window: WindowKind = "hann"
    window_periodic: bool = True
    periodic: bool | None = None
    center: bool = True
    pad_mode: STFTPadMode = "reflect"
    power: float = 2.0
    normalized: bool = False
    onesided: bool = True
    eps: float = 1e-10

    def __post_init__(self) -> None:
        if self.periodic is not None:
            object.__setattr__(self, "window_periodic", bool(self.periodic))
            object.__setattr__(self, "periodic", None)
        self.validate()

    def validate(self) -> Self:
        _ensure_positive("sample_rate", self.sample_rate)
        _ensure_positive("n_fft", self.n_fft)
        _ensure_positive("win_length", self.win_length)
        _ensure_positive("hop_length", self.hop_length)
        if self.win_length > self.n_fft:
            raise ValueError("win_length must be <= n_fft")
        _ensure_literal("window", self.window, set(get_args(WindowKind)))
        _ensure_literal("pad_mode", self.pad_mode, set(get_args(STFTPadMode)))
        _ensure_positive("power", self.power)
        _ensure_positive("eps", self.eps)
        return self


@dataclass(frozen=True)
class MelConfig(_SerializableConfig):
    n_mels: int
    f_min: float = 0.0
    f_max: float | None = None
    mel_scale: MelScale = "htk"
    mel_norm: MelNorm = "none"
    filterbank_impl: FilterbankImpl = "kaldi_compatible"

    def validate(self) -> Self:
        _ensure_positive("n_mels", self.n_mels)
        if self.f_min < 0:
            raise ValueError("f_min must be non-negative")
        if self.f_max is not None and self.f_max <= self.f_min:
            raise ValueError("f_max must be greater than f_min")
        _ensure_literal("mel_scale", self.mel_scale, set(get_args(MelScale)))
        _ensure_literal("mel_norm", self.mel_norm, set(get_args(MelNorm)))
        _ensure_literal(
            "filterbank_impl",
            self.filterbank_impl,
            set(get_args(FilterbankImpl)),
        )
        scale, norms = _FILTERBANK_SCALE_AND_NORMS[self.filterbank_impl]
        if self.mel_scale != scale or self.mel_norm not in norms:
            allowed_norms = " or ".join(repr(norm) for norm in norms)
            raise ValueError(
                f"filterbank_impl={self.filterbank_impl!r} requires "
                f"mel_scale={scale!r} and mel_norm={allowed_norms}; got "
                f"mel_scale={self.mel_scale!r}, mel_norm={self.mel_norm!r}"
            )
        return self


@dataclass(frozen=True)
class LogCompressionConfig(_SerializableConfig):
    kind: LogKind = "log"
    amin: float = 1e-10
    ref: float | Literal["max"] = 1.0
    top_db: float | None = None
    log_offset: float = 0.0
    alpha: float = 0.98
    delta: float = 2.0
    r: float = 0.5
    smooth_coef: float = 0.025
    eps: float = 1e-6

    def validate(self) -> Self:
        _ensure_literal("kind", self.kind, set(get_args(LogKind)))
        _ensure_positive("amin", self.amin)
        if self.ref != "max":
            _ensure_positive("ref", self.ref)
        if self.top_db is not None:
            _ensure_positive("top_db", self.top_db)
        if self.log_offset < 0:
            raise ValueError("log_offset must be non-negative")
        _ensure_positive("delta", self.delta)
        _ensure_positive("eps", self.eps)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not 0.0 < self.r <= 1.0:
            raise ValueError("r must be in (0, 1]")
        if not 0.0 < self.smooth_coef <= 1.0:
            raise ValueError("smooth_coef must be in (0, 1]")
        return self


@dataclass(frozen=True)
class FeatureNormConfig(_SerializableConfig):
    kind: FeatureNormKind = "none"
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    scale: tuple[float, ...] | float | None = None
    bias: tuple[float, ...] | float | None = None
    axes: tuple[str, ...] = ()
    eps: float = 1e-6

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", _tuple_value(self.mean))
        object.__setattr__(self, "std", _tuple_value(self.std))
        object.__setattr__(self, "scale", _tuple_value(self.scale))
        object.__setattr__(self, "bias", _tuple_value(self.bias))
        object.__setattr__(self, "axes", _tuple_value(self.axes))
        self.validate()

    def validate(self) -> Self:
        _ensure_literal("kind", self.kind, set(get_args(FeatureNormKind)))
        for field_name, value in (("mean", self.mean), ("std", self.std)):
            if value is not None and not isinstance(value, tuple):
                raise ValueError(
                    f"{field_name} must be a tuple of floats or None; "
                    "path references are not supported"
                )
        for field_name, value in (("scale", self.scale), ("bias", self.bias)):
            if value is not None and not isinstance(value, (tuple, int, float)):
                raise ValueError(f"{field_name} must be a tuple, number, or None")
        if not isinstance(self.axes, tuple):
            raise ValueError("axes must be a tuple")
        _ensure_positive("eps", self.eps)
        return self


def _reject_ast_frontend_norm(frontend: Any) -> None:
    """Reject ``frontend.norm`` on ``ast_kaldi_fbank``, whose ops never apply it."""
    norm_kind = str(_get_field(_get_field(frontend, "norm"), "kind", "none"))
    if norm_kind != "none":
        raise ValueError(
            f"ast_kaldi_fbank does not apply frontend.norm (kind={norm_kind!r}); "
            "AST fbanks are normalized by ASTNormalizeFbankOp with "
            "train_augment['ast'] 'mean'/'std'."
        )


@dataclass(frozen=True)
class FrontendConfig(_SerializableConfig):
    name: FrontendName
    stft: STFTConfig | None = None
    mel: MelConfig | None = None
    log: LogCompressionConfig | None = None
    norm: FeatureNormConfig = FeatureNormConfig()
    n_mfcc: int = 13

    def __post_init__(self) -> None:
        if isinstance(self.stft, Mapping):
            object.__setattr__(self, "stft", STFTConfig.from_dict(self.stft))
        if isinstance(self.mel, Mapping):
            object.__setattr__(self, "mel", MelConfig.from_dict(self.mel))
        if isinstance(self.log, Mapping):
            object.__setattr__(self, "log", LogCompressionConfig.from_dict(self.log))
        if isinstance(self.norm, Mapping):
            object.__setattr__(self, "norm", FeatureNormConfig.from_dict(self.norm))
        self.validate()

    def validate(self) -> Self:
        _ensure_literal(
            "name",
            self.name,
            set(get_args(FrontendName)),
        )
        if self.stft is not None and not isinstance(self.stft, STFTConfig):
            raise ValueError("stft must be an STFTConfig or None")
        if self.mel is not None and not isinstance(self.mel, MelConfig):
            raise ValueError("mel must be a MelConfig or None")
        if self.log is not None and not isinstance(self.log, LogCompressionConfig):
            raise ValueError("log must be a LogCompressionConfig or None")
        if not isinstance(self.norm, FeatureNormConfig):
            raise ValueError("norm must be a FeatureNormConfig")
        if self.name == "ast_kaldi_fbank":
            _reject_ast_frontend_norm(self)
        if (
            self.stft is not None
            and self.mel is not None
            and self.mel.f_max is not None
        ):
            nyquist = self.stft.sample_rate / 2
            if self.mel.f_max > nyquist:
                raise ValueError(
                    f"f_max must not exceed Nyquist frequency: mel.f_max="
                    f"{self.mel.f_max} > stft.sample_rate / 2 = {nyquist}"
                )
        _ensure_positive("n_mfcc", self.n_mfcc)
        return self


@dataclass(frozen=True)
class LabelTransformConfig(_SerializableConfig):
    mode: LabelTransformMode
    num_classes: int | None = None
    class_names: tuple[str, ...] | None = None
    smoothing: float = 0.0
    keep_hard_label_in_metadata: bool = True
    num_frames: int | None = None
    frame_hop_seconds: float | None = None
    hop_length: int | None = None
    sample_rate: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "class_names", _tuple_value(self.class_names))
        self.validate()

    def validate(self) -> Self:
        _ensure_literal("mode", self.mode, set(get_args(LabelTransformMode)))
        if self.num_classes is not None:
            _ensure_positive("num_classes", self.num_classes)
        if self.class_names is not None and not isinstance(self.class_names, tuple):
            raise ValueError("class_names must be a tuple or None")
        if not 0.0 <= self.smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        # These fields stay declared only so serialized configs and preset hashes
        # keep their shape; no transform rasterizes event lists from them.
        for name in ("num_frames", "frame_hop_seconds", "hop_length", "sample_rate"):
            if getattr(self, name) is not None:
                raise ValueError(
                    f"LabelTransformConfig.{name} must be None: event lists are not "
                    "rasterized; supply event_frames labels as dense [T_frames, C] "
                    "arrays"
                )
        return self


def frontend_output_kind(frontend: FrontendConfig | Mapping[str, Any]) -> OutputKind:
    """Return ``'waveform'`` for ``raw_waveform`` frontends and ``'features'`` otherwise."""
    config = FrontendConfig.from_dict(frontend)
    return "waveform" if config.name == "raw_waveform" else "features"


def default_output_key(frontend: FrontendConfig | Mapping[str, Any]) -> str:
    """Return canonical model input key (``'waveform'`` or ``'features'``) for ``frontend``."""
    return WAVEFORM if frontend_output_kind(frontend) == "waveform" else FEATURES


def _frequency_bins(frontend: FrontendConfig) -> int | None:
    if frontend.name == "raw_waveform":
        return None
    if frontend.name == "stft_magnitude":
        if frontend.stft is None:
            return None
        return (
            frontend.stft.n_fft // 2 + 1
            if frontend.stft.onesided
            else frontend.stft.n_fft
        )
    if frontend.name == "mfcc":
        return frontend.n_mfcc
    if frontend.mel is not None:
        return frontend.mel.n_mels
    return None


def _frontend_time_frequency(
    frontend: FrontendConfig,
    *,
    num_samples: int | None,
    ast_target_length: int | None,
) -> tuple[int | None, int | None]:
    """Return the ``(time, frequency)`` extent ``frontend`` emits for ``num_samples`` samples."""
    if frontend_output_kind(frontend) == "waveform":
        return num_samples, None
    frequency = _frequency_bins(frontend)
    if frontend.name == "ast_kaldi_fbank":
        return ast_target_length, frequency
    stft = frontend.stft
    if num_samples is None or stft is None:
        return None, frequency
    if frontend.name == "efficientat_logmel":
        # Pre-emphasis consumes one sample and EfficientAT frames with an n_fft-long window.
        time = compute_num_frames(
            max(num_samples - 1, 0),
            n_fft=stft.n_fft,
            win_length=stft.n_fft,
            hop_length=stft.hop_length,
            center=stft.center,
        )
    else:
        time = compute_num_frames(
            num_samples,
            n_fft=stft.n_fft,
            win_length=stft.win_length,
            hop_length=stft.hop_length,
            center=stft.center,
        )
    if frontend.name == "whisper_logmel":
        time = max(0, time - 1)
    return time, frequency


def _fixed_eval_view_count(preset: AudioPreset | Mapping[str, Any]) -> int | None:
    return _resolve_static_segment_views(_get_field(preset, "segment"), mode="eval")


def expected_audio_static_shape(
    preset: AudioPreset | Mapping[str, Any],
) -> tuple[int | None, ...] | None:
    """Compute the expected unbatched model input shape for ``preset``."""
    view_count = _fixed_eval_view_count(preset)
    explicit_shape = _get_field(preset, "static_shape")
    if explicit_shape is not None:
        shape = tuple(explicit_shape)
        return (view_count,) + shape if view_count is not None else shape

    frontend = FrontendConfig.from_dict(_get_field(preset, "frontend"))
    layout: AudioLayout = _get_field(preset, "layout")
    output_kind = frontend_output_kind(frontend)

    segment = _get_field(preset, "segment")
    raw_duration = _get_field(preset, "input_duration")
    if segment is not None and (
        raw_duration is None or frontend.name != "ast_kaldi_fbank"
    ):
        raw_duration = _get_field(segment, "clip_duration", raw_duration)
    duration = None if raw_duration is None else float(raw_duration)

    raw_sr = _get_field(preset, "target_sample_rate")
    if raw_sr is not None:
        sample_rate: int | None = int(raw_sr)
    elif frontend.stft is not None:
        sample_rate = frontend.stft.sample_rate
    else:
        preprocess = _get_field(preset, "preprocess")
        sample_rate = (
            int(_get_field(preprocess, "target_sample_rate"))
            if preprocess is not None
            else None
        )

    preprocess = _get_field(preset, "preprocess")
    channels: int | None = (
        None
        if (
            preprocess is not None
            and _get_field(preprocess, "channel_strategy") == "keep"
        )
        else 1
    )

    if duration is None or sample_rate is None:
        return None

    ast_target_length: int | None = None
    if frontend.name == "ast_kaldi_fbank":
        ast_target_length = _resolve_ast_target_length(
            layout, None, _ast_config_dict(preset)
        )
    elif output_kind == "features" and frontend.stft is None:
        return None

    time, frequency = _frontend_time_frequency(
        frontend,
        num_samples=round(duration * sample_rate),
        ast_target_length=ast_target_length,
    )
    shape = unbatched_shape_for_layout(
        layout,
        output_kind=output_kind,
        time=time,
        frequency=frequency,
        channels=channels,
    )
    return (view_count,) + shape if view_count is not None else shape


def _ast_config_dict(preset: AudioPreset | Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for section in ("metadata", "train_augment"):
        ast_cfg = (_get_field(preset, section) or {}).get("ast")
        if isinstance(ast_cfg, Mapping):
            merged.update(ast_cfg)
    return merged


def _resolve_ast_target_length(
    layout: AudioLayout,
    static_shape: Sequence[int | None] | None,
    ast_cfg: Mapping[str, Any],
) -> int:
    if "target_length" in ast_cfg:
        return int(ast_cfg["target_length"])
    if static_shape is None:
        raise ValueError(
            "AST preset requires static_shape or metadata['ast']['target_length']"
        )
    if layout not in _AST_TIME_AXIS:
        raise ValueError(f"Unsupported AST layout: {layout!r}")
    target_len = static_shape[_AST_TIME_AXIS[layout]]
    if target_len is None:
        raise ValueError("AST preset requires a static time dimension in static_shape")
    return int(target_len)


def _extract_waveform_aug_raw(train_augment: Mapping[str, Any]) -> Any:
    if not train_augment:
        return None
    if "waveform" in train_augment:
        return train_augment["waveform"]
    matched = {k: v for k, v in train_augment.items() if k in _WAVEFORM_AUG_NAMES}
    return matched or None


class _RecipeMapping(Mapping[str, Any]):
    """Read-only config tree; pickle preserves it, dataclasses.asdict copies it."""

    def __init__(self, value: Mapping[str, Any]):
        self._data = MappingProxyType(
            {k: _freeze_recipe_value(v) for k, v in value.items()}
        )

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return deepcopy(dict(self), memo)

    def __reduce__(self):
        return type(self), (dict(self),)


def _freeze_recipe_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _RecipeMapping(value)
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_recipe_value(v) for v in value)
    return value


@dataclass(frozen=True)
class AudioPreset(PipelineSpec):
    """Frozen, serializable, JAX-free acoustic ``PipelineSpec`` compiling host & device stages."""

    name: str
    input_duration: float | None
    target_sample_rate: int
    preprocess: AudioPreprocessConfig
    segment: SegmentStrategyConfig
    frontend: FrontendConfig
    label_transform: LabelTransformConfig
    layout: AudioLayout
    output_key: str | None = None
    static_shape: tuple[int | None, ...] | None = None
    dtype: AudioDtype = "float32"
    train_augment: Mapping[str, Any] = field(default_factory=dict)
    eval_views: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    augment_eval: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.preprocess, Mapping):
            object.__setattr__(
                self, "preprocess", AudioPreprocessConfig.from_dict(self.preprocess)
            )
        if isinstance(self.segment, Mapping):
            object.__setattr__(
                self, "segment", SegmentStrategyConfig.from_dict(self.segment)
            )
        if isinstance(self.frontend, Mapping):
            object.__setattr__(
                self, "frontend", FrontendConfig.from_dict(self.frontend)
            )
        if isinstance(self.label_transform, Mapping):
            object.__setattr__(
                self,
                "label_transform",
                LabelTransformConfig.from_dict(self.label_transform),
            )
        object.__setattr__(self, "static_shape", _tuple_value(self.static_shape))
        for name in ("train_augment", "eval_views", "metadata"):
            value = getattr(self, name)
            if not isinstance(value, _RecipeMapping):
                object.__setattr__(self, name, _RecipeMapping(dict(value)))
        self.validate()

    def replace(self, **changes: Any) -> Self:
        """A duration-only override also updates the host crop/pad window."""
        if changes.get("input_duration") is not None and "segment" not in changes:
            changes["segment"] = self.segment.replace(
                clip_duration=changes["input_duration"]
            )
        elif (
            "segment" in changes
            and "input_duration" not in changes
            and self.input_duration == self.segment.clip_duration
        ):
            changes["input_duration"] = _get_field(changes["segment"], "clip_duration")
        return super().replace(**changes)

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        # Reconstruct through validation so copied recipe mappings remain frozen.
        return type(self).from_dict(deepcopy(self.to_dict(), memo))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | _SerializableConfig) -> Self:
        if isinstance(data, Mapping) and "target_sample_rate" not in data:
            raise ValueError("AudioPreset requires target_sample_rate")
        return super().from_dict(data)

    def validate(self) -> Self:
        if not self.name:
            raise ValueError("name must be non-empty")
        _ensure_positive("target_sample_rate", self.target_sample_rate)
        if self.input_duration is not None:
            _ensure_positive("input_duration", self.input_duration)
        if not isinstance(self.preprocess, AudioPreprocessConfig):
            raise ValueError("preprocess must be an AudioPreprocessConfig")
        if not isinstance(self.segment, SegmentStrategyConfig):
            raise ValueError("segment must be a SegmentStrategyConfig")
        if not isinstance(self.frontend, FrontendConfig):
            raise ValueError("frontend must be a FrontendConfig")
        if not isinstance(self.label_transform, LabelTransformConfig):
            raise ValueError("label_transform must be a LabelTransformConfig")
        if self.preprocess.target_sample_rate != self.target_sample_rate:
            raise ValueError(
                "target_sample_rate must match preprocess.target_sample_rate"
            )
        _ensure_literal("layout", self.layout, set(get_args(AudioLayout)))
        if self.output_key is not None and not self.output_key:
            raise ValueError("output_key must be non-empty when set")
        if self.static_shape is not None and not isinstance(self.static_shape, tuple):
            raise ValueError("static_shape must be a tuple or None")
        _ensure_literal("dtype", self.dtype, set(get_args(AudioDtype)))
        # The field stays only so serialized presets and their hashes are unchanged;
        # compile derives evaluation views from ``segment`` and never reads it.
        if self.eval_views:
            raise ValueError(
                "eval_views must be empty; configure evaluation views with "
                "segment.eval_mode='multi_crop' and segment.num_views."
            )
        if not isinstance(self.augment_eval, bool):
            raise TypeError(
                f"augment_eval must be a bool; got {type(self.augment_eval).__name__}."
            )
        return self

    def backend_versions(self) -> dict[str, str]:
        return _collect_acoustic_backend_versions()

    def _build_schemas(
        self,
        *,
        mode: PipelineMode,
        start_cutpoint: str | None,
        has_view_axis: bool,
        host_time_samples: int | None,
        ast_target_length: int | None,
    ) -> tuple[BatchSchema, BatchSchema]:
        coord_fields = coordinate_schema_fields(include_repetition_index=False)
        channels: int | None = None if self.preprocess.channel_strategy == "keep" else 1
        num_views = self.segment.num_views if has_view_axis else None
        output_kind = frontend_output_kind(self.frontend)
        resolved_output_key = self.output_key or default_output_key(self.frontend)

        # Canonical device_frontend shape: [T, C] for raw_waveform or [T_frames, F, C] for spectrograms.
        time, frequency = _frontend_time_frequency(
            self.frontend,
            num_samples=host_time_samples,
            ast_target_length=ast_target_length,
        )
        frontend_sample_shape: tuple[int | None, ...] = (
            (time, channels)
            if output_kind == "waveform"
            else (time, frequency, channels)
        )

        if start_cutpoint == "device_frontend":
            feat_shape = (
                (None, num_views, *frontend_sample_shape)
                if num_views is not None
                else (None, *frontend_sample_shape)
            )
            host_fields: dict[str, ArraySpec | BatchSchema] = {
                FEATURES: ArraySpec(feat_shape, "float32"),
                **coord_fields,
            }
        else:
            wf_shape = (
                (None, num_views, host_time_samples, channels)
                if num_views is not None
                else (None, host_time_samples, channels)
            )
            host_fields = {
                WAVEFORM: ArraySpec(wf_shape, "float32"),
                "waveform_length": ArraySpec((None,), "int32"),
                "sample_rate": ArraySpec((None,), "int32"),
                "duration": ArraySpec((None,), "float32"),
                **coord_fields,
            }

        # Device output schema (model-facing layout & dtype).
        if self.static_shape is not None:
            unbatched_out: tuple[int | None, ...] = tuple(self.static_shape)
        elif output_kind == "waveform":
            unbatched_out = unbatched_shape_for_layout(
                self.layout,
                output_kind="waveform",
                time=frontend_sample_shape[0],
                channels=channels,
            )
        else:
            unbatched_out = unbatched_shape_for_layout(
                self.layout,
                output_kind="features",
                time=frontend_sample_shape[0],
                frequency=frontend_sample_shape[1],
                channels=channels,
            )

        # Mirror the device builder's Patchout gate so the schema matches what it emits:
        # structured Patchout drops time/frequency patches, and unstructured Patchout
        # flattens the time-frequency grid into a token axis.
        apply_aug = (mode == "train") or self.augment_eval
        patchout_specs = (
            [
                spec
                for spec in _extract_device_aug_specs(self)[0]
                if spec["name"] == "passt_patchout"
            ]
            if apply_aug
            and not has_view_axis
            and output_kind == "features"
            and self.frontend.name != "ast_kaldi_fbank"
            else []
        )
        if patchout_specs:
            channel_axis = {"bcft": 0, "btfc": 2}.get(self.layout)
            unstructured = any(
                int(kwargs.get("n_patches", kwargs.get("unstructured", 0))) > 0
                for kwargs in map(_unwrap_spec_kwargs, patchout_specs)
            )
            if channel_axis is None:
                unbatched_out = (None,) if unstructured else (None, None)
            elif unstructured:
                unbatched_out = (None, unbatched_out[channel_axis])
            else:
                unbatched_out = tuple(
                    dim if idx == channel_axis else None
                    for idx, dim in enumerate(unbatched_out)
                )

        device_out_shape = (
            (None, num_views, *unbatched_out)
            if num_views is not None
            else (None, *unbatched_out)
        )
        device_fields: dict[str, ArraySpec | BatchSchema] = {
            resolved_output_key: ArraySpec(device_out_shape, self.dtype),
            **coord_fields,
        }
        return BatchSchema(host_fields), BatchSchema(device_fields)

    def compile(
        self,
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        """Compile this ``AudioPreset`` into a host/device ``PipelinePlan``."""
        _validate_acoustic_compile_args(mode, start_cutpoint, mixing_scope, data_shards)

        from xylax.acoustic.host.preprocessing import (
            EncodeMultiHotLabels,
            PreprocessWaveformTransform,
        )
        from xylax.acoustic.host.segment import (
            SegmentWaveformTransform,
            ast_waveform_buffer_length,
            min_reflect_stft_length,
        )
        from xylax.acoustic.host.waveform_augment import (
            build_waveform_augment_transforms,
        )

        is_training = mode == "train"
        apply_aug = is_training or self.augment_eval

        # Validate sliding rejection unconditionally for static batched pipelines.
        has_view_axis = (
            _resolve_static_segment_views(self.segment, mode=mode) is not None
        )

        ast_target_length: int | None = None
        ast_static_length: int | None = None
        min_reflect_n_fft: int | None = None

        if self.frontend.name == "ast_kaldi_fbank":
            ast_cfg = _ast_config_dict(self)
            ast_target_length = _resolve_ast_target_length(
                self.layout, self.static_shape, ast_cfg
            )
            stft = self.frontend.stft
            hop_length = 160 if stft is None else stft.hop_length
            win_length = 400 if stft is None else stft.win_length
            duration = (
                self.input_duration
                if self.input_duration is not None
                else self.segment.clip_duration
            )
            ast_static_length = ast_waveform_buffer_length(
                duration,
                self.target_sample_rate,
                target_length=ast_target_length,
                hop_length=hop_length,
                win_length=win_length,
            )
        elif (
            self.frontend.stft is not None
            and self.frontend.stft.center
            and self.frontend.stft.pad_mode == "reflect"
        ):
            min_reflect_n_fft = self.frontend.stft.n_fft

        preprocess_op = PreprocessWaveformTransform.from_config(self.preprocess)
        segment_op = SegmentWaveformTransform.from_config(
            self.segment,
            is_training=is_training,
            static_length=ast_static_length,
            min_reflect_n_fft=min_reflect_n_fft,
            allow_sliding=False,
        )

        wf_aug_ops: tuple[HostTransform, ...] = ()
        if apply_aug and not has_view_axis:
            raw_wf_augs = _extract_waveform_aug_raw(self.train_augment)
            if raw_wf_augs is not None:
                wf_aug_ops = build_waveform_augment_transforms(raw_wf_augs)

        if start_cutpoint is None:
            accepted_keys = (
                (*_AUDIO_INPUT_KEYS, *_AST_MIX_INPUT_KEYS)
                if self.frontend.name == "ast_kaldi_fbank"
                else _AUDIO_INPUT_KEYS
            )
            preprocess_ops: list[HostTransform] = [
                SelectInputKeys(tuple(sorted(accepted_keys))),
                preprocess_op,
            ]
            if (
                self.label_transform.mode == "multi_hot"
                and self.label_transform.num_classes is not None
            ):
                preprocess_ops.append(
                    EncodeMultiHotLabels(self.label_transform.num_classes)
                )
            host_stage = HostStage(
                preprocess=tuple(preprocess_ops),
                augment=(*wf_aug_ops, segment_op),
                required_input_keys=_AUDIO_REQUIRED_INPUT_KEYS,
            )
        elif start_cutpoint == "host_preprocessed":
            host_stage = HostStage(
                preprocess=(),
                augment=(*wf_aug_ops, segment_op),
            )
        else:
            host_stage = HostStage(preprocess=(), augment=())

        if ast_static_length is not None:
            host_time_samples: int | None = ast_static_length
        elif segment_op.effective_mode == "full":
            host_time_samples = None
        else:
            target_samples = max(
                int(round(self.segment.clip_duration * float(self.target_sample_rate))),
                1,
            )
            if min_reflect_n_fft is not None:
                target_samples = max(
                    target_samples, min_reflect_stft_length(min_reflect_n_fft)
                )
            host_time_samples = target_samples

        from xylax.acoustic.device.pipelines import build_acoustic_device_stage

        device_stage = build_acoustic_device_stage(
            self,
            mode=mode,
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )

        host_schema, device_schema = self._build_schemas(
            mode=mode,
            start_cutpoint=start_cutpoint,
            has_view_axis=has_view_axis,
            host_time_samples=host_time_samples,
            ast_target_length=ast_target_length,
        )

        view_descriptors: tuple[dict[str, Any], ...] = (
            tuple(
                {
                    "view_index": idx,
                    "mode": "multi_crop",
                    "num_views": self.segment.num_views,
                    "clip_duration": self.segment.clip_duration,
                }
                for idx in range(self.segment.num_views)
            )
            if has_view_axis
            else ()
        )

        return PipelinePlan(
            host=host_stage,
            device=device_stage,
            host_schema=host_schema,
            device_schema=device_schema,
            num_repeats=1,
            supported_cutpoints=_SUPPORTED_CUTPOINTS,
            view_descriptors=view_descriptors,
            layout=self.layout,
        )


__all__ = [
    "AdditiveNoiseConfig",
    "ArrayLabelMode",
    "AudioBatchMixStyleConfig",
    "AudioCutMixSpecConfig",
    "AudioDomain",
    "AudioDtype",
    "AudioLayout",
    "AudioMixupConfig",
    "AudioPreprocessConfig",
    "AudioPreset",
    "AudioWavMixConfig",
    "CodecKind",
    "CodecSimulationConfig",
    "CutMixAxes",
    "DurationPolicy",
    "DynamicRangeCompressionConfig",
    "EvalSegmentMode",
    "FeatureLayout",
    "FeatureNormConfig",
    "FeatureNormKind",
    "FilterbankImpl",
    "FrontendConfig",
    "FrontendName",
    "LabelTransformConfig",
    "LabelTransformMode",
    "LogCompressionConfig",
    "LogKind",
    "MelConfig",
    "MelNorm",
    "MelScale",
    "MixStyleMode",
    "NoiseKind",
    "OutputKind",
    "PadPosition",
    "PresetChannelStrategy",
    "RIRConvolutionConfig",
    "RandomClippingConfig",
    "RandomGainConfig",
    "RandomTimeShiftConfig",
    "ResampleQuality",
    "ResamplerMode",
    "STFTConfig",
    "STFTPadMode",
    "SegmentPadMode",
    "SegmentStrategyConfig",
    "ShiftMode",
    "SpeedPerturbConfig",
    "TrainSegmentMode",
    "WaveformAugmentName",
    "WaveformLayout",
    "WaveformNormMode",
    "WaveformNormalization",
    "WindowKind",
    "compute_num_frames",
    "default_output_key",
    "expected_audio_static_shape",
    "frontend_output_kind",
    "unbatched_shape_for_layout",
]
