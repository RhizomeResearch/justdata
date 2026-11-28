"""Pure-NumPy audio corruption registry, DSP helpers, and picklable HostTransform."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import threading
from typing import Any, Literal, TypeVar

import numpy as np

from justdata.acoustic.host._signal import (
    _EPS,
    _convolve_channels,
    _fit_length as _fit_length,
    _resize_time as _resize_time,
)
from justdata.acoustic.host.adapters import FEATURES, METADATA, SAMPLE_RATE, WAVEFORM
from justdata.core.registry import ACOUSTIC_CORRUPTION_REGISTRY, qualified_name

CorruptionDomain = Literal["waveform", "spectrogram"]
SeverityTable = Mapping[int, float | int | tuple[float, ...]]
SeedKey = tuple[int, ...]
SeedLike = (
    int
    | np.integer[Any]
    | Sequence[int]
    | np.ndarray
    | np.random.SeedSequence
    | np.random.Generator
)
AudioCorruptionFn = Callable[..., np.ndarray]
_FnT = TypeVar("_FnT", bound=AudioCorruptionFn)

_MAX_SEED = 2**31 - 1
_META_LOCK = threading.Lock()
_CORRUPTION_USES_RANDOMNESS: dict[str, bool] = {}


def register_audio_corruption(
    name: str,
    *,
    uses_randomness: bool = True,
) -> Callable[[_FnT], _FnT]:
    """Register a pure-NumPy audio corruption in ``ACOUSTIC_CORRUPTION_REGISTRY``."""

    def decorator(fn: _FnT) -> _FnT:
        try:
            ACOUSTIC_CORRUPTION_REGISTRY.register(name, fn)
        except ValueError as exc:
            if ACOUSTIC_CORRUPTION_REGISTRY.has(name):
                existing = ACOUSTIC_CORRUPTION_REGISTRY.get(name)
                owner = (
                    qualified_name(existing)
                    if callable(existing)
                    else type(existing).__name__
                )
                raise ValueError(
                    f"Audio corruption '{name}' already registered by {owner}"
                ) from exc
            raise
        with _META_LOCK:
            _CORRUPTION_USES_RANDOMNESS[name] = bool(uses_randomness)
        return fn

    return decorator


def get_audio_corruption(name: str) -> AudioCorruptionFn:
    """Resolve a registered audio corruption callable by exact name."""
    try:
        return ACOUSTIC_CORRUPTION_REGISTRY.get(name)
    except ValueError as exc:
        available = ", ".join(ACOUSTIC_CORRUPTION_REGISTRY.list()) or "<none>"
        raise ValueError(
            f"Audio corruption '{name}' not found. Available: {available}"
        ) from exc


def has_audio_corruption(name: str) -> bool:
    return ACOUSTIC_CORRUPTION_REGISTRY.has(name)


def list_audio_corruptions() -> tuple[str, ...]:
    return ACOUSTIC_CORRUPTION_REGISTRY.list()


def corruption_uses_randomness(name: str) -> bool:
    if not has_audio_corruption(name):
        get_audio_corruption(name)
    with _META_LOCK:
        return _CORRUPTION_USES_RANDOMNESS.get(name, True)


def _validate_severity(severity: Any) -> int:
    if isinstance(severity, (bool, np.bool_)):
        raise ValueError("Audio corruption severity must be in the range 1..5.")
    if isinstance(severity, np.ndarray):
        if severity.ndim != 0:
            raise ValueError("Audio corruption severity must be a scalar in 1..5.")
        if severity.dtype == np.bool_ or not np.issubdtype(severity.dtype, np.integer):
            raise ValueError("Audio corruption severity must be in the range 1..5.")
        value = int(severity.item())
    elif isinstance(severity, (int, np.integer)):
        value = int(severity)
    else:
        try:
            value = int(severity)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Audio corruption severity must be in the range 1..5."
            ) from exc
    if value < 1 or value > 5:
        raise ValueError("Audio corruption severity must be in the range 1..5.")
    return value


def _severity_index(severity: Any) -> int:
    return _validate_severity(severity) - 1


def _severity_value(table: SeverityTable, severity: Any) -> Any:
    level = _validate_severity(severity)
    return table[level]


def _normalize_seed(seed: SeedLike | None) -> SeedKey:
    if seed is None:
        return (0, 0)
    if isinstance(seed, np.random.Generator):
        words = seed.integers(0, _MAX_SEED, size=2, dtype=np.int64)
        return (int(words[0]), int(words[1]))
    if isinstance(seed, np.random.SeedSequence):
        return tuple(int(word) for word in seed.generate_state(4, dtype=np.uint32))
    if isinstance(seed, (bool, np.bool_)):
        raise TypeError(
            "Audio corruption seed must be an integer, sequence, or Generator."
        )
    if isinstance(seed, (int, np.integer)):
        return (int(seed) & 0xFFFFFFFF, 0)
    if isinstance(seed, (np.ndarray, Sequence)) and not isinstance(seed, (str, bytes)):
        arr = np.asarray(seed)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(
                f"Audio corruption seed array must have an integer dtype; got {arr.dtype.name}."
            )
        flat = [int(v) & 0xFFFFFFFF for v in arr.reshape(-1).tolist()]
        return tuple(flat) if flat else (0, 0)
    raise TypeError(f"Unsupported audio corruption seed type: {type(seed).__name__}.")


def _rng_from_seed(seed: SeedLike | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    key = _normalize_seed(seed)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(key))))


def _split_seed(seed: SeedLike | None, count: int) -> tuple[SeedKey, ...]:
    key = _normalize_seed(seed)
    seq = np.random.SeedSequence(list(key))
    children = seq.spawn(int(count))
    return tuple(
        tuple(int(word) for word in child.generate_state(4, dtype=np.uint32))
        for child in children
    )


def _seed_from_index(seed: SeedLike, index: int, salt: int = 0) -> SeedKey:
    base = _normalize_seed(seed)
    first = int(base[0])
    second = (int(base[1] if len(base) > 1 else 0) + int(index) + int(salt)) % _MAX_SEED
    return (first, second)


def _as_tc(x: Any) -> tuple[np.ndarray, int]:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, np.newaxis], 1
    if arr.ndim == 2:
        return arr, 2
    raise ValueError("Audio corruption input must have shape [T] or [T, C].")


def _restore_rank(x: np.ndarray, rank: int) -> np.ndarray:
    if rank == 1:
        return np.ascontiguousarray(x[:, 0], dtype=np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def _sample_rate(config: Mapping[str, Any] | None, default: int = 32000) -> float:
    """Read the rate supplied by dataset helpers, defaulting for direct callers."""
    value = default if config is None else config.get("sample_rate", default)
    return float(value)


def _rfft_filter(x: Any, response: np.ndarray) -> np.ndarray:
    audio, rank = _as_tc(x)
    time = int(audio.shape[0])
    if time == 0:
        return _restore_rank(audio, rank)
    spectrum = np.fft.rfft(audio.astype(np.float64, copy=False), n=time, axis=0)
    resp = np.asarray(response, dtype=np.float64)[:, np.newaxis]
    result = np.fft.irfft(spectrum * resp, n=time, axis=0).astype(np.float32)
    return _restore_rank(result, rank)


def _frequency_bins(x: Any, sample_rate: float) -> np.ndarray:
    audio, _rank = _as_tc(x)
    time = int(audio.shape[0])
    num_bins = time // 2 + 1
    return np.linspace(0.0, float(sample_rate) * 0.5, num_bins, dtype=np.float64)


def _convolve_waveform(
    x: Any,
    ir: Any,
    *,
    compensate_delay: bool = False,
) -> np.ndarray:
    audio, rank = _as_tc(x)
    kernel = np.asarray(ir, dtype=np.float32).reshape(-1)
    if kernel.size == 0:
        kernel = np.ones((1,), dtype=np.float32)
    return _restore_rank(_convolve_channels(audio, kernel, compensate_delay), rank)


def _metadata_with_corruption(
    sample: Mapping[str, Any],
    *,
    name: str,
    severity: int,
    domain: str,
) -> dict[str, Any]:
    result = dict(sample)
    current = result.get(METADATA)
    metadata = dict(current) if isinstance(current, Mapping) else {}
    metadata["corruption"] = name
    metadata["severity"] = np.int32(severity)
    metadata["corruption_domain"] = domain
    result[METADATA] = metadata
    return result


@register_audio_corruption("identity", uses_randomness=False)
def identity_corruption(
    audio_or_features: Any,
    severity: int,
    seed: SeedLike,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """No-op corruption returning a contiguous float32 view of the input."""
    del severity, seed, config
    return np.ascontiguousarray(audio_or_features, dtype=np.float32)


def apply_audio_corruption(
    audio_or_features: Any,
    corruption: str,
    severity: int,
    seed: SeedLike | None = None,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Apply a registered pure-NumPy audio corruption with a validated severity 1..5."""
    sev = _validate_severity(severity)
    fn = get_audio_corruption(corruption)
    seed_key = _normalize_seed(seed)
    return np.ascontiguousarray(
        fn(
            np.asarray(audio_or_features, dtype=np.float32),
            severity=sev,
            seed=seed_key,
            config=config,
        ),
        dtype=np.float32,
    )


@dataclass(frozen=True)
class AudioCorruptionTransform:
    """Picklable per-sample ``HostTransform`` applying one registered audio corruption."""

    name: str
    severity: int
    domain: CorruptionDomain = "waveform"
    input_key: str | None = None
    config: Mapping[str, Any] | None = None
    salt: int = 0

    def __post_init__(self) -> None:
        if self.domain not in {"waveform", "spectrogram"}:
            raise ValueError("corruption_domain must be 'waveform' or 'spectrogram'.")
        get_audio_corruption(self.name)
        validated = _validate_severity(self.severity)
        object.__setattr__(self, "severity", validated)
        resolved_key = (
            self.input_key
            if self.input_key is not None
            else (WAVEFORM if self.domain == "waveform" else FEATURES)
        )
        if not isinstance(resolved_key, str) or not resolved_key:
            raise ValueError("input_key must be a non-empty string.")
        object.__setattr__(self, "input_key", resolved_key)
        if self.config is not None:
            if not isinstance(self.config, Mapping):
                raise TypeError("config must be a mapping or None.")
            object.__setattr__(self, "config", dict(self.config))

    @property
    def is_stochastic(self) -> bool:
        return corruption_uses_randomness(self.name)

    def view_descriptor(self) -> dict[str, Any]:
        return {
            "corruption": self.name,
            "severity": int(self.severity),
            "corruption_domain": self.domain,
        }

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        assert self.input_key is not None
        if self.input_key not in sample:
            raise ValueError(
                f"Audio corruption domain '{self.domain}' requires sample key '{self.input_key}'."
            )
        corruption_config: dict[str, Any] | None = (
            dict(self.config) if self.config is not None else None
        )
        if self.domain == "waveform":
            if SAMPLE_RATE not in sample:
                raise ValueError(
                    f"Audio corruption domain '{self.domain}' requires sample key "
                    f"'{SAMPLE_RATE}'."
                )
            if corruption_config is None:
                corruption_config = {}
            corruption_config.setdefault("sample_rate", int(sample[SAMPLE_RATE]))

        if self.is_stochastic:
            if rng is None:
                raise ValueError(
                    f"AudioCorruptionTransform({self.name!r}) is stochastic and "
                    "requires a record-addressed PCG64 rng."
                )
            raw = rng.integers(0, _MAX_SEED, size=2, dtype=np.int64)
            base_seed: SeedKey = (int(raw[0]), int(raw[1]), int(self.salt))
        else:
            base_seed = (0, 0)

        arr = np.asarray(sample[self.input_key], dtype=np.float32)
        if self.domain == "waveform" and arr.ndim == 3:
            views = [
                apply_audio_corruption(
                    arr[view_idx],
                    self.name,
                    self.severity,
                    seed=(*base_seed, view_idx),
                    config=corruption_config,
                )
                for view_idx in range(arr.shape[0])
            ]
            corrupted = np.stack(views, axis=0)
        else:
            corrupted = apply_audio_corruption(
                arr,
                self.name,
                self.severity,
                seed=base_seed,
                config=corruption_config,
            )

        updated = dict(sample)
        updated[self.input_key] = corrupted
        return _metadata_with_corruption(
            updated,
            name=self.name,
            severity=self.severity,
            domain=self.domain,
        )


__all__ = [
    "AudioCorruptionFn",
    "AudioCorruptionTransform",
    "CorruptionDomain",
    "SeedKey",
    "SeedLike",
    "SeverityTable",
    "_EPS",
    "_as_tc",
    "_convolve_waveform",
    "_fit_length",
    "_frequency_bins",
    "_metadata_with_corruption",
    "_normalize_seed",
    "_resize_time",
    "_restore_rank",
    "_rfft_filter",
    "_rng_from_seed",
    "_sample_rate",
    "_seed_from_index",
    "_severity_index",
    "_severity_value",
    "_split_seed",
    "_validate_severity",
    "apply_audio_corruption",
    "corruption_uses_randomness",
    "get_audio_corruption",
    "has_audio_corruption",
    "identity_corruption",
    "list_audio_corruptions",
    "register_audio_corruption",
]
