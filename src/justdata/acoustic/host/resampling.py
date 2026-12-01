"""Direct GIL-releasing ``soxr`` host audio resampling (JAX- and SciPy-free)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import operator
from typing import Any, get_args

import numpy as np

from justdata.acoustic.configs import ResampleQuality, ResamplerMode as ResampleMethod
from justdata.acoustic.host.adapters import SAMPLE_RATE, WAVEFORM

VALID_RESAMPLE_METHODS: frozenset[str] = frozenset(get_args(ResampleMethod))
_VALID_RESAMPLE_QUALITIES: tuple[str, ...] = get_args(ResampleQuality)


def _import_soxr() -> Any:
    try:
        import soxr
    except ImportError as exc:
        raise ImportError(
            "The 'soxr' package is required for host audio resampling. "
            "Install justdata with the acoustic extra."
        ) from exc
    return soxr


def _validate_positive_rate(name: str, value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    try:
        # operator.index accepts Python/NumPy integers (and 0-d integer arrays) but
        # rejects floats and numeric strings instead of truncating them.
        rate = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.") from exc
    if rate <= 0:
        raise ValueError(f"{name} must be positive; got {rate}.")
    return rate


def _validate_quality(quality: Any) -> None:
    if quality not in _VALID_RESAMPLE_QUALITIES:
        raise ValueError(
            f"Unknown soxr resampling quality: {quality!r}. "
            f"Expected one of {list(_VALID_RESAMPLE_QUALITIES)}."
        )


def resample_waveform(
    waveform: np.ndarray,
    original_sample_rate: int | np.integer[Any],
    target_sample_rate: int | np.integer[Any],
    method: ResampleMethod = "soxr",
    *,
    quality: ResampleQuality = "HQ",
) -> np.ndarray:
    """Resample a ``[T]`` or ``[T, C]`` float32 waveform to ``target_sample_rate``."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(
            f"resample_waveform expects rank 1 or 2 waveform; got shape {tuple(arr.shape)}."
        )
    orig_sr = _validate_positive_rate("original_sample_rate", original_sample_rate)
    target_sr = _validate_positive_rate("target_sample_rate", target_sample_rate)
    _validate_quality(quality)

    if method == "identity":
        if orig_sr != target_sr:
            raise ValueError(
                "identity resampling requires audio decoded at target_sample_rate "
                f"({target_sr}), got {orig_sr}."
            )
        return np.ascontiguousarray(arr, dtype=np.float32)

    if method != "soxr":
        raise ValueError(
            f"Unknown resampling method: {method!r}. Expected 'soxr' or 'identity'."
        )

    if orig_sr == target_sr or arr.shape[0] == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    soxr = _import_soxr()
    resampled = np.asarray(
        soxr.resample(
            np.ascontiguousarray(arr, dtype=np.float32),
            orig_sr,
            target_sr,
            quality=quality,
        ),
        dtype=np.float32,
    )
    if arr.ndim == 2 and resampled.ndim == 1:
        resampled = resampled[:, np.newaxis]
    return np.ascontiguousarray(resampled, dtype=np.float32)


def resample_sample(
    sample: Mapping[str, Any],
    *,
    target_sample_rate: int,
    method: ResampleMethod = "soxr",
    quality: ResampleQuality = "HQ",
    waveform_key: str = WAVEFORM,
    sample_rate_key: str = SAMPLE_RATE,
) -> dict[str, Any]:
    """Resample ``sample[waveform_key]`` and update ``sample[sample_rate_key]``."""
    result = dict(sample)
    result[waveform_key] = resample_waveform(
        result[waveform_key],
        result[sample_rate_key],
        target_sample_rate,
        method=method,
        quality=quality,
    )
    result[sample_rate_key] = np.int32(int(target_sample_rate))
    return result


@dataclass(frozen=True)
class ResampleAudioTransform:
    """Picklable deterministic ``HostTransform`` resampling waveforms via ``soxr`` or ``identity``."""

    target_sample_rate: int
    method: ResampleMethod = "soxr"
    quality: ResampleQuality = "HQ"
    waveform_key: str = WAVEFORM
    sample_rate_key: str = SAMPLE_RATE

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "target_sample_rate",
            _validate_positive_rate("target_sample_rate", self.target_sample_rate),
        )
        if self.method not in VALID_RESAMPLE_METHODS:
            raise ValueError(
                f"Unknown resampling method: {self.method!r}. "
                f"Expected one of {sorted(VALID_RESAMPLE_METHODS)}."
            )
        _validate_quality(self.quality)
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")
        if not isinstance(self.sample_rate_key, str) or not self.sample_rate_key:
            raise ValueError("sample_rate_key must be a non-empty string.")

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        return resample_sample(
            sample,
            target_sample_rate=self.target_sample_rate,
            method=self.method,
            quality=self.quality,
            waveform_key=self.waveform_key,
            sample_rate_key=self.sample_rate_key,
        )


__all__ = [
    "ResampleAudioTransform",
    "ResampleMethod",
    "VALID_RESAMPLE_METHODS",
    "resample_sample",
    "resample_waveform",
]
