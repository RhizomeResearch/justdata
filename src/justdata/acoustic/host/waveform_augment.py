"""Pure-NumPy per-sample host waveform augmentations and picklable HostTransforms."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass
from typing import Any, cast, get_args

import numpy as np

from justdata.acoustic.configs import (
    CodecKind,
    NoiseKind,
    ShiftMode,
    WaveformAugmentName,
)
from justdata.acoustic.host._signal import (
    _EPS,
    _add_at_snr,
    _convolve_channels,
    _fit_length,
    _normalize_noise,
    _pink_noise,
    _resize_time,
)
from justdata.acoustic.host.adapters import (
    DURATION,
    SAMPLE_RATE,
    WAVEFORM,
    WAVEFORM_LENGTH,
    infer_duration,
)
from justdata.core.protocols import HostTransform

SeedLike = (
    int
    | np.integer[Any]
    | Sequence[int]
    | np.ndarray
    | np.random.SeedSequence
    | np.random.Generator
)


def _ensure_probability(name: str, value: float) -> float:
    val = float(value)
    if not 0.0 <= val <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]; got {value!r}")
    return val


def _ensure_order(
    name_min: str, min_value: float, name_max: str, max_value: float
) -> None:
    if float(min_value) > float(max_value):
        raise ValueError(f"{name_min} must be <= {name_max}")


def _resolve_rng(
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    *,
    required_for: str,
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
    # A fixed fallback seed would silently repeat the same draw on every call.
    raise ValueError(f"{required_for} is stochastic and requires rng or seed.")


def _config_data(
    config: Any,
    overrides: Mapping[str, Any],
    *,
    defaults: Mapping[str, Any],
    strict_owner: str | None = None,
) -> dict[str, Any]:
    data = dict(defaults)
    if config is not None:
        if dataclasses.is_dataclass(config) and not isinstance(config, type):
            data.update(dataclasses.asdict(config))
        elif isinstance(config, Mapping):
            if strict_owner is not None:
                unknown = sorted(str(key) for key in config if key not in defaults)
                if unknown:
                    # Dropping a misspelled key would silently build a default transform.
                    raise ValueError(
                        f"{strict_owner} does not accept parameter(s) {unknown}; "
                        f"accepted: {sorted(defaults)}"
                    )
            data.update(config)
        else:
            # Duck-type config-like objects by pulling known default field names.
            matched = False
            for key in defaults:
                if hasattr(config, key):
                    data[key] = getattr(config, key)
                    matched = True
            if not matched:
                raise TypeError(
                    "config must be a dataclass, mapping, config-like object, or None"
                )
    data.update({key: value for key, value in overrides.items() if value is not None})
    return data


def _as_waveform_tc(waveform: Any) -> tuple[np.ndarray, int]:
    arr = np.asarray(waveform)
    if arr.ndim == 1:
        return arr[:, np.newaxis], 1
    if arr.ndim != 2:
        raise ValueError("Waveform augment input must have shape [T] or [T, C]")
    return arr, 2


def _restore_rank(waveform: np.ndarray, rank: int) -> np.ndarray:
    if rank == 1:
        return np.ascontiguousarray(waveform[:, 0])
    return np.ascontiguousarray(waveform)


def _enabled(is_training: bool, augment_eval: bool) -> bool:
    return bool(is_training or augment_eval)


def _should_apply(prob: float, gen: np.random.Generator) -> bool:
    if prob >= 1.0:
        return True
    return float(gen.random()) < prob


def _uniform_float(gen: np.random.Generator, low: float, high: float) -> float:
    lo, hi = float(low), float(high)
    if lo == hi:
        return lo
    return float(gen.uniform(lo, hi))


def _uniform_int(gen: np.random.Generator, low: int, high: int) -> int:
    lo, hi = int(low), int(high)
    if lo == hi:
        return lo
    return int(gen.integers(lo, hi + 1))


def make_colored_noise(
    shape: Sequence[int],
    rng: np.random.Generator | None = None,
    *,
    seed: SeedLike | None = None,
    kind: NoiseKind = "white",
) -> np.ndarray:
    """Create unit-RMS white, pink, or brown noise using pure NumPy ``PCG64``."""
    gen = _resolve_rng(rng, seed, required_for="make_colored_noise")
    resolved_shape = tuple(int(dim) for dim in shape)
    noise = gen.standard_normal(size=resolved_shape, dtype=np.float32)
    if kind == "white":
        return _normalize_noise(noise)

    audio, rank = _as_waveform_tc(noise)
    if kind == "brown":
        brown = np.cumsum(audio.astype(np.float64), axis=0).astype(np.float32)
        return _restore_rank(_normalize_noise(brown), rank)
    if kind != "pink":
        raise ValueError("noise kind must be one of 'white', 'pink', or 'brown'")
    return _restore_rank(_pink_noise(audio), rank)


def random_gain(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    min_db: float | None = None,
    max_db: float | None = None,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Apply random dB gain scaling to a waveform."""
    del sample_rate
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)

    params = _config_data(
        config,
        {"prob": prob, "min_db": min_db, "max_db": max_db},
        defaults={"prob": 0.5, "min_db": -12.0, "max_db": 12.0},
    )
    p = _ensure_probability("prob", params["prob"])
    lo_db, hi_db = float(params["min_db"]), float(params["max_db"])
    _ensure_order("min_db", lo_db, "max_db", hi_db)

    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="random_gain")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    gain_db = _uniform_float(gen, lo_db, hi_db)
    scale = np.float32(10.0 ** (gain_db / 20.0))
    return np.ascontiguousarray(
        (arr.astype(np.float32, copy=False) * scale).astype(arr.dtype, copy=False)
    )


def _zero_shift(audio: np.ndarray, shift: int) -> np.ndarray:
    time, channels = int(audio.shape[0]), int(audio.shape[1])
    clamped = min(max(int(shift), -time), time)
    if clamped == 0:
        return np.ascontiguousarray(audio)
    amount = abs(clamped)
    zeros = np.zeros((amount, channels), dtype=audio.dtype)
    if clamped > 0:
        return np.ascontiguousarray(
            np.concatenate([zeros, audio[: time - amount]], axis=0)
        )
    return np.ascontiguousarray(np.concatenate([audio[amount:], zeros], axis=0))


def time_shift(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    max_shift_seconds: float | None = None,
    mode: ShiftMode | None = None,
    shift_samples: int | None = None,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Randomly shift a waveform along time using circular roll or zero-fill."""
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)
    if sample_rate is None and shift_samples is None:
        raise ValueError("time_shift requires sample_rate unless shift_samples is set")

    params = _config_data(
        config,
        {"prob": prob, "max_shift_seconds": max_shift_seconds, "mode": mode},
        defaults={"prob": 0.5, "max_shift_seconds": 0.5, "mode": "roll"},
    )
    p = _ensure_probability("prob", params["prob"])
    max_sec = float(params["max_shift_seconds"])
    if max_sec < 0.0:
        raise ValueError("max_shift_seconds must be non-negative")
    shift_mode = str(params["mode"])
    if shift_mode not in get_args(ShiftMode):
        raise ValueError(f"Unknown time shift mode: {shift_mode!r}")

    audio, rank = _as_waveform_tc(arr)
    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="time_shift")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    if shift_samples is not None:
        shift = int(shift_samples)
    else:
        assert sample_rate is not None
        max_shift = int(round(max_sec * float(int(sample_rate))))
        shift = _uniform_int(gen, -max_shift, max_shift)

    if shift_mode == "roll":
        shifted = np.roll(audio, shift=shift, axis=0)
    else:
        shifted = _zero_shift(audio, shift)
    return _restore_rank(shifted, rank)


def random_crop(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    target_length: int | None = None,
    crop_duration: float | None = None,
    prob: float = 1.0,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Extract a random contiguous crop (zero-padding if shorter than target)."""
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)

    p = _ensure_probability("prob", prob)
    if target_length is not None:
        target = max(int(target_length), 1)
    elif crop_duration is not None:
        if sample_rate is None:
            raise ValueError("random_crop with crop_duration requires sample_rate")
        target = max(int(round(float(crop_duration) * float(int(sample_rate)))), 1)
    else:
        raise ValueError("random_crop requires target_length or crop_duration")

    audio, rank = _as_waveform_tc(arr)
    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="random_crop")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    time = int(audio.shape[0])
    max_start = max(time - target, 0)
    start = int(gen.integers(0, max_start + 1)) if max_start > 0 else 0
    cropped = _fit_length(audio[start:].astype(np.float32, copy=False), target)
    return _restore_rank(cropped.astype(arr.dtype, copy=False), rank)


def additive_noise(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    snr_db_min: float | None = None,
    snr_db_max: float | None = None,
    noise_kind: NoiseKind | None = None,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Mix white, pink, or brown noise into a waveform at a random SNR in dB."""
    del sample_rate
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)

    params = _config_data(
        config,
        {
            "prob": prob,
            "snr_db_min": snr_db_min,
            "snr_db_max": snr_db_max,
            "noise_kind": noise_kind,
        },
        defaults={
            "prob": 0.5,
            "snr_db_min": 5.0,
            "snr_db_max": 30.0,
            "noise_kind": "white",
        },
    )
    p = _ensure_probability("prob", params["prob"])
    snr_lo, snr_hi = float(params["snr_db_min"]), float(params["snr_db_max"])
    _ensure_order("snr_db_min", snr_lo, "snr_db_max", snr_hi)
    kind = str(params["noise_kind"])
    if kind not in get_args(NoiseKind):
        raise ValueError("noise_kind must be one of 'white', 'pink', or 'brown'")

    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="additive_noise")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    audio = arr.astype(np.float32, copy=False)
    noise = make_colored_noise(audio.shape, rng=gen, kind=cast(NoiseKind, kind))
    snr_db = _uniform_float(gen, snr_lo, snr_hi)
    mixed = _add_at_snr(audio, noise, snr_db)
    return np.ascontiguousarray(mixed.astype(arr.dtype, copy=False))


def colored_noise(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    snr_db_min: float | None = None,
    snr_db_max: float | None = None,
    noise_kind: NoiseKind = "pink",
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Convenience wrapper around ``additive_noise`` defaulting to pink noise."""
    return additive_noise(
        waveform,
        sample_rate,
        rng=rng,
        seed=seed,
        config=config,
        prob=prob,
        snr_db_min=snr_db_min,
        snr_db_max=snr_db_max,
        noise_kind=noise_kind,
        is_training=is_training,
        augment_eval=augment_eval,
    )


def polarity_inversion(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    prob: float = 0.5,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Randomly negate waveform polarity."""
    del sample_rate
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)
    p = _ensure_probability("prob", prob)
    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="polarity_inversion")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)
    return np.ascontiguousarray(-arr)


def random_clipping(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    min_threshold: float | None = None,
    max_threshold: float | None = None,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Symmetrically hard-clip a waveform at a random threshold."""
    del sample_rate
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)

    params = _config_data(
        config,
        {
            "prob": prob,
            "min_threshold": min_threshold,
            "max_threshold": max_threshold,
        },
        defaults={"prob": 0.2, "min_threshold": 0.2, "max_threshold": 1.0},
    )
    p = _ensure_probability("prob", params["prob"])
    lo_thr, hi_thr = float(params["min_threshold"]), float(params["max_threshold"])
    if lo_thr <= 0.0 or hi_thr <= 0.0:
        raise ValueError("clipping thresholds must be positive")
    _ensure_order("min_threshold", lo_thr, "max_threshold", hi_thr)

    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="random_clipping")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    threshold = np.asarray(_uniform_float(gen, lo_thr, hi_thr), dtype=arr.dtype)
    return np.ascontiguousarray(np.clip(arr, -threshold, threshold))


def dynamic_range_compression(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    threshold_db_min: float | None = None,
    threshold_db_max: float | None = None,
    ratio_min: float | None = None,
    ratio_max: float | None = None,
    eps: float = 1e-8,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Apply memoryless dB dynamic range compression above a random threshold."""
    del sample_rate
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)

    params = _config_data(
        config,
        {
            "prob": prob,
            "threshold_db_min": threshold_db_min,
            "threshold_db_max": threshold_db_max,
            "ratio_min": ratio_min,
            "ratio_max": ratio_max,
        },
        defaults={
            "prob": 0.3,
            "threshold_db_min": -30.0,
            "threshold_db_max": -6.0,
            "ratio_min": 2.0,
            "ratio_max": 8.0,
        },
    )
    p = _ensure_probability("prob", params["prob"])
    thr_lo, thr_hi = (
        float(params["threshold_db_min"]),
        float(params["threshold_db_max"]),
    )
    ratio_lo, ratio_hi = float(params["ratio_min"]), float(params["ratio_max"])
    _ensure_order("threshold_db_min", thr_lo, "threshold_db_max", thr_hi)
    if ratio_lo < 1.0 or ratio_hi < 1.0:
        raise ValueError("compression ratios must be >= 1")
    _ensure_order("ratio_min", ratio_lo, "ratio_max", ratio_hi)

    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="dynamic_range_compression")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    threshold_db = np.float32(_uniform_float(gen, thr_lo, thr_hi))
    ratio = np.float32(_uniform_float(gen, ratio_lo, ratio_hi))
    audio = arr.astype(np.float32, copy=False)
    magnitude = np.abs(audio)
    level_db = np.float32(20.0) * np.log10(magnitude + np.float32(eps))
    over = level_db - threshold_db
    gain_db = np.where(over > 0.0, over / ratio - over, np.float32(0.0))
    gain = np.power(np.float32(10.0), gain_db / np.float32(20.0))
    compressed = np.sign(audio) * magnitude * gain
    return np.ascontiguousarray(compressed.astype(arr.dtype, copy=False))


def _prepare_rir(
    rir: Any | None,
    gen: np.random.Generator,
    normalize: bool,
) -> np.ndarray:
    if rir is None:
        tail = gen.normal(0.0, 0.05, size=63).astype(np.float32)
        decay = np.exp(-np.linspace(0.0, 4.0, 63, dtype=np.float32))
        ir = np.concatenate([np.ones((1,), dtype=np.float32), tail * decay], axis=0)
    else:
        ir = np.asarray(rir, dtype=np.float32).reshape(-1)
        if ir.size == 0:
            ir = np.ones((1,), dtype=np.float32)
    if normalize:
        energy = float(np.sqrt(np.sum(np.square(ir, dtype=np.float64))))
        ir = (ir / np.float32(max(energy, _EPS))).astype(np.float32, copy=False)
    return ir


def rir_convolution(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    rir: Any | None = None,
    rir_dataset: str | None = None,
    normalize_ir: bool | None = None,
    compensate_delay: bool | None = None,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Convolve each channel of a waveform with a synthetic or explicit RIR."""
    del sample_rate
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)

    params = _config_data(
        config,
        {
            "prob": prob,
            "rir_dataset": rir_dataset,
            "normalize_ir": normalize_ir,
            "compensate_delay": compensate_delay,
        },
        defaults={
            "prob": 0.3,
            "rir_dataset": None,
            "normalize_ir": True,
            "compensate_delay": True,
        },
    )
    p = _ensure_probability("prob", params["prob"])
    if params["rir_dataset"] is not None and rir is None:
        raise ValueError(
            "rir_dataset loading is not implemented; pass an explicit rir array"
        )

    audio, rank = _as_waveform_tc(arr.astype(np.float32, copy=False))
    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="rir_convolution")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    ir = _prepare_rir(rir, gen, bool(params["normalize_ir"]))
    convolved = _convolve_channels(audio, ir, bool(params["compensate_delay"]))
    return _restore_rank(convolved.astype(arr.dtype, copy=False), rank)


def speed_perturb(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    rates: Sequence[float] | None = None,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Perturb playback speed and fit back to the original waveform length."""
    del sample_rate
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)

    params = _config_data(
        config,
        {"prob": prob, "rates": tuple(rates) if rates is not None else None},
        defaults={"prob": 0.3, "rates": (0.9, 1.0, 1.1)},
    )
    p = _ensure_probability("prob", params["prob"])
    rate_tuple = tuple(float(r) for r in params["rates"])
    if not rate_tuple:
        raise ValueError("rates must be non-empty")
    if any(r <= 0.0 for r in rate_tuple):
        raise ValueError("all speed perturb rates must be positive")

    audio, rank = _as_waveform_tc(arr.astype(np.float32, copy=False))
    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="speed_perturb")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    if len(rate_tuple) == 1:
        rate = rate_tuple[0]
    else:
        idx = int(gen.integers(0, len(rate_tuple)))
        rate = rate_tuple[idx]

    time = int(audio.shape[0])
    new_time = max(int(round(float(time) / rate)), 1)
    resized = _resize_time(audio, new_time)
    fitted = _fit_length(resized, time)
    return _restore_rank(fitted.astype(arr.dtype, copy=False), rank)


def _quantize_unit(x: np.ndarray, levels: int) -> np.ndarray:
    levels_f = np.float32(levels - 1)
    clipped = np.clip(x, np.float32(-1.0), np.float32(1.0))
    return (
        np.rint((clipped + np.float32(1.0)) * np.float32(0.5) * levels_f)
        / levels_f
        * np.float32(2.0)
        - np.float32(1.0)
    ).astype(np.float32, copy=False)


def _mulaw_roundtrip(audio: np.ndarray) -> np.ndarray:
    mu = np.float32(255.0)
    log_mu = np.log1p(mu)
    encoded = np.sign(audio) * np.log1p(mu * np.abs(audio)) / log_mu
    encoded = _quantize_unit(encoded, 256)
    return (np.sign(encoded) * np.expm1(np.abs(encoded) * log_mu) / mu).astype(
        np.float32, copy=False
    )


def _alaw_roundtrip(audio: np.ndarray) -> np.ndarray:
    a = np.float32(87.6)
    denom = np.float32(1.0) + np.log(a)
    abs_audio = np.abs(audio)
    encoded_mag = np.where(
        abs_audio < (np.float32(1.0) / a),
        a * abs_audio / denom,
        (np.float32(1.0) + np.log(a * np.maximum(abs_audio, np.float32(_EPS)))) / denom,
    )
    encoded = _quantize_unit(np.sign(audio) * encoded_mag, 256)
    abs_encoded = np.abs(encoded)
    decoded_mag = np.where(
        abs_encoded < (np.float32(1.0) / denom),
        abs_encoded * denom / a,
        np.exp(abs_encoded * denom - np.float32(1.0)) / a,
    )
    return (np.sign(encoded) * decoded_mag).astype(np.float32, copy=False)


def _mp3_proxy(audio: np.ndarray) -> np.ndarray:
    if audio.shape[0] == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    padded = np.pad(audio, ((1, 1), (0, 0)), mode="constant")
    smoothed = (
        np.float32(0.2) * padded[:-2]
        + np.float32(0.6) * padded[1:-1]
        + np.float32(0.2) * padded[2:]
    )
    return _quantize_unit(smoothed, 128)


def codec_simulation(
    waveform: Any,
    sample_rate: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    config: Any = None,
    prob: float | None = None,
    codec: CodecKind | None = None,
    is_training: bool = True,
    augment_eval: bool = False,
) -> np.ndarray:
    """Apply mu-law, A-law, or low-pass quantization MP3 proxy codec simulation."""
    del sample_rate
    arr = np.asarray(waveform)
    if not _enabled(is_training, augment_eval):
        return np.ascontiguousarray(arr)

    params = _config_data(
        config,
        {"prob": prob, "codec": codec},
        defaults={"prob": 0.2, "codec": "mulaw"},
    )
    p = _ensure_probability("prob", params["prob"])
    codec_name = str(params["codec"])
    if codec_name not in get_args(CodecKind):
        raise ValueError(f"Unknown codec simulation: {codec_name!r}")

    audio, rank = _as_waveform_tc(arr.astype(np.float32, copy=False))
    if p <= 0.0:
        return np.ascontiguousarray(arr)
    gen = _resolve_rng(rng, seed, required_for="codec_simulation")
    if not _should_apply(p, gen):
        return np.ascontiguousarray(arr)

    clipped = np.clip(audio, np.float32(-1.0), np.float32(1.0))
    if codec_name == "mulaw":
        coded = _mulaw_roundtrip(clipped)
    elif codec_name == "alaw":
        coded = _alaw_roundtrip(clipped)
    else:
        coded = _mp3_proxy(clipped)
    out = np.clip(coded, np.float32(-1.0), np.float32(1.0))
    return _restore_rank(out.astype(arr.dtype, copy=False), rank)


def _update_sample_waveform(
    sample: Mapping[str, Any],
    waveform_key: str,
    waveform: np.ndarray,
) -> dict[str, Any]:
    result = dict(sample)
    result[waveform_key] = waveform
    if DURATION in result and SAMPLE_RATE in result and result[SAMPLE_RATE] is not None:
        result[DURATION] = infer_duration(
            int(waveform.shape[0]), int(result[SAMPLE_RATE])
        )
    if WAVEFORM_LENGTH in result:
        result[WAVEFORM_LENGTH] = np.int32(
            min(int(result[WAVEFORM_LENGTH]), int(waveform.shape[0]))
        )
    return result


@dataclass(frozen=True)
class RandomGain:
    """Picklable per-sample ``HostTransform`` applying random dB gain scaling."""

    prob: float = 0.5
    min_db: float = -12.0
    max_db: float = 12.0
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        _ensure_order("min_db", self.min_db, "max_db", self.max_db)
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(cls, config: Any, *, waveform_key: str = WAVEFORM) -> RandomGain:
        params = _config_data(
            config,
            {},
            defaults={"prob": 0.5, "min_db": -12.0, "max_db": 12.0},
            strict_owner="RandomGain",
        )
        return cls(
            prob=float(params["prob"]),
            min_db=float(params["min_db"]),
            max_db=float(params["max_db"]),
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="RandomGain")
        out = random_gain(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
            min_db=self.min_db,
            max_db=self.max_db,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class RandomTimeShift:
    """Picklable per-sample ``HostTransform`` shifting waveforms in time."""

    prob: float = 0.5
    max_shift_seconds: float = 0.5
    mode: ShiftMode = "roll"
    shift_samples: int | None = None
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        if self.max_shift_seconds < 0:
            raise ValueError("max_shift_seconds must be non-negative")
        if self.mode not in get_args(ShiftMode):
            raise ValueError("mode must be one of 'roll' or 'zero'")
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(
        cls, config: Any, *, waveform_key: str = WAVEFORM
    ) -> RandomTimeShift:
        params = _config_data(
            config,
            {},
            defaults={
                "prob": 0.5,
                "max_shift_seconds": 0.5,
                "mode": "roll",
                "shift_samples": None,
            },
            strict_owner="RandomTimeShift",
        )
        return cls(
            prob=float(params["prob"]),
            max_shift_seconds=float(params["max_shift_seconds"]),
            mode=params["mode"],
            shift_samples=params.get("shift_samples"),
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="RandomTimeShift")
        out = time_shift(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
            max_shift_seconds=self.max_shift_seconds,
            mode=self.mode,
            shift_samples=self.shift_samples,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class RandomCrop:
    """Picklable per-sample ``HostTransform`` extracting a random waveform crop."""

    target_length: int | None = None
    crop_duration: float | None = None
    prob: float = 1.0
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        if self.target_length is None and self.crop_duration is None:
            raise ValueError("RandomCrop requires target_length or crop_duration")
        if self.target_length is not None and self.target_length <= 0:
            raise ValueError("target_length must be positive")
        if self.crop_duration is not None and self.crop_duration <= 0:
            raise ValueError("crop_duration must be positive")
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(cls, config: Any, *, waveform_key: str = WAVEFORM) -> RandomCrop:
        params = _config_data(
            config,
            {},
            defaults={"target_length": None, "crop_duration": None, "prob": 1.0},
            strict_owner="RandomCrop",
        )
        return cls(
            target_length=params["target_length"],
            crop_duration=params["crop_duration"],
            prob=float(params["prob"]),
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="RandomCrop")
        out = random_crop(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            target_length=self.target_length,
            crop_duration=self.crop_duration,
            prob=self.prob,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class AdditiveNoise:
    """Picklable per-sample ``HostTransform`` mixing white/pink/brown noise at a random SNR."""

    prob: float = 0.5
    snr_db_min: float = 5.0
    snr_db_max: float = 30.0
    noise_kind: NoiseKind = "white"
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        _ensure_order("snr_db_min", self.snr_db_min, "snr_db_max", self.snr_db_max)
        if self.noise_kind not in get_args(NoiseKind):
            raise ValueError("noise_kind must be one of 'white', 'pink', or 'brown'")
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        default_kind: NoiseKind = "white",
        waveform_key: str = WAVEFORM,
    ) -> AdditiveNoise:
        params = _config_data(
            config,
            {},
            defaults={
                "prob": 0.5,
                "snr_db_min": 5.0,
                "snr_db_max": 30.0,
                "noise_kind": default_kind,
            },
            strict_owner="AdditiveNoise",
        )
        return cls(
            prob=float(params["prob"]),
            snr_db_min=float(params["snr_db_min"]),
            snr_db_max=float(params["snr_db_max"]),
            noise_kind=params["noise_kind"],
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="AdditiveNoise")
        out = additive_noise(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
            snr_db_min=self.snr_db_min,
            snr_db_max=self.snr_db_max,
            noise_kind=self.noise_kind,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class PolarityInversion:
    """Picklable per-sample ``HostTransform`` randomly inverting waveform polarity."""

    prob: float = 0.5
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(
        cls, config: Any, *, waveform_key: str = WAVEFORM
    ) -> PolarityInversion:
        params = _config_data(
            config, {}, defaults={"prob": 0.5}, strict_owner="PolarityInversion"
        )
        return cls(prob=float(params["prob"]), waveform_key=waveform_key)

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="PolarityInversion")
        out = polarity_inversion(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class RandomClipping:
    """Picklable per-sample ``HostTransform`` applying random symmetric hard clipping."""

    prob: float = 0.2
    min_threshold: float = 0.2
    max_threshold: float = 1.0
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        if self.min_threshold <= 0 or self.max_threshold <= 0:
            raise ValueError("clipping thresholds must be positive")
        _ensure_order(
            "min_threshold", self.min_threshold, "max_threshold", self.max_threshold
        )
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(
        cls, config: Any, *, waveform_key: str = WAVEFORM
    ) -> RandomClipping:
        params = _config_data(
            config,
            {},
            defaults={"prob": 0.2, "min_threshold": 0.2, "max_threshold": 1.0},
            strict_owner="RandomClipping",
        )
        return cls(
            prob=float(params["prob"]),
            min_threshold=float(params["min_threshold"]),
            max_threshold=float(params["max_threshold"]),
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="RandomClipping")
        out = random_clipping(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
            min_threshold=self.min_threshold,
            max_threshold=self.max_threshold,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class DynamicRangeCompression:
    """Picklable per-sample ``HostTransform`` applying random dynamic range compression."""

    prob: float = 0.3
    threshold_db_min: float = -30.0
    threshold_db_max: float = -6.0
    ratio_min: float = 2.0
    ratio_max: float = 8.0
    eps: float = 1e-8
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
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
        if self.eps <= 0:
            raise ValueError("eps must be positive")
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(
        cls, config: Any, *, waveform_key: str = WAVEFORM
    ) -> DynamicRangeCompression:
        params = _config_data(
            config,
            {},
            defaults={
                "prob": 0.3,
                "threshold_db_min": -30.0,
                "threshold_db_max": -6.0,
                "ratio_min": 2.0,
                "ratio_max": 8.0,
                "eps": 1e-8,
            },
            strict_owner="DynamicRangeCompression",
        )
        return cls(
            prob=float(params["prob"]),
            threshold_db_min=float(params["threshold_db_min"]),
            threshold_db_max=float(params["threshold_db_max"]),
            ratio_min=float(params["ratio_min"]),
            ratio_max=float(params["ratio_max"]),
            eps=float(params["eps"]),
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="DynamicRangeCompression")
        out = dynamic_range_compression(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
            threshold_db_min=self.threshold_db_min,
            threshold_db_max=self.threshold_db_max,
            ratio_min=self.ratio_min,
            ratio_max=self.ratio_max,
            eps=self.eps,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class RIRConvolution:
    """Picklable per-sample ``HostTransform`` applying synthetic or explicit RIR convolution."""

    prob: float = 0.3
    rir: tuple[float, ...] | np.ndarray | None = None
    rir_dataset: str | None = None
    normalize_ir: bool = True
    compensate_delay: bool = True
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        if self.rir_dataset is not None and self.rir is None:
            raise ValueError(
                "rir_dataset loading is not implemented; pass an explicit rir array"
            )
        if self.rir is not None and not isinstance(self.rir, (tuple, np.ndarray)):
            object.__setattr__(self, "rir", tuple(float(v) for v in self.rir))
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(
        cls, config: Any, *, waveform_key: str = WAVEFORM
    ) -> RIRConvolution:
        params = _config_data(
            config,
            {},
            defaults={
                "prob": 0.3,
                "rir": None,
                "rir_dataset": None,
                "normalize_ir": True,
                "compensate_delay": True,
            },
            strict_owner="RIRConvolution",
        )
        return cls(
            prob=float(params["prob"]),
            rir=params["rir"],
            rir_dataset=params["rir_dataset"],
            normalize_ir=bool(params["normalize_ir"]),
            compensate_delay=bool(params["compensate_delay"]),
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="RIRConvolution")
        out = rir_convolution(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
            rir=self.rir,
            rir_dataset=self.rir_dataset,
            normalize_ir=self.normalize_ir,
            compensate_delay=self.compensate_delay,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class SpeedPerturb:
    """Picklable per-sample ``HostTransform`` applying random speed perturbation."""

    prob: float = 0.3
    rates: tuple[float, ...] = (0.9, 1.0, 1.1)
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        rate_tuple = tuple(float(r) for r in self.rates)
        object.__setattr__(self, "rates", rate_tuple)
        if not rate_tuple:
            raise ValueError("rates must be non-empty")
        if any(rate <= 0.0 for rate in rate_tuple):
            raise ValueError("all speed perturb rates must be positive")
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(cls, config: Any, *, waveform_key: str = WAVEFORM) -> SpeedPerturb:
        params = _config_data(
            config,
            {},
            defaults={"prob": 0.3, "rates": (0.9, 1.0, 1.1)},
            strict_owner="SpeedPerturb",
        )
        return cls(
            prob=float(params["prob"]),
            rates=tuple(float(r) for r in params["rates"]),
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="SpeedPerturb")
        out = speed_perturb(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
            rates=self.rates,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


@dataclass(frozen=True)
class CodecSimulation:
    """Picklable per-sample ``HostTransform`` applying codec roundtrip simulation."""

    prob: float = 0.2
    codec: CodecKind = "mulaw"
    waveform_key: str = WAVEFORM

    def __post_init__(self) -> None:
        _ensure_probability("prob", self.prob)
        if self.codec not in get_args(CodecKind):
            raise ValueError("codec must be one of 'mulaw', 'alaw', or 'mp3_proxy'")
        if not isinstance(self.waveform_key, str) or not self.waveform_key:
            raise ValueError("waveform_key must be a non-empty string.")

    @classmethod
    def from_config(
        cls, config: Any, *, waveform_key: str = WAVEFORM
    ) -> CodecSimulation:
        params = _config_data(
            config,
            {},
            defaults={"prob": 0.2, "codec": "mulaw"},
            strict_owner="CodecSimulation",
        )
        return cls(
            prob=float(params["prob"]),
            codec=params["codec"],
            waveform_key=waveform_key,
        )

    @property
    def is_stochastic(self) -> bool:
        return self.prob > 0.0

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.is_stochastic:
            return dict(sample)
        gen = _resolve_rng(rng, required_for="CodecSimulation")
        out = codec_simulation(
            sample[self.waveform_key],
            sample.get(SAMPLE_RATE),
            rng=gen,
            prob=self.prob,
            codec=self.codec,
        )
        return _update_sample_waveform(sample, self.waveform_key, out)


_WAVEFORM_AUGMENT_ALIASES: dict[str, str] = {
    "random_time_shift": "time_shift",
}


def _canonical_waveform_augment_name(name: str) -> str:
    return _WAVEFORM_AUGMENT_ALIASES.get(name, name)


def normalize_waveform_augment_specs(
    augmentations: Mapping[str, Any] | Sequence[Any] | str | None,
) -> list[dict[str, Any]]:
    """Normalize string, mapping, or sequence waveform augmentation specs into flat dicts."""
    if augmentations is None:
        return []
    if isinstance(augmentations, str):
        return [{"name": _canonical_waveform_augment_name(augmentations)}]
    if isinstance(augmentations, Mapping):
        if "name" in augmentations:
            spec = dict(augmentations)
            spec["name"] = _canonical_waveform_augment_name(str(spec["name"]))
            return [spec]
        specs: list[dict[str, Any]] = []
        for name, value in augmentations.items():
            if value is None or value is False:
                continue
            key = _canonical_waveform_augment_name(str(name))
            if value is True:
                specs.append({"name": key})
            elif isinstance(value, Mapping):
                specs.append({"name": key, **dict(value)})
            else:
                specs.append({"name": key, "config": value})
        return specs

    specs = []
    for item in augmentations:
        specs.extend(normalize_waveform_augment_specs(item))
    return specs


_WAVEFORM_AUGMENT_FNS: dict[WaveformAugmentName, Callable[..., np.ndarray]] = {
    "random_gain": random_gain,
    "time_shift": time_shift,
    "random_time_shift": time_shift,
    "random_crop": random_crop,
    "additive_noise": additive_noise,
    "colored_noise": colored_noise,
    "polarity_inversion": polarity_inversion,
    "random_clipping": random_clipping,
    "dynamic_range_compression": dynamic_range_compression,
    "rir_convolution": rir_convolution,
    "speed_perturb": speed_perturb,
    "codec_simulation": codec_simulation,
}


def build_waveform_augment_transforms(
    augmentations: Mapping[str, Any] | Sequence[Any] | str | None,
    *,
    waveform_key: str = WAVEFORM,
) -> tuple[HostTransform, ...]:
    """Compile normalized waveform augmentation specs into picklable ``HostTransform``s."""
    specs = normalize_waveform_augment_specs(augmentations)
    transforms: list[HostTransform] = []
    for spec in specs:
        kwargs = dict(spec)
        name = _canonical_waveform_augment_name(kwargs.pop("name"))
        cfg = kwargs.pop("config", None)
        merged = _config_data(cfg, kwargs, defaults={}) if cfg is not None else kwargs
        if name == "random_gain":
            transforms.append(RandomGain.from_config(merged, waveform_key=waveform_key))
        elif name == "time_shift":
            transforms.append(
                RandomTimeShift.from_config(merged, waveform_key=waveform_key)
            )
        elif name == "random_crop":
            transforms.append(RandomCrop.from_config(merged, waveform_key=waveform_key))
        elif name == "additive_noise":
            transforms.append(
                AdditiveNoise.from_config(
                    merged, default_kind="white", waveform_key=waveform_key
                )
            )
        elif name == "colored_noise":
            transforms.append(
                AdditiveNoise.from_config(
                    merged, default_kind="pink", waveform_key=waveform_key
                )
            )
        elif name == "polarity_inversion":
            transforms.append(
                PolarityInversion.from_config(merged, waveform_key=waveform_key)
            )
        elif name == "random_clipping":
            transforms.append(
                RandomClipping.from_config(merged, waveform_key=waveform_key)
            )
        elif name == "dynamic_range_compression":
            transforms.append(
                DynamicRangeCompression.from_config(merged, waveform_key=waveform_key)
            )
        elif name == "rir_convolution":
            transforms.append(
                RIRConvolution.from_config(merged, waveform_key=waveform_key)
            )
        elif name == "speed_perturb":
            transforms.append(
                SpeedPerturb.from_config(merged, waveform_key=waveform_key)
            )
        elif name == "codec_simulation":
            transforms.append(
                CodecSimulation.from_config(merged, waveform_key=waveform_key)
            )
        else:
            available = ", ".join(sorted(_WAVEFORM_AUGMENT_FNS))
            raise ValueError(
                f"Audio waveform augment '{name}' not found. Available: {available}"
            )
    return tuple(transforms)


def apply_waveform_augmentations(
    sample: Mapping[str, Any],
    augmentations: Mapping[str, Any] | Sequence[Any] | str | None,
    *,
    rng: np.random.Generator | None = None,
    seed: SeedLike | None = None,
    is_training: bool = True,
    augment_eval: bool = False,
    audio_key: str = WAVEFORM,
) -> dict[str, Any]:
    """Apply a sequence of waveform augmentations to a sample dict."""
    specs = normalize_waveform_augment_specs(augmentations)
    if not specs or not _enabled(is_training, augment_eval):
        return dict(sample)

    gen = _resolve_rng(rng, seed, required_for="apply_waveform_augmentations")
    waveform = sample[audio_key]
    sample_rate = sample.get(SAMPLE_RATE)

    for spec in specs:
        kwargs = dict(spec)
        name = kwargs.pop("name")
        fn = _WAVEFORM_AUGMENT_FNS.get(name)
        if fn is None:
            available = ", ".join(sorted(_WAVEFORM_AUGMENT_FNS))
            raise ValueError(
                f"Audio waveform augment '{name}' not found. Available: {available}"
            )
        waveform = fn(
            waveform,
            sample_rate,
            rng=gen,
            is_training=is_training,
            augment_eval=augment_eval,
            **kwargs,
        )

    return _update_sample_waveform(sample, audio_key, np.asarray(waveform))


__all__ = [
    "AdditiveNoise",
    "CodecKind",
    "CodecSimulation",
    "DynamicRangeCompression",
    "NoiseKind",
    "PolarityInversion",
    "RIRConvolution",
    "RandomClipping",
    "RandomCrop",
    "RandomGain",
    "RandomTimeShift",
    "ShiftMode",
    "SpeedPerturb",
    "additive_noise",
    "apply_waveform_augmentations",
    "build_waveform_augment_transforms",
    "codec_simulation",
    "colored_noise",
    "dynamic_range_compression",
    "make_colored_noise",
    "normalize_waveform_augment_specs",
    "polarity_inversion",
    "random_clipping",
    "random_crop",
    "random_gain",
    "rir_convolution",
    "speed_perturb",
    "time_shift",
]
