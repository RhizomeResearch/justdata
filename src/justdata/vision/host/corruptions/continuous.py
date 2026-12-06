"""Continuous strengths, episode seeds, auxiliary maps, and ordered stacks (pure NumPy)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
import math
from numbers import Real
from typing import Any

import numpy as np

from justdata.core.executed_config import canonical_config_sha256
from justdata.vision.host.corruptions.registry import (
    CorruptionDescriptor,
    CorruptionFn,
    RegisteredVisionCorruption,
    SeedKey,
    SeedLike,
    _entry_descriptor,
    _finalize_corruption,
    _get_registered_entry,
    _validate_image,
    _validate_seed,
    _with_input_shape,
    draw_seed,
    render_unit_image,
    select_mode,
    stable_int64_hash,
    unit_image,
)
from justdata.vision.host.horizon import Horizon

StackStep = tuple[str, str, float]
_ResolvedStep = tuple[CorruptionDescriptor, CorruptionFn, float]


@dataclass(frozen=True, slots=True)
class CorruptionRecord:
    """What one continuous-strength corruption call resolved and ran."""

    name: str
    version: str
    identity: str
    strength: float
    parameters: tuple[tuple[str, float], ...]
    spatial_scale_policy: str
    reference_width: int | None
    image_width: int | None
    mode: str | None
    auxiliary_inputs: tuple[str, ...]
    episode_seed: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "identity": self.identity,
            "strength": self.strength,
            "parameters": dict(self.parameters),
            "spatial_scale_policy": self.spatial_scale_policy,
            "reference_width": self.reference_width,
            "image_width": self.image_width,
            "mode": self.mode,
            "auxiliary_inputs": list(self.auxiliary_inputs),
            "episode_seed": self.episode_seed,
        }


@dataclass(frozen=True, slots=True)
class CorruptionResult:
    image: np.ndarray
    record: CorruptionRecord


@dataclass(frozen=True, slots=True)
class CorruptionStackRecord:
    """Ordered step records; the identity covers each step's identity and strength."""

    steps: tuple[CorruptionRecord, ...]

    @property
    def identity(self) -> str:
        return corruption_stack_identity(
            [(step.identity, step.strength) for step in self.steps]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True, slots=True)
class CorruptionStackResult:
    image: np.ndarray
    record: CorruptionStackRecord


def corruption_stack_identity(steps: Sequence[tuple[str, float]]) -> str:
    """Digest of ordered ``(descriptor identity, strength)`` pairs."""
    digest = canonical_config_sha256(
        [
            {"identity": identity, "strength": float(strength)}
            for identity, strength in steps
        ]
    )
    return f"stack:sha256:{digest}"


def resolve_parameters(name: str, version: str, strength: float) -> dict[str, float]:
    """Return the float32-rounded parameters that ``strength`` renders with."""
    descriptor = _strength_descriptor(name, version)
    return _interpolate(descriptor, _validate_strength(strength, descriptor))


def apply_corruption_at(
    image: np.ndarray,
    *,
    name: str,
    version: str,
    strength: float,
    seed: SeedLike,
    episode_seed: SeedLike | None = None,
    depth_m: np.ndarray | None = None,
    horizon: Horizon | None = None,
    region: np.ndarray | None = None,
) -> CorruptionResult:
    """Apply a corruption at a continuous strength and return its record."""
    entry = _strength_entry(name, version)
    descriptor = _entry_descriptor(entry)
    validated_strength = _validate_strength(strength, descriptor)
    arr = _validate_image(image, descriptor)
    seed_key = _validate_seed(seed, descriptor)
    episode_key = (
        None if episode_seed is None else _validate_seed(episode_seed, descriptor)
    )
    provided = _provided_auxiliary(depth_m=depth_m, horizon=horizon, region=region)
    _reject_undeclared(provided, descriptor.auxiliary_inputs, descriptor.name)
    auxiliary = _validate_auxiliary(provided, arr)
    parameters = _interpolate(descriptor, validated_strength)

    if validated_strength == 0.0:
        rendered = arr.astype(np.float32)
    else:
        rendered = np.float32(255.0) * _render(
            entry.fn,
            descriptor,
            unit_image(arr),
            parameters,
            frame_seed=seed_key,
            episode_seed=episode_key,
            auxiliary=auxiliary,
        )
    corrupted = _with_input_shape(
        _finalize_corruption(rendered, descriptor),
        arr,
        descriptor,
    )
    record = _record(
        descriptor,
        descriptor.identity,
        validated_strength,
        parameters,
        arr,
        provided=frozenset(auxiliary),
        episode_provided=episode_key is not None,
    )
    return CorruptionResult(image=corrupted, record=record)


def apply_corruption_stack(
    image: np.ndarray,
    *,
    steps: Sequence[StackStep],
    seed: SeedLike,
    episode_seed: SeedLike | None = None,
    depth_m: np.ndarray | None = None,
    horizon: Horizon | None = None,
    region: np.ndarray | None = None,
) -> CorruptionStackResult:
    """Apply ordered ``(name, version, strength)`` steps in float, rounding once."""
    if not steps:
        raise ValueError("A corruption stack needs at least one step.")
    return _apply_resolved_stack(
        image,
        steps=_resolve_steps(steps),
        identities={},
        seed=seed,
        episode_seed=episode_seed,
        depth_m=depth_m,
        horizon=horizon,
        region=region,
    )


def _apply_resolved_stack(
    image: np.ndarray,
    *,
    steps: Sequence[_ResolvedStep],
    identities: dict[int, str],
    seed: SeedLike,
    episode_seed: SeedLike | None,
    depth_m: np.ndarray | None,
    horizon: Horizon | None,
    region: np.ndarray | None,
) -> CorruptionStackResult:
    descriptors = [descriptor for descriptor, _fn, _strength in steps]
    strengths = [strength for _descriptor, _fn, strength in steps]
    arr = _validate_image(image, descriptors[0])
    seed_key = _validate_seed(seed, descriptors[0])
    episode_key = (
        None if episode_seed is None else _validate_seed(episode_seed, descriptors[0])
    )
    provided = _provided_auxiliary(depth_m=depth_m, horizon=horizon, region=region)
    declared = {name for d in descriptors for name in d.auxiliary_inputs}
    _reject_undeclared(provided, tuple(sorted(declared)), "this stack")
    auxiliary = _validate_auxiliary(provided, arr)

    image01 = unit_image(arr)
    records: list[CorruptionRecord] = []
    for index, (descriptor, fn, strength) in enumerate(steps):
        step_auxiliary = {
            name: value
            for name, value in auxiliary.items()
            if name in descriptor.auxiliary_inputs
        }
        parameters = _interpolate(descriptor, strength)
        # ``identities`` memoizes each step's descriptor digest across calls because
        # rebuilding it per record dominates cheap renders; filling it lazily here
        # keeps an unserializable identity failing at the same point as before.
        identity = identities.get(index)
        if identity is None:
            identity = identities[index] = descriptor.identity
        if strength > 0.0:
            salt = stable_int64_hash(f"{index}:{identity}") % (2**31)
            image01 = _render(
                fn,
                descriptor,
                image01,
                parameters,
                frame_seed=draw_seed(seed_key, salt),
                episode_seed=(
                    None if episode_key is None else draw_seed(episode_key, salt)
                ),
                auxiliary=step_auxiliary,
            )
        records.append(
            _record(
                descriptor,
                identity,
                strength,
                parameters,
                arr,
                provided=frozenset(step_auxiliary),
                episode_provided=episode_key is not None,
            )
        )

    rendered = (
        np.float32(255.0) * image01
        if any(s > 0.0 for s in strengths)
        else arr.astype(np.float32)
    )
    corrupted = _with_input_shape(
        _finalize_corruption(rendered, descriptors[0]),
        arr,
        descriptors[0],
    )
    return CorruptionStackResult(
        image=corrupted,
        record=CorruptionStackRecord(steps=tuple(records)),
    )


@dataclass(frozen=True)
class VisionCorruptionStackTransform:
    """Picklable ``HostTransform`` applying a continuous-strength corruption stack."""

    steps: tuple[StackStep, ...]
    image_key: str = "image"
    depth_key: str | None = None
    region_key: str | None = None
    horizon: Horizon | None = None

    def __post_init__(self) -> None:
        if isinstance(self.steps, (str, bytes)) or not isinstance(self.steps, Sequence):
            raise TypeError(
                "steps must be a sequence of (name, version, strength) tuples."
            )
        normalized = tuple(
            (str(name), str(version), float(strength))
            for name, version, strength in self.steps
        )
        object.__setattr__(self, "steps", normalized)
        if not self._resolved_steps:
            raise ValueError("A corruption stack needs at least one step.")

    @cached_property
    def _resolved_steps(self) -> tuple[_ResolvedStep, ...]:
        # Cached in the instance ``__dict__`` (not a dataclass field) by
        # ``__post_init__``, so pickled copies run in spawned workers whose
        # registry lacks registrations made only in the main process.
        return _resolve_steps(self.steps)

    @cached_property
    def _step_identities(self) -> dict[int, str]:
        return {}

    @property
    def is_stochastic(self) -> bool:
        return any(
            descriptor.uses_randomness and strength > 0.0
            for descriptor, _fn, strength in self._resolved_steps
        )

    @property
    def identity(self) -> str:
        return corruption_stack_identity(
            [
                (descriptor.identity, strength)
                for descriptor, _fn, strength in self._resolved_steps
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "steps": [
                {"name": name, "version": version, "strength": strength}
                for name, version, strength in self.steps
            ],
            "image_key": self.image_key,
            "depth_key": self.depth_key,
            "region_key": self.region_key,
            "horizon": _horizon_config(self.horizon),
        }

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if self.is_stochastic:
            if rng is None:
                raise ValueError(
                    "VisionCorruptionStackTransform is stochastic and requires a PCG64 rng."
                )
            raw = rng.integers(0, 2**31 - 1, size=2, dtype=np.int64)
            seed_key: SeedKey = (int(raw[0]), int(raw[1]))
        else:
            seed_key = (0, 0)

        depth_m = sample.get(self.depth_key) if self.depth_key is not None else None
        region = sample.get(self.region_key) if self.region_key is not None else None
        result = _apply_resolved_stack(
            sample[self.image_key],
            steps=self._resolved_steps,
            identities=self._step_identities,
            seed=seed_key,
            episode_seed=None,
            depth_m=depth_m,
            horizon=self.horizon,
            region=region,
        )
        return sample | {self.image_key: result.image}


def _horizon_config(horizon: Horizon | None) -> dict[str, float | None] | None:
    return None if horizon is None else horizon.to_dict()


def _strength_descriptor(name: str, version: str) -> CorruptionDescriptor:
    return _entry_descriptor(_strength_entry(name, version))


def _strength_entry(name: str, version: str) -> RegisteredVisionCorruption:
    entry = _get_registered_entry(name, version)
    if not _entry_descriptor(entry).supports_strength:
        raise ValueError(
            f"Corruption '{name}@{version}' declares only integer severities; "
            "continuous strengths and stacks need identity_parameters."
        )
    return entry


def _resolve_steps(steps: Sequence[StackStep]) -> tuple[_ResolvedStep, ...]:
    entries = [_strength_entry(name, version) for name, version, _strength in steps]
    return tuple(
        (
            _entry_descriptor(entry),
            entry.fn,
            _validate_strength(strength, _entry_descriptor(entry)),
        )
        for (_name, _version, strength), entry in zip(steps, entries, strict=True)
    )


def _validate_strength(strength: Any, descriptor: CorruptionDescriptor) -> float:
    if isinstance(strength, (bool, np.bool_, np.ndarray)) or not isinstance(
        strength, Real
    ):
        raise TypeError("Corruption strength must be a Python number.")
    value = float(strength)
    if not math.isfinite(value) or not 0.0 <= value <= descriptor.max_strength:
        raise ValueError(
            f"Corruption '{descriptor.name}@{descriptor.version}' strength must be "
            f"in [0, {descriptor.max_strength}]."
        )
    return value


def _interpolate(
    descriptor: CorruptionDescriptor,
    strength: float,
) -> dict[str, float]:
    rows = descriptor.strength_rows()
    lower = math.floor(strength)
    upper = min(lower + 1, len(rows) - 1)
    fraction = strength - lower
    resolved: dict[str, float] = {}
    for name, rule in descriptor.interpolation:
        start = rows[lower][name]
        end = rows[upper][name]
        if fraction == 0.0:
            value = start
        elif rule == "linear":
            value = start + fraction * (end - start)
        elif rule == "log":
            value = math.exp(
                math.log(start) + fraction * (math.log(end) - math.log(start))
            )
        else:
            value = start if fraction < 0.5 else end
        resolved[name] = float(np.float32(value))
    return resolved


def _render(
    fn: CorruptionFn,
    descriptor: CorruptionDescriptor,
    image01: np.ndarray,
    parameters: Mapping[str, float],
    *,
    frame_seed: SeedKey,
    episode_seed: SeedKey | None,
    auxiliary: Mapping[str, Any],
) -> np.ndarray:
    return render_unit_image(
        fn,
        descriptor,
        image01,
        parameters,
        frame_seed=frame_seed,
        episode_seed=episode_seed,
        mode=select_mode(descriptor, frozenset(auxiliary)),
        auxiliary=auxiliary,
    )


def _record(
    descriptor: CorruptionDescriptor,
    identity: str,
    strength: float,
    parameters: Mapping[str, float],
    image: np.ndarray,
    *,
    provided: frozenset[str],
    episode_provided: bool,
) -> CorruptionRecord:
    return CorruptionRecord(
        name=descriptor.name,
        version=descriptor.version,
        identity=identity,
        strength=strength,
        parameters=tuple(parameters.items()),
        spatial_scale_policy=descriptor.spatial_scale_policy,
        reference_width=descriptor.reference_width,
        image_width=int(image.shape[1]),
        mode=select_mode(descriptor, provided),
        auxiliary_inputs=tuple(
            name for name in descriptor.auxiliary_inputs if name in provided
        ),
        episode_seed="provided" if episode_provided else "derived_from_seed",
    )


def _provided_auxiliary(**inputs: Any) -> dict[str, Any]:
    return {name: value for name, value in inputs.items() if value is not None}


def _reject_undeclared(
    provided: Mapping[str, Any],
    declared: tuple[str, ...],
    owner: str,
) -> None:
    undeclared = sorted(set(provided) - set(declared))
    if undeclared:
        raise ValueError(
            f"Auxiliary inputs {undeclared} are not used by {owner}; "
            f"accepted: {list(declared)}."
        )


def _validate_auxiliary(
    provided: Mapping[str, Any],
    image: np.ndarray,
) -> dict[str, Any]:
    validated: dict[str, Any] = {}
    if "depth_m" in provided:
        depth = _validate_map(
            provided["depth_m"], image, "depth_m", np.dtype(np.float32)
        )
        if not bool(np.all(depth >= np.float32(0.0))):
            raise ValueError("depth_m must be non-negative metres (inf is allowed).")
        validated["depth_m"] = depth
    if "region" in provided:
        validated["region"] = _validate_map(
            provided["region"], image, "region", np.dtype(np.bool_)
        )
    if "horizon" in provided:
        horizon = provided["horizon"]
        if not isinstance(horizon, Horizon):
            raise TypeError("horizon must be a justdata.vision.host.horizon.Horizon.")
        validated["horizon"] = _horizon_arrays(horizon)
    return validated


def _validate_map(
    value: Any,
    image: np.ndarray,
    name: str,
    dtype: np.dtype[Any],
) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype.name}, got {arr.dtype.name}.")
    if arr.ndim != 2:
        raise ValueError(f"{name} must be an HW rank-2 array.")
    if arr.shape != image.shape[:2]:
        raise ValueError(
            f"{name} must match the image height and width {image.shape[:2]}; "
            f"got {arr.shape}."
        )
    return arr


def _horizon_arrays(horizon: Horizon) -> dict[str, Any]:
    return {
        "rows": np.array([horizon.left_row, horizon.right_row], dtype=np.float32),
        "camera_height_m": (
            None if horizon.camera_height_m is None else float(horizon.camera_height_m)
        ),
        "focal_length_px": (
            None if horizon.focal_length_px is None else float(horizon.focal_length_px)
        ),
    }


__all__ = [
    "CorruptionRecord",
    "CorruptionResult",
    "CorruptionStackRecord",
    "CorruptionStackResult",
    "StackStep",
    "VisionCorruptionStackTransform",
    "apply_corruption_at",
    "apply_corruption_stack",
    "corruption_stack_identity",
    "resolve_parameters",
]
