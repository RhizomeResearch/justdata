"""JAX-, TensorFlow-, and SciPy-free vision corruption registry and HostTransform."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, cast

import numpy as np

from justdata.core.registry import VISION_CORRUPTION_REGISTRY, qualified_name

PlainValue = str | int | float | bool | None | tuple["PlainValue", ...]
SeverityParameters = tuple[
    tuple[int, tuple[tuple[str, PlainValue], ...]],
    ...,
]
SeedKey = tuple[int, ...]
SeedLike = int | np.integer[Any] | Sequence[int] | np.ndarray | np.random.SeedSequence
# Severity-only implementations are called as ``fn(image, severity, seed)``.
# Continuous-strength implementations are called as
# ``fn(image01, parameters, *, frame_seed, episode_seed, mode, **auxiliary)``
# on float32 RGB in [0, 1], with one float per declared parameter and one
# keyword (possibly None) per declared auxiliary input.
CorruptionFn = Callable[..., np.ndarray]

INTERPOLATION_RULES = ("linear", "log", "nearest")
SPATIAL_SCALE_POLICIES = ("absolute_pixels", "relative_to_width")
AUXILIARY_INPUTS = ("depth_m", "horizon", "region")
EPISODE_SEED_SALT = 0x45504953
_STRENGTH_ROUNDING_POLICY = "clip_then_round_half_to_even"
_STRENGTH_FIELD_DEFAULTS: dict[str, Any] = {
    "interpolation": (),
    "spatial_scale_policy": "absolute_pixels",
    "reference_width": None,
    "spatial_parameters": (),
    "episode_draws": (),
    "frame_draws": (),
    "auxiliary_inputs": (),
    "modes": (),
    "label_effect": None,
}

_SEMANTIC_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_MINIC_VERSIONS: dict[str, str] = {
    "blur": "2.0.0",
    "digital": "2.0.0",
    "noise": "2.0.0",
    "weather": "2.0.0",
}


def _python_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "tolist"):
        return _python_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_python_value(child) for child in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def stable_int64_hash(value: Any) -> int:
    """Return a process-stable non-negative 63-bit hash matching ``justdata.core.metadata``."""
    resolved = _python_value(value)
    if resolved is None:
        resolved = ""
    digest = hashlib.sha256(str(resolved).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) & ((1 << 63) - 1)


def _plain_value(value: PlainValue) -> Any:
    if isinstance(value, tuple):
        return [_plain_value(child) for child in value]
    return value


def _validate_plain_value(value: PlainValue, *, field: str) -> None:
    if isinstance(value, tuple):
        for child in value:
            _validate_plain_value(child, field=field)
        return
    if value is not None and not isinstance(value, (str, int, float, bool)):
        raise TypeError(f"{field} must contain only immutable plain Python values.")


def _registry_key(name: str, version: str | None) -> str:
    return name if version is None else f"{name}@{version}"


@dataclass(frozen=True, slots=True)
class CorruptionDescriptor:
    """Immutable, serializable semantics for one vision corruption implementation.

    A descriptor that declares ``identity_parameters`` also accepts continuous
    strengths in ``[0, max severity]``: strength 0 is the identity row, integer
    strengths are the severity rows, and each parameter is interpolated between
    adjacent rows by its ``interpolation`` rule.
    """

    name: str
    version: str
    input_domain: str
    input_dtypes: tuple[str, ...]
    output_domain: str
    output_shape: str
    output_dtype: str
    severity_values: tuple[int, ...]
    severity_parameters: SeverityParameters
    uses_randomness: bool
    seed_contract: str
    clipping_policy: str
    rounding_policy: str
    implementation: str
    implementation_parameters: tuple[tuple[str, PlainValue], ...] = ()
    identity_parameters: tuple[tuple[str, int | float], ...] = ()
    interpolation: tuple[tuple[str, str], ...] = ()
    spatial_scale_policy: str = "absolute_pixels"
    reference_width: int | None = None
    spatial_parameters: tuple[str, ...] = ()
    episode_draws: tuple[str, ...] = ()
    frame_draws: tuple[str, ...] = ()
    auxiliary_inputs: tuple[str, ...] = ()
    modes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    label_effect: str | None = None

    @property
    def supports_strength(self) -> bool:
        return bool(self.identity_parameters)

    @property
    def max_strength(self) -> int:
        return max(self.severity_values)

    def strength_rows(self) -> tuple[dict[str, float], ...]:
        """The identity row followed by severity rows 1..N, as floats."""
        rows = (self.identity_parameters,) + tuple(
            parameters for _level, parameters in self.severity_parameters
        )
        return tuple(
            {name: float(cast(float, value)) for name, value in row} for row in rows
        )

    def _validate_strength_contract(self) -> None:
        key = f"{self.name}@{self.version}"
        if not self.supports_strength:
            declared = [
                field
                for field, default in _STRENGTH_FIELD_DEFAULTS.items()
                if getattr(self, field) != default
            ]
            if declared:
                raise ValueError(
                    f"Corruption '{key}' declares {declared} without "
                    "identity_parameters."
                )
            return

        if self.severity_values != tuple(range(1, len(self.severity_values) + 1)):
            raise ValueError(
                f"Corruption '{key}' severity values must be 1..N for continuous "
                "strength."
            )
        if self.rounding_policy != _STRENGTH_ROUNDING_POLICY:
            raise ValueError(
                f"Corruption '{key}' continuous strength requires rounding policy "
                f"'{_STRENGTH_ROUNDING_POLICY}'."
            )
        if not self.label_effect:
            raise ValueError(f"Corruption '{key}' must declare its label_effect.")

        names = tuple(name for name, _value in self.identity_parameters)
        if tuple(name for name, _rule in self.interpolation) != names:
            raise ValueError(
                f"Corruption '{key}' interpolation must list every identity "
                "parameter in the same order."
            )
        rows = (self.identity_parameters,) + tuple(
            parameters for _level, parameters in self.severity_parameters
        )
        for row in rows:
            if tuple(name for name, _value in row) != names:
                raise ValueError(
                    f"Corruption '{key}' severity rows must list the identity "
                    "parameters in the same order."
                )
            for name, value in row:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Corruption '{key}' parameter '{name}' must be a finite "
                        "number in every row."
                    )
        for name, rule in self.interpolation:
            if rule not in INTERPOLATION_RULES:
                raise ValueError(
                    f"Corruption '{key}' parameter '{name}' interpolation must be "
                    f"one of {INTERPOLATION_RULES}."
                )
            if rule == "log" and any(row[name] <= 0 for row in self.strength_rows()):
                raise ValueError(
                    f"Corruption '{key}' parameter '{name}' uses log interpolation "
                    "and must be positive in every row."
                )

        if self.spatial_scale_policy not in SPATIAL_SCALE_POLICIES:
            raise ValueError(
                f"Corruption '{key}' spatial_scale_policy must be one of "
                f"{SPATIAL_SCALE_POLICIES}."
            )
        if self.spatial_scale_policy == "absolute_pixels":
            if self.reference_width is not None or self.spatial_parameters:
                raise ValueError(
                    f"Corruption '{key}' absolute_pixels takes no reference_width "
                    "or spatial_parameters."
                )
        elif (
            isinstance(self.reference_width, bool)
            or not isinstance(self.reference_width, int)
            or self.reference_width <= 0
        ):
            raise ValueError(
                f"Corruption '{key}' relative_to_width needs a positive integer "
                "reference_width."
            )
        unknown_spatial = set(self.spatial_parameters) - set(names)
        if unknown_spatial:
            raise ValueError(
                f"Corruption '{key}' spatial parameters {sorted(unknown_spatial)} "
                "are not declared parameters."
            )

        if len(set(self.auxiliary_inputs)) != len(self.auxiliary_inputs) or (
            set(self.auxiliary_inputs) - set(AUXILIARY_INPUTS)
        ):
            raise ValueError(
                f"Corruption '{key}' auxiliary inputs must be unique names from "
                f"{AUXILIARY_INPUTS}."
            )
        if bool(self.auxiliary_inputs) != bool(self.modes):
            raise ValueError(
                f"Corruption '{key}' declares modes exactly when it accepts "
                "auxiliary inputs."
            )
        mode_names = [mode for mode, _requires in self.modes]
        if len(set(mode_names)) != len(mode_names):
            raise ValueError(f"Corruption '{key}' mode names must be unique.")
        for mode, requires in self.modes:
            if set(requires) - set(self.auxiliary_inputs):
                raise ValueError(
                    f"Corruption '{key}' mode '{mode}' requires undeclared inputs."
                )
        if self.modes and self.modes[-1][1]:
            raise ValueError(
                f"Corruption '{key}' last mode must be the fallback that requires "
                "no auxiliary input."
            )

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Corruption descriptor name must be non-empty.")
        if _SEMANTIC_VERSION.fullmatch(self.version) is None:
            raise ValueError(
                "Corruption descriptor version must use semantic X.Y.Z form."
            )
        if not self.input_domain or not self.input_dtypes:
            raise ValueError("Corruption input domain and dtypes must be declared.")
        if not self.output_domain or not self.output_shape or not self.output_dtype:
            raise ValueError(
                "Corruption output domain, shape, and dtype must be declared."
            )
        if not self.severity_values or len(set(self.severity_values)) != len(
            self.severity_values
        ):
            raise ValueError("Corruption severity values must be non-empty and unique.")
        table_levels = tuple(level for level, _params in self.severity_parameters)
        if table_levels != self.severity_values:
            raise ValueError(
                "Corruption severity parameter rows must follow severity_values."
            )
        for level, parameters in self.severity_parameters:
            names = tuple(name for name, _value in parameters)
            if len(set(names)) != len(names):
                raise ValueError(
                    f"Corruption severity {level} has duplicate parameter names."
                )
            for name, value in parameters:
                if not name:
                    raise ValueError(
                        "Corruption severity parameter names must be non-empty."
                    )
                _validate_plain_value(
                    value,
                    field=f"severity_parameters[{level}].{name}",
                )
        implementation_names = tuple(
            name for name, _value in self.implementation_parameters
        )
        if len(set(implementation_names)) != len(implementation_names):
            raise ValueError(
                "Corruption implementation parameter names must be unique."
            )
        for name, value in self.implementation_parameters:
            if not name:
                raise ValueError(
                    "Corruption implementation parameter names must be non-empty."
                )
            _validate_plain_value(
                value,
                field=f"implementation_parameters.{name}",
            )
        for field_name in (
            "seed_contract",
            "clipping_policy",
            "rounding_policy",
            "implementation",
        ):
            if not getattr(self, field_name):
                raise ValueError(f"Corruption descriptor {field_name} is required.")
        self._validate_strength_contract()

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": self.name,
            "version": self.version,
            "input_domain": self.input_domain,
            "input_dtypes": list(self.input_dtypes),
            "output_domain": self.output_domain,
            "output_shape": self.output_shape,
            "output_dtype": self.output_dtype,
            "severity_values": list(self.severity_values),
            "severity_parameters": [
                {
                    "severity": level,
                    "parameters": {
                        name: _plain_value(value) for name, value in parameters
                    },
                }
                for level, parameters in self.severity_parameters
            ],
            "uses_randomness": self.uses_randomness,
            "seed_contract": self.seed_contract,
            "clipping_policy": self.clipping_policy,
            "rounding_policy": self.rounding_policy,
            "implementation": self.implementation,
            "implementation_parameters": {
                name: _plain_value(value)
                for name, value in self.implementation_parameters
            },
        }
        if self.supports_strength:
            result |= {
                "identity_parameters": dict(self.identity_parameters),
                "interpolation": dict(self.interpolation),
                "spatial_scale_policy": self.spatial_scale_policy,
                "reference_width": self.reference_width,
                "spatial_parameters": list(self.spatial_parameters),
                "episode_draws": list(self.episode_draws),
                "frame_draws": list(self.frame_draws),
                "auxiliary_inputs": list(self.auxiliary_inputs),
                "modes": [
                    {"mode": mode, "requires": list(requires)}
                    for mode, requires in self.modes
                ],
                "label_effect": self.label_effect,
            }
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def identity(self) -> str:
        digest = hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()
        return f"{self.name}@{self.version}:sha256:{digest}"


@dataclass(frozen=True, slots=True)
class RegisteredVisionCorruption:
    """Entry stored in ``VISION_CORRUPTION_REGISTRY``."""

    name: str
    version: str | None
    fn: CorruptionFn
    descriptor: CorruptionDescriptor | None = None


def severity_table(columns: Mapping[str, Sequence[PlainValue]]) -> SeverityParameters:
    """Build severity rows 1..N from one sequence of values per parameter."""
    lengths = {len(values) for values in columns.values()}
    if len(lengths) != 1:
        raise ValueError("Every severity column must have the same length.")
    (count,) = lengths
    return tuple(
        (
            level,
            tuple((name, values[level - 1]) for name, values in columns.items()),
        )
        for level in range(1, count + 1)
    )


def register_corruption(
    name: str,
    *,
    descriptor: CorruptionDescriptor | None = None,
) -> Callable[[CorruptionFn], CorruptionFn]:
    """Register an unversioned custom extension or an exact versioned corruption."""
    if descriptor is not None and descriptor.name != name:
        raise ValueError(
            f"Corruption descriptor name '{descriptor.name}' does not match "
            f"registration name '{name}'."
        )
    version = descriptor.version if descriptor is not None else None
    key = _registry_key(name, version)

    def decorator(fn: CorruptionFn) -> CorruptionFn:
        entry = RegisteredVisionCorruption(
            name=name,
            version=version,
            fn=fn,
            descriptor=descriptor,
        )
        try:
            VISION_CORRUPTION_REGISTRY.register(key, entry)
        except ValueError as exc:
            existing = VISION_CORRUPTION_REGISTRY.get(key)
            owner = (
                qualified_name(existing.fn)
                if isinstance(existing, RegisteredVisionCorruption)
                else type(existing).__name__
            )
            raise ValueError(
                f"Corruption '{key}' already registered by {owner}."
            ) from exc
        return fn

    return decorator


def _unregister_corruption(name: str, version: str | None = None) -> None:
    """Remove a test-only registration from ``VISION_CORRUPTION_REGISTRY``."""
    key = _registry_key(name, version)
    with VISION_CORRUPTION_REGISTRY._lock:
        VISION_CORRUPTION_REGISTRY._entries.pop(key, None)


def _get_registered_entry(name: str, version: str | None) -> RegisteredVisionCorruption:
    key = _registry_key(name, version)
    try:
        entry = VISION_CORRUPTION_REGISTRY.get(key)
    except ValueError as exc:
        available = [
            f"{item.name}@{item.version}"
            for _k, item in VISION_CORRUPTION_REGISTRY.items()
            if isinstance(item, RegisteredVisionCorruption)
            and item.descriptor is not None
        ]
        if version is None:
            raise ValueError(
                f"Unknown corruption '{name}'. Available: {sorted(available)}"
            ) from exc
        raise ValueError(
            f"Corruption descriptor '{name}@{version}' not found. "
            f"Available: {sorted(available)}"
        ) from exc
    if not isinstance(entry, RegisteredVisionCorruption):
        raise TypeError(
            f"Unexpected registry entry type for '{key}': {type(entry).__name__}."
        )
    return entry


def get_corruption_descriptor(name: str, version: str) -> CorruptionDescriptor:
    entry = _get_registered_entry(name, version)
    if entry.descriptor is None:
        raise ValueError(f"Corruption '{name}@{version}' has no descriptor.")
    return entry.descriptor


def _registered_corruption(name: str, version: str) -> CorruptionFn:
    return _get_registered_entry(name, version).fn


def list_corruption_descriptors() -> tuple[CorruptionDescriptor, ...]:
    descriptors = [
        entry.descriptor
        for _key, entry in VISION_CORRUPTION_REGISTRY.items()
        if isinstance(entry, RegisteredVisionCorruption)
        and entry.descriptor is not None
    ]
    descriptors.sort(key=lambda d: (d.name, d.version))
    return tuple(descriptors)


def list_corruption_versions(name: str) -> tuple[str, ...]:
    versions = [
        entry.version
        for _key, entry in VISION_CORRUPTION_REGISTRY.items()
        if isinstance(entry, RegisteredVisionCorruption)
        and entry.name == name
        and entry.version is not None
        and entry.descriptor is not None
    ]
    return tuple(sorted(versions))


def list_corruptions() -> tuple[str, ...]:
    names = {
        entry.name
        for _key, entry in VISION_CORRUPTION_REGISTRY.items()
        if isinstance(entry, RegisteredVisionCorruption)
    }
    return tuple(sorted(names))


def draw_seed(seed: SeedKey, index: int) -> SeedKey:
    """Stateless child seed for the ``index``-th draw derived from ``seed``."""
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise TypeError(
            f"Seed draw index must be an integer; got {type(index).__name__}."
        )
    seq = np.random.SeedSequence([*seed, int(index) & 0xFFFFFFFF])
    return tuple(int(word) for word in seq.generate_state(4, dtype=np.uint32))


def rng_from_seed(seed: SeedKey) -> np.random.Generator:
    """Create an isolated NumPy ``PCG64`` generator from a normalized seed key."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(seed))))


def unit_image(image: np.ndarray) -> np.ndarray:
    """Map a validated ``[0, 255]`` image to float32 RGB in ``[0, 1]``."""
    return np.clip(
        np.asarray(image, dtype=np.float32) / np.float32(255.0),
        np.float32(0.0),
        np.float32(1.0),
    )


def severity_row_parameters(
    descriptor: CorruptionDescriptor,
    severity: int,
) -> dict[str, float]:
    """Gather one float32-rounded parameter per declared name for ``severity``."""
    row = descriptor.strength_rows()[severity]
    return {
        name: float(np.float32(row[name]))
        for name, _value in descriptor.identity_parameters
    }


def select_mode(
    descriptor: CorruptionDescriptor,
    provided: frozenset[str],
) -> str | None:
    """Return the first declared mode whose required inputs were all provided."""
    for mode, requires in descriptor.modes:
        if set(requires) <= provided:
            return mode
    return None


def render_unit_image(
    fn: CorruptionFn,
    descriptor: CorruptionDescriptor,
    image01: np.ndarray,
    parameters: Mapping[str, float],
    *,
    frame_seed: SeedKey,
    episode_seed: SeedKey | None,
    mode: str | None,
    auxiliary: Mapping[str, Any],
) -> np.ndarray:
    """Run a continuous-strength implementation and clip its output to ``[0, 1]``.

    Spatial parameters are scaled by ``width / reference_width`` here, so each
    implementation receives values in pixels of the image it renders.
    """
    resolved_episode = (
        draw_seed(frame_seed, EPISODE_SEED_SALT)
        if episode_seed is None
        else episode_seed
    )
    scaled: dict[str, float] = {k: float(np.float32(v)) for k, v in parameters.items()}
    if descriptor.spatial_scale_policy == "relative_to_width":
        assert descriptor.reference_width is not None
        width = float(np.float32(image01.shape[1]))
        scale = float(np.float32(width / float(descriptor.reference_width)))
        for name in descriptor.spatial_parameters:
            scaled[name] = float(np.float32(scaled[name] * scale))
    arguments = {name: auxiliary.get(name) for name in descriptor.auxiliary_inputs}
    rendered = fn(
        image01,
        scaled,
        frame_seed=frame_seed,
        episode_seed=resolved_episode,
        mode=mode,
        **arguments,
    )
    return np.clip(
        np.asarray(rendered, dtype=np.float32),
        np.float32(0.0),
        np.float32(1.0),
    )


def apply_corruption(
    image: np.ndarray,
    *,
    name: str,
    version: str,
    severity: int,
    seed: SeedLike,
) -> np.ndarray:
    """Apply an exact versioned corruption using a stateless seed."""
    descriptor = get_corruption_descriptor(name, version)
    arr = _validate_image(image, descriptor)
    sev = _validate_descriptor_severity(severity, descriptor)
    seed_key = _validate_seed(seed, descriptor)
    fn = _registered_corruption(name, version)
    if descriptor.supports_strength:
        rendered = render_unit_image(
            fn,
            descriptor,
            unit_image(arr),
            severity_row_parameters(descriptor, sev),
            frame_seed=seed_key,
            episode_seed=None,
            mode=select_mode(descriptor, frozenset()),
            auxiliary={},
        )
        corrupted = _finalize_corruption(rendered * np.float32(255.0), descriptor)
    else:
        corrupted = _finalize_corruption(fn(arr, sev, seed_key), descriptor)
    return _with_input_shape(corrupted, arr, descriptor)


def apply_minic_corruption(
    image: np.ndarray,
    corruption: str,
    severity: int,
    seed: SeedLike,
) -> np.ndarray:
    """Apply a Mini-C family (version 2.0.0) or unversioned custom corruption."""
    if corruption in _MINIC_VERSIONS:
        return apply_corruption(
            image,
            name=corruption,
            version=_MINIC_VERSIONS[corruption],
            severity=severity,
            seed=seed,
        )

    try:
        entry = _get_registered_entry(corruption, None)
    except ValueError as exc:
        raise ValueError(
            f"Unknown corruption '{corruption}' for the Mini-C wrapper. "
            f"Available: {sorted(_MINIC_VERSIONS)}"
        ) from exc

    sev = _validate_severity(severity)
    seed_key = _normalize_seed(seed, owner=f"Corruption '{corruption}'")
    arr = np.asarray(image, dtype=np.float32)
    corrupted = entry.fn(arr, sev, seed_key)
    clipped = np.clip(np.asarray(corrupted, dtype=np.float32), 0.0, 255.0)
    return np.ascontiguousarray(clipped.astype(np.uint8))


def _with_input_shape(
    corrupted: np.ndarray,
    image: np.ndarray,
    descriptor: CorruptionDescriptor,
) -> np.ndarray:
    if corrupted.shape != image.shape:
        raise ValueError(
            f"Corruption '{descriptor.name}@{descriptor.version}' must "
            f"preserve the input shape {image.shape}; got {corrupted.shape}."
        )
    return np.ascontiguousarray(corrupted)


def _validate_image(
    image: Any,
    descriptor: CorruptionDescriptor,
) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype.name not in descriptor.input_dtypes:
        raise TypeError(
            f"Corruption '{descriptor.name}@{descriptor.version}' requires "
            f"dtype in {descriptor.input_dtypes}, got {arr.dtype.name}."
        )
    if arr.ndim != 3:
        raise ValueError("Corruption input must be an HWC rank-3 array.")
    if arr.shape[-1] != 3:
        raise ValueError("Corruption input must have exactly three RGB channels.")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError("Corruption input spatial dimensions must be positive.")
    return arr


def _normalize_seed(seed: Any, *, owner: str) -> SeedKey:
    if isinstance(seed, np.random.SeedSequence):
        return tuple(int(word) for word in seed.generate_state(4, dtype=np.uint32))
    if isinstance(seed, (bool, np.bool_)):
        raise TypeError(
            f"{owner} requires an integer, shape-(2,) integer seed, or SeedSequence; "
            f"got {type(seed).__name__}."
        )
    if isinstance(seed, (int, np.integer)):
        value = int(seed)
        if value < 0:
            raise ValueError(f"{owner} seed must be non-negative; got {value}.")
        return (value,)
    if isinstance(seed, (np.ndarray, Sequence)) and not isinstance(seed, (str, bytes)):
        arr = np.asarray(seed)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(
                f"{owner} seed array must have an integer dtype, got {arr.dtype.name}."
            )
        if arr.ndim == 0:
            value = int(arr.item())
            if value < 0:
                raise ValueError(f"{owner} seed must be non-negative; got {value}.")
            return (value,)
        if arr.shape != (2,):
            raise ValueError(f"{owner} seed array/sequence must have shape (2,).")
        vals = tuple(int(v) for v in arr.tolist())
        if any(v < 0 for v in vals):
            raise ValueError(f"{owner} seed values must be non-negative.")
        return vals
    raise TypeError(
        f"{owner} requires a non-negative integer, shape-(2,) integer seed, "
        f"or SeedSequence; got {type(seed).__name__}."
    )


def _validate_seed(
    seed: Any,
    descriptor: CorruptionDescriptor,
) -> SeedKey:
    return _normalize_seed(
        seed, owner=f"Corruption '{descriptor.name}@{descriptor.version}'"
    )


def _validate_descriptor_severity(
    severity: Any,
    descriptor: CorruptionDescriptor,
) -> int:
    if isinstance(severity, (bool, np.bool_)):
        raise TypeError("Corruption severity must be an integer, not bool.")
    if isinstance(severity, np.ndarray):
        if severity.ndim != 0:
            raise ValueError("Corruption severity must be a scalar.")
        if severity.dtype == np.bool_ or not np.issubdtype(severity.dtype, np.integer):
            raise TypeError("Corruption severity must be an integer.")
        value = int(severity.item())
    elif isinstance(severity, (int, np.integer)):
        value = int(severity)
    else:
        raise TypeError(
            f"Corruption severity must be an integer; got {type(severity).__name__}."
        )
    if value not in descriptor.severity_values:
        raise ValueError(
            f"Corruption '{descriptor.name}@{descriptor.version}' severity "
            f"must be one of {descriptor.severity_values}."
        )
    return value


def _finalize_corruption(
    corrupted: np.ndarray,
    descriptor: CorruptionDescriptor,
) -> np.ndarray:
    if descriptor.rounding_policy == "clip_then_truncate_toward_zero":
        clipped = np.clip(np.asarray(corrupted, dtype=np.float32), 0.0, 255.0)
        return np.ascontiguousarray(clipped.astype(np.uint8))
    if descriptor.rounding_policy == "clip_then_round_half_to_even":
        clipped = np.clip(np.asarray(corrupted, dtype=np.float32), 0.0, 255.0)
        return np.ascontiguousarray(np.rint(clipped).astype(np.uint8))
    if descriptor.rounding_policy == "codec_native_uint8_decode":
        arr = np.asarray(corrupted)
        if arr.dtype != np.uint8:
            raise TypeError("Codec-native corruption output must have dtype uint8.")
        return np.ascontiguousarray(arr)
    raise ValueError(
        f"Unsupported rounding policy '{descriptor.rounding_policy}' for "
        f"'{descriptor.name}@{descriptor.version}'."
    )


def _get_severity_index(severity: int) -> int:
    """Validate legacy Mini-C severity 1-5 and return a zero-based index."""
    return _validate_severity(severity) - 1


def _validate_severity(severity: Any) -> int:
    if isinstance(severity, (bool, np.bool_)):
        raise TypeError("Mini-C corruption severity must be an integer, not bool.")
    if isinstance(severity, np.ndarray):
        if severity.ndim != 0:
            raise ValueError("Mini-C corruption severity must be a scalar.")
        if severity.dtype == np.bool_ or not np.issubdtype(severity.dtype, np.integer):
            raise TypeError("Mini-C corruption severity must be an integer.")
        value = int(severity.item())
    elif isinstance(severity, (int, np.integer)):
        value = int(severity)
    else:
        raise TypeError(
            f"Mini-C corruption severity must be an integer; got {type(severity).__name__}."
        )
    if value < 1 or value > 5:
        raise ValueError("Mini-C corruption severity must be in the range 1..5.")
    return value


def corruption_view_descriptor(
    descriptor: CorruptionDescriptor,
    *,
    severity: int,
    domain: str = "image",
) -> dict[str, Any]:
    """Build the static view descriptor dict recorded on ``PipelinePlan`` and sidecars."""
    return {
        "corruption": descriptor.name,
        "corruption_version": descriptor.version,
        "corruption_identity": descriptor.identity,
        "corruption_identity_hash": stable_int64_hash(descriptor.identity),
        "severity": int(severity),
        "corruption_domain": domain,
    }


@dataclass(frozen=True)
class VisionCorruptionTransform:
    """Picklable per-sample ``HostTransform`` applying one registered vision corruption."""

    name: str
    version: str
    severity: int
    image_key: str = "image"
    domain: str = "image"

    def __post_init__(self) -> None:
        if not isinstance(self.image_key, str) or not self.image_key:
            raise ValueError("image_key must be a non-empty string.")
        if not isinstance(self.domain, str) or not self.domain:
            raise ValueError("domain must be a non-empty string.")
        descriptor = get_corruption_descriptor(self.name, self.version)
        validated = _validate_descriptor_severity(self.severity, descriptor)
        object.__setattr__(self, "severity", validated)

    @property
    def descriptor(self) -> CorruptionDescriptor:
        return get_corruption_descriptor(self.name, self.version)

    @property
    def is_stochastic(self) -> bool:
        return self.descriptor.uses_randomness

    def to_dict(self) -> dict[str, Any]:
        descriptor = self.descriptor
        return {
            "name": descriptor.name,
            "version": descriptor.version,
            "identity": descriptor.identity,
            "severity": int(self.severity),
            "image_key": self.image_key,
            "domain": self.domain,
        }

    def view_descriptor(self) -> dict[str, Any]:
        return corruption_view_descriptor(
            self.descriptor,
            severity=self.severity,
            domain=self.domain,
        )

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        descriptor = self.descriptor
        if descriptor.uses_randomness:
            if rng is None:
                raise ValueError(
                    f"VisionCorruptionTransform('{self.name}@{self.version}') "
                    "is stochastic and requires a record-addressed PCG64 rng."
                )
            raw = rng.integers(0, 2**31 - 1, size=2, dtype=np.int64)
            identity_salt = stable_int64_hash(descriptor.identity) % (2**31 - 1)
            base_entropy = [int(raw[0]), int(raw[1]), identity_salt]
        else:
            base_entropy = [0, 0]

        image = np.asarray(sample[self.image_key])
        if image.ndim == 4:
            views = [
                apply_corruption(
                    image[view_idx],
                    name=self.name,
                    version=self.version,
                    severity=self.severity,
                    seed=np.random.SeedSequence([*base_entropy, view_idx]),
                )
                for view_idx in range(image.shape[0])
            ]
            corrupted: np.ndarray = np.stack(views, axis=0)
        else:
            corrupted = apply_corruption(
                image,
                name=self.name,
                version=self.version,
                severity=self.severity,
                seed=np.random.SeedSequence(base_entropy),
            )
        return sample | {self.image_key: corrupted}


__all__ = [
    "AUXILIARY_INPUTS",
    "CorruptionDescriptor",
    "CorruptionFn",
    "EPISODE_SEED_SALT",
    "INTERPOLATION_RULES",
    "PlainValue",
    "RegisteredVisionCorruption",
    "SPATIAL_SCALE_POLICIES",
    "SeedKey",
    "SeedLike",
    "SeverityParameters",
    "VisionCorruptionTransform",
    "apply_corruption",
    "apply_minic_corruption",
    "corruption_view_descriptor",
    "draw_seed",
    "get_corruption_descriptor",
    "list_corruption_descriptors",
    "list_corruption_versions",
    "list_corruptions",
    "register_corruption",
    "render_unit_image",
    "rng_from_seed",
    "select_mode",
    "severity_row_parameters",
    "severity_table",
    "stable_int64_hash",
    "unit_image",
]
