"""Modality-neutral core protocols and batch schema contracts (JAX- and grain-free)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol, get_args, runtime_checkable

import numpy as np

# Runtime value sets shared by core, justdata.jax, and both modalities.
MixingScope = Literal["per_device", "global"]
LabelMixMode = Literal["single_label", "multi_label", "event_frames"]
ResolvedCutpoint = Literal["host_preprocessed", "host_ready", "device_frontend"]
PipelineMode = Literal["train", "eval"]
OpScope = Literal["per_sample", "per_batch"]

# Kept in alias order: cutpoint="auto" falls back to the first supported cutpoint.
HOST_CUTPOINTS: tuple[ResolvedCutpoint, ...] = tuple(
    c for c in get_args(ResolvedCutpoint) if c != "device_frontend"
)

CANONICAL_ARRAY_DTYPES: frozenset[str] = frozenset(
    {
        "bool",
        "uint8",
        "uint16",
        "int16",
        "int32",
        "int64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
        # Device-only: host NumPy paths need ml_dtypes for it and Arrow storage rejects it.
        "bfloat16",
    }
)
ALLOWED_ARRAY_DTYPES: frozenset[str] = CANONICAL_ARRAY_DTYPES | {"string"}


@runtime_checkable
class RecordSource(Protocol):
    """Random-access indexed record source with deterministic provenance."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> dict[str, Any]: ...

    def source_digest(self) -> str: ...

    def get_record_metadata(self, index: int) -> Mapping[str, Any]: ...


@runtime_checkable
class HostTransform(Protocol):
    """Picklable per-sample host transform executed inside Grain workers."""

    @property
    def is_stochastic(self) -> bool: ...

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None,
    ) -> dict[str, Any]: ...


@runtime_checkable
class DeviceOp(Protocol):
    """Pure batch-level device operation declaring scope, stochasticity, and cutpoint."""

    @property
    def scope(self) -> OpScope: ...

    @property
    def is_stochastic(self) -> bool: ...

    @property
    def cutpoint(self) -> str | None: ...

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]: ...


@runtime_checkable
class DeviceTransform(Protocol):
    """JAX-free protocol satisfied by ``justdata.jax.stages.DeviceStage``."""

    @property
    def is_stochastic(self) -> bool: ...

    def __call__(
        self,
        batch: dict[str, Any],
        key: Any = None,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ArraySpec:
    """Static shape and canonical dtype contract for one batch or record leaf."""

    shape: tuple[int | None, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.shape, tuple):
            raise TypeError(
                f"ArraySpec.shape must be a tuple of int | None; got {type(self.shape).__name__}."
            )
        for dim in self.shape:
            if dim is not None and (
                isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
            ):
                raise ValueError(
                    f"ArraySpec.shape dimensions must be non-negative ints or None; got {dim!r}."
                )
        if not isinstance(self.dtype, str) or self.dtype not in ALLOWED_ARRAY_DTYPES:
            raise ValueError(
                f"Unsupported ArraySpec dtype: {self.dtype!r}. "
                f"Expected one of {sorted(ALLOWED_ARRAY_DTYPES)}."
            )
        if self.dtype == "string" and self.shape != ():
            raise ValueError(
                "ArraySpec with dtype='string' is restricted to scalar shape=() metadata leaves."
            )

    def to_dict(self) -> dict[str, Any]:
        return {"shape": list(self.shape), "dtype": self.dtype}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | ArraySpec) -> ArraySpec:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError("ArraySpec.from_dict requires a mapping or ArraySpec.")
        if set(data.keys()) != {"shape", "dtype"}:
            raise ValueError(
                "ArraySpec mapping must contain exactly 'shape' and 'dtype'."
            )
        raw_shape = data["shape"]
        if not isinstance(raw_shape, (list, tuple)):
            raise TypeError("ArraySpec.shape must be a tuple or list.")
        return cls(shape=tuple(raw_shape), dtype=data["dtype"])


def _is_array_spec_mapping(value: Mapping[str, Any]) -> bool:
    return (
        set(value.keys()) == {"shape", "dtype"}
        and isinstance(value["dtype"], str)
        and isinstance(value["shape"], (list, tuple))
    )


def _sorted_field_keys(fields: Mapping[Any, Any]) -> list[str]:
    # Validate before sorting: mixed key types would otherwise raise TypeError from sorted().
    keys = list(fields)
    for key in keys:
        if not isinstance(key, str) or not key:
            raise ValueError("BatchSchema field keys must be non-empty strings.")
    return sorted(keys)


@dataclass(frozen=True)
class BatchSchema:
    """Immutable nested mapping of field names to ``ArraySpec`` or nested ``BatchSchema``."""

    fields: Mapping[str, ArraySpec | BatchSchema]

    def __post_init__(self) -> None:
        if not isinstance(self.fields, Mapping):
            raise TypeError("BatchSchema.fields must be a mapping.")
        normalized: dict[str, ArraySpec | BatchSchema] = {}
        for key in _sorted_field_keys(self.fields):
            value = self.fields[key]
            if isinstance(value, BatchSchema):
                if not value.fields:
                    raise ValueError(
                        f"Nested BatchSchema at key {key!r} must not be empty."
                    )
                normalized[key] = value
            elif isinstance(value, ArraySpec):
                normalized[key] = value
            else:
                raise TypeError(
                    f"BatchSchema field {key!r} must be an ArraySpec or BatchSchema; "
                    f"got {type(value).__name__}."
                )
        object.__setattr__(self, "fields", MappingProxyType(normalized))

    def __getstate__(self) -> tuple[dict[str, ArraySpec | BatchSchema]]:
        # Wrap in a non-empty tuple so pickle invokes __setstate__ even for empty schemas.
        return (dict(self.fields),)

    def __setstate__(self, state: tuple[dict[str, ArraySpec | BatchSchema]]) -> None:
        (raw_fields,) = state
        object.__setattr__(self, "fields", MappingProxyType(raw_fields))

    def __getitem__(self, key: str) -> ArraySpec | BatchSchema:
        return self.fields[key]

    def __contains__(self, key: object) -> bool:
        return key in self.fields

    def __len__(self) -> int:
        return len(self.fields)

    def to_leaves(self) -> tuple[tuple[tuple[str, ...], ArraySpec], ...]:
        """Return ``((path, spec), ...)`` sorted deterministically by nested keys."""
        leaves: list[tuple[tuple[str, ...], ArraySpec]] = []

        def _visit(node: BatchSchema, prefix: tuple[str, ...]) -> None:
            for key in sorted(node.fields):
                child = node.fields[key]
                path = (*prefix, key)
                if isinstance(child, BatchSchema):
                    _visit(child, path)
                else:
                    leaves.append((path, child))

        _visit(self, ())
        return tuple(leaves)

    @classmethod
    def from_leaves(
        cls,
        leaves: Mapping[Sequence[str], ArraySpec]
        | Iterable[tuple[Sequence[str], ArraySpec]],
    ) -> BatchSchema:
        """Reconstruct a ``BatchSchema`` from ``(path, ArraySpec)`` leaf entries."""
        entries: list[tuple[Any, Any]] = (
            list(leaves.items()) if isinstance(leaves, Mapping) else list(leaves)
        )
        tree: dict[str, Any] = {}
        seen: set[tuple[str, ...]] = set()
        for raw_path, spec in entries:
            if (
                isinstance(raw_path, (str, bytes))
                or not isinstance(raw_path, Sequence)
                or not raw_path
            ):
                raise ValueError(
                    "Each BatchSchema leaf path must be a non-empty sequence of strings."
                )
            parts: list[str] = []
            for part in raw_path:
                if not isinstance(part, str) or not part:
                    raise ValueError(
                        "BatchSchema leaf path components must be non-empty strings."
                    )
                parts.append(part)
            path = tuple(parts)
            if not isinstance(spec, ArraySpec):
                raise TypeError(
                    f"BatchSchema leaf at {path!r} must be an ArraySpec; "
                    f"got {type(spec).__name__}."
                )
            if path in seen:
                raise ValueError(f"Duplicate BatchSchema leaf path: {path!r}.")
            seen.add(path)

            node = tree
            for part in path[:-1]:
                existing = node.get(part)
                if existing is None:
                    existing = {}
                    node[part] = existing
                elif not isinstance(existing, dict):
                    raise ValueError(
                        f"BatchSchema path collision at {part!r} for leaf {path!r}."
                    )
                node = existing
            leaf_key = path[-1]
            if leaf_key in node:
                raise ValueError(
                    f"BatchSchema path collision at {leaf_key!r} for leaf {path!r}."
                )
            node[leaf_key] = spec

        def _build(mapping: dict[str, Any]) -> BatchSchema:
            return cls(
                {
                    key: _build(val) if isinstance(val, dict) else val
                    for key, val in sorted(mapping.items())
                }
            )

        return _build(tree)

    def to_dict(self) -> dict[str, Any]:
        return {key: value.to_dict() for key, value in sorted(self.fields.items())}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | BatchSchema) -> BatchSchema:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError("BatchSchema.from_dict requires a mapping or BatchSchema.")
        parsed: dict[str, ArraySpec | BatchSchema] = {}
        for key in _sorted_field_keys(data):
            value = data[key]
            if isinstance(value, (ArraySpec, BatchSchema)):
                parsed[key] = value
            elif isinstance(value, Mapping):
                if _is_array_spec_mapping(value):
                    parsed[key] = ArraySpec.from_dict(value)
                else:
                    parsed[key] = cls.from_dict(value)
            else:
                raise TypeError(
                    f"BatchSchema field {key!r} must be an ArraySpec, BatchSchema, "
                    f"or mapping; got {type(value).__name__}."
                )
        return cls(parsed)


__all__ = [
    "ALLOWED_ARRAY_DTYPES",
    "HOST_CUTPOINTS",
    "LabelMixMode",
    "MixingScope",
    "OpScope",
    "PipelineMode",
    "ResolvedCutpoint",
    "ArraySpec",
    "BatchSchema",
    "CANONICAL_ARRAY_DTYPES",
    "DeviceOp",
    "DeviceTransform",
    "HostTransform",
    "RecordSource",
]
