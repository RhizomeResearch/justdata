"""Helpers shared by the dense target family modules (pure NumPy)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np

from xylax.core.protocols import ArraySpec, BatchSchema
from xylax.core.specs import _require_int, _SerializableConfig
from xylax.vision.host.geometry import FamilySchema

# Largest target count an ``int16`` index map can address.
_MAX_INT16_TARGETS = 32767


class _TargetFamilyConfig(_SerializableConfig):
    """Base of the frozen target family configs implementing ``TargetFamily``."""

    name: ClassVar[str]
    input_keys: ClassVar[tuple[str, ...]]
    required_input_keys: ClassVar[tuple[str, ...]]
    prepare_fields: ClassVar[tuple[str, ...]]

    @property
    def index_map(self) -> tuple[str, int] | None:
        return None


def _class_values(class_values: Sequence[int]) -> tuple[int, ...]:
    """Validate a non-empty tuple of unique int32 class IDs."""
    values = tuple(class_values)
    if not values or any(type(value) is not int for value in values):
        raise ValueError("class_values must contain integer class IDs")
    if len(set(values)) != len(values):
        raise ValueError("class_values must be unique")
    if any(not -(2**31) <= value < 2**31 for value in values):
        raise ValueError("class_values must fit int32")
    return values


def _require_target_capacity(name: str, value: object) -> int:
    """Validate a target count an ``int16`` index map can address."""
    return _require_int(name, value, minimum=1, maximum=_MAX_INT16_TARGETS)


def _packed_target_schema(capacity: int, height: int, width: int) -> FamilySchema:
    """Host leaves shared by packed semantic and panoptic targets, and device ``masks``."""
    host: dict[str, ArraySpec | BatchSchema] = {
        "class_ids": ArraySpec((None, capacity), "int32"),
        "class_indices": ArraySpec((None, capacity), "int32"),
        "target_index_map": ArraySpec((None, height, width), "int16"),
        "target_valid_mask": ArraySpec((None, capacity), "bool"),
        "num_targets": ArraySpec((None,), "int32"),
        "supervision_valid": ArraySpec((None,), "bool"),
    }
    return host, {"masks": ArraySpec((None, capacity, height, width), "bool")}


def _pad_rows(rows: np.ndarray, capacity: int) -> np.ndarray:
    """Zero-pad the leading axis of ``rows`` to ``capacity``."""
    pad_width = ((0, capacity - rows.shape[0]),) + ((0, 0),) * (rows.ndim - 1)
    return np.ascontiguousarray(np.pad(rows, pad_width))


def _nested_inputs(
    sample: Mapping[str, object], key: str, allowed: frozenset[str]
) -> Mapping[str, object]:
    """Return the mapping input ``sample[key]``, rejecting fields outside ``allowed``."""
    value = sample[key]
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping; got {type(value).__name__}")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"{key} has unsupported fields {sorted(unknown)}")
    return value


def _finite_float32(name: str, arr: np.ndarray) -> np.ndarray:
    """Return a numeric (non-boolean) all-finite array as contiguous ``float32``."""
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be numeric; got {arr.dtype}")
    values = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    return values


def _required_field(inputs: Mapping[str, object], key: str, field: str) -> np.ndarray:
    """Return the present field ``inputs[field]`` of mapping input ``key`` as an array."""
    value = inputs.get(field)
    if value is None:
        raise ValueError(f"{key}.{field} is required by the {key} target family")
    return np.asarray(value)
