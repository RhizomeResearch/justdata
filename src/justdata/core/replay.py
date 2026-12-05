"""Modality-neutral committed-batch replay state for v2.0 (JAX-free)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib.metadata import version as package_version
import json
import platform
from types import MappingProxyType
from typing import Any, get_args

import numpy as np

from justdata.core.executed_config import (
    canonical_config_json,
    canonical_config_sha256,
    normalize_backend_versions,
)
from justdata.core.protocols import MixingScope, RecordSource, walk_record_sources

REPLAY_SCHEMA_V2 = "justdata.replay.v2"
_LEGACY_REPLAY_SCHEMA_V1 = "justdata.replay.v1"
_HEX_DIGITS = frozenset("0123456789abcdef")

_STATE_FIELDS: frozenset[str] = frozenset(
    {
        "schema",
        "source_digest",
        "config_digest",
        "run_seed",
        "epoch",
        "view",
        "global_batch_size",
        "drop_remainder",
        "total_batches",
        "next_batch",
        "mixing_scope",
        "data_shards",
        "backend_versions",
    }
)


def _is_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_DIGITS for ch in value)
    )


class ReplayError(ValueError):
    """A replay request that cannot be qualified or resumed."""

    def __init__(self, status: str, reason: str, message: str) -> None:
        self.status = status
        self.reason = reason
        super().__init__(message)


def canonical_source_digest(
    source_digest: str,
    pre_filter_digest: str | None = None,
) -> str:
    """Return the canonical 64-char lowercase SHA-256 hex digest of source and filter."""
    if not isinstance(source_digest, str) or not source_digest:
        raise ValueError("source_digest must be a non-empty string.")
    if pre_filter_digest is not None and (
        not isinstance(pre_filter_digest, str) or not pre_filter_digest
    ):
        raise ValueError("pre_filter_digest must be a non-empty string or None.")
    return canonical_config_sha256(
        {"source": source_digest, "pre_filter": pre_filter_digest}
    )


def collect_backend_versions(
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Collect sorted runtime and modality backend version strings without importing JAX or Grain."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "justdata": package_version("justdata"),
        "grain": package_version("grain"),
        "jax": package_version("jax"),
        "pyarrow": package_version("pyarrow"),
    }
    if extra is not None:
        normalized_extra = normalize_backend_versions(
            extra, label="extra backend_versions"
        )
        for key, val in normalized_extra.items():
            if key in versions and versions[key] != val:
                raise ValueError(
                    f"extra backend_versions reports {key}={val!r}, which contradicts "
                    f"the core backend version {versions[key]!r}."
                )
            versions[key] = val
    return dict(sorted(versions.items()))


def collect_source_backend_versions(source: RecordSource) -> dict[str, str]:
    """Merge optional ``backend_versions()`` across ``source``'s graph.

    Raises ``ValueError`` when two sources report different versions for one key.
    """
    merged: dict[str, str] = {}
    for node in walk_record_sources(source):
        versions_fn = getattr(node, "backend_versions", None)
        if not callable(versions_fn):
            continue
        reported = normalize_backend_versions(
            versions_fn(), label=f"{type(node).__name__}.backend_versions()"
        )
        for key, val in reported.items():
            existing = merged.setdefault(key, val)
            if existing != val:
                raise ValueError(
                    f"Sources report conflicting backend version for {key!r}: "
                    f"{existing!r} vs {val!r}."
                )
    return dict(sorted(merged.items()))


@dataclass(frozen=True)
class ReplayState:
    """Committed batch cursor and compatibility contract for v2 deterministic replay."""

    schema: str
    source_digest: str
    config_digest: str
    run_seed: int
    epoch: int
    view: int
    global_batch_size: int
    drop_remainder: bool
    total_batches: int
    next_batch: int
    mixing_scope: MixingScope
    data_shards: int
    backend_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.schema == _LEGACY_REPLAY_SCHEMA_V1:
            raise ReplayError(
                "incompatible_replay",
                "unsupported_v1_format",
                "v1 replay state is not supported in v2.0.",
            )
        if self.schema != REPLAY_SCHEMA_V2:
            raise ReplayError("incompatible_replay", "schema", "Unknown replay schema.")
        for name in ("source_digest", "config_digest"):
            if not _is_sha256_hex(getattr(self, name)):
                raise ReplayError(
                    "incompatible_replay", "state_format", f"Invalid {name}."
                )
        for name in ("run_seed", "epoch", "view", "total_batches", "next_batch"):
            if not _is_nonnegative_int(getattr(self, name)):
                raise ReplayError(
                    "invalid_replay_cursor", "state_format", f"Invalid {name}."
                )
        if (
            not _is_positive_int(self.global_batch_size)
            or not isinstance(self.drop_remainder, bool)
            or self.next_batch > self.total_batches
        ):
            raise ReplayError(
                "invalid_replay_cursor", "state_format", "Invalid batch position."
            )
        if self.mixing_scope not in get_args(MixingScope):
            raise ReplayError(
                "incompatible_replay", "state_format", "Invalid mixing_scope."
            )
        if not _is_positive_int(self.data_shards):
            raise ReplayError(
                "incompatible_replay", "state_format", "Invalid data_shards."
            )
        try:
            coerced = normalize_backend_versions(self.backend_versions)
        except (TypeError, ValueError) as exc:
            raise ReplayError(
                "incompatible_replay", "state_format", "Invalid backend_versions."
            ) from exc
        if not coerced:
            raise ReplayError(
                "incompatible_replay", "state_format", "Invalid backend_versions."
            )
        object.__setattr__(self, "backend_versions", MappingProxyType(coerced))

    def __getstate__(self) -> dict[str, Any]:
        return self.to_dict()

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name in _STATE_FIELDS:
            val = state[name]
            if name == "backend_versions":
                val = MappingProxyType(dict(sorted(val.items())))
            object.__setattr__(self, name, val)

    def with_next_batch(self, index: int) -> ReplayState:
        """Return state to persist after all preceding batches are committed."""
        if (
            not _is_nonnegative_int(index)
            or index < self.next_batch
            or index > self.total_batches
        ):
            raise ReplayError(
                "invalid_replay_cursor",
                "batch_position",
                "Committed batch position must advance within this epoch.",
            )
        return replace(self, next_batch=index)

    def validate_compatible(self, expected: ReplayState) -> None:
        """Require exact equality with ``expected`` on every field except ``next_batch``."""
        if not isinstance(expected, ReplayState):
            raise TypeError("expected must be a ReplayState.")
        mismatches = [
            name
            for name in _STATE_FIELDS - {"next_batch"}
            if getattr(self, name) != getattr(expected, name)
        ]
        if mismatches:
            raise ReplayError(
                "incompatible_replay",
                "state_mismatch",
                "Replay state differs in: " + ", ".join(sorted(mismatches)),
            )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name in sorted(_STATE_FIELDS):
            val = getattr(self, name)
            result[name] = dict(val) if name == "backend_versions" else val
        return result

    def to_json(self) -> str:
        return canonical_config_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ReplayState:
        if not isinstance(value, Mapping):
            raise ReplayError(
                "incompatible_replay", "state_format", "Invalid replay state fields."
            )
        if value.get("schema") == _LEGACY_REPLAY_SCHEMA_V1:
            raise ReplayError(
                "incompatible_replay",
                "unsupported_v1_format",
                "v1 replay state is not supported in v2.0.",
            )
        if set(value.keys()) != _STATE_FIELDS:
            raise ReplayError(
                "incompatible_replay", "state_format", "Invalid replay state fields."
            )
        return cls(**value)

    @classmethod
    def from_json(cls, value: str) -> ReplayState:
        try:
            loaded = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise ReplayError(
                "incompatible_replay", "state_format", "Invalid replay state JSON."
            ) from exc
        return cls.from_dict(loaded)


def count_real_examples(batch: Mapping[str, Any]) -> int:
    """Count non-padded examples in a batch using its boolean ``padding_mask``."""
    if "padding_mask" not in batch:
        raise KeyError("Batch is missing required 'padding_mask' field.")
    return int(np.asarray(batch["padding_mask"], dtype=np.bool_).sum())


__all__ = [
    "REPLAY_SCHEMA_V2",
    "ReplayError",
    "ReplayState",
    "canonical_source_digest",
    "collect_backend_versions",
    "collect_source_backend_versions",
    "count_real_examples",
]
