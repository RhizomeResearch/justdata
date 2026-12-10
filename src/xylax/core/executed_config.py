from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, get_args

from xylax.core.protocols import MixingScope


def _json_value(value: Any, *, path: str = "config") -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {
            field.name: getattr(value, field.name)
            for field in dataclasses.fields(value)
        }

    if isinstance(value, Mapping):
        result = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} contains a non-string key: {key!r}")
            result[key] = _json_value(child, path=f"{path}.{key}")
        return result

    if isinstance(value, (tuple, list)):
        return [
            _json_value(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        ]

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return value

    raise TypeError(
        f"{path} contains unsupported value {value!r} of type {type(value).__name__}"
    )


def canonical_config_json(config: object) -> str:
    """Encode a JSON-compatible value using the versioned canonical JSON form."""
    plain = _json_value(config)
    return json.dumps(
        plain,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_config_sha256(config: object) -> str:
    """Return the lowercase SHA-256 hex digest of ``canonical_config_json(config)``."""
    return hashlib.sha256(canonical_config_json(config).encode("utf-8")).hexdigest()


def normalize_backend_versions(
    backend_versions: Mapping[str, str],
    *,
    label: str = "backend_versions",
) -> dict[str, str]:
    if not isinstance(backend_versions, Mapping):
        raise TypeError(f"{label} must be a mapping of string names to versions.")
    normalized: dict[str, str] = {}
    for key, val in sorted(backend_versions.items()):
        if not isinstance(key, str) or not key:
            raise ValueError(f"{label} key must be a non-empty string; got {key!r}.")
        if not isinstance(val, str) or not val:
            raise ValueError(
                f"{label}[{key!r}] must be a non-empty string; got {val!r}."
            )
        normalized[key] = val
    return normalized


def build_executed_config_v2(
    *,
    spec: Any,
    source: Mapping[str, Any],
    loader_options: Any,
    topology: Any,
    backend_versions: Mapping[str, str],
    pre_filter: Mapping[str, Any] | None = None,
    pre_filter_digest: str | None = None,
    mixing_scope: str | None = None,
    cache: Mapping[str, Any] | None = None,
    sidecar: Mapping[str, Any] | None = None,
    replay: Mapping[str, Any] | None = None,
    host_schema: Any = None,
    device_schema: Any = None,
    resolved_artifacts: Mapping[str, Any] | None = None,
) -> ExecutedConfig:
    """Construct a canonical ``schema_version=2`` ``ExecutedConfig`` snapshot."""
    if not isinstance(source, Mapping):
        raise TypeError("source descriptor must be a mapping.")
    if resolved_artifacts is not None and not isinstance(resolved_artifacts, Mapping):
        raise TypeError(
            "resolved_artifacts must be a mapping or None; "
            f"got {type(resolved_artifacts).__name__}."
        )
    if pre_filter is not None and not isinstance(pre_filter, Mapping):
        if hasattr(pre_filter, "to_dict") and callable(pre_filter.to_dict):
            pre_filter = pre_filter.to_dict()
        else:
            raise TypeError("pre_filter must be a mapping, MetadataFilter, or None.")
    if pre_filter_digest is not None and (
        not isinstance(pre_filter_digest, str) or not pre_filter_digest
    ):
        raise ValueError("pre_filter_digest must be a non-empty string or None.")

    spec_dict = spec.to_dict() if hasattr(spec, "to_dict") else spec
    preset_hash_val = (
        spec.preset_hash()
        if hasattr(spec, "preset_hash") and callable(spec.preset_hash)
        else None
    )

    loader_dict = (
        loader_options.to_dict()
        if hasattr(loader_options, "to_dict")
        else dict(loader_options)
    )
    if hasattr(loader_options, "effective_drop_remainder"):
        loader_dict = {
            **loader_dict,
            "effective_drop_remainder": loader_options.effective_drop_remainder,
        }

    topology_dict = (
        topology.to_dict() if hasattr(topology, "to_dict") else dict(topology)
    )
    if hasattr(topology, "effective_data_shards"):
        topology_dict = {
            **topology_dict,
            "effective_data_shards": topology.effective_data_shards,
            "effective_dp_process_index": topology.effective_dp_process_index,
            "effective_dp_process_count": topology.effective_dp_process_count,
        }

    resolved_mixing_scope = (
        mixing_scope if mixing_scope is not None else loader_dict.get("mixing_scope")
    )
    if resolved_mixing_scope not in get_args(MixingScope):
        raise ValueError(
            "mixing_scope must be 'per_device' or 'global'; "
            f"got {resolved_mixing_scope!r}."
        )

    pipeline_payload: dict[str, Any] = {
        "spec_type": f"{type(spec).__module__}.{type(spec).__qualname__}",
        "preset_hash": preset_hash_val,
        "spec": spec_dict,
    }
    if resolved_artifacts:
        pipeline_payload["resolved_artifacts"] = dict(resolved_artifacts)

    payload: dict[str, Any] = {
        "schema_version": 2,
        "pipeline": pipeline_payload,
        "source": dict(source),
        "pre_filter": (
            None
            if pre_filter is None and pre_filter_digest is None
            else {
                "filter": None if pre_filter is None else dict(pre_filter),
                "digest": pre_filter_digest,
            }
        ),
        "loader_options": loader_dict,
        "topology": topology_dict,
        "mixing_scope": resolved_mixing_scope,
        "backend_versions": normalize_backend_versions(backend_versions),
    }
    if cache is not None:
        payload["cache"] = dict(cache)
    if sidecar is not None:
        payload["sidecar"] = dict(sidecar)
    if replay is not None:
        payload["replay"] = dict(replay)
    if host_schema is not None:
        payload["host_schema"] = (
            host_schema.to_dict() if hasattr(host_schema, "to_dict") else host_schema
        )
    if device_schema is not None:
        payload["device_schema"] = (
            device_schema.to_dict()
            if hasattr(device_schema, "to_dict")
            else device_schema
        )
    return ExecutedConfig.from_dict(payload)


@dataclass(frozen=True)
class ExecutedConfig:
    """Immutable canonical snapshot of one configured Xylax execution."""

    _canonical_json: str

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> ExecutedConfig:
        if not isinstance(config, Mapping):
            raise TypeError("ExecutedConfig requires a mapping")
        return cls(canonical_config_json(config))

    @classmethod
    def from_v2(
        cls,
        *,
        spec: Any,
        source: Mapping[str, Any],
        loader_options: Any,
        topology: Any,
        backend_versions: Mapping[str, str],
        pre_filter: Mapping[str, Any] | None = None,
        pre_filter_digest: str | None = None,
        mixing_scope: str | None = None,
        cache: Mapping[str, Any] | None = None,
        sidecar: Mapping[str, Any] | None = None,
        replay: Mapping[str, Any] | None = None,
        host_schema: Any = None,
        device_schema: Any = None,
        resolved_artifacts: Mapping[str, Any] | None = None,
    ) -> ExecutedConfig:
        return build_executed_config_v2(
            spec=spec,
            source=source,
            loader_options=loader_options,
            topology=topology,
            backend_versions=backend_versions,
            pre_filter=pre_filter,
            pre_filter_digest=pre_filter_digest,
            mixing_scope=mixing_scope,
            cache=cache,
            sidecar=sidecar,
            replay=replay,
            host_schema=host_schema,
            device_schema=device_schema,
            resolved_artifacts=resolved_artifacts,
        )

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._canonical_json)

    def to_json(self) -> str:
        return self._canonical_json

    def to_bytes(self) -> bytes:
        return self._canonical_json.encode("utf-8")

    def sha256(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()


__all__ = [
    "ExecutedConfig",
    "build_executed_config_v2",
    "canonical_config_json",
    "canonical_config_sha256",
    "normalize_backend_versions",
]
