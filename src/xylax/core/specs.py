"""JAX-free declarative pipeline specs, topology, loader options, and plans."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import Field, dataclass, field, fields, is_dataclass, replace
import hashlib
import importlib
import inspect
import json
import math
import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Self, TypeVar, get_args

from xylax.core.executed_config import canonical_config_json
from xylax.core.metadata import MetadataMode
from xylax.core.protocols import (
    HOST_CUTPOINTS,
    ArraySpec,
    BatchSchema,
    DeviceTransform,
    HostTransform,
    MixingScope,
    PipelineMode,
)
from xylax.core.registry import PRESET_REGISTRY

_PRESET_HASH_PREFIX = "xylax.preset.v1:"


def get_config_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping or attribute-bearing config object."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def coordinate_schema_fields(
    *,
    include_repetition_index: bool = False,
) -> dict[str, ArraySpec]:
    """Return standard v2 batch coordinate schema leaves shared across modalities."""
    schema_fields: dict[str, ArraySpec] = {
        "padding_mask": ArraySpec((None,), "bool"),
        "global_record_index": ArraySpec((None,), "int64"),
        "epoch": ArraySpec((), "int32"),
        "view": ArraySpec((), "int32"),
        "batch_index": ArraySpec((), "int64"),
    }
    if include_repetition_index:
        schema_fields["repetition_index"] = ArraySpec((None,), "int32")
    return schema_fields


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def _require_int(
    name: str,
    value: Any,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if not _is_int(value):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {value!r}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}; got {value!r}.")
    return value


def _require_float(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if minimum is not None:
        if strict_min and fval <= minimum:
            raise ValueError(f"{name} must be > {minimum}; got {value!r}.")
        if not strict_min and fval < minimum:
            raise ValueError(f"{name} must be >= {minimum}; got {value!r}.")
    if maximum is not None:
        if strict_max and fval >= maximum:
            raise ValueError(f"{name} must be < {maximum}; got {value!r}.")
        if not strict_max and fval > maximum:
            raise ValueError(f"{name} must be <= {maximum}; got {value!r}.")
    return fval


def _require_literal(name: str, value: Any, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(repr(item) for item in sorted(allowed))
        raise ValueError(f"{name} must be one of {choices}; got {value!r}.")
    return value


def _validate_compile_args(
    mode: PipelineMode,
    start_cutpoint: str | None,
    mixing_scope: MixingScope,
    data_shards: int,
    *,
    supported_cutpoints: tuple[str, ...] = HOST_CUTPOINTS,
) -> None:
    if mode not in get_args(PipelineMode):
        raise ValueError(f"mode must be 'train' or 'eval'; got {mode!r}.")
    if start_cutpoint is not None and start_cutpoint not in supported_cutpoints:
        raise ValueError(
            f"Unsupported start_cutpoint {start_cutpoint!r}; "
            f"expected one of {supported_cutpoints}."
        )
    if mixing_scope not in get_args(MixingScope):
        raise ValueError(
            f"mixing_scope must be 'per_device' or 'global'; got {mixing_scope!r}."
        )
    _require_int("data_shards", data_shards, minimum=1)


def _serialize_config_value(value: Any) -> Any:
    if isinstance(value, _SerializableConfig):
        return value.to_dict()
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _serialize_config_value(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {key: _serialize_config_value(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(_serialize_config_value(child) for child in value)
    if isinstance(value, list):
        return [_serialize_config_value(child) for child in value]
    return value


class _SerializableConfig:
    """Base mixin for frozen, validated, canonically serializable dataclass configs."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    def __post_init__(self) -> None:
        self.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            field.name: _serialize_config_value(getattr(self, field.name))
            for field in fields(self)
        }

    def to_json(self) -> str:
        return canonical_config_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | _SerializableConfig) -> Self:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"{cls.__name__} requires a mapping or {cls.__name__}.")
        return cls(**data)

    @classmethod
    def from_json(cls, data: str) -> Self:
        loaded = json.loads(data)
        if not isinstance(loaded, Mapping):
            raise TypeError(f"{cls.__name__} JSON must decode to a mapping.")
        return cls.from_dict(loaded)

    def replace(self, **changes: Any) -> Self:
        return replace(self, **changes)

    def hash(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()[:16]

    def validate(self) -> Self:
        return self


_ConfigT = TypeVar("_ConfigT", bound=_SerializableConfig)


def _coerce_nested_config(
    name: str,
    cls: type[_ConfigT],
    value: Any,
    *,
    allow_none: bool = True,
) -> _ConfigT | None:
    if value is None:
        if allow_none:
            return None
        raise TypeError(f"{name} must be a {cls.__name__} or mapping, not None.")
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls.from_dict(value)
    raise TypeError(
        f"{name} must be a {cls.__name__} or mapping; got {type(value).__name__}."
    )


def _freeze_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(v) for v in value)
    return value


def _validate_and_freeze_json_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping; got {type(value).__name__}.")
    canonical_config_json(value)
    return _freeze_json_value(value)


def _thaw_frozen_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_frozen_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_thaw_frozen_value(v) for v in value)
    if isinstance(value, list):
        return [_thaw_frozen_value(v) for v in value]
    return value


_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


def _empty_mapping() -> Mapping[str, Any]:
    return _EMPTY_MAPPING


@dataclass(frozen=True)
class ResolvedArtifacts:
    """Main-process resolved external artifacts split into JSON provenance and runtime handles."""

    provenance: Mapping[str, Any] = field(default_factory=_empty_mapping)
    runtime: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "provenance",
            _validate_and_freeze_json_mapping(
                self.provenance, name="ResolvedArtifacts.provenance"
            ),
        )
        if not isinstance(self.runtime, Mapping):
            raise TypeError(
                "ResolvedArtifacts.runtime must be a mapping; "
                f"got {type(self.runtime).__name__}."
            )
        object.__setattr__(self, "runtime", MappingProxyType(dict(self.runtime)))


@dataclass(frozen=True)
class SelectInputKeys:
    """Deterministic HostTransform keeping only the top-level keys a plan consumes."""

    accepted_keys: tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.accepted_keys, (str, bytes)) or not isinstance(
            self.accepted_keys, Sequence
        ):
            raise TypeError("SelectInputKeys.accepted_keys must be a tuple of strings.")
        keys = tuple(self.accepted_keys)
        for key in keys:
            if not isinstance(key, str):
                raise TypeError(
                    f"SelectInputKeys.accepted_keys entries must be str; got {key!r}."
                )
        if not keys or any(not key for key in keys):
            raise ValueError("SelectInputKeys.accepted_keys must be non-empty strings.")
        if len(set(keys)) != len(keys):
            raise ValueError(
                "SelectInputKeys.accepted_keys must not contain duplicates."
            )
        if list(keys) != sorted(keys):
            raise ValueError("SelectInputKeys.accepted_keys must be sorted.")
        if "metadata" not in keys:
            raise ValueError("SelectInputKeys.accepted_keys must include 'metadata'.")
        object.__setattr__(self, "accepted_keys", keys)
        # Kept outside dataclass fields so plan descriptors never serialize a frozenset.
        object.__setattr__(self, "_accepted", frozenset(keys))

    @property
    def is_stochastic(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {"accepted_keys": list(self.accepted_keys)}

    def __call__(
        self,
        sample: dict[str, Any],
        rng: Any = None,
    ) -> dict[str, Any]:
        del rng
        accepted: frozenset[str] = self.__dict__["_accepted"]
        if sample.keys() <= accepted:
            return sample
        return {key: value for key, value in sample.items() if key in accepted}


@dataclass(frozen=True)
class HostStage:
    """Ordered deterministic preprocess and per-sample augment host transforms."""

    preprocess: tuple[HostTransform, ...] = ()
    augment: tuple[HostTransform, ...] = ()
    # Number of stochastic upstream ops already applied (e.g. a frozen
    # host_preprocessed cache), so tail ops keep their full-pipeline op_index.
    op_index_offset: int = 0
    # AND-of-ORs: every inner group needs at least one of its keys in a source record.
    required_input_keys: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.op_index_offset, bool)
            or not isinstance(self.op_index_offset, int)
            or self.op_index_offset < 0
        ):
            raise ValueError(
                f"HostStage.op_index_offset must be a non-negative int, got {self.op_index_offset!r}."
            )
        if isinstance(self.required_input_keys, (str, bytes)) or not isinstance(
            self.required_input_keys, Sequence
        ):
            raise TypeError(
                "HostStage.required_input_keys must be a tuple of key-name tuples."
            )
        groups: list[tuple[str, ...]] = []
        for group in self.required_input_keys:
            if isinstance(group, (str, bytes)) or not isinstance(group, Sequence):
                raise TypeError(
                    "HostStage.required_input_keys groups must be tuples of key names."
                )
            names = tuple(group)
            if not names or any(not isinstance(k, str) or not k for k in names):
                raise ValueError(
                    "HostStage.required_input_keys groups must hold non-empty key names."
                )
            groups.append(names)
        object.__setattr__(self, "required_input_keys", tuple(groups))
        for attr in ("preprocess", "augment"):
            raw = getattr(self, attr)
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
                raise TypeError(
                    f"HostStage.{attr} must be a sequence of HostTransform callables."
                )
            ops = tuple(raw)
            for idx, op in enumerate(ops):
                if not callable(op) or not isinstance(
                    getattr(op, "is_stochastic", None), bool
                ):
                    raise TypeError(
                        f"HostStage.{attr}[{idx}] must implement HostTransform "
                        "(callable with boolean is_stochastic)."
                    )
            object.__setattr__(self, attr, ops)

    @property
    def accepted_input_keys(self) -> frozenset[str] | None:
        """Top-level keys kept by a leading ``SelectInputKeys``, or ``None`` if open."""
        if self.preprocess and isinstance(self.preprocess[0], SelectInputKeys):
            return frozenset(self.preprocess[0].accepted_keys)
        return None

    @property
    def is_preprocess_stochastic(self) -> bool:
        return any(op.is_stochastic for op in self.preprocess)

    @property
    def is_augment_stochastic(self) -> bool:
        return any(op.is_stochastic for op in self.augment)

    @property
    def is_stochastic(self) -> bool:
        return self.is_preprocess_stochastic or self.is_augment_stochastic


@dataclass(frozen=True)
class PipelinePlan:
    """Compiled modality-neutral host/device execution plan and static schemas."""

    host: HostStage
    device: DeviceTransform
    host_schema: BatchSchema
    device_schema: BatchSchema
    num_repeats: int = 1
    supported_cutpoints: tuple[str, ...] = HOST_CUTPOINTS
    view_descriptors: tuple[Mapping[str, Any], ...] = ()
    layout: str | None = None
    resolved_artifacts: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        if not isinstance(self.host, HostStage):
            raise TypeError("PipelinePlan.host must be a HostStage.")
        if not callable(self.device) or not isinstance(
            getattr(self.device, "is_stochastic", None), bool
        ):
            raise TypeError(
                "PipelinePlan.device must implement DeviceTransform "
                "(callable with boolean is_stochastic)."
            )
        if not isinstance(self.host_schema, BatchSchema):
            raise TypeError("PipelinePlan.host_schema must be a BatchSchema.")
        if not isinstance(self.device_schema, BatchSchema):
            raise TypeError("PipelinePlan.device_schema must be a BatchSchema.")
        for path, spec in self.host_schema.to_leaves():
            if spec.dtype == "bfloat16":
                raise ValueError(
                    f"PipelinePlan.host_schema leaf {'/'.join(path)!r} has dtype "
                    "'bfloat16', which is allowed only in device_schema."
                )
        _require_int("num_repeats", self.num_repeats, minimum=1)

        if isinstance(self.supported_cutpoints, (str, bytes)) or not isinstance(
            self.supported_cutpoints, Sequence
        ):
            raise TypeError(
                "PipelinePlan.supported_cutpoints must be a sequence of strings."
            )
        cutpoints = tuple(self.supported_cutpoints)
        if any(not isinstance(cp, str) or not cp for cp in cutpoints) or len(
            set(cutpoints)
        ) != len(cutpoints):
            raise ValueError(
                "PipelinePlan.supported_cutpoints must contain unique non-empty strings."
            )
        object.__setattr__(self, "supported_cutpoints", cutpoints)

        if isinstance(self.view_descriptors, (str, bytes)) or not isinstance(
            self.view_descriptors, Sequence
        ):
            raise TypeError(
                "PipelinePlan.view_descriptors must be a sequence of mappings."
            )
        frozen_views: list[Mapping[str, Any]] = []
        for idx, descriptor in enumerate(self.view_descriptors):
            if not isinstance(descriptor, Mapping):
                raise TypeError(
                    f"PipelinePlan.view_descriptors[{idx}] must be a mapping."
                )
            frozen_views.append(MappingProxyType(dict(descriptor)))
        object.__setattr__(self, "view_descriptors", tuple(frozen_views))

        if self.layout is not None and (
            not isinstance(self.layout, str) or not self.layout
        ):
            raise ValueError("PipelinePlan.layout must be a non-empty string or None.")
        object.__setattr__(
            self,
            "resolved_artifacts",
            _validate_and_freeze_json_mapping(
                self.resolved_artifacts, name="PipelinePlan.resolved_artifacts"
            ),
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "device": self.device,
            "host_schema": self.host_schema,
            "device_schema": self.device_schema,
            "num_repeats": self.num_repeats,
            "supported_cutpoints": self.supported_cutpoints,
            "view_descriptors": tuple(dict(d) for d in self.view_descriptors),
            "layout": self.layout,
            "resolved_artifacts": _thaw_frozen_value(self.resolved_artifacts),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "host", state["host"])
        object.__setattr__(self, "device", state["device"])
        object.__setattr__(self, "host_schema", state["host_schema"])
        object.__setattr__(self, "device_schema", state["device_schema"])
        object.__setattr__(self, "num_repeats", state["num_repeats"])
        object.__setattr__(self, "supported_cutpoints", state["supported_cutpoints"])
        object.__setattr__(
            self,
            "view_descriptors",
            tuple(MappingProxyType(dict(d)) for d in state["view_descriptors"]),
        )
        object.__setattr__(self, "layout", state["layout"])
        object.__setattr__(
            self,
            "resolved_artifacts",
            _validate_and_freeze_json_mapping(
                state.get("resolved_artifacts", {}),
                name="PipelinePlan.resolved_artifacts",
            ),
        )


class PipelineSpec(_SerializableConfig, ABC):
    """Abstract base class for frozen, preset-registered modality pipeline specs."""

    @classmethod
    def from_preset(cls, name: str) -> Self:
        """Resolve a registered preset by exact name or alias and check its type."""
        preset = PRESET_REGISTRY.get(name)
        if not isinstance(preset, cls):
            raise TypeError(
                f"Preset {name!r} has type {type(preset).__name__}, "
                f"expected {cls.__name__}."
            )
        return preset

    def preset_hash(self) -> str:
        """Return the namespaced SHA-256 hex digest for this spec."""
        payload = _PRESET_HASH_PREFIX + canonical_config_json(self.to_dict())
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def backend_versions(self) -> dict[str, str]:
        """Return modality-specific backend library versions relevant to this spec."""
        return {}

    def resolve_artifacts(
        self,
        *,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> ResolvedArtifacts:
        """Resolve any external compile-time artifacts once in the main process."""
        del data_dir
        return ResolvedArtifacts()

    def compile_with_artifacts(
        self,
        mode: PipelineMode,
        *,
        artifacts: ResolvedArtifacts,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        """Compile this spec using pre-resolved main-process ``artifacts``."""
        del artifacts
        return self.compile(
            mode,
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )

    @abstractmethod
    def compile(
        self,
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        """Compile this declarative spec into a host/device ``PipelinePlan``."""


def resolve_pipeline_spec_class(qualified_type: str) -> type[PipelineSpec]:
    """Resolve a concrete ``PipelineSpec`` subclass by module-qualified name."""
    if not isinstance(qualified_type, str) or "." not in qualified_type:
        raise ValueError(
            f"base_spec_type must be a module-qualified PipelineSpec name; got {qualified_type!r}."
        )

    def _walk_subclasses(base: type[PipelineSpec]) -> dict[str, type[PipelineSpec]]:
        found: dict[str, type[PipelineSpec]] = {}
        for sub in base.__subclasses__():
            if not inspect.isabstract(sub):
                found[f"{sub.__module__}.{sub.__qualname__}"] = sub
            found.update(_walk_subclasses(sub))
        return found

    loaded = _walk_subclasses(PipelineSpec)
    if qualified_type in loaded:
        return loaded[qualified_type]

    if not qualified_type.startswith("xylax."):
        raise ValueError(
            f"Unknown or disallowed PipelineSpec class {qualified_type!r}."
        )

    module_name, attr_name = qualified_type.rsplit(".", 1)
    if "." in attr_name or not module_name or not attr_name:
        raise ValueError(f"Invalid PipelineSpec class name {qualified_type!r}.")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Could not import module {module_name!r} for base_spec_type {qualified_type!r}."
        ) from exc
    candidate = getattr(module, attr_name, None)
    if (
        not isinstance(candidate, type)
        or not issubclass(candidate, PipelineSpec)
        or candidate is PipelineSpec
        or inspect.isabstract(candidate)
    ):
        raise TypeError(
            f"base_spec_type {qualified_type!r} does not resolve to a PipelineSpec subclass."
        )
    return candidate


class _WrappedPipelineSpecMixin(PipelineSpec):
    """Zero-field base for wrapper ``PipelineSpec`` classes serializing ``base_spec``."""

    if TYPE_CHECKING:

        @property
        def base_spec(self) -> PipelineSpec: ...

    def to_dict(self) -> dict[str, Any]:
        base_cls = type(self.base_spec)
        data = super().to_dict()
        data["base_spec_type"] = f"{base_cls.__module__}.{base_cls.__qualname__}"
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | _SerializableConfig) -> Self:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"{cls.__name__} requires a mapping or {cls.__name__}.")
        payload = dict(data)
        base_type_name = payload.pop("base_spec_type", None)
        raw_base = payload.get("base_spec")
        if isinstance(raw_base, PipelineSpec):
            if base_type_name is not None:
                expected_cls = resolve_pipeline_spec_class(base_type_name)
                if not isinstance(raw_base, expected_cls):
                    raise TypeError(
                        f"base_spec has type {type(raw_base).__name__}, "
                        f"expected {expected_cls.__name__}."
                    )
        elif isinstance(raw_base, Mapping):
            if base_type_name is None:
                raise ValueError(
                    f"{cls.__name__}.from_dict requires 'base_spec_type' when "
                    "'base_spec' is serialized as a mapping."
                )
            spec_cls = resolve_pipeline_spec_class(base_type_name)
            payload["base_spec"] = spec_cls.from_dict(raw_base)
        else:
            raise TypeError(
                f"base_spec must be a PipelineSpec or mapping; got {type(raw_base).__name__}."
            )
        return cls(**payload)

    def backend_versions(self) -> dict[str, str]:
        return self.base_spec.backend_versions()

    def resolve_artifacts(
        self,
        *,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> ResolvedArtifacts:
        return self.base_spec.resolve_artifacts(data_dir=data_dir)


@dataclass(frozen=True)
class TopologySpec(_SerializableConfig):
    """JAX-free host, local-device, and data-parallel shard topology descriptor."""

    process_index: int = 0
    process_count: int = 1
    local_device_count: int = 1
    data_shards: int | None = None
    dp_process_index: int | None = None
    dp_process_count: int | None = None

    def validate(self) -> Self:
        _require_int("process_count", self.process_count, minimum=1)
        _require_int("local_device_count", self.local_device_count, minimum=1)
        _require_int("process_index", self.process_index, minimum=0)
        if self.process_index >= self.process_count:
            raise ValueError(
                f"process_index ({self.process_index}) must be < process_count ({self.process_count})."
            )
        if self.data_shards is not None:
            _require_int("data_shards", self.data_shards, minimum=1)
        if self.dp_process_index is not None:
            _require_int("dp_process_index", self.dp_process_index, minimum=0)
        if self.dp_process_count is not None:
            _require_int("dp_process_count", self.dp_process_count, minimum=1)

        eff_shards = self.effective_data_shards
        eff_dp_index = self.effective_dp_process_index
        eff_dp_count = self.effective_dp_process_count

        if not (0 <= eff_dp_index < eff_dp_count <= self.process_count):
            raise ValueError(
                "Topology requires 0 <= effective_dp_process_index < "
                "effective_dp_process_count <= process_count; "
                f"got index={eff_dp_index}, count={eff_dp_count}, "
                f"process_count={self.process_count}."
            )
        if eff_shards % eff_dp_count != 0:
            raise ValueError(
                f"effective_data_shards ({eff_shards}) must be divisible by "
                f"effective_dp_process_count ({eff_dp_count})."
            )
        return self

    @property
    def effective_data_shards(self) -> int:
        if self.data_shards is None:
            return self.process_count * self.local_device_count
        return self.data_shards

    @property
    def effective_dp_process_index(self) -> int:
        return (
            self.process_index
            if self.dp_process_index is None
            else self.dp_process_index
        )

    @property
    def effective_dp_process_count(self) -> int:
        return (
            self.process_count
            if self.dp_process_count is None
            else self.dp_process_count
        )

    @property
    def local_data_shards(self) -> int:
        return self.effective_data_shards // self.effective_dp_process_count

    def validate_global_batch_size(self, global_batch_size: int) -> None:
        _require_int("global_batch_size", global_batch_size, minimum=1)
        if global_batch_size % self.effective_data_shards != 0:
            raise ValueError(
                f"global_batch_size ({global_batch_size}) must be divisible by "
                f"effective_data_shards ({self.effective_data_shards})."
            )

    def host_batch_size(self, global_batch_size: int) -> int:
        self.validate_global_batch_size(global_batch_size)
        return global_batch_size // self.effective_dp_process_count

    def local_batch_size(self, global_batch_size: int) -> int:
        self.validate_global_batch_size(global_batch_size)
        return global_batch_size // self.effective_data_shards


@dataclass(frozen=True)
class LoaderOptions(_SerializableConfig):
    """Runtime execution options (single owner of batch size, mode, seed, and workers)."""

    global_batch_size: int
    mode: PipelineMode = "train"
    seed: int = 0
    view: int = 0
    num_workers: int = 4
    per_worker_buffer_size: int = 2
    intra_op_threads: int | None = None
    drop_remainder: bool | None = None
    mixing_scope: MixingScope = "per_device"
    metadata_mode: MetadataMode = "numeric_only"

    def validate(self) -> Self:
        _require_int("global_batch_size", self.global_batch_size, minimum=1)
        if self.mode not in get_args(PipelineMode):
            raise ValueError(f"mode must be 'train' or 'eval'; got {self.mode!r}.")
        _require_int("seed", self.seed, minimum=0)
        _require_int("view", self.view, minimum=0)
        _require_int("num_workers", self.num_workers, minimum=0)
        _require_int("per_worker_buffer_size", self.per_worker_buffer_size, minimum=1)
        if self.intra_op_threads is not None:
            _require_int("intra_op_threads", self.intra_op_threads, minimum=1)
        if self.drop_remainder is not None and not isinstance(
            self.drop_remainder, bool
        ):
            raise TypeError(
                f"drop_remainder must be bool or None; got {type(self.drop_remainder).__name__}."
            )
        if self.mixing_scope not in get_args(MixingScope):
            raise ValueError(
                f"mixing_scope must be 'per_device' or 'global'; got {self.mixing_scope!r}."
            )
        if self.metadata_mode not in get_args(MetadataMode):
            raise ValueError(
                "metadata_mode must be 'none', 'numeric_only', or 'full'; "
                f"got {self.metadata_mode!r}."
            )
        return self

    @property
    def effective_drop_remainder(self) -> bool:
        if self.drop_remainder is None:
            return self.mode == "train"
        return self.drop_remainder


__all__ = [
    "HostStage",
    "LoaderOptions",
    "PipelinePlan",
    "PipelineSpec",
    "ResolvedArtifacts",
    "SelectInputKeys",
    "TopologySpec",
    "_SerializableConfig",
    "_WrappedPipelineSpecMixin",
    "_coerce_nested_config",
    "_validate_compile_args",
    "coordinate_schema_fields",
    "get_config_field",
    "resolve_pipeline_spec_class",
]
