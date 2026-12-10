"""Modality-neutral core protocols and batch schema contracts (JAX- and grain-free)."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol, get_args, runtime_checkable

import numpy as np

# Runtime value sets shared by core, xylax.jax, and both modalities.
MixingScope = Literal["per_device", "global"]
LabelMixMode = Literal["single_label", "multi_label", "event_frames"]
MultiLabelEncoding = Literal["indices", "multi_hot"]
ResolvedCutpoint = Literal["host_preprocessed", "host_ready", "device_frontend"]
PipelineMode = Literal["train", "eval"]
OpScope = Literal["per_sample", "per_batch"]
# Ordered by dominance: a composed source takes the latest mode among its children.
ProvenanceMode = Literal["verified", "user_fingerprint", "unverified"]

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

    def source_digest(self) -> str | None: ...

    def get_record_metadata(self, index: int) -> Mapping[str, Any]: ...


@runtime_checkable
class ColumnarMetadataSource(Protocol):
    """Optional ``RecordSource`` extension streaming metadata columns as Arrow batches.

    ``metadata_column_paths()`` maps batch column names to logical metadata paths (the
    nesting ``get_record_metadata`` returns), or ``None`` when a wrapper cannot stream
    its child. ``iter_metadata_batches(columns)`` yields ``pyarrow.RecordBatch`` slices in
    record order whose fields are ``columns`` in order, without reading payloads.
    """

    def metadata_column_paths(self) -> Mapping[str, tuple[str, ...]] | None: ...

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[Any]: ...


@dataclass(frozen=True)
class SourceProvenance:
    """How a source's digest was established; ``digest`` is ``None`` iff unverified."""

    mode: ProvenanceMode
    digest: str | None

    def __post_init__(self) -> None:
        if self.mode not in get_args(ProvenanceMode):
            raise ValueError(
                f"SourceProvenance.mode must be one of {get_args(ProvenanceMode)}; "
                f"got {self.mode!r}."
            )
        if self.mode == "unverified":
            if self.digest is not None:
                raise ValueError("Unverified SourceProvenance must have digest=None.")
        elif not isinstance(self.digest, str) or not self.digest:
            raise ValueError(
                f"SourceProvenance(mode={self.mode!r}) requires a non-empty digest string."
            )


def dominant_provenance_mode(modes: Iterable[ProvenanceMode]) -> ProvenanceMode:
    """Return the dominating mode (``unverified`` > ``user_fingerprint`` > ``verified``)."""
    order = get_args(ProvenanceMode)
    return max(modes, key=order.index, default=order[0])


# Source graph nodes already evaluated inside ``memoize_source_provenance()``, keyed by
# id(); each entry keeps the node alive so its id cannot be reused within the scope.
_PROVENANCE_MEMO: ContextVar[
    dict[int, tuple[RecordSource, SourceProvenance]] | None
] = ContextVar("xylax_provenance_memo", default=None)


@contextmanager
def memoize_source_provenance() -> Generator[None]:
    """Evaluate each source's provenance at most once within the ``with`` block.

    Combinator digests hash their children's digests, and descriptor trees report each
    node's mode, so one ``load()`` would otherwise recompute leaf digests per tree level
    (an ``O(N)`` stat walk for ``stat_assets=True`` leaves). Nested scopes reuse the
    outer memo.
    """
    if _PROVENANCE_MEMO.get() is not None:
        yield
        return
    token = _PROVENANCE_MEMO.set({})
    try:
        yield
    finally:
        _PROVENANCE_MEMO.reset(token)


def get_source_provenance(source: RecordSource) -> SourceProvenance:
    """Return ``source.provenance()`` or derive provenance from ``source_digest()``."""
    memo = _PROVENANCE_MEMO.get()
    if memo is not None:
        hit = memo.get(id(source))
        if hit is not None and hit[0] is source:
            return hit[1]
    provenance = _evaluate_source_provenance(source)
    if memo is not None:
        memo[id(source)] = (source, provenance)
    return provenance


def _evaluate_source_provenance(source: RecordSource) -> SourceProvenance:
    provenance_fn = getattr(source, "provenance", None)
    if callable(provenance_fn):
        provenance = provenance_fn()
        if not isinstance(provenance, SourceProvenance):
            raise TypeError(
                f"{type(source).__name__}.provenance() must return SourceProvenance; "
                f"got {type(provenance).__name__}."
            )
        return provenance
    digest = source.source_digest()
    if digest is None:
        return SourceProvenance("unverified", None)
    if not isinstance(digest, str) or not digest:
        raise ValueError(
            f"{type(source).__name__}.source_digest() must return a non-empty string "
            f"or None; got {digest!r}."
        )
    return SourceProvenance("verified", digest)


def _child_sources(source: RecordSource) -> tuple[RecordSource, ...]:
    child_fn = getattr(source, "child_sources", None)
    if callable(child_fn):
        return tuple(child_fn())
    # Wrappers predating child_sources() expose children as `.sources` or `._source`.
    children = getattr(source, "sources", None)
    if isinstance(children, (tuple, list)) and all(
        isinstance(child, RecordSource) for child in children
    ):
        return tuple(children)
    inner = getattr(source, "_source", None)
    if isinstance(inner, RecordSource):
        return (inner,)
    return ()


def walk_record_sources(source: RecordSource) -> Iterator[RecordSource]:
    """Yield ``source`` and every reachable child once, in pre-order."""
    seen: set[int] = set()
    stack: list[RecordSource] = [source]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(reversed(_child_sources(node)))


def release_source_handles(source: RecordSource) -> None:
    """Close lazily reopened OS handles across ``source``'s graph without closing it."""
    for node in walk_record_sources(source):
        release_fn = getattr(node, "release_handles", None)
        if callable(release_fn):
            release_fn()


def describe_source_tree(source: RecordSource) -> dict[str, Any]:
    """Return ``describe_source()`` (or a default descriptor) with nested ``children``."""
    describe_fn = getattr(source, "describe_source", None)
    if callable(describe_fn):
        node = dict(describe_fn())
    else:
        node = {
            "kind": type(source).__name__,
            "num_examples": len(source),
            "provenance": get_source_provenance(source).mode,
        }
    children = _child_sources(source)
    if children:
        node["children"] = [describe_source_tree(child) for child in children]
    return node


def iter_descriptor_nodes(node: Any) -> Iterator[Mapping[str, Any]]:
    """Yield a ``describe_source_tree`` node and its nested ``children`` in pre-order.

    Tolerates malformed nodes, since recorded descriptors may come from a saved config.
    """
    if not isinstance(node, Mapping):
        return
    yield node
    children = node.get("children", ())
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from iter_descriptor_nodes(child)


def descriptor_splits(node: Any) -> tuple[str, ...]:
    """Return the distinct non-empty ``split`` values of a descriptor tree, in order."""
    return tuple(
        dict.fromkeys(
            split
            for child in iter_descriptor_nodes(node)
            if isinstance(split := child.get("split"), str) and split
        )
    )


def get_record_keys(source: RecordSource) -> frozenset[str] | None:
    """Return the static top-level keys ``source[idx]`` emits, or ``None`` if unknown."""
    keys_fn = getattr(source, "record_keys", None)
    if not callable(keys_fn):
        return None
    keys = keys_fn()
    if keys is None:
        return None
    if not isinstance(keys, frozenset) or not all(isinstance(k, str) for k in keys):
        raise TypeError(
            f"{type(source).__name__}.record_keys() must return frozenset[str] or None."
        )
    return keys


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
    """JAX-free protocol satisfied by ``xylax.jax.stages.DeviceStage``."""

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
    "MultiLabelEncoding",
    "OpScope",
    "PipelineMode",
    "ProvenanceMode",
    "ResolvedCutpoint",
    "ArraySpec",
    "BatchSchema",
    "CANONICAL_ARRAY_DTYPES",
    "ColumnarMetadataSource",
    "DeviceOp",
    "DeviceTransform",
    "HostTransform",
    "RecordSource",
    "SourceProvenance",
    "describe_source_tree",
    "descriptor_splits",
    "dominant_provenance_mode",
    "get_record_keys",
    "get_source_provenance",
    "iter_descriptor_nodes",
    "memoize_source_provenance",
    "release_source_handles",
    "walk_record_sources",
]
