"""Duck-typed ``RecordSource`` wrapper for Python sequences, Grain, and PyTorch datasets."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from justdata.core.executed_config import canonical_config_sha256
from justdata.core.protocols import (
    RecordSource,
    SourceProvenance,
    get_record_keys,
    get_source_provenance,
)
from justdata.core.sources import normalize_record_index
from justdata.sources._types import (
    METADATA_KEY,
    require_str,
    validate_fingerprint,
)


def _qualname(obj: Any) -> str | None:
    if obj is None:
        return None
    name = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    module = getattr(obj, "__module__", None) or type(obj).__module__
    return f"{module}.{name}"


def _is_tensor_like(value: Any) -> bool:
    return all(
        callable(getattr(value, attr, None)) for attr in ("detach", "cpu", "numpy")
    ) and hasattr(value, "device")


def _tensor_to_numpy(value: Any) -> Any:
    device = getattr(value, "device", None)
    device_type = getattr(device, "type", device)
    if device_type is not None and str(device_type) != "cpu":
        raise ValueError(
            f"wrap() received a tensor on device {device!s}; move it to the CPU before "
            "returning it from the wrapped dataset."
        )
    if bool(getattr(value, "requires_grad", False)):
        raise ValueError(
            "wrap() received a tensor with requires_grad=True; detach it inside the "
            "dataset so records carry no autograd graph."
        )
    return value.detach().cpu().numpy()


# Exact leaf types that can be neither tensors nor containers, skipping the duck-typing probes.
_PLAIN_LEAF_TYPES = frozenset({np.ndarray, int, float, bool, str, bytes, type(None)})


def _convert_tensors(value: Any) -> Any:
    if type(value) in _PLAIN_LEAF_TYPES:
        return value
    if _is_tensor_like(value):
        return _tensor_to_numpy(value)
    if isinstance(value, Mapping):
        return {key: _convert_tensors(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_convert_tensors(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_convert_tensors(child) for child in value)
    return value


def _validate_keys(keys: Any) -> tuple[str, ...] | None:
    if keys is None:
        return None
    if isinstance(keys, str) or not isinstance(keys, Sequence):
        raise TypeError("keys must be a sequence of record key names.")
    normalized = tuple(keys)
    if not normalized:
        raise ValueError("keys must not be empty.")
    for key in normalized:
        if not isinstance(key, str) or not key:
            raise ValueError(f"keys entries must be non-empty strings; got {key!r}.")
        if key == METADATA_KEY:
            raise ValueError(
                "keys cannot name 'metadata'; use metadata_fn or an adapter that emits it."
            )
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"keys must be unique; got {list(normalized)}.")
    return normalized


class WrappedRecordSource:
    """Expose any object with ``__len__``/``__getitem__`` as a ``RecordSource``.

    Items become records via ``keys`` (tuple/list items zipped onto names), a
    picklable ``adapter`` callable, or as-is when they are mappings. CPU tensor leaves
    convert to NumPy; GPU tensors and ``requires_grad`` tensors are rejected.
    ``get_record_metadata`` never reads items: it combines identity fields
    (``dataset``, ``split``, ``example_id=str(idx)``), the wrapped ``RecordSource``'s
    own metadata, and ``metadata_fn(idx)``. ``__getitem__`` merges an item- or
    adapter-emitted ``metadata`` mapping before ``metadata_fn(idx)``, so
    ``metadata_fn`` wins for samples exactly as it does for filters.
    """

    def __init__(
        self,
        source: Any,
        *,
        keys: Sequence[str] | None = None,
        adapter: Callable[[Any], Mapping[str, Any]] | None = None,
        metadata_fn: Callable[[int], Mapping[str, Any]] | None = None,
        fingerprint: str | None = None,
        dataset_name: str | None = None,
        split: str = "",
    ) -> None:
        for attr in ("__len__", "__getitem__"):
            if not callable(getattr(type(source), attr, None)):
                raise TypeError(
                    f"wrap() requires an object with __len__ and __getitem__; "
                    f"{type(source).__name__} has no {attr}."
                )
        normalized_keys = _validate_keys(keys)
        if normalized_keys is not None and adapter is not None:
            raise ValueError("Pass either keys or adapter, not both.")
        if adapter is not None and not callable(adapter):
            raise TypeError("adapter must be callable.")
        if metadata_fn is not None and not callable(metadata_fn):
            raise TypeError("metadata_fn must be callable.")
        self._source = source
        self._keys = normalized_keys
        self._adapter = adapter
        self._metadata_fn = metadata_fn
        self._fingerprint = validate_fingerprint(fingerprint)
        self._dataset_name = require_str(
            type(source).__name__ if dataset_name is None else dataset_name,
            name="dataset_name",
        )
        self._split = require_str(split, name="split")
        self._is_record_source = isinstance(source, RecordSource)
        length = len(source)
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise TypeError(f"len(source) must be a non-negative int; got {length!r}.")

    @property
    def source(self) -> Any:
        return self._source

    def __len__(self) -> int:
        return len(self._source)

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        return self._metadata(normalize_record_index(index, len(self._source)))

    def _metadata(
        self, idx: int, emitted: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": str(idx),
        }
        if self._is_record_source:
            meta.update(self._source.get_record_metadata(idx))
        if emitted is not None:
            meta.update(emitted)
        if self._metadata_fn is not None:
            extra = self._metadata_fn(idx)
            if not isinstance(extra, Mapping):
                raise TypeError(
                    f"metadata_fn must return a mapping; got {type(extra).__name__}."
                )
            meta.update(extra)
        return meta

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, len(self._source))
        item = self._source[idx]
        if self._adapter is not None:
            record = self._adapter(item)
            if not isinstance(record, Mapping):
                raise TypeError(
                    f"adapter must return a mapping; got {type(record).__name__}."
                )
        elif self._keys is not None:
            if isinstance(item, (str, bytes, Mapping)) or not isinstance(
                item, Sequence
            ):
                raise TypeError(
                    f"keys={list(self._keys)} expects tuple or list items; got "
                    f"{type(item).__name__}."
                )
            if len(item) != len(self._keys):
                raise ValueError(
                    f"Item {idx} has {len(item)} fields but keys names {len(self._keys)}."
                )
            record = dict(zip(self._keys, item, strict=True))
        elif isinstance(item, Mapping):
            record = item
        else:
            raise TypeError(
                f"Item {idx} is a {type(item).__name__}, not a mapping; pass keys=(...) "
                "for tuple items or a picklable adapter=... to build record dicts."
            )
        out = {key: _convert_tensors(value) for key, value in record.items()}
        emitted = out.get(METADATA_KEY)
        if emitted is not None and not isinstance(emitted, Mapping):
            raise TypeError(
                f"Record 'metadata' must be a mapping; got {type(emitted).__name__}."
            )
        out[METADATA_KEY] = self._metadata(idx, emitted)
        return out

    def child_sources(self) -> tuple[RecordSource, ...]:
        return (self._source,) if self._is_record_source else ()

    def _config(self) -> dict[str, Any]:
        return {
            "keys": None if self._keys is None else list(self._keys),
            "adapter": _qualname(self._adapter),
            "metadata_fn": _qualname(self._metadata_fn),
            "dataset": self._dataset_name,
            "split": self._split,
            "num_examples": len(self),
        }

    def provenance(self) -> SourceProvenance:
        child = get_source_provenance(self._source) if self._is_record_source else None
        if self._fingerprint is not None:
            return SourceProvenance(
                "user_fingerprint",
                canonical_config_sha256(
                    {
                        "kind": "wrap",
                        "fingerprint": self._fingerprint,
                        "source_digest": None if child is None else child.digest,
                        **self._config(),
                    }
                ),
            )
        if (
            child is None
            or child.digest is None
            or self._adapter is not None
            or self._metadata_fn is not None
        ):
            return SourceProvenance("unverified", None)
        return SourceProvenance(
            child.mode,
            canonical_config_sha256(
                {"kind": "wrap", "source_digest": child.digest, **self._config()}
            ),
        )

    def source_digest(self) -> str | None:
        return self.provenance().digest

    def record_keys(self) -> frozenset[str] | None:
        if self._keys is not None:
            return frozenset(self._keys) | {METADATA_KEY}
        if self._adapter is None and self._is_record_source:
            child_keys = get_record_keys(self._source)
            return None if child_keys is None else child_keys | {METADATA_KEY}
        return None

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "wrap",
            "wrapped_type": _qualname(type(self._source)),
            "provenance": get_source_provenance(self).mode,
            **self._config(),
        }


def wrap(
    source: Any,
    *,
    keys: Sequence[str] | None = None,
    adapter: Callable[[Any], Mapping[str, Any]] | None = None,
    metadata_fn: Callable[[int], Mapping[str, Any]] | None = None,
    fingerprint: str | None = None,
    dataset_name: str | None = None,
    split: str = "",
) -> WrappedRecordSource:
    """Wrap a Python sequence, Grain data source, or map-style PyTorch dataset.

    Without ``fingerprint`` the result is ``"unverified"`` (caching and replay fail
    closed) unless it wraps a ``RecordSource`` with no ``adapter``/``metadata_fn``, in
    which case the child's provenance carries over. A non-empty ``fingerprint`` names
    the data and transformation (``"user_fingerprint"``) and must change with them.
    Datasets that import ``torch`` must run with ``num_workers=0``.
    """
    return WrappedRecordSource(
        source,
        keys=keys,
        adapter=adapter,
        metadata_fn=metadata_fn,
        fingerprint=fingerprint,
        dataset_name=dataset_name,
        split=split,
    )


__all__ = ["WrappedRecordSource", "wrap"]
