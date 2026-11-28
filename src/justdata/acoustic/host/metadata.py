"""Pure-NumPy ``MetadataEncoder`` and acoustic metadata projection helpers (JAX/TF-free)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
from typing import Any, Literal

import numpy as np

from justdata.acoustic.host.adapters import METADATA

MetadataMode = Literal["full", "numeric_only", "none"]
VALID_METADATA_MODES: frozenset[str] = frozenset({"full", "numeric_only", "none"})


def python_value(value: Any) -> Any:
    """Convert NumPy scalars/arrays and bytes into plain Python values."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return python_value(value.tolist())
    if isinstance(value, np.generic):
        return python_value(value.item())
    if isinstance(value, (list, tuple)):
        return [python_value(child) for child in value]
    return value


def stable_int64_hash(value: Any) -> int:
    """Return a process-stable non-negative 63-bit hash matching ``justdata.core.metadata``."""
    resolved = python_value(value)
    if resolved is None:
        resolved = ""
    digest = hashlib.sha256(str(resolved).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) & ((1 << 63) - 1)


def _is_numeric_metadata_value(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.dtype.kind in {"b", "i", "u", "f", "c"}
    if isinstance(value, np.generic):
        return value.dtype.kind in {"b", "i", "u", "f", "c"}
    return isinstance(value, (bool, int, float, complex))


def numeric_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively keep only numeric scalars/arrays suitable for JAX/device transfer."""
    numeric: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, Mapping):
            child = numeric_metadata(value)
            if child:
                numeric[key] = child
        elif _is_numeric_metadata_value(value):
            numeric[key] = value
    return numeric


def apply_metadata_mode(
    sample: Mapping[str, Any],
    metadata_mode: MetadataMode,
) -> dict[str, Any]:
    """Project ``sample['metadata']`` according to ``'full'``, ``'numeric_only'``, or ``'none'``."""
    if metadata_mode not in VALID_METADATA_MODES:
        raise ValueError(
            f"metadata_mode must be one of {sorted(VALID_METADATA_MODES)}; got {metadata_mode!r}."
        )
    if metadata_mode == "full" or METADATA not in sample:
        return dict(sample)

    result = dict(sample)
    if metadata_mode == "none":
        result.pop(METADATA, None)
        return result

    metadata = result.get(METADATA)
    if isinstance(metadata, Mapping):
        projected = numeric_metadata(metadata)
        if projected:
            result[METADATA] = projected
        else:
            result.pop(METADATA, None)
    return result


class MetadataEncoder:
    """Encode common acoustic metadata into JAX-friendly pure-NumPy numeric scalars."""

    _FIELD_KEYS: dict[str, tuple[str, ...]] = {
        "device_id": ("device_id", "device"),
        "scene_id": ("scene_id", "scene"),
        "city_id": ("city_id", "city"),
        "split_id": ("split_id", "split"),
        "dataset_id": ("dataset_id", "dataset"),
    }

    def __init__(self) -> None:
        self.vocab: dict[str, dict[str, int]] = {
            field: {} for field in self._FIELD_KEYS
        }

    def fit(
        self,
        examples_or_vocab: Iterable[Mapping[str, Any]] | Mapping[str, Any],
    ) -> MetadataEncoder:
        if isinstance(examples_or_vocab, Mapping) and self._looks_like_vocab(
            examples_or_vocab
        ):
            self.vocab = {
                field: {
                    str(value): i
                    for i, value in enumerate(examples_or_vocab.get(field, ()))
                }
                for field in self._FIELD_KEYS
            }
            return self

        examples = (
            [examples_or_vocab]
            if isinstance(examples_or_vocab, Mapping)
            else list(examples_or_vocab)
        )
        for field, keys in self._FIELD_KEYS.items():
            values: list[str] = []
            for example in examples:
                value = self._first_present(example, keys)
                plain = python_value(value)
                if plain is None or isinstance(plain, (int, float, bool)):
                    continue
                text = str(plain)
                if text not in values:
                    values.append(text)
            self.vocab[field] = {value: i for i, value in enumerate(values)}
        return self

    def encode(self, metadata: Mapping[str, Any]) -> dict[str, np.generic]:
        encoded: dict[str, np.generic] = {}

        for field, keys in self._FIELD_KEYS.items():
            value = self._first_present(metadata, keys)
            encoded[field] = np.int32(self._encode_categorical(field, value))

        device_value = self._first_present(metadata, self._FIELD_KEYS["device_id"])
        encoded["is_known_device"] = np.bool_(self._is_known("device_id", device_value))

        source_id = metadata.get("source_id")
        encoded["source_id_hash"] = np.int64(stable_int64_hash(source_id))
        encoded["example_id"] = np.int64(self._example_id(metadata))
        return encoded

    def decode(self, encoded: Mapping[str, Any]) -> dict[str, Any]:
        decoded: dict[str, Any] = {}
        for field in self._FIELD_KEYS:
            value = int(python_value(encoded[field]))
            reverse = {idx: key for key, idx in self.vocab.get(field, {}).items()}
            decoded[field] = reverse.get(value, value)

        decoded["is_known_device"] = bool(python_value(encoded["is_known_device"]))
        decoded["source_id_hash"] = int(python_value(encoded["source_id_hash"]))
        decoded["example_id"] = int(python_value(encoded["example_id"]))
        return decoded

    @staticmethod
    def _looks_like_vocab(value: Mapping[Any, Any]) -> bool:
        return bool(value) and all(
            isinstance(v, (list, tuple, set)) for v in value.values()
        )

    @staticmethod
    def _first_present(
        metadata: Mapping[Any, Any], keys: tuple[str, ...]
    ) -> Any | None:
        for key in keys:
            if key in metadata:
                return metadata[key]
        return None

    def _encode_categorical(self, field: str, value: Any) -> int:
        plain = python_value(value)
        if plain is None:
            return -1
        if isinstance(plain, bool):
            return int(plain)
        if isinstance(plain, int):
            return plain
        return self.vocab.get(field, {}).get(str(plain), -1)

    def _is_known(self, field: str, value: Any) -> bool:
        plain = python_value(value)
        if plain is None:
            return False
        if isinstance(plain, bool):
            return False
        if isinstance(plain, int):
            return True
        return str(plain) in self.vocab.get(field, {})

    @staticmethod
    def _example_id(metadata: Mapping[str, Any]) -> int:
        if all(key in metadata for key in ("dataset", "split", "clip_id")):
            value = (
                f"{python_value(metadata['dataset'])}::"
                f"{python_value(metadata['split'])}::"
                f"{python_value(metadata['clip_id'])}"
            )
            return stable_int64_hash(value)

        value = metadata.get("example_id")
        plain = python_value(value)
        if isinstance(plain, int) and not isinstance(plain, bool):
            return int(plain)
        return stable_int64_hash(plain)


def project_acoustic_metadata(
    sample: Mapping[str, Any],
    *,
    encoder: MetadataEncoder | None = None,
    metadata_mode: MetadataMode = "numeric_only",
) -> dict[str, Any]:
    """Optionally encode sample metadata via ``MetadataEncoder`` and apply ``metadata_mode``."""
    result = dict(sample)
    if encoder is not None and isinstance(result.get(METADATA), Mapping):
        merged = dict(result[METADATA])
        merged.update(encoder.encode(merged))
        result[METADATA] = merged
    return apply_metadata_mode(result, metadata_mode)


@dataclass(frozen=True)
class EncodeAcousticMetadataTransform:
    """Picklable deterministic ``HostTransform`` encoding and projecting acoustic metadata."""

    encoder: MetadataEncoder | None = None
    metadata_mode: MetadataMode = "numeric_only"

    def __post_init__(self) -> None:
        if self.metadata_mode not in VALID_METADATA_MODES:
            raise ValueError(
                f"metadata_mode must be one of {sorted(VALID_METADATA_MODES)}; "
                f"got {self.metadata_mode!r}."
            )

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        return project_acoustic_metadata(
            sample,
            encoder=self.encoder,
            metadata_mode=self.metadata_mode,
        )


__all__ = [
    "EncodeAcousticMetadataTransform",
    "MetadataEncoder",
    "MetadataMode",
    "VALID_METADATA_MODES",
    "apply_metadata_mode",
    "numeric_metadata",
    "project_acoustic_metadata",
    "python_value",
    "stable_int64_hash",
]
