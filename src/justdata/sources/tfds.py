"""TFDS ArrayRecord source serving undecoded media (``[tfds]`` extra).

This is the only module in ``justdata`` allowed to import ``tensorflow_datasets``,
and it does so lazily inside functions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
from importlib.metadata import PackageNotFoundError, version as package_version
import os
from pathlib import Path
from typing import Any

import numpy as np

from justdata.core.executed_config import canonical_config_sha256
from justdata.core.metadata import RESERVED_METADATA_KEYS
from justdata.core.protocols import SourceProvenance
from justdata.core.sources import normalize_record_index
from justdata.sources._types import (
    IDENTITY_METADATA_KEYS,
    METADATA_KEY,
    decode_metadata_binary,
    require_str,
)
from justdata.sources.mapping import maybe_project

# Post-processing plan nodes (plain tuples so sources pickle without TFDS objects).
_DICT = "dict"
_SEQUENCE = "sequence"
_ENCODED_AUDIO = "encoded_audio"
_PCM_AUDIO = "pcm_audio"
_NATIVE_PCM_DTYPES = frozenset({"int16", "int32", "uint8", "float32"})
_INT16_MIN, _INT16_MAX = -32768, 32767


def _import_tfds() -> Any:
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise ImportError(
            "from_tfds requires 'tensorflow-datasets' and 'array-record'; install them "
            "with pip install 'justdata[tfds]'."
        ) from exc
    return tfds


def _feature_plan(feature: Any, tfds: Any) -> tuple[Any, Any]:
    """Return ``(decoder_tree, postprocess_plan)`` for one TFDS feature.

    The decoder tree marks ``SkipDecoding`` leaves with ``True`` (encoded images and
    audio stay raw bytes); raw-PCM audio keeps TFDS decoding to a NumPy array.
    """
    features = tfds.features
    if isinstance(feature, features.FeaturesDict):
        decoders: dict[str, Any] = {}
        posts: dict[str, Any] = {}
        for key in feature.keys():
            decoder, post = _feature_plan(feature[key], tfds)
            if decoder is not None:
                decoders[key] = decoder
            if post is not None:
                posts[key] = post
        return (decoders or None), ((_DICT, posts) if posts else None)
    if isinstance(feature, features.Sequence):
        decoder, post = _feature_plan(feature.feature, tfds)
        return decoder, (None if post is None else (_SEQUENCE, post))
    if isinstance(feature, features.Image):
        return True, None
    if isinstance(feature, features.Audio):
        rate = getattr(feature, "sample_rate", None)
        rate = None if rate is None else int(rate)
        if getattr(feature, "file_format", None) is not None:
            return True, (_ENCODED_AUDIO, rate)
        return None, (_PCM_AUDIO, rate)
    return None, None


def _build_decoders(tree: Any, tfds: Any) -> Any:
    if tree is True:
        return tfds.decode.SkipDecoding()
    return {key: _build_decoders(child, tfds) for key, child in tree.items()}


def _pcm_array(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == np.int64:
        # TFDS stores 16-bit PCM in int64 tensors; wider samples cannot be scaled safely.
        if array.size and (array.min() < _INT16_MIN or array.max() > _INT16_MAX):
            raise ValueError(
                "TFDS int64 audio holds samples outside the signed 16-bit range; wrap the "
                "data source with justdata.sources.wrap(...) and an adapter that scales it."
            )
        return array.astype(np.int16)
    if array.dtype.name not in _NATIVE_PCM_DTYPES:
        raise ValueError(
            f"Unsupported TFDS raw audio dtype {array.dtype}; expected one of "
            f"{sorted(_NATIVE_PCM_DTYPES)} or int64 16-bit PCM."
        )
    return array


def _postprocess(plan: Any, value: Any) -> Any:
    kind = plan[0]
    if kind == _DICT:
        out = dict(value)
        for key, child in plan[1].items():
            if key in out and out[key] is not None:
                out[key] = _postprocess(child, out[key])
        return out
    if kind == _SEQUENCE:
        inner = plan[1]
        if isinstance(value, Mapping) and inner[0] == _DICT:
            # A sequence of dicts arrives as a dict of stacked sequences.
            return {
                key: _postprocess((_SEQUENCE, inner[1][key]), child)
                if key in inner[1]
                else child
                for key, child in value.items()
            }
        return [_postprocess(inner, item) for item in value]
    rate = plan[1]
    if kind == _ENCODED_AUDIO:
        payload: dict[str, Any] = {"bytes": bytes(value)}
        if rate is not None:
            payload["fallback_sample_rate"] = rate
        return payload
    audio: dict[str, Any] = {"array": _pcm_array(value)}
    if rate is not None:
        audio["sampling_rate"] = rate
    return audio


def _metadata_value(value: Any, *, column: str) -> Any:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return decode_metadata_binary(value, column=column)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError(
        f"TFDS metadata column {column!r} holds a non-scalar value of type "
        f"{type(value).__name__}."
    )


def _class_labels(feature: Any, tfds: Any, prefix: str = "") -> dict[str, list[str]]:
    features = tfds.features
    if isinstance(feature, features.FeaturesDict):
        out: dict[str, list[str]] = {}
        for key in feature.keys():
            out.update(_class_labels(feature[key], tfds, f"{prefix}{key}/"))
        return out
    if isinstance(feature, features.Sequence):
        return _class_labels(feature.feature, tfds, prefix)
    if isinstance(feature, features.ClassLabel):
        return {prefix.rstrip("/"): list(feature.names)}
    return {}


def _resolve_tfds_metadata(
    features: Any, metadata_columns: Any, tfds: Any, *, label: str
) -> tuple[tuple[str, str], ...]:
    if metadata_columns is None:
        return ()
    if isinstance(metadata_columns, Mapping):
        requested = list(metadata_columns.items())
    elif isinstance(metadata_columns, str) or not isinstance(
        metadata_columns, Sequence
    ):
        raise TypeError(
            "metadata_columns must be a sequence of feature names, a {target: source} "
            "mapping, or None."
        )
    else:
        requested = [(name, name) for name in metadata_columns]
    names = list(features.keys())
    resolved: list[tuple[str, str]] = []
    for target, source in requested:
        if (
            not isinstance(target, str)
            or not isinstance(source, str)
            or not target
            or not source
        ):
            raise ValueError(
                f"{label}: metadata_columns names must be non-empty strings."
            )
        if target in RESERVED_METADATA_KEYS or target in IDENTITY_METADATA_KEYS:
            raise ValueError(
                f"{label}: metadata key {target!r} is derived by the loader or source; "
                "map the feature to another name."
            )
        if any(target == existing for existing, _ in resolved):
            raise ValueError(
                f"{label}: metadata_columns maps more than one feature to {target!r}."
            )
        if source not in names:
            raise ValueError(
                f"{label}: feature {source!r} not found (features: {names})."
            )
        feature = features[source]
        if (
            isinstance(
                feature,
                (tfds.features.Image, tfds.features.Audio, tfds.features.Sequence),
            )
            or tuple(getattr(feature, "shape", ()) or ()) != ()
        ):
            raise ValueError(
                f"{label}: metadata feature {source!r} must be a scalar (ClassLabel, Text, "
                "or a shape-() Tensor)."
            )
        resolved.append((target, source))
    return tuple(resolved)


class TFDSRecordSource:
    """Random-access ``RecordSource`` over a prepared TFDS ArrayRecord split.

    Construction reads only dataset metadata; the split's ArrayRecord files open
    lazily per process on first record access. Encoded images and audio skip TFDS
    decoding: images stay raw bytes, encoded audio becomes
    ``{"bytes", "fallback_sample_rate"}``, and raw-PCM audio becomes
    ``{"array", "sampling_rate"}``. Metadata is identity-only unless
    ``metadata_columns`` opts scalar features in (each then costs a record read).
    """

    def __init__(
        self,
        builder: Any,
        *,
        split: str,
        dataset_name: str | None = None,
        metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    ) -> None:
        tfds = _import_tfds()
        require_str(split, name="split", allow_empty=False)
        info = builder.info
        try:
            length = int(info.splits[split].num_examples)
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"TFDS dataset {builder.name!r} has no split {split!r} "
                f"(splits: {sorted(info.splits.keys())})."
            ) from exc
        features = info.features
        keys = list(features.keys())
        if METADATA_KEY in keys:
            raise ValueError(
                "TFDS features include 'metadata', which source metadata would overwrite."
            )
        decoder_tree, post = _feature_plan(features, tfds)
        config = getattr(builder, "builder_config", None)
        self._builder_dir = os.fspath(builder.data_dir)
        self._builder_name = str(builder.name)
        self._config_name = None if config is None else str(config.name)
        self._version = str(info.version)
        self._split = split
        self._length = length
        self._dataset_name = require_str(
            self._builder_name if dataset_name is None else dataset_name,
            name="dataset_name",
        )
        self._feature_keys = tuple(keys)
        self._decoder_tree = decoder_tree
        self._post = post
        self._class_labels = _class_labels(features, tfds)
        self._metadata_pairs = _resolve_tfds_metadata(
            features,
            metadata_columns,
            tfds,
            label=f"from_tfds source {self._dataset_name!r}",
        )
        self._ds: Any = None
        self._ds_pid: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_ds"] = None
        state["_ds_pid"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _data_source(self) -> Any:
        pid = os.getpid()
        if self._ds is None or self._ds_pid != pid:
            tfds = _import_tfds()
            builder = tfds.builder_from_directory(self._builder_dir)
            decoders = (
                None
                if self._decoder_tree is None
                else _build_decoders(self._decoder_tree, tfds)
            )
            self._ds = builder.as_data_source(split=self._split, decoders=decoders)
            self._ds_pid = pid
        return self._ds

    def release_handles(self) -> None:
        """Drop the opened data source; the split reopens lazily on the next read."""
        self._ds = None
        self._ds_pid = None

    def __len__(self) -> int:
        return self._length

    def _metadata(self, idx: int, raw: Mapping[str, Any] | None) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": str(idx),
        }
        if raw is not None:
            for target, source in self._metadata_pairs:
                meta[target] = _metadata_value(raw.get(source), column=source)
        return meta

    def _read(self, idx: int) -> Mapping[str, Any]:
        raw = self._data_source()[idx]
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"TFDS data source returned {type(raw).__name__}; expected a mapping."
            )
        return raw

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx = normalize_record_index(index, self._length)
        return self._metadata(idx, self._read(idx) if self._metadata_pairs else None)

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, self._length)
        raw = self._read(idx)
        record = dict(raw) if self._post is None else _postprocess(self._post, raw)
        record[METADATA_KEY] = self._metadata(idx, raw)
        return record

    def record_keys(self) -> frozenset[str]:
        return frozenset(self._feature_keys) | {METADATA_KEY}

    def provenance(self) -> SourceProvenance:
        # Host-local data_dir and the display-only dataset_name stay out of the digest.
        return SourceProvenance(
            "verified",
            canonical_config_sha256(
                {
                    "kind": "tfds",
                    "dataset": self._builder_name,
                    "config": self._config_name,
                    "version": self._version,
                    "split": self._split,
                    "length": self._length,
                    "metadata_columns": [list(pair) for pair in self._metadata_pairs],
                }
            ),
        )

    def source_digest(self) -> str:
        digest = self.provenance().digest
        assert digest is not None
        return digest

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "tfds",
            "dataset": self._builder_name,
            "config": self._config_name,
            "version": self._version,
            "split": self._split,
            "num_examples": self._length,
            "provenance": "verified",
            "class_labels": self._class_labels,
        }

    def backend_versions(self) -> dict[str, str]:
        versions = {"tensorflow-datasets": package_version("tensorflow-datasets")}
        try:
            versions["array-record"] = package_version("array-record")
        except PackageNotFoundError:
            # array-record ships no Windows wheels; TFDS then reads other formats.
            pass
        return versions


def from_tfds(
    dataset_or_dir: str | os.PathLike[str],
    *,
    split: str,
    data_dir: str | os.PathLike[str] | None = None,
    dataset_name: str | None = None,
    metadata_columns: Sequence[str] | Mapping[str, str] | None = None,
    columns: Mapping[str, str] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    drop_unmapped: bool = False,
) -> Any:
    """Serve a prepared TFDS split by dataset name (under ``data_dir``) or directory.

    ``split`` is required and may slice (``"train[:10%]"``). Pre-opened
    ``ArrayRecordDataSource`` objects go through ``wrap(...)`` instead. Returns the
    leaf, or ``project(leaf, ...)`` when projection kwargs are given.
    """
    if split is None:
        raise ValueError("from_tfds requires split=..., e.g. split='train'.")
    require_str(split, name="split", allow_empty=False)
    tfds = _import_tfds()
    if isinstance(dataset_or_dir, os.PathLike) or (
        isinstance(dataset_or_dir, str) and Path(dataset_or_dir).expanduser().is_dir()
    ):
        directory = Path(os.fspath(dataset_or_dir)).expanduser()
        if not directory.exists():
            raise FileNotFoundError(
                f"TFDS directory {os.fspath(directory)!r} does not exist."
            )
        if not directory.is_dir():
            raise NotADirectoryError(
                f"{os.fspath(directory)!r} is not a TFDS directory."
            )
        if data_dir is not None:
            raise ValueError(
                "data_dir cannot be combined with a TFDS dataset directory."
            )
        builder = tfds.builder_from_directory(os.fspath(directory))
    elif isinstance(dataset_or_dir, str):
        require_str(dataset_or_dir, name="dataset_or_dir", allow_empty=False)
        read_only_builder = importlib.import_module(
            "tensorflow_datasets.core.read_only_builder"
        )
        kwargs = {} if data_dir is None else {"data_dir": os.fspath(data_dir)}
        builder = read_only_builder.builder_from_files(dataset_or_dir, **kwargs)
    else:
        raise TypeError(
            "dataset_or_dir must be a TFDS dataset name or directory; got "
            f"{type(dataset_or_dir).__name__}. Wrap opened data sources with "
            "justdata.sources.wrap(...)."
        )
    leaf = TFDSRecordSource(
        builder,
        split=split,
        dataset_name=dataset_name,
        metadata_columns=metadata_columns,
    )
    return maybe_project(
        leaf,
        columns=columns,
        class_to_index=class_to_index,
        drop_unmapped=drop_unmapped,
    )


__all__ = ["TFDSRecordSource", "from_tfds"]
