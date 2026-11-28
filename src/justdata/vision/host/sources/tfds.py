"""TFDS ArrayRecord random-access RecordSource wrapper (``tfds:`` prefix)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import operator
import os
from typing import Any

import numpy as np

from justdata.core.executed_config import canonical_config_json
from justdata.vision.host.sources import source_cache_dir

_TFDS_PREFIX = "tfds:"


def _import_tfds() -> Any:
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise ImportError(
            "The 'tensorflow-datasets' and 'array-record' packages are required "
            "for tfds: vision source loading. Install justdata with the tfds extra."
        ) from exc
    return tfds


def _normalize_index(index: Any, length: int) -> int:
    if isinstance(index, (bool, np.bool_)):
        raise TypeError("Record index must be an integer, not bool.")
    try:
        idx = operator.index(index)
    except TypeError as exc:
        raise TypeError(
            f"Record index must be an integer; got {type(index).__name__}."
        ) from exc
    if idx < 0:
        idx += length
    if idx < 0 or idx >= length:
        raise IndexError(
            f"Record index {index} out of range for source of length {length}."
        )
    return idx


def _strip_tfds_prefix(dataset_name: str) -> str:
    name = (
        dataset_name[len(_TFDS_PREFIX) :]
        if dataset_name.startswith(_TFDS_PREFIX)
        else dataset_name
    )
    if not name:
        raise ValueError("TFDS dataset name cannot be empty.")
    return name


def _extract_tfds_version(ds: Any) -> str | None:
    info = getattr(ds, "dataset_info", None)
    if info is None:
        return None
    version = getattr(info, "version", None)
    return str(version) if version is not None else None


class TFDSRecordSource:
    """Picklable ``RecordSource`` wrapping a pre-built ``tfds.data_source()`` ArrayRecord split."""

    def __init__(
        self,
        data_source: Any,
        *,
        dataset_name: str,
        split: str,
        data_dir: str | None = None,
        image_key: str = "image",
        label_key: str = "label",
        reopen_on_unpickle: bool = True,
        max_bytes: int | None = None,
        max_dim: int | None = None,
        max_pixels: int | None = None,
    ) -> None:
        self._ds: Any = data_source
        self._dataset_name = str(dataset_name)
        self._split = str(split)
        self._data_dir = data_dir
        self._image_key = str(image_key)
        self._label_key = str(label_key)
        self._reopen_on_unpickle = bool(reopen_on_unpickle and data_dir is not None)
        self._max_bytes = max_bytes
        self._max_dim = max_dim
        self._max_pixels = max_pixels
        self._length = len(data_source)
        self._version = _extract_tfds_version(data_source)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        if self._reopen_on_unpickle:
            state["_ds"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _ensure_open(self) -> Any:
        if self._ds is None:
            tfds = _import_tfds()
            self._ds = tfds.data_source(
                self._dataset_name,
                split=self._split,
                data_dir=self._data_dir,
            )
        return self._ds

    def __len__(self) -> int:
        return self._length

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx = _normalize_index(index, self._length)
        return {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": str(idx),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        from justdata.vision.host.decode import decode_rgb_payload

        idx = _normalize_index(index, self._length)
        raw = self._ensure_open()[idx]
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"Expected mapping record from tfds.data_source; got {type(raw).__name__}."
            )

        out: dict[str, Any] = {}
        meta: dict[str, Any] = dict(self.get_record_metadata(idx))

        if self._image_key in raw:
            out["image"] = decode_rgb_payload(
                raw[self._image_key],
                source=f"tfds:{self._dataset_name}:{self._split}[{idx}]",
                max_bytes=self._max_bytes,
                max_dim=self._max_dim,
                max_pixels=self._max_pixels,
            )
        if self._label_key in raw and raw[self._label_key] is not None:
            label_arr = np.asarray(raw[self._label_key])
            if label_arr.ndim == 0 and np.issubdtype(label_arr.dtype, np.integer):
                out["label"] = np.int64(label_arr.item())
            else:
                out["label"] = label_arr

        for key, value in raw.items():
            if key in (self._image_key, self._label_key):
                continue
            if isinstance(value, bytes):
                meta[str(key)] = value.decode("utf-8", errors="replace")
            elif isinstance(value, (str, int, float, bool)):
                meta[str(key)] = value
            else:
                out[str(key)] = value

        out["metadata"] = meta
        return out

    def source_digest(self) -> str:
        payload = canonical_config_json(
            {
                "kind": "tfds_array_record",
                "dataset": self._dataset_name,
                "split": self._split,
                "length": self._length,
                "version": self._version,
                "data_dir": self._data_dir,
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_tfds_vision_splits(
    dataset_name: str,
    splits: Sequence[str],
    data_dir: str | os.PathLike[str] | None = None,
) -> list[TFDSRecordSource]:
    """Open pre-built TFDS ArrayRecord splits as picklable ``TFDSRecordSource``s."""
    name = _strip_tfds_prefix(dataset_name)
    tfds = _import_tfds()
    tfds_dir = os.fspath(source_cache_dir(data_dir, "tfds"))
    loaded: list[TFDSRecordSource] = []
    for split in splits:
        ds = tfds.data_source(name, split=split, data_dir=tfds_dir)
        loaded.append(
            TFDSRecordSource(
                ds,
                dataset_name=name,
                split=split,
                data_dir=tfds_dir,
            )
        )
    return loaded


__all__ = [
    "TFDSRecordSource",
    "load_tfds_vision_splits",
]
