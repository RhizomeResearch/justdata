"""Picklable local file-pair RecordSource using shared Pillow/PNG decode guards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from typing import Any

import numpy as np

from justdata.core.executed_config import canonical_config_sha256
from justdata.core.sources import file_stat_entry, normalize_record_index
from justdata.vision.host.decode import (
    MaskDtype,
    decode_mask_payload,
    decode_rgb_file,
    validate_image_file,
)


def _normalize_mask_dtype(
    dtype: np.dtype[Any] | type[np.unsignedinteger[Any]] | str,
) -> MaskDtype:
    np_dtype = np.dtype(dtype)
    if np_dtype == np.dtype(np.uint8):
        return "uint8"
    if np_dtype == np.dtype(np.uint16):
        return "uint16"
    raise ValueError("mask_dtype must be uint8 or uint16")


class FilePairRecordSource:
    """Picklable random-access ``RecordSource`` over local image (and optional label/mask) files."""

    def __init__(
        self,
        image_paths: Sequence[str | os.PathLike[str]],
        *,
        labels: Sequence[int] | None = None,
        mask_paths: Sequence[str | os.PathLike[str]] | None = None,
        mask_dtype: np.dtype[Any] | type[np.unsignedinteger[Any]] | str = np.uint8,
        metadata: Sequence[Mapping[str, Any]] | None = None,
        dataset_name: str = "files",
        split: str = "",
        validate_headers: bool = False,
        max_bytes: int | None = None,
        max_dim: int | None = None,
        max_pixels: int | None = None,
    ) -> None:
        if isinstance(image_paths, (str, bytes)) or not isinstance(
            image_paths, Sequence
        ):
            raise TypeError("image_paths must be a sequence of filesystem paths.")

        self._image_paths: tuple[str, ...] = tuple(os.fspath(p) for p in image_paths)
        count = len(self._image_paths)

        self._labels: tuple[int, ...] | None = None
        if labels is not None:
            if len(labels) != count:
                raise ValueError(
                    f"labels length ({len(labels)}) must match image_paths length ({count})."
                )
            self._labels = tuple(int(lbl) for lbl in labels)

        self._mask_paths: tuple[str, ...] | None = None
        self._mask_dtype: MaskDtype = _normalize_mask_dtype(mask_dtype)
        if mask_paths is not None:
            if len(mask_paths) != count:
                raise ValueError(
                    f"mask_paths length ({len(mask_paths)}) must match image_paths length ({count})."
                )
            self._mask_paths = tuple(os.fspath(p) for p in mask_paths)

        self._metadata: tuple[dict[str, Any], ...] | None = None
        if metadata is not None:
            if len(metadata) != count:
                raise ValueError(
                    f"metadata length ({len(metadata)}) must match image_paths length ({count})."
                )
            self._metadata = tuple(dict(entry) for entry in metadata)

        self._dataset_name = str(dataset_name)
        self._split = str(split)
        self._max_bytes = max_bytes
        self._max_dim = max_dim
        self._max_pixels = max_pixels

        if validate_headers:
            for path in self._image_paths:
                validate_image_file(
                    path,
                    max_bytes=self._max_bytes,
                    max_dim=self._max_dim,
                    max_pixels=self._max_pixels,
                )

    @property
    def image_paths(self) -> tuple[str, ...]:
        return self._image_paths

    @property
    def mask_paths(self) -> tuple[str, ...] | None:
        return self._mask_paths

    def __len__(self) -> int:
        return len(self._image_paths)

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx = normalize_record_index(index, len(self._image_paths))
        image_path = self._image_paths[idx]
        meta: dict[str, Any] = {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": str(idx),
            "filename": os.path.basename(image_path),
            "path": image_path,
        }
        if self._mask_paths is not None:
            meta["mask_path"] = self._mask_paths[idx]
        if self._metadata is not None:
            meta.update(self._metadata[idx])
        return meta

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, len(self._image_paths))
        image = decode_rgb_file(
            self._image_paths[idx],
            max_bytes=self._max_bytes,
            max_dim=self._max_dim,
            max_pixels=self._max_pixels,
        )
        record: dict[str, Any] = {
            "image": image,
            "metadata": dict(self.get_record_metadata(idx)),
        }
        if self._labels is not None:
            record["label"] = np.int64(self._labels[idx])
        if self._mask_paths is not None:
            record["mask"] = decode_mask_payload(
                self._mask_paths[idx],
                dtype=self._mask_dtype,
                max_bytes=self._max_bytes,
                max_dim=self._max_dim,
                max_pixels=self._max_pixels,
            )
        return record

    def source_digest(self) -> str:
        entries: list[dict[str, Any]] = []
        for idx, image_path in enumerate(self._image_paths):
            entry: dict[str, Any] = {"image": file_stat_entry(image_path)}
            if self._labels is not None:
                entry["label"] = self._labels[idx]
            if self._mask_paths is not None:
                entry["mask"] = file_stat_entry(self._mask_paths[idx])
            if self._metadata is not None:
                # Per-record metadata overrides record identifiers (e.g. example_id),
                # so it is part of the source identity.
                entry["metadata"] = {
                    key: value.item() if isinstance(value, np.generic) else value
                    for key, value in self._metadata[idx].items()
                }
            entries.append(entry)
        return canonical_config_sha256(
            {
                "kind": "file_pair",
                "dataset": self._dataset_name,
                "split": self._split,
                "mask_dtype": self._mask_dtype,
                "records": entries,
            }
        )


__all__ = ["FilePairRecordSource"]
