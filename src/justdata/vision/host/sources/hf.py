"""Lazy-mmap Hugging Face vision RecordSource forcing ``Image(decode=False)``.

Keeps ``PIL``/``cv2`` imports strictly deferred to record-decode calls so
importing ``justdata.vision.host.sources.hf`` in an ``[hf]``-only environment
requires only ``datasets`` (and zero ``jax``/``jaxlib``/``scipy``/``tensorflow``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import operator
import os
from typing import Any, get_args

import numpy as np

from justdata.core.executed_config import canonical_config_json
from justdata.vision.host.decode import MaskDtype
from justdata.vision.host.sources import source_cache_dir

_HF_PREFIX = "hf:"


def _import_datasets() -> Any:
    try:
        import datasets
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required for hf: vision source loading. "
            "Install justdata with the hf or vision extra."
        ) from exc
    return datasets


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


def _force_undecoded_image_columns(
    ds_hf: Any,
    columns: Sequence[str],
    *,
    datasets_mod: Any | None = None,
) -> Any:
    """Cast any HF ``Image`` columns to ``Image(decode=False)`` so all bytes hit ``decode.py``."""
    cast_column = getattr(ds_hf, "cast_column", None)
    if not callable(cast_column):
        return ds_hf

    features = getattr(ds_hf, "features", None)
    if features is None:
        return ds_hf

    if datasets_mod is None:
        try:
            datasets_mod = _import_datasets()
        except ImportError:
            return ds_hf

    image_feature_cls = getattr(datasets_mod, "Image", None)
    if image_feature_cls is None:
        return ds_hf

    out = ds_hf
    for col in columns:
        if not col or col not in features:
            continue
        feat = features[col]
        if isinstance(feat, image_feature_cls):
            if getattr(feat, "decode", True):
                out = out.cast_column(col, image_feature_cls(decode=False))
    return out


def _extract_filename_without_decode(ds_hf: Any, image_column: str, idx: int) -> str:
    """Read image path/filename from an Arrow table or decode=False row without decoding pixels."""
    table = getattr(ds_hf, "data", None)
    if (
        table is not None
        and hasattr(table, "column_names")
        and image_column in table.column_names
    ):
        try:
            col = table.column(image_column)
            cell = col[idx].as_py()
            if isinstance(cell, Mapping):
                raw_path = cell.get("path")
                if raw_path:
                    return os.path.basename(str(raw_path))
                return ""
            if isinstance(cell, str):
                return os.path.basename(cell)
        except Exception:
            pass

    try:
        row = ds_hf[idx]
    except Exception:
        return ""
    raw_img = row.get(image_column) if isinstance(row, Mapping) else None
    if isinstance(raw_img, Mapping):
        raw_path = raw_img.get("path")
        return os.path.basename(str(raw_path)) if raw_path else ""
    if isinstance(raw_img, (str, os.PathLike)):
        return os.path.basename(os.fspath(raw_img))
    filename = getattr(raw_img, "filename", "") or ""
    return os.path.basename(str(filename)) if filename else ""


class HFVisionRecordSource:
    """Picklable lazy-mmap Arrow ``RecordSource`` over a Hugging Face vision split."""

    def __init__(
        self,
        dataset: Any,
        *,
        dataset_name: str,
        split: str,
        image_column: str = "image",
        label_column: str = "label",
        mask_column: str | None = None,
        mask_dtype: MaskDtype = "uint8",
        max_bytes: int | None = None,
        max_dim: int | None = None,
        max_pixels: int | None = None,
        _datasets_mod: Any | None = None,
    ) -> None:
        if mask_dtype not in get_args(MaskDtype):
            raise ValueError("mask_dtype must be 'uint8' or 'uint16'.")

        col_names = tuple(getattr(dataset, "column_names", ()) or ())
        cast_cols = [image_column]
        mask_targets: list[tuple[str, str]] = []
        if mask_column is not None:
            cast_cols.append(mask_column)
            mask_targets.append((mask_column, "mask"))
        else:
            if "mask" in col_names:
                cast_cols.append("mask")
                mask_targets.append(("mask", "mask"))
            if "panoptic_mask" in col_names:
                cast_cols.append("panoptic_mask")
                mask_targets.append(("panoptic_mask", "panoptic_mask"))

        self._dataset = _force_undecoded_image_columns(
            dataset, cast_cols, datasets_mod=_datasets_mod
        )
        self._dataset_name = str(dataset_name)
        self._split = str(split)
        self._image_column = str(image_column)
        self._label_column = str(label_column)
        self._mask_column = (
            mask_column
            if mask_column is not None
            else ("mask" if "mask" in col_names else None)
        )
        self._mask_targets: tuple[tuple[str, str], ...] = tuple(mask_targets)
        self._column_names = col_names
        self._mask_dtype: MaskDtype = mask_dtype
        self._max_bytes = max_bytes
        self._max_dim = max_dim
        self._max_pixels = max_pixels
        self._length = len(self._dataset)

    @property
    def dataset(self) -> Any:
        return self._dataset

    def __len__(self) -> int:
        return self._length

    def missing_record_keys(self) -> dict[str, str]:
        """Map each record key this split cannot emit to the reason, for ``load()``.

        ``load()`` checks these against the compiled ``host_schema`` so a spec that
        needs ``label`` fails before iteration instead of at the first batch.
        """
        if self._label_column in self._column_names:
            return {}
        return {
            "label": (
                f"Hugging Face vision dataset {self._dataset_name!r} split "
                f"{self._split!r} has no label column {self._label_column!r} "
                f"(columns: {list(self._column_names)})"
            )
        }

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx = _normalize_index(index, self._length)
        filename = _extract_filename_without_decode(
            self._dataset, self._image_column, idx
        )
        return {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": str(idx),
            "filename": filename,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Defer Pillow/decode imports until a record is actually decoded.
        from justdata.vision.host.decode import decode_mask_payload, decode_rgb_payload

        idx = _normalize_index(index, self._length)
        row = self._dataset[idx]
        if not isinstance(row, Mapping):
            raise TypeError(
                f"Expected mapping row from HF dataset; got {type(row).__name__}."
            )

        raw_image = row[self._image_column]
        filename = ""
        if isinstance(raw_image, Mapping) and raw_image.get("path"):
            filename = os.path.basename(str(raw_image["path"]))
        elif isinstance(raw_image, (str, os.PathLike)):
            filename = os.path.basename(os.fspath(raw_image))
        else:
            pil_filename = getattr(raw_image, "filename", "") or ""
            if pil_filename:
                filename = os.path.basename(str(pil_filename))

        image = decode_rgb_payload(
            raw_image,
            source=f"{self._dataset_name}:{self._split}[{idx}]",
            max_bytes=self._max_bytes,
            max_dim=self._max_dim,
            max_pixels=self._max_pixels,
        )
        record: dict[str, Any] = {
            "image": image,
            "metadata": {
                "dataset": self._dataset_name,
                "split": self._split,
                "example_id": str(idx),
                "filename": filename,
            },
        }
        if self._label_column in row and row[self._label_column] is not None:
            raw_label = row[self._label_column]
            label_arr = np.asarray(raw_label)
            if label_arr.ndim == 0 and np.issubdtype(label_arr.dtype, np.integer):
                record["label"] = np.int64(label_arr.item())
            else:
                record["label"] = label_arr

        for col_name, out_key in self._mask_targets:
            if col_name in row:
                raw_mask = row[col_name]
                if raw_mask is not None:
                    record[out_key] = decode_mask_payload(
                        raw_mask,
                        dtype=self._mask_dtype,
                        max_bytes=self._max_bytes,
                        max_dim=self._max_dim,
                        max_pixels=self._max_pixels,
                    )
        return record

    def source_digest(self) -> str:
        fingerprint = getattr(self._dataset, "_fingerprint", None)
        col_names = list(getattr(self._dataset, "column_names", ()) or ())
        payload = canonical_config_json(
            {
                "kind": "hf_vision",
                "dataset": self._dataset_name,
                "split": self._split,
                "length": self._length,
                "fingerprint": str(fingerprint) if fingerprint is not None else None,
                "columns": col_names,
                "image_column": self._image_column,
                "label_column": self._label_column,
                "mask_column": self._mask_column,
                "mask_dtype": self._mask_dtype,
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_huggingface_vision_splits(
    dataset_name: str,
    splits: Sequence[str],
    data_dir: str | os.PathLike[str] | None = None,
    *,
    image_column: str = "image",
    label_column: str = "label",
    mask_column: str | None = None,
    mask_dtype: MaskDtype = "uint8",
    require_label: bool = True,
) -> list[HFVisionRecordSource]:
    """Load Hugging Face vision splits as lazy-mmap ``HFVisionRecordSource`` instances."""
    if not dataset_name.startswith(_HF_PREFIX):
        raise ValueError(
            f"Expected dataset name to start with {_HF_PREFIX!r}; got {dataset_name!r}."
        )
    hf_name = dataset_name[len(_HF_PREFIX) :]
    if not hf_name:
        raise ValueError("Hugging Face dataset name cannot be empty.")

    datasets_mod = _import_datasets()
    cache_dir = os.fspath(source_cache_dir(data_dir, "hf", "vision"))
    loaded: list[HFVisionRecordSource] = []

    for split in splits:
        ds_hf = datasets_mod.load_dataset(
            hf_name,
            split=split,
            cache_dir=cache_dir,
        )
        col_names = getattr(ds_hf, "column_names", None) or ()
        if image_column not in col_names or (
            require_label and label_column not in col_names
        ):
            required = (
                f"'{image_column}' and '{label_column}' columns"
                if require_label
                else f"an '{image_column}' column"
            )
            raise ValueError(
                f"Hugging Face vision dataset '{hf_name}' must contain {required}. "
                f"Found columns: {list(col_names)}."
            )
        loaded.append(
            HFVisionRecordSource(
                ds_hf,
                dataset_name=hf_name,
                split=split,
                image_column=image_column,
                label_column=label_column,
                mask_column=mask_column,
                mask_dtype=mask_dtype,
                _datasets_mod=datasets_mod,
            )
        )
    return loaded


__all__ = [
    "HFVisionRecordSource",
    "load_huggingface_vision_splits",
]
