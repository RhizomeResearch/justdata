"""Worker-isolated WILDS vision RecordSource building path/metadata tables in main process.

``wilds`` and ``torch`` are accessed strictly in the main process when opening a
WILDS dataset. The returned ``WILDSVisionRecordSource`` holds only plain Python
paths/metadata and NumPy arrays so spawned Grain workers never import ``torch``
or ``wilds``.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from xylax.core.executed_config import canonical_config_sha256
from xylax.core.protocols import SourceProvenance
from xylax.core.sources import (
    normalize_record_index,
    parse_uri_bool,
    parse_uri_list,
    source_cache_dir,
    split_uri_options,
)
from xylax.sources._types import require_bool, require_str
from xylax.vision.host.decode import (
    _resolve_limits,
    decode_rgb_file,
    decode_rgb_payload,
    validate_image_dimensions,
)

_WILDS_PREFIX = "wilds:"
_SUPPORTED_WILDS_IMAGE_CLASSIFICATION = {
    "camelyon17",
    "fmow",
    "iwildcam",
    "rxrx1",
}
_UNSUPPORTED_WILDS_DATASETS = {
    "amazon": "text",
    "civilcomments": "text",
    "globalwheat": "object detection",
    "ogb-molpcba": "graph",
    "poverty": "regression",
    "py150": "code/text",
}
_WILDS_QUERY_PARAMS = (
    "download",
    "source_metadata",
    "split_scheme",
    "unlabeled",
    "version",
)
_FMOW_SOURCE_METADATA_FIELDS = ("location_id", "timestamp")
_FMOW_TARGET_EQUIVALENT_FIELDS = {"category", "y"}


@dataclass(frozen=True)
class _WILDSDatasetSpec:
    name: str
    split_scheme: str
    version: str | None
    download: bool
    unlabeled: bool
    source_metadata: tuple[str, ...]


def _validate_wilds_source_metadata(
    requested: Sequence[str],
    *,
    dataset_name: str,
) -> tuple[str, ...]:
    if isinstance(requested, str):
        raise TypeError(
            "source_metadata must be a sequence of field names, not a string."
        )
    requested = tuple(requested)
    if not requested:
        return ()
    if dataset_name != "fmow":
        raise ValueError(
            "WILDS source_metadata is supported only for the 'fmow' dataset."
        )
    if len(set(requested)) != len(requested):
        raise ValueError(f"WILDS source_metadata repeats a field: {requested!r}.")

    target_fields = sorted(set(requested) & _FMOW_TARGET_EQUIVALENT_FIELDS)
    if target_fields:
        raise ValueError(
            "Target-equivalent WILDS FMoW source metadata field(s) are not "
            f"allowed: {', '.join(target_fields)}."
        )

    unsupported = sorted(set(requested) - set(_FMOW_SOURCE_METADATA_FIELDS))
    if unsupported:
        supported = ", ".join(_FMOW_SOURCE_METADATA_FIELDS)
        raise ValueError(
            "Unsupported WILDS FMoW source metadata field(s): "
            f"{', '.join(unsupported)}. Supported fields: {supported}."
        )

    requested_set = set(requested)
    return tuple(
        field for field in _FMOW_SOURCE_METADATA_FIELDS if field in requested_set
    )


def _wilds_spec(
    name: str,
    *,
    split_scheme: str,
    version: str | None,
    download: bool,
    unlabeled: bool,
    source_metadata: Sequence[str],
) -> _WILDSDatasetSpec:
    if not isinstance(name, str) or not name:
        raise ValueError("WILDS dataset name cannot be empty.")
    if name not in _SUPPORTED_WILDS_IMAGE_CLASSIFICATION:
        reason = _UNSUPPORTED_WILDS_DATASETS.get(name)
        if reason is not None:
            raise ValueError(
                f"WILDS dataset {name!r} is a {reason} dataset and is not "
                "supported by xylax's vision classification loader."
            )
        supported = ", ".join(sorted(_SUPPORTED_WILDS_IMAGE_CLASSIFICATION))
        raise ValueError(
            f"Unsupported WILDS dataset {name!r}. Supported image classification "
            f"datasets: {supported}."
        )
    require_str(split_scheme, name="split_scheme", allow_empty=False)
    if version is not None:
        require_str(version, name="version", allow_empty=False)
    return _WILDSDatasetSpec(
        name=name,
        split_scheme=split_scheme,
        version=version,
        download=require_bool(download, name="download"),
        unlabeled=require_bool(unlabeled, name="unlabeled"),
        source_metadata=_validate_wilds_source_metadata(
            source_metadata, dataset_name=name
        ),
    )


def _is_unlabeled_wilds_split(split: str) -> bool:
    return split.endswith("_unlabeled") or split == "extra_unlabeled"


def _validate_wilds_splits(splits: Sequence[str], spec: _WILDSDatasetSpec) -> bool:
    has_unlabeled = any(_is_unlabeled_wilds_split(split) for split in splits)
    has_labeled = any(not _is_unlabeled_wilds_split(split) for split in splits)
    if has_labeled and has_unlabeled:
        raise ValueError(
            "WILDS labeled and unlabeled splits must be loaded in separate "
            "load() calls."
        )
    if spec.unlabeled and has_labeled:
        raise ValueError("unlabeled=True can only be used with WILDS unlabeled splits.")
    return has_unlabeled


def _import_wilds() -> Any:
    try:
        import wilds
    except ImportError as exc:
        raise ImportError(
            "The 'wilds' package is required for wilds: source loading. "
            "Install xylax with the wilds extra."
        ) from exc
    return wilds


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _label_to_int64(label: Any) -> np.int64:
    label_array = _as_numpy(label)
    if label_array.size != 1:
        raise ValueError("WILDS vision classification labels must be scalar values.")
    return np.int64(label_array.reshape(()))


def _metadata_to_int64_dict(
    metadata: Any,
    metadata_fields: tuple[str, ...] | list[str],
) -> dict[str, np.int64]:
    if isinstance(metadata, Mapping):
        return {str(key): _label_to_int64(value) for key, value in metadata.items()}

    metadata_array = _as_numpy(metadata).reshape(-1)
    result: dict[str, np.int64] = {}
    for i, field in enumerate(metadata_fields):
        if i >= metadata_array.shape[0]:
            break
        result[str(field)] = np.int64(metadata_array[i])
    return result


def _fmow_location_id(value: Any, *, public_index: int, raw_index: int) -> str:
    if not isinstance(value, (str, np.str_)) or not value:
        raise ValueError(
            "WILDS FMoW source metadata field 'location_id' is unavailable "
            f"for public index {public_index} (raw row {raw_index}): "
            "'img_path' must be a non-empty string."
        )

    text = str(value)
    posix_path = PurePosixPath(text)
    windows_path = PureWindowsPath(text)
    if len(posix_path.parts) >= 2 and posix_path.parent.name:
        return posix_path.parent.name
    if len(windows_path.parts) >= 2 and windows_path.parent.name:
        return windows_path.parent.name
    raise ValueError(
        "WILDS FMoW source metadata field 'location_id' is unavailable "
        f"for public index {public_index} (raw row {raw_index}): "
        "'img_path' does not contain a sequence directory."
    )


def _fmow_timestamp(value: Any, *, public_index: int, raw_index: int) -> str:
    if not isinstance(value, (str, np.str_)) or not value:
        raise ValueError(
            "WILDS FMoW source metadata field 'timestamp' is unavailable "
            f"for public index {public_index} (raw row {raw_index}): "
            "the source value must be a non-empty string."
        )

    text = str(value)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(
            "WILDS FMoW source metadata field 'timestamp' is invalid "
            f"for public index {public_index} (raw row {raw_index}): "
            "expected an ISO-8601 timestamp."
        ) from exc
    if parsed.utcoffset() is None:
        raise ValueError(
            "WILDS FMoW source metadata field 'timestamp' is invalid "
            f"for public index {public_index} (raw row {raw_index}): "
            "an explicit UTC designator or timezone offset is required."
        )
    return text


def _prepare_fmow_source_metadata(
    dataset: Any,
    requested_fields: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    if not requested_fields:
        return {}

    metadata = getattr(dataset, "metadata", None)
    if (
        metadata is None
        or not hasattr(metadata, "iloc")
        or not hasattr(metadata, "columns")
    ):
        raise ValueError(
            "WILDS FMoW source metadata requires the authoritative raw "
            "metadata table exposed as dataset.metadata."
        )

    full_idxs = getattr(dataset, "full_idxs", None)
    if full_idxs is None:
        raise ValueError(
            "WILDS FMoW source metadata requires the authoritative public-to-raw "
            "dataset.full_idxs mapping."
        )
    public_to_raw = _as_numpy(full_idxs)
    if public_to_raw.ndim != 1 or not np.issubdtype(public_to_raw.dtype, np.integer):
        raise ValueError(
            "WILDS FMoW dataset.full_idxs must be a one-dimensional integer "
            "public-to-raw index mapping."
        )

    try:
        public_size = len(dataset)
        raw_size = len(metadata)
    except TypeError as exc:
        raise ValueError(
            "WILDS FMoW source metadata requires sized public and raw datasets."
        ) from exc
    if len(public_to_raw) != public_size:
        raise ValueError(
            "WILDS FMoW dataset.full_idxs length does not match the public "
            f"dataset size ({len(public_to_raw)} != {public_size})."
        )
    if len(np.unique(public_to_raw)) != len(public_to_raw):
        raise ValueError(
            "WILDS FMoW dataset.full_idxs must map each public index to a "
            "unique raw metadata row."
        )
    if public_to_raw.size and (
        int(public_to_raw.min()) < 0 or int(public_to_raw.max()) >= raw_size
    ):
        raise ValueError(
            "WILDS FMoW dataset.full_idxs contains a raw metadata row outside "
            f"the valid range [0, {raw_size})."
        )

    required_columns = {
        "location_id": "img_path",
        "timestamp": "timestamp",
    }
    columns = set(metadata.columns)
    missing_columns = sorted(
        required_columns[field]
        for field in requested_fields
        if required_columns[field] not in columns
    )
    if missing_columns:
        raise ValueError(
            "WILDS FMoW source metadata is unavailable because the raw metadata "
            f"table is missing column(s): {', '.join(missing_columns)}."
        )

    raw_indices = public_to_raw.astype(np.int64, copy=False)
    rows = metadata.iloc[raw_indices]
    prepared: dict[str, tuple[str, ...]] = {}
    if "location_id" in requested_fields:
        prepared["location_id"] = tuple(
            _fmow_location_id(
                value,
                public_index=public_index,
                raw_index=int(raw_indices[public_index]),
            )
            for public_index, value in enumerate(rows["img_path"].tolist())
        )
    if "timestamp" in requested_fields:
        prepared["timestamp"] = tuple(
            _fmow_timestamp(
                value,
                public_index=public_index,
                raw_index=int(raw_indices[public_index]),
            )
            for public_index, value in enumerate(rows["timestamp"].tolist())
        )
    return prepared


def _is_fmow_timestamp_arg(value: Any) -> bool:
    return getattr(value, "name", None) == "timestamp"


@contextmanager
def _wilds_fmow_datetime_compat(enabled: bool) -> Generator[None, None, None]:
    if not enabled:
        yield
        return

    try:
        import pandas as pd
    except ImportError:
        yield
        return

    original_to_datetime = pd.to_datetime

    def to_datetime_compat(arg: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("format") is not None or not _is_fmow_timestamp_arg(arg):
            return original_to_datetime(arg, *args, **kwargs)

        try:
            return original_to_datetime(arg, *args, **kwargs)
        except ValueError as exc:
            if "match format" not in str(exc):
                raise
            compat_kwargs = dict(kwargs)
            compat_kwargs["format"] = "ISO8601"
            return original_to_datetime(arg, *args, **compat_kwargs)

    pd.to_datetime = to_datetime_compat  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        pd.to_datetime = original_to_datetime


_WILDS_PATH_ENTRY_TYPES = (str, os.PathLike, np.str_)


def _exposes_wilds_disk_paths(dataset: Any, dataset_name: str) -> bool:
    """Return whether the dataset carries on-disk image path information."""
    if getattr(dataset, "image_paths", None) is not None:
        return True
    if getattr(dataset, "_data_dir", None) is not None:
        return True
    if dataset_name == "fmow" and getattr(dataset, "root", None) is not None:
        return True
    input_array = getattr(dataset, "_input_array", None)
    return input_array is not None and any(
        isinstance(entry, _WILDS_PATH_ENTRY_TYPES) for entry in input_array
    )


def _wilds_disk_path_candidates(
    dataset: Any,
    dataset_name: str,
    wilds_index: int,
) -> list[Path]:
    """List on-disk image path candidates for one WILDS public index, in lookup order."""
    candidates: list[Path] = []
    explicit_paths = getattr(dataset, "image_paths", None)
    if explicit_paths is not None and wilds_index < len(explicit_paths):
        candidates.append(Path(explicit_paths[wilds_index]))

    data_dir = getattr(dataset, "_data_dir", None)
    input_array = getattr(dataset, "_input_array", None)

    if dataset_name == "fmow":
        # FMoW image files are numbered by raw metadata row, which WILDS maps from
        # the public index through full_idxs (sequestered rows are dropped).
        full_idxs = getattr(dataset, "full_idxs", None)
        file_index = wilds_index if full_idxs is None else int(full_idxs[wilds_index])
        root = getattr(dataset, "root", None)
        if root is not None:
            candidates.append(Path(root) / f"rgb_img_{file_index}.png")
        if data_dir is not None:
            candidates.append(Path(data_dir) / "images" / f"rgb_img_{file_index}.png")

    if input_array is not None and wilds_index < len(input_array):
        raw_entry = input_array[wilds_index]
        if isinstance(raw_entry, _WILDS_PATH_ENTRY_TYPES):
            entry_str = os.fspath(str(raw_entry))
            candidates.append(Path(entry_str))
            if data_dir is not None:
                base = Path(data_dir)
                if dataset_name == "iwildcam":
                    # Labeled iWildCam keeps images under train/, unlabeled under images/.
                    candidates.append(base / "train" / entry_str)
                    candidates.append(base / "images" / entry_str)
                candidates.append(base / entry_str)
    return candidates


def _extract_disk_table(
    dataset: Any,
    subset: Any,
    *,
    dataset_name: str,
    split: str,
    wilds_indices: np.ndarray,
    include_label: bool,
    metadata_fields: tuple[str, ...],
) -> tuple[tuple[str, ...], np.ndarray | None, list[dict[str, np.int64]]]:
    """Build path, label, and metadata tables directly from WILDS arrays without loading pixels."""
    y_array = getattr(dataset, "y_array", None)
    metadata_array = getattr(dataset, "metadata_array", None)
    if metadata_array is None:
        raise ValueError(
            f"WILDS dataset {dataset_name!r} split {split!r} exposes on-disk image "
            "paths but no metadata_array."
        )
    if include_label and y_array is None:
        raise ValueError(
            f"WILDS dataset {dataset_name!r} split {split!r} exposes on-disk image "
            "paths but no y_array for the requested labels."
        )
    meta_np = _as_numpy(metadata_array)
    if meta_np.ndim != 2:
        raise ValueError(
            f"WILDS dataset {dataset_name!r} split {split!r} metadata_array must be "
            f"2-D, got shape {meta_np.shape}."
        )

    paths: list[str] = []
    for wilds_idx in wilds_indices.tolist():
        candidates = _wilds_disk_path_candidates(dataset, dataset_name, int(wilds_idx))
        resolved = next((c for c in candidates if c.is_file()), None)
        if resolved is None:
            tried = ", ".join(os.fspath(c) for c in candidates) or "none"
            raise FileNotFoundError(
                f"WILDS dataset {dataset_name!r} split {split!r}: no image file for "
                f"WILDS index {int(wilds_idx)} (tried: {tried})."
            )
        paths.append(os.fspath(resolved))

    selected_meta = meta_np[wilds_indices]
    wilds_meta_rows = [
        _metadata_to_int64_dict(selected_meta[i], metadata_fields)
        for i in range(len(wilds_indices))
    ]

    labels_np: np.ndarray | None = None
    if include_label:
        raw_y = _as_numpy(y_array)[wilds_indices]
        labels_np = np.asarray(raw_y, dtype=np.int64).reshape(-1)

    return tuple(paths), labels_np, wilds_meta_rows


class WILDSVisionRecordSource:
    """Picklable, worker-isolated ``RecordSource`` for WILDS vision classification splits.

    Never references ``wilds``, ``torch``, or ``pandas`` objects; spawned Grain workers
    decode image paths via ``xylax.vision.host.decode`` (or read pre-normalized
    in-memory uint8 arrays for synthetic sources).
    """

    def __init__(
        self,
        *,
        dataset_name: str,
        split: str,
        split_scheme: str,
        version: str,
        wilds_indices: np.ndarray,
        metadata_rows: Sequence[Mapping[str, Any]],
        labels: np.ndarray | None = None,
        image_paths: Sequence[str] | None = None,
        images: Sequence[np.ndarray] | None = None,
        max_bytes: int | None = None,
        max_dim: int | None = None,
        max_pixels: int | None = None,
    ) -> None:
        if (image_paths is None) == (images is None):
            raise ValueError(
                "WILDSVisionRecordSource requires exactly one of image_paths or images."
            )
        # Fail at construction, not on the first read inside a worker. In-memory
        # arrays never reach decode, so this is their only max_bytes check.
        _resolve_limits(max_bytes, max_dim, max_pixels)
        self._dataset_name = str(dataset_name)
        self._split = str(split)
        self._split_scheme = str(split_scheme)
        self._version = str(version)
        self._wilds_indices = np.asarray(wilds_indices, dtype=np.int64).copy()
        self._wilds_indices.setflags(write=False)
        self._metadata_rows: tuple[dict[str, Any], ...] = tuple(
            dict(row) for row in metadata_rows
        )
        self._labels: np.ndarray | None = None
        if labels is not None:
            lbl = np.asarray(labels, dtype=np.int64).copy()
            lbl.setflags(write=False)
            self._labels = lbl
        self._image_paths: tuple[str, ...] | None = (
            tuple(str(p) for p in image_paths) if image_paths is not None else None
        )
        self._images: tuple[np.ndarray, ...] | None = None
        if images is not None:
            arrays = tuple(np.ascontiguousarray(img, dtype=np.uint8) for img in images)
            # In-memory arrays skip decode, so the dimension caps are checked once
            # here instead of in every worker read.
            for wilds_index, array in zip(
                self._wilds_indices.tolist(), arrays, strict=True
            ):
                validate_image_dimensions(
                    int(array.shape[1]),
                    int(array.shape[0]),
                    source=f"wilds:{self._dataset_name}:{self._split}[{wilds_index}]",
                    max_dim=max_dim,
                    max_pixels=max_pixels,
                )
            self._images = arrays
        self._max_bytes = max_bytes
        self._max_dim = max_dim
        self._max_pixels = max_pixels
        self._length = len(self._metadata_rows)

    @property
    def is_path_backed(self) -> bool:
        return self._image_paths is not None

    def __len__(self) -> int:
        return self._length

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx = normalize_record_index(index, self._length)
        row = self._metadata_rows[idx]
        out = dict(row)
        if "wilds" in out and isinstance(out["wilds"], Mapping):
            out["wilds"] = dict(out["wilds"])
        if "wilds_source" in out and isinstance(out["wilds_source"], Mapping):
            out["wilds_source"] = dict(out["wilds_source"])
        return out

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, self._length)
        if self._image_paths is not None:
            image = decode_rgb_file(
                self._image_paths[idx],
                max_bytes=self._max_bytes,
                max_dim=self._max_dim,
                max_pixels=self._max_pixels,
            )
        else:
            assert self._images is not None
            image = self._images[idx].copy()

        sample: dict[str, Any] = {
            "image": image,
            "metadata": dict(self.get_record_metadata(idx)),
        }
        if self._labels is not None:
            sample["label"] = np.int64(self._labels[idx])
        return sample

    def provenance(self) -> SourceProvenance:
        return SourceProvenance("verified", self.source_digest())

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "wilds_vision",
            "dataset": self._dataset_name,
            "split": self._split,
            "split_scheme": self._split_scheme,
            "version": self._version,
            "num_examples": self._length,
            "provenance": "verified",
        }

    def record_keys(self) -> frozenset[str]:
        if self._labels is None:
            return frozenset({"image", "metadata"})
        return frozenset({"image", "label", "metadata"})

    def source_digest(self) -> str:
        idx_hash = hashlib.sha256(self._wilds_indices.tobytes()).hexdigest()
        return canonical_config_sha256(
            {
                "kind": "wilds_vision",
                "dataset": self._dataset_name,
                "split": self._split,
                "split_scheme": self._split_scheme,
                "version": self._version,
                "length": self._length,
                "has_labels": self._labels is not None,
                "path_backed": self._image_paths is not None,
                "wilds_indices_sha256": idx_hash,
            }
        )


def _build_split_record_source(
    dataset: Any,
    split: str,
    *,
    spec: _WILDSDatasetSpec,
    include_label: bool,
    source_metadata: dict[str, tuple[str, ...]],
) -> WILDSVisionRecordSource:
    subset = dataset.get_subset(split, transform=None)
    metadata_fields = tuple(getattr(subset, "metadata_fields", ()))
    version = str(getattr(dataset, "version", spec.version or ""))
    split_scheme = str(getattr(dataset, "split_scheme", spec.split_scheme))
    raw_indices = getattr(subset, "indices", None)
    subset_len = len(subset)

    if raw_indices is None:
        wilds_indices = np.arange(subset_len, dtype=np.int64)
    else:
        wilds_indices = _as_numpy(raw_indices).astype(np.int64, copy=False).reshape(-1)

    def _assemble_metadata_row(
        wilds_index: int,
        wilds_meta: dict[str, np.int64],
        path_str: str | None = None,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "dataset": spec.name,
            "split": split,
            "example_id": str(wilds_index),
            "wilds_index": np.int64(wilds_index),
            "split_scheme": split_scheme,
            "version": version,
            "wilds": wilds_meta,
        }
        if path_str is not None:
            row["path"] = path_str
            row["filename"] = os.path.basename(path_str)
        if source_metadata:
            try:
                row["wilds_source"] = {
                    field: source_metadata[field][wilds_index]
                    for field in spec.source_metadata
                }
            except IndexError as exc:
                raise ValueError(
                    f"WILDS subset index {wilds_index} is outside the "
                    "authoritative FMoW source metadata mapping."
                ) from exc
        return row

    if _exposes_wilds_disk_paths(dataset, spec.name):
        image_paths, labels_arr, wilds_meta_rows = _extract_disk_table(
            dataset,
            subset,
            dataset_name=spec.name,
            split=split,
            wilds_indices=wilds_indices,
            include_label=include_label,
            metadata_fields=metadata_fields,
        )
        metadata_rows = [
            _assemble_metadata_row(int(w_idx), meta_dict, path_str=path_str)
            for w_idx, meta_dict, path_str in zip(
                wilds_indices.tolist(), wilds_meta_rows, image_paths
            )
        ]
        return WILDSVisionRecordSource(
            dataset_name=spec.name,
            split=split,
            split_scheme=split_scheme,
            version=version,
            wilds_indices=wilds_indices,
            metadata_rows=metadata_rows,
            labels=labels_arr,
            image_paths=image_paths,
        )

    # Datasets exposing no on-disk paths (synthetic/in-memory WILDS-like datasets):
    # materialize pure NumPy uint8 arrays + metadata in main process so torch/wilds
    # never cross into spawned Grain workers.
    images: list[np.ndarray] = []
    labels_list: list[np.int64] = []
    metadata_rows = []
    for subset_index, item in enumerate(subset):
        if include_label:
            image, label, metadata = item
        else:
            if len(item) == 2:
                image, metadata = item
            elif len(item) == 3:
                image, _label, metadata = item
            else:
                raise ValueError("WILDS unlabeled samples must be 2- or 3-tuples.")

        wilds_index = int(wilds_indices[subset_index])
        decoded_img = decode_rgb_payload(
            _as_numpy(image)
            if not (hasattr(image, "size") and hasattr(image, "convert"))
            else image,
            source=f"wilds:{spec.name}:{split}[{wilds_index}]",
        )
        images.append(decoded_img)
        wilds_meta = _metadata_to_int64_dict(metadata, metadata_fields)
        metadata_rows.append(_assemble_metadata_row(wilds_index, wilds_meta))
        if include_label:
            labels_list.append(_label_to_int64(label))

    labels_arr = np.asarray(labels_list, dtype=np.int64) if include_label else None
    return WILDSVisionRecordSource(
        dataset_name=spec.name,
        split=split,
        split_scheme=split_scheme,
        version=version,
        wilds_indices=wilds_indices,
        metadata_rows=metadata_rows,
        labels=labels_arr,
        images=images,
    )


def load_wilds_vision_splits(
    name: str,
    splits: Sequence[str],
    *,
    split_scheme: str = "official",
    version: str | None = None,
    download: bool = False,
    unlabeled: bool = False,
    source_metadata: Sequence[str] = (),
    data_dir: str | os.PathLike[str] | None = None,
) -> list[WILDSVisionRecordSource]:
    """Load WILDS vision splits in the main process into worker-isolated ``RecordSource``s.

    ``name`` is ``camelyon17``, ``fmow``, ``iwildcam``, or ``rxrx1``, read from (or,
    with ``download=True``, downloaded to) ``source_cache_dir(data_dir, "wilds")``.
    ``version=None`` uses the installed ``wilds`` default, and ``source_metadata``
    adds FMoW ``location_id`` / ``timestamp`` under ``metadata["wilds_source"]``.
    """
    spec = _wilds_spec(
        name,
        split_scheme=split_scheme,
        version=version,
        download=download,
        unlabeled=unlabeled,
        source_metadata=source_metadata,
    )
    uses_unlabeled = _validate_wilds_splits(splits, spec)
    wilds = _import_wilds()

    kwargs: dict[str, Any] = {
        "dataset": spec.name,
        "download": spec.download,
        "split_scheme": spec.split_scheme,
        "root_dir": os.fspath(source_cache_dir(data_dir, "wilds")),
    }
    if spec.version is not None:
        kwargs["version"] = spec.version
    if spec.unlabeled or uses_unlabeled:
        kwargs["unlabeled"] = True

    with _wilds_fmow_datetime_compat(spec.name == "fmow"):
        dataset = wilds.get_dataset(**kwargs)
    include_label = not (spec.unlabeled or uses_unlabeled)
    source_metadata_values = _prepare_fmow_source_metadata(
        dataset,
        spec.source_metadata,
    )
    return [
        _build_split_record_source(
            dataset,
            split,
            spec=spec,
            include_label=include_label,
            source_metadata=source_metadata_values,
        )
        for split in splits
    ]


def load_wilds_uri(
    uri: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[WILDSVisionRecordSource]:
    """Load ``wilds:<name>?download=&split_scheme=&version=&unlabeled=&source_metadata=`` splits."""
    name, options = split_uri_options(uri, _WILDS_PREFIX, allowed=_WILDS_QUERY_PARAMS)
    return load_wilds_vision_splits(
        name,
        splits,
        split_scheme=options.get("split_scheme", "official"),
        version=options.get("version"),
        download=parse_uri_bool(options.get("download", "false"), key="download"),
        unlabeled=parse_uri_bool(options.get("unlabeled", "false"), key="unlabeled"),
        source_metadata=parse_uri_list(
            options["source_metadata"], key="source_metadata"
        )
        if "source_metadata" in options
        else (),
        data_dir=data_dir,
    )


__all__ = [
    "WILDSVisionRecordSource",
    "load_wilds_uri",
    "load_wilds_vision_splits",
]
