"""Strict offline admission of finite inventories into Arrow IPC v2 snapshots (JAX-free)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import copy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, NoReturn

import numpy as np

from justdata.core._storage import (
    INVENTORY_SCHEMA_V2,
    MANIFEST_FILE,
    SUPPORTED_METADATA_DTYPES,
    ArrowRecordStore,
    ArrowRecordWriter,
    StorageError,
    StoreManifest,
    canonical_json_bytes,
    file_sha256,
    verify_store,
)
from justdata.core.protocols import ArraySpec, BatchSchema, SourceProvenance

_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}\Z")
_REPORT_FILE = "report.json"


@dataclass(frozen=True)
class InventoryAsset:
    """A local file whose complete bytes must match the supplied SHA-256."""

    path: str | os.PathLike[str]
    sha256: str


@dataclass(frozen=True)
class InventoryRecord:
    """An expected record with a globally unique ID and JSON-compatible metadata."""

    record_id: str
    assets: Mapping[str, InventoryAsset] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InventorySource:
    """Resolved splits and a reader accepting ``(verified_bytes, metadata)``.

    ``adapter=None`` means the reader already returns the canonical record schema.
    The optional ``validate`` callback receives the validated record and must raise
    on invalid data (returning ``None``).
    """

    splits: Mapping[str, Sequence[InventoryRecord]]
    reader: Callable[[Mapping[str, bytes], Mapping[str, Any]], dict[str, Any]]
    adapter: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    validate: Callable[[dict[str, Any]], None] | None = None


@dataclass(frozen=True)
class InventoryFilter:
    """Named post-decode selection filter applied during inventory admission."""

    name: str
    version: str
    predicate: Callable[[dict[str, Any]], bool]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("InventoryFilter.name must be a non-empty string.")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("InventoryFilter.version must be a non-empty string.")
        if not callable(self.predicate):
            raise TypeError("InventoryFilter.predicate must be callable.")

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version}


class InventoryLoadError(ValueError):
    """An attributable admission or snapshot-loading failure.

    ``issue`` carries a machine-readable ``code`` and attribution context;
    ``report`` holds a detached partial progress snapshot.
    """

    def __init__(self, issue: Mapping[str, Any], report: Mapping[str, Any]) -> None:
        self.issue: dict[str, Any] = copy.deepcopy(dict(issue))
        self.report: dict[str, Any] = copy.deepcopy(dict(report))
        super().__init__(f"{self.issue['code']}: {self.issue['message']}")

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy({"issue": self.issue, "report": self.report})


@dataclass(frozen=True)
class AdmittedInventory:
    """Immutable, SHA-256-verified Arrow IPC v2 snapshot implementing ``RecordSource``."""

    path: Path
    report: dict[str, Any]
    manifest: dict[str, Any]
    schema: BatchSchema
    mmap: bool = True
    _store: ArrowRecordStore | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __getstate__(
        self,
    ) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], bool]:
        # Serialize schema as plain dicts so spawn workers never pickle MappingProxyType.
        return (
            self.path,
            self.report,
            self.manifest,
            self.schema.to_dict(),
            self.mmap,
        )

    def __setstate__(
        self,
        state: tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], bool],
    ) -> None:
        path, report, manifest, schema_dict, mmap = state
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "report", report)
        object.__setattr__(self, "manifest", manifest)
        object.__setattr__(self, "schema", BatchSchema.from_dict(schema_dict))
        object.__setattr__(self, "mmap", mmap)
        object.__setattr__(self, "_store", None)

    def _get_store(self) -> ArrowRecordStore:
        store = self._store
        if store is None:
            parsed_manifest = StoreManifest.from_dict(self.manifest, path=self.path)
            store = ArrowRecordStore(self.path, parsed_manifest, mmap=self.mmap)
            object.__setattr__(self, "_store", store)
        return store

    def __len__(self) -> int:
        return int(self.manifest["count"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._get_store()[index]

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        return self._get_store().get_record_metadata(index)

    def source_digest(self) -> str:
        """Return the SHA-256 hex digest of the canonical snapshot manifest."""
        return hashlib.sha256(canonical_json_bytes(self.manifest)).hexdigest()

    def provenance(self) -> SourceProvenance:
        return SourceProvenance("verified", self.source_digest())

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "admitted_inventory",
            "inventory_id": self.report.get("inventory_id"),
            "num_examples": len(self),
            "provenance": "verified",
        }

    def record_keys(self) -> frozenset[str]:
        keys = {str(col["path"][0]) for col in self.manifest["columns"]}
        if self.manifest["metadata_columns"]:
            keys.add("metadata")
        return frozenset(keys)

    def metadata_column_paths(self) -> dict[str, tuple[str, ...]]:
        """Read metadata column paths from the cached manifest without opening files."""
        return {
            str(col["id"]): tuple(col["path"])
            for col in self.manifest["metadata_columns"]
        }

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[Any]:
        return self._get_store().iter_metadata_batches(columns)

    def release_handles(self) -> None:
        """Close lazily opened Arrow IPC handles; the snapshot stays readable."""
        store = self._store
        if store is not None:
            store.release_handles()

    def close(self) -> None:
        """Close any lazily opened Arrow IPC handles."""
        store = self._store
        if store is not None:
            store.close()
            object.__setattr__(self, "_store", None)

    def __enter__(self) -> AdmittedInventory:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _fail(
    report: dict[str, Any],
    code: str,
    message: str,
    *,
    cause: BaseException | None = None,
    context: Mapping[str, Any] | None = None,
    **extra: Any,
) -> NoReturn:
    issue: dict[str, Any] = {"code": code, "message": message}
    if context is not None:
        issue.update(context)
    issue.update(extra)
    report["complete"] = False
    failures = report.get("failures", [])
    report["failures"] = [*(failures if isinstance(failures, list) else []), issue]
    raise InventoryLoadError(issue, report) from cause


def _normalize_output_signature(
    output_signature: Mapping[str, Any] | BatchSchema,
) -> BatchSchema:
    if isinstance(output_signature, BatchSchema):
        raw_fields: dict[str, ArraySpec | BatchSchema] = dict(output_signature.fields)
    elif isinstance(output_signature, Mapping):
        if not output_signature:
            raise ValueError("output_signature must not be empty.")
        raw_fields = dict(BatchSchema.from_dict(output_signature).fields)
    else:
        raise TypeError("output_signature must be a mapping or BatchSchema.")

    meta_entry = raw_fields.get("metadata")
    if meta_entry is None:
        meta_fields: dict[str, ArraySpec | BatchSchema] = {}
    elif isinstance(meta_entry, BatchSchema):
        meta_fields = dict(meta_entry.fields)
    else:
        raise ValueError("metadata in output_signature must be a nested BatchSchema.")

    example_id_spec = meta_fields.get("example_id")
    if example_id_spec is None:
        meta_fields["example_id"] = ArraySpec((), "string")
    elif example_id_spec != ArraySpec((), "string"):
        raise ValueError(
            "metadata.example_id must be a scalar string ArraySpec((), 'string')."
        )
    raw_fields["metadata"] = BatchSchema(meta_fields)
    schema = BatchSchema(raw_fields)

    for path, spec in schema.to_leaves():
        if path[0] == "metadata":
            if spec.shape != ():
                raise ValueError(
                    f"Metadata leaf {path!r} must be scalar with shape=(); got {spec.shape!r}."
                )
            if spec.dtype not in SUPPORTED_METADATA_DTYPES:
                raise ValueError(
                    f"Metadata leaf {path!r} has unsupported dtype {spec.dtype!r}; "
                    f"supported: {', '.join(sorted(SUPPORTED_METADATA_DTYPES))}."
                )
        elif spec.dtype == "string":
            raise ValueError(
                f"Non-metadata leaf {path!r} cannot use dtype='string'; "
                "store strings under metadata."
            )
    return schema


def _schema_from_manifest(manifest: StoreManifest) -> BatchSchema:
    leaves: list[tuple[tuple[str, ...], ArraySpec]] = []
    for col in manifest.columns:
        leaves.append((col.path, ArraySpec(col.shape, col.dtype)))
    for meta_col in manifest.metadata_columns:
        leaves.append((("metadata", *meta_col.path), ArraySpec((), meta_col.dtype)))
    return BatchSchema.from_leaves(leaves)


def _normalize_selection(
    selection: InventoryFilter | Sequence[InventoryFilter] | None,
) -> tuple[InventoryFilter, ...]:
    if selection is None:
        return ()
    if isinstance(selection, InventoryFilter):
        return (selection,)
    if isinstance(selection, (str, bytes)) or not isinstance(selection, Sequence):
        raise TypeError(
            "selection must be an InventoryFilter, sequence of InventoryFilter, or None."
        )
    filters = tuple(selection)
    seen_names: set[str] = set()
    for item in filters:
        if not isinstance(item, InventoryFilter):
            raise TypeError(
                "Every selection filter must be an InventoryFilter; "
                f"got {type(item).__name__}."
            )
        if item.name in seen_names:
            raise ValueError(
                f"Duplicate InventoryFilter name {item.name!r} in selection."
            )
        seen_names.add(item.name)
    return filters


def _with_identity(sample: Any, record_id: str) -> dict[str, Any]:
    if not isinstance(sample, Mapping):
        raise ValueError("A reader or adapter must return one sample dictionary.")
    metadata = sample.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("Sample metadata must be a dictionary.")
    if "example_id" in metadata:
        raw_id = metadata["example_id"]
        if isinstance(raw_id, np.ndarray) and raw_id.ndim == 0:
            raw_id = raw_id.item()
        if isinstance(raw_id, np.str_):
            raw_id = str(raw_id)
        if not isinstance(raw_id, str) or raw_id != record_id:
            raise ValueError("metadata.example_id conflicts with the inventory ID.")
    return dict(sample) | {"metadata": dict(metadata) | {"example_id": record_id}}


def _validate_metadata_scalar(
    value: Any, spec: ArraySpec, path: tuple[str, ...]
) -> Any:
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise ValueError(
                f"Metadata leaf {path!r} expects scalar {spec}, got shape {value.shape}."
            )
        value = value.item()

    if spec.dtype == "string":
        if isinstance(value, np.str_):
            value = str(value)
        if not isinstance(value, str):
            raise ValueError(
                f"Metadata leaf {path!r} expects string, got {type(value).__name__}."
            )
        return value

    if spec.dtype == "bool":
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"Metadata leaf {path!r} expects bool, got {type(value).__name__}."
            )
        return bool(value)

    if spec.dtype in {"uint8", "uint16", "int16", "int32", "int64"}:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError(
                f"Metadata leaf {path!r} expects {spec.dtype}, got {type(value).__name__}."
            )
        if isinstance(value, np.integer) and value.dtype.name != spec.dtype:
            raise ValueError(
                f"Metadata leaf {path!r} expects {spec.dtype}, got {value.dtype.name}."
            )
        iv = int(value)
        info = np.iinfo(spec.dtype)
        if iv < int(info.min) or iv > int(info.max):
            raise ValueError(
                f"Metadata leaf {path!r} value {iv} is out of range for {spec.dtype}."
            )
        return iv

    if spec.dtype in {"float16", "float32", "float64"}:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (float, np.floating)
        ):
            raise ValueError(
                f"Metadata leaf {path!r} expects {spec.dtype}, got {type(value).__name__}."
            )
        if isinstance(value, np.floating) and value.dtype.name != spec.dtype:
            raise ValueError(
                f"Metadata leaf {path!r} expects {spec.dtype}, got {value.dtype.name}."
            )
        return float(value)

    raise ValueError(f"Unsupported metadata dtype {spec.dtype!r} at {path!r}.")


def _validate_sample_node(
    sample: Any,
    schema: BatchSchema,
    prefix: tuple[str, ...],
) -> dict[str, Any]:
    if not isinstance(sample, Mapping):
        raise ValueError(
            f"Expected mapping at {prefix!r}, got {type(sample).__name__}."
        )
    expected_keys = set(schema.fields.keys())
    actual_keys = set(sample.keys())
    if actual_keys != expected_keys:
        raise ValueError(
            f"Structure mismatch at {prefix!r}: expected keys {sorted(expected_keys)}, "
            f"got {sorted(actual_keys)}."
        )
    validated: dict[str, Any] = {}
    for key in sorted(schema.fields):
        child_spec = schema.fields[key]
        child_val = sample[key]
        child_path = (*prefix, key)
        if isinstance(child_spec, BatchSchema):
            validated[key] = _validate_sample_node(child_val, child_spec, child_path)
        elif child_path[0] == "metadata":
            validated[key] = _validate_metadata_scalar(
                child_val, child_spec, child_path
            )
        else:
            if isinstance(child_val, (str, bytes)):
                raise ValueError(
                    f"Expected {child_spec} at {child_path!r}, got {type(child_val).__name__}."
                )
            arr = np.asarray(child_val)
            actual_dtype = arr.dtype.newbyteorder("=").name
            if actual_dtype != child_spec.dtype:
                raise ValueError(
                    f"Expected {child_spec} at {child_path!r}, got dtype {actual_dtype}."
                )
            if arr.ndim != len(child_spec.shape):
                raise ValueError(
                    f"Expected {child_spec} at {child_path!r}, got shape {arr.shape}."
                )
            for actual_dim, expected_dim in zip(
                arr.shape, child_spec.shape, strict=True
            ):
                if expected_dim is not None and actual_dim != expected_dim:
                    raise ValueError(
                        f"Expected {child_spec} at {child_path!r}, got shape {arr.shape}."
                    )
            validated[key] = np.array(arr, copy=True)
    return validated


def _preflight(
    sources: Mapping[str, InventorySource],
    splits_info: Mapping[str, Sequence[str]],
    report: dict[str, Any],
) -> list[tuple[InventorySource, dict[str, Any], list[InventoryRecord]]]:
    if (
        not isinstance(sources, Mapping)
        or not isinstance(splits_info, Mapping)
        or not splits_info
    ):
        _fail(
            report,
            "invalid_declaration",
            "sources and nonempty splits_info must be mappings.",
        )

    plans: list[tuple[InventorySource, dict[str, Any], list[InventoryRecord]]] = []
    seen_ids: set[str] = set()
    for name, splits in splits_info.items():
        source_ctx = {"source": str(name)}
        if not isinstance(name, str) or not name:
            _fail(
                report,
                "invalid_declaration",
                "Source names must be nonempty strings.",
                context=source_ctx,
            )
        if name not in sources:
            _fail(
                report,
                "missing_source",
                "Requested source is unavailable.",
                context=source_ctx,
            )
        if not isinstance(splits, (list, tuple)) or not splits:
            _fail(
                report,
                "invalid_splits",
                "Declare a nonempty list of required splits.",
                context=source_ctx,
            )
        if any(not isinstance(s, str) or not s for s in splits) or len(
            set(splits)
        ) != len(splits):
            _fail(
                report,
                "invalid_splits",
                "Split names must be unique nonempty strings.",
                context=source_ctx,
            )
        source = sources[name]
        if not isinstance(source, InventorySource) or not isinstance(
            source.splits, Mapping
        ):
            _fail(
                report,
                "invalid_declaration",
                "Expected an InventorySource with explicit splits.",
                context=source_ctx,
            )
        if not callable(source.reader) or (
            source.validate is not None and not callable(source.validate)
        ):
            _fail(
                report,
                "invalid_declaration",
                "Reader and validator must be callable.",
                context=source_ctx,
            )
        if source.adapter is not None and not callable(source.adapter):
            _fail(
                report,
                "invalid_declaration",
                "InventorySource.adapter must be callable or None in v2.0.",
                context=source_ctx,
            )
        for split in splits:
            split_context = {"source": name, "split": split}
            if split not in source.splits:
                _fail(
                    report,
                    "missing_split",
                    "Requested split is not declared.",
                    context=split_context,
                )
            records = source.splits[split]
            if not isinstance(records, (list, tuple)):
                _fail(
                    report,
                    "invalid_declaration",
                    "Split records must be a finite list or tuple.",
                    context=split_context,
                )
            group: dict[str, Any] = {
                **split_context,
                "requested_ids": [],
                "retained_ids": [],
                "excluded_ids": [],
                "requested_count": len(records),
                "retained_count": 0,
                "excluded_count": 0,
            }
            report["splits"].append(group)
            frozen_records: list[InventoryRecord] = []
            for record in records:
                if (
                    not isinstance(record, InventoryRecord)
                    or not isinstance(record.record_id, str)
                    or not record.record_id
                ):
                    _fail(
                        report,
                        "invalid_record",
                        "Expected an InventoryRecord with a nonempty string ID.",
                        context=split_context,
                    )
                record_context = {**split_context, "record_id": record.record_id}
                if record.record_id in seen_ids:
                    _fail(
                        report,
                        "duplicate_id",
                        "Record IDs must be unique across the requested inventory.",
                        context=record_context,
                    )
                seen_ids.add(record.record_id)
                group["requested_ids"].append(record.record_id)
                report["requested_count"] += 1
                try:
                    if not isinstance(record.metadata, Mapping) or not isinstance(
                        record.assets, Mapping
                    ):
                        raise ValueError("Record metadata and assets must be mappings.")
                    metadata = json.loads(canonical_json_bytes(dict(record.metadata)))
                    assets: dict[str, InventoryAsset] = {}
                    for role, asset in record.assets.items():
                        if (
                            not isinstance(role, str)
                            or not role
                            or not isinstance(asset, InventoryAsset)
                        ):
                            raise ValueError(
                                "Assets need nonempty string roles and InventoryAsset values."
                            )
                        if not isinstance(
                            asset.sha256, str
                        ) or not _SHA256_RE.fullmatch(asset.sha256):
                            raise ValueError(
                                "Each asset requires a full SHA-256 hexadecimal digest."
                            )
                        assets[role] = InventoryAsset(
                            os.fspath(Path(asset.path).absolute()),
                            asset.sha256.lower(),
                        )
                except (TypeError, ValueError) as exc:
                    _fail(
                        report,
                        "invalid_record",
                        str(exc),
                        cause=exc,
                        context=record_context,
                    )
                frozen_records.append(
                    InventoryRecord(record.record_id, assets, metadata)
                )
            plans.append((source, group, frozen_records))
    return plans


def _check_report(report: Mapping[str, Any], *, complete: bool = True) -> list[str]:
    if (
        report.get("schema") != INVENTORY_SCHEMA_V2
        or report.get("complete") is not complete
        or report.get("failures") != []
    ):
        raise ValueError("Snapshot report is incomplete or unsupported.")

    requested: list[str] = []
    retained: list[str] = []
    excluded: list[str] = []
    expected_evidence: list[tuple[str, str, str, str]] = []
    seen_splits: set[tuple[str, str]] = set()
    for group in report["splits"]:
        split_key = (group["source"], group["split"])
        if split_key in seen_splits:
            raise ValueError("Duplicate source/split declaration.")
        seen_splits.add(split_key)
        ids = group["requested_ids"]
        kept, dropped = group["retained_ids"], group["excluded_ids"]
        kept_set, dropped_set = set(kept), set(dropped)
        if kept_set & dropped_set or set(ids) != kept_set | dropped_set:
            raise ValueError("Requested identities do not reconcile.")
        for status, values in (
            ("requested", ids),
            ("retained", kept),
            ("excluded", dropped),
        ):
            if group[f"{status}_count"] != len(values) or len(values) != len(
                set(values)
            ):
                raise ValueError("Split counts or identities do not reconcile.")
        if [v for v in ids if v in kept_set] != kept or [
            v for v in ids if v in dropped_set
        ] != dropped:
            raise ValueError("Selection changed record order.")
        requested.extend(ids)
        retained.extend(kept)
        excluded.extend(dropped)
        expected_evidence.extend(
            (*split_key, value, "retained" if value in kept_set else "excluded")
            for value in ids
        )

    if len(requested) != len(set(requested)):
        raise ValueError("Duplicate inventory identities.")
    for status, values in (
        ("requested", requested),
        ("retained", retained),
        ("excluded", excluded),
    ):
        if report[f"{status}_count"] != len(values):
            raise ValueError("Inventory counts do not reconcile.")

    actual_evidence = [
        (r["source"], r["split"], r["record_id"], r["disposition"])
        for r in report["records"]
    ]
    if actual_evidence != expected_evidence:
        raise ValueError("Inventory evidence is incomplete.")

    selection = report.get("selection")
    excluded_entries = report.get("excluded", [])
    excluded_counts = report.get("excluded_counts", {})
    if excluded and selection is None:
        raise ValueError("Excluded records require a declared selection.")
    if len(excluded_entries) != len(excluded):
        raise ValueError("Excluded entry list does not match excluded_count.")
    if selection is not None:
        if not isinstance(selection, Mapping) or selection.get(
            "inventory_id"
        ) != report.get("inventory_id"):
            raise ValueError("Selection is not bound to the input inventory.")
        declared_filters = selection.get("filters")
        if not isinstance(declared_filters, list) or not declared_filters:
            raise ValueError("Selection must declare a non-empty filter list.")
        declared_names = [f["name"] for f in declared_filters]
        if set(excluded_counts.keys()) != set(declared_names):
            raise ValueError("excluded_counts keys do not match declared filters.")
        if sum(excluded_counts.values()) != len(excluded):
            raise ValueError("excluded_counts sum does not match excluded_count.")
        counted: dict[str, int] = {name: 0 for name in declared_names}
        for entry in excluded_entries:
            by = entry.get("excluded_by")
            if by not in counted:
                raise ValueError(f"Unknown excluded_by filter {by!r}.")
            counted[by] += 1
        if counted != excluded_counts:
            raise ValueError("excluded entries do not match excluded_counts.")
    elif excluded_counts:
        raise ValueError("excluded_counts must be empty when no selection is declared.")
    return retained


def admit_inventory(
    sources: Mapping[str, InventorySource],
    splits_info: Mapping[str, Sequence[str]],
    *,
    inventory_id: str,
    snapshot_dir: str | os.PathLike[str],
    output_signature: Mapping[str, Any] | BatchSchema,
    selection: InventoryFilter | Sequence[InventoryFilter] | None = None,
) -> AdmittedInventory:
    """Validate all requested records and publish an atomic Arrow IPC v2 snapshot."""
    report: dict[str, Any] = {
        "schema": INVENTORY_SCHEMA_V2,
        "inventory_id": inventory_id if isinstance(inventory_id, str) else None,
        "complete": False,
        "selection": None,
        "excluded_counts": {},
        "excluded": [],
        "requested_count": 0,
        "retained_count": 0,
        "excluded_count": 0,
        "splits": [],
        "records": [],
        "failures": [],
    }
    if not isinstance(inventory_id, str) or not inventory_id:
        _fail(
            report,
            "invalid_declaration",
            "inventory_id must be a nonempty string.",
        )

    try:
        filters = _normalize_selection(selection)
    except (TypeError, ValueError) as exc:
        _fail(report, "invalid_declaration", str(exc), cause=exc)

    if filters:
        report["selection"] = {
            "inventory_id": inventory_id,
            "filters": [flt.to_dict() for flt in filters],
        }
        report["excluded_counts"] = {flt.name: 0 for flt in filters}

    try:
        schema = _normalize_output_signature(output_signature)
    except (TypeError, ValueError) as exc:
        _fail(report, "invalid_schema", str(exc), cause=exc)

    plans = _preflight(sources, splits_info, report)

    try:
        path = Path(snapshot_dir).absolute()
    except (TypeError, ValueError) as exc:
        _fail(report, "invalid_declaration", str(exc), cause=exc)

    if path.exists() or path.is_symlink():
        _fail(
            report,
            "snapshot_exists",
            f"Snapshot directory already exists: {path}",
            path=os.fspath(path),
        )

    try:
        with ArrowRecordWriter(
            path,
            schema=INVENTORY_SCHEMA_V2,
            schema_spec=schema,
            reject_if_exists=True,
        ) as writer:
            for source, group, records in plans:
                for record in records:
                    context = {
                        "source": group["source"],
                        "split": group["split"],
                        "record_id": record.record_id,
                    }
                    payloads: dict[str, bytes] = {}
                    evidence: list[dict[str, Any]] = []
                    for role, asset in record.assets.items():
                        asset_context = {
                            **context,
                            "asset": role,
                            "path": os.fspath(asset.path),
                        }
                        try:
                            payload = Path(asset.path).read_bytes()
                        except OSError as exc:
                            _fail(
                                report,
                                "asset_read",
                                str(exc),
                                cause=exc,
                                context=asset_context,
                            )
                        actual = hashlib.sha256(payload).hexdigest()
                        if actual != asset.sha256:
                            _fail(
                                report,
                                "digest_mismatch",
                                "Source bytes do not match the expected SHA-256.",
                                context=asset_context,
                                expected=asset.sha256,
                                actual=actual,
                            )
                        payloads[role] = payload
                        evidence.append(
                            {
                                "role": role,
                                "path": os.fspath(asset.path),
                                "sha256": actual,
                                "size_bytes": len(payload),
                            }
                        )

                    try:
                        sample = source.reader(payloads, copy.deepcopy(record.metadata))
                    except Exception as exc:
                        _fail(
                            report,
                            "reader_failed",
                            str(exc),
                            cause=exc,
                            context=context,
                        )

                    try:
                        sample = _with_identity(sample, record.record_id)
                    except Exception as exc:
                        _fail(
                            report,
                            "invalid_record",
                            str(exc),
                            cause=exc,
                            context=context,
                        )

                    if source.adapter is not None:
                        try:
                            sample = source.adapter(sample)
                        except Exception as exc:
                            _fail(
                                report,
                                "adapter_failed",
                                str(exc),
                                cause=exc,
                                context=context,
                            )

                    try:
                        if source.adapter is not None:
                            sample = _with_identity(sample, record.record_id)
                        sample = _validate_sample_node(sample, schema, ())
                        if source.validate is not None:
                            validation_copy = copy.deepcopy(sample)
                            if source.validate(validation_copy) is not None:
                                raise ValueError(
                                    "Validators must return None and raise on invalid data."
                                )
                            del validation_copy
                    except Exception as exc:
                        _fail(
                            report,
                            "invalid_record",
                            str(exc),
                            cause=exc,
                            context=context,
                        )

                    excluded_by: str | None = None
                    for flt in filters:
                        try:
                            decision = flt.predicate(copy.deepcopy(sample))
                            if not isinstance(decision, (bool, np.bool_)):
                                raise ValueError(
                                    "Selection filter predicate must return a scalar boolean."
                                )
                            keep = bool(decision)
                        except Exception as exc:
                            _fail(
                                report,
                                "filter_failed",
                                str(exc),
                                cause=exc,
                                context=context,
                                filter=flt.name,
                            )
                        if not keep:
                            excluded_by = flt.name
                            break

                    if excluded_by is None:
                        disposition = "retained"
                        writer.write(sample)
                    else:
                        disposition = "excluded"
                        report["excluded_counts"][excluded_by] += 1
                        report["excluded"].append(
                            {
                                "source": group["source"],
                                "split": group["split"],
                                "record_id": record.record_id,
                                "excluded_by": excluded_by,
                            }
                        )

                    group[f"{disposition}_ids"].append(record.record_id)
                    group[f"{disposition}_count"] += 1
                    report[f"{disposition}_count"] += 1
                    record_entry: dict[str, Any] = {
                        **context,
                        "disposition": disposition,
                        "assets": evidence,
                        "metadata": record.metadata,
                    }
                    if excluded_by is not None:
                        record_entry["excluded_by"] = excluded_by
                    report["records"].append(record_entry)
                    del payloads, sample

            summary = writer.finish_records()
            report["snapshot"] = {
                "records.arrow": summary.records_sha256,
                "metadata.arrow": summary.metadata_sha256,
            }
            report["complete"] = True
            _check_report(report, complete=True)
            report_sha256 = writer.write_extra_json(_REPORT_FILE, report)
            writer.commit(fingerprint=report_sha256)
    except InventoryLoadError:
        raise
    except StorageError as exc:
        code = "snapshot_exists" if exc.code == "snapshot_exists" else "snapshot_io"
        _fail(report, code, exc.message, cause=exc, path=os.fspath(path))
    except Exception as exc:
        _fail(report, "snapshot_io", str(exc), cause=exc, path=os.fspath(path))

    return open_inventory(path, mmap=True, verify_sha256=True)


def _verify_metadata_identities(
    store: ArrowRecordStore,
    expected_ids: list[str],
) -> None:
    if len(store) != len(expected_ids):
        raise ValueError("Snapshot row count does not match the admission report.")
    if not expected_ids:
        return
    id_col = store.get_metadata_column("example_id").to_pylist()
    if id_col != expected_ids:
        raise ValueError("Snapshot identities do not match the admission report.")


def open_inventory(
    snapshot_dir: str | os.PathLike[str],
    *,
    mmap: bool = True,
    verify_sha256: bool = True,
) -> AdmittedInventory:
    """Verify an Arrow IPC v2 inventory snapshot in the main process and open lazily."""
    if not isinstance(mmap, bool):
        raise TypeError("mmap must be a boolean.")
    if not isinstance(verify_sha256, bool):
        raise TypeError("verify_sha256 must be a boolean.")

    report: dict[str, Any] = {
        "schema": INVENTORY_SCHEMA_V2,
        "complete": False,
        "failures": [],
    }
    path: Path | None = None
    try:
        path = Path(snapshot_dir).absolute()
        try:
            manifest = verify_store(
                path,
                expected_schema=INVENTORY_SCHEMA_V2,
                verify_sha256=verify_sha256,
            )
        except StorageError as exc:
            if exc.code == "unsupported_v1_format":
                _fail(
                    report,
                    "unsupported_v1_format",
                    exc.message,
                    cause=exc,
                    path=os.fspath(path),
                )
            if exc.code == "corrupt_artifact" and "expected_sha256" in exc.details:
                _fail(
                    report,
                    "snapshot_digest_mismatch",
                    exc.message,
                    cause=exc,
                    path=exc.path or os.fspath(path),
                    expected=exc.details["expected_sha256"],
                    actual=exc.details["actual_sha256"],
                )
            _fail(
                report,
                "invalid_snapshot",
                exc.message,
                cause=exc,
                path=exc.path or os.fspath(path),
            )

        report_path = path / _REPORT_FILE
        if not report_path.is_file():
            raise ValueError(f"Snapshot is missing {_REPORT_FILE}.")
        if not manifest.fingerprint:
            _fail(
                report,
                "invalid_snapshot",
                f"Snapshot manifest has an empty fingerprint binding {_REPORT_FILE}.",
                path=os.fspath(path / MANIFEST_FILE),
            )
        if verify_sha256:
            actual_report_sha = file_sha256(report_path)
            if actual_report_sha != manifest.fingerprint:
                _fail(
                    report,
                    "snapshot_digest_mismatch",
                    "Snapshot report.json digest mismatch.",
                    path=os.fspath(report_path),
                    expected=manifest.fingerprint,
                    actual=actual_report_sha,
                )

        loaded_report = json.loads(report_path.read_bytes())
        expected_ids = _check_report(loaded_report, complete=True)
        if loaded_report.get("snapshot") != {
            "records.arrow": manifest.records_sha256,
            "metadata.arrow": manifest.metadata_sha256,
        }:
            raise ValueError("Report snapshot digests do not match the manifest.")

        schema = _schema_from_manifest(manifest)
        store = ArrowRecordStore(path, manifest, mmap=mmap)
        try:
            _verify_metadata_identities(store, expected_ids)
        finally:
            store.close()

        return AdmittedInventory(
            path=path,
            report=loaded_report,
            manifest=manifest.to_dict(),
            schema=schema,
            mmap=mmap,
        )
    except InventoryLoadError:
        raise
    except Exception as exc:
        _fail(
            report if isinstance(report, dict) else {},
            "invalid_snapshot",
            str(exc),
            cause=exc,
            path=os.fspath(path) if path is not None else None,
        )


def manifest_digest(admitted: AdmittedInventory) -> str:
    """Return the SHA-256 hex digest of an admitted snapshot's ``manifest.json``."""
    return file_sha256(admitted.path / MANIFEST_FILE)


__all__ = [
    "AdmittedInventory",
    "InventoryAsset",
    "InventoryFilter",
    "InventoryLoadError",
    "InventoryRecord",
    "InventorySource",
    "admit_inventory",
    "manifest_digest",
    "open_inventory",
]
