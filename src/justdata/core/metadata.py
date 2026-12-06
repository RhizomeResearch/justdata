"""Metadata projection, hashing, and main-process JSONL sidecar tracking."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Literal, get_args

MetadataMode = Literal["full", "numeric_only", "none"]
VALID_METADATA_MODES: frozenset[str] = frozenset(get_args(MetadataMode))
SidecarPolicy = Literal["resume", "create", "overwrite"]


def python_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "tolist"):
        return python_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [python_value(child) for child in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def get_metadata_value(sample: dict, key: str) -> Any | None:
    metadata = sample.get("metadata")
    if isinstance(metadata, dict) and key in metadata:
        return metadata[key]
    return sample.get(key)


def _is_numeric_metadata_value(value: Any) -> bool:
    if hasattr(value, "dtype"):
        kind = getattr(value.dtype, "kind", None)
        if kind is not None:
            return kind in {"b", "i", "u", "f", "c"}
        return False
    return isinstance(value, (bool, int, float, complex))


def numeric_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    numeric = {}
    for key, value in metadata.items():
        if isinstance(value, Mapping):
            child = numeric_metadata(value)
            if child:
                numeric[key] = child
        elif _is_numeric_metadata_value(value):
            numeric[key] = value
    return numeric


def apply_metadata_mode(
    sample: dict,
    metadata_mode: MetadataMode,
) -> dict:
    if metadata_mode == "full" or "metadata" not in sample:
        return sample

    result = dict(sample)
    if metadata_mode == "none":
        result.pop("metadata", None)
        return result

    metadata = result.get("metadata")
    if isinstance(metadata, Mapping):
        metadata = numeric_metadata(metadata)
        if metadata:
            result["metadata"] = metadata
        else:
            result.pop("metadata", None)
    return result


def json_value(value: Any) -> Any:
    value = python_value(value)
    if isinstance(value, Mapping):
        return {str(key): json_value(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(child) for child in value]
    return value


def stable_int64_hash(value: Any) -> int:
    """Return a process-stable non-negative int64 hash for metadata ids."""
    value = python_value(value)
    if value is None:
        value = ""
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) & ((1 << 63) - 1)


def _sidecar_example_id(metadata: Mapping[str, Any]) -> int:
    composite_values = [
        python_value(metadata.get(key)) for key in ("dataset", "split", "clip_id")
    ]
    if all(value is not None for value in composite_values):
        return stable_int64_hash(
            f"{composite_values[0]}::{composite_values[1]}::{composite_values[2]}"
        )

    value = python_value(metadata.get("example_id"))
    if isinstance(value, int) and not isinstance(value, bool):
        if not 0 <= value < 2**63:
            raise ValueError("Sidecar example_id must fit in a non-negative int64.")
        return value
    if isinstance(value, str):
        return stable_int64_hash(value)
    raise ValueError(
        "Sidecar metadata requires either non-null 'dataset', 'split', and "
        "'clip_id' fields or an integer/string 'example_id'."
    )


def derive_row_id(
    raw_metadata: Mapping[str, Any] | None,
    global_record_index: int,
) -> int:
    """Derive a stable int64 row ID from record metadata, falling back to ``global_record_index``."""
    if isinstance(raw_metadata, Mapping):
        existing = raw_metadata.get("row_id")
        if isinstance(existing, Integral) and not isinstance(existing, bool):
            return int(existing)
        # Normalize exactly as _sidecar_example_id does, so worker and sidecar IDs agree.
        composite_values = [
            python_value(raw_metadata.get(k)) for k in ("dataset", "split", "clip_id")
        ]
        if all(value is not None for value in composite_values):
            return stable_int64_hash(
                f"{composite_values[0]}::{composite_values[1]}::{composite_values[2]}"
            )
        example_id = python_value(raw_metadata.get("example_id"))
        if example_id is not None:
            if isinstance(example_id, int) and not isinstance(example_id, bool):
                if 0 <= example_id < (1 << 63):
                    return example_id
            return stable_int64_hash(example_id)
    return int(global_record_index)


def combined_view_metadata(
    view_descriptors: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Collapse ``PipelinePlan.view_descriptors`` into one canonical sidecar view dict."""
    if not view_descriptors:
        return None
    if len(view_descriptors) == 1:
        single = dict(view_descriptors[0])
        return single or None
    return {"views": [dict(desc) for desc in view_descriptors]}


def _identity(metadata: Mapping[str, Any]) -> dict:
    if all(metadata.get(key) is not None for key in ("dataset", "split", "clip_id")):
        return {
            key: json_value(metadata[key]) for key in ("dataset", "split", "clip_id")
        }
    if "example_id" in metadata:
        return {"example_id": json_value(metadata["example_id"])}
    raise ValueError("Sidecar metadata requires an example identity.")


_path_locks: dict[Path, threading.Lock] = {}
_path_locks_guard = threading.Lock()


def _path_lock(path: Path) -> threading.Lock:
    with _path_locks_guard:
        return _path_locks.setdefault(path.resolve(), threading.Lock())


# Identity keys the loader derives per row/view; sources must never emit them.
RESERVED_METADATA_KEYS: frozenset[str] = frozenset(
    {"row_id", "row_fingerprint", "view_id", "view_fingerprint"}
)
_TRANSPORT_FIELDS = RESERVED_METADATA_KEYS


class MetadataSidecar:
    """Main-process metadata and dynamic view sidecar persisted atomically as JSONL."""

    def __init__(
        self,
        *,
        path: str | os.PathLike[str] | None = None,
        policy: SidecarPolicy = "resume",
        immutable: bool = False,
    ) -> None:
        if policy not in get_args(SidecarPolicy):
            raise ValueError("Unknown sidecar metadata policy.")
        if not isinstance(immutable, bool):
            raise TypeError("immutable must be a boolean.")
        self.records: dict[int, dict[str, Any]] = {}
        self.identities: dict[int, dict[str, Any]] = {}
        self.view_records: dict[tuple[int, int], dict[str, Any]] = {}
        self.path: Path | None = None if path is None else Path(path)
        self.policy: SidecarPolicy = policy
        self.immutable: bool = immutable
        self._flush_policy: SidecarPolicy = policy
        self._dirty: bool = False
        self._needs_initial_write: bool = self.path is not None and policy in {
            "create",
            "overwrite",
        }
        self._closed: bool = False

        if self.path is not None:
            if policy == "create" and self.path.exists():
                raise FileExistsError(f"Sidecar already exists: {self.path}")
            if policy == "resume" and self.path.exists():
                loaded = self.read_jsonl(os.fspath(self.path))
                self.records.update(loaded.records)
                self.identities.update(loaded.identities)
                self.view_records.update(loaded.view_records)

    def __enter__(self) -> MetadataSidecar:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            # Skip disk flush when exiting via an unhandled exception.
            self._closed = True

    def add(
        self, example_id: int, metadata: dict, *, identity: dict | None = None
    ) -> None:
        if self.immutable:
            raise ValueError("Cannot mutate an immutable MetadataSidecar.")
        if isinstance(example_id, bool) or not isinstance(example_id, Integral):
            raise TypeError("Sidecar key must be an integer.")
        example_id = int(example_id)
        if not 0 <= example_id < 2**63:
            raise ValueError("Sidecar key must fit in a non-negative int64.")
        if not isinstance(metadata, Mapping):
            raise TypeError("Sidecar metadata must be a mapping.")
        if identity is not None and not isinstance(identity, Mapping):
            raise TypeError("Sidecar identity must be a mapping.")
        self._add_clean(
            example_id,
            json_value(metadata),
            None if identity is None else json_value(identity),
        )

    def _add_clean(
        self, example_id: int, metadata: dict, identity: dict | None
    ) -> None:
        existing = self.records.get(example_id)
        previous_identity = self.identities.get(example_id)
        if existing is not None and previous_identity is None and identity is not None:
            raise ValueError(
                f"Sidecar ID {example_id} lacks full identity evidence; rebuild the artifact."
            )
        if existing is not None and existing != metadata:
            raise ValueError(f"Conflicting metadata for sidecar ID {example_id}.")
        if previous_identity is not None and identity != previous_identity:
            raise ValueError(f"Conflicting identity for sidecar ID {example_id}.")
        changed = existing is None or (
            identity is not None and previous_identity is None
        )
        self.records[example_id] = metadata
        if identity is not None:
            self.identities[example_id] = identity
        if changed:
            self._dirty = True

    def add_view(self, example_id: int, view_id: int, metadata: dict) -> None:
        """Register dynamic metadata under a source and view pair."""
        if self.immutable:
            raise ValueError("Cannot mutate an immutable MetadataSidecar.")
        if not all(
            isinstance(value, Integral) and not isinstance(value, bool)
            for value in (example_id, view_id)
        ):
            raise TypeError("Sidecar source and view keys must be integers.")
        key = (int(example_id), int(view_id))
        if not 0 <= key[0] < 2**63 or not 0 < key[1] < 2**63:
            raise ValueError("Sidecar source and view keys must fit in int64.")
        if not isinstance(metadata, Mapping):
            raise TypeError("View metadata must be a mapping.")
        metadata = json_value(metadata)
        existing = self.view_records.get(key)
        if existing is not None and existing != metadata:
            raise ValueError(f"Conflicting view metadata for sidecar ID {key}.")
        if existing is None:
            self._dirty = True
        self.view_records[key] = metadata

    @staticmethod
    def view_key(metadata: Mapping[str, Any]) -> int:
        """Derive a stable numeric key from complete dynamic view metadata."""
        return MetadataSidecar._clean_view_key(json_value(metadata))

    @staticmethod
    def _clean_view_key(metadata: dict) -> int:
        encoded = json.dumps(
            metadata,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        return stable_int64_hash(encoded) or 1

    def add_view_metadata(self, example_id: int, metadata: dict) -> int:
        view_id = self.view_key(metadata)
        self.add_view(example_id, view_id, metadata)
        return view_id

    def record_metadata(
        self,
        metadata: Mapping[str, Any],
        *,
        view_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[int, int]:
        """Validate or buffer one main-process record and optional view descriptor."""
        row_id = self._record_row(metadata)
        view_id = 0
        if view_metadata is not None:
            clean_view, view_id = self._clean_view(view_metadata)
            if view_id:
                self._record_view(row_id, view_id, clean_view)
        return row_id, view_id

    def record_batch(
        self,
        source: Any,
        global_record_indices: Sequence[Any] | Any,
        padding_mask: Sequence[Any] | Any,
        *,
        view_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Record valid rows of one batch in main-process order and return ``(row_ids, view_ids)``."""
        batch_size = len(global_record_indices)
        row_ids = [0] * batch_size
        view_ids = [0] * batch_size
        # Cleaned and keyed lazily after the first valid row, where record_metadata
        # would first surface view errors, then reused for the rest of the batch.
        view: tuple[dict, int] | None = None
        for i in range(batch_size):
            if bool(padding_mask[i]):
                rec_idx = int(global_record_indices[i])
                if rec_idx >= 0:
                    meta = source.get_record_metadata(rec_idx)
                    row_id = self._record_row(meta)
                    row_ids[i] = row_id
                    if view_metadata is not None:
                        if view is None:
                            view = self._clean_view(view_metadata)
                        clean_view, view_id = view
                        if view_id:
                            self._record_view(row_id, view_id, clean_view)
                        view_ids[i] = view_id
        return row_ids, view_ids

    def _record_row(self, metadata: Mapping[str, Any]) -> int:
        clean = json_value(metadata)
        if not isinstance(clean, dict):
            raise TypeError("Sidecar metadata must be a mapping.")
        if _TRANSPORT_FIELDS & clean.keys():
            raise ValueError("Sidecar transport field names are reserved.")
        row_id = _sidecar_example_id(clean)
        identity = _identity(clean)

        if self.immutable:
            if row_id not in self.records:
                raise ValueError(f"Unknown sidecar ID {row_id}.")
            if row_id not in self.identities:
                raise ValueError(
                    "Immutable sidecar needs full identity evidence for every row."
                )
            if self.identities[row_id] != identity:
                raise ValueError(f"Conflicting identity for sidecar ID {row_id}.")
            for name, value in clean.items():
                if self.records[row_id].get(name) != value:
                    raise ValueError(f"Conflicting metadata for sidecar ID {row_id}.")
        else:
            # json_value is idempotent and _sidecar_example_id yields an in-range
            # int, so add()'s validation and re-cleaning would be no-ops here.
            self._add_clean(int(row_id), clean, identity)
        return row_id

    @staticmethod
    def _clean_view(view_metadata: Mapping[str, Any]) -> tuple[dict, int]:
        clean_view = json_value(view_metadata)
        if not isinstance(clean_view, dict):
            raise TypeError("View metadata must be a mapping.")
        if not clean_view:
            return clean_view, 0
        return clean_view, MetadataSidecar._clean_view_key(clean_view)

    def _record_view(self, row_id: int, view_id: int, clean_view: dict) -> None:
        if self.immutable:
            if self.view_records.get((row_id, view_id)) != clean_view:
                raise ValueError(
                    f"Unknown or conflicting sidecar view {(row_id, view_id)}."
                )
            return
        self.add_view(row_id, view_id, clean_view)

    def flush(self) -> None:
        """Atomically persist buffered updates to ``self.path`` if file-backed."""
        if self.path is None:
            return
        if not self._dirty and not self._needs_initial_write:
            return
        self.write_jsonl(os.fspath(self.path), policy=self._flush_policy)
        self._dirty = False
        self._needs_initial_write = False
        self._flush_policy = "resume"

    def close(self) -> None:
        """Flush buffered main-process updates atomically and mark the sidecar closed."""
        if self._closed:
            return
        self.flush()
        self._closed = True

    @classmethod
    def from_metadata(cls, records: Iterable[Mapping[str, Any]]) -> MetadataSidecar:
        """Build a complete immutable source mapping before an iterator is consumed."""
        sidecar = cls(immutable=False)
        for record in records:
            sidecar.record_metadata(record)
        sidecar._dirty = False
        sidecar.immutable = True
        return sidecar

    @classmethod
    def from_inventory(cls, admitted: Any) -> MetadataSidecar:
        """Bind admitted source records to complete IDs and verified assets."""
        from justdata.core._storage import (
            METADATA_FILE,
            ArrowRecordStore,
            StoreManifest,
        )
        from justdata.core.inventory import AdmittedInventory

        if not isinstance(admitted, AdmittedInventory):
            raise TypeError("admitted must be an AdmittedInventory.")
        root = Path(admitted.path)
        meta_path = root / METADATA_FILE
        if not meta_path.is_file():
            raise ValueError(
                f"Admitted inventory is missing metadata.arrow: {meta_path}"
            )
        parsed_manifest = StoreManifest.from_dict(admitted.manifest, path=root)
        store = ArrowRecordStore(root, parsed_manifest, mmap=False)
        try:
            rows = [
                json_value(store.get_record_metadata(idx)) for idx in range(len(store))
            ]
        finally:
            store.close()

        report = {
            record["record_id"]: record
            for record in admitted.report["records"]
            if record["disposition"] == "retained"
        }
        sidecar = cls(immutable=False)
        for metadata in rows:
            if _TRANSPORT_FIELDS & metadata.keys():
                raise ValueError("Sidecar transport field names are reserved.")
            if "source_record" in metadata:
                raise ValueError("source_record is reserved for inventory provenance.")
            record_id = metadata["example_id"]
            record = report[record_id]
            key = _sidecar_example_id(metadata)
            sidecar.add(
                key,
                metadata
                | {
                    "source_record": {
                        "source": record["source"],
                        "split": record["split"],
                        "record_id": record_id,
                        "assets": record["assets"],
                        "metadata": record["metadata"],
                    }
                },
                identity=_identity(metadata),
            )
        if len(sidecar.records) != admitted.report["retained_count"]:
            raise ValueError(
                "Sidecar inventory count differs from the admitted snapshot."
            )
        sidecar._dirty = False
        sidecar.immutable = True
        return sidecar

    def write_jsonl(self, path: str, *, policy: SidecarPolicy = "resume") -> None:
        """Persist a validated snapshot without replacing accepted records on failure."""
        if policy not in get_args(SidecarPolicy):
            raise ValueError("Unknown sidecar metadata policy.")
        output = Path(path)
        if output.parent != Path("."):
            output.parent.mkdir(parents=True, exist_ok=True)
        with _path_lock(output):
            if output.exists():
                if policy == "create":
                    raise FileExistsError(f"Sidecar already exists: {output}")
                merged = (
                    self.read_jsonl(str(output)) if policy == "resume" else type(self)()
                )
            else:
                merged = type(self)()
            previous_records = merged.records.copy()
            previous_identities = merged.identities.copy()
            previous_views = merged.view_records.copy()
            for example_id, metadata in self.records.items():
                merged.add(
                    example_id, metadata, identity=self.identities.get(example_id)
                )
            for (example_id, view_id), metadata in self.view_records.items():
                if example_id not in merged.records:
                    raise ValueError(
                        f"Unknown source ID {example_id} for sidecar view."
                    )
                merged.add_view(example_id, view_id, metadata)
            if (
                output.exists()
                and policy == "resume"
                and merged.records == previous_records
                and merged.identities == previous_identities
                and merged.view_records == previous_views
            ):
                return
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=output.parent, delete=False
                ) as handle:
                    temporary = Path(handle.name)
                    for example_id in sorted(merged.records):
                        entry = {
                            "example_id": example_id,
                            "metadata": merged.records[example_id],
                        }
                        if example_id in merged.identities:
                            entry["identity"] = merged.identities[example_id]
                        handle.write(
                            json.dumps(entry, sort_keys=True, allow_nan=False) + "\n"
                        )
                    for (example_id, view_id), metadata in sorted(
                        merged.view_records.items()
                    ):
                        handle.write(
                            json.dumps(
                                {
                                    "example_id": example_id,
                                    "view_id": view_id,
                                    "metadata": metadata,
                                },
                                sort_keys=True,
                                allow_nan=False,
                            )
                            + "\n"
                        )
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, output)
                if hasattr(os, "O_DIRECTORY"):
                    directory_fd = os.open(output.parent, os.O_DIRECTORY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    @classmethod
    def read_jsonl(cls, path: str) -> MetadataSidecar:
        sidecar = cls()
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if "view_id" in record:
                    sidecar.add_view(
                        record["example_id"], record["view_id"], record["metadata"]
                    )
                else:
                    sidecar.add(
                        record["example_id"],
                        record.get("metadata", {}),
                        identity=record.get("identity"),
                    )
        if any(key[0] not in sidecar.records for key in sidecar.view_records):
            raise ValueError("Sidecar view refers to an unknown source ID.")
        return sidecar

    def digest(self) -> str:
        entries = {
            "sources": [
                (key, self.identities.get(key), self.records[key])
                for key in sorted(self.records)
            ],
            "views": [
                (source, view, self.view_records[(source, view)])
                for source, view in sorted(self.view_records)
            ],
        }
        return hashlib.sha256(
            json.dumps(
                entries, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()


def validate_sidecar_usage(
    sidecar: MetadataSidecar | None,
    *,
    metadata_mode: str,
    process_count: int = 1,
) -> None:
    """Enforce sidecar metadata-mode and multi-host immutability invariants."""
    if sidecar is None:
        return
    if not isinstance(sidecar, MetadataSidecar):
        raise TypeError("sidecar must be a MetadataSidecar or None.")
    if metadata_mode != "numeric_only":
        raise ValueError(
            "MetadataSidecar requires metadata_mode='numeric_only'; "
            f"got {metadata_mode!r}."
        )
    if process_count > 1 and not sidecar.immutable:
        raise ValueError(
            "Mutable MetadataSidecar is not supported when topology.process_count > 1; "
            "use an immutable MetadataSidecar.from_inventory or MetadataSidecar.from_metadata."
        )


__all__ = [
    "VALID_METADATA_MODES",
    "MetadataMode",
    "MetadataSidecar",
    "RESERVED_METADATA_KEYS",
    "SidecarPolicy",
    "apply_metadata_mode",
    "combined_view_metadata",
    "derive_row_id",
    "get_metadata_value",
    "json_value",
    "numeric_metadata",
    "python_value",
    "stable_int64_hash",
    "validate_sidecar_usage",
]
