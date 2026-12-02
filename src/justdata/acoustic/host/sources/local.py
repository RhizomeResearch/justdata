"""Picklable local audio manifest RecordSource with lazy bounded decoding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
from typing import Any

import numpy as np

from justdata.acoustic.host.adapters import (
    CLIP_ID,
    DATASET,
    END_TIME,
    EXAMPLE_ID,
    FILENAME,
    LABEL,
    PATH,
    SOURCE_ID,
    SPLIT,
    START_TIME,
)
from justdata.acoustic.host.sources._manifests import (
    _SPLIT_COLUMNS,
    _decode_manifest_audio_record,
    _read_manifest,
    _require_uniform_split_values,
    _resolve_manifest_audio_path,
)
from justdata.core.executed_config import canonical_config_sha256
from justdata.core.sources import (
    file_stat_entry,
    normalize_record_index,
    strip_uri_prefix,
)

_LOCAL_PREFIX = "local_audio:"
_LOCAL_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        PATH,
        LABEL,
        SPLIT,
        CLIP_ID,
        SOURCE_ID,
        START_TIME,
        END_TIME,
    }
)


def _resolve_manifest_path(
    dataset_name: str,
    data_dir: str | os.PathLike[str] | None,
) -> Path:
    spec = strip_uri_prefix(dataset_name, _LOCAL_PREFIX, allow_empty=True)
    if not spec:
        if data_dir is None:
            raise ValueError(f"{_LOCAL_PREFIX} requires a manifest path or data_dir.")
        path = Path(data_dir).expanduser()
    else:
        path = Path(spec).expanduser()
        if not path.is_absolute() and data_dir is not None:
            candidate = Path(data_dir).expanduser() / path
            if candidate.exists() or not path.exists():
                path = candidate

    if path.is_dir():
        for name in (
            "manifest.csv",
            "manifest.jsonl",
            "metadata.csv",
            "metadata.jsonl",
        ):
            candidate = path / name
            if candidate.exists():
                return candidate
        raise ValueError(
            f"No manifest.csv/jsonl or metadata.csv/jsonl found in {path}."
        )
    return path


def _coalesce(row: Mapping[str, str], *keys: str, default: str = "") -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return default


def _float_value(value: str, default: float = 0.0) -> float:
    if value == "":
        return default
    return float(value)


def _looks_int(value: str) -> bool:
    try:
        int(value)
    except (TypeError, ValueError):
        return False
    return True


def _manifest_records(
    rows: Sequence[Mapping[str, str]],
    manifest_path: Path,
    requested_split: str,
    *,
    data_dir: str | os.PathLike[str] | None,
    dataset: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        # Validate every row, not only the requested split, so a malformed manifest
        # fails regardless of which split is loaded first.
        audio_path_value = _coalesce(row, PATH, "audio_path", "filename", "file")
        if not audio_path_value:
            raise ValueError("Acoustic manifest rows must contain a path or filename.")

        label_value = _coalesce(row, LABEL, "scene_label", "event_label", "target")
        if label_value == "":
            raise ValueError("Local acoustic manifest rows must contain a label.")

        split = _coalesce(row, *_SPLIT_COLUMNS, default=requested_split)
        if split != requested_split:
            continue

        audio_path = _resolve_manifest_audio_path(
            audio_path_value, manifest_path, data_dir
        )
        filename = _coalesce(row, FILENAME, "filename", default=Path(audio_path).name)
        clip_id = _coalesce(row, CLIP_ID, "segment_id", default=Path(filename).stem)
        label: int | str = int(label_value) if _looks_int(label_value) else label_value

        records.append(
            {
                PATH: audio_path,
                LABEL: label,
                SPLIT: split,
                CLIP_ID: clip_id,
                SOURCE_ID: _coalesce(row, SOURCE_ID, "recording_id", "device"),
                START_TIME: _float_value(_coalesce(row, START_TIME)),
                END_TIME: _float_value(_coalesce(row, END_TIME)),
                DATASET: dataset,
                EXAMPLE_ID: _coalesce(row, EXAMPLE_ID, default=clip_id),
                FILENAME: filename,
            }
        )
    return records


class LocalAudioRecordSource:
    """Picklable deterministic ``RecordSource`` over local audio files and manifest rows."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        dataset_name: str = "local_audio",
        split: str = "",
        manifest_path: str | os.PathLike[str] | None = None,
        decode_audio: bool = True,
        max_samples: int | None = None,
        allow_ffmpeg: bool = True,
    ) -> None:
        from justdata.acoustic.host.decoding import _resolve_max_samples

        _resolve_max_samples(max_samples)
        normalized = [dict(rec) for rec in records]
        labels = [rec[LABEL] for rec in normalized if LABEL in rec]
        all_int_labels = bool(labels) and all(
            isinstance(lbl, (int, np.integer)) and not isinstance(lbl, bool)
            for lbl in labels
        )
        for rec in normalized:
            if LABEL in rec:
                rec[LABEL] = int(rec[LABEL]) if all_int_labels else str(rec[LABEL])
            rec[START_TIME] = float(rec.get(START_TIME, 0.0))
            rec[END_TIME] = float(rec.get(END_TIME, 0.0))

        self._records: tuple[dict[str, Any], ...] = tuple(normalized)
        self._all_int_labels = all_int_labels
        self._dataset_name = str(dataset_name)
        self._split = str(split)
        self._manifest_path = (
            os.fspath(manifest_path) if manifest_path is not None else None
        )
        self._decode_audio = bool(decode_audio)
        self._max_samples = max_samples
        self._allow_ffmpeg = bool(allow_ffmpeg)

    @property
    def records(self) -> tuple[dict[str, Any], ...]:
        return self._records

    def __len__(self) -> int:
        return len(self._records)

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        """Return manifest metadata without opening or decoding the audio file on disk."""
        idx = normalize_record_index(index, len(self._records))
        rec = self._records[idx]
        return {
            DATASET: rec.get(DATASET, self._dataset_name),
            SPLIT: rec.get(SPLIT, self._split),
            EXAMPLE_ID: rec.get(EXAMPLE_ID, str(idx)),
            CLIP_ID: rec.get(CLIP_ID, ""),
            SOURCE_ID: rec.get(SOURCE_ID, ""),
            FILENAME: rec.get(FILENAME, ""),
            PATH: rec[PATH],
            START_TIME: np.float32(rec[START_TIME]),
            END_TIME: np.float32(rec[END_TIME]),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, len(self._records))
        rec = self._records[idx]
        meta = dict(self.get_record_metadata(idx))

        if not self._decode_audio:
            out: dict[str, Any] = dict(meta)
            if LABEL in rec:
                out[LABEL] = (
                    np.int64(rec[LABEL]) if self._all_int_labels else str(rec[LABEL])
                )
            return out

        record = _decode_manifest_audio_record(
            rec[PATH],
            start_time=rec[START_TIME],
            end_time=rec[END_TIME],
            meta=meta,
            max_samples=self._max_samples,
            allow_ffmpeg=self._allow_ffmpeg,
        )
        if LABEL in rec:
            record[LABEL] = (
                np.int64(rec[LABEL]) if self._all_int_labels else str(rec[LABEL])
            )
        return record

    def source_digest(self) -> str:
        entries: list[dict[str, Any]] = []
        for rec in self._records:
            entries.append(
                {
                    "audio": file_stat_entry(rec[PATH]),
                    "label": rec.get(LABEL),
                    "clip_id": rec.get(CLIP_ID, ""),
                    "source_id": rec.get(SOURCE_ID, ""),
                    "start_time": float(rec[START_TIME]),
                    "end_time": float(rec[END_TIME]),
                    "example_id": rec.get(EXAMPLE_ID, ""),
                }
            )
        return canonical_config_sha256(
            {
                "kind": "local_audio",
                "dataset": self._dataset_name,
                "split": self._split,
                "manifest_path": self._manifest_path,
                "records": entries,
            }
        )


def load_local_audio_manifest_splits(
    dataset_name: str,
    splits: Sequence[str],
    data_dir: str | os.PathLike[str] | None = None,
    *,
    decode_audio: bool = True,
    max_samples: int | None = None,
    allow_ffmpeg: bool = True,
) -> list[LocalAudioRecordSource]:
    """Load ``local_audio:`` manifest splits as deterministic ``LocalAudioRecordSource``s."""
    manifest_path = _resolve_manifest_path(dataset_name, data_dir)
    rows, columns = _read_manifest(manifest_path)

    missing = _LOCAL_REQUIRED_COLUMNS - columns
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(
            f"Local acoustic manifest is missing required columns: {missing_cols}."
        )
    _require_uniform_split_values(
        [_coalesce(row, *_SPLIT_COLUMNS) for row in rows], manifest_path
    )

    dataset = manifest_path.stem
    return [
        LocalAudioRecordSource(
            _manifest_records(
                rows,
                manifest_path,
                split,
                data_dir=data_dir,
                dataset=dataset,
            ),
            dataset_name=dataset,
            split=split,
            manifest_path=manifest_path,
            decode_audio=decode_audio,
            max_samples=max_samples,
            allow_ffmpeg=allow_ffmpeg,
        )
        for split in splits
    ]


__all__ = [
    "LocalAudioRecordSource",
    "load_local_audio_manifest_splits",
]
