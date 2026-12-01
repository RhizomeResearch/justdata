"""Pure-Python CSV, TSV, TAB, and JSONL manifest readers for acoustic sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import json
import os
from pathlib import Path
from typing import Any

from justdata.acoustic.host.adapters import (
    DURATION,
    METADATA,
    ORIGINAL_SAMPLE_RATE,
    SAMPLE_RATE,
    SPLIT,
    WAVEFORM,
    infer_duration,
    slice_waveform_window,
)

_SPLIT_COLUMNS: tuple[str, ...] = (SPLIT, "subset", "partition")


def _resolve_manifest_audio_path(
    value: str,
    manifest_path: Path,
    data_dir: str | os.PathLike[str] | None,
) -> str:
    """Resolve an audio file path relative to the manifest directory or ``data_dir``."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return os.fspath(path)
    manifest_relative = manifest_path.parent / path
    if manifest_relative.exists() or data_dir is None:
        return os.fspath(manifest_relative)
    return os.fspath(Path(data_dir).expanduser() / path)


def _decode_manifest_audio_record(
    path: str,
    *,
    start_time: float,
    end_time: float,
    meta: Mapping[str, Any],
    max_samples: int | None,
    allow_ffmpeg: bool,
) -> dict[str, Any]:
    """Decode and window a manifest audio file into a canonical record dict."""
    from justdata.acoustic.host.decoding import AudioDecoder

    decoder = AudioDecoder(max_samples=max_samples, allow_ffmpeg=allow_ffmpeg)
    waveform, sample_rate = decoder.decode_file(path)
    waveform = slice_waveform_window(
        waveform,
        int(sample_rate),
        start_time,
        end_time,
    )
    duration = infer_duration(int(waveform.shape[0]), int(sample_rate))
    record_meta = dict(meta)
    record_meta[ORIGINAL_SAMPLE_RATE] = sample_rate
    record_meta[DURATION] = duration
    return {
        WAVEFORM: waveform,
        SAMPLE_RATE: sample_rate,
        DURATION: duration,
        METADATA: record_meta,
    }


def _read_manifest(path: Path) -> tuple[list[dict[str, str]], set[str]]:
    """Read a CSV, TSV/TAB, or JSONL manifest into string-normalized row dicts and column names."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, str]] = []
        columns: set[str] = set()
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                raw = json.loads(stripped)
                row = {str(k): "" if v is None else str(v) for k, v in raw.items()}
                rows.append(row)
                columns.update(row)
        return rows, columns

    with path.open("r", encoding="utf-8", newline="") as handle:
        dialect = csv.excel_tab if suffix in {".tsv", ".tab"} else csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        rows = [
            {str(k): "" if v is None else str(v) for k, v in row.items()}
            for row in reader
        ]
        return rows, set(reader.fieldnames or [])


def _require_uniform_split_values(
    split_values: Sequence[str | None], manifest_path: Path
) -> None:
    """Reject manifests in which only some rows carry a split value.

    A split-less row is served to every requested split. That is only safe when no row names
    a split; otherwise separately loaded splits (for example a stats split and a test split)
    would share it.
    """
    missing = [index for index, value in enumerate(split_values) if not value]
    if missing and len(missing) < len(split_values):
        columns = "/".join(_SPLIT_COLUMNS)
        raise ValueError(
            f"Acoustic manifest {manifest_path} mixes rows with and without a split "
            f"value ({columns} columns): data row {missing[0] + 1} has none. Give every "
            "row a split value, or none of them to serve all rows to every split."
        )


__all__ = [
    "_decode_manifest_audio_record",
    "_read_manifest",
    "_require_uniform_split_values",
    "_resolve_manifest_audio_path",
]
