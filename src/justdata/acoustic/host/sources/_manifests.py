"""Pure-Python CSV, TSV, TAB, and JSONL manifest readers for acoustic sources."""

from __future__ import annotations

from collections.abc import Sequence
import csv
import json
from pathlib import Path

from justdata.acoustic.host.adapters import SPLIT

_SPLIT_COLUMNS: tuple[str, ...] = (SPLIT, "subset", "partition")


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


__all__ = ["_read_manifest", "_require_uniform_split_values"]
