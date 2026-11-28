"""Pure-Python CSV, TSV, TAB, and JSONL manifest readers for acoustic sources."""

from __future__ import annotations

import csv
import json
from pathlib import Path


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


__all__ = ["_read_manifest"]
