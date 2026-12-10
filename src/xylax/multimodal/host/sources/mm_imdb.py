"""Local MM-IMDb 1.0 and 2.0 (IDKG) release builder (JAX-free)."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa

from xylax.multimodal.schema import IMAGE, LABEL, TEXT
from xylax.sources._types import (
    PathGuard,
    TrainValTestSplit,
    require_bool,
    validate_literal,
)
from xylax.sources.tabular import TabularRecordSource, from_columns

MMImdbVersion = Literal["auto", "1.0", "2.0"]

MM_IMDB_23_GENRES: tuple[str, ...] = (
    "Action",
    "Adventure",
    "Animation",
    "Biography",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Film-Noir",
    "History",
    "Horror",
    "Music",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Short",
    "Sport",
    "Thriller",
    "War",
    "Western",
)

_GENRE_TO_INDEX: dict[str, int] = {
    genre: idx for idx, genre in enumerate(MM_IMDB_23_GENRES)
}
_V2_SPLIT_FILES: dict[TrainValTestSplit, str] = {
    "train": "imdbtrain.txt",
    "val": "imdbdev.txt",
    "test": "imdbtest.txt",
}


def _validate_imdb_id(raw_id: Any, *, source: str) -> str:
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"MM-IMDb split {source} contains an empty or non-string ID.")
    imdb_id = raw_id.strip()
    if "/" in imdb_id or "\\" in imdb_id or ".." in imdb_id or "\x00" in imdb_id:
        raise ValueError(f"MM-IMDb ID {imdb_id!r} contains disallowed path characters.")
    return imdb_id


def _detect_version(root: Path, requested: MMImdbVersion) -> Literal["1.0", "2.0"]:
    split_json = root / "split.json"
    has_v1 = split_json.exists() or split_json.is_symlink()
    v2_dirs = (root, root / "processor")
    has_v2 = any(
        (d / fname).exists() or (d / fname).is_symlink()
        for d in v2_dirs
        for fname in _V2_SPLIT_FILES.values()
    )
    if requested == "auto":
        if has_v1 and has_v2:
            raise ValueError(
                f"Ambiguous MM-IMDb root {os.fspath(root)!r} contains both 1.0 "
                "(split.json) and 2.0 (imdb*.txt) layouts; pass version='1.0' or version='2.0'."
            )
        if has_v1:
            return "1.0"
        if has_v2:
            return "2.0"
        raise FileNotFoundError(
            f"Could not detect MM-IMDb 1.0 (split.json) or 2.0 (imdbtrain.txt/imdbdev.txt/"
            f"imdbtest.txt) layout under {os.fspath(root)!r}."
        )
    return requested


def _load_v1_split_ids(
    root: Path, split: TrainValTestSplit, *, guard: PathGuard
) -> list[str]:
    split_path = root / "split.json"
    if not (split_path.exists() or split_path.is_symlink()):
        raise FileNotFoundError(
            f"MM-IMDb 1.0 split file not found: {os.fspath(split_path)!r}."
        )
    resolved = guard.resolve(split_path, column="split_json")
    assert resolved is not None
    with Path(resolved).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("MM-IMDb 1.0 split.json must be a JSON object.")

    if split == "val":
        has_dev = "dev" in raw
        has_val = "val" in raw
        if has_dev and has_val:
            raise ValueError(
                "MM-IMDb 1.0 split.json contains both 'dev' and 'val' keys; layout is ambiguous."
            )
        key = "dev" if has_dev else ("val" if has_val else None)
        if key is None:
            raise ValueError(
                "MM-IMDb 1.0 split.json is missing both 'dev' and 'val' keys."
            )
    else:
        key = split
        if key not in raw:
            raise ValueError(f"MM-IMDb 1.0 split.json is missing key {key!r}.")

    entries = raw[key]
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise ValueError(f"MM-IMDb 1.0 split.json[{key!r}] must be a list of IDs.")
    return [_validate_imdb_id(item, source=f"split.json[{key!r}]") for item in entries]


def _load_v2_split_ids(
    root: Path, split: TrainValTestSplit, *, guard: PathGuard
) -> list[str]:
    fname = _V2_SPLIT_FILES[split]
    candidates = [
        d / fname
        for d in (root, root / "processor")
        if (d / fname).exists() or (d / fname).is_symlink()
    ]
    if len(candidates) > 1:
        raise ValueError(
            f"Found multiple MM-IMDb 2.0 split files for {fname!r}: "
            f"{[os.fspath(p) for p in candidates]}."
        )
    if not candidates:
        raise FileNotFoundError(
            f"MM-IMDb 2.0 split file {fname!r} not found under {os.fspath(root)!r} "
            "or processor/."
        )
    resolved = guard.resolve(candidates[0], column="split_file")
    assert resolved is not None
    ids: list[str] = []
    with Path(resolved).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                ids.append(_validate_imdb_id(stripped, source=fname))
    return ids


def _locate_asset(
    search_dirs: tuple[Path, ...],
    filenames: tuple[str, ...],
    *,
    guard: PathGuard,
    column: str,
    description: str,
) -> Path:
    for directory in search_dirs:
        for fname in filenames:
            candidate = directory / fname
            if candidate.exists() or candidate.is_symlink():
                resolved = guard.resolve(candidate, column=column)
                assert resolved is not None
                return Path(resolved)
    raise FileNotFoundError(
        f"Missing MM-IMDb {description}: searched {filenames} in "
        f"{[os.fspath(d) for d in search_dirs]}."
    )


def _parse_year(raw: Any, *, imdb_id: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"MM-IMDb record {imdb_id!r} has bool 'year': {raw!r}.")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _parse_plot(raw: Any, *, imdb_id: str) -> list[str]:
    if isinstance(raw, str):
        candidates = [raw]
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            if not isinstance(item, str):
                raise ValueError(
                    f"MM-IMDb record {imdb_id!r} plot[{idx}] must be str; "
                    f"got {type(item).__name__}."
                )
        candidates = raw
    else:
        raise ValueError(
            f"MM-IMDb record {imdb_id!r} 'plot' must be str or list[str]; "
            f"got {type(raw).__name__}."
        )
    cleaned = [item.strip() for item in candidates if item.strip()]
    if not cleaned:
        raise ValueError(
            f"MM-IMDb record {imdb_id!r} has empty 'plot' after whitespace stripping."
        )
    return cleaned


def _parse_genres(raw: Any, *, imdb_id: str) -> list[int]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(
            f"MM-IMDb record {imdb_id!r} 'genres' must be a list of strings; "
            f"got {type(raw).__name__}."
        )
    indices: set[int] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, str):
            raise ValueError(
                f"MM-IMDb record {imdb_id!r} genres[{idx}] must be str; "
                f"got {type(item).__name__}."
            )
        mapped = _GENRE_TO_INDEX.get(item)
        if mapped is not None:
            indices.add(mapped)
    if not indices:
        raise ValueError(
            f"MM-IMDb record {imdb_id!r} has zero canonical genres in MM_IMDB_23_GENRES."
        )
    return sorted(indices)


def from_mm_imdb(
    root: str | os.PathLike[str],
    *,
    split: TrainValTestSplit = "train",
    version: MMImdbVersion = "auto",
    allow_symlinks: bool = False,
) -> TabularRecordSource:
    """Load an extracted local MM-IMDb 1.0 or 2.0 (IDKG) release as a ``TabularRecordSource``.

    Emits lazy image file paths (``"image"``), list-of-string plot summaries (``"text"``),
    canonical 23-genre index lists (``"label"``), and scalar metadata (``"year"``,
    ``"imdb_id"``, ``"example_id"``) while keeping plot text out of ``metadata.arrow``.
    """
    if split == "dev":
        raise ValueError(
            "Unsupported split 'dev' for from_mm_imdb; use split='val' instead "
            "(maps to upstream 'dev' / 'imdbdev.txt')."
        )
    validate_literal(split, TrainValTestSplit, name="split")
    validate_literal(version, MMImdbVersion, name="version")
    require_bool(allow_symlinks, name="allow_symlinks")

    root_path = Path(os.fspath(root)).expanduser().absolute()
    if not root_path.is_dir():
        raise FileNotFoundError(
            f"MM-IMDb root directory does not exist: {os.fspath(root_path)!r}."
        )
    guard = PathGuard(
        root_path, allow_symlinks=allow_symlinks, allow_external_paths=False
    )
    resolved_version = _detect_version(root_path, version)

    if resolved_version == "1.0":
        imdb_ids = _load_v1_split_ids(root_path, split, guard=guard)
        search_dirs: tuple[Path, ...] = (root_path, root_path / "dataset")
        image_exts: tuple[str, ...] = (".jpeg",)
    else:
        imdb_ids = _load_v2_split_ids(root_path, split, guard=guard)
        search_dirs = (root_path, root_path / "dataset", root_path / "imdb")
        image_exts = (".jpg", ".jpeg")

    if not imdb_ids:
        raise ValueError(
            f"MM-IMDb {resolved_version} split {split!r} under {os.fspath(root_path)!r} is empty."
        )

    image_paths: list[str] = []
    plots: list[list[str]] = []
    labels: list[list[int]] = []
    years: list[int | None] = []

    for imdb_id in imdb_ids:
        json_path = _locate_asset(
            search_dirs,
            (f"{imdb_id}.json",),
            guard=guard,
            column="json_path",
            description=f"metadata JSON for {imdb_id!r}",
        )
        img_path = _locate_asset(
            search_dirs,
            tuple(f"{imdb_id}{ext}" for ext in image_exts),
            guard=guard,
            column=IMAGE,
            description=f"poster image for {imdb_id!r}",
        )
        with json_path.open("r", encoding="utf-8") as handle:
            record_meta = json.load(handle)
        if not isinstance(record_meta, dict):
            raise ValueError(
                f"MM-IMDb JSON {os.fspath(json_path)!r} must be an object."
            )

        image_paths.append(os.fspath(img_path))
        plots.append(_parse_plot(record_meta.get("plot"), imdb_id=imdb_id))
        labels.append(_parse_genres(record_meta.get("genres"), imdb_id=imdb_id))
        years.append(_parse_year(record_meta.get("year"), imdb_id=imdb_id))

    return from_columns(
        {
            IMAGE: image_paths,
            TEXT: plots,
            LABEL: pa.array(labels, type=pa.list_(pa.int64())),
            "example_id": imdb_ids,
            "imdb_id": imdb_ids,
            "year": pa.array(years, type=pa.int64()),
        },
        path_columns=(IMAGE,),
        base_dir=root_path,
        allow_symlinks=allow_symlinks,
        dataset_name="mm_imdb",
        split=split,
        metadata_columns=("year", "imdb_id"),
    )


__all__ = [
    "MMImdbVersion",
    "MM_IMDB_23_GENRES",
    "from_mm_imdb",
]
