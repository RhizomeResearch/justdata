"""Untrusted-archive Zenodo ImageFolder RecordSource preserving v1.7.0 security bounds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import operator
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import tarfile
import tempfile
import time
from typing import Any
from urllib.parse import parse_qsl, quote, urlparse
import urllib.request
import zipfile

from loguru import logger
import numpy as np

from justdata.core.executed_config import canonical_config_json
from justdata.vision.host import decode as _decode
from justdata.vision.host.sources import source_cache_dir

_ZENODO_PREFIX = "zenodo:"
_ZENODO_QUERY_PARAMS = {"file"}
_ZENODO_ORIGIN = "zenodo.org"
_ZENODO_NETWORK_TIMEOUT_SECONDS = 60
_ZENODO_DOWNLOAD_TIMEOUT_SECONDS = 60 * 60
_ZENODO_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_ZENODO_MAX_ARCHIVE_BYTES = 20 * 1024**3
_ZENODO_MAX_EXTRACTED_BYTES = 100 * 1024**3
_ZENODO_MAX_ARCHIVE_MEMBERS = 100_000
_ZENODO_MAX_IMAGE_FILE_BYTES = _decode._MAX_IMAGE_BYTES
_ZENODO_MAX_IMAGE_DIMENSION = _decode._MAX_IMAGE_DIM
_ZENODO_MAX_IMAGE_PIXELS = _decode._MAX_IMAGE_PIXELS
_IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".webp",
}


@dataclass(frozen=True)
class _ZenodoImageFolderSpec:
    record_id: str
    filename: str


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


def _strip_prefix(dataset_name: str, prefix: str) -> str:
    if not dataset_name.startswith(prefix):
        raise ValueError(
            f"Expected dataset name to start with {prefix!r}; got {dataset_name!r}."
        )
    return dataset_name[len(prefix) :]


def _validate_zenodo_filename(filename: str) -> None:
    posix_path = PurePosixPath(filename)
    windows_path = PureWindowsPath(filename)
    if (
        filename in {".", ".."}
        or "\x00" in filename
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or posix_path.name != filename
        or windows_path.name != filename
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError(
            f"Zenodo archive filename must be a basename without path segments: "
            f"{filename!r}."
        )


def _parse_zenodo_spec(dataset_name: str) -> _ZenodoImageFolderSpec:
    raw = _strip_prefix(dataset_name, _ZENODO_PREFIX)
    record_id, sep, query = raw.partition("?")
    if not re.fullmatch(r"[1-9][0-9]*", record_id):
        raise ValueError("Zenodo record id must be a positive integer.")

    values: dict[str, str] = {}
    for key, value in parse_qsl(query if sep else "", keep_blank_values=True):
        if key not in _ZENODO_QUERY_PARAMS:
            allowed = ", ".join(sorted(_ZENODO_QUERY_PARAMS))
            raise ValueError(
                f"Unsupported Zenodo option {key!r}. Supported options: {allowed}."
            )
        if key in values:
            raise ValueError(f"Duplicate Zenodo option {key!r}.")
        values[key] = value

    filename = values.get("file", "")
    if not filename:
        raise ValueError("Zenodo source requires ?file=<archive-name>.")
    _validate_zenodo_filename(filename)

    return _ZenodoImageFolderSpec(record_id=record_id, filename=filename)


def _zenodo_record_dir(
    spec: _ZenodoImageFolderSpec,
    data_dir: str | os.PathLike[str] | None,
) -> Path:
    return source_cache_dir(data_dir, "zenodo", spec.record_id)


def _fetch_zenodo_record(record_id: str) -> dict[str, Any]:
    url = f"https://zenodo.org/api/records/{record_id}"
    with urllib.request.urlopen(
        url, timeout=_ZENODO_NETWORK_TIMEOUT_SECONDS
    ) as response:
        return json.load(response)


def _select_zenodo_file(record: dict[str, Any], filename: str) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("Zenodo record metadata must be an object.")
    files = record.get("files")
    if not isinstance(files, list):
        raise ValueError("Zenodo record metadata does not contain a files list.")

    for file_info in files:
        if not isinstance(file_info, dict):
            continue
        if file_info.get("key") == filename or file_info.get("filename") == filename:
            return file_info

    available = ", ".join(
        str(file_info.get("key") or file_info.get("filename")) for file_info in files
    )
    raise ValueError(
        f"Zenodo record does not contain file {filename!r}. "
        f"Available files: {available}."
    )


def _validate_zenodo_download_url(url: str) -> str:
    parsed = urlparse(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(
            "Zenodo download link must use the https://zenodo.org origin."
        ) from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname != _ZENODO_ORIGIN
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("Zenodo download link must use the https://zenodo.org origin.")
    return url


def _zenodo_download_url(
    spec: _ZenodoImageFolderSpec,
    file_info: dict[str, Any],
) -> str:
    links = file_info.get("links")
    if links is None:
        links = {}
    if not isinstance(links, dict):
        raise ValueError("Zenodo file links metadata must be an object.")
    for key in ("content", "download"):
        value = links.get(key)
        if value:
            return _validate_zenodo_download_url(str(value))

    value = links.get("self")
    if value and str(value).rstrip("/").endswith("/content"):
        return _validate_zenodo_download_url(str(value))

    quoted = quote(spec.filename)
    return _validate_zenodo_download_url(
        f"https://zenodo.org/records/{spec.record_id}/files/{quoted}?download=1"
    )


def _zenodo_declared_size(file_info: dict[str, Any]) -> int | None:
    size = file_info.get("size")
    if size is None:
        return None
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("Zenodo file size must be a non-negative integer.")
    if size > _ZENODO_MAX_ARCHIVE_BYTES:
        raise ValueError(
            f"Zenodo file size {size} exceeds the archive byte limit "
            f"({_ZENODO_MAX_ARCHIVE_BYTES})."
        )
    return size


def _checksum_parts(checksum: str | None) -> tuple[str, str] | None:
    if not checksum:
        return None
    if not isinstance(checksum, str):
        raise ValueError("Zenodo checksum must be a string.")

    algorithm, sep, expected = checksum.partition(":")
    if not sep:
        algorithm, expected = "md5", algorithm
    algorithm = algorithm.lower()
    if algorithm not in hashlib.algorithms_available:
        raise ValueError(f"Unsupported Zenodo checksum algorithm {algorithm!r}.")
    return algorithm, expected.lower()


def _file_matches_checksum(path: Path, checksum: str | None) -> bool:
    if not path.exists():
        return False

    parts = _checksum_parts(checksum)
    if parts is None:
        return True

    algorithm, expected = parts
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected


def _download_file(
    url: str,
    target: Path,
    *,
    expected_size: int | None,
    checksum: str | None,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    parts = _checksum_parts(checksum)
    digest = expected_digest = None
    if parts is not None:
        algorithm, expected_digest = parts
        digest = hashlib.new(algorithm)
    started_at = time.monotonic()
    bytes_downloaded = 0
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            with urllib.request.urlopen(
                url, timeout=_ZENODO_NETWORK_TIMEOUT_SECONDS
            ) as response:
                while True:
                    if time.monotonic() - started_at > _ZENODO_DOWNLOAD_TIMEOUT_SECONDS:
                        raise TimeoutError(
                            "Zenodo download exceeded the transfer time limit."
                        )
                    chunk = response.read(_ZENODO_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    bytes_downloaded += len(chunk)
                    byte_limit = (
                        expected_size
                        if expected_size is not None
                        else _ZENODO_MAX_ARCHIVE_BYTES
                    )
                    if bytes_downloaded > byte_limit:
                        raise ValueError(
                            "Zenodo download exceeded its declared or configured "
                            "archive byte limit."
                        )
                    tmp.write(chunk)
                    if digest is not None:
                        digest.update(chunk)

            if expected_size is not None and bytes_downloaded != expected_size:
                raise ValueError(
                    f"Zenodo download size mismatch: expected {expected_size} "
                    f"bytes, received {bytes_downloaded}."
                )
            if digest is not None and digest.hexdigest().lower() != expected_digest:
                raise ValueError(
                    f"Downloaded Zenodo file {target.name!r} failed checksum "
                    "validation."
                )
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _archive_stem(filename: str) -> str:
    path = Path(filename)
    suffixes = path.suffixes
    if len(suffixes) >= 2 and suffixes[-2:] in (
        [".tar", ".gz"],
        [".tar", ".bz2"],
        [".tar", ".xz"],
    ):
        return path.name[: -len("".join(suffixes[-2:]))]
    return path.stem


def _assert_safe_extract_path(destination: Path, member_name: str) -> None:
    path = PurePosixPath(member_name)
    windows_path = PureWindowsPath(member_name)
    if (
        not member_name
        or "\\" in member_name
        or path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"Unsafe archive member path: {member_name!r}.")
    target = (destination / member_name).resolve()
    root = destination.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Archive member escapes extraction directory: {member_name}")


def _check_archive_budget(
    destination: Path,
    members: list[tuple[str, int]],
) -> None:
    if len(members) > _ZENODO_MAX_ARCHIVE_MEMBERS:
        raise ValueError(
            f"Archive member count {len(members)} exceeds the limit "
            f"({_ZENODO_MAX_ARCHIVE_MEMBERS})."
        )
    expanded_bytes = sum(size for _, size in members)
    if expanded_bytes > _ZENODO_MAX_EXTRACTED_BYTES:
        raise ValueError(
            f"Archive expanded size {expanded_bytes} exceeds the byte limit "
            f"({_ZENODO_MAX_EXTRACTED_BYTES})."
        )
    free_bytes = shutil.disk_usage(destination.parent).free
    if expanded_bytes > free_bytes:
        raise ValueError(
            f"Archive requires {expanded_bytes} extracted bytes but the cache has "
            f"only {free_bytes} bytes free."
        )


def _normalized_archive_member(destination: Path, member_name: str) -> str:
    _assert_safe_extract_path(destination, member_name)
    return PurePosixPath(member_name).as_posix().rstrip("/")


def _preflight_zip(archive: zipfile.ZipFile, destination: Path) -> None:
    members: list[tuple[str, int]] = []
    destinations: set[str] = set()
    for member in archive.infolist():
        normalized = _normalized_archive_member(destination, member.filename)
        if normalized in destinations:
            raise ValueError(
                f"Archive contains duplicate member path: {member.filename!r}."
            )
        destinations.add(normalized)

        mode = member.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        is_directory = member.is_dir()
        if file_type == stat.S_IFLNK:
            raise ValueError(f"Archive member uses a link: {member.filename!r}.")
        if file_type not in (0, stat.S_IFREG, stat.S_IFDIR) or (
            file_type == stat.S_IFDIR and not is_directory
        ):
            raise ValueError(
                f"Archive member is not a regular file or directory: "
                f"{member.filename!r}."
            )
        members.append((member.filename, 0 if is_directory else member.file_size))
    _check_archive_budget(destination, members)


def _preflight_tar(archive: tarfile.TarFile, destination: Path) -> None:
    members: list[tuple[str, int]] = []
    destinations: set[str] = set()
    for member in archive.getmembers():
        normalized = _normalized_archive_member(destination, member.name)
        if normalized in destinations:
            raise ValueError(
                f"Archive contains duplicate member path: {member.name!r}."
            )
        destinations.add(normalized)
        if not (member.isfile() or member.isdir()):
            category = "link" if member.issym() or member.islnk() else "special file"
            raise ValueError(f"Archive member uses a {category}: {member.name!r}.")
        members.append((member.name, member.size if member.isfile() else 0))
    _check_archive_budget(destination, members)


def _extract_archive(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(
        tempfile.mkdtemp(prefix=f".{extract_dir.name}.", dir=extract_dir.parent)
    )

    try:
        if zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path) as archive:
                _preflight_zip(archive, tmp_dir)
                archive.extractall(tmp_dir)
        elif tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path) as archive:
                _preflight_tar(archive, tmp_dir)
                if hasattr(tarfile, "data_filter"):
                    archive.extractall(tmp_dir, filter="data")
                else:
                    archive.extractall(tmp_dir)
        else:
            raise ValueError(
                f"Zenodo file {archive_path.name!r} is not a supported ZIP/TAR archive."
            )

        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        os.replace(tmp_dir, extract_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise


def _prepare_zenodo_archive(
    spec: _ZenodoImageFolderSpec,
    data_dir: str | os.PathLike[str] | None,
) -> tuple[Path, str | None]:
    record = _fetch_zenodo_record(spec.record_id)
    file_info = _select_zenodo_file(record, spec.filename)
    checksum = file_info.get("checksum")
    expected_size = _zenodo_declared_size(file_info)
    download_url = _zenodo_download_url(spec, file_info)

    record_dir = _zenodo_record_dir(spec, data_dir)
    archive_path = record_dir / "files" / spec.filename
    extract_dir = record_dir / "extracted" / _archive_stem(spec.filename)
    lock_path = record_dir / "locks" / f"{spec.filename}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from filelock import FileLock
    except ImportError as exc:
        raise ImportError(
            "Zenodo source loading requires the 'filelock' package. Install "
            "justdata with the vision extra."
        ) from exc

    with FileLock(lock_path):
        if not _file_matches_checksum(archive_path, checksum):
            archive_path.unlink(missing_ok=True)
            logger.info(
                f"Downloading Zenodo record {spec.record_id} file {spec.filename}."
            )
            _download_file(
                download_url,
                archive_path,
                expected_size=expected_size,
                checksum=checksum,
            )
            if extract_dir.exists():
                shutil.rmtree(extract_dir)

        if not extract_dir.exists():
            logger.info(f"Extracting Zenodo archive {archive_path}.")
            _extract_archive(archive_path, extract_dir)

    return extract_dir, checksum


def _resolve_imagefolder_root(extract_dir: Path, splits: Sequence[str]) -> Path:
    if all((extract_dir / split).is_dir() for split in splits):
        return extract_dir

    candidates = [
        child
        for child in extract_dir.iterdir()
        if child.is_dir() and all((child / split).is_dir() for split in splits)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        names = ", ".join(sorted(candidate.name for candidate in candidates))
        raise ValueError(
            f"Multiple ImageFolder roots contain requested splits: {names}."
        )

    requested = ", ".join(splits)
    raise ValueError(
        f"Zenodo archive does not contain requested ImageFolder splits: {requested}."
    )


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS


def _effective_image_limits() -> tuple[int, int, int]:
    return (
        min(_ZENODO_MAX_IMAGE_FILE_BYTES, _decode._MAX_IMAGE_BYTES),
        min(_ZENODO_MAX_IMAGE_DIMENSION, _decode._MAX_IMAGE_DIM),
        min(_ZENODO_MAX_IMAGE_PIXELS, _decode._MAX_IMAGE_PIXELS),
    )


def _validate_image_file(path: Path) -> tuple[int, int]:
    max_bytes, max_dim, max_pixels = _effective_image_limits()
    return _decode.validate_image_file(
        path,
        max_bytes=max_bytes,
        max_dim=max_dim,
        max_pixels=max_pixels,
        label=f"Zenodo image {path}",
    )


def _split_class_dirs(split_dir: Path) -> list[Path]:
    return sorted(
        child
        for child in split_dir.iterdir()
        if child.is_dir() and not child.name.startswith(".")
    )


def _imagefolder_split_dirs(root: Path) -> list[Path]:
    return sorted(
        child
        for child in root.iterdir()
        if child.is_dir()
        and not child.name.startswith(".")
        and _split_class_dirs(child)
    )


def _imagefolder_class_to_label(root: Path) -> dict[str, np.int64]:
    class_names = sorted(
        {
            class_dir.name
            for split_dir in _imagefolder_split_dirs(root)
            for class_dir in _split_class_dirs(split_dir)
        }
    )
    if not class_names:
        raise ValueError("Zenodo ImageFolder archive does not contain class folders.")
    return {name: np.int64(index) for index, name in enumerate(class_names)}


def _imagefolder_records(
    root: Path,
    splits: Sequence[str],
    *,
    dataset_name: str,
    spec: _ZenodoImageFolderSpec,
    class_to_label: Mapping[str, np.int64],
) -> list[dict[str, Any]]:
    split_dirs = {split: root / split for split in splits}
    records: list[dict[str, Any]] = []
    for split in splits:
        split_records: list[dict[str, Any]] = []
        split_dir = split_dirs[split]
        class_dirs = _split_class_dirs(split_dir)
        unknown_classes = sorted(
            class_dir.name
            for class_dir in class_dirs
            if class_dir.name not in class_to_label
        )
        if unknown_classes:
            names = ", ".join(unknown_classes)
            raise ValueError(
                f"Zenodo ImageFolder split {split!r} contains classes absent from "
                f"the archive-wide vocabulary: {names}."
            )
        for class_dir in class_dirs:
            label = np.int64(class_to_label[class_dir.name])
            for path in sorted(class_dir.rglob("*")):
                if not _is_image_file(path):
                    continue
                _validate_image_file(path)
                relative_path = path.relative_to(root).as_posix()
                split_records.append(
                    {
                        "_path": os.fspath(path),
                        "label": label,
                        "metadata": {
                            "dataset": dataset_name,
                            "record_id": spec.record_id,
                            "archive": spec.filename,
                            "split": split,
                            "class_name": class_dir.name,
                            "class_index": label,
                            "filename": path.name,
                            "path": os.fspath(path),
                            "example_id": relative_path,
                        },
                    }
                )
        if not split_records:
            raise ValueError(f"Zenodo ImageFolder split {split!r} has no images.")
        records.extend(split_records)

    return records


class ZenodoImageFolderRecordSource:
    """Picklable random-access ``RecordSource`` over a validated Zenodo ImageFolder split."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        dataset_name: str,
        record_id: str,
        archive_filename: str,
        split: str,
        checksum: str | None = None,
    ) -> None:
        self._paths: tuple[str, ...] = tuple(str(rec["_path"]) for rec in records)
        self._labels: tuple[int, ...] = tuple(int(rec["label"]) for rec in records)
        self._metadata: tuple[dict[str, Any], ...] = tuple(
            dict(rec["metadata"]) for rec in records
        )
        self._dataset_name = str(dataset_name)
        self._record_id = str(record_id)
        self._archive_filename = str(archive_filename)
        self._split = str(split)
        self._checksum = checksum

    def __len__(self) -> int:
        return len(self._paths)

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx = _normalize_index(index, len(self._paths))
        return dict(self._metadata[idx])

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = _normalize_index(index, len(self._paths))
        max_bytes, max_dim, max_pixels = _effective_image_limits()
        image = _decode.decode_rgb_file(
            self._paths[idx],
            max_bytes=max_bytes,
            max_dim=max_dim,
            max_pixels=max_pixels,
            label=f"Zenodo image {self._paths[idx]}",
        )
        return {
            "image": image,
            "label": np.int64(self._labels[idx]),
            "metadata": dict(self._metadata[idx]),
        }

    def source_digest(self) -> str:
        payload = canonical_config_json(
            {
                "kind": "zenodo_imagefolder",
                "dataset": self._dataset_name,
                "record_id": self._record_id,
                "archive": self._archive_filename,
                "checksum": self._checksum,
                "split": self._split,
                "records": [
                    [str(meta["example_id"]), label]
                    for meta, label in zip(self._metadata, self._labels)
                ],
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_zenodo_imagefolder_splits(
    dataset_name: str,
    splits: Sequence[str],
    data_dir: str | os.PathLike[str] | None = None,
) -> list[ZenodoImageFolderRecordSource]:
    """Download, verify, extract, and open Zenodo ImageFolder splits as ``RecordSource``s."""
    spec = _parse_zenodo_spec(dataset_name)
    extract_dir, checksum = _prepare_zenodo_archive(spec, data_dir)
    root = _resolve_imagefolder_root(extract_dir, splits)
    class_to_label = _imagefolder_class_to_label(root)
    return [
        ZenodoImageFolderRecordSource(
            _imagefolder_records(
                root,
                [split],
                dataset_name=dataset_name,
                spec=spec,
                class_to_label=class_to_label,
            ),
            dataset_name=dataset_name,
            record_id=spec.record_id,
            archive_filename=spec.filename,
            split=split,
            checksum=checksum,
        )
        for split in splits
    ]


__all__ = [
    "ZenodoImageFolderRecordSource",
    "load_zenodo_imagefolder_splits",
]
