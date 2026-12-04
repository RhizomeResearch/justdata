"""Strictly JAX- and TF-free DCASE 2025 Task 1 RecordSource, parsers, and split-safety guards."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal
import warnings

from loguru import logger
import numpy as np

from justdata.acoustic.host.adapters import (
    CLIP_ID,
    DATASET,
    DURATION,
    END_TIME,
    EXAMPLE_ID,
    FILENAME,
    LABEL,
    METADATA,
    ORIGINAL_SAMPLE_RATE,
    PATH,
    SAMPLE_RATE,
    SOURCE_ID,
    SPLIT,
    START_TIME,
    WAVEFORM,
    adapt_acoustic_sample,
    infer_duration,
)
from justdata.acoustic.host.sources._dcase import DCASE_CLASSES
from justdata.core.executed_config import canonical_config_sha256
from justdata.core.protocols import SourceProvenance
from justdata.core.sources import normalize_record_index

if TYPE_CHECKING:
    from justdata.sources.tabular import TabularRecordSource

_SPLIT_COLUMNS: tuple[str, ...] = (SPLIT, "subset", "partition")
_WINDOW_COLUMNS: frozenset[str] = frozenset({START_TIME, END_TIME})


class SplitLeakageError(ValueError):
    """Raised when statistics or adaptation are requested on a forbidden DCASE split."""


known_train_devices: set[str] = {"A", "B", "C", "S1", "S2", "S3"}
real_devices: set[str] = {"A", "B", "C", "D"}
simulated_devices: set[str] = {
    "S1",
    "S2",
    "S3",
    "S4",
    "S5",
    "S6",
    "S7",
    "S8",
    "S9",
    "S10",
}

allow_stats_on_split: dict[str, bool] = {
    "dev_train_25": True,
    "dev_test": False,
    "eval": False,
}

_DEVICE_RE = re.compile(
    r"(?:^|[._\-/])(?P<device>unknown|s10|s[1-9]|[abcd])(?:$|[._\-/])",
    re.IGNORECASE,
)
_SCENE_SEP = r"[._\-/]"
_SCENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        name,
        re.compile(
            r"(?:^|[._\-/])"
            + re.escape(name).replace("_", _SCENE_SEP)
            + r"(?:$|[._\-/])"
        ),
    )
    for name in DCASE_CLASSES
)
_MISSING_VALUES: frozenset[str] = frozenset({"", "none", "null", "nan", "n/a", "na"})


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip()
    if text.lower() in _MISSING_VALUES:
        return None
    return text


def _row_value(row: Mapping[str, Any], *keys: str) -> str | None:
    lowered = {str(key).lower(): value for key, value in row.items()}
    for key in keys:
        value = row.get(key)
        if value is None:
            value = lowered.get(key.lower())
        parsed = _text(value)
        if parsed is not None:
            return parsed
    return None


def _filename_from_row(row: Mapping[str, Any]) -> str | None:
    value = _row_value(row, FILENAME, "file", "filename", "audio_filename")
    if value is not None:
        return Path(value.replace("\\", "/")).name
    path = _row_value(row, PATH, "audio_path", "filepath", "file_path")
    if path is None:
        return None
    return Path(path.replace("\\", "/")).name


def _stem_tokens(row: Mapping[str, Any]) -> list[str]:
    filename = _filename_from_row(row)
    if filename is None:
        return []
    return [token for token in re.split(r"[._\-/]+", Path(filename).stem) if token]


def _normalize_device(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = Path(value).stem.strip()
    if cleaned.lower() == "unknown":
        return "unknown"
    upper = cleaned.upper()
    if upper in real_devices or upper in simulated_devices:
        return upper
    return None


def _scene_from_filename(row: Mapping[str, Any]) -> str | None:
    filename = _filename_from_row(row)
    if filename is None:
        return None
    stem = Path(filename).stem.lower()
    for name, pattern in _SCENE_PATTERNS:
        if pattern.search(stem):
            return name
    return None


def parse_scene_from_row(row: Mapping[str, Any]) -> str | None:
    """Parse canonical DCASE scene label from explicit columns or filename tokens."""
    value = _row_value(row, "scene_label", "scene", "scene_name", "class_name")
    if value is None:
        value = _row_value(row, LABEL, "target")
    if value is not None:
        normalized = value.lower().replace("-", "_").replace(" ", "_")
        if normalized in DCASE_CLASSES:
            return normalized
        if normalized.isdigit():
            index = int(normalized)
            if 0 <= index < len(DCASE_CLASSES):
                return DCASE_CLASSES[index]
    return _scene_from_filename(row)


def parse_device_from_row(row: Mapping[str, Any]) -> str:
    """Parse canonical DCASE recording device from explicit columns or filename tokens."""
    value = _normalize_device(
        _row_value(
            row,
            "device",
            "device_id",
            "recording_device",
            "source_device",
            "domain",
        )
    )
    if value is not None:
        return value

    filename = _filename_from_row(row)
    if filename is not None:
        matches = list(_DEVICE_RE.finditer(filename))
        if matches:
            device = _normalize_device(matches[-1].group("device"))
            if device is not None:
                return device

    split = _row_value(row, SPLIT, "subset", "partition")
    if split == "eval":
        return "unknown"
    raise ValueError("Could not parse DCASE device from row.")


def parse_city_from_row(row: Mapping[str, Any]) -> str | None:
    """Parse recording city from explicit columns or DCASE filename convention."""
    value = _row_value(row, "city", "recording_city", "location_city")
    if value is not None:
        return value

    scene = parse_scene_from_row(row)
    if scene is None:
        return None
    tokens = _stem_tokens(row)
    scene_tokens = scene.split("_") if scene else []
    if (
        scene_tokens
        and [token.lower() for token in tokens[: len(scene_tokens)]] == scene_tokens
    ):
        tokens = tokens[len(scene_tokens) :]
    if tokens:
        candidate = tokens[0]
        if _normalize_device(candidate) is None and not candidate.isdigit():
            return candidate
    return None


def _parse_location_id(row: Mapping[str, Any]) -> str | None:
    value = _row_value(row, "location_id", "location", "recording_location")
    if value is not None:
        return value
    tokens = _stem_tokens(row)
    scene = parse_scene_from_row(row)
    if scene is None:
        return None
    offset = len(scene.split("_")) if scene else 0
    if len(tokens) > offset + 1:
        candidate = tokens[offset + 1]
        if _normalize_device(candidate) is None:
            return candidate
    return None


def _parse_segment_id(row: Mapping[str, Any]) -> str | None:
    value = _row_value(row, "segment_id", "segment", CLIP_ID)
    if value is not None:
        return value
    tokens = _stem_tokens(row)
    if tokens and _normalize_device(tokens[-1]) is not None:
        tokens = tokens[:-1]
    if tokens and tokens[-1].isdigit():
        return tokens[-1]
    return None


def parse_source_recording_id(row: Mapping[str, Any]) -> str | None:
    """Parse the source recording identifier used to prevent split/clip leakage."""
    value = _row_value(
        row,
        "source_recording_id",
        "original_recording_id",
        "recording_id",
        SOURCE_ID,
    )
    if value is not None:
        return value

    tokens = _stem_tokens(row)
    if not tokens:
        return None
    if _normalize_device(tokens[-1]) is not None:
        tokens = tokens[:-1]
    segment_id = _parse_segment_id(row)
    if segment_id is not None and tokens and tokens[-1] == segment_id:
        tokens = tokens[:-1]
    elif tokens and tokens[-1].isdigit():
        tokens = tokens[:-1]
    return "-".join(tokens) if tokens else None


def _device_type(device: str) -> Literal["real", "simulated", "unknown"]:
    if device in real_devices:
        return "real"
    if device in simulated_devices:
        return "simulated"
    return "unknown"


def _scene_id(scene_label: str | None) -> int | None:
    if scene_label is None:
        return None
    try:
        return DCASE_CLASSES.index(scene_label)
    except ValueError:
        return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    elif isinstance(value, np.generic):
        value = value.item()
    val = int(value)
    return val if val >= 0 else None


def _field_or_parse(
    sample: Mapping[str, Any],
    key: str,
    parser: Callable[[Mapping[str, Any]], Any],
) -> Any:
    if key in sample:
        return sample[key]
    return parser(sample)


def assert_stats_allowed(split: str, *, allow_override: bool = False) -> None:
    """Enforce DCASE 2025 Task 1 split-safety rules before computing statistics."""
    if split not in allow_stats_on_split:
        raise ValueError(f"Unknown DCASE 2025 split: {split!r}.")
    if allow_stats_on_split[split]:
        return
    message = (
        f"Statistics on split {split!r} are not DCASE 2025 Task 1 compliant. "
        "Use dev_train_25 for training, normalization statistics, and adaptation."
    )
    if allow_override:
        logger.warning(f"{message} Proceeding because allow_override=True.")
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return
    raise SplitLeakageError(message)


class DCASE2025Task1Adapter:
    """Picklable pure-NumPy ``HostTransform`` adapting DCASE 2025 Task 1 records."""

    dataset_name = "dcase2025_task1"
    class_names = DCASE_CLASSES
    allow_stats_on_split = allow_stats_on_split

    @property
    def is_stochastic(self) -> bool:
        return False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        del rng
        has_audio = any(key in sample for key in (WAVEFORM, "audio", PATH))
        result = (
            adapt_acoustic_sample(sample, dataset=self.dataset_name, label_key=None)
            if has_audio
            else dict(sample)
        )

        raw_metadata = result.get(METADATA)
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}

        split = sample.get(SPLIT)
        if split is None:
            split = _row_value(sample, SPLIT, "subset", "partition")
        filename = sample.get(FILENAME)
        if filename is None:
            filename = _filename_from_row(sample)

        scene_label = sample.get("scene_label")
        if scene_label is None:
            scene_label = parse_scene_from_row(sample)
        scene_label_text = _text(scene_label)

        scene_id = sample.get("scene_id")
        if scene_id is None:
            scene_id = _scene_id(scene_label_text)
        scene_id_int = _optional_int(scene_id)

        raw_device = sample.get("device")
        if raw_device is None:
            device = parse_device_from_row(sample)
        else:
            device = parse_device_from_row({**sample, "device": raw_device})

        device_type = _device_type(device)
        is_known = device in known_train_devices

        if LABEL in sample and sample[LABEL] is not None:
            result[LABEL] = np.int64(int(sample[LABEL]))
        elif scene_id_int is not None:
            result[LABEL] = np.int64(scene_id_int)

        metadata.update(
            {
                "dataset": self.dataset_name,
                "split": _text(split),
                "filename": _text(filename),
                "scene_label": scene_label_text,
                "scene_id": scene_id_int,
                "device": device,
                "device_type": device_type,
                "is_known_device": is_known,
                "city": _text(_field_or_parse(sample, "city", parse_city_from_row)),
                "location_id": _text(
                    _field_or_parse(sample, "location_id", _parse_location_id)
                ),
                "segment_id": _text(
                    _field_or_parse(sample, "segment_id", _parse_segment_id)
                ),
                "source_recording_id": _text(
                    _field_or_parse(
                        sample, "source_recording_id", parse_source_recording_id
                    )
                ),
                "fold": _text(sample.get("fold")),
            }
        )
        result[METADATA] = metadata
        return result


_ADAPTER = DCASE2025Task1Adapter()


def dcase2025_task1_adapter(
    sample: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    return _ADAPTER(sample, rng=rng)


def _resolve_manifest_path(
    dataset_name: str,
    data_dir: str | os.PathLike[str] | None,
) -> Path:
    if dataset_name.startswith("dcase2025:"):
        spec = dataset_name[len("dcase2025:") :]
        if spec:
            path = Path(spec).expanduser()
            if not path.is_absolute() and data_dir is not None:
                candidate = Path(data_dir).expanduser() / path
                if candidate.exists() or not path.exists():
                    path = candidate
        elif data_dir is not None:
            path = Path(data_dir).expanduser()
        else:
            raise ValueError("dcase2025: requires a manifest path or data_dir.")
    elif dataset_name != "dcase2025_task1":
        raise ValueError(
            f"Unsupported DCASE 2025 source name {dataset_name!r}; use "
            "'dcase2025:<path>' for a manifest path or 'dcase2025_task1' with "
            "data_dir."
        )
    elif data_dir is not None:
        path = Path(data_dir).expanduser()
    else:
        raise ValueError(
            "dcase2025_task1 loading requires data_dir or a dcase2025: manifest path."
        )

    if path.is_dir():
        for name in (
            "manifest.csv",
            "metadata.csv",
            "dcase2025_task1.csv",
            "manifest.tsv",
            "metadata.tsv",
            "manifest.jsonl",
            "metadata.jsonl",
        ):
            candidate = path / name
            if candidate.exists():
                return candidate
        raise ValueError(f"No DCASE manifest found in {path}.")
    return path


def _resolve_manifest_audio_path(
    value: str,
    manifest_path: Path,
    data_dir: str | os.PathLike[str] | None,
) -> str:
    """Resolve an audio path against the manifest directory, falling back to ``data_dir``."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return os.fspath(path)
    manifest_relative = manifest_path.parent / path
    if manifest_relative.exists() or data_dir is None:
        return os.fspath(manifest_relative)
    return os.fspath(Path(data_dir).expanduser() / path)


def _resolve_audio_path(
    row: Mapping[str, Any],
    manifest_path: Path,
    data_dir: str | os.PathLike[str] | None,
) -> str:
    value = _row_value(row, PATH, "audio_path", "filepath", "file_path", FILENAME)
    if value is None:
        raise ValueError(
            "DCASE manifest rows must contain a path, audio_path, or filename."
        )
    return _resolve_manifest_audio_path(value, manifest_path, data_dir)


def _float_value(value: str | None) -> float:
    return 0.0 if value is None else float(value)


def _record(
    row: Mapping[str, Any],
    manifest_path: Path,
    split: str,
    data_dir: str | os.PathLike[str] | None,
) -> dict[str, Any]:
    audio_path = _resolve_audio_path(row, manifest_path, data_dir)
    filename = _row_value(row, FILENAME, "filename") or Path(audio_path).name
    scene_label = parse_scene_from_row(row)
    scene_id = _scene_id(scene_label)
    device = parse_device_from_row({**row, SPLIT: split})
    segment_id = _parse_segment_id(row) or Path(filename).stem
    source_recording_id = parse_source_recording_id(row) or segment_id

    record: dict[str, Any] = {
        PATH: audio_path,
        SPLIT: split,
        DATASET: "dcase2025_task1",
        EXAMPLE_ID: _row_value(row, EXAMPLE_ID, "example_id")
        or f"{split}:{Path(filename).stem}",
        CLIP_ID: _row_value(row, CLIP_ID, "clip_id") or segment_id,
        SOURCE_ID: _row_value(row, SOURCE_ID, "source_id") or source_recording_id,
        START_TIME: _float_value(_row_value(row, START_TIME, "start")),
        END_TIME: _float_value(_row_value(row, END_TIME, "end")),
        FILENAME: filename,
        "scene_label": scene_label or "",
        "scene_id": -1 if scene_id is None else scene_id,
        "device": device,
        "device_type": _device_type(device),
        "is_known_device": device in known_train_devices,
        "city": parse_city_from_row(row) or "",
        "location_id": _parse_location_id(row) or "",
        "segment_id": segment_id,
        "source_recording_id": source_recording_id,
        "fold": _row_value(row, "fold") or "",
    }
    if scene_id is not None:
        record[LABEL] = int(scene_id)
    return record


# Index columns surfaced as record metadata (alongside dataset/split/example_id).
_STRING_METADATA_COLUMNS: tuple[str, ...] = (
    PATH,
    CLIP_ID,
    SOURCE_ID,
    FILENAME,
    "scene_label",
    "device",
    "device_type",
    "city",
    "location_id",
    "segment_id",
    "source_recording_id",
    "fold",
)
_METADATA_COLUMNS: tuple[str, ...] = (
    *_STRING_METADATA_COLUMNS,
    START_TIME,
    END_TIME,
    "scene_id",
    "is_known_device",
)


def _index_columns(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    import pyarrow as pa

    columns: dict[str, Any] = {
        name: pa.array([rec[name] for rec in records], pa.string())
        for name in (EXAMPLE_ID, *_STRING_METADATA_COLUMNS)
    }
    # float32 windows match the legacy metadata dtype, so Arrow filters see equal values.
    for name in (START_TIME, END_TIME):
        columns[name] = pa.array([rec[name] for rec in records], pa.float32())
    columns["scene_id"] = pa.array([rec["scene_id"] for rec in records], pa.int64())
    columns["is_known_device"] = pa.array(
        [rec["is_known_device"] for rec in records], pa.bool_()
    )
    return columns


class DCASE2025RecordSource:
    """Picklable JAX-free ``RecordSource`` over a DCASE 2025 Task 1 manifest split.

    The index is an in-memory ``TabularRecordSource``, so ``get_record_metadata`` and
    streamed ``MetadataFilter`` columns never open audio files. ``decode_audio=True``
    decodes only the manifest window; ``decode_audio=False`` emits ``path`` and window
    bounds for ``HostStage.preprocess`` decoding.
    """

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        split: str,
        dataset_name: str = "dcase2025_task1",
        manifest_path: str | os.PathLike[str] | None = None,
        decode_audio: bool = True,
        max_samples: int | None = None,
        allow_ffmpeg: bool = True,
    ) -> None:
        from justdata.acoustic.host.decoding import _resolve_max_samples
        from justdata.sources.tabular import from_columns

        _resolve_max_samples(max_samples)
        rows = [dict(r) for r in records]
        self._split = str(split)
        self._dataset_name = str(dataset_name)
        self._index: TabularRecordSource = from_columns(
            _index_columns(rows),
            dataset_name=self._dataset_name,
            split=self._split,
            metadata_columns=_METADATA_COLUMNS,
        )
        self._labels: np.ndarray | None = (
            np.asarray([int(r.get(LABEL, -1)) for r in rows], dtype=np.int64)
            if any(LABEL in r for r in rows)
            else None
        )
        self._manifest_path = (
            os.fspath(manifest_path) if manifest_path is not None else None
        )
        self._decode_audio = bool(decode_audio)
        self._max_samples = max_samples
        self._allow_ffmpeg = bool(allow_ffmpeg)

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._index)

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        """Return full DCASE manifest metadata without decoding the audio file."""
        meta = dict(self._index.get_record_metadata(index))
        meta[START_TIME] = np.float32(meta[START_TIME])
        meta[END_TIME] = np.float32(meta[END_TIME])
        meta["scene_id"] = np.int64(meta["scene_id"])
        meta["is_known_device"] = np.bool_(meta["is_known_device"])
        return meta

    def metadata_column_paths(self) -> Mapping[str, tuple[str, ...]]:
        return self._index.metadata_column_paths()

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[Any]:
        return self._index.iter_metadata_batches(columns)

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, len(self))
        meta = dict(self.get_record_metadata(idx))
        start_time = float(meta[START_TIME])
        end_time = float(meta[END_TIME])
        if self._decode_audio:
            from justdata.acoustic.host.decoding import AudioDecoder

            decoder = AudioDecoder(
                max_samples=self._max_samples, allow_ffmpeg=self._allow_ffmpeg
            )
            waveform, sample_rate = decoder.decode_window(
                meta[PATH], start_time=start_time, end_time=end_time
            )
            duration = infer_duration(int(waveform.shape[0]), int(sample_rate))
            meta[ORIGINAL_SAMPLE_RATE] = sample_rate
            meta[DURATION] = duration
            sample: dict[str, Any] = {
                WAVEFORM: waveform,
                SAMPLE_RATE: sample_rate,
                DURATION: duration,
                METADATA: meta,
            }
        else:
            sample = {
                PATH: meta[PATH],
                START_TIME: start_time,
                END_TIME: end_time,
                METADATA: meta,
            }
        if self._labels is not None:
            sample[LABEL] = np.int64(self._labels[idx])
        return sample

    def record_keys(self) -> frozenset[str]:
        keys = (
            {WAVEFORM, SAMPLE_RATE, DURATION, METADATA}
            if self._decode_audio
            else {PATH, START_TIME, END_TIME, METADATA}
        )
        if self._labels is not None:
            keys.add(LABEL)
        return frozenset(keys)

    def source_digest(self) -> str:
        if self._manifest_path is None:
            index_digest = self._index.source_digest()
            assert index_digest is not None  # from_columns sources are verified
            return canonical_config_sha256(
                {
                    "kind": "dcase2025_task1",
                    "index": index_digest,
                    "decode_audio": self._decode_audio,
                }
            )
        with open(self._manifest_path, "rb") as handle:
            manifest_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        return canonical_config_sha256(
            {
                "kind": "dcase2025_task1",
                "manifest_sha256": manifest_sha256,
                "dataset": self._dataset_name,
                "split": self._split,
                "length": len(self),
                "decode_audio": self._decode_audio,
            }
        )

    def provenance(self) -> SourceProvenance:
        return SourceProvenance("verified", self.source_digest())

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "dcase2025_task1",
            "dataset": self._dataset_name,
            "split": self._split,
            "num_examples": len(self),
            "provenance": "verified",
            "decode_audio": self._decode_audio,
        }


def _manifest_header(path: Path) -> list[str]:
    if path.suffix.lower() == ".jsonl":
        keys: dict[str, None] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, dict):
                        keys.update(dict.fromkeys(str(key) for key in row))
        return list(keys)
    dialect = csv.excel_tab if path.suffix.lower() in {".tsv", ".tab"} else csv.excel
    with path.open("r", encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle, dialect=dialect), [])


def _read_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    """Read manifest rows keeping every column but the window bounds as strings."""
    from justdata.sources.tabular import from_manifest

    string_columns = [
        name for name in _manifest_header(manifest_path) if name not in _WINDOW_COLUMNS
    ]
    index = from_manifest(
        manifest_path,
        split=None,
        split_column=None,
        path_columns=(),
        string_columns=string_columns,
        metadata_columns=(),
    )
    return index.table.to_pylist()


def _require_uniform_split_values(
    split_values: Sequence[str | None], manifest_path: Path
) -> None:
    """Reject manifests in which only some rows carry a split value.

    A split-less row is served to every requested split. That is only safe when no row
    names a split; otherwise separately loaded splits (for example a stats split and a
    test split) would share it.
    """
    missing = [index for index, value in enumerate(split_values) if not value]
    if missing and len(missing) < len(split_values):
        columns = "/".join(_SPLIT_COLUMNS)
        raise ValueError(
            f"DCASE manifest {manifest_path} mixes rows with and without a split "
            f"value ({columns} columns): data row {missing[0] + 1} has none. Give every "
            "row a split value, or none of them to serve all rows to every split."
        )


def load_dcase2025_task1_splits(
    dataset_name: str,
    splits: Sequence[str],
    data_dir: str | os.PathLike[str] | None = None,
    *,
    decode_audio: bool = True,
    max_samples: int | None = None,
    allow_ffmpeg: bool = True,
) -> list[DCASE2025RecordSource]:
    """Load DCASE 2025 Task 1 manifest splits as deterministic ``DCASE2025RecordSource``s."""
    manifest_path = _resolve_manifest_path(dataset_name, data_dir)
    rows = _read_manifest_rows(manifest_path)
    row_splits = [_row_value(row, *_SPLIT_COLUMNS) for row in rows]
    _require_uniform_split_values(row_splits, manifest_path)
    sources: list[DCASE2025RecordSource] = []
    for split in splits:
        split_rows = [
            row
            for row, row_split in zip(rows, row_splits, strict=True)
            if (row_split or split) == split
        ]
        records = [_record(row, manifest_path, split, data_dir) for row in split_rows]
        sources.append(
            DCASE2025RecordSource(
                records,
                split=split,
                manifest_path=manifest_path,
                decode_audio=decode_audio,
                max_samples=max_samples,
                allow_ffmpeg=allow_ffmpeg,
            )
        )
    return sources


__all__ = [
    "DCASE_CLASSES",
    "DCASE2025RecordSource",
    "DCASE2025Task1Adapter",
    "SplitLeakageError",
    "allow_stats_on_split",
    "assert_stats_allowed",
    "dcase2025_task1_adapter",
    "known_train_devices",
    "load_dcase2025_task1_splits",
    "parse_city_from_row",
    "parse_device_from_row",
    "parse_scene_from_row",
    "parse_source_recording_id",
    "real_devices",
    "simulated_devices",
]
