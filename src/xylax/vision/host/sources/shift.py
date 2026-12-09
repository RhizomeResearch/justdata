"""SHIFT discrete-release RecordSource reading Scalabel labels and stored ZIP members in place.

The layout under the root mirrors the Hugging Face dataset repository
(``<root>/discrete/images/<split>/<view>/{img,semseg,depth,flow}.zip`` plus
``det_2d.json``, ``det_3d.json``, ``det_insseg_2d.json``), so an ``hf download`` of the
selected files, or an existing devkit-layout directory, is usable as is. Each source file
is indexed once into an Arrow IPC part row-aligned to ``det_2d.json``; records read every
archive member with one positional read and decode SHIFT encodings into the
dataset-agnostic per-sample contract (``image``, ``instances``, ``camera``, ``mask``,
``depth``, ``flow``, ``metadata``).
"""

from __future__ import annotations

import codecs
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import tempfile
import threading
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, get_args
import weakref
import zipfile
import zlib

import numpy as np

from xylax.core.protocols import RecordSource, SourceProvenance
from xylax.core.sources import (
    normalize_record_index,
    parse_uri_bool,
    parse_uri_list,
    root_relative_stat_entry,
    source_cache_dir,
    split_uri_options,
    stream_sha256_entries,
)
from xylax.vision.host.sources._shift_views import ShiftView

if TYPE_CHECKING:
    import pyarrow as pa

    from xylax.sources.arrow import ArrowIPCRecordSource
    from xylax.sources.tabular import TabularRecordSource

ShiftAnnotation = Literal["semseg", "depth", "flow", "det_3d", "det_insseg_2d"]
ShiftSplit = Literal["train", "val"]

SHIFT_REPO_ID = "RhizomeResearch/SHIFT"
SHIFT_SEMANTIC_CLASS_NAMES: tuple[str, ...] = (
    "unlabeled",
    "building",
    "fence",
    "other",
    "pedestrian",
    "pole",
    "road line",
    "road",
    "sidewalk",
    "vegetation",
    "vehicle",
    "wall",
    "traffic sign",
    "sky",
    "ground",
    "bridge",
    "rail track",
    "guard rail",
    "traffic light",
    "static",
    "dynamic",
    "water",
    "terrain",
)
SHIFT_SEMANTIC_CLASS_VALUES: tuple[int, ...] = tuple(
    range(len(SHIFT_SEMANTIC_CLASS_NAMES))
)
SHIFT_INSTANCE_CLASS_NAMES: tuple[str, ...] = (
    "pedestrian",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
)
SHIFT_INSTANCE_CLASS_VALUES: tuple[int, ...] = tuple(
    range(len(SHIFT_INSTANCE_CLASS_NAMES))
)

_SHIFT_PREFIX = "shift:"
_URI_OPTIONS = ("annotations", "download", "revision")
_DATASET = "shift"
_DET_2D = "det_2d.json"
# Index part of the per-frame metadata derived from det_2d.json; no SHIFT file has this name.
_METADATA_PART = "metadata"
# Bumping either value rebuilds indexes (format) or changes source digests (decode
# conventions), so caches never mix outputs of different conventions.
_INDEX_FORMAT = 1
_DECODE_VERSION = 1
_PART_METADATA_KEY = b"xylax.shift"
_JSON_CHUNK_BYTES = 1 << 20
# Real frames are well under 1 MiB; the cap bounds memory on malformed input, which
# would otherwise be buffered to the end of the file while waiting for a closing brace.
_MAX_JSON_VALUE_CHARS = 64 << 20
_PART_BATCH_ROWS = 1024
_HUB_SIZE_TIMEOUT_SECONDS = 5.0

_LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")
_LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"
_ZIP_FLAG_ENCRYPTED = 0x1
_MAX_RLE_VALUE_CHARS = 12
# CARLA camera axes (x forward, y right, z up) of a camera-frame point (x right, y down,
# z forward); SHIFT extrinsics pose that CARLA frame in a left-handed world.
_CAMERA_TO_CARLA = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
# Mirroring the world y axis turns CARLA's left-handed world into a right-handed one
# (x forward, y left, z up), so the emitted camera-to-world transform is a proper rigid motion.
_MIRROR_WORLD_Y = np.diag([1.0, -1.0, 1.0, 1.0])


def _literal_names(values: Sequence[str], alias: Any, *, item: str) -> tuple[str, ...]:
    """Check a sequence of ``alias`` values: not a bare string, no repeated value."""
    from xylax.sources._types import validate_literal

    if isinstance(values, str):
        raise TypeError(f"{item}s must be a sequence of {item} names, not a string.")
    names = tuple(
        validate_literal(value, alias, name=f"SHIFT {item}") for value in values
    )
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate SHIFT {item}s: {duplicates}.")
    return names


def _normalize_annotations(annotations: Sequence[str]) -> tuple[ShiftAnnotation, ...]:
    requested = _literal_names(annotations, ShiftAnnotation, item="annotation")
    return tuple(name for name in get_args(ShiftAnnotation) if name in requested)


def _split_directory(split: str, view: str) -> str:
    return f"discrete/images/{split}/{view}"


def decode_coco_rle_counts(counts: str | bytes) -> np.ndarray:
    """Decode a COCO compressed RLE string into ``int64`` run lengths.

    Runs alternate background and foreground, starting with background, over the
    column-major (Fortran-order) flattened mask, as in ``pycocotools``.
    """
    raw = counts.encode("ascii") if isinstance(counts, str) else bytes(counts)
    chars = np.frombuffer(raw, dtype=np.uint8).astype(np.int64) - 48
    if chars.size == 0:
        return np.zeros(0, dtype=np.int64)
    if chars.min() < 0 or chars.max() > 63:
        raise ValueError("COCO RLE counts hold a character outside '0'..'o'.")
    ends = (chars & 0x20) == 0
    if not ends[-1]:
        raise ValueError("COCO RLE counts end inside a value.")
    end_positions = np.flatnonzero(ends)
    starts = np.concatenate(([0], end_positions[:-1] + 1))
    lengths = end_positions - starts + 1
    if lengths.max() > _MAX_RLE_VALUE_CHARS:
        raise ValueError("COCO RLE counts hold an out-of-range value.")
    # Each character carries 5 bits, least-significant group first.
    shifts = 5 * (np.arange(chars.size) - np.repeat(starts, lengths))
    values = np.add.reduceat((chars & 0x1F) << shifts, starts)
    negative = (chars[end_positions] & 0x10) != 0
    values[negative] -= np.left_shift(1, 5 * lengths[negative])
    # From the fourth value on, each count is stored as a delta to the count two back.
    runs = values.copy()
    if runs.size > 3:
        runs[3::2] = np.cumsum(values[1::2])[1:]
    if runs.size > 4:
        runs[4::2] = np.cumsum(values[2::2])[1:]
    return runs


def _mask_index_map(rles: Sequence[str], height: int, width: int) -> np.ndarray:
    """Rasterize disjoint per-instance RLE masks into one ``int16`` index map (-1 background)."""
    if len(rles) > np.iinfo(np.int16).max:
        raise ValueError(
            f"{len(rles)} instance masks exceed the int16 index map capacity."
        )
    area = height * width
    starts: list[np.ndarray] = [np.zeros(0, dtype=np.int64)]
    stops: list[np.ndarray] = [np.zeros(0, dtype=np.int64)]
    labels: list[np.ndarray] = [np.zeros(0, dtype=np.int16)]
    for row, counts in enumerate(rles):
        runs = decode_coco_rle_counts(counts)
        # Bounding every run by the area keeps the int64 cumulative sum below from
        # wrapping around to a plausible total.
        if runs.size and (runs.min() < 0 or runs.max() > area):
            raise ValueError(
                f"Instance mask {row} has an RLE run outside 0..{height}x{width}."
            )
        bounds = np.cumsum(runs)
        if runs.size == 0 or bounds[-1] != area:
            raise ValueError(
                f"Instance mask {row} RLE runs cover {int(bounds[-1]) if runs.size else 0} "
                f"pixels, not {height}x{width}={area}."
            )
        begin, end = (bounds - runs)[1::2], bounds[1::2]
        keep = end > begin
        starts.append(begin[keep])
        stops.append(end[keep])
        labels.append(np.full(int(keep.sum()), row, dtype=np.int16))
    start = np.concatenate(starts)
    stop = np.concatenate(stops)
    label = np.concatenate(labels)
    order = np.argsort(start, kind="stable")
    start, stop, label = start[order], stop[order], label[order]
    overlap = np.flatnonzero(start[1:] < stop[:-1])
    if overlap.size:
        first = int(overlap[0])
        raise ValueError(
            f"Instance masks {int(label[first])} and {int(label[first + 1])} overlap; "
            "masks must be disjoint."
        )
    # Sorted disjoint runs interleave with background gaps into one run-length row.
    values = np.full(2 * label.size + 1, -1, dtype=np.int16)
    values[1::2] = label
    lengths = np.empty(2 * label.size + 1, dtype=np.int64)
    lengths[0::2] = np.concatenate((start, [area])) - np.concatenate(([0], stop))
    lengths[1::2] = stop - start
    flat = np.repeat(values, lengths)
    return np.ascontiguousarray(flat.reshape(width, height).T)


def _quaternion_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _axis_quaternion(angle: np.ndarray, axis: int) -> np.ndarray:
    quaternion = np.zeros((angle.shape[0], 4))
    quaternion[:, 0] = np.cos(angle / 2)
    quaternion[:, 1 + axis] = np.sin(angle / 2)
    return quaternion


def _boxes_3d(raw: np.ndarray) -> np.ndarray:
    """Convert Scalabel ``(orientation, location, dimension)`` rows to ``float32[N, 10]``.

    Rows are ``(center xyz, length, height, width, quaternion wxyz)`` with the
    box-to-camera rotation ``Rx(rx) @ Rz(rz) @ Ry(ry)`` of Scalabel's corner code and
    ``dimension = (height, width, length)``; local +x is the heading.
    """
    orientation, location, dimension = raw[:, 0:3], raw[:, 3:6], raw[:, 6:9]
    quaternion = _quaternion_product(
        _quaternion_product(
            _axis_quaternion(orientation[:, 0], 0),
            _axis_quaternion(orientation[:, 2], 2),
        ),
        _axis_quaternion(orientation[:, 1], 1),
    )
    quaternion[quaternion[:, 0] < 0] *= -1.0
    size = dimension[:, [2, 0, 1]]
    return np.concatenate((location, size, quaternion), axis=1).astype(np.float32)


def _rotation(axis: int, angle: float) -> np.ndarray:
    """Right-handed rotation by ``angle`` radians about axis 0 (x), 1 (y), or 2 (z)."""
    cos, sin = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    matrix = np.eye(3)
    matrix[i, i] = matrix[j, j] = cos
    matrix[i, j], matrix[j, i] = -sin, sin
    return matrix


def _camera_to_world(location: np.ndarray, rotation_degrees: np.ndarray) -> np.ndarray:
    """Right-handed camera-to-world ``float32[4, 4]`` from SHIFT frame extrinsics."""
    roll, pitch, yaw = np.radians(rotation_degrees)
    rotation = _rotation(2, yaw) @ _rotation(1, pitch) @ _rotation(0, roll)
    transform = np.eye(4)
    transform[:3, :3] = rotation @ _CAMERA_TO_CARLA
    transform[:3, 3] = location
    return (_MIRROR_WORLD_Y @ transform).astype(np.float32)


def _intrinsics(focal: np.ndarray, center: np.ndarray, skew: float) -> np.ndarray:
    return np.array(
        [[focal[0], skew, center[0]], [0.0, focal[1], center[1]], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _decode_semseg(payload: memoryview, *, source: str) -> np.ndarray:
    from xylax.vision.host.decode import decode_rgb_bytes

    # SHIFT stores class ids in the red channel of an RGB PNG.
    return np.ascontiguousarray(decode_rgb_bytes(payload, source=source)[..., 0])


def _decode_depth(payload: memoryview, *, source: str) -> np.ndarray:
    from xylax.vision.host.decode import decode_rgb_bytes

    rgb = decode_rgb_bytes(payload, source=source)
    red, green, blue = (rgb[..., channel].astype(np.uint32) for channel in range(3))
    # The devkit's float32 formula: 24-bit fixed point over a 1000 m range. The
    # integer is below 2**24, so one float32 cast is exact and matches it bit for bit.
    depth = (red | green << 8 | blue << 16).astype(np.float32)
    depth /= 16777216
    depth *= 1000
    return depth


def _decode_flow(payload: memoryview, *, source: str) -> np.ndarray:
    from xylax.vision.host.decode import validate_image_dimensions

    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        if archive.files != ["flow"]:
            raise ValueError(f"{source} must hold exactly one 'flow' array.")
        # Validate the declared shape before NumPy allocates the array.
        with archive.zip.open("flow.npy") as member:
            version = np.lib.format.read_magic(member)
            read_header = (
                np.lib.format.read_array_header_1_0
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            shape, _, dtype = read_header(member)
        if len(shape) != 3 or shape[2] != 2 or dtype.kind != "f":
            raise ValueError(
                f"{source} flow must be a float [H, W, 2] array; got {dtype} {shape}."
            )
        height, width = int(shape[0]), int(shape[1])
        validate_image_dimensions(width, height, source=source)
        flow = archive["flow"]
    # CARLA-normalized displacement from the previous simulator frame to this one.
    # Per-channel in-place scaling avoids NumPy's slow length-2 broadcast inner loop.
    out = flow.astype(np.float32)
    out[..., 0] *= np.float32(width / 2)
    out[..., 1] *= np.float32(-height / 2)
    return out


def _image_bytes(payload: memoryview, *, source: str) -> bytes:
    return bytes(payload)


def _decode_boxes_3d(row: Mapping[str, Any], part: Mapping[str, Any]) -> np.ndarray:
    return _boxes_3d(row["boxes_3d"].reshape(-1, 9))


def _decode_mask_index_map(
    row: Mapping[str, Any], part: Mapping[str, Any]
) -> np.ndarray:
    width, height = part["image_size"]
    return _mask_index_map(row["rle_counts"], height, width)


@dataclass(frozen=True)
class _ArchiveFile:
    """A stored ZIP of per-frame members, each decoded into the record under ``key``.

    Members are named ``<video>/<frame:08d>_<group>_<view>.<extension>``.
    """

    group: str
    extension: str
    key: str
    decode: Callable[..., Any]

    @property
    def name(self) -> str:
        return f"{self.group}.zip"

    def member_name(self, view: str, video: str, frame_index: int) -> str:
        return f"{video}/{frame_index:08d}_{self.group}_{view}.{self.extension}"

    def member_pattern(self, view: str) -> re.Pattern[str]:
        group, view, extension = map(re.escape, (self.group, view, self.extension))
        return re.compile(rf"([^/]+)/(\d{{8}})_{group}_{view}\.{extension}")

    def build(
        self, spill: _Spill, path: Path, view: str, frames: _Frames
    ) -> dict[str, Any]:
        return _build_archive(spill, path, self, view, frames)


@dataclass(frozen=True)
class _LabelFile:
    """A Scalabel file whose part rows decode into ``instances[key]``.

    ``decode`` takes the part row and the part's metadata.
    """

    name: str
    key: str
    build: Callable[[_Spill, Path, str, _Frames], dict[str, Any]]
    decode: Callable[[Mapping[str, Any], Mapping[str, Any]], np.ndarray]


@dataclass(frozen=True)
class _Frames:
    """``det_2d.json`` frame identities every dependent part must match row by row."""

    videos: list[str]
    frame_indices: np.ndarray
    track_ids: np.ndarray
    offsets: np.ndarray

    @classmethod
    def from_det_2d(cls, table: pa.Table) -> _Frames:
        track_ids = table.column("track_ids").combine_chunks()
        return cls(
            videos=table.column("video").to_pylist(),
            frame_indices=table.column("frame_index").to_numpy(),
            track_ids=track_ids.flatten().to_numpy(),
            offsets=track_ids.offsets.to_numpy(),
        )


class _JsonStream:
    """Bounded-memory JSON tokenizer over a byte stream that hashes every byte it reads."""

    _WHITESPACE = re.compile(r"[ \t\n\r]*")
    _NUMBER_TAIL = re.compile(r"[0-9.eE+\-]*")

    def __init__(self, handle: BinaryIO, path: Path) -> None:
        self._handle = handle
        self._path = path
        self._hasher = hashlib.sha256()
        self._text = codecs.getincrementaldecoder("utf-8")()
        self._decoder = json.JSONDecoder()
        self._buffer = ""
        self._pos = 0
        self._dropped = 0
        self._eof = False

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def error(self, message: str) -> ValueError:
        return ValueError(
            f"{self._path}: {message} at character {self._dropped + self._pos}."
        )

    def _fill(self) -> bool:
        if self._eof:
            return False
        chunk = self._handle.read(_JSON_CHUNK_BYTES)
        self._hasher.update(chunk)
        self._eof = not chunk
        self._dropped += self._pos
        self._buffer = self._buffer[self._pos :] + self._text.decode(
            chunk, final=self._eof
        )
        self._pos = 0
        return True

    def peek(self) -> str:
        """Skip whitespace and return the next character, or ``""`` at end of input."""
        while True:
            match = self._WHITESPACE.match(self._buffer, self._pos)
            assert match is not None
            self._pos = match.end()
            if self._pos < len(self._buffer):
                return self._buffer[self._pos]
            if not self._fill():
                return ""

    def expect(self, *chars: str) -> str:
        char = self.peek()
        if not char or char not in chars:
            raise self.error(f"expected one of {list(chars)}, found {char!r}")
        self._pos += 1
        return char

    def value(self) -> Any:
        self.peek()
        while True:
            try:
                value, end = self._decoder.raw_decode(self._buffer, self._pos)
            except json.JSONDecodeError as exc:
                # A value cut at the buffer edge fails within its longest partial token
                # (``-Infinit``) of the end, or as a string reported at its start; any
                # other error is malformed input that more bytes cannot fix.
                cut = exc.msg.startswith("Unterminated string") or len(
                    self._buffer
                ) - exc.pos < len("-Infinity")
                if cut and self._fill_value():
                    continue
                raise self.error(f"invalid JSON ({exc.msg})") from exc
            # A number cut at the buffer edge decodes as its prefix (``1.`` or ``1e+``
            # decode as ``1``), so refill while only number characters follow it.
            if self._NUMBER_TAIL.fullmatch(self._buffer, end) and self._fill_value():
                continue
            self._pos = end
            return value

    def _fill_value(self) -> bool:
        if len(self._buffer) - self._pos > _MAX_JSON_VALUE_CHARS:
            raise self.error(f"a JSON value exceeds {_MAX_JSON_VALUE_CHARS} characters")
        return self._fill()


def _stream_scalabel(
    path: Path, on_frame: Callable[[Mapping[str, Any]], None]
) -> tuple[dict[str, Any], str]:
    """Stream a Scalabel ``{"frames": [...], "config": {...}}`` file frame by frame.

    Memory stays bounded by one read chunk plus one frame. Returns the ``config``
    object and the file's SHA-256 (computed in the same pass).
    """
    with path.open("rb") as handle:
        stream = _JsonStream(handle, path)
        stream.expect("{")
        seen: dict[str, Any] = {}
        if stream.peek() == "}":
            stream.expect("}")
        else:
            while True:
                key = stream.value()
                if not isinstance(key, str) or key in seen:
                    raise stream.error(f"unexpected object key {key!r}")
                stream.expect(":")
                if key == "frames":
                    stream.expect("[")
                    if stream.peek() == "]":
                        stream.expect("]")
                    else:
                        while True:
                            frame = stream.value()
                            if not isinstance(frame, dict):
                                raise stream.error("expected a frame object")
                            on_frame(frame)
                            if stream.expect(",", "]") == "]":
                                break
                    seen[key] = True
                else:
                    seen[key] = stream.value()
                if stream.expect(",", "}") == "}":
                    break
        if stream.peek():
            raise stream.error("unexpected data after the top-level object")
    config = seen.get("config")
    if "frames" not in seen or not isinstance(config, dict):
        raise ValueError(f"{path} is not a Scalabel file with 'frames' and 'config'.")
    categories = [category.get("name") for category in config.get("categories", ())]
    if tuple(categories) != SHIFT_INSTANCE_CLASS_NAMES:
        raise ValueError(
            f"{path} declares categories {categories}; SHIFT expects "
            f"{list(SHIFT_INSTANCE_CLASS_NAMES)}."
        )
    return config, stream.hexdigest()


def _config_image_size(config: Mapping[str, Any], path: Path) -> list[int]:
    size = config.get("imageSize")
    if not isinstance(size, dict):
        raise ValueError(f"{path} config has no imageSize.")
    return [int(size["width"]), int(size["height"])]


def _frame_identity(frame: Mapping[str, Any], view: str, path: Path) -> tuple[str, int]:
    video, index, name = (
        frame.get("videoName"),
        frame.get("frameIndex"),
        frame.get("name"),
    )
    if (
        not isinstance(video, str)
        or not video
        or isinstance(index, bool)
        or not isinstance(index, int)
        or index < 0
    ):
        raise ValueError(f"{path} has a frame without a valid videoName/frameIndex.")
    if name != f"{index:08d}_img_{view}.jpg":
        raise ValueError(
            f"{path} frame {video}/{index:08d} is named {name!r}, not a {view!r} image."
        )
    return video, index


def _frame_labels(frame: Mapping[str, Any], path: Path) -> list[Mapping[str, Any]]:
    labels = frame.get("labels")
    if not isinstance(labels, list):
        raise ValueError(
            f"{path} frame {frame.get('videoName')}/{frame.get('frameIndex')} has no "
            "labels list."
        )
    return labels


class _Spill:
    """Write an index part to a temporary IPC file, then publish it atomically.

    Footer and schema metadata must be known when a writer opens, but streamed parts
    learn their fingerprint and counts only at the end, so batches spill to a first
    file and are copied into the published one under the final schema metadata.
    """

    def __init__(self, target: Path) -> None:
        self._target = target
        self._paths: list[Path] = []
        self._sink: Any = None
        self._writer: Any = None
        self._rows: list[Any] = []
        self._to_batch: Callable[[list[Any]], pa.RecordBatch] | None = None

    def _temporary(self) -> Path:
        handle, name = tempfile.mkstemp(
            prefix=f".{self._target.name}.", suffix=".tmp", dir=self._target.parent
        )
        os.close(handle)
        path = Path(name)
        self._paths.append(path)
        return path

    def write(self, batch: pa.RecordBatch) -> None:
        import pyarrow as pa
        import pyarrow.ipc as ipc

        if self._writer is None:
            self._sink = pa.OSFile(os.fspath(self._temporary()), "wb")
            self._writer = ipc.new_file(self._sink, batch.schema)
        self._writer.write_batch(batch)

    def append(self, row: Any, to_batch: Callable[[list[Any]], pa.RecordBatch]) -> None:
        """Buffer ``row``; every ``_PART_BATCH_ROWS`` rows are written by ``to_batch``."""
        self._rows.append(row)
        self._to_batch = to_batch
        if len(self._rows) >= _PART_BATCH_ROWS:
            self._flush()

    def _flush(self) -> None:
        if self._rows:
            assert self._to_batch is not None
            self.write(self._to_batch(self._rows))
            self._rows = []

    def commit(self, metadata: Mapping[str, Any]) -> None:
        import pyarrow as pa
        import pyarrow.ipc as ipc

        self._flush()
        if self._writer is None:
            raise ValueError(f"Index part {self._target} has no rows.")
        self._writer.close()
        self._sink.close()
        published = self._temporary()
        with pa.memory_map(os.fspath(self._paths[0]), "r") as source:
            reader = ipc.open_file(source)
            schema = reader.schema.with_metadata(
                {_PART_METADATA_KEY: json.dumps(dict(metadata), sort_keys=True)}
            )
            with (
                pa.OSFile(os.fspath(published), "wb") as sink,
                ipc.new_file(sink, schema) as writer,
            ):
                for index in range(reader.num_record_batches):
                    batch = reader.get_batch(index)
                    writer.write_batch(
                        pa.RecordBatch.from_arrays(batch.columns, schema=schema)
                    )
        with published.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(published, self._target)
        self._paths.remove(published)

    def close(self) -> None:
        # Temporaries are discarded, so the writer's footer is never written: after a
        # failed write it would hit the same broken sink and skip the cleanup.
        try:
            if self._sink is not None:
                self._sink.close()
        finally:
            for path in self._paths:
                path.unlink(missing_ok=True)


def _part_metadata(path: Path) -> dict[str, Any] | None:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    if not path.is_file():
        return None
    try:
        with pa.memory_map(os.fspath(path), "r") as source:
            schema = ipc.open_file(source).schema
    except pa.ArrowInvalid as exc:
        raise ValueError(
            f"SHIFT index part {path} is unreadable; delete it to rebuild."
        ) from exc
    raw = (schema.metadata or {}).get(_PART_METADATA_KEY)
    return None if raw is None else json.loads(raw)


def _read_part(path: Path) -> pa.Table:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    with pa.memory_map(os.fspath(path), "r") as source:
        return ipc.open_file(source).read_all()


def _det_2d_batch(
    rows: list[dict[str, Any]], attribute_keys: list[str]
) -> pa.RecordBatch:
    import pyarrow as pa

    types = {
        "name": pa.string(),
        "video": pa.string(),
        "frame_index": pa.int32(),
        "focal": pa.list_(pa.float64(), 2),
        "center": pa.list_(pa.float64(), 2),
        "skew": pa.float64(),
        "location": pa.list_(pa.float64(), 3),
        "rotation": pa.list_(pa.float64(), 3),
        "track_ids": pa.list_(pa.int64()),
        "class_ids": pa.list_(pa.int32()),
        "boxes": pa.list_(pa.list_(pa.float64(), 4)),
    }
    columns = {
        name: pa.array([row[name] for row in rows], dtype)
        for name, dtype in types.items()
    }
    for key in attribute_keys:
        columns[f"attributes.{key}"] = pa.array(
            [row["attributes"][key] for row in rows], pa.string()
        )
    return pa.record_batch(columns)


def _build_det_2d(spill: _Spill, path: Path, view: str) -> dict[str, Any]:
    attribute_keys: list[str] = []
    seen: set[tuple[str, int]] = set()
    counts = {"frames": 0, "labels": 0}

    def to_batch(rows: list[dict[str, Any]]) -> pa.RecordBatch:
        return _det_2d_batch(rows, attribute_keys)

    def on_frame(frame: Mapping[str, Any]) -> None:
        video, index = _frame_identity(frame, view, path)
        where = f"{path} frame {video}/{index:08d}"
        if (video, index) in seen:
            raise ValueError(f"{where} appears twice.")
        seen.add((video, index))
        attributes = frame.get("attributes")
        if not isinstance(attributes, dict) or not all(
            isinstance(value, str) for value in attributes.values()
        ):
            raise ValueError(f"{where} attributes must map names to strings.")
        if not attribute_keys:
            attribute_keys.extend(attributes)
        elif set(attributes) != set(attribute_keys):
            raise ValueError(
                f"{where} attributes {sorted(attributes)} differ from the first frame's "
                f"{sorted(attribute_keys)}."
            )
        try:
            intrinsics, extrinsics = frame["intrinsics"], frame["extrinsics"]
            track_ids, categories, boxes = [], [], []
            for label in _frame_labels(frame, path):
                box = label["box2d"]
                track_ids.append(int(label["id"]))
                categories.append(label["category"])
                boxes.append([box["x1"], box["y1"], box["x2"], box["y2"]])
            row = {
                "name": frame["name"],
                "video": video,
                "frame_index": index,
                "focal": intrinsics["focal"],
                "center": intrinsics["center"],
                "skew": float(intrinsics["skew"]),
                "location": extrinsics["location"],
                "rotation": extrinsics["rotation"],
                "track_ids": track_ids,
                "boxes": boxes,
                "attributes": attributes,
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{where} has a malformed field: {exc!r}.") from exc
        unknown = [
            name for name in categories if name not in SHIFT_INSTANCE_CLASS_NAMES
        ]
        if unknown:
            raise ValueError(
                f"{where} has label category {unknown[0]!r}; SHIFT expects one of "
                f"{list(SHIFT_INSTANCE_CLASS_NAMES)}."
            )
        row["class_ids"] = [
            SHIFT_INSTANCE_CLASS_NAMES.index(name) for name in categories
        ]
        spill.append(row, to_batch)
        counts["frames"] += 1
        counts["labels"] += len(track_ids)

    config, fingerprint = _stream_scalabel(path, on_frame)
    return {
        "fingerprint": fingerprint,
        "image_size": _config_image_size(config, path),
        **counts,
    }


def _matched_labels(
    frame: Mapping[str, Any], row: int, frames: _Frames, view: str, path: Path
) -> list[Mapping[str, Any]]:
    """Return ``frame``'s labels after checking it matches ``det_2d.json`` row ``row``."""
    video, index = _frame_identity(frame, view, path)
    if row >= len(frames.videos):
        raise ValueError(
            f"{path} has more frames than det_2d.json ({len(frames.videos)})."
        )
    expected = (frames.videos[row], int(frames.frame_indices[row]))
    if (video, index) != expected:
        raise ValueError(
            f"{path} frame {row} is {video}/{index:08d}, but det_2d.json frame {row} is "
            f"{expected[0]}/{expected[1]:08d}."
        )
    labels = _frame_labels(frame, path)
    expected_ids = frames.track_ids[frames.offsets[row] : frames.offsets[row + 1]]
    try:
        ids = [int(label["id"]) for label in labels]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{path} frame {video}/{index:08d} has a bad label id."
        ) from exc
    if ids != expected_ids.tolist():
        raise ValueError(
            f"{path} frame {video}/{index:08d} label ids {ids} differ from det_2d.json "
            f"{expected_ids.tolist()}."
        )
    return labels


def _build_dependent_json(
    spill: _Spill,
    path: Path,
    view: str,
    frames: _Frames,
    column: str,
    value_type: pa.DataType,
    extract: Callable[[Mapping[str, Any]], Any],
) -> dict[str, Any]:
    import pyarrow as pa

    row = labels_seen = 0

    def to_batch(values: list[list[Any]]) -> pa.RecordBatch:
        return pa.record_batch({column: pa.array(values, pa.list_(value_type))})

    def on_frame(frame: Mapping[str, Any]) -> None:
        nonlocal row, labels_seen
        labels = _matched_labels(frame, row, frames, view, path)
        labels_seen += len(labels)
        try:
            values = [extract(label) for label in labels]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{path} frame {frames.videos[row]}/{int(frames.frame_indices[row]):08d} "
                f"has a malformed label: {exc!r}."
            ) from exc
        spill.append(values, to_batch)
        row += 1

    config, fingerprint = _stream_scalabel(path, on_frame)
    if row != len(frames.videos):
        raise ValueError(
            f"{path} has {row} frames; det_2d.json has {len(frames.videos)}."
        )
    return {
        "fingerprint": fingerprint,
        "image_size": _config_image_size(config, path),
        "frames": row,
        "labels": labels_seen,
    }


def _build_det_3d(
    spill: _Spill, path: Path, view: str, frames: _Frames
) -> dict[str, Any]:
    import pyarrow as pa

    def extract(label: Mapping[str, Any]) -> list[float]:
        box = label["box3d"]
        raw = [*box["orientation"], *box["location"], *box["dimension"]]
        if len(raw) != 9:
            raise ValueError(
                "box3d needs 3 orientation, location, and dimension values"
            )
        return [float(value) for value in raw]

    return _build_dependent_json(
        spill, path, view, frames, "boxes_3d", pa.list_(pa.float64(), 9), extract
    )


def _build_det_insseg_2d(
    spill: _Spill, path: Path, view: str, frames: _Frames
) -> dict[str, Any]:
    import pyarrow as pa

    sizes: set[tuple[int, int]] = set()

    def extract(label: Mapping[str, Any]) -> str:
        rle = label["rle"]
        sizes.add((int(rle["size"][0]), int(rle["size"][1])))
        if not isinstance(rle["counts"], str):
            raise TypeError("rle counts must be a COCO compressed string")
        return rle["counts"]

    from xylax.vision.host.decode import validate_image_dimensions

    extras = _build_dependent_json(
        spill, path, view, frames, "rle_counts", pa.string(), extract
    )
    width, height = extras["image_size"]
    # Every read rasterizes a full index map of this size, so it gets the image limits.
    validate_image_dimensions(width, height, source=f"{path} config imageSize")
    if sizes - {(height, width)}:
        raise ValueError(
            f"{path} has RLE sizes {sorted(sizes)} that differ from the config image "
            f"size {height}x{width}."
        )
    return extras


def _build_archive(
    spill: _Spill, path: Path, file: _ArchiveFile, view: str, frames: _Frames
) -> dict[str, Any]:
    import pyarrow as pa

    pattern = file.member_pattern(view)
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"SHIFT archive {path} is not a complete ZIP file; delete it and download it "
            "again."
        ) from exc
    by_frame: dict[tuple[str, int], zipfile.ZipInfo] = {}
    for info in infos:
        where = f"SHIFT archive {path} member {info.filename!r}"
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(
                f"{where} is compressed (method {info.compress_type}); SHIFT members "
                "must be stored."
            )
        if info.flag_bits & _ZIP_FLAG_ENCRYPTED:
            raise ValueError(f"{where} is encrypted.")
        if info.compress_size != info.file_size:
            raise ValueError(f"{where} stored size differs from its file size.")
        match = pattern.fullmatch(info.filename)
        if match is None:
            raise ValueError(f"{where} does not follow the SHIFT member naming.")
        key = (match[1], int(match[2]))
        if key in by_frame:
            raise ValueError(f"{where} appears twice.")
        by_frame[key] = info
    selected: list[zipfile.ZipInfo] = []
    for video, index in zip(frames.videos, frames.frame_indices.tolist(), strict=True):
        info = by_frame.pop((video, index), None)
        if info is None:
            raise ValueError(
                f"SHIFT archive {path} has no member "
                f"{file.member_name(view, video, index)!r} for a labeled frame."
            )
        selected.append(info)
    offsets = np.array([info.header_offset for info in selected], dtype=np.int64)
    header_sizes = np.zeros(len(selected), dtype=np.int32)
    with path.open("rb") as handle:
        for row in np.argsort(offsets, kind="stable").tolist():
            handle.seek(int(offsets[row]))
            header = handle.read(_LOCAL_HEADER.size)
            fields = (
                _LOCAL_HEADER.unpack(header)
                if len(header) == _LOCAL_HEADER.size
                else None
            )
            if fields is None or fields[0] != _LOCAL_HEADER_SIGNATURE:
                raise ValueError(
                    f"SHIFT archive {path} member {selected[row].filename!r} at offset "
                    f"{int(offsets[row])} has no local file header."
                )
            header_sizes[row] = _LOCAL_HEADER.size + fields[9] + fields[10]
    spill.write(
        pa.record_batch(
            {
                "offset": pa.array(offsets),
                "header_size": pa.array(header_sizes),
                "size": pa.array(
                    np.array([info.file_size for info in selected], dtype=np.int64)
                ),
                "crc32": pa.array(
                    np.array([info.CRC for info in selected], dtype=np.uint32)
                ),
            }
        )
    )
    fingerprint = stream_sha256_entries(
        {"kind": "zip_members"},
        sorted([info.filename, info.file_size, info.CRC] for info in infos),
    )
    return {
        "fingerprint": fingerprint,
        "members": len(infos),
        "unlabeled_members": len(by_frame),
    }


_IMAGES = _ArchiveFile("img", "jpg", "image", _image_bytes)
_ANNOTATION_FILES: dict[ShiftAnnotation, _ArchiveFile | _LabelFile] = {
    "semseg": _ArchiveFile("semseg", "png", "mask", _decode_semseg),
    "depth": _ArchiveFile("depth", "png", "depth", _decode_depth),
    "flow": _ArchiveFile("flow", "npz", "flow", _decode_flow),
    "det_3d": _LabelFile("det_3d.json", "boxes_3d", _build_det_3d, _decode_boxes_3d),
    "det_insseg_2d": _LabelFile(
        "det_insseg_2d.json",
        "mask_index_map",
        _build_det_insseg_2d,
        _decode_mask_index_map,
    ),
}


def _selected_files(
    annotations: Sequence[ShiftAnnotation], *, images: bool
) -> tuple[_ArchiveFile | _LabelFile, ...]:
    """Files read besides ``det_2d.json``: the images if wanted, then each annotation's."""
    return (
        *((_IMAGES,) if images else ()),
        *(_ANNOTATION_FILES[name] for name in annotations),
    )


def _part_key(
    source: Path, root: Path, frames_fingerprint: str | None
) -> dict[str, Any]:
    """Part metadata that must match for a part to be reused."""
    rel, size, mtime_ns = root_relative_stat_entry(source, root)
    return {
        "format": _INDEX_FORMAT,
        "source": rel,
        "source_size": size,
        "source_mtime_ns": mtime_ns,
        "frames_fingerprint": frames_fingerprint,
    }


def _ensure_part(
    part: Path,
    source: Path,
    root: Path,
    frames_fingerprint: str | None,
    build: Callable[[_Spill], dict[str, Any]],
) -> dict[str, Any]:
    """Return ``part``'s metadata, (re)building it when its source changed."""

    def current() -> dict[str, Any] | None:
        metadata = _part_metadata(part)
        key = _part_key(source, root, frames_fingerprint)
        if metadata is not None and all(
            metadata.get(name) == value for name, value in key.items()
        ):
            return metadata
        return None

    metadata = current()
    if metadata is not None:
        return metadata
    from filelock import FileLock

    part.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(part.with_name(f"{part.name}.lock")):
        metadata = current()
        if metadata is not None:
            return metadata
        key = _part_key(source, root, frames_fingerprint)
        spill = _Spill(part)
        try:
            extras = build(spill)
            if _part_key(source, root, frames_fingerprint) != key:
                raise RuntimeError(f"{source} changed while it was being indexed.")
            metadata = {**extras, **key}
            spill.commit(metadata)
        finally:
            spill.close()
    return metadata


def _typed_attribute(column: pa.ChunkedArray) -> pa.ChunkedArray:
    import pyarrow as pa
    import pyarrow.compute as pc

    try:
        return pc.cast(column, pa.float64())
    except pa.ArrowInvalid:
        return column


def _build_metadata(
    spill: _Spill, det_2d: pa.Table, split: str, view: str
) -> dict[str, Any]:
    """Per-frame metadata columns; attributes become float64 when every value parses."""
    import pyarrow as pa

    videos = det_2d.column("video").to_pylist()
    frame_indices = det_2d.column("frame_index").to_pylist()
    video_index = {video: rank for rank, video in enumerate(sorted(set(videos)))}
    columns: dict[str, Any] = {
        "example_id": pa.array(
            [
                f"{view}/{video}/{index:08d}"
                for video, index in zip(videos, frame_indices, strict=True)
            ],
            pa.string(),
        ),
        "view": pa.array([view] * len(videos), pa.string()),
        "video": det_2d.column("video"),
        "video_index": pa.array([video_index[video] for video in videos], pa.int64()),
        "frame_index": det_2d.column("frame_index").cast(pa.int64()),
    }
    for name in det_2d.column_names:
        if not name.startswith("attributes."):
            continue
        key = name.removeprefix("attributes.")
        values = det_2d.column(name)
        if key == "view":
            mismatched = set(values.to_pylist()) - {view}
            if mismatched:
                raise ValueError(
                    f"SHIFT {split}/{view} frames carry view attributes "
                    f"{sorted(mismatched)}."
                )
            continue
        if key in columns or key in ("dataset", "split"):
            raise ValueError(
                f"SHIFT frame attribute {key!r} collides with a metadata key."
            )
        columns[key] = _typed_attribute(values)
    # One record batch, so metadata filters scan the split in a single batch.
    for batch in pa.table(columns).combine_chunks().to_batches():
        spill.write(batch)
    return {}


class _Descriptors:
    """One process's open archive descriptors and the lock guarding them."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.fds: dict[str, int] = {}
        weakref.finalize(self, _close_fds, self.fds)


class _MemberReader:
    """Per-process positional reads of verified stored ZIP members.

    File descriptors open lazily, one per archive per process. They are dropped from
    pickles and closed by ``close()``; a forked child closes the copies it inherited
    on its first use and opens its own.
    """

    def __init__(self, paths: Mapping[str, str]) -> None:
        self._paths = dict(paths)
        self._descriptors = _Descriptors()

    def __getstate__(self) -> dict[str, Any]:
        return {"_paths": self._paths}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._descriptors = _Descriptors()

    @property
    def paths(self) -> Mapping[str, str]:
        return self._paths

    def _current(self) -> _Descriptors:
        descriptors = self._descriptors
        if descriptors.pid != os.getpid():
            # Inherited through fork: the descriptors are the parent's, and a parent
            # thread may have held the lock at fork time.
            _close_fds(descriptors.fds)
            descriptors = self._descriptors = _Descriptors()
        return descriptors

    def read(
        self, file: str, name: str, offset: int, header_size: int, size: int, crc: int
    ) -> memoryview:
        """Read one member's payload, verifying its local header and CRC-32."""
        where = f"SHIFT archive {self._paths[file]} member {name!r} at offset {offset}"
        total = header_size + size
        descriptors = self._current()
        with descriptors.lock:
            fd = descriptors.fds.get(file)
            if fd is None:
                fd = os.open(
                    self._paths[file], os.O_RDONLY | getattr(os, "O_BINARY", 0)
                )
                descriptors.fds[file] = fd
        data = _pread(fd, total, offset, descriptors.lock)
        if len(data) != total:
            raise ValueError(f"{where}: read {len(data)} of {total} bytes.")
        signature, _, flags, method, _, _, _, _, _, name_size, extra_size = (
            _LOCAL_HEADER.unpack_from(data)
        )
        if signature != _LOCAL_HEADER_SIGNATURE:
            raise ValueError(f"{where}: missing local file header signature.")
        if method != zipfile.ZIP_STORED or flags & _ZIP_FLAG_ENCRYPTED:
            raise ValueError(f"{where}: member is not stored and unencrypted.")
        if _LOCAL_HEADER.size + name_size + extra_size != header_size:
            raise ValueError(f"{where}: local header length changed since indexing.")
        local_name = data[_LOCAL_HEADER.size : _LOCAL_HEADER.size + name_size]
        if local_name != name.encode("utf-8"):
            raise ValueError(f"{where}: local header names {local_name!r}.")
        payload = memoryview(data)[header_size:]
        if zlib.crc32(payload) != crc:
            raise ValueError(f"{where}: CRC-32 mismatch.")
        return payload

    def close(self) -> None:
        descriptors = self._current()
        with descriptors.lock:
            _close_fds(descriptors.fds)


def _close_fds(fds: dict[str, int]) -> None:
    # Threads of a forked child may drain the same inherited dict at once; the atomic
    # popitem closes each descriptor exactly once and only the last pop finds it empty.
    while True:
        try:
            _, fd = fds.popitem()
        except KeyError:
            return
        os.close(fd)


def _seek_read(fd: int, size: int, offset: int) -> bytes:
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, size)


def _pread(fd: int, size: int, offset: int, lock: threading.Lock) -> bytes:
    """Read ``size`` bytes at ``offset``, fewer only at end of file."""
    if hasattr(os, "pread"):
        read_at, guard = functools.partial(os.pread, fd), contextlib.nullcontext()
    else:
        # A seek and the read after it must not interleave with another thread's.
        read_at, guard = functools.partial(_seek_read, fd), lock
    with guard:
        data = read_at(size, offset)
        # Regular files return short reads only at end of file or on some network mounts.
        while len(data) < size:
            more = read_at(size - len(data), offset + len(data))
            if not more:
                break
            data += more
    return data


class ShiftRecordSource:
    """Picklable ``RecordSource`` over one SHIFT split and camera view.

    Records follow ``det_2d.json`` frame order (frame 500, which has archive members but
    no labels, is excluded). Each record holds ``image`` (JPEG bytes; omitted with
    ``images=False``, which never reads ``img.zip``), ``instances``
    (``boxes`` half-open xyxy ``float32[N, 4]``, ``class_ids int32``, ``track_ids
    int64``, plus ``boxes_3d float32[N, 10]`` with ``det_3d`` and ``mask_index_map
    int16[H, W]`` with ``det_insseg_2d``), ``camera`` (``intrinsics float32[3, 3]``,
    right-handed camera-to-world ``extrinsics float32[4, 4]``), ``metadata``, and per
    selected annotation ``mask uint8[H, W]``, ``depth float32[H, W]`` meters, or
    ``flow float32[H, W, 2]`` pixels. Metadata streams as Arrow columns, so metadata
    filters never read payloads.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        split: str,
        view: str,
        annotations: Sequence[str] = (),
        images: bool = True,
        index_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        from xylax.sources._types import require_bool, validate_literal
        from xylax.sources.arrow import from_arrow

        require_bool(images, name="images")

        self._root = Path(root).expanduser().absolute()
        self._split: str = validate_literal(split, ShiftSplit, name="SHIFT split")
        self._view: str = validate_literal(view, ShiftView, name="SHIFT view")
        self._annotations = _normalize_annotations(annotations)
        self._images = images
        directory = _split_directory(split, view)
        index_root = (
            Path(index_dir).expanduser().absolute()
            if index_dir is not None
            else self._root / ".xylax" / "index" / f"v{_INDEX_FORMAT}"
        )

        def part(name: str) -> Path:
            return index_root / directory / f"{name}.arrow"

        def source(name: str) -> Path:
            return self._root / directory / name

        det_2d = _ensure_part(
            part(_DET_2D),
            source(_DET_2D),
            self._root,
            None,
            lambda spill: _build_det_2d(spill, source(_DET_2D), view),
        )
        det_2d_table = _read_part(part(_DET_2D))
        frames = _Frames.from_det_2d(det_2d_table)
        files = _selected_files(self._annotations, images=images)
        self._part_metadata: dict[str, dict[str, Any]] = {_DET_2D: det_2d}
        for file in files:
            self._part_metadata[file.name] = _ensure_part(
                part(file.name),
                source(file.name),
                self._root,
                det_2d["fingerprint"],
                lambda spill, file=file: file.build(
                    spill, source(file.name), view, frames
                ),
            )
        self._metadata_part = part(_METADATA_PART)
        _ensure_part(
            self._metadata_part,
            source(_DET_2D),
            self._root,
            det_2d["fingerprint"],
            lambda spill: _build_metadata(spill, det_2d_table, split, view),
        )
        # Index parts are memory-mapped per process, so pickles carry only their paths.
        self._parts: dict[str, ArrowIPCRecordSource] = {
            name: from_arrow(
                part(name), dataset_name=_DATASET, split=split, metadata_columns=()
            )
            for name in self._part_metadata
        }
        self._metadata: TabularRecordSource | None = None
        self._archives = tuple(f for f in files if isinstance(f, _ArchiveFile))
        self._label_files = tuple(f for f in files if isinstance(f, _LabelFile))
        self._reader = _MemberReader(
            {file.name: os.fspath(source(file.name)) for file in self._archives}
        )
        self._num_examples = len(frames.videos)
        self._num_videos = len(set(frames.videos))
        self._memo_digest: str | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_metadata": None}

    @property
    def split(self) -> str:
        return self._split

    @property
    def view(self) -> str:
        return self._view

    @property
    def annotations(self) -> tuple[ShiftAnnotation, ...]:
        return self._annotations

    @property
    def images(self) -> bool:
        return self._images

    def __len__(self) -> int:
        return self._num_examples

    def _metadata_source(self) -> TabularRecordSource:
        metadata = self._metadata
        if metadata is None:
            from xylax.sources.tabular import from_arrow_table

            table = _read_part(self._metadata_part)
            metadata = self._metadata = from_arrow_table(
                table,
                fingerprint=self._part_metadata[_DET_2D]["fingerprint"],
                dataset_name=_DATASET,
                split=self._split,
                metadata_columns=[
                    name for name in table.column_names if name != "example_id"
                ],
            )
        return metadata

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        return self._metadata_source().get_record_metadata(index)

    def metadata_column_paths(self) -> Mapping[str, tuple[str, ...]]:
        return self._metadata_source().metadata_column_paths()

    def iter_metadata_batches(self, columns: Sequence[str]) -> Iterator[Any]:
        return self._metadata_source().iter_metadata_batches(columns)

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = normalize_record_index(index, len(self))
        metadata = dict(self._metadata_source().get_record_metadata(idx))
        labels = self._parts[_DET_2D][idx]
        boxes = labels["boxes"].astype(np.float32)
        # Scalabel boxes are inclusive pixel indices; the contract is half-open.
        boxes[:, 2:] += 1.0
        instances: dict[str, Any] = {
            "boxes": boxes,
            "class_ids": labels["class_ids"].astype(np.int32),
            "track_ids": labels["track_ids"].astype(np.int64),
        }
        for file in self._label_files:
            instances[file.key] = file.decode(
                self._parts[file.name][idx], self._part_metadata[file.name]
            )
        record: dict[str, Any] = {}
        for archive in self._archives:
            row = self._parts[archive.name][idx]
            name = archive.member_name(
                self._view, metadata["video"], metadata["frame_index"]
            )
            payload = self._reader.read(
                archive.name,
                name,
                row["offset"],
                row["header_size"],
                row["size"],
                row["crc32"],
            )
            record[archive.key] = archive.decode(
                payload, source=f"{self._reader.paths[archive.name]}:{name}"
            )
        record["instances"] = instances
        record["camera"] = {
            "intrinsics": _intrinsics(
                labels["focal"], labels["center"], labels["skew"]
            ),
            "extrinsics": _camera_to_world(labels["location"], labels["rotation"]),
        }
        record["metadata"] = metadata
        return record

    def record_keys(self) -> frozenset[str]:
        return frozenset(
            {"instances", "camera", "metadata", *(f.key for f in self._archives)}
        )

    def release_handles(self) -> None:
        """Close archive descriptors and index handles; reads reopen them lazily."""
        self._reader.close()
        for part in self._parts.values():
            part.release_handles()
        self._metadata = None

    def provenance(self) -> SourceProvenance:
        if self._memo_digest is None:
            directory = _split_directory(self._split, self._view)
            self._memo_digest = stream_sha256_entries(
                {
                    "kind": _DATASET,
                    "split": self._split,
                    "view": self._view,
                    "annotations": list(self._annotations),
                    "decode_version": _DECODE_VERSION,
                },
                [
                    [f"{directory}/{file}", metadata["fingerprint"]]
                    for file, metadata in self._part_metadata.items()
                ],
            )
        return SourceProvenance("verified", self._memo_digest)

    def source_digest(self) -> str:
        digest = self.provenance().digest
        assert digest is not None
        return digest

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": _DATASET,
            "dataset": _DATASET,
            "split": self._split,
            "view": self._view,
            "annotations": list(self._annotations),
            "images": self._images,
            "num_examples": len(self),
            "num_videos": self._num_videos,
            "excluded_unlabeled_members": {
                archive.name: self._part_metadata[archive.name]["unlabeled_members"]
                for archive in self._archives
            },
            "provenance": "verified",
        }


def _format_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def _hub_sizes(paths: Sequence[str], revision: str) -> dict[str, int] | None:
    """Best-effort Hub sizes for an error message, or ``None`` if not quickly reachable."""
    try:
        from huggingface_hub import HfApi, RepoFile
    except ImportError:
        return None
    sizes: dict[str, int] = {}

    def fetch() -> None:
        # Sizes only enrich the missing-file error; any Hub failure leaves them out.
        try:
            infos = HfApi().get_paths_info(
                SHIFT_REPO_ID, list(paths), repo_type="dataset", revision=revision
            )
            sizes.update(
                {info.path: info.size for info in infos if isinstance(info, RepoFile)}
            )
        except Exception:
            sizes.clear()

    thread = threading.Thread(target=fetch, daemon=True)
    thread.start()
    thread.join(_HUB_SIZE_TIMEOUT_SECONDS)
    return None if thread.is_alive() or not sizes else dict(sizes)


def _missing_files_error(root: Path, missing: Sequence[str], revision: str) -> str:
    sizes = _hub_sizes(missing, revision) or {}
    lines = [f"SHIFT files are missing under {root}:"]
    for rel in missing:
        size = f" ({_format_size(sizes[rel])})" if rel in sizes else ""
        lines.append(f"  {rel}{size}")
    revision_flag = "" if revision == "main" else f" --revision {shlex.quote(revision)}"
    lines += [
        "Download them with:",
        f"  hf download {SHIFT_REPO_ID} --repo-type dataset{revision_flag} --local-dir "
        f"{shlex.quote(os.fspath(root))} {' '.join(missing)}",
        "or load with download=True (URI option download=true) to fetch and SHA-256 "
        "verify them.",
    ]
    return "\n".join(lines)


def _download(root: Path, paths: Sequence[str], revision: str) -> None:
    """Fetch ``paths`` from the Hub into ``root`` and verify each SHA-256."""
    try:
        from huggingface_hub import HfApi, RepoFile, hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Downloading SHIFT requires huggingface_hub; install xylax with the 'hf' "
            "extra (pip install 'xylax[hf]')."
        ) from exc
    from filelock import FileLock

    from xylax.core._storage import file_sha256

    infos = {
        info.path: info
        for info in HfApi().get_paths_info(
            SHIFT_REPO_ID, list(paths), repo_type="dataset", revision=revision
        )
    }
    expected: dict[str, tuple[int, str]] = {}
    for rel in paths:
        info = infos.get(rel)
        if not isinstance(info, RepoFile):
            raise FileNotFoundError(
                f"{rel} is not a file of {SHIFT_REPO_ID} at revision {revision!r}."
            )
        if info.lfs is None:
            raise ValueError(
                f"{SHIFT_REPO_ID}/{rel} has no LFS SHA-256 to verify the download against."
            )
        expected[rel] = (info.size, info.lfs.sha256)
    root.mkdir(parents=True, exist_ok=True)
    needed = sum(size for size, _ in expected.values())
    free = shutil.disk_usage(root).free
    if needed > free:
        raise OSError(
            f"Downloading {len(expected)} SHIFT files needs {_format_size(needed)}, but "
            f"{root} has {_format_size(free)} free."
        )
    # Staging on the root's filesystem lets a verified file move into place atomically,
    # so a file at its final path has always passed verification.
    staging = root / ".xylax" / "downloads"
    for rel, (_, sha256) in expected.items():
        target = root / rel
        lock = root / ".xylax" / "locks" / f"{rel}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(lock):
            if target.is_file():
                continue
            staged = Path(
                hf_hub_download(
                    SHIFT_REPO_ID,
                    rel,
                    repo_type="dataset",
                    revision=revision,
                    local_dir=staging,
                )
            )
            try:
                digest = file_sha256(staged)
                if digest != sha256:
                    raise ValueError(
                        f"Downloaded {rel} has SHA-256 {digest}, but {SHIFT_REPO_ID} "
                        f"declares {sha256}; the file was deleted."
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged, target)
            finally:
                staged.unlink(missing_ok=True)


def load_shift_splits(
    view: str,
    splits: Sequence[str],
    *,
    annotations: Sequence[str] = (),
    images: bool = True,
    root: str | os.PathLike[str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    index_dir: str | os.PathLike[str] | None = None,
    download: bool = False,
    revision: str = "main",
) -> list[ShiftRecordSource]:
    """Load SHIFT ``splits`` of one camera ``view`` as ``ShiftRecordSource``s.

    ``root`` (default ``source_cache_dir(data_dir, "shift")``) is laid out like the Hub
    repository. ``det_2d.json`` is always read, and ``img.zip`` unless ``images=False``
    (labels, camera, and metadata only: records carry no ``image``, so image specs
    reject the source); ``annotations`` add ``semseg``, ``depth``, ``flow``,
    ``det_3d``, or ``det_insseg_2d``. Missing files
    raise one error listing them and the ``hf download`` command, unless
    ``download=True`` fetches exactly those files and verifies their SHA-256.
    ``index_dir`` relocates the Arrow index parts (default ``<root>/.xylax/index/v1``).
    """
    from xylax.sources._types import require_bool, validate_literal

    validate_literal(view, ShiftView, name="SHIFT view")
    selected = _normalize_annotations(annotations)
    splits = _literal_names(splits, ShiftSplit, item="split")
    if root is not None and data_dir is not None:
        raise ValueError("Pass either root or data_dir, not both.")
    require_bool(download, name="download")
    require_bool(images, name="images")
    base = (
        Path(root).expanduser().absolute()
        if root is not None
        else source_cache_dir(data_dir, _DATASET).absolute()
    )
    missing = [
        f"{_split_directory(split, view)}/{file}"
        for split in splits
        for file in (
            _DET_2D,
            *(f.name for f in _selected_files(selected, images=images)),
        )
        if not (base / _split_directory(split, view) / file).is_file()
    ]
    if missing:
        if not download:
            raise FileNotFoundError(_missing_files_error(base, missing, revision))
        _download(base, missing, revision)
    return [
        ShiftRecordSource(
            base,
            split=split,
            view=view,
            annotations=selected,
            images=images,
            index_dir=index_dir,
        )
        for split in splits
    ]


def load_shift_uri(
    dataset_name: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    """Load ``shift:<view>?annotations=<csv>&download=<bool>&revision=<rev>`` splits."""
    view, options = split_uri_options(dataset_name, _SHIFT_PREFIX, allowed=_URI_OPTIONS)
    if not view:
        raise ValueError(
            f"shift: URIs name a camera view, one of {get_args(ShiftView)}; got "
            f"{dataset_name!r}."
        )
    annotations = (
        parse_uri_list(options["annotations"], key="annotations")
        if "annotations" in options
        else ()
    )
    return list(
        load_shift_splits(
            view,
            splits,
            annotations=annotations,
            data_dir=data_dir,
            download=parse_uri_bool(options.get("download", "false"), key="download"),
            revision=options.get("revision", "main"),
        )
    )


__all__ = [
    "SHIFT_INSTANCE_CLASS_NAMES",
    "SHIFT_INSTANCE_CLASS_VALUES",
    "SHIFT_REPO_ID",
    "SHIFT_SEMANTIC_CLASS_NAMES",
    "SHIFT_SEMANTIC_CLASS_VALUES",
    "ShiftAnnotation",
    "ShiftRecordSource",
    "ShiftSplit",
    "ShiftView",
    "decode_coco_rle_counts",
    "load_shift_splits",
    "load_shift_uri",
]
