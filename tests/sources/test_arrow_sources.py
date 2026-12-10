"""Sharded Arrow IPC ``RecordSource`` (``from_arrow``)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import shutil
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from xylax.core._storage import (
    INVENTORY_SCHEMA,
    MANIFEST_FILE,
    RECORDS_FILE,
)
from xylax.core.engine import ConcatRecordSource
from xylax.core.filters import filter_by_metadata, groupby_metadata
from xylax.core.protocols import (
    ColumnarMetadataSource,
    RecordSource,
    get_source_provenance,
    release_source_handles,
    walk_record_sources,
)
from xylax.sources import ArrowIPCRecordSource, ProjectedRecordSource, from_arrow
import xylax.sources.arrow as arrow_module

_SCHEMA = pa.schema(
    [
        ("example_id", pa.string()),
        ("label", pa.int64()),
        ("speaker", pa.string()),
        ("blob", pa.binary()),
        ("vec", pa.list_(pa.float32())),
    ]
)


def _batch(start: int, count: int, blob_bytes: int = 4) -> pa.RecordBatch:
    rows = range(start, start + count)
    return pa.record_batch(
        [
            pa.array([f"id-{i}" for i in rows]),
            pa.array([i % 3 for i in rows], pa.int64()),
            pa.array([f"spk{i % 2}" for i in rows]),
            pa.array([bytes([i % 256]) * blob_bytes for i in rows], pa.binary()),
            pa.array([[float(i), float(-i)] for i in rows], pa.list_(pa.float32())),
        ],
        schema=_SCHEMA,
    )


def _write_ipc(path: Path, schema: pa.Schema, batches: list[pa.RecordBatch]) -> Path:
    # An explicit sink closes the file deterministically; writers opened from a path
    # keep their descriptor until garbage collection.
    with pa.OSFile(os.fspath(path), "wb") as sink, ipc.new_file(sink, schema) as writer:
        for batch in batches:
            writer.write_batch(batch)
    return path


def _write_shard(
    path: Path,
    batch_sizes: list[int],
    start: int = 0,
    *,
    schema: pa.Schema = _SCHEMA,
    blob_bytes: int = 4,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    starts = np.cumsum([start, *batch_sizes[:-1]]).tolist() if batch_sizes else []
    return _write_ipc(
        path,
        schema,
        [_batch(o, n, blob_bytes) for o, n in zip(starts, batch_sizes, strict=True)],
    )


def _open_fds(paths: list[str]) -> list[str]:
    targets = set(paths)
    found = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            link = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if link in targets:
            found.append(link)
    return found


@pytest.fixture
def shards(tmp_path: Path) -> list[Path]:
    return [
        _write_shard(tmp_path / "data" / "a.arrow", [3, 1, 4]),
        _write_shard(tmp_path / "data" / "b.arrow", [], start=8),
        _write_shard(tmp_path / "data" / "c.arrow", [2, 0, 5], start=8),
    ]


@pytest.mark.parametrize("mmap", [True, False])
def test_reads_every_row_across_non_uniform_batches(
    shards: list[Path], mmap: bool
) -> None:
    source = from_arrow(sorted(shards), mmap=mmap, dataset_name="toy", split="train")

    assert isinstance(source, ArrowIPCRecordSource)
    assert isinstance(source, RecordSource)
    assert isinstance(source, ColumnarMetadataSource)
    assert len(source) == 15
    for idx in range(len(source)):
        record = source[idx]
        assert record["example_id"] == f"id-{idx}"
        assert record["label"] == idx % 3
        assert isinstance(record["vec"], np.ndarray)
        assert record["vec"].dtype == np.float32
        np.testing.assert_array_equal(record["vec"], [idx, -idx])
        shard = shards[0] if idx < 8 else shards[2]
        assert record["metadata"] == {
            "dataset": "toy",
            "split": "train",
            "example_id": f"id-{idx}",
            "path": os.fspath(shard),
            "label": idx % 3,
            "speaker": f"spk{idx % 2}",
        }
    assert source[-1]["example_id"] == "id-14"
    with pytest.raises(IndexError):
        source[15]
    assert source.record_keys() == frozenset({*_SCHEMA.names, "metadata"})


def test_glob_paths_and_default_names(tmp_path: Path, shards: list[Path]) -> None:
    globbed = from_arrow(os.fspath(tmp_path / "data" / "*.arrow"))
    assert globbed.paths == tuple(os.fspath(p) for p in shards)
    assert globbed.get_record_metadata(0)["dataset"] == "data"
    single = from_arrow(shards[0])
    assert single.get_record_metadata(0)["dataset"] == "a"
    with pytest.raises(FileNotFoundError, match="matched no"):
        from_arrow(os.fspath(tmp_path / "data" / "*.missing"))
    with pytest.raises(FileNotFoundError):
        from_arrow(tmp_path / "data" / "nope.arrow")
    with pytest.raises(ValueError, match="must not be empty"):
        from_arrow([])
    with pytest.raises(ValueError, match="repeat"):
        from_arrow([shards[0], shards[0]])
    data = shards[0].parent
    (data / "sub").mkdir()
    (data / "alias.arrow").symlink_to(shards[0])
    for alias in (data / "sub" / ".." / shards[0].name, data / "alias.arrow"):
        with pytest.raises(ValueError, match="repeat"):
            from_arrow([shards[0], alias])
    # ``link/..`` resolves through the symlink target, so it names a different shard.
    other = tmp_path / "other"
    (other / "nested").mkdir(parents=True)
    shutil.copy(shards[0], other / shards[0].name)
    (data / "link").symlink_to(other / "nested")
    assert len(
        from_arrow([shards[0], data / "link" / ".." / shards[0].name])
    ) == 2 * len(from_arrow(shards[0]))
    with pytest.raises(ValueError, match="is a directory"):
        from_arrow(tmp_path / "data")


def test_metadata_streams_by_shard_without_payload(shards: list[Path]) -> None:
    source = from_arrow(shards, metadata_columns={"who": "speaker", "blob_id": "blob"})
    assert set(source.metadata_column_paths()) == {
        "dataset",
        "split",
        "example_id",
        "path",
        "who",
        "blob_id",
    }
    table = pa.Table.from_batches(
        list(source.iter_metadata_batches(["example_id", "path", "who", "blob_id"]))
    )
    assert table.num_rows == 15
    assert table.column("example_id").to_pylist() == [f"id-{i}" for i in range(15)]
    assert table.column("who").to_pylist()[:3] == ["spk0", "spk1", "spk0"]
    assert table.column("blob_id").to_pylist()[1] == "\x01" * 4
    assert set(table.column("path").to_pylist()) == {
        os.fspath(shards[0]),
        os.fspath(shards[2]),
    }
    with pytest.raises(KeyError):
        list(source.iter_metadata_batches(["label"]))
    assert _open_fds([os.fspath(p) for p in shards]) == []


def test_example_id_falls_back_to_record_index(tmp_path: Path) -> None:
    schema = pa.schema([("x", pa.int64())])
    path = _write_ipc(
        tmp_path / "plain.arrow",
        schema,
        [pa.record_batch([pa.array([5, 6])], schema=schema)],
    )
    source = from_arrow(path)
    assert source.get_record_metadata(1)["example_id"] == "1"
    ids = pa.Table.from_batches(list(source.iter_metadata_batches(["example_id"])))
    assert ids.column("example_id").to_pylist() == ["0", "1"]


class _CountingFile:
    def __init__(self, path: str, counter: dict[str, int]) -> None:
        self._handle = open(path, "rb")  # noqa: SIM115
        self._counter = counter

    def read(self, size: int = -1) -> bytes:
        data = self._handle.read(size)
        self._counter["bytes"] += len(data)
        return data

    def readinto(self, buffer: Any) -> int:
        count = self._handle.readinto(buffer)
        self._counter["bytes"] += count
        return count

    def __getattr__(self, name: str) -> Any:
        return getattr(self._handle, name)


def test_unmapped_indexing_reads_only_the_smallest_scalar_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_shard(tmp_path / "wide.arrow", [64, 64], blob_bytes=16_384)
    counter = {"bytes": 0}

    def _counting_open(file_path: str, mmap: bool) -> pa.NativeFile:
        assert not mmap
        return pa.PythonFile(_CountingFile(file_path, counter), mode="r")

    monkeypatch.setattr(arrow_module, "_open_native", _counting_open)
    source = from_arrow(path, mmap=False)

    assert len(source) == 128
    size = path.stat().st_size
    assert counter["bytes"] < size // 20


def test_scalar_free_schema_and_empty_shards_still_index(tmp_path: Path) -> None:
    schema = pa.schema([("blob", pa.binary()), ("vec", pa.list_(pa.int16()))])
    path = _write_ipc(
        tmp_path / "blobs.arrow",
        schema,
        [
            pa.record_batch(
                [pa.array([b"a", b"b"]), pa.array([[1, 2], [3]], pa.list_(pa.int16()))],
                schema=schema,
            )
        ],
    )
    empty = _write_ipc(tmp_path / "empty.arrow", schema, [])
    source = from_arrow([path, empty], mmap=False)
    assert len(source) == 2
    np.testing.assert_array_equal(source[1]["vec"], np.array([3], np.int16))
    assert from_arrow(empty, mmap=False).__len__() == 0


def test_rejects_streams_corrupt_files_and_schema_drift(tmp_path: Path) -> None:
    stream = tmp_path / "stream.arrow"
    with ipc.new_stream(stream, _SCHEMA) as writer:
        writer.write_batch(_batch(0, 2))
    with pytest.raises(ValueError, match="Arrow IPC stream"):
        from_arrow(stream)

    junk = tmp_path / "junk.arrow"
    junk.write_bytes(b"not arrow at all, just bytes")
    with pytest.raises(ValueError, match="not an Arrow IPC file"):
        from_arrow(junk)

    good = _write_shard(tmp_path / "good.arrow", [2])
    truncated = tmp_path / "truncated.arrow"
    truncated.write_bytes(good.read_bytes()[:-4])
    with pytest.raises(ValueError, match="footer"):
        from_arrow(truncated)

    other_schema = pa.schema([("example_id", pa.string())])
    other = _write_ipc(
        tmp_path / "other.arrow",
        other_schema,
        [pa.record_batch([pa.array(["z"])], schema=other_schema)],
    )
    with pytest.raises(ValueError, match="differs from the first shard"):
        from_arrow([good, other])

    reserved_schema = pa.schema([("metadata", pa.string())])
    reserved = _write_ipc(
        tmp_path / "reserved.arrow",
        reserved_schema,
        [pa.record_batch([pa.array(["m"])], schema=reserved_schema)],
    )
    with pytest.raises(ValueError, match="'metadata' column"):
        from_arrow(reserved)


def test_cross_shard_schemas_ignore_nested_nullability_and_metadata(
    tmp_path: Path,
) -> None:
    def _shard(name: str, nullable: bool, meta: dict[bytes, bytes] | None) -> Path:
        item = pa.field("item", pa.int64(), nullable=nullable, metadata=meta)
        point = pa.struct([pa.field("x", pa.float32(), nullable=nullable)])
        schema = pa.schema(
            [
                ("example_id", pa.string()),
                ("ids", pa.list_(item)),
                ("point", point),
                ("tags", pa.map_(pa.string(), pa.list_(item))),
            ]
        )
        batch = pa.record_batch(
            [
                pa.array(["a"]),
                pa.array([[1, 2]], type=schema.field("ids").type),
                pa.array([{"x": 1.0}], type=point),
                pa.array([[("k", [3])]], type=schema.field("tags").type),
            ],
            schema=schema,
        )
        return _write_ipc(tmp_path / name, schema, [batch])

    strict = _shard("strict.arrow", nullable=False, meta={b"k": b"v"})
    loose = _shard("loose.arrow", nullable=True, meta=None)
    source = from_arrow([strict, loose])
    assert len(source) == 2
    assert source[1]["ids"].tolist() == [1, 2]


def test_redirects_inventory_and_cache_stores(tmp_path: Path) -> None:
    store = tmp_path / "store"
    _write_shard(store / RECORDS_FILE, [2])
    (store / MANIFEST_FILE).write_text(json.dumps({"schema": INVENTORY_SCHEMA}))
    for target in (store, store / RECORDS_FILE):
        with pytest.raises(ValueError, match="open_inventory"):
            from_arrow(target)


def test_unmapped_projection_prunes_payload_columns(shards: list[Path]) -> None:
    full = from_arrow(shards, mmap=False, metadata_columns=["speaker"])
    pruned = from_arrow(
        shards,
        mmap=False,
        metadata_columns=["speaker"],
        columns={"target": "label"},
        drop_unmapped=True,
    )

    assert isinstance(pruned, ProjectedRecordSource)
    leaf = pruned.source
    assert isinstance(leaf, ArrowIPCRecordSource)
    names = _SCHEMA.names
    assert leaf._included_fields == tuple(
        names.index(name) for name in ("example_id", "label", "speaker")
    )
    assert leaf.source_digest() == full.source_digest()
    assert leaf.record_keys() == {"example_id", "label", "speaker", "metadata"}
    record = pruned[9]
    assert set(record) == {"target", "metadata"}
    assert record["target"] == 9 % 3
    assert record["metadata"]["speaker"] == "spk1"
    assert record["metadata"]["example_id"] == "id-9"

    by_speaker = filter_by_metadata(speaker="spk0").select_indices(pruned)
    assert by_speaker.tolist() == list(range(0, 15, 2))
    concat = ConcatRecordSource([pruned, full])
    assert len(concat) == 30
    assert concat[16]["metadata"]["speaker"] == "spk1"
    assert set(concat[3]) == {"target", "metadata"}


def test_empty_projection_never_reads_every_column(shards: list[Path]) -> None:
    pruned = from_arrow(shards, mmap=False, metadata_columns=[], drop_unmapped=True)
    leaf = pruned.source
    assert leaf._included_fields == (_SCHEMA.names.index("example_id"),)

    bare_schema = pa.schema([("x", pa.int64())])
    path = _write_ipc(
        shards[0].parent / "bare.arrow",
        bare_schema,
        [pa.record_batch([pa.array([1, 2])], schema=bare_schema)],
    )
    bare = from_arrow(path, mmap=False, metadata_columns=[], drop_unmapped=True)
    assert bare.source._included_fields == ()
    assert bare[1] == {
        "metadata": {
            "dataset": "bare",
            "split": "",
            "example_id": "1",
            "path": os.fspath(path),
        }
    }
    assert _open_fds([os.fspath(path)]) == []


@pytest.mark.parametrize("mmap", [True, False])
def test_handles_close_after_release_and_core_helpers(
    shards: list[Path], mmap: bool
) -> None:
    paths = [os.fspath(p) for p in shards]
    source = from_arrow(shards, mmap=mmap, max_open_shards=1)
    assert _open_fds(paths) == []

    for idx in range(len(source)):
        source[idx]
        assert len(_open_fds(paths)) <= (1 if mmap else 2)
    source.release_handles()
    assert _open_fds(paths) == []

    source[0]
    filter_by_metadata(label=1).select_indices(source)
    assert _open_fds(paths) == []
    source[0]
    groupby_metadata(source, "speaker")
    assert _open_fds(paths) == []

    projected = from_arrow(shards, mmap=mmap, columns={"y": "label"})
    projected[0]
    release_source_handles(projected)
    assert _open_fds(paths) == []
    assert [type(s).__name__ for s in walk_record_sources(projected)] == [
        "ProjectedRecordSource",
        "ArrowIPCRecordSource",
    ]

    source[1]
    source.close()
    assert _open_fds(paths) == []
    with pytest.raises(RuntimeError, match="closed"):
        source[0]
    with pytest.raises(RuntimeError, match="closed"):
        list(source.iter_metadata_batches(["dataset"]))


def _write_image_shard(path: Path, count: int, start: int = 0) -> Path:
    from loader_harness import encode_rgb_png_bytes

    rows = range(start, start + count)
    images = [encode_rgb_png_bytes(np.full((8, 8, 3), i * 20, np.uint8)) for i in rows]
    schema = pa.schema(
        [("example_id", pa.string()), ("image", pa.binary()), ("label", pa.int64())]
    )
    batch = pa.record_batch(
        [
            pa.array([f"img-{i}" for i in rows]),
            pa.array(images, pa.binary()),
            pa.array([i % 2 for i in rows], pa.int64()),
        ],
        schema=schema,
    )
    return _write_ipc(path, schema, [batch])


def _image_bundle(source: Any, *, batch_size: int = 2) -> Any:
    import xylax
    from xylax.core.specs import LoaderOptions
    import xylax.vision  # noqa: F401
    from xylax.vision.specs import VisionClassificationSpec

    return xylax.load(
        source,
        VisionClassificationSpec.from_preset("cifar").replace(num_classes=2),
        loader_options=LoaderOptions(
            global_batch_size=batch_size,
            mode="eval",
            seed=0,
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
    )


def test_loader_lifecycle_leaves_no_shard_handles_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bundles hold zero descriptors at rest; iterators and stats release theirs."""
    import xylax.core.engine as engine
    from xylax.jax.stats import compute_feature_stats

    path = _write_image_shard(tmp_path / "images.arrow", 4)
    paths = [os.fspath(path)]
    bundle = _image_bundle(from_arrow(path))
    assert _open_fds(paths) == []

    with bundle.iter_host() as host_it:
        next(host_it)
    assert _open_fds(paths) == []

    host_it = bundle.iter_host()
    next(host_it)
    host_it.close()
    assert _open_fds(paths) == []

    with bundle.iter_ready() as ready_it:
        next(ready_it)
    assert _open_fds(paths) == []

    preflight_flags: list[Any] = []
    real_build = engine.build_host_iterator

    def spy_build(*args: Any, **kwargs: Any) -> Any:
        preflight_flags.append(kwargs.get("skip_worker_preflight"))
        return real_build(*args, **kwargs)

    monkeypatch.setattr(engine, "build_host_iterator", spy_build)
    stats = compute_feature_stats(bundle, feature_key="image", axes=(1, 2))
    assert set(stats) == {"all"}
    # The bundle already ran the worker preflight on its source.
    assert preflight_flags == [True]
    assert _open_fds(paths) == []


def test_loader_worker_errors_name_the_shard_and_row(tmp_path: Path) -> None:
    from xylax.core.engine import HostWorkerError

    first = _write_image_shard(tmp_path / "a.arrow", 2)
    second = _write_image_shard(tmp_path / "b.arrow", 2, start=2)
    bundle = _image_bundle(from_arrow([first, second], mmap=False), batch_size=4)
    second.write_bytes(b"\0" * second.stat().st_size)

    with pytest.raises(HostWorkerError, match=r"b\.arrow.*shard 1, local row") as info:
        with bundle.iter_host() as host_it:
            next(host_it)
    assert info.value.stage == "source_getitem"


def test_read_errors_name_the_shard(tmp_path: Path) -> None:
    first = _write_shard(tmp_path / "a.arrow", [2])
    second = _write_shard(tmp_path / "b.arrow", [3], start=2)
    source = from_arrow([first, second], mmap=False)
    size = second.stat().st_size
    second.write_bytes(b"\0" * size)
    with pytest.raises(RuntimeError, match=r"b\.arrow.*shard 1, local row 1"):
        source[3]
    # Streaming metadata names the shard too (and the first row it could not read).
    with pytest.raises(RuntimeError, match=r"b\.arrow.*shard 1, local row 0"):
        list(source.iter_metadata_batches(["example_id"]))


def test_close_is_final_for_metadata_free_reads_and_copies(tmp_path: Path) -> None:
    schema = pa.schema([("x", pa.int64())])
    path = _write_ipc(
        tmp_path / "bare.arrow",
        schema,
        [pa.record_batch([pa.array([1, 2])], schema=schema)],
    )
    source = from_arrow(path)
    clone = pickle.loads(pickle.dumps(source))
    source.close()
    assert clone[0]["x"] == 1
    for closed in (source, pickle.loads(pickle.dumps(source)), copy.copy(source)):
        with pytest.raises(RuntimeError, match="closed"):
            closed.get_record_metadata(0)
        with pytest.raises(RuntimeError, match="closed"):
            closed[0]
    bare = from_arrow(path, metadata_columns=[], drop_unmapped=True)
    bare.source.close()  # type: ignore[union-attr]
    with pytest.raises(RuntimeError, match="closed"):
        bare[0]


def test_metadata_decode_errors_name_the_shard_and_failing_row(tmp_path: Path) -> None:
    schema = pa.schema([("x", pa.int64()), ("tag", pa.binary())])

    def _shard(name: str, tags: list[bytes]) -> Path:
        batch = pa.record_batch(
            [pa.array(range(len(tags))), pa.array(tags, pa.binary())], schema=schema
        )
        return _write_ipc(tmp_path / name, schema, [batch])

    first = _shard("a.arrow", [b"ok", b"ok"])
    second = _shard("b.arrow", [b"ok", b"ok", b"\xff\xfe"])
    source = from_arrow([first, second], metadata_columns=["tag"])
    for read in (source.get_record_metadata, source.__getitem__):
        with pytest.raises(
            RuntimeError, match=r"b\.arrow.*shard 1, local row 2.*not valid UTF-8"
        ):
            read(4)
    with pytest.raises(RuntimeError, match=r"b\.arrow.*shard 1, local row 2"):
        list(source.iter_metadata_batches(["tag"]))


def test_digest_is_portable_and_stat_assets_tracks_mtime(
    tmp_path: Path, shards: list[Path]
) -> None:
    copy_dir = tmp_path / "copy"
    shutil.copytree(tmp_path / "data", copy_dir)
    first = from_arrow(shards, dataset_name="toy")
    second = from_arrow(sorted(copy_dir.glob("*.arrow")), dataset_name="toy")
    assert get_source_provenance(first).mode == "verified"
    assert first.source_digest() == second.source_digest()
    rebased = from_arrow(shards, base_dir=tmp_path, dataset_name="toy")
    assert rebased.source_digest() != first.source_digest()

    stat = from_arrow(shards, stat_assets=True, dataset_name="toy")
    before = stat.source_digest()
    assert before != first.source_digest()
    st = shards[0].stat()
    os.utime(shards[0], ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert stat.source_digest() != before
    assert from_arrow(shards, dataset_name="toy").source_digest() == (
        first.source_digest()
    )


def _read_rows(source: ArrowIPCRecordSource, indices: list[int]) -> list[str]:
    return [source[i]["example_id"] for i in indices]


def test_spawned_workers_reopen_handles(shards: list[Path]) -> None:
    source = from_arrow(shards, max_open_shards=1)
    source[0]
    clone = pickle.loads(pickle.dumps(source, protocol=5))
    assert clone._pool == {} and clone[14]["example_id"] == "id-14"

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        futures = [pool.submit(_read_rows, source, [i, 14 - i]) for i in range(4)]
        results = [f.result() for f in futures]
    assert results == [[f"id-{i}", f"id-{14 - i}"] for i in range(4)]


@pytest.mark.parametrize("mmap", [True, False])
def test_from_arrow_excludes_text_columns_from_default_metadata(
    tmp_path: Path, mmap: bool
) -> None:
    schema = pa.schema(
        [
            ("example_id", pa.string()),
            ("text", pa.string()),
            ("text_pair", pa.string()),
            ("caption", pa.string()),
            ("year", pa.int64()),
        ]
    )
    shard = _write_ipc(
        tmp_path / "text_shard.arrow",
        schema,
        [
            pa.record_batch(
                [
                    pa.array(["r0", "r1"]),
                    pa.array(["doc zero", "doc one"]),
                    pa.array(["pair zero", "pair one"]),
                    pa.array(["cap zero", "cap one"]),
                    pa.array([2023, 2024]),
                ],
                schema=schema,
            )
        ],
    )
    src = from_arrow(
        shard,
        mmap=mmap,
        columns={"text": "caption"},
        drop_unmapped=True,
    )
    meta = src.get_record_metadata(0)
    assert "text" not in meta
    assert "text_pair" not in meta
    assert "caption" not in meta
    assert meta["year"] == 2023
    assert src[0]["metadata"] == meta
    leaf = src.source
    assert isinstance(leaf, ArrowIPCRecordSource)
    # _metadata_fields excludes text, text_pair, and caption under both mmap modes.
    assert leaf._metadata_fields == (
        schema.get_field_index("example_id"),
        schema.get_field_index("year"),
    )

    opted = from_arrow(shard, mmap=mmap, metadata_columns=["text"])
    assert opted.get_record_metadata(1)["text"] == "doc one"
