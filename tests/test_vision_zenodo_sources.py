"""Host Zenodo vision RecordSource security, download, archive extraction, and Grain worker tests."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import os
from pathlib import Path
import pickle
import shutil
import stat
import tarfile
import time
import zipfile

import numpy as np
from PIL import Image
import pytest

from test_vision_host_auto_augment import (
    NoopHostDeviceTransform as _ZenodoNoopDeviceTransform,
    WorkerIsolationAuditTransform as _ZenodoWorkerAuditTransform,
)
from xylax.core.engine import build_host_iterator
from xylax.core.protocols import ArraySpec, BatchSchema, RecordSource
from xylax.core.registry import DATASET_REGISTRY
from xylax.core.specs import HostStage, LoaderOptions, PipelinePlan, TopologySpec
import xylax.vision  # noqa: F401
from xylax.vision.host import decode as _host_decode
from xylax.vision.host.sources import zenodo as host_zenodo
from xylax.vision.specs import VisionClassificationSpec

DATASET = "zenodo:123?file=tiny.zip"


def _pil_png_bytes(value: int, *, size: tuple[int, int] = (4, 4)) -> bytes:
    buf = io.BytesIO()
    arr = np.full((size[0], size[1], 3), value, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _write_tiny_imagefolder_zip(tmp_path: Path) -> tuple[Path, str]:
    archive_path = tmp_path / "tiny.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        split_classes = {
            "train": ("class_a", "class_b", "class_c"),
            "val": ("class_b", "class_c"),
        }
        for split, class_names in split_classes.items():
            for index, class_name in enumerate(class_names):
                archive.writestr(
                    f"tiny-root/{split}/{class_name}/{split}_{class_name}.png",
                    _pil_png_bytes(index + 1),
                )
        archive.writestr(
            "tiny-root/train/.hidden/ignored.png",
            _pil_png_bytes(0),
        )
        # Loose files directly under a split belong to no class and are ignored, so
        # this undecodable one is never header-validated.
        archive.writestr("tiny-root/train/preview.png", b"not a png")
        archive.writestr("tiny-root/train/README.txt", b"not an image")
        archive.writestr(
            "tiny-root/.hidden_split/class_0/ignored.png",
            _pil_png_bytes(0),
        )
        archive.writestr("tiny-root/empty/", b"")

    checksum = hashlib.md5(archive_path.read_bytes()).hexdigest()
    return archive_path, checksum


def _install_v2_tiny_zenodo_record(
    monkeypatch: pytest.MonkeyPatch, archive_path: Path, checksum: str
) -> None:
    def fetch_record(record_id: str) -> dict:
        assert record_id == "123"
        return {
            "files": [
                {
                    "key": "tiny.zip",
                    "checksum": f"md5:{checksum}",
                    "size": archive_path.stat().st_size,
                    "links": {"content": "https://zenodo.org/api/files/unit/tiny.zip"},
                }
            ]
        }

    monkeypatch.setattr(host_zenodo, "_fetch_zenodo_record", fetch_record)

    def download_file(
        url: str, target: Path, *, expected_size: int, checksum: str
    ) -> None:
        assert url.startswith("https://zenodo.org/")
        assert expected_size == archive_path.stat().st_size
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive_path, target)

    monkeypatch.setattr(host_zenodo, "_download_file", download_file)


class _DownloadResponse(io.BytesIO):
    pass


def _download_staging_files(target: Path) -> list[Path]:
    return list(target.parent.glob(f".{target.name}.*.tmp"))


def _write_zip(path: Path, members: list[tuple[str, bytes]]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members:
            archive.writestr(name, payload)


def _write_tar(path: Path, members: list[tuple[tarfile.TarInfo, bytes | None]]) -> None:
    with tarfile.open(path, "w") as archive:
        for member, payload in members:
            archive.addfile(
                member, io.BytesIO(payload) if payload is not None else None
            )


def test_zenodo_source_parses_generic_imagefolder_spec() -> None:
    assert host_zenodo._parse_zenodo_uri(DATASET) == (123, "tiny.zip")

    with pytest.raises(ValueError, match="requires"):
        host_zenodo._parse_zenodo_uri("zenodo:123")

    with pytest.raises(ValueError, match="Unsupported zenodo: option"):
        host_zenodo._parse_zenodo_uri("zenodo:123?file=tiny.zip&root=data")


@pytest.mark.parametrize(
    "dataset_name",
    [
        "zenodo:abc?file=tiny.zip",
        "zenodo:0?file=tiny.zip",
        "zenodo:123/4?file=tiny.zip",
        "zenodo:123?file=../tiny.zip",
        "zenodo:123?file=/tmp/tiny.zip",
        "zenodo:123?file=dir/tiny.zip",
        "zenodo:123?file=dir%5Ctiny.zip",
        "zenodo:123?file=C%3A%5Ctiny.zip",
        "zenodo:123?file=..",
    ],
)
def test_zenodo_source_rejects_unsafe_record_ids_and_filenames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dataset_name: str
) -> None:
    def no_network(record_id: str) -> None:
        raise AssertionError(f"validation must precede the fetch of {record_id}")

    monkeypatch.setattr(host_zenodo, "_fetch_zenodo_record", no_network)
    with pytest.raises(ValueError, match="record id|filename"):
        host_zenodo.load_zenodo_uri(dataset_name, ["train"], data_dir=tmp_path)


@pytest.mark.parametrize(
    "url",
    [
        "http://zenodo.org/file.zip",
        "file:///tmp/file.zip",
        "https://example.com/file.zip",
        "https://zenodo.org.evil.example/file.zip",
        "https://user@zenodo.org/file.zip",
        "https://zenodo.org:444/file.zip",
        "https://zenodo.org:not-a-port/file.zip",
    ],
)
def test_zenodo_download_link_requires_https_zenodo_origin(url: str) -> None:
    spec = host_zenodo._ZenodoImageFolderSpec("123", "tiny.zip")

    with pytest.raises(ValueError, match="https://zenodo.org origin"):
        host_zenodo._zenodo_download_url(spec, {"links": {"content": url}})


@pytest.mark.parametrize("size", [-1, True, "100", 21 * 1024**3])
def test_zenodo_metadata_is_validated_before_cache_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, size: object
) -> None:
    monkeypatch.setattr(
        host_zenodo,
        "_fetch_zenodo_record",
        lambda record_id: {
            "files": [
                {
                    "key": "tiny.zip",
                    "size": size,
                    "links": {"content": "https://zenodo.org/unit/tiny.zip"},
                }
            ]
        },
    )

    with pytest.raises(ValueError, match="size|byte limit"):
        host_zenodo._prepare_zenodo_archive(
            host_zenodo._ZenodoImageFolderSpec("123", "tiny.zip"),
            tmp_path / "cache",
        )

    assert not (tmp_path / "cache").exists()


def test_zenodo_rejects_malformed_record_and_link_metadata() -> None:
    with pytest.raises(ValueError, match="record metadata"):
        host_zenodo._select_zenodo_file([], "tiny.zip")

    with pytest.raises(ValueError, match="links metadata"):
        host_zenodo._zenodo_download_url(
            host_zenodo._ZenodoImageFolderSpec("123", "tiny.zip"),
            {"links": ["https://zenodo.org/file"]},
        )


def test_zenodo_download_streams_and_atomically_replaces(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"bounded payload"
    checksum = hashlib.md5(payload).hexdigest()
    target = tmp_path / "files" / "tiny.zip"
    monkeypatch.setattr(
        host_zenodo.urllib.request,
        "urlopen",
        lambda url, timeout: _DownloadResponse(payload),
    )

    host_zenodo._download_file(
        "https://zenodo.org/file",
        target,
        expected_size=len(payload),
        checksum=f"md5:{checksum}",
    )

    assert target.read_bytes() == payload
    assert not _download_staging_files(target)


@pytest.mark.parametrize(
    ("payload", "expected_size", "checksum", "message"),
    [
        (b"short", 6, None, "size mismatch"),
        (b"oversized", 4, None, "byte limit"),
        (b"payload", 7, "md5:00000000000000000000000000000000", "checksum"),
    ],
)
def test_zenodo_download_failures_leave_no_partial_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    payload: bytes,
    expected_size: int,
    checksum: str | None,
    message: str,
) -> None:
    target = tmp_path / "tiny.zip"
    monkeypatch.setattr(
        host_zenodo.urllib.request,
        "urlopen",
        lambda url, timeout: _DownloadResponse(payload),
    )

    with pytest.raises(ValueError, match=message):
        host_zenodo._download_file(
            "https://zenodo.org/file",
            target,
            expected_size=expected_size,
            checksum=checksum,
        )

    assert not target.exists()
    assert not _download_staging_files(target)


def test_zenodo_download_timeout_and_deadline_leave_no_partial_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class TimeoutResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            raise TimeoutError("timed out")

    target = tmp_path / "tiny.zip"
    monkeypatch.setattr(
        host_zenodo.urllib.request,
        "urlopen",
        lambda url, timeout: TimeoutResponse(),
    )

    with pytest.raises(TimeoutError, match="timed out"):
        host_zenodo._download_file(
            "https://zenodo.org/file",
            target,
            expected_size=1,
            checksum=None,
        )
    assert not target.exists()
    assert not _download_staging_files(target)

    monkeypatch.setattr(
        host_zenodo.urllib.request,
        "urlopen",
        lambda url, timeout: _DownloadResponse(b"payload"),
    )
    times = iter([0, host_zenodo._ZENODO_DOWNLOAD_TIMEOUT_SECONDS + 1])
    monkeypatch.setattr(host_zenodo.time, "monotonic", lambda: next(times))

    with pytest.raises(TimeoutError, match="transfer time limit"):
        host_zenodo._download_file(
            "https://zenodo.org/file",
            target,
            expected_size=None,
            checksum=None,
        )
    assert not target.exists()
    assert not _download_staging_files(target)


@pytest.mark.parametrize("member_name", ["../escape.txt", "/absolute.txt"])
def test_zip_extraction_rejects_unsafe_paths(tmp_path: Path, member_name: str) -> None:
    archive_path = tmp_path / "hostile.zip"
    _write_zip(archive_path, [(member_name, b"payload")])

    with pytest.raises(ValueError, match="member path|escapes"):
        host_zenodo._extract_archive(archive_path, tmp_path / "output")


@pytest.mark.parametrize(
    ("file_type", "message"),
    [
        (stat.S_IFLNK, "link"),
        (stat.S_IFIFO, "regular file or directory"),
        (stat.S_IFCHR, "regular file or directory"),
    ],
)
def test_zip_extraction_rejects_links_and_special_files(
    tmp_path: Path, file_type: int, message: str
) -> None:
    archive_path = tmp_path / "special.zip"
    member = zipfile.ZipInfo("hostile-member")
    member.create_system = 3
    member.external_attr = (file_type | 0o777) << 16
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(member, "target")

    with pytest.raises(ValueError, match=message + ".*hostile-member"):
        host_zenodo._extract_archive(archive_path, tmp_path / "output")


def test_zip_extraction_rejects_duplicate_paths_and_enforces_budgets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dup_path = tmp_path / "duplicate.zip"
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(dup_path, "w") as archive:
            archive.writestr("same.txt", b"first")
            archive.writestr("same.txt", b"second")
    with pytest.raises(ValueError, match="duplicate.*same.txt"):
        host_zenodo._extract_archive(dup_path, tmp_path / "dup-output")

    budget_path = tmp_path / "budget.zip"
    _write_zip(budget_path, [("one.txt", b"12"), ("two.txt", b"34")])

    monkeypatch.setattr(host_zenodo, "_ZENODO_MAX_EXTRACTED_BYTES", 3)
    with pytest.raises(ValueError, match="expanded size"):
        host_zenodo._extract_archive(budget_path, tmp_path / "size-output")

    monkeypatch.setattr(host_zenodo, "_ZENODO_MAX_EXTRACTED_BYTES", 100)
    monkeypatch.setattr(host_zenodo, "_ZENODO_MAX_ARCHIVE_MEMBERS", 1)
    with pytest.raises(ValueError, match="member count"):
        host_zenodo._extract_archive(budget_path, tmp_path / "count-output")


def test_archive_preflight_checks_available_cache_space(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive_path = tmp_path / "disk.zip"
    _write_zip(archive_path, [("payload.txt", b"1234")])
    disk_usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(
        host_zenodo.shutil,
        "disk_usage",
        lambda path: disk_usage._replace(free=3),
    )

    with pytest.raises(ValueError, match="only 3 bytes free"):
        host_zenodo._extract_archive(archive_path, tmp_path / "output")


@pytest.mark.parametrize(
    ("member_type", "message"),
    [
        (tarfile.SYMTYPE, "link"),
        (tarfile.LNKTYPE, "link"),
        (tarfile.FIFOTYPE, "special file"),
        (tarfile.CHRTYPE, "special file"),
    ],
)
def test_tar_extraction_rejects_links_and_special_files(
    tmp_path: Path, member_type: bytes, message: str
) -> None:
    archive_path = tmp_path / "hostile.tar"
    member = tarfile.TarInfo("hostile-member")
    member.type = member_type
    member.linkname = "target"
    _write_tar(archive_path, [(member, None)])

    with pytest.raises(ValueError, match=message + ".*hostile-member"):
        host_zenodo._extract_archive(archive_path, tmp_path / "output")


def test_tar_extraction_rejects_unsafe_duplicate_and_oversized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name, member_names, message in (
        ("escape.tar", ["../escape"], "member path|escapes"),
        ("duplicate.tar", ["same", "same"], "duplicate.*same"),
    ):
        archive_path = tmp_path / name
        members = []
        for member_name in member_names:
            member = tarfile.TarInfo(member_name)
            member.size = 1
            members.append((member, b"x"))
        _write_tar(archive_path, members)

        with pytest.raises(ValueError, match=message):
            host_zenodo._extract_archive(archive_path, tmp_path / f"{name}-output")

    huge_path = tmp_path / "declared-size.tar"
    member = tarfile.TarInfo("huge.bin")
    member.size = 101
    _write_tar(huge_path, [(member, b"\0" * 101)])
    monkeypatch.setattr(host_zenodo, "_ZENODO_MAX_EXTRACTED_BYTES", 100)
    with pytest.raises(ValueError, match="expanded size.*101"):
        host_zenodo._extract_archive(huge_path, tmp_path / "huge-output")


def test_zip_and_tar_happy_paths_still_extract(tmp_path: Path) -> None:
    zip_path = tmp_path / "normal.zip"
    _write_zip(zip_path, [("root/class/image.txt", b"zip")])
    zip_output = tmp_path / "zip-output"
    host_zenodo._extract_archive(zip_path, zip_output)
    assert (zip_output / "root" / "class" / "image.txt").read_bytes() == b"zip"

    tar_path = tmp_path / "normal.tar"
    member = tarfile.TarInfo("root/class/image.txt")
    member.size = 3
    _write_tar(tar_path, [(member, b"tar")])
    tar_output = tmp_path / "tar-output"
    host_zenodo._extract_archive(tar_path, tar_output)
    assert (tar_output / "root" / "class" / "image.txt").read_bytes() == b"tar"


def test_zenodo_cache_preparation_is_serialized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive_path, checksum = _write_tiny_imagefolder_zip(tmp_path)
    calls = 0

    monkeypatch.setattr(
        host_zenodo,
        "_fetch_zenodo_record",
        lambda record_id: {
            "files": [
                {
                    "key": "tiny.zip",
                    "checksum": f"md5:{checksum}",
                    "size": archive_path.stat().st_size,
                    "links": {"content": "https://zenodo.org/unit/tiny.zip"},
                }
            ]
        },
    )

    def download(url: str, target: Path, *, expected_size: int, checksum: str) -> None:
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive_path, target)

    monkeypatch.setattr(host_zenodo, "_download_file", download)
    spec = host_zenodo._ZenodoImageFolderSpec("123", "tiny.zip")
    data_dir = tmp_path / "cache"

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _: host_zenodo._prepare_zenodo_archive(spec, data_dir),
                range(2),
            )
        )

    assert calls == 1
    assert results[0] == results[1]
    extract_dir, resolved_checksum = results[0]
    assert resolved_checksum == f"md5:{checksum}"
    assert (extract_dir / "tiny-root" / "train").is_dir()
    assert not list(extract_dir.parent.glob(".tiny.*"))


def test_zenodo_registry_and_missing_file_or_empty_split_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert "zenodo:" not in DATASET_REGISTRY

    monkeypatch.setattr(
        host_zenodo,
        "_fetch_zenodo_record",
        lambda record_id: {"files": [{"key": "other.zip"}]},
    )
    with pytest.raises(ValueError, match="does not contain file"):
        host_zenodo.load_zenodo_uri(
            DATASET, ["train"], data_dir=tmp_path / "cache-missing"
        )

    archive_path, checksum = _write_tiny_imagefolder_zip(tmp_path)
    _install_v2_tiny_zenodo_record(monkeypatch, archive_path, checksum)
    with pytest.raises(ValueError, match="split 'empty' has no images"):
        host_zenodo.load_zenodo_uri(
            DATASET, ["empty"], data_dir=tmp_path / "cache-empty"
        )


@pytest.mark.parametrize(
    ("split", "members"),
    [
        # Dotfiles and dot-directories are not data, as in ``from_folder``.
        ("dotonly", ("class_a/.hidden.png", "class_a/.cache/b.png")),
        # Files directly under a split belong to no class.
        ("looseonly", ("preview.png", "class_a/.hidden.png")),
    ],
)
def test_zenodo_split_without_class_images_has_no_images(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    split: str,
    members: tuple[str, ...],
) -> None:
    archive_path = tmp_path / "tiny.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("tiny-root/train/class_a/a.png", _pil_png_bytes(1))
        for index, member in enumerate(members, start=2):
            archive.writestr(f"tiny-root/{split}/{member}", _pil_png_bytes(index))
    checksum = hashlib.md5(archive_path.read_bytes()).hexdigest()
    _install_v2_tiny_zenodo_record(monkeypatch, archive_path, checksum)

    with pytest.raises(ValueError, match=f"split '{split}' has no images"):
        host_zenodo.load_zenodo_uri(DATASET, [split], data_dir=tmp_path / "cache")


def test_typed_zenodo_loader_matches_the_uri(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive_path, checksum = _write_tiny_imagefolder_zip(tmp_path)
    _install_v2_tiny_zenodo_record(monkeypatch, archive_path, checksum)

    (typed,) = host_zenodo.load_zenodo_imagefolder_splits(
        123, ["val"], archive="tiny.zip", data_dir=tmp_path / "cache"
    )
    (from_uri,) = host_zenodo.load_zenodo_uri(
        DATASET, ["val"], data_dir=tmp_path / "cache"
    )

    assert typed.source_digest() == from_uri.source_digest()
    assert typed.get_record_metadata(0)["dataset"] == DATASET


@pytest.mark.parametrize(
    ("record_id", "archive", "message"),
    [
        (0, "tiny.zip", "record id"),
        (True, "tiny.zip", "record id"),
        ("123", "tiny.zip", "record id"),
        (123, "", "archive file name"),
        (123, "../tiny.zip", "filename"),
    ],
)
def test_typed_zenodo_loader_rejects_bad_record_ids_and_archives(
    tmp_path: Path, record_id: object, archive: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        host_zenodo.load_zenodo_imagefolder_splits(
            record_id,  # type: ignore[arg-type]
            ["val"],
            archive=archive,
            data_dir=tmp_path,
        )


def test_v2_zenodo_image_validation_shares_decode_header_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "img.png"
    path.write_bytes(_pil_png_bytes(1, size=(4, 4)))

    monkeypatch.setattr(_host_decode, "_MAX_IMAGE_BYTES", 1)
    with pytest.raises(ValueError, match="encoded-file limit"):
        host_zenodo._validate_image_file(path)

    monkeypatch.setattr(_host_decode, "_MAX_IMAGE_BYTES", 256 * 1024**2)
    monkeypatch.setattr(_host_decode, "_MAX_IMAGE_PIXELS", 15)
    with pytest.raises(ValueError, match="decoded pixels"):
        host_zenodo._validate_image_file(path)


def test_v2_zenodo_record_source_loads_splits_pickles_and_runs_in_grain_workers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import xylax

    archive_path, checksum = _write_tiny_imagefolder_zip(tmp_path)
    _install_v2_tiny_zenodo_record(monkeypatch, archive_path, checksum)

    data_dir = tmp_path / "cache"
    train_src, val_src = host_zenodo.load_zenodo_uri(
        DATASET, ["train", "val"], data_dir=data_dir
    )
    assert isinstance(train_src, RecordSource)
    assert isinstance(val_src, RecordSource)
    assert len(train_src) == 3
    assert len(val_src) == 2

    # Archive-wide class vocabulary matches separate loads
    (val_only,) = host_zenodo.load_zenodo_uri(DATASET, ["val"], data_dir=data_dir)
    assert [int(train_src[i]["label"]) for i in range(len(train_src))] == [0, 1, 2]
    assert [int(val_src[i]["label"]) for i in range(len(val_src))] == [1, 2]
    assert [int(val_only[i]["label"]) for i in range(len(val_only))] == [1, 2]
    assert val_src.source_digest() == val_only.source_digest()
    assert train_src.source_digest() != val_src.source_digest()

    # Metadata available without pixel decode; strings are str, class_index is int64
    meta0 = train_src.get_record_metadata(0)
    assert meta0["dataset"] == DATASET
    assert meta0["record_id"] == "123"
    assert meta0["archive"] == "tiny.zip"
    assert meta0["split"] == "train"
    assert meta0["class_name"] == "class_a"
    assert meta0["class_index"] == np.int64(0)
    assert meta0["example_id"] == "train/class_a/train_class_a.png"

    # End-to-end load through xylax.load
    spec = VisionClassificationSpec(
        image_size=8,
        val_resize_size=None,
        num_classes=3,
        normalize_image=False,
        permute_image=True,
    )
    bundle = xylax.load(
        val_src,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=0,
            num_workers=0,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
    )
    with bundle.iter_ready(prefetch=0) as it:
        batch = next(it)
    assert bundle.cardinality == 1
    assert batch["image"].shape == (2, 3, 8, 8)
    np.testing.assert_array_equal(np.asarray(batch["metadata"]["class_index"]), [1, 2])
    np.testing.assert_array_equal(np.asarray(batch["metadata"]["hard_label"]), [1, 2])

    # Pickle round-trip + a spawned Grain worker
    restored = pickle.loads(pickle.dumps(train_src))
    np.testing.assert_array_equal(restored[0]["image"], train_src[0]["image"])

    schema = BatchSchema(
        {
            "image": ArraySpec((None, 4, 4, 3), "uint8"),
            "label": ArraySpec((None,), "int64"),
            "worker_pid": ArraySpec((None,), "int64"),
        }
    )
    plan = PipelinePlan(
        host=HostStage(preprocess=(_ZenodoWorkerAuditTransform(),)),
        device=_ZenodoNoopDeviceTransform(),
        host_schema=schema,
        device_schema=schema,
    )
    options = LoaderOptions(
        global_batch_size=2,
        mode="eval",
        num_workers=1,
        per_worker_buffer_size=1,
        metadata_mode="numeric_only",
    )
    main_pid = os.getpid()
    worker_pids: set[int] = set()
    labels_seen: list[int] = []
    with build_host_iterator(
        train_src,
        plan,
        loader_options=options,
        topology=TopologySpec(),
        epoch=0,
    ) as host_iter:
        for batch in host_iter:
            valid = np.asarray(batch["padding_mask"])
            worker_pids.update(
                int(p) for p in np.asarray(batch["worker_pid"])[valid].tolist()
            )
            labels_seen.extend(
                int(x) for x in np.asarray(batch["label"])[valid].tolist()
            )
            assert "class_index" in batch["metadata"]
            assert "class_name" not in batch["metadata"]

    assert sorted(labels_seen) == [0, 1, 2]
    assert any(pid != main_pid for pid in worker_pids)
