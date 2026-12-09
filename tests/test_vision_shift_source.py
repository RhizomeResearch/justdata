"""SHIFT RecordSource indexing, member reads, decoding, metadata, provenance, download,
and end-to-end ``VisionDenseSpec`` tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import errno
import functools
import hashlib
import io
import json
import operator
import os
from pathlib import Path
import pickle
import select
import shutil
import signal
import sys
from typing import Any, get_args
import zipfile

import numpy as np
import pytest

from loader_harness import (
    assert_matches_schema,
    encode_jpeg_bytes,
    encode_rgb_png_bytes,
    quaternion_to_matrix,
)
import xylax
from xylax.core import _storage
from xylax.core.filters import filter_by_metadata
from xylax.core.replay import collect_source_backend_versions
from xylax.core.specs import LoaderOptions
from xylax.vision.host.geometry import (
    restore_boxes,
    restore_boxes_3d,
    restore_intrinsics,
)
from xylax.vision.host.sources import shift
from xylax.vision.specs import (
    CameraTargetConfig,
    DenseGeometryConfig,
    DepthTargetConfig,
    FlowTargetConfig,
    InstanceTargetConfig,
    SemanticTargetConfig,
    VisionDenseSpec,
)

WIDTH, HEIGHT = 20, 12
VIEW = "front"
SPLIT = "val"
DIRECTORY = f"discrete/images/{SPLIT}/{VIEW}"
VIDEOS = ("aaaa-0001", "bbbb-0002")
FRAMES = (0, 10, 20)
ALL_ANNOTATIONS = get_args(shift.ShiftAnnotation)
# SHIFT's label config order, which defines instance class ids.
CATEGORIES = ("pedestrian", "car", "truck", "bus", "motorcycle", "bicycle")
SEMANTIC_CLASSES = 23


@dataclass(frozen=True)
class Instance:
    track_id: int
    category: str
    box: tuple[int, int, int, int]  # inclusive x1, y1, x2, y2; also the mask rectangle
    orientation: tuple[float, float, float]
    location: tuple[float, float, float]
    dimension: tuple[float, float, float]  # height, width, length


def _instances(video_rank: int, frame: int) -> list[Instance]:
    if (video_rank, frame) == (1, 10):
        return []
    instances = [
        Instance(
            7 + video_rank,
            "car",
            (2, 3, 5, 7),
            (0.0, np.pi / 2, 0.0),
            (1.0, 0.5, 12.0),
            (1.5, 2.0, 4.0),
        )
    ]
    if frame == 0:
        instances.append(
            Instance(
                20 + video_rank,
                "bicycle",
                (10, 1, 12, 4),
                (0.3, -0.7, 0.2),
                (-2.0, 0.1, 8.0),
                (1.1, 0.6, 1.8),
            )
        )
    return instances


def _rotation_degrees(video_rank: int, frame: int) -> list[float]:
    if (video_rank, frame) == (0, 0):
        return [0.0, 0.0, 90.0]
    if (video_rank, frame) == (0, 10):
        return [10.0, -20.0, 35.0]
    return [0.0, 0.0, 0.0]


def _location(video_rank: int, frame: int) -> list[float]:
    return [1.0 + video_rank, 2.0 + frame, 3.0]


def _attributes(video_rank: int) -> dict[str, str]:
    return {
        "weather_coarse": ("foggy", "clear")[video_rank],
        "timeofday_coarse": "daytime",
        "view": VIEW,
        "town": ("10HD", "01")[video_rank],
        "sun_altitude_angle": ("-2", "60")[video_rank],
        "fog_density": ("3.0", "1.0")[video_rank],
    }


def _class_map(video_rank: int, frame: int) -> np.ndarray:
    ids = np.arange(HEIGHT * WIDTH).reshape(HEIGHT, WIDTH) + frame + video_rank
    return (ids % SEMANTIC_CLASSES).astype(np.uint8)


def _depth_meters(video_rank: int, frame: int) -> np.ndarray:
    return 1.0 + 3.7 * np.arange(HEIGHT * WIDTH).reshape(HEIGHT, WIDTH) + frame / 10


def _normalized_flow(video_rank: int, frame: int) -> np.ndarray:
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    # Sixteenths are exact in float16.
    return np.stack(((x - 8 + frame) / 16, (y - 6 - video_rank) / 16), axis=-1)


def _image(video_rank: int, frame: int) -> bytes:
    pixels = np.full(
        (HEIGHT, WIDTH, 3), (40 * video_rank + frame) % 256, dtype=np.uint8
    )
    return encode_jpeg_bytes(pixels)


def _semseg_png(video_rank: int, frame: int) -> bytes:
    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    rgb[..., 0] = _class_map(video_rank, frame)
    return encode_rgb_png_bytes(rgb)


def _depth_png(video_rank: int, frame: int) -> bytes:
    fixed = np.rint(_depth_meters(video_rank, frame) / 1000 * 2**24).astype(np.int64)
    rgb = np.stack((fixed & 255, (fixed >> 8) & 255, fixed >> 16), axis=-1)
    return encode_rgb_png_bytes(rgb.astype(np.uint8))


def _flow_npz(video_rank: int, frame: int) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, flow=_normalized_flow(video_rank, frame).astype(np.float16))
    return buffer.getvalue()


def _rle_counts(mask: np.ndarray) -> str:
    """Scalar COCO compressed RLE encoder (column-major runs, background first)."""
    runs: list[int] = []
    current, length = False, 0
    for value in mask.T.reshape(-1).tolist():
        if bool(value) != current:
            runs.append(length)
            current, length = bool(value), 0
        length += 1
    runs.append(length)
    return _encode_runs(runs)


def _encode_runs(runs: list[int]) -> str:
    chars: list[str] = []
    for i, count in enumerate(runs):
        x = count - runs[i - 2] if i > 2 else count
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = x != -1 if c & 0x10 else x != 0
            if more:
                c |= 0x20
            chars.append(chr(c + 48))
    return "".join(chars)


def _box_mask(box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[y1 : y2 + 1, x1 : x2 + 1] = True
    return mask


def _original_boxes(instances: list[Instance]) -> np.ndarray:
    """Exclusive original-frame boxes of the fixture's inclusive ``box`` tuples."""
    return np.array(
        [[x1, y1, x2 + 1, y2 + 1] for x1, y1, x2, y2 in (i.box for i in instances)],
        dtype=np.float32,
    ).reshape(-1, 4)


def _label(instance: Instance, kind: str) -> dict[str, Any]:
    x1, y1, x2, y2 = instance.box
    label: dict[str, Any] = {
        "id": str(instance.track_id),
        "attributes": {"type": "vehicle.test"},
        "category": instance.category,
        "box2d": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
    }
    if kind == "det_3d":
        label["box3d"] = {
            "alpha": 0.0,
            "orientation": list(instance.orientation),
            "location": list(instance.location),
            "dimension": list(instance.dimension),
        }
    if kind == "det_insseg_2d":
        label["rle"] = {
            "counts": _rle_counts(_box_mask(instance.box)),
            "size": [HEIGHT, WIDTH],
        }
    return label


def _scalabel(kind: str) -> dict[str, Any]:
    frames = []
    for rank, video in enumerate(VIDEOS):
        for frame in FRAMES:
            frames.append(
                {
                    "name": f"{frame:08d}_img_{VIEW}.jpg",
                    "videoName": video,
                    "intrinsics": {
                        "focal": [10.0, 10.0],
                        "center": [10.0, 6.0],
                        "skew": 0,
                    },
                    "extrinsics": {
                        "location": _location(rank, frame),
                        "rotation": _rotation_degrees(rank, frame),
                    },
                    "attributes": _attributes(rank),
                    "frameIndex": frame,
                    "labels": [
                        _label(instance, kind) for instance in _instances(rank, frame)
                    ],
                }
            )
    return {
        # A top-level number puts its '.', 'e' and '+' on read-chunk boundaries when
        # labels stream one byte at a time.
        "version": 1.25e20,
        "frames": frames,
        "config": {
            "imageSize": {"width": WIDTH, "height": HEIGHT},
            "categories": [{"name": name} for name in CATEGORIES],
        },
    }


_PAYLOADS = {
    "img": ("jpg", _image),
    "semseg": ("png", _semseg_png),
    "depth": ("png", _depth_png),
    "flow": ("npz", _flow_npz),
}


def _write_archive(path: Path, group: str) -> None:
    extension, payload = _PAYLOADS[group]
    members = [
        (f"{video}/{frame:08d}_{group}_{VIEW}.{extension}", payload(rank, frame))
        for rank, video in enumerate(VIDEOS)
        for frame in FRAMES
    ]
    members.append(
        (f"{VIDEOS[0]}/00000500_{group}_{VIEW}.{extension}", payload(0, 500))
    )
    # The real archives' central directories are not sorted by name.
    members = members[3:] + members[:3]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for index, (name, data) in enumerate(members):
            if group == "depth" and index == 1:
                with archive.open(zipfile.ZipInfo(name), "w", force_zip64=True) as out:
                    out.write(data)
            else:
                archive.writestr(name, data)


def _write_tree(root: Path) -> Path:
    directory = root / DIRECTORY
    directory.mkdir(parents=True)
    for kind in ("det_2d", "det_3d", "det_insseg_2d"):
        (directory / f"{kind}.json").write_text(json.dumps(_scalabel(kind)))
    for group in _PAYLOADS:
        _write_archive(directory / f"{group}.zip", group)
    return directory


@pytest.fixture
def shift_root(tmp_path: Path) -> Path:
    root = tmp_path / "shift"
    _write_tree(root)
    return root


def _load(root: Path, annotations=ALL_ANNOTATIONS, **kwargs: Any):
    (source,) = shift.load_shift_splits(
        VIEW, [SPLIT], annotations=annotations, root=root, **kwargs
    )
    return source


def _row(video_rank: int, frame: int) -> int:
    return video_rank * len(FRAMES) + FRAMES.index(frame)


def _rx(a: float) -> np.ndarray:
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _ry(a: float) -> np.ndarray:
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rz(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def test_fixture_tree_has_a_zip64_member_and_stays_small(shift_root: Path) -> None:
    with zipfile.ZipFile(shift_root / DIRECTORY / "depth.zip") as archive:
        info = archive.infolist()[1]
    with (shift_root / DIRECTORY / "depth.zip").open("rb") as handle:
        handle.seek(info.header_offset + 26)
        name_size, extra_size = np.frombuffer(handle.read(4), dtype="<u2")
        handle.seek(info.header_offset + 30 + int(name_size))
        extra = handle.read(int(extra_size))
    assert extra[:2] == b"\x01\x00"  # zip64 extended information extra field
    total = sum(path.stat().st_size for path in shift_root.rglob("*") if path.is_file())
    assert total < 10 * 1024**2


def test_records_decode_to_the_per_sample_contract(shift_root: Path) -> None:
    source = _load(shift_root)
    assert shift.SHIFT_SEMANTIC_CLASS_VALUES == tuple(range(SEMANTIC_CLASSES))
    assert shift.SHIFT_INSTANCE_CLASS_VALUES == tuple(range(len(CATEGORIES)))
    assert len(source) == len(VIDEOS) * len(FRAMES)
    assert source.record_keys() == {
        "image",
        "instances",
        "camera",
        "mask",
        "depth",
        "flow",
        "metadata",
    }
    for rank, video in enumerate(VIDEOS):
        for frame in FRAMES:
            record = source[_row(rank, frame)]
            assert record["image"] == _image(rank, frame)
            assert record["mask"].dtype == np.uint8
            np.testing.assert_array_equal(record["mask"], _class_map(rank, frame))
            assert record["depth"].dtype == np.float32
            # 24-bit fixed point over 1000 m quantizes to 1000 / 2**24 m.
            np.testing.assert_allclose(
                record["depth"], _depth_meters(rank, frame), rtol=0, atol=1e-4
            )
            y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
            expected_flow = np.stack(
                (
                    (x - 8 + frame) / 16 * (WIDTH / 2),
                    -(y - 6 - rank) / 16 * (HEIGHT / 2),
                ),
                axis=-1,
            )
            assert record["flow"].dtype == np.float32
            np.testing.assert_array_equal(record["flow"], expected_flow)

            instances = record["instances"]
            expected = _instances(rank, frame)
            np.testing.assert_array_equal(instances["boxes"], _original_boxes(expected))
            assert instances["boxes"].dtype == np.float32
            assert instances["class_ids"].dtype == np.int32
            assert instances["class_ids"].tolist() == [
                CATEGORIES.index(i.category) for i in expected
            ]
            assert instances["track_ids"].dtype == np.int64
            assert instances["track_ids"].tolist() == [i.track_id for i in expected]
            index_map = np.full((HEIGHT, WIDTH), -1, dtype=np.int16)
            for row, instance in enumerate(expected):
                index_map[_box_mask(instance.box)] = row
            assert instances["mask_index_map"].dtype == np.int16
            np.testing.assert_array_equal(instances["mask_index_map"], index_map)
            assert instances["boxes_3d"].shape == (len(expected), 10)
            assert instances["boxes_3d"].dtype == np.float32
            np.testing.assert_array_equal(
                record["camera"]["intrinsics"],
                np.array([[10, 0, 10], [0, 10, 6], [0, 0, 1]], dtype=np.float32),
            )
            assert record["camera"]["extrinsics"].dtype == np.float32


_MAX_INSTANCES = 4


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_every_annotation_reaches_device_and_restores_through_vision_dense_spec(
    shift_root: Path, mode: str
) -> None:
    import jax

    spec = VisionDenseSpec(
        # Scale 1.5 both ways; training crops 16x16 out of 18x30 and always flips.
        geometry=DenseGeometryConfig(
            train_crop_size=16,
            train_resize_range=(18, 18),
            horizontal_flip_probability=1.0,
            eval_long_side=30,
            eval_upscale=True,
            patch_size=4,
        ),
        semantic=SemanticTargetConfig(class_values=shift.SHIFT_SEMANTIC_CLASS_VALUES),
        instances=InstanceTargetConfig(
            class_values=shift.SHIFT_INSTANCE_CLASS_VALUES,
            max_instances=_MAX_INSTANCES,
            track_ids=True,
            masks=True,
            boxes_3d=True,
        ),
        depth=DepthTargetConfig(),
        flow=FlowTargetConfig(),
        camera=CameraTargetConfig(extrinsics=True),
    )
    bundle = xylax.load(
        f"shift:{VIEW}?annotations={','.join(ALL_ANNOTATIONS)}",
        spec,
        split=SPLIT,
        data_dir=shift_root.parent,
        loader_options=LoaderOptions(
            global_batch_size=3, mode=mode, seed=0, num_workers=0
        ),
    )
    with bundle.iter_ready() as it:
        batches = list(it)
    assert len(batches) == 2
    source = _load(shift_root)
    seen = 0
    for batch in batches:
        assert_matches_schema(
            batch, bundle.device_schema, jax.dtypes.canonicalize_dtype
        )
        instances = {
            key: np.asarray(value) for key, value in batch["instances"].items()
        }
        index_map = instances["mask_index_map"]
        np.testing.assert_array_equal(
            instances["masks"],
            index_map[:, None] == np.arange(_MAX_INSTANCES)[None, :, None, None],
        )
        for b in range(len(index_map)):
            record = {
                key: np.asarray(value)[b] for key, value in batch["geometry"].items()
            }
            assert bool(record["horizontal_flip"]) == (mode == "train")
            rank = int(batch["metadata"]["video_index"][b])
            frame = int(batch["metadata"]["frame_index"][b])
            expected = _instances(rank, frame)
            count = int(instances["num_instances"][b])
            if mode == "eval":
                assert count == len(expected)
            boxes = instances["boxes"][b, :count]
            for row, box in enumerate(boxes):
                ys, xs = np.nonzero(index_map[b] == row)
                np.testing.assert_allclose(
                    box, [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], atol=1.0
                )
            track_ids = [instance.track_id for instance in expected]
            rows = [track_ids.index(t) for t in instances["track_ids"][b, :count]]
            original = _original_boxes(expected)[rows]
            restored = restore_boxes(boxes, record)
            if mode == "eval":
                np.testing.assert_allclose(restored, original, atol=1e-5)
            else:
                # Training boxes are clipped to the crop, so they restore inside
                # their original box.
                assert np.all(restored[:, :2] >= original[:, :2] - 1e-5)
                assert np.all(restored[:, 2:] <= original[:, 2:] + 1e-5)
            np.testing.assert_allclose(
                restore_boxes_3d(instances["boxes_3d"][b, :count], record),
                source[_row(rank, frame)]["instances"]["boxes_3d"][rows],
                atol=1e-6,
            )
            np.testing.assert_allclose(
                restore_intrinsics(
                    np.asarray(batch["camera"]["intrinsics"])[b], record
                ),
                [[10, 0, 10], [0, 10, 6], [0, 0, 1]],
                atol=1e-5,
            )
            seen += 1
    assert seen == len(VIDEOS) * len(FRAMES)


def test_boxes_3d_follow_scalabel_center_size_and_rotation(shift_root: Path) -> None:
    boxes = _load(shift_root, annotations=("det_3d",))[_row(0, 0)]["instances"][
        "boxes_3d"
    ]
    # Center is the location; dimension (h, w, l) = (1.5, 2.0, 4.0) gives (l, h, w).
    np.testing.assert_allclose(boxes[0, :6], [1.0, 0.5, 12.0, 4.0, 1.5, 2.0])
    # A pure +90 degree yaw about camera y.
    s = np.sqrt(0.5)
    np.testing.assert_allclose(boxes[0, 6:], [s, 0.0, s, 0.0], atol=1e-7)
    np.testing.assert_allclose(boxes[1, :6], [-2.0, 0.1, 8.0, 1.8, 1.1, 0.6], rtol=1e-6)
    rx, ry, rz = 0.3, -0.7, 0.2
    np.testing.assert_allclose(
        quaternion_to_matrix(boxes[1, 6:].astype(np.float64)),
        _rx(rx) @ _rz(rz) @ _ry(ry),
        atol=1e-6,
    )
    assert boxes[1, 6] >= 0


def test_extrinsics_are_right_handed_camera_to_world(shift_root: Path) -> None:
    source = _load(shift_root, annotations=())
    # Yaw 90 degrees in CARLA's left-handed world (x forward, y right, z up): the camera
    # looks along CARLA +y, its right is CARLA -x, its down is -z; mirroring y yields a
    # right-handed world (x forward, y left, z up).
    np.testing.assert_allclose(
        source[_row(0, 0)]["camera"]["extrinsics"],
        [[-1, 0, 0, 1], [0, 0, -1, -2], [0, -1, 0, 3], [0, 0, 0, 1]],
        atol=1e-6,
    )
    # Identity rotation: forward -> x, right -> CARLA +y -> -y after mirroring, down -> -z.
    np.testing.assert_allclose(
        source[_row(1, 20)]["camera"]["extrinsics"],
        [[0, 0, 1, 2], [-1, 0, 0, -22], [0, -1, 0, 3], [0, 0, 0, 1]],
        atol=1e-6,
    )
    # rotation (roll, pitch, yaw) in degrees composes as R = Rz(yaw) Ry(pitch) Rx(roll)
    # after re-expressing the camera point in CARLA axes (x_fwd, y_right, z_up).
    roll, pitch, yaw = np.radians([10.0, -20.0, 35.0])
    camera_to_carla = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]])
    expected = np.eye(4)
    expected[:3, :3] = _rz(yaw) @ _ry(pitch) @ _rx(roll) @ camera_to_carla
    expected[:3, 3] = [1.0, 12.0, 3.0]
    np.testing.assert_allclose(
        source[_row(0, 10)]["camera"]["extrinsics"],
        np.diag([1, -1, 1, 1]) @ expected,
        atol=1e-6,
    )


def test_metadata_identifies_frames_and_types_attributes(shift_root: Path) -> None:
    source = _load(shift_root, annotations=())
    metadata = source.get_record_metadata(_row(1, 10))
    assert metadata == {
        "dataset": "shift",
        "split": SPLIT,
        "example_id": f"{VIEW}/{VIDEOS[1]}/00000010",
        "view": VIEW,
        "video": VIDEOS[1],
        "video_index": 1,
        "frame_index": 10,
        "weather_coarse": "clear",
        "timeofday_coarse": "daytime",
        "town": "01",
        "sun_altitude_angle": 60.0,
        "fog_density": 1.0,
    }
    assert source[_row(1, 10)]["metadata"] == metadata
    assert source[_row(1, 10)]["instances"]["boxes"].shape == (0, 4)


def test_images_false_loads_labels_without_img_zip(shift_root: Path) -> None:
    with_images = _load(shift_root, annotations=("semseg",)).source_digest()
    (shift_root / DIRECTORY / "img.zip").unlink()
    source = _load(shift_root, annotations=("semseg",), images=False)
    assert not source.images
    assert source.record_keys() == {"instances", "camera", "mask", "metadata"}
    record = source[_row(0, FRAMES[0])]
    assert "image" not in record
    np.testing.assert_array_equal(record["mask"], _class_map(0, FRAMES[0]))
    description = source.describe_source()
    assert description["images"] is False
    assert description["excluded_unlabeled_members"] == {"semseg.zip": 1}
    assert source.source_digest() != with_images
    spec = VisionDenseSpec(
        geometry=DenseGeometryConfig(),
        semantic=SemanticTargetConfig(class_values=shift.SHIFT_SEMANTIC_CLASS_VALUES),
    )
    with pytest.raises(ValueError, match=r"requires one of \['image'"):
        xylax.load(source, spec, loader_options=LoaderOptions(global_batch_size=1))


def test_frame_500_members_are_excluded_and_counted(shift_root: Path) -> None:
    description = _load(shift_root).describe_source()
    assert description["num_examples"] == 6
    assert description["num_videos"] == 2
    assert description["excluded_unlabeled_members"] == {
        "img.zip": 1,
        "semseg.zip": 1,
        "depth.zip": 1,
        "flow.zip": 1,
    }
    assert description["provenance"] == "verified"


def test_metadata_filters_read_no_payloads(
    shift_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _load(shift_root)

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("payload read during metadata filtering")

    monkeypatch.setattr(type(source), "__getitem__", fail)
    monkeypatch.setattr(shift._MemberReader, "read", fail)
    foggy = filter_by_metadata(weather_coarse="foggy").select_indices(source)
    assert foggy.tolist() == [0, 1, 2]
    dense_fog = filter_by_metadata(fog_density=3.0, frame_index_in=[10, 20])
    assert dense_fog.select_indices(source).tolist() == [1, 2]


def _part_state(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns


def test_index_is_reused_and_rebuilt_when_sources_change(shift_root: Path) -> None:
    index = shift_root / ".xylax" / "index" / "v1" / DIRECTORY
    _load(shift_root, annotations=("semseg",))
    det_2d, img = index / "det_2d.json.arrow", index / "img.zip.arrow"
    first = (_part_state(det_2d), _part_state(img))
    _load(shift_root, annotations=("semseg",))
    assert (_part_state(det_2d), _part_state(img)) == first

    labels = shift_root / DIRECTORY / "det_2d.json"
    stat = labels.stat()
    os.utime(labels, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    _load(shift_root, annotations=("semseg",))
    assert _part_state(det_2d) != first[0]
    # Same label content, so frame-aligned archive parts stay valid.
    assert _part_state(img) == first[1]

    data = _scalabel("det_2d")
    data["frames"][0]["attributes"]["weather_coarse"] = "rainy"
    labels.write_text(json.dumps(data))
    source = _load(shift_root, annotations=("semseg",))
    assert _part_state(img) != first[1]
    assert source.get_record_metadata(0)["weather_coarse"] == "rainy"


@pytest.mark.parametrize("chunk_bytes", [1, 7, 4096])
def test_label_streaming_is_independent_of_chunk_size(
    shift_root: Path, monkeypatch: pytest.MonkeyPatch, chunk_bytes: int
) -> None:
    reference = _load(shift_root, annotations=("det_3d", "det_insseg_2d"))
    expected = [reference[row]["instances"] for row in range(len(reference))]
    monkeypatch.setattr(shift, "_JSON_CHUNK_BYTES", chunk_bytes)
    source = _load(
        shift_root,
        annotations=("det_3d", "det_insseg_2d"),
        index_dir=shift_root.parent / f"index-{chunk_bytes}",
    )
    for row, instances in enumerate(expected):
        for key, value in instances.items():
            np.testing.assert_array_equal(source[row]["instances"][key], value)
    # JSON fingerprints are the files' SHA-256, as published by the Hub (LFS oid).
    for name in ("det_2d.json", "det_3d.json", "det_insseg_2d.json"):
        digest = hashlib.sha256(
            (shift_root / DIRECTORY / name).read_bytes()
        ).hexdigest()
        assert source._part_metadata[name]["fingerprint"] == digest
    assert source._part_metadata["det_3d.json"]["frames"] == 6
    assert source._part_metadata["det_3d.json"]["labels"] == 7


def test_truncated_label_json_raises(
    shift_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = shift_root / DIRECTORY / "det_2d.json"
    path.write_bytes(path.read_bytes()[:-40])
    monkeypatch.setattr(shift, "_JSON_CHUNK_BYTES", 64)
    with pytest.raises(ValueError, match=r"det_2d\.json: invalid JSON"):
        _load(shift_root, annotations=())


def test_malformed_label_json_is_not_reported_as_an_oversized_value(
    shift_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = shift_root / DIRECTORY / "det_2d.json"
    text = path.read_text()
    path.write_text(text.replace('"name": "', '"name": tru e "', 1))
    # Frames shorter than the cap but a file far longer than it, as for train labels.
    monkeypatch.setattr(shift, "_JSON_CHUNK_BYTES", 7)
    monkeypatch.setattr(shift, "_MAX_JSON_VALUE_CHARS", 64)
    with pytest.raises(
        ValueError, match=r"det_2d\.json: invalid JSON \(Expecting value\)"
    ):
        _load(shift_root, annotations=())


def test_index_dir_relocates_parts(shift_root: Path, tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    _load(shift_root, annotations=(), index_dir=index_dir)
    assert (index_dir / DIRECTORY / "det_2d.json.arrow").is_file()
    assert (index_dir / DIRECTORY / "img.zip.arrow").is_file()
    assert not (shift_root / ".xylax").exists()


def test_failed_index_write_leaves_no_temporary_files(
    shift_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FullDisk(io.FileIO):
        full = False

        def write(self, data) -> int:
            if self.full:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            return super().write(data)

    write = shift._Spill.write

    def fill_disk_after_first_batch(spill, batch) -> None:
        write(spill, batch)
        spill._sink.full = True

    monkeypatch.setattr("pyarrow.OSFile", FullDisk)
    monkeypatch.setattr(shift._Spill, "write", fill_disk_after_first_batch)
    monkeypatch.setattr(shift, "_PART_BATCH_ROWS", 1)
    index_dir = tmp_path / "index"
    with pytest.raises(OSError, match="No space left") as excinfo:
        _load(shift_root, annotations=(), index_dir=index_dir)
    # The disk error itself surfaces, not a second failure raised during cleanup.
    assert excinfo.value.__context__ is None
    assert not list(index_dir.rglob("*.tmp"))
    assert not list(index_dir.rglob("*.arrow"))


def _rewrite_archive(
    path: Path,
    name: str,
    write_member: Callable[[zipfile.ZipFile, zipfile.ZipInfo, bytes], None],
) -> None:
    """Copy every member of ``path`` unchanged except ``name``, which ``write_member``
    writes (or drops)."""
    with zipfile.ZipFile(path) as archive:
        members = [(info, archive.read(info)) for info in archive.infolist()]
    with zipfile.ZipFile(path, "w") as archive:
        for info, data in members:
            if info.filename == name:
                write_member(archive, info, data)
            else:
                archive.writestr(info, data)


def _deflate(archive: zipfile.ZipFile, info: zipfile.ZipInfo, data: bytes) -> None:
    archive.writestr(info.filename, data, compress_type=zipfile.ZIP_DEFLATED)


def _flag_encrypted(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, data: bytes
) -> None:
    archive.writestr(info, data)
    # zipfile cannot encrypt; flag the central directory entry as encrypted.
    info.flag_bits |= 0x1


def _drop(archive: zipfile.ZipFile, info: zipfile.ZipInfo, data: bytes) -> None:
    pass


def _truncate(path: Path) -> None:
    os.truncate(path, path.stat().st_size // 2)


_MISSING_FLOW = f"{VIDEOS[1]}/00000010_flow_{VIEW}.npz"


@pytest.mark.parametrize(
    ("group", "corrupt", "annotations", "error"),
    [
        pytest.param(
            "semseg",
            lambda path: _rewrite_archive(
                path, f"{VIDEOS[0]}/00000010_semseg_{VIEW}.png", _deflate
            ),
            ("semseg",),
            r"semseg\.zip member .*00000010.* is compressed",
            id="deflated",
        ),
        pytest.param(
            "semseg",
            _truncate,
            ("semseg",),
            r"semseg\.zip is not a complete ZIP file",
            id="truncated",
        ),
        pytest.param(
            "img",
            lambda path: _rewrite_archive(
                path, f"{VIDEOS[1]}/00000020_img_{VIEW}.jpg", _flag_encrypted
            ),
            (),
            r"img\.zip member .* is encrypted",
            id="encrypted",
        ),
        pytest.param(
            "flow",
            lambda path: _rewrite_archive(path, _MISSING_FLOW, _drop),
            ("flow",),
            rf"flow\.zip has no member '{_MISSING_FLOW}'",
            id="labeled-frame-missing",
        ),
    ],
)
def test_unreadable_archives_raise_naming_the_archive(
    shift_root: Path,
    group: str,
    corrupt: Callable[[Path], None],
    annotations: tuple[str, ...],
    error: str,
) -> None:
    corrupt(shift_root / DIRECTORY / f"{group}.zip")
    with pytest.raises(ValueError, match=error):
        _load(shift_root, annotations=annotations)


def test_crc_mismatch_names_archive_member_and_offset(shift_root: Path) -> None:
    source = _load(shift_root, annotations=())
    path = shift_root / DIRECTORY / "img.zip"
    name = f"{VIDEOS[1]}/00000020_img_{VIEW}.jpg"
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(name)
    stat = path.stat()
    with path.open("r+b") as handle:
        handle.seek(info.header_offset + 26)
        name_size, extra_size = np.frombuffer(handle.read(4), dtype="<u2")
        position = info.header_offset + 30 + int(name_size) + int(extra_size) + 5
        handle.seek(position)
        byte = handle.read(1)
        handle.seek(position)
        handle.write(bytes([byte[0] ^ 0xFF]))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(
        ValueError,
        match=rf"img\.zip member '{name}' at offset {info.header_offset}: CRC-32 mismatch",
    ):
        source[_row(1, 20)]
    assert source[_row(1, 10)]["image"] == _image(1, 10)


def test_pickle_round_trip_drops_handles(shift_root: Path) -> None:
    source = _load(shift_root)
    expected = source[4]
    assert source._reader._descriptors.fds
    blob = pickle.dumps(source)
    # Frame attributes live only in the memory-mapped index parts.
    assert b"foggy" not in blob
    clone = pickle.loads(blob)
    assert not clone._reader._descriptors.fds
    record = clone[4]
    assert record["image"] == expected["image"]
    for key in ("mask", "depth", "flow"):
        np.testing.assert_array_equal(record[key], expected[key])
    for key, value in expected["instances"].items():
        np.testing.assert_array_equal(record["instances"][key], value)
    assert record["metadata"] == expected["metadata"]
    assert clone.provenance() == source.provenance()


def test_pickle_size_does_not_grow_with_index_batches(
    shift_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = len(pickle.dumps(_load(shift_root, index_dir=tmp_path / "index-a")))
    # One frame per index batch: a pickle that repeated whole-length metadata buffers
    # per batch would grow about sixfold in those columns.
    monkeypatch.setattr(shift, "_PART_BATCH_ROWS", 1)
    source = _load(shift_root, index_dir=tmp_path / "index-b")
    assert len(pickle.dumps(source)) < 1.1 * reference


def test_release_handles_closes_descriptors_and_reads_reopen(shift_root: Path) -> None:
    source = _load(shift_root)
    source[0]
    descriptors = list(source._reader._descriptors.fds.values())
    assert len(descriptors) == 4
    source.release_handles()
    assert not source._reader._descriptors.fds
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert source[0]["image"] == _image(0, 0)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
# pyarrow's (and, once imported, JAX's) threads are alive; the child only reads files
# and exits.
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
@pytest.mark.filterwarnings("ignore:os.fork\\(\\) was called:RuntimeWarning")
def test_forked_child_reopens_its_own_descriptors(shift_root: Path) -> None:
    source = _load(shift_root)
    parent_image = source[1]["image"]
    inherited = source._reader._descriptors
    parent_fds = dict(inherited.fds)

    def closed(fd: int) -> bool:
        try:
            os.fstat(fd)
        except OSError:
            return True
        return False

    read_end, write_end = os.pipe()
    # The child inherits the lock as held, as if a parent thread were mid-read.
    inherited.lock.acquire()
    pid = os.fork()
    if pid == 0:
        try:
            record = source[5]
            descriptors = source._reader._descriptors
            child_fds = list(descriptors.fds.values())
            source.release_handles()
            result = {
                # Closing pops every inherited entry, so an empty map means closed.
                "inherited_closed": descriptors is not inherited and not inherited.fds,
                "own_descriptors": descriptors.pid == os.getpid()
                and len(child_fds) == 4,
                "released": not descriptors.fds and all(closed(fd) for fd in child_fds),
                "image_ok": record["image"] == _image(1, 20),
                "depth": record["depth"].tolist(),
            }
            os.write(write_end, json.dumps(result).encode())
        finally:
            os._exit(0)
    inherited.lock.release()
    os.close(write_end)
    ready: list[int] = []
    try:
        ready, _, _ = select.select([read_end], [], [], 60)
        assert ready, "forked child blocked on an inherited lock"
        with os.fdopen(read_end, "rb") as reader:
            result = json.loads(reader.read())
    finally:
        if not ready:
            os.close(read_end)
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    assert result["inherited_closed"] and result["own_descriptors"]
    assert result["released"] and result["image_ok"]
    np.testing.assert_allclose(result["depth"], _depth_meters(1, 20), atol=1e-4)
    assert source._reader._descriptors is inherited
    assert inherited.fds == parent_fds
    assert not any(closed(fd) for fd in parent_fds.values())
    assert source[1]["image"] == parent_image


def test_digest_is_stable_across_roots_and_tracks_selection(
    shift_root: Path, tmp_path: Path
) -> None:
    other = tmp_path / "elsewhere" / "shift"
    shutil.copytree(
        shift_root / "discrete", other / "discrete", copy_function=shutil.copy
    )
    first = _load(shift_root).provenance()
    second = _load(other).provenance()
    assert first.mode == "verified"
    assert first == second
    assert _load(shift_root, annotations=("semseg",)).source_digest() != first.digest


def test_decode_coco_rle_counts_matches_hand_encoded_strings() -> None:
    np.testing.assert_array_equal(shift.decode_coco_rle_counts("325"), [3, 2, 5])
    # 100 spans two 5-bit groups; later counts are deltas to the count two back.
    np.testing.assert_array_equal(shift.decode_coco_rle_counts("0T3"), [0, 100])
    np.testing.assert_array_equal(
        shift.decode_coco_rle_counts("05:MI"), [0, 5, 10, 2, 3]
    )
    rng = np.random.default_rng(0)
    for _ in range(20):
        mask = rng.random((HEIGHT, WIDTH)) < rng.random()
        runs = shift.decode_coco_rle_counts(_rle_counts(mask))
        flat = np.repeat(np.arange(runs.size) % 2 == 1, runs)
        np.testing.assert_array_equal(flat.reshape(WIDTH, HEIGHT).T, mask)
    with pytest.raises(ValueError, match="end inside a value"):
        shift.decode_coco_rle_counts("T")


_AREA = HEIGHT * WIDTH
_RLE_COUNTS = ("frames", 0, "labels", 1, "rle", "counts")


@pytest.mark.parametrize(
    ("kind", "path", "value", "annotations", "on_read", "error"),
    [
        pytest.param(
            "det_3d",
            ("frames", 3, "labels", 0, "id"),
            "999",
            ("det_3d",),
            False,
            r"det_3d\.json frame bbbb-0002/00000000 label ids",
            id="label-ids-disagree-with-det-2d",
        ),
        pytest.param(
            "det_2d",
            ("frames", 1, "labels", 0, "category"),
            "tram",
            (),
            False,
            r"aaaa-0001/00000010 has label category 'tram'.*'bicycle'",
            id="unknown-category",
        ),
        pytest.param(
            "det_insseg_2d",
            ("config", "imageSize"),
            {"width": 100_000, "height": 100_000},
            ("det_insseg_2d",),
            False,
            r"config imageSize .*exceed",
            id="mask-size-over-image-limits",
        ),
        pytest.param(
            "det_insseg_2d",
            _RLE_COUNTS,
            _rle_counts(_box_mask((4, 5, 12, 6))),
            ("det_insseg_2d",),
            True,
            "overlap",
            id="rle-overlap",
        ),
        pytest.param(
            "det_insseg_2d",
            _RLE_COUNTS,
            _encode_runs([_AREA - 3]),
            ("det_insseg_2d",),
            True,
            "cover 237 pixels",
            id="rle-short",
        ),
        pytest.param(
            "det_insseg_2d",
            _RLE_COUNTS,
            _encode_runs([5, -2, _AREA - 3]),
            ("det_insseg_2d",),
            True,
            "RLE run outside",
            id="rle-negative",
        ),
        # Runs totalling 2**64 + area wrap a 64-bit sum around to exactly the area.
        pytest.param(
            "det_insseg_2d",
            _RLE_COUNTS,
            _encode_runs(
                [run for _ in range(63) for run in (2**58, 0)] + [2**58 - 5, _AREA + 5]
            ),
            ("det_insseg_2d",),
            True,
            "RLE run outside",
            id="rle-wrapping",
        ),
    ],
)
def test_malformed_labels_raise(
    shift_root: Path,
    kind: str,
    path: tuple[str | int, ...],
    value: Any,
    annotations: tuple[str, ...],
    on_read: bool,
    error: str,
) -> None:
    data = _scalabel(kind)
    *parents, key = path
    functools.reduce(operator.getitem, parents, data)[key] = value
    (shift_root / DIRECTORY / f"{kind}.json").write_text(json.dumps(data))
    if on_read:
        source = _load(shift_root, annotations=annotations)
        with pytest.raises(ValueError, match=error):
            source[0]
    else:
        with pytest.raises(ValueError, match=error):
            _load(shift_root, annotations=annotations)


def test_missing_files_error_lists_files_sizes_and_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from huggingface_hub import RepoFile

    root = tmp_path / "empty"
    expected = [
        f"{DIRECTORY}/{name}" for name in ("det_2d.json", "img.zip", "depth.zip")
    ]

    class SizedApi:
        def get_paths_info(self, repo_id, paths, **kwargs):
            assert repo_id == shift.SHIFT_REPO_ID
            return [RepoFile(path=path, size=3 * 1024**2, oid="0") for path in paths]

    monkeypatch.setattr("huggingface_hub.HfApi", SizedApi)
    with pytest.raises(FileNotFoundError) as excinfo:
        _load(root, annotations=("depth",))
    message = str(excinfo.value)
    for rel in expected:
        assert f"  {rel} (3.0 MiB)" in message
    with pytest.raises(FileNotFoundError) as excinfo:
        _load(root, annotations=("depth",), images=False)
    assert "img.zip" not in str(excinfo.value)
    assert (
        f"hf download RhizomeResearch/SHIFT --repo-type dataset --local-dir {root} "
        + " ".join(expected)
    ) in message
    assert "download=True" in message

    class OfflineApi:
        def get_paths_info(self, *args, **kwargs):
            raise ConnectionError("offline")

    monkeypatch.setattr("huggingface_hub.HfApi", OfflineApi)
    with pytest.raises(FileNotFoundError) as excinfo:
        _load(root, annotations=("depth",))
    assert f"  {expected[0]}\n" in str(excinfo.value)
    assert "MiB" not in str(excinfo.value)


def _fake_hub(
    monkeypatch: pytest.MonkeyPatch, remote: Path, *, corrupt: bool = False
) -> list[str]:
    from huggingface_hub import RepoFile

    downloaded: list[str] = []

    class Api:
        def get_paths_info(self, repo_id, paths, *, repo_type, revision):
            assert (repo_id, repo_type, revision) == (
                shift.SHIFT_REPO_ID,
                "dataset",
                "v1",
            )
            infos = []
            for path in paths:
                data = (remote / path).read_bytes()
                sha256 = hashlib.sha256(data).hexdigest()
                infos.append(
                    RepoFile(
                        path=path,
                        size=len(data),
                        oid="0",
                        lfs={
                            "size": len(data),
                            "oid": "0" * 64 if corrupt else sha256,
                            "pointerSize": 130,
                        },
                    )
                )
            return infos

    def hf_hub_download(repo_id, filename, *, repo_type, revision, local_dir):
        assert (repo_id, repo_type, revision) == (shift.SHIFT_REPO_ID, "dataset", "v1")
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(remote / filename, target)
        downloaded.append(filename)
        return os.fspath(target)

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", hf_hub_download)
    return downloaded


def test_download_fetches_only_selected_files_and_verifies_them(
    shift_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloaded = _fake_hub(monkeypatch, shift_root)
    local = tmp_path / "local"
    source = _load(local, annotations=("semseg",), download=True, revision="v1")
    assert sorted(downloaded) == sorted(
        f"{DIRECTORY}/{name}" for name in ("det_2d.json", "img.zip", "semseg.zip")
    )
    assert not (local / DIRECTORY / "depth.zip").exists()
    np.testing.assert_array_equal(source[0]["mask"], _class_map(0, 0))
    # Verified bytes decode identically however they arrived, so a cache built on the
    # downloading run must stay compatible with later runs over the same files.
    assert collect_source_backend_versions(source) == collect_source_backend_versions(
        _load(local, annotations=("semseg",))
    )
    downloaded.clear()
    _load(
        tmp_path / "labels",
        annotations=("semseg",),
        images=False,
        download=True,
        revision="v1",
    )
    assert sorted(downloaded) == sorted(
        f"{DIRECTORY}/{name}" for name in ("det_2d.json", "semseg.zip")
    )


def test_download_deletes_files_failing_sha256(
    shift_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_hub(monkeypatch, shift_root, corrupt=True)
    local = tmp_path / "local"
    with pytest.raises(ValueError, match="SHA-256 .* the file was deleted"):
        _load(local, annotations=(), download=True, revision="v1")
    assert not (local / DIRECTORY / "det_2d.json").exists()


def test_interrupted_verification_leaves_no_file_in_place(
    shift_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloaded = _fake_hub(monkeypatch, shift_root)
    local = tmp_path / "local"
    verify = _storage.file_sha256

    class Interrupted(Exception):
        pass

    def interrupt(path: Path) -> str:
        monkeypatch.setattr(_storage, "file_sha256", verify)
        raise Interrupted

    monkeypatch.setattr(_storage, "file_sha256", interrupt)
    with pytest.raises(Interrupted):
        _load(local, annotations=(), download=True, revision="v1")
    assert not (local / DIRECTORY / "det_2d.json").exists()
    assert not (local / DIRECTORY / "img.zip").exists()
    source = _load(local, annotations=(), download=True, revision="v1")
    assert downloaded.count(f"{DIRECTORY}/det_2d.json") == 2
    assert source[0]["image"] == _image(0, 0)


def test_download_without_huggingface_hub_names_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ImportError, match=r"'hf' extra"):
        _load(tmp_path, annotations=(), download=True)


def test_uri_options_reach_the_split_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []

    def fake(view, splits, **kwargs):
        calls.append((view, list(splits), kwargs))
        return []

    monkeypatch.setattr(shift, "load_shift_splits", fake)
    shift.load_shift_uri(
        "shift:left_45?annotations=semseg,det_3d&download=true&revision=v1",
        ["train", "val"],
        data_dir="/data",
    )
    shift.load_shift_uri("shift:front", ["val"])
    shift.load_shift_uri("shift:front?download=1", ["val"])
    assert calls[2][2]["download"] is True
    assert calls[:2] == [
        (
            "left_45",
            ["train", "val"],
            {
                "annotations": ("semseg", "det_3d"),
                "data_dir": "/data",
                "download": True,
                "revision": "v1",
            },
        ),
        (
            "front",
            ["val"],
            {
                "annotations": (),
                "data_dir": None,
                "download": False,
                "revision": "main",
            },
        ),
    ]


@pytest.mark.parametrize(
    ("uri", "error"),
    [
        ("shift:", "name a camera view"),
        ("shift:top", "SHIFT view must be one of .*; got 'top'"),
        ("shift:front?crop=1", "Unsupported shift: option 'crop'"),
        ("shift:front?download=maybe", "download must be a boolean value"),
        ("shift:front?download=true&download=false", "Duplicate shift: option"),
        ("shift:front?annotations=semseg,,depth", "list of non-empty names"),
        ("shift:front?annotations=normals", "SHIFT annotation must be one of"),
        (
            "shift:front?annotations=depth,depth",
            "Duplicate entries in URI option 'annotations'",
        ),
    ],
)
def test_uri_parsing_errors(uri: str, error: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=error):
        shift.load_shift_uri(uri, ["val"], data_dir=tmp_path)


def test_rejects_unknown_splits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SHIFT split must be one of .*; got 'test'"):
        shift.load_shift_splits(VIEW, ["test"], root=tmp_path)
