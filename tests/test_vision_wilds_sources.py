"""Worker-isolated host WILDS vision RecordSource, metadata, presets, and Grain worker tests."""

from __future__ import annotations

import os
from pathlib import Path
import pickle
import re
import sys
import types

import numpy as np
from PIL import Image
import pytest

from test_vision_host_auto_augment import (
    NoopHostDeviceTransform as _WILDSNoopDeviceTransform,
    WorkerIsolationAuditTransform as _WILDSWorkerIsolationAuditTransform,
)
import xylax
from xylax.core.engine import build_host_iterator
from xylax.core.protocols import ArraySpec, BatchSchema, RecordSource
from xylax.core.registry import DATASET_REGISTRY
from xylax.core.specs import HostStage, LoaderOptions, PipelinePlan, TopologySpec
import xylax.vision  # noqa: F401
from xylax.vision.host import decode as _host_decode
from xylax.vision.host.sources.wilds import (
    WILDSVisionRecordSource,
    load_wilds_uri,
    load_wilds_vision_splits,
)
from xylax.vision.specs import VisionClassificationSpec


class FakeWILDSSubset:
    metadata_fields = ("year", "region", "y", "from_source_domain")

    def __init__(self, split: str, *, unlabeled: bool = False) -> None:
        self.split = split
        self.unlabeled = unlabeled
        self.indices = np.array([10, 12, 14], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self):
        for idx in range(len(self)):
            yield self[idx]

    def __getitem__(self, idx: int):
        image = np.full((8, 8, 3), idx + 1, dtype=np.uint8)
        metadata = np.array([2016 + idx, 2, idx % 2, 1], dtype=np.int64)
        if self.unlabeled:
            return image, metadata
        return image, np.int64(idx % 2), metadata


class FakeWILDSDataset:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.version = kwargs.get("version", "1.0")
        self.split_scheme = kwargs.get("split_scheme", "official")

    def get_subset(self, split: str, transform=None):
        assert transform is None
        return FakeWILDSSubset(split, unlabeled=split.endswith("_unlabeled"))


class FakeFMoWSourceSubset(FakeWILDSSubset):
    def __init__(self, dataset: FakeFMoWSourceDataset, split: str) -> None:
        self.dataset = dataset
        self.split = split
        self.unlabeled = False
        self.indices = np.asarray(dataset.split_indices[split], dtype=np.int64)

    def __getitem__(self, idx: int):
        wilds_index = int(self.indices[idx])
        image = np.full((8, 8, 3), wilds_index + 1, dtype=np.uint8)
        metadata = np.array(
            [2010 + wilds_index, 2, wilds_index % 2, 1],
            dtype=np.int64,
        )
        return image, np.int64(wilds_index % 2), metadata


class FakeFMoWSourceDataset(FakeWILDSDataset):
    def __init__(self, **kwargs) -> None:
        import pandas as pd

        super().__init__(**kwargs)
        self.metadata = pd.DataFrame(
            {
                "img_path": [
                    "seq/airport/airport_seq/airport_seq_0_rgb.jpg",
                    (
                        "train/ground_transportation_station/"
                        "ground_transportation_station_000000000000123/"
                        "ground_transportation_station_000000000000123_0_rgb.jpg"
                    ),
                    "val/airport/airport_0007/airport_0007_4_rgb.jpg",
                    "unused/oil_or_gas_facility/unused/unused_0_rgb.jpg",
                    (
                        "train/airport/airport_000000000000000000001/"
                        "airport_000000000000000000001_2_rgb.jpg"
                    ),
                    (
                        "test/oil_or_gas_facility/oil_or_gas_facility_42/"
                        "oil_or_gas_facility_42_8_rgb.jpg"
                    ),
                ],
                "timestamp": [
                    "2001-01-01T00:00:00Z",
                    "2011-02-07T02:48:56+05:30",
                    "2013-04-05T06:07:08.123456-04:00",
                    "2004-01-01T00:00:00Z",
                    "2010-01-02T03:04:05Z",
                    "2012-03-04T05:06:07.890Z",
                ],
                "category": [
                    "airport",
                    "ground_transportation_station",
                    "airport",
                    "oil_or_gas_facility",
                    "airport",
                    "oil_or_gas_facility",
                ],
            }
        )
        self.full_idxs = np.array([4, 1, 5, 2], dtype=np.int64)
        self.public_size = len(self.full_idxs)
        self.split_indices = {
            "train": [2, 0, 3, 1],
            "val": [1, 3, 0],
            "id_val": [3, 2],
            "id_test": [0, 1],
        }

    def __len__(self) -> int:
        return self.public_size

    def get_subset(self, split: str, transform=None):
        assert transform is None
        return FakeFMoWSourceSubset(self, split)


class _FakeDiskWILDSDataset(FakeWILDSDataset):
    """WILDS-like dataset backed by real on-disk PNGs + y_array + metadata_array."""

    def __init__(self, root_dir: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        self._data_dir = root_dir
        self._input_array = np.array(
            [f"patches/img_{i}.png" for i in range(6)], dtype=object
        )
        (root_dir / "patches").mkdir(parents=True, exist_ok=True)
        for i in range(6):
            arr = np.full((8, 8, 3), 20 + i * 10, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(root_dir / "patches" / f"img_{i}.png")
        self.y_array = np.array([i % 2 for i in range(6)], dtype=np.int64)
        self.metadata_array = np.array(
            [[2016 + i, 2, i % 2, 1] for i in range(6)], dtype=np.int64
        )

    def get_subset(self, split: str, transform=None):
        assert transform is None
        subset = FakeWILDSSubset(split, unlabeled=split.endswith("_unlabeled"))
        subset.indices = np.array([1, 3, 4], dtype=np.int64)
        return subset


def _install_fake_wilds(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def get_dataset(**kwargs):
        calls.append(kwargs)
        return FakeWILDSDataset(**kwargs)

    monkeypatch.setitem(
        sys.modules,
        "wilds",
        types.SimpleNamespace(get_dataset=get_dataset),
    )
    return calls


def _install_fake_fmow_source(
    monkeypatch: pytest.MonkeyPatch, dataset: FakeFMoWSourceDataset | None = None
) -> tuple[FakeFMoWSourceDataset, list[dict]]:
    calls: list[dict] = []
    dataset = dataset or FakeFMoWSourceDataset()

    def get_dataset(**kwargs):
        calls.append(kwargs)
        dataset.kwargs = kwargs
        dataset.version = kwargs.get("version", "1.0")
        dataset.split_scheme = kwargs.get("split_scheme", "official")
        return dataset

    monkeypatch.setitem(
        sys.modules,
        "wilds",
        types.SimpleNamespace(get_dataset=get_dataset),
    )
    return dataset, calls


def test_wilds_source_parses_options_and_preserves_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_wilds(monkeypatch)

    (src,) = load_wilds_uri(
        "wilds:fmow?split_scheme=time_after_2016&download=true&version=1.1",
        ["train"],
        data_dir="/tmp/wilds-data",
    )
    sample = src[0]

    assert calls == [
        {
            "dataset": "fmow",
            "download": True,
            "split_scheme": "time_after_2016",
            "root_dir": "/tmp/wilds-data/wilds",
            "version": "1.1",
        }
    ]
    assert sample["image"].shape == (8, 8, 3)
    assert sample["label"] == np.int64(0)
    assert sample["metadata"]["dataset"] == "fmow"
    assert sample["metadata"]["split"] == "train"
    assert sample["metadata"]["wilds_index"] == np.int64(10)
    assert sample["metadata"]["wilds"]["year"] == np.int64(2016)
    assert sample["metadata"]["wilds"]["from_source_domain"] == np.int64(1)
    assert "wilds_source" not in sample["metadata"]


def test_typed_wilds_loader_matches_the_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_wilds(monkeypatch)
    options = {"split_scheme": "time_after_2016", "download": True, "version": "1.1"}

    (typed,) = load_wilds_vision_splits(
        "fmow", ["train"], data_dir="/tmp/wilds-data", **options
    )
    (from_uri,) = load_wilds_uri(
        "wilds:fmow?split_scheme=time_after_2016&download=true&version=1.1",
        ["train"],
        data_dir="/tmp/wilds-data",
    )

    assert calls[0] == calls[1]
    assert typed.source_digest() == from_uri.source_digest()
    assert typed.get_record_metadata(0) == from_uri.get_record_metadata(0)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"source_metadata": "location_id"}, TypeError, "not a string"),
        (
            {"source_metadata": ("location_id", "location_id")},
            ValueError,
            "repeats a field",
        ),
        ({"download": "true"}, TypeError, "download must be a bool"),
        ({"unlabeled": 1}, TypeError, "unlabeled must be a bool"),
        ({"version": ""}, ValueError, "version"),
        ({"split_scheme": ""}, ValueError, "split_scheme"),
    ],
)
def test_typed_wilds_loader_validates_its_arguments(
    kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        load_wilds_vision_splits("fmow", ["train"], **kwargs)  # type: ignore[arg-type]


def test_wilds_uri_rejects_an_empty_option() -> None:
    with pytest.raises(ValueError, match="option 'version' requires a non-empty value"):
        load_wilds_uri("wilds:fmow?version=", ["train"])


def test_v2_wilds_source_parses_options_and_fmow_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_fmow_source(monkeypatch)
    selector = (
        "wilds:fmow?split_scheme=official&version=1.1&download=false"
        "&source_metadata=timestamp,location_id"
    )
    train_src, val_src = load_wilds_uri(selector, ["train", "val"])
    assert isinstance(train_src, WILDSVisionRecordSource)
    assert isinstance(train_src, RecordSource)
    assert len(train_src) == 4
    assert len(val_src) == 3

    expected = {
        0: ("airport_000000000000000000001", "2010-01-02T03:04:05Z"),
        1: (
            "ground_transportation_station_000000000000123",
            "2011-02-07T02:48:56+05:30",
        ),
        2: ("oil_or_gas_facility_42", "2012-03-04T05:06:07.890Z"),
        3: ("airport_0007", "2013-04-05T06:07:08.123456-04:00"),
    }
    for src in (train_src, val_src):
        for i in range(len(src)):
            sample = src[i]
            assert sample["image"].shape == (8, 8, 3)
            assert sample["image"].dtype == np.uint8
            w_idx = int(sample["metadata"]["wilds_index"])
            assert (
                sample["metadata"]["wilds_source"]["location_id"] == expected[w_idx][0]
            )
            assert sample["metadata"]["wilds_source"]["timestamp"] == expected[w_idx][1]
            assert src.get_record_metadata(i) == sample["metadata"]

    assert train_src.source_digest() != val_src.source_digest()


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("unknown", "Unsupported WILDS FMoW source metadata"),
        ("y", "Target-equivalent"),
        ("category", "Target-equivalent"),
    ],
)
def test_wilds_fmow_source_metadata_rejects_disallowed_fields(
    field: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_wilds_uri(f"wilds:fmow?source_metadata={field}", ["train"])


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("", "option 'source_metadata' requires a non-empty value"),
        ("location_id,", "'source_metadata' must be a comma-separated list"),
        (
            "location_id,location_id",
            "Duplicate entries in URI option 'source_metadata'",
        ),
    ],
)
def test_wilds_fmow_source_metadata_rejects_invalid_lists(
    value: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_wilds_uri(f"wilds:fmow?source_metadata={value}", ["train"])


def test_wilds_source_metadata_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="only for the 'fmow' dataset"):
        load_wilds_uri("wilds:camelyon17?source_metadata=location_id", ["train"])

    for mapping, message in (
        (np.array([4.0, 1.0, 5.0, 2.0]), "one-dimensional integer"),
        (np.array([4, 1, 5], dtype=np.int64), "length does not match"),
        (np.array([4, 1, 4, 2], dtype=np.int64), "unique raw metadata row"),
        (np.array([4, 1, 99, 2], dtype=np.int64), "outside the valid range"),
    ):
        dataset = FakeFMoWSourceDataset()
        dataset.full_idxs = mapping
        _install_fake_fmow_source(monkeypatch, dataset)
        with pytest.raises(ValueError, match=message):
            load_wilds_uri("wilds:fmow?source_metadata=location_id", ["train"])

    missing_idxs = FakeFMoWSourceDataset()
    del missing_idxs.full_idxs
    _install_fake_fmow_source(monkeypatch, missing_idxs)
    with pytest.raises(ValueError, match="dataset.full_idxs"):
        load_wilds_uri("wilds:fmow?source_metadata=location_id", ["train"])

    for field, column, value, message in (
        ("location_id", "img_path", "image.jpg", "sequence directory"),
        (
            "timestamp",
            "timestamp",
            "2010-01-02T03:04:05",
            "timezone offset is required",
        ),
    ):
        bad_ds = FakeFMoWSourceDataset()
        bad_ds.metadata.loc[4, column] = value
        _install_fake_fmow_source(monkeypatch, bad_ds)
        with pytest.raises(ValueError, match=message):
            load_wilds_uri(f"wilds:fmow?source_metadata={field}", ["train"])

    missing_col = FakeFMoWSourceDataset()
    missing_col.metadata = missing_col.metadata.drop(columns=["timestamp"])
    _install_fake_fmow_source(monkeypatch, missing_col)
    with pytest.raises(ValueError, match="missing column.*timestamp"):
        load_wilds_uri("wilds:fmow?source_metadata=timestamp", ["train"])


def test_wilds_fmow_source_handles_mixed_iso8601_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pandas as pd

    original_to_datetime = pd.to_datetime
    parsed_formats: list[str | None] = []

    def strict_to_datetime(arg, *args, **kwargs):
        if getattr(arg, "name", None) == "timestamp":
            parsed_formats.append(kwargs.get("format"))
            if kwargs.get("format") != "ISO8601":
                raise ValueError(
                    'time data "2011-02-07T02:48:56.643Z" does not match format'
                )
        return original_to_datetime(arg, *args, **kwargs)

    def get_dataset(**kwargs):
        timestamps = pd.Series(
            ["2011-01-01T00:00:00Z", "2011-02-07T02:48:56.643Z"],
            name="timestamp",
        )
        pd.to_datetime(timestamps)
        return FakeWILDSDataset(**kwargs)

    monkeypatch.setattr(pd, "to_datetime", strict_to_datetime)
    monkeypatch.setitem(
        sys.modules,
        "wilds",
        types.SimpleNamespace(get_dataset=get_dataset),
    )

    (src,) = load_wilds_uri("wilds:fmow?split_scheme=time_after_2016", ["train"])
    sample = src[0]

    assert parsed_formats == [None, "ISO8601"]
    assert sample["metadata"]["dataset"] == "fmow"


def test_wilds_unlabeled_and_modality_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_wilds(monkeypatch)
    (src,) = load_wilds_uri("wilds:camelyon17", ["test_unlabeled"])
    sample = src[0]

    assert calls[0]["unlabeled"] is True
    assert "label" not in sample
    assert sample["metadata"]["split"] == "test_unlabeled"

    bundle = xylax.load(
        src,
        VisionClassificationSpec.from_preset("wilds:camelyon17").replace(labeled=False),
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
    assert batch["image"].shape == (2, 3, 96, 96)
    assert "label" not in batch

    with pytest.raises(ValueError, match=r"separate load\(\) calls"):
        load_wilds_uri("wilds:camelyon17", ["train", "test_unlabeled"])
    with pytest.raises(ValueError, match="object detection"):
        load_wilds_uri("wilds:globalwheat", ["train"])


def test_wilds_registry_and_presets_contracts() -> None:
    for dataset in (
        "wilds:camelyon17",
        "wilds:fmow",
        "wilds:iwildcam",
        "wilds:rxrx1",
    ):
        info = DATASET_REGISTRY.get(dataset)
        assert info.modality == "vision"
        assert info.task_type == "classification"

    rxrx = VisionClassificationSpec.from_preset("wilds:rxrx1")
    assert rxrx.image_size == 256
    assert rxrx.normalization_mode == "sample_std"
    assert rxrx.crop_type == "random_rot90_hflip"

    base = VisionClassificationSpec.from_preset("wilds:fmow")
    strong = VisionClassificationSpec.from_preset("wilds:fmow_strong")
    assert base.crop_type == "none"
    assert base.mixup_alpha == 0.0 and base.cutmix_alpha == 0.0
    assert strong.crop_type == "resize_random_hflip"


def test_v2_wilds_path_backed_uses_decode_guards_pickles_and_loads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    disk_ds = _FakeDiskWILDSDataset(tmp_path / "camelyon")

    monkeypatch.setitem(
        sys.modules,
        "wilds",
        types.SimpleNamespace(get_dataset=lambda **kwargs: disk_ds),
    )

    (src,) = load_wilds_uri(
        "wilds:camelyon17?split_scheme=official",
        ["train"],
        data_dir=tmp_path / "cache",
    )
    assert src.is_path_backed is True
    assert len(src) == 3

    # Decode guards apply on __getitem__
    monkeypatch.setattr(_host_decode, "_MAX_IMAGE_PIXELS", 16)
    with pytest.raises(ValueError, match="decoded pixels"):
        _ = src[0]
    monkeypatch.setattr(_host_decode, "_MAX_IMAGE_PIXELS", 64_000_000)

    # Pickle round-trip has zero wilds/torch references
    restored = pickle.loads(pickle.dumps(src))
    np.testing.assert_array_equal(restored[0]["image"], src[0]["image"])

    # End-to-end xylax.load with wilds:camelyon17 preset
    bundle = xylax.load(
        src,
        VisionClassificationSpec.from_preset("wilds:camelyon17"),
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
        first_batch = next(it)
    assert bundle.cardinality == 2
    assert first_batch["image"].shape == (2, 3, 96, 96)
    np.testing.assert_array_equal(
        np.asarray(first_batch["metadata"]["wilds"]["year"]), [2017, 2019]
    )


def test_wilds_path_backed_split_rejects_missing_image_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    disk_ds = _FakeDiskWILDSDataset(tmp_path / "camelyon")
    (tmp_path / "camelyon" / "patches" / "img_3.png").unlink()
    monkeypatch.setitem(
        sys.modules,
        "wilds",
        types.SimpleNamespace(get_dataset=lambda **kwargs: disk_ds),
    )

    with pytest.raises(FileNotFoundError, match="WILDS index 3") as excinfo:
        load_wilds_uri("wilds:camelyon17", ["train"], data_dir=tmp_path / "cache")
    message = str(excinfo.value)
    assert "camelyon17" in message and "'train'" in message
    assert os.fspath(tmp_path / "camelyon" / "patches" / "img_3.png") in message


@pytest.mark.parametrize(
    ("attribute", "value", "pattern"),
    [
        ("metadata_array", None, "metadata_array"),
        ("metadata_array", np.arange(6, dtype=np.int64), "2-D"),
        ("y_array", None, "y_array"),
    ],
)
def test_wilds_path_backed_split_rejects_missing_label_or_metadata_arrays(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    attribute: str,
    value: np.ndarray | None,
    pattern: str,
) -> None:
    disk_ds = _FakeDiskWILDSDataset(tmp_path / "camelyon")
    setattr(disk_ds, attribute, value)
    monkeypatch.setitem(
        sys.modules,
        "wilds",
        types.SimpleNamespace(get_dataset=lambda **kwargs: disk_ds),
    )

    with pytest.raises(ValueError, match=pattern):
        load_wilds_uri("wilds:camelyon17", ["train"], data_dir=tmp_path / "cache")


def _write_solid_png(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((8, 8, 3), value, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def _fmow_disk_dataset(root: Path) -> _FakeDiskWILDSDataset:
    # Upstream FMoW: root == _data_dir, images/rgb_img_<raw row>.png, and
    # full_idxs maps public indices to raw rows (raw 1, 4, 6 sequestered).
    dataset = _FakeDiskWILDSDataset(root)
    dataset._input_array = None
    dataset.root = root
    dataset.full_idxs = np.array([0, 2, 3, 5, 7, 8], dtype=np.int64)
    for raw in range(9):
        _write_solid_png(root / "images" / f"rgb_img_{raw}.png", 10 * raw)
    return dataset


def _iwildcam_unlabeled_disk_dataset(root: Path) -> _FakeDiskWILDSDataset:
    # Upstream unlabeled iWildCam reads <_data_dir>/images/<filename>.
    dataset = _FakeDiskWILDSDataset(root)
    dataset.y_array = None
    dataset._input_array = np.array([f"cam_{i}.png" for i in range(6)], dtype=object)
    for i in range(6):
        _write_solid_png(root / "images" / f"cam_{i}.png", 100 + i)
    return dataset


@pytest.mark.parametrize(
    ("dataset_name", "split", "build", "expected_files", "expected_values"),
    [
        (
            "wilds:fmow",
            "train",
            _fmow_disk_dataset,
            ["rgb_img_2.png", "rgb_img_5.png", "rgb_img_7.png"],
            [20, 50, 70],
        ),
        (
            "wilds:iwildcam",
            "extra_unlabeled",
            _iwildcam_unlabeled_disk_dataset,
            ["cam_1.png", "cam_3.png", "cam_4.png"],
            [101, 103, 104],
        ),
    ],
)
def test_wilds_path_backed_split_resolves_upstream_image_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dataset_name: str,
    split: str,
    build,
    expected_files: list[str],
    expected_values: list[int],
) -> None:
    disk_ds = build(tmp_path / "data")
    monkeypatch.setitem(
        sys.modules,
        "wilds",
        types.SimpleNamespace(get_dataset=lambda **kwargs: disk_ds),
    )

    (src,) = load_wilds_uri(dataset_name, [split], data_dir=tmp_path / "cache")

    assert src.is_path_backed is True
    assert [
        src.get_record_metadata(i)["filename"] for i in range(len(src))
    ] == expected_files
    assert [int(src[i]["image"][0, 0, 0]) for i in range(len(src))] == expected_values


def _build_camelyon_limit_source(
    backing: str,
    tmp_path: Path,
    *,
    max_bytes: int | None = None,
    max_dim: int | None = None,
    max_pixels: int | None = None,
) -> WILDSVisionRecordSource:
    images = [
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.zeros((5, 6, 3), dtype=np.uint8),
    ]
    paths: list[str] | None = None
    if backing == "paths":
        paths = []
        for i, arr in enumerate(images):
            path = tmp_path / f"img_{i}.png"
            Image.fromarray(arr, mode="RGB").save(path)
            paths.append(str(path))
    return WILDSVisionRecordSource(
        dataset_name="camelyon17",
        split="train",
        split_scheme="official",
        version="1.0",
        wilds_indices=np.asarray([3, 7], dtype=np.int64),
        metadata_rows=[{"wilds_index": 3}, {"wilds_index": 7}],
        image_paths=paths,
        images=None if backing == "paths" else images,
        max_bytes=max_bytes,
        max_dim=max_dim,
        max_pixels=max_pixels,
    )


@pytest.mark.parametrize(
    ("limits", "pattern"),
    [
        ({"max_dim": 4}, r"wilds:camelyon17:train\[7\] dimensions 6x5 exceed"),
        ({"max_pixels": 29}, r"wilds:camelyon17:train\[7\] has 30 decoded pixels"),
    ],
)
def test_wilds_in_memory_source_enforces_configured_dimension_caps(
    limits: dict[str, int], pattern: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=pattern):
        _build_camelyon_limit_source("images", tmp_path, **limits)


@pytest.mark.parametrize("backing", ["paths", "images"])
@pytest.mark.parametrize(
    ("name", "value", "cap"),
    [
        (name, value, cap)
        for name, cap in (
            ("max_bytes", _host_decode.MAX_IMAGE_BYTES),
            ("max_dim", _host_decode.MAX_IMAGE_DIM),
            ("max_pixels", _host_decode.MAX_IMAGE_PIXELS),
        )
        for value in (0, cap + 1)
    ],
)
def test_wilds_source_rejects_out_of_range_limit_overrides_at_construction(
    backing: str, name: str, value: int, cap: int, tmp_path: Path
) -> None:
    with pytest.raises(
        ValueError, match=re.escape(f"{name} must be in [1, {cap}]; got {value}.")
    ):
        _build_camelyon_limit_source(backing, tmp_path, **{name: value})


@pytest.mark.parametrize("backing", ["paths", "images"])
@pytest.mark.parametrize(
    "limits",
    [
        {"max_bytes": None, "max_dim": None, "max_pixels": None},
        {"max_bytes": 1024**2, "max_dim": 6, "max_pixels": 30},
        {
            "max_bytes": _host_decode.MAX_IMAGE_BYTES,
            "max_dim": _host_decode.MAX_IMAGE_DIM,
            "max_pixels": _host_decode.MAX_IMAGE_PIXELS,
        },
    ],
)
def test_wilds_source_accepts_limit_overrides_within_caps(
    backing: str, limits: dict[str, int | None], tmp_path: Path
) -> None:
    src = _build_camelyon_limit_source(backing, tmp_path, **limits)
    assert src.is_path_backed is (backing == "paths")
    assert src[1]["image"].shape == (5, 6, 3)


def test_v2_wilds_in_memory_fmow_source_metadata_numeric_only_vs_full_in_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_fmow_source(monkeypatch)
    (src,) = load_wilds_uri(
        "wilds:fmow?source_metadata=location_id,timestamp",
        ["train"],
    )
    assert src.is_path_backed is False

    schema = BatchSchema(
        {
            "image": ArraySpec((None, 8, 8, 3), "uint8"),
            "label": ArraySpec((None,), "int64"),
            "worker_pid": ArraySpec((None,), "int64"),
        }
    )
    plan = PipelinePlan(
        host=HostStage(preprocess=(_WILDSWorkerIsolationAuditTransform(),)),
        device=_WILDSNoopDeviceTransform(),
        host_schema=schema,
        device_schema=schema,
    )

    # numeric_only omits string wilds_source while preserving wilds_index + wilds;
    # the filtering is the same with or without workers, and the in-process run has
    # wilds/pandas imported, so it skips the worker isolation audit.
    in_process_schema = BatchSchema(
        {
            "image": ArraySpec((None, 8, 8, 3), "uint8"),
            "label": ArraySpec((None,), "int64"),
        }
    )
    in_process_plan = PipelinePlan(
        host=HostStage(),
        device=_WILDSNoopDeviceTransform(),
        host_schema=in_process_schema,
        device_schema=in_process_schema,
    )
    with build_host_iterator(
        src,
        in_process_plan,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            num_workers=0,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
        epoch=0,
    ) as host_iter:
        batch = next(iter(host_iter))
        assert "wilds_source" not in batch["metadata"]
        assert "wilds_index" in batch["metadata"]

    # full metadata is joined on main thread without crossing worker IPC
    with build_host_iterator(
        src,
        plan,
        loader_options=LoaderOptions(
            global_batch_size=2, mode="eval", num_workers=1, metadata_mode="full"
        ),
        topology=TopologySpec(),
        epoch=0,
    ) as host_iter:
        batch = next(iter(host_iter))
        assert (
            batch["metadata"]["wilds_source"]["location_id"][0]
            == "oil_or_gas_facility_42"
        )
        assert (
            batch["metadata"]["wilds_source"]["timestamp"][0]
            == "2012-03-04T05:06:07.890Z"
        )
