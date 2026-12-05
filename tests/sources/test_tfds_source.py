"""Direct ``from_tfds(...)`` sources over prepared TFDS ArrayRecord splits.

Most tests inject a minimal fake ``tensorflow_datasets`` module and fake the thin
ArrayRecord read layer so they run without the optional backend. The
``optional_sources`` tests prepare real datasets (TensorFlow-free), and the
``tfds_audio`` tests prepare real Audio datasets, which needs TensorFlow.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import io
import os
from pathlib import Path
import pickle
import sys
import types
from typing import Any
import wave

import numpy as np
import pytest

from justdata.core.protocols import RecordSource, get_source_provenance
from justdata.core.sources import get_source_loader
from justdata.sources import ProjectedRecordSource, TFDSRecordSource, from_tfds
import justdata.sources.tfds as tfds_module


class _FeaturesDict:
    def __init__(self, features: dict[str, Any]) -> None:
        self._features = features

    def keys(self) -> Any:
        return self._features.keys()

    def __getitem__(self, key: str) -> Any:
        return self._features[key]


class _Sequence:
    def __init__(self, feature: Any) -> None:
        self.feature = feature


class _Image:
    shape = (None, None, 3)


class _Audio:
    def __init__(
        self, *, lazy_decode: bool = False, sample_rate: int | None = None
    ) -> None:
        self.lazy_decode = lazy_decode
        self.sample_rate = sample_rate
        self.shape = (None,)

    def to_json_content(self) -> Any:
        return types.SimpleNamespace(lazy_decode=self.lazy_decode)


class _ClassLabel:
    shape = ()

    def __init__(self, names: list[str]) -> None:
        self.names = names


class _Text:
    shape = ()


class _Tensor:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


class _SkipDecoding:
    def __eq__(self, other: object) -> bool:
        return isinstance(other, _SkipDecoding)

    def __hash__(self) -> int:
        return 0


class _SplitInfo:
    def __init__(self, num_examples: int) -> None:
        self.num_examples = num_examples


class _Splits:
    def __init__(self, sizes: dict[str, int]) -> None:
        self._sizes = sizes

    def __getitem__(self, split: str) -> _SplitInfo:
        if split not in self._sizes:
            raise KeyError(split)
        return _SplitInfo(self._sizes[split])

    def keys(self) -> Any:
        return self._sizes.keys()


class _Info:
    def __init__(self, features: Any, splits: dict[str, int], version: str) -> None:
        self.features = features
        self.splits = _Splits(splits)
        self.version = version


class _Config:
    def __init__(self, name: str) -> None:
        self.name = name


class _ExampleReader:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records

    def __getitem__(self, index: int) -> dict[str, Any]:
        return dict(self._records[index])


class _Builder:
    def __init__(
        self,
        registry: _FakeTFDS,
        *,
        name: str,
        data_dir: str,
        features: Any,
        splits: dict[str, list[dict[str, Any]]],
        version: str = "1.0.0",
        config: str | None = None,
    ) -> None:
        self._registry = registry
        self.name = name
        self.data_dir = data_dir
        self._splits = splits
        sizes = {key: len(value) for key, value in splits.items()}
        sizes.update({f"{key}[:1]": min(1, n) for key, n in list(sizes.items())})
        self.info = _Info(features, sizes, version)
        self.builder_config = None if config is None else _Config(config)

    def open_split(self, split: str, decoders: Any) -> _ExampleReader:
        self._registry.opened.append((self.data_dir, split, decoders))
        base, _, sliced = split.partition("[")
        records = self._splits[base]
        return _ExampleReader(records[:1] if sliced else records)


class _FakeTFDS:
    """Registry backing the injected ``tensorflow_datasets`` modules."""

    def __init__(self) -> None:
        self.builders: dict[str, _Builder] = {}
        self.opened: list[tuple[str, str, Any]] = []
        self.from_directory_calls: list[str] = []
        self.from_files_calls: list[tuple[str, dict[str, Any]]] = []

    def add(self, **kwargs: Any) -> _Builder:
        builder = _Builder(self, **kwargs)
        self.builders[builder.data_dir] = builder
        return builder

    def builder_from_directory(self, path: str) -> _Builder:
        self.from_directory_calls.append(path)
        return self.builders[os.fspath(path)]

    def builder_from_files(self, name: str, **kwargs: Any) -> _Builder:
        self.from_files_calls.append((name, kwargs))
        return next(b for b in self.builders.values() if b.name == name)

    def instructions(self, builder: _Builder, split: str, tfds: Any) -> tuple[Any, ...]:
        del tfds
        return ((builder.data_dir, split),)

    def open_reader(
        self, features_json: Any, instructions: Any, decoders: Any, tfds: Any
    ) -> _ExampleReader:
        del features_json, tfds
        ((data_dir, split),) = instructions
        return self.builders[data_dir].open_split(split, decoders)


@pytest.fixture
def fake_tfds(monkeypatch: pytest.MonkeyPatch) -> _FakeTFDS:
    registry = _FakeTFDS()
    module = types.ModuleType("tensorflow_datasets")
    module.features = types.SimpleNamespace(
        FeaturesDict=_FeaturesDict,
        Sequence=_Sequence,
        Image=_Image,
        Audio=_Audio,
        ClassLabel=_ClassLabel,
        Text=_Text,
        Tensor=_Tensor,
    )
    module.decode = types.SimpleNamespace(SkipDecoding=_SkipDecoding)
    module.builder_from_directory = registry.builder_from_directory
    core = types.ModuleType("tensorflow_datasets.core")
    read_only = types.ModuleType("tensorflow_datasets.core.read_only_builder")
    read_only.builder_from_files = registry.builder_from_files
    monkeypatch.setitem(sys.modules, "tensorflow_datasets", module)
    monkeypatch.setitem(sys.modules, "tensorflow_datasets.core", core)
    monkeypatch.setitem(
        sys.modules, "tensorflow_datasets.core.read_only_builder", read_only
    )
    array_record = types.ModuleType("array_record")
    array_record.__spec__ = importlib.machinery.ModuleSpec("array_record", None)
    monkeypatch.setitem(sys.modules, "array_record", array_record)
    # The ArrayRecord read layer is exercised against real TFDS in the optional tests.
    monkeypatch.setattr(tfds_module, "_stand_in_features_json", lambda f, t: None)
    monkeypatch.setattr(
        tfds_module, "_array_record_instructions", registry.instructions
    )
    monkeypatch.setattr(tfds_module, "_ExampleReader", registry.open_reader)
    return registry


def _media_features() -> _FeaturesDict:
    return _FeaturesDict(
        {
            "image": _Image(),
            "clip": _Audio(lazy_decode=True, sample_rate=16_000),
            "raw_clip": _Audio(lazy_decode=True),
            "pcm": _Audio(sample_rate=8_000),
            "pcm_unknown_rate": _Audio(),
            "label": _ClassLabel(["no", "yes"]),
            "speaker_id": _Text(),
            "frames": _Sequence(_Image()),
            "events": _Sequence(
                _FeaturesDict(
                    {
                        "audio": _Audio(lazy_decode=True, sample_rate=8_000),
                        "kind": _ClassLabel(["a", "b", "c"]),
                    }
                )
            ),
            "vec": _Tensor((3,)),
        }
    )


def _media_record(i: int) -> dict[str, Any]:
    return {
        "image": f"jpeg-{i}".encode(),
        "clip": f"wav-{i}".encode(),
        "raw_clip": b"flac",
        "pcm": np.arange(4, dtype=np.int64) * (i + 1),
        "pcm_unknown_rate": np.zeros(2, np.float32),
        "label": i % 2,
        "speaker_id": f"spk-{i}".encode(),
        "frames": [b"f0", b"f1"],
        "events": {"audio": [b"e0", b"e1"], "kind": np.array([0, 2])},
        "vec": np.full(3, i, np.float32),
    }


def _add_media_builder(
    fake: _FakeTFDS, tmp_path: Path, *, data_dir: str | None = None, **kwargs: Any
) -> _Builder:
    directory = data_dir or os.fspath(tmp_path / "speech" / "1.0.0")
    os.makedirs(directory, exist_ok=True)
    return fake.add(
        name="speech",
        data_dir=directory,
        features=_media_features(),
        splits={"train": [_media_record(i) for i in range(3)], "test": []},
        **kwargs,
    )


def test_construction_reads_metadata_only(fake_tfds: _FakeTFDS, tmp_path: Path) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path)
    source = from_tfds(builder.data_dir, split="train")

    assert isinstance(source, TFDSRecordSource)
    assert isinstance(source, RecordSource)
    assert len(source) == 3
    assert fake_tfds.opened == []
    assert source.get_record_metadata(2) == {
        "dataset": "speech",
        "split": "train",
        "example_id": "2",
    }
    assert fake_tfds.opened == []
    assert source.record_keys() == frozenset({*_media_record(0), "metadata"})


def test_records_open_lazily_and_reopen_after_release(
    fake_tfds: _FakeTFDS, tmp_path: Path
) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path)
    source = from_tfds(builder.data_dir, split="train")
    fake_tfds.from_directory_calls.clear()

    source[0]
    source[1]
    assert len(fake_tfds.opened) == 1
    # Reads never reopen the builder, which would import TensorFlow for Audio datasets.
    assert fake_tfds.from_directory_calls == []
    source.release_handles()
    source[2]
    assert len(fake_tfds.opened) == 2

    clone = pickle.loads(pickle.dumps(source))
    assert clone._ds is None
    assert clone[0]["label"] == 0
    assert len(fake_tfds.opened) == 3

    sliced = from_tfds(builder.data_dir, split="train[:1]")
    assert len(sliced) == 1
    sliced[0]
    assert fake_tfds.opened[-1][1] == "train[:1]"


def test_skip_decoding_is_scoped_to_images(
    fake_tfds: _FakeTFDS, tmp_path: Path
) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path)
    from_tfds(builder.data_dir, split="train")[0]
    skip = _SkipDecoding()
    assert fake_tfds.opened[0][2] == {"image": skip, "frames": skip}


def test_records_wrap_encoded_and_raw_audio(
    fake_tfds: _FakeTFDS, tmp_path: Path
) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path)
    record = from_tfds(builder.data_dir, split="train")[1]

    assert record["image"] == b"jpeg-1"
    assert record["frames"] == [b"f0", b"f1"]
    assert record["clip"] == {"bytes": b"wav-1", "fallback_sample_rate": 16_000}
    assert record["raw_clip"] == {"bytes": b"flac"}
    assert set(record["pcm"]) == {"array", "sampling_rate"}
    assert record["pcm"]["sampling_rate"] == 8_000
    assert record["pcm"]["array"].dtype == np.int16
    np.testing.assert_array_equal(record["pcm"]["array"], [0, 2, 4, 6])
    assert set(record["pcm_unknown_rate"]) == {"array"}
    assert record["pcm_unknown_rate"]["array"].dtype == np.float32
    assert record["events"]["audio"] == [
        {"bytes": b"e0", "fallback_sample_rate": 8_000},
        {"bytes": b"e1", "fallback_sample_rate": 8_000},
    ]
    np.testing.assert_array_equal(record["events"]["kind"], [0, 2])
    assert record["label"] == 1
    assert record["speaker_id"] == b"spk-1"
    assert record["metadata"] == {
        "dataset": "speech",
        "split": "train",
        "example_id": "1",
    }


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.uint8, np.float32])
def test_raw_pcm_keeps_native_dtypes(
    fake_tfds: _FakeTFDS, tmp_path: Path, dtype: Any
) -> None:
    fake_tfds.add(
        name="pcm",
        data_dir=os.fspath(tmp_path),
        features=_FeaturesDict({"audio": _Audio(sample_rate=16_000)}),
        splits={"train": [{"audio": np.arange(3).astype(dtype)}]},
    )
    audio = from_tfds(tmp_path, split="train")[0]["audio"]
    assert audio["array"].dtype == dtype
    assert audio["sampling_rate"] == 16_000


@pytest.mark.parametrize(
    ("samples", "match"),
    [
        (np.array([0, 40_000], np.int64), "signed 16-bit range"),
        (np.array([-40_000], np.int64), "signed 16-bit range"),
        (np.array([0.5], np.float64), "Unsupported TFDS raw audio dtype"),
    ],
)
def test_raw_pcm_rejects_unscalable_samples(
    fake_tfds: _FakeTFDS, tmp_path: Path, samples: np.ndarray, match: str
) -> None:
    fake_tfds.add(
        name="pcm",
        data_dir=os.fspath(tmp_path),
        features=_FeaturesDict({"audio": _Audio()}),
        splits={"train": [{"audio": samples}]},
    )
    source = from_tfds(tmp_path, split="train")
    with pytest.raises(ValueError, match=match):
        source[0]


def test_lazily_stored_audio_must_read_as_file_bytes(
    fake_tfds: _FakeTFDS, tmp_path: Path
) -> None:
    fake_tfds.add(
        name="clips",
        data_dir=os.fspath(tmp_path),
        features=_FeaturesDict({"audio": _Audio(lazy_decode=True)}),
        splits={"train": [{"audio": np.zeros(3, np.int16)}]},
    )
    with pytest.raises(TypeError, match="must read as file bytes"):
        from_tfds(tmp_path, split="train")[0]


def test_metadata_columns_read_scalar_features(
    fake_tfds: _FakeTFDS, tmp_path: Path
) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path)
    source = from_tfds(
        builder.data_dir,
        split="train",
        metadata_columns={"speaker": "speaker_id", "class_index": "label"},
    )
    assert source.get_record_metadata(1) == {
        "dataset": "speech",
        "split": "train",
        "example_id": "1",
        "speaker": "spk-1",
        "class_index": 1,
    }
    assert len(fake_tfds.opened) == 1
    assert source[2]["metadata"]["speaker"] == "spk-2"

    for bad, match in (
        (["image"], "must be a scalar"),
        (["vec"], "must be a scalar"),
        (["frames"], "must be a scalar"),
        (["missing"], "not found"),
        ({"row_id": "label"}, "derived by the loader"),
        ({"split": "label"}, "derived by the loader"),
        ({"metadata": "label"}, "derived by the loader"),
        ({"c": ""}, "non-empty"),
    ):
        with pytest.raises(ValueError, match=match):
            from_tfds(builder.data_dir, split="train", metadata_columns=bad)
    with pytest.raises(TypeError):
        from_tfds(builder.data_dir, split="train", metadata_columns="label")


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (b"x" * 257, "257-byte"),
        (b"\xff", "not valid UTF-8"),
        (np.zeros(2), "non-scalar"),
    ],
)
def test_metadata_values_must_be_short_utf8_scalars(
    fake_tfds: _FakeTFDS, tmp_path: Path, value: Any, match: str
) -> None:
    fake_tfds.add(
        name="ids",
        data_dir=os.fspath(tmp_path),
        features=_FeaturesDict({"id": _Text()}),
        splits={"train": [{"id": value}]},
    )
    source = from_tfds(tmp_path, split="train", metadata_columns=["id"])
    with pytest.raises(ValueError, match=match):
        source.get_record_metadata(0)


def test_metadata_accepts_numpy_scalars(fake_tfds: _FakeTFDS, tmp_path: Path) -> None:
    fake_tfds.add(
        name="ids",
        data_dir=os.fspath(tmp_path),
        features=_FeaturesDict({"id": _Text(), "score": _Tensor(())}),
        splits={"train": [{"id": np.array(b"abc"), "score": np.float32(0.5)}]},
    )
    source = from_tfds(tmp_path, split="train", metadata_columns=["id", "score"])
    meta = source.get_record_metadata(0)
    assert meta["id"] == "abc"
    assert meta["score"] == 0.5
    assert type(meta["score"]) is float


def test_digest_ignores_data_dir_but_covers_dataset_name(
    fake_tfds: _FakeTFDS, tmp_path: Path
) -> None:
    first = _add_media_builder(fake_tfds, tmp_path)
    second = _add_media_builder(
        fake_tfds, tmp_path, data_dir=os.fspath(tmp_path / "mirror" / "speech")
    )
    a = from_tfds(first.data_dir, split="train")
    b = from_tfds(second.data_dir, split="train")
    assert get_source_provenance(a).mode == "verified"
    assert a.source_digest() == b.source_digest()
    renamed = from_tfds(second.data_dir, split="train", dataset_name="renamed")
    assert renamed.get_record_metadata(0)["dataset"] == "renamed"
    assert renamed.source_digest() != a.source_digest()
    assert a.source_digest() != from_tfds(first.data_dir, split="test").source_digest()
    assert (
        a.source_digest()
        != from_tfds(
            first.data_dir, split="train", metadata_columns=["speaker_id"]
        ).source_digest()
    )
    third = _add_media_builder(
        fake_tfds, tmp_path, data_dir=os.fspath(tmp_path / "v2"), version="2.0.0"
    )
    assert from_tfds(third.data_dir, split="train").source_digest() != a.source_digest()
    configured = _add_media_builder(
        fake_tfds, tmp_path, data_dir=os.fspath(tmp_path / "cfg"), config="small"
    )
    assert (
        from_tfds(configured.data_dir, split="train").source_digest()
        != a.source_digest()
    )


def test_describe_source_and_backend_versions(
    fake_tfds: _FakeTFDS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path, config="small")
    source = from_tfds(builder.data_dir, split="train")
    assert source.describe_source() == {
        "kind": "tfds",
        "dataset": "speech",
        "config": "small",
        "version": "1.0.0",
        "split": "train",
        "num_examples": 3,
        "provenance": "verified",
        "class_labels": {"label": ["no", "yes"], "events/kind": ["a", "b", "c"]},
    }

    versions = {"tensorflow-datasets": "4.9.10", "array-record": "0.9.0"}
    monkeypatch.setattr(tfds_module, "package_version", versions.__getitem__)
    assert source.backend_versions() == versions


def test_from_tfds_hides_accelerators_even_when_construction_fails(
    fake_tfds: _FakeTFDS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path)
    hidden: list[str] = []
    tensorflow = types.ModuleType("tensorflow")
    tensorflow.config = types.SimpleNamespace(
        set_visible_devices=lambda devices, kind: hidden.append(kind)
    )
    monkeypatch.setitem(sys.modules, "tensorflow", tensorflow)
    with pytest.raises(ValueError, match="no split 'missing'"):
        from_tfds(builder.data_dir, split="missing")
    assert hidden == ["GPU", "TPU"]


def test_from_tfds_hides_accelerators_once_when_opening_fails(
    fake_tfds: _FakeTFDS,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[str] = []

    def _initialized(devices: Any, kind: str) -> None:
        calls.append(kind)
        raise RuntimeError("Visible devices cannot be modified after being initialized")

    def _open_after_importing_tensorflow(path: str) -> Any:
        tensorflow = types.ModuleType("tensorflow")
        tensorflow.config = types.SimpleNamespace(set_visible_devices=_initialized)
        sys.modules["tensorflow"] = tensorflow
        raise OSError("corrupt dataset_info.json")

    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    monkeypatch.setattr(
        sys.modules["tensorflow_datasets"],
        "builder_from_directory",
        _open_after_importing_tensorflow,
    )
    try:
        with caplog.at_level("WARNING", logger=tfds_module.__name__):
            with pytest.raises(OSError, match="corrupt"):
                from_tfds(tmp_path, split="train")
    finally:
        sys.modules.pop("tensorflow", None)
    assert calls == ["GPU", "TPU"]
    warnings = [r for r in caplog.records if "stay visible" in r.getMessage()]
    assert len(warnings) == 1
    assert "GPU/TPU" in warnings[0].getMessage()


def test_tfds_uri_resolves_names_under_data_dir_not_the_working_directory(
    fake_tfds: _FakeTFDS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add_media_builder(fake_tfds, tmp_path)
    (tmp_path / "speech").mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)

    (source,) = get_source_loader("tfds:speech")(
        "tfds:speech", ["train"], data_dir="cache"
    )
    assert len(source) == 3
    assert fake_tfds.from_directory_calls == []
    assert fake_tfds.from_files_calls == [
        ("speech", {"data_dir": os.fspath(Path("cache") / "tfds")})
    ]


def test_from_tfds_requires_array_record_before_opening(
    fake_tfds: _FakeTFDS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path)
    monkeypatch.setitem(sys.modules, "array_record", None)
    with pytest.raises(ImportError, match=r"array-record.*justdata\[tfds\]"):
        from_tfds(builder.data_dir, split="train")
    assert fake_tfds.from_directory_calls == []


def test_from_tfds_resolves_names_and_directories(
    fake_tfds: _FakeTFDS, tmp_path: Path
) -> None:
    builder = _add_media_builder(fake_tfds, tmp_path)

    by_name = from_tfds("speech", split="train", data_dir=tmp_path)
    assert fake_tfds.from_files_calls == [("speech", {"data_dir": os.fspath(tmp_path)})]
    assert len(by_name) == 3
    from_tfds("speech", split="train")
    assert fake_tfds.from_files_calls[-1] == ("speech", {})

    assert len(from_tfds(Path(builder.data_dir), split="test")) == 0
    with pytest.raises(ValueError, match="data_dir cannot be combined"):
        from_tfds(builder.data_dir, split="train", data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        from_tfds(tmp_path / "missing", split="train")
    with pytest.raises(TypeError, match="wrap"):
        from_tfds(object(), split="train")
    with pytest.raises(ValueError, match="requires split"):
        from_tfds("speech", split=None)
    with pytest.raises(ValueError, match="has no split 'dev'"):
        from_tfds(builder.data_dir, split="dev")

    projected = from_tfds(
        builder.data_dir,
        split="train",
        columns={"audio": "clip", "label": "label"},
        drop_unmapped=True,
    )
    assert isinstance(projected, ProjectedRecordSource)
    assert set(projected[0]) == {"audio", "label", "metadata"}


def test_from_tfds_rejects_metadata_feature(
    fake_tfds: _FakeTFDS, tmp_path: Path
) -> None:
    fake_tfds.add(
        name="bad",
        data_dir=os.fspath(tmp_path),
        features=_FeaturesDict({"metadata": _Text()}),
        splits={"train": []},
    )
    with pytest.raises(ValueError, match="'metadata'"):
        from_tfds(tmp_path, split="train")


def test_datasets_needing_tensorflow_name_the_audio_extra(
    fake_tfds: _FakeTFDS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = "tensorflow"

    def _restore_features(path: str) -> Any:
        # What TFDS raises when it rebuilds an Audio feature without TensorFlow.
        raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    monkeypatch.setattr(
        sys.modules["tensorflow_datasets"], "builder_from_directory", _restore_features
    )
    with pytest.raises(ImportError, match=r"justdata\[tfds-audio\]"):
        from_tfds(tmp_path, split="train")
    missing = "etils"
    with pytest.raises(ModuleNotFoundError, match="etils"):
        from_tfds(tmp_path, split="train")


def test_missing_backend_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tensorflow_datasets", None)
    with pytest.raises(ImportError, match=r"justdata\[tfds\]"):
        from_tfds("speech", split="train")


def _import_optional(name: str) -> Any:
    # The optional-sources CI job sets this so a missing backend fails instead of skipping.
    if os.environ.get("JUSTDATA_REQUIRE_OPTIONAL_SOURCES") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


@pytest.mark.optional_sources
def test_array_record_roundtrip(tmp_path: Path) -> None:
    tfds = _import_optional("tensorflow_datasets")
    _import_optional("array_record")

    class Roundtrip(tfds.core.GeneratorBasedBuilder):
        VERSION = tfds.core.Version("1.0.0")
        # Nothing is downloaded; skipping the checksum lookup also avoids TFDS's
        # undeclared importlib_resources import on Python >= 3.9.
        url_infos = None

        def _info(self) -> Any:
            return tfds.core.DatasetInfo(
                builder=self,
                features=tfds.features.FeaturesDict(
                    {
                        "label": tfds.features.ClassLabel(names=["a", "b"]),
                        "clip_id": tfds.features.Text(),
                        "vec": tfds.features.Tensor(shape=(3,), dtype=np.float32),
                    }
                ),
            )

        def _split_generators(self, dl_manager: Any) -> Any:
            del dl_manager
            return {"train": self._generate_examples()}

        def _generate_examples(self) -> Any:
            for i in range(3):
                yield (
                    i,
                    {
                        "label": i % 2,
                        "clip_id": f"clip-{i}",
                        "vec": np.full(3, i, np.float32),
                    },
                )

    builder = Roundtrip(data_dir=os.fspath(tmp_path), file_format="array_record")
    builder.download_and_prepare()

    source = from_tfds(
        builder.data_dir, split="train[:2]", metadata_columns=["clip_id", "label"]
    )
    assert len(source) == 2
    record = source[1]
    assert record["clip_id"] == b"clip-1"
    assert record["label"] == 1
    np.testing.assert_array_equal(record["vec"], np.full(3, 1, np.float32))
    assert record["metadata"] == {
        "dataset": "roundtrip",
        "split": "train[:2]",
        "example_id": "1",
        "clip_id": "clip-1",
        "label": 1,
    }
    assert source.describe_source()["class_labels"] == {"label": ["a", "b"]}
    by_name = from_tfds("roundtrip", split="train", data_dir=tmp_path)
    assert len(by_name) == 3
    assert by_name.source_digest() != source.source_digest()
    source.release_handles()
    clone = pickle.loads(pickle.dumps(source))
    assert clone.get_record_metadata(0)["clip_id"] == "clip-0"
    assert "tensorflow" not in sys.modules


def _wav_bytes(pcm: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def _clip_pcm(i: int) -> np.ndarray:
    return (np.arange(160, dtype=np.int64) * (i + 1) - 200).astype(np.int16)


@pytest.fixture(scope="module")
def audio_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Audio stored both ways: PCM decoded at preparation, and the original file.

    TFDS registers builder classes by name, so the dataset is prepared once per module.
    """
    _import_optional("tensorflow")
    tfds = _import_optional("tensorflow_datasets")
    _import_optional("array_record")

    class AudioForms(tfds.core.GeneratorBasedBuilder):
        VERSION = tfds.core.Version("1.0.0")
        # Nothing is downloaded; skipping the checksum lookup also avoids TFDS's
        # undeclared importlib_resources import on Python >= 3.9.
        url_infos = None

        def _info(self) -> Any:
            return tfds.core.DatasetInfo(
                builder=self,
                features=tfds.features.FeaturesDict(
                    {
                        "clip_id": tfds.features.Text(),
                        "pcm": tfds.features.Audio(sample_rate=16_000),
                        "clip": tfds.features.Audio(
                            sample_rate=16_000, lazy_decode=True, file_format="wav"
                        ),
                        "nested": {
                            "stereo": tfds.features.Audio(
                                shape=(None, 2), dtype=np.int16, sample_rate=8_000
                            )
                        },
                    }
                ),
            )

        def _split_generators(self, dl_manager: Any) -> Any:
            del dl_manager
            return {"train": self._generate_examples()}

        def _generate_examples(self) -> Any:
            for i in range(3):
                pcm = _clip_pcm(i)
                yield (
                    i,
                    {
                        "clip_id": str(i),
                        "pcm": pcm.astype(np.int64),
                        "clip": io.BytesIO(_wav_bytes(pcm, 16_000)),
                        "nested": {"stereo": np.stack([pcm, -pcm], axis=-1)},
                    },
                )

    builder = AudioForms(
        data_dir=os.fspath(tmp_path_factory.mktemp("tfds_audio")),
        file_format="array_record",
    )
    builder.download_and_prepare()
    return os.fspath(builder.data_dir)


@pytest.mark.tfds_audio
def test_audio_records_follow_their_stored_form_without_running_tensorflow(
    audio_dataset_dir: str,
) -> None:
    tf = _import_optional("tensorflow")

    source = from_tfds(audio_dataset_dir, split="train", metadata_columns=["clip_id"])
    for idx in range(len(source)):
        record = source[idx]
        pcm = _clip_pcm(int(record["metadata"]["clip_id"]))
        assert record["pcm"]["sampling_rate"] == 16_000
        assert record["pcm"]["array"].dtype == np.int16
        np.testing.assert_array_equal(record["pcm"]["array"], pcm)
        assert record["clip"] == {
            "bytes": _wav_bytes(pcm, 16_000),
            "fallback_sample_rate": 16_000,
        }
        stereo = record["nested"]["stereo"]
        assert stereo["sampling_rate"] == 8_000
        np.testing.assert_array_equal(stereo["array"], np.stack([pcm, -pcm], -1))

    from tensorflow.python.eager import context

    # A TensorFlow op would initialize its runtime, and with it every visible device.
    assert context.context()._context_handle is None
    assert tf.config.get_visible_devices("GPU") == []
    assert tf.config.get_visible_devices("TPU") == []
