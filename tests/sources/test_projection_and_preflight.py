"""Loader ``source`` contracts, record-key preflight, catalog URIs, and source provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
from pathlib import Path
from typing import Any
import wave

import numpy as np
import pytest

from loader_harness import (
    InMemoryRecordSource,
    SyntheticV2Spec,
    encode_rgb_png_bytes,
    make_synthetic_inventory_source,
)
import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic.host.sources.dcase2025 import SplitLeakageError
from xylax.acoustic.presets import dcase2025_task1_efficientat_32k_1s
from xylax.acoustic.stats import compute_feature_stats
from xylax.core.cache import CachePolicy, describe_upstream_host_plan
from xylax.core.engine import HostWorkerError
from xylax.core.filters import MetadataFilter
from xylax.core.sources import list_source_prefixes
from xylax.core.specs import LoaderOptions, SelectInputKeys
from xylax.sources import from_columns, from_records, project, wrap
import xylax.vision  # noqa: F401
from xylax.vision.minic import create_minic_datasets
from xylax.vision.specs import VisionClassificationSpec

NUM_CLASSES = 4


def _spec() -> VisionClassificationSpec:
    return VisionClassificationSpec.from_preset("cifar").replace(
        num_classes=NUM_CLASSES
    )


def _options(**overrides: Any) -> LoaderOptions:
    values: dict[str, Any] = {
        "global_batch_size": 2,
        "mode": "eval",
        "seed": 0,
        "num_workers": 0,
        "drop_remainder": False,
        "metadata_mode": "numeric_only",
    }
    values.update(overrides)
    return LoaderOptions(**values)


def _png(seed: int) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return encode_rgb_png_bytes(pixels)


def _image_columns(num: int = 4) -> dict[str, Any]:
    return {
        "img": [_png(i) for i in range(num)],
        "label": [i % NUM_CLASSES for i in range(num)],
        "caption": [f"caption {i}" for i in range(num)],
    }


def _image_source(num: int = 4) -> Any:
    return from_columns(_image_columns(num), columns={"image": "img"})


def _capture_logs(level: str) -> tuple[list[str], int]:
    from loguru import logger

    messages: list[str] = []
    handler = logger.add(messages.append, level=level, format="{level}|{message}")
    return messages, handler


def _remove_handler(handler: int) -> None:
    from loguru import logger

    logger.remove(handler)


def test_load_rejects_mixed_uri_and_record_source_sequences() -> None:
    with pytest.raises(ValueError, match="must not mix URI strings and RecordSource"):
        xylax.load(
            ["hf:unit/images", _image_source()],
            _spec(),
            split="train",
            loader_options=_options(),
        )


def test_load_split_is_required_for_uris_and_rejected_for_record_sources() -> None:
    with pytest.raises(ValueError, match="`split` is required"):
        xylax.load("hf:unit/images", _spec(), loader_options=_options())
    with pytest.raises(ValueError, match="`split` must be None"):
        xylax.load(_image_source(), _spec(), split="train", loader_options=_options())


@pytest.mark.parametrize(
    ("uri", "match"),
    [
        ("hf_audio:speech_commands", r"'hf_audio:' prefix was removed; use 'hf:'"),
        ("local_audio:manifest.csv", r"'local_audio:' prefix was removed"),
        (
            "hf:cifar10?image_column=img",
            r"Unsupported hf: option 'image_column'.*from_hf",
        ),
    ],
)
def test_removed_uri_forms_fail_with_replacement_guidance(uri: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        xylax.load(uri, _spec(), split="train", loader_options=_options())


def test_modality_imports_register_catalog_uris() -> None:
    assert {"hf:", "tfds:"} <= set(list_source_prefixes())
    assert not {"hf_audio:", "local_audio:"} & set(list_source_prefixes())


def test_missing_required_key_points_to_projection_before_any_read() -> None:
    source = from_columns(_image_columns())
    with pytest.raises(
        ValueError, match=r"requires one of \['image', 'path'\].*project"
    ):
        xylax.load(source, _spec(), loader_options=_options())

    unlabeled = from_columns({"img": [_png(0)]}, columns={"image": "img"})
    with pytest.raises(ValueError, match=r"requires one of \['label'\]"):
        xylax.load(unlabeled, _spec(), loader_options=_options())

    bundle = xylax.load(
        unlabeled, _spec().replace(labeled=False), loader_options=_options()
    )
    with bundle.iter_ready(prefetch=0) as it:
        assert "label" not in next(iter(it))


def test_required_keys_fail_before_any_drop_warning() -> None:
    """Every branch is validated before projected-column warnings are logged."""
    warned = from_columns(_image_columns(), columns={"image": "img", "text": "caption"})
    broken = from_columns(_image_columns())
    messages, handler = _capture_logs("WARNING")
    try:
        with pytest.raises(ValueError, match="requires one of"):
            xylax.load([warned, broken], _spec(), loader_options=_options())
    finally:
        _remove_handler(handler)
    assert messages == []


def test_unconsumed_projection_targets_warn_and_unmapped_keys_log_at_debug() -> None:
    source = from_columns(_image_columns(), columns={"image": "img", "text": "caption"})
    messages, handler = _capture_logs("DEBUG")
    try:
        xylax.load(source, _spec(), loader_options=_options())
    finally:
        _remove_handler(handler)
    warnings = [m for m in messages if m.startswith("WARNING|")]
    assert any("Projected columns ['text'] are not consumed" in m for m in warnings)

    messages, handler = _capture_logs("DEBUG")
    try:
        xylax.load(_image_source(), _spec(), loader_options=_options())
    finally:
        _remove_handler(handler)
    assert not [m for m in messages if m.startswith("WARNING|")]
    assert any(
        m.startswith("DEBUG|") and "Source keys ['caption']" in m for m in messages
    )


def test_unconsumed_projection_targets_warn_when_child_keys_are_unknown() -> None:
    """Explicit mapping targets are known statically even if the child's keys are not."""
    child = InMemoryRecordSource(
        records=tuple(
            {
                "img": np.full((8, 8, 3), i, dtype=np.uint8),
                "label": np.int64(i % NUM_CLASSES),
                "caption": f"caption {i}",
            }
            for i in range(2)
        ),
        name="keyless",
    )
    source = project(child, columns={"image": "img", "text": "caption"})
    assert source.record_keys() is None
    messages, handler = _capture_logs("WARNING")
    try:
        xylax.load(source, _spec(), loader_options=_options())
    finally:
        _remove_handler(handler)
    assert any("Projected columns ['text'] are not consumed" in m for m in messages)


def test_full_plans_keep_optional_mix_and_validity_inputs() -> None:
    """AST mix partners and annotation validity masks survive input selection."""
    from xylax.acoustic.presets import ast_esc50_16k_5s_fbank128
    from xylax.acoustic.schema import AST_MIX_LABEL, AST_MIX_LAMBDA, AST_MIX_WAVEFORM
    from xylax.vision.specs import (
        SemanticTargetConfig,
        VisionDenseSpec,
        VisionPairedSegmentationSpec,
    )

    cases = [
        (
            ast_esc50_16k_5s_fbank128(),
            {AST_MIX_LABEL, AST_MIX_LAMBDA, AST_MIX_WAVEFORM},
        ),
        (
            VisionPairedSegmentationSpec.from_preset("kitti_road"),
            {"annotation_valid_mask"},
        ),
        (VisionDenseSpec.from_preset("segmentation_a2"), {"annotation_valid_mask"}),
        (
            VisionDenseSpec.from_preset("segmentation_a2").replace(
                semantic=SemanticTargetConfig(class_values=(0, 1))
            ),
            {"annotation_valid_mask", "mask"},
        ),
        (_spec(), {"label"}),
    ]
    for spec, optional in cases:
        for mode in ("train", "eval"):
            plan = spec.compile(mode, start_cutpoint=None)
            select = plan.host.preprocess[0]
            assert isinstance(select, SelectInputKeys)
            assert list(select.accepted_keys) == sorted(select.accepted_keys)
            assert optional <= set(select.accepted_keys)
            sample = {key: object() for key in (*optional, "metadata", "caption")}
            assert set(select(sample)) == {*optional, "metadata"}


def test_select_input_keys_strip_unconsumed_keys_across_iterators_and_cache(
    tmp_path: Path,
) -> None:
    spec = _spec()
    plan = spec.compile("eval")
    select = plan.host.preprocess[0]
    assert isinstance(select, SelectInputKeys)
    assert list(select.accepted_keys) == sorted(select.accepted_keys)
    described = json.loads(describe_upstream_host_plan(plan, "host_preprocessed"))
    assert described["host_ops"][0]["config"] == {
        "accepted_keys": list(select.accepted_keys)
    }

    bundle = xylax.load(_image_source(), spec, loader_options=_options())
    with bundle.iter_host() as host_it:
        host_batch = next(host_it)
    assert "caption" not in host_batch
    assert "img" not in host_batch
    with bundle.iter_device() as device_it:
        assert "caption" not in next(device_it)
    with bundle.iter_ready() as ready_it:
        assert "caption" not in next(ready_it)

    policy = CachePolicy(
        tmp_path / "cache",
        cutpoint="host_preprocessed",
        max_bytes=16 * 1024**2,
        max_examples=16,
    )
    cached = xylax.load(_image_source(), spec, loader_options=_options(), cache=policy)
    with cached.iter_host() as host_it:
        assert "caption" not in next(host_it)
    hit = xylax.load(_image_source(), spec, loader_options=_options(), cache=policy)
    with hit.iter_ready() as ready_it:
        assert "caption" not in next(ready_it)


def test_corruption_bundles_drop_unconsumed_keys() -> None:
    bundles = create_minic_datasets(
        _image_source(),
        _spec(),
        corruption_types=["noise"],
        severity=1,
        loader_options=_options(),
    )
    with bundles[0].iter_host() as host_it:
        assert "caption" not in next(host_it)


@dataclass(frozen=True)
class _CountingDigestSource(InMemoryRecordSource):
    calls: list[str] = field(default_factory=list, compare=False)

    def source_digest(self) -> str:
        self.calls.append("digest")
        return super().source_digest()


def _counting_source() -> _CountingDigestSource:
    return _CountingDigestSource(
        records=tuple(
            {
                "image": np.full((8, 8, 3), i * 20, dtype=np.uint8),
                "label": np.int64(i % NUM_CLASSES),
                "metadata": {"example_id": f"r{i}"},
            }
            for i in range(4)
        ),
        name="counting",
    )


def test_load_evaluates_each_source_digest_once() -> None:
    """The provenance check and the descriptor tree share one digest per node."""
    left, right = _counting_source(), _counting_source()
    bundle = xylax.load([wrap(left), right], _spec(), loader_options=_options())
    assert len(left.calls) == len(right.calls) == 1
    (tree,) = bundle.config.to_dict()["source"]["descriptors"]
    assert tree["provenance"] == "verified"
    assert [child["provenance"] for child in tree["children"]] == ["verified"] * 2


def test_multi_corruption_resolves_source_once_and_keeps_duplicates() -> None:
    single = _counting_source()
    xylax.load(single, _spec(), loader_options=_options())
    single_calls = len(single.calls)
    assert single_calls == 1

    shared = _counting_source()
    bundles = create_minic_datasets(
        shared,
        _spec(),
        corruption_types=["noise", "noise", "blur"],
        severity=2,
        loader_options=_options(),
    )
    assert len(bundles) == 3
    assert len(shared.calls) == single_calls
    assert bundles[0].config.sha256() == bundles[1].config.sha256()
    assert bundles[0].config.sha256() != bundles[2].config.sha256()


def test_pre_filter_is_rejected_on_wrapped_admitted_inventory(tmp_path: Path) -> None:
    inventory_source, schema = make_synthetic_inventory_source(4)
    admitted = xylax.admit_inventory(
        {"local": inventory_source},
        {"local": ["train"]},
        inventory_id="preflight-fixture",
        snapshot_dir=tmp_path / "snapshot",
        output_signature=schema,
    )
    pre_filter = MetadataFilter(name="device_a", version="1", criteria={"device": "a"})
    with pytest.raises(ValueError, match="`pre_filter` is not allowed"):
        xylax.load(
            wrap(admitted),
            SyntheticV2Spec(feature_shape=(3, 4)),
            loader_options=_options(),
            pre_filter=pre_filter,
        )


class _UnreadableRecords:
    """Two records whose second read fails, as a missing file would."""

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index == 1:
            raise FileNotFoundError("record 1 is missing")
        return {"image": _png(index), "label": index}


@pytest.mark.parametrize(
    ("splits", "expected"),
    [(("val",), "val"), (("train", "val"), "train,val"), (("",), "")],
)
def test_worker_errors_name_the_splits_record_sources_report(
    splits: tuple[str, ...], expected: str
) -> None:
    sources = [
        wrap(_UnreadableRecords(), fingerprint=f"unreadable-{split}", split=split)
        for split in splits
    ]
    bundle = xylax.load(sources, _spec(), loader_options=_options())
    assert bundle.config.to_dict()["source"]["splits"] == []
    with pytest.raises(HostWorkerError) as exc_info:
        with bundle.iter_host() as host_it:
            list(host_it)
    assert exc_info.value.stage == "source_getitem"
    assert exc_info.value.split == expected


def test_executed_config_source_section_and_describe() -> None:
    source = from_records(
        [{"image": _png(i), "label": i % NUM_CLASSES} for i in range(3)],
        dataset_name="toy",
        split="val",
    )
    bundle = xylax.load([source, source], _spec(), loader_options=_options())
    section = bundle.config.to_dict()["source"]
    assert section["sources"] == ["TabularRecordSource", "TabularRecordSource"]
    assert section["splits"] == []
    assert section["provenance"] == "verified"
    assert isinstance(section["source_digest"], str) and section["source_digest"]
    assert section["num_examples"] == 6
    assert section["is_admitted_inventory"] is False
    (tree,) = section["descriptors"]
    assert [child["dataset"] for child in tree["children"]] == ["toy", "toy"]
    assert "pyarrow" in bundle.config.to_dict()["backend_versions"]

    text = bundle.describe()
    assert "[Source]" in text
    assert section["source_digest"] in text


def _dcase_like_source(split: str) -> Any:
    @dataclass(frozen=True)
    class _Source(InMemoryRecordSource):
        split: str = "dev_train_25"

        def describe_source(self) -> dict[str, Any]:
            return {"kind": "dcase2025_task1", "split": self.split}

        def backend_versions(self) -> dict[str, str]:
            return {"dcase-reader": "1.0"}

    rng = np.random.default_rng(0)
    return _Source(
        records=tuple(
            {
                "waveform": rng.standard_normal((32000, 1)).astype(np.float32),
                "sample_rate": np.int32(32000),
                "label": np.int64(i % 2),
                "metadata": {"example_id": f"d{i}", "device": "a"},
            }
            for i in range(2)
        ),
        name=f"dcase_{split}",
        split=split,
    )


def test_cached_dcase_split_leakage_is_detected_from_executed_config(
    tmp_path: Path,
) -> None:
    spec = dcase2025_task1_efficientat_32k_1s()
    policy = CachePolicy(
        tmp_path / "dcase-cache",
        cutpoint="host_preprocessed",
        max_bytes=64 * 1024**2,
        max_examples=16,
    )
    opts = _options(mode="eval")
    xylax.load(_dcase_like_source("dev_test"), spec, loader_options=opts, cache=policy)
    cached = xylax.load(
        _dcase_like_source("dev_test"), spec, loader_options=opts, cache=policy
    )
    assert cached.config.to_dict()["cache"] is not None
    with pytest.raises(SplitLeakageError):
        compute_feature_stats(cached)


def test_spectrogram_corruption_bundles_keep_dcase_split_lineage(
    tmp_path: Path,
) -> None:
    """Bundles served from the spectrogram base cache still record the raw source."""
    from xylax.acoustic.corruptions import create_audio_corruption_datasets

    pre_filter = MetadataFilter(name="device_a", version="1", criteria={"device": "a"})
    (bundle,) = create_audio_corruption_datasets(
        _dcase_like_source("dev_test"),
        dcase2025_task1_efficientat_32k_1s(),
        corruption_types=["clipping"],
        severity=1,
        loader_options=_options(mode="eval"),
        corruption_domain="spectrogram",
        cache_dir=tmp_path,
        pre_filter=pre_filter,
    )
    config = bundle.config.to_dict()
    section = config["source"]
    assert section["sources"] == ["_Source"]
    (tree,) = section["descriptors"]
    assert tree == {"kind": "dcase2025_task1", "split": "dev_test"}
    assert config["pre_filter"]["filter"] == pre_filter.to_dict()
    assert config["backend_versions"]["dcase-reader"] == "1.0"
    with pytest.raises(SplitLeakageError):
        compute_feature_stats(bundle)


def test_non_dcase_descriptors_with_test_like_split_names_are_not_guarded() -> None:
    source = from_records(
        [
            {
                "audio": _wav_bytes(seed=i),
                "label": i % 2,
            }
            for i in range(2)
        ],
        dataset_name="other",
        split="dev_test",
    )
    bundle = xylax.load(
        source, dcase2025_task1_efficientat_32k_1s(), loader_options=_options()
    )
    assert set(compute_feature_stats(bundle, groupby=None)) == {"all"}


def _wav_bytes(*, seed: int, sample_rate: int = 32000) -> bytes:
    pcm = (np.random.default_rng(seed).standard_normal(sample_rate) * 1000).astype(
        np.int16
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_hf_uri_resolves_for_vision_and_acoustic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = pytest.importorskip("datasets")
    tables = {
        "unit/images": datasets.Dataset.from_dict(
            {
                "image": [{"bytes": _png(i), "path": f"{i}.png"} for i in range(2)],
                "label": [0, 1],
            }
        ).cast_column("image", datasets.Image()),
        "unit/audio": datasets.Dataset.from_dict(
            {
                "audio": [
                    {"bytes": _wav_bytes(seed=i), "path": f"{i}.wav"} for i in range(2)
                ],
                "label": [0, 1],
            }
        ).cast_column("audio", datasets.Audio()),
    }
    calls: list[tuple[str, Any, str]] = []

    def fake_load_dataset(
        name: str, config: Any = None, *, split: str, **_: Any
    ) -> Any:
        calls.append((name, config, split))
        return tables[name]

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    vision = xylax.load(
        "hf:unit/images", _spec(), split="train", loader_options=_options()
    )
    with vision.iter_ready() as ready_it:
        assert next(ready_it)["image"].shape[0] == 2
    acoustic = xylax.load(
        "hf:unit/audio?config=clean",
        dcase2025_task1_efficientat_32k_1s(),
        split="test",
        loader_options=_options(),
    )
    with acoustic.iter_ready() as ready_it:
        assert next(ready_it)["label"].shape[0] == 2
    assert calls == [("unit/images", None, "train"), ("unit/audio", "clean", "test")]
    section = acoustic.config.to_dict()["source"]
    assert section["sources"] == ["hf:unit/audio?config=clean"]
    assert section["splits"] == ["test"]


def test_projection_onto_canonical_keys_feeds_the_spec() -> None:
    leaf = from_columns(_image_columns())
    bundle = xylax.load(
        project(leaf, columns={"image": "img", "label": "label"}, drop_unmapped=True),
        _spec(),
        loader_options=_options(),
    )
    with bundle.iter_ready() as ready_it:
        assert next(ready_it)["image"].shape[0] == 2
    with pytest.raises(ValueError, match="requires one of"):
        xylax.load(
            project(leaf, columns={"picture": "img"}, drop_unmapped=True),
            _spec(),
            loader_options=_options(),
        )


def test_loader_artifacts_describe_wrappers_and_per_bundle_transform_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Artifacts resolve once, surface in describe(), propagate through wrappers, and preflight runs per bundle."""
    from xylax.acoustic.corruptions import CorruptedAudioSpec, CorruptedSpectrogramSpec
    import xylax.core.engine as engine
    from xylax.core.protocols import ArraySpec, BatchSchema
    from xylax.core.specs import (
        HostStage,
        PipelinePlan,
        PipelineSpec,
        ResolvedArtifacts,
    )
    from xylax.jax.loader import _load_bundles_for_specs
    from xylax.jax.stages import DeviceStage
    from xylax.vision.eval_buckets import load_bucketed_eval
    from xylax.vision.minic import CorruptedVisionSpec
    from xylax.vision.specs import VisionDenseSpec

    resolve_calls: list[Any] = []

    @dataclass(frozen=True)
    class _ArtifactSpec(PipelineSpec):
        tag: str = "v1"

        def resolve_artifacts(self, *, data_dir: Any = None) -> ResolvedArtifacts:
            resolve_calls.append(data_dir)
            return ResolvedArtifacts(
                provenance={
                    "tokenizer": {"sha256": f"sha-{self.tag}", "empty": {}},
                    "nested": {"a": 1, "b": "two"},
                },
                runtime={"handle": f"rt-{self.tag}"},
            )

        def compile_with_artifacts(
            self,
            mode: Any,
            *,
            artifacts: ResolvedArtifacts,
            start_cutpoint: str | None = None,
            mixing_scope: Any = "per_device",
            data_shards: int = 1,
        ) -> PipelinePlan:
            del mode, start_cutpoint, mixing_scope, data_shards
            assert artifacts.runtime.get("handle") == f"rt-{self.tag}"
            schema = BatchSchema(
                {
                    "features": ArraySpec((None, 4, 4), "float32"),
                    "padding_mask": ArraySpec((None,), "bool"),
                    "global_record_index": ArraySpec((None,), "int64"),
                    "epoch": ArraySpec((), "int32"),
                    "view": ArraySpec((), "int32"),
                    "batch_index": ArraySpec((), "int64"),
                }
            )
            return PipelinePlan(
                host=HostStage(),
                device=DeviceStage(()),
                host_schema=schema,
                device_schema=schema,
                resolved_artifacts=artifacts.provenance,
            )

        def compile(
            self,
            mode: Any,
            *,
            start_cutpoint: str | None = None,
            mixing_scope: Any = "per_device",
            data_shards: int = 1,
        ) -> PipelinePlan:
            return self.compile_with_artifacts(
                mode,
                artifacts=self.resolve_artifacts(),
                start_cutpoint=start_cutpoint,
                mixing_scope=mixing_scope,
                data_shards=data_shards,
            )

    src = InMemoryRecordSource(
        records=tuple(
            {
                "features": np.zeros((4, 4), dtype=np.float32),
                "metadata": {"example_id": f"e{i}"},
            }
            for i in range(4)
        ),
        name="art_src",
    )
    art_spec = _ArtifactSpec()
    cache = CachePolicy(
        tmp_path / "art-cache",
        cutpoint="host_ready",
        max_bytes=16 * 1024**2,
        max_examples=16,
    )
    bundle = xylax.load(
        src,
        art_spec,
        loader_options=_options(mode="eval"),
        data_dir=tmp_path,
        cache=cache,
    )
    # Resolved once for both full and cache-hit tail compile.
    assert resolve_calls == [tmp_path]
    assert (
        bundle.config.to_dict()["pipeline"]["resolved_artifacts"]["tokenizer"]["sha256"]
        == "sha-v1"
    )
    desc = bundle.describe()
    assert "[Artifacts]" in desc
    assert (
        desc.index("[Source]") < desc.index("[Artifacts]") < desc.index("[Host/Grain]")
    )
    assert "  tokenizer.sha256: sha-v1" in desc
    assert "  nested.a: 1" in desc
    assert "empty" not in desc

    # Pre-compiled plans without cache skip resolve_artifacts; with cache resolve & verify mismatch.
    resolve_calls.clear()
    pre_plan = art_spec.compile("eval")
    resolve_calls.clear()
    _load_bundles_for_specs(
        src, (art_spec,), loader_options=_options(), plans=(pre_plan,)
    )
    assert resolve_calls == []

    stale_plan = PipelinePlan(
        host=pre_plan.host,
        device=pre_plan.device,
        host_schema=pre_plan.host_schema,
        device_schema=pre_plan.device_schema,
        resolved_artifacts={"tokenizer": {"sha256": "stale"}},
    )
    with pytest.raises(ValueError, match="resolved_artifacts"):
        _load_bundles_for_specs(
            src,
            (art_spec,),
            loader_options=_options(),
            data_dir=tmp_path,
            cache=cache,
            plans=(stale_plan,),
        )
    assert resolve_calls == [tmp_path]

    # Wrapper compile_with_artifacts propagates resolved_artifacts without dropping wrapper ops.
    arts = art_spec.resolve_artifacts()
    for wrapped in (
        CorruptedVisionSpec(
            base_spec=art_spec,
            corruption_name="blur",
            corruption_version="2.0.0",
            corruption_identity="blur@2.0.0",
            severity=1,
        ),
        CorruptedAudioSpec(
            base_spec=art_spec,
            corruption_name="clipping",
            severity=1,
        ),
        CorruptedSpectrogramSpec(
            base_spec=art_spec,
            corruption_name="clipping",
            severity=1,
            input_key="features",
        ),
    ):
        wplan = wrapped.compile_with_artifacts("eval", artifacts=arts)
        assert wplan.resolved_artifacts == arts.provenance
        assert len(wplan.host.augment) == 1

    # Once-per-source preflight + per-bundle transform preflight across Mini-C and bucketed eval.
    source_calls: list[int] = []
    transform_calls: list[tuple[int, int]] = []
    real_preflight_source = engine.preflight_worker_source
    real_preflight_transforms = engine.preflight_worker_transforms

    def _track_src(s: Any, nw: int) -> int:
        source_calls.append(nw)
        return real_preflight_source(s, nw)

    def _track_ops(ops: Any, nw: int, *, source_bytes: int = 0) -> int:
        transform_calls.append((len(ops), source_bytes))
        return real_preflight_transforms(ops, nw, source_bytes=source_bytes)

    monkeypatch.setattr(engine, "preflight_worker_source", _track_src)
    monkeypatch.setattr(engine, "preflight_worker_transforms", _track_ops)

    create_minic_datasets(
        _image_source(),
        _spec(),
        corruption_types=["noise", "blur"],
        severity=1,
        loader_options=_options(num_workers=2),
    )
    assert len(source_calls) == 1
    assert len(transform_calls) == 2

    source_calls.clear()
    transform_calls.clear()
    dense_src = from_records(
        [
            {"image": _png(0), "height": 32, "width": 32},
            {"image": _png(1), "height": 32, "width": 64},
        ],
        dataset_name="bucket_test",
    )
    import xylax.vision.eval_buckets as eb

    monkeypatch.setattr(eb, "preflight_worker_source", _track_src)
    load_bucketed_eval(
        dense_src,
        VisionDenseSpec.from_preset("segmentation_a2"),
        loader_options=_options(mode="eval", num_workers=2),
        buckets=((32, 32), (32, 64)),
    )
    assert len(source_calls) == 1
    assert len(transform_calls) == 2
