"""Cross-modal parity tests for vision, acoustic, text, and multimodal v2 pipelines."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any

import jax
import numpy as np
import pytest

from loader_harness import InMemoryRecordSource, jitted_ready_batches
from sharding_harness import data_parallel_shardings, require_4_devices
from text._helpers import build_synthetic_tokenizer_file
import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic.configs import AudioPreset
from xylax.acoustic.corruptions import (
    CorruptedAudioSpec,
    create_audio_corruption_datasets,
    list_audio_corruptions,
)
from xylax.core.cache import CacheError, CachePolicy, describe_upstream_host_plan
from xylax.core.metadata import MetadataSidecar, stable_int64_hash
from xylax.core.registry import (
    ACOUSTIC_CORRUPTION_REGISTRY,
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    VISION_CORRUPTION_REGISTRY,
)
from xylax.core.replay import REPLAY_SCHEMA, ReplayState
from xylax.core.specs import LoaderOptions, TopologySpec
from xylax.jax.loader import PipelineBundle
import xylax.multimodal  # noqa: F401
from xylax.multimodal.specs import VisionTextSpec
import xylax.text  # noqa: F401
from xylax.text.specs import TextSpec, TokenizerConfig
import xylax.vision  # noqa: F401
from xylax.vision.host.corruptions import list_corruptions
from xylax.vision.minic import CorruptedVisionSpec, create_minic_datasets
from xylax.vision.specs import VisionClassificationSpec


def _vision_source(num_examples: int = 5) -> InMemoryRecordSource:
    records = []
    for idx in range(num_examples):
        img = (
            ((np.arange(32 * 32 * 3, dtype=np.int32) + idx * 19) % 256)
            .astype(np.uint8)
            .reshape(32, 32, 3)
        )
        records.append(
            {
                "image": img,
                "label": np.int64(idx % 4),
                "metadata": {
                    "example_id": f"vis-{idx:03d}",
                    "device": f"cam-{idx}",
                    "quality": np.float32(idx + 1),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="parity-vision")


def _acoustic_source(
    num_examples: int = 5, *, sample_rate: int = 32000, duration_s: float = 1.0
) -> InMemoryRecordSource:
    n_samples = int(round(sample_rate * duration_s))
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False, dtype=np.float32)
    records = []
    for idx in range(num_examples):
        freq = 220.0 + idx * 110.0
        wf = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)[:, None]
        records.append(
            {
                "waveform": wf,
                "sample_rate": np.int32(sample_rate),
                "duration": np.float32(duration_s),
                "label": np.int64(idx % 10),
                "metadata": {
                    "example_id": f"aud-{idx:03d}",
                    "device": f"mic-{idx}",
                    "quality": np.float32(idx + 1),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="parity-acoustic")


def _vision_spec() -> VisionClassificationSpec:
    return VisionClassificationSpec.from_preset("cifar10").replace(
        image_size=32,
        val_resize_size=None,
        num_classes=4,
    )


def _acoustic_spec() -> AudioPreset:
    return AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")


def _text_source(num_examples: int = 5) -> InMemoryRecordSource:
    records = []
    for idx in range(num_examples):
        records.append(
            {
                "text": f"hello world tok{idx} tok{idx + 1} tok{idx + 2} tok{idx + 3} tok{idx + 4}",
                "label": np.int64(idx % 4),
                "metadata": {
                    "example_id": f"txt-{idx:03d}",
                    "device": f"doc-{idx}",
                    "quality": np.float32(idx + 1),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="parity-text")


def _multimodal_source(num_examples: int = 5) -> InMemoryRecordSource:
    records = []
    for idx in range(num_examples):
        img = (
            ((np.arange(32 * 32 * 3, dtype=np.int32) + idx * 19) % 256)
            .astype(np.uint8)
            .reshape(32, 32, 3)
        )
        records.append(
            {
                "image": img,
                "text": f"hello world tok{idx} tok{idx + 1} tok{idx + 2} tok{idx + 3}",
                "label": np.int64(idx % 4),
                "metadata": {
                    "example_id": f"mm-{idx:03d}",
                    "device": f"pair-{idx}",
                    "quality": np.float32(idx + 1),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="parity-multimodal")


def _text_spec(tok_path: Path, *, random_window: bool = False) -> TextSpec:
    return TextSpec(
        tokenizer=TokenizerConfig.from_file(tok_path),
        max_length=8,
        train_truncation="random_window" if random_window else "head",
        num_classes=4,
    )


def _multimodal_spec(tok_path: Path) -> VisionTextSpec:
    return VisionTextSpec(
        vision=VisionClassificationSpec(
            image_size=32,
            val_resize_size=None,
            augment_type="none",
            labeled=False,
        ),
        text=TextSpec(
            tokenizer=TokenizerConfig.from_file(tok_path),
            max_length=8,
            train_truncation="random_window",
            labeled=False,
        ),
        labeled=True,
        num_classes=4,
    )


def _modality_fixture(
    modality: str, tmp_path: Path, *, num_examples: int = 5
) -> tuple[InMemoryRecordSource, Any, str]:
    if modality == "vision":
        return _vision_source(num_examples), _vision_spec(), "image"
    if modality == "acoustic":
        return _acoustic_source(num_examples), _acoustic_spec(), "features"
    tok_path = build_synthetic_tokenizer_file(tmp_path / f"tok_{modality}")
    if modality == "text":
        return (
            _text_source(num_examples),
            _text_spec(tok_path, random_window=True),
            "input_ids",
        )
    return _multimodal_source(num_examples), _multimodal_spec(tok_path), "input_ids"


@pytest.mark.parametrize("modality", ["vision", "acoustic", "text", "multimodal"])
def test_both_modalities_metadata_modes_padding_mask_and_deterministic_eval(
    modality: str, tmp_path: Path
) -> None:
    source, spec, output_key = _modality_fixture(modality, tmp_path, num_examples=3)
    topo = TopologySpec()

    # numeric_only keeps numeric metadata, omits strings, and runs on iter_ready
    num_opts = LoaderOptions(
        global_batch_size=2,
        mode="eval",
        seed=7,
        num_workers=0,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )
    b1 = xylax.load(source, spec, loader_options=num_opts, topology=topo)
    b2 = xylax.load(source, spec, loader_options=num_opts, topology=topo)
    assert b1.cardinality == b2.cardinality == 2
    with b1.iter_ready(prefetch=0) as it1, b2.iter_ready(prefetch=0) as it2:
        batches1 = list(it1)
        batches2 = list(it2)

    assert len(batches1) == 2
    assert "quality" in batches1[0]["metadata"]
    assert "device" not in batches1[0]["metadata"]
    np.testing.assert_array_equal(
        np.asarray(batches1[-1]["padding_mask"]), [True, False]
    )
    for left, right in zip(batches1, batches2, strict=True):
        np.testing.assert_array_equal(
            np.asarray(left[output_key]), np.asarray(right[output_key])
        )

    # none strips source metadata on host and device (device label ops may only attach hard_label)
    none_bundle = xylax.load(
        source,
        spec,
        loader_options=num_opts.replace(metadata_mode="none"),
        topology=topo,
    )
    with none_bundle.iter_host() as it:
        assert "metadata" not in next(it)
    with none_bundle.iter_device(prefetch=0) as it:
        assert "metadata" not in next(it)
    with none_bundle.iter_ready(prefetch=0) as it:
        ready_meta = next(it).get("metadata", {})
        assert "quality" not in ready_meta
        assert "device" not in ready_meta

    # full preserves strings on iter_host and rejects iter_device/iter_ready
    full_bundle = xylax.load(
        source,
        spec,
        loader_options=num_opts.replace(metadata_mode="full"),
        topology=topo,
    )
    with full_bundle.iter_host() as it:
        host_batch = next(it)
    assert "device" in host_batch["metadata"]
    with pytest.raises(ValueError, match="metadata_mode='full'"):
        full_bundle.iter_device(prefetch=0)
    with pytest.raises(ValueError, match="metadata_mode='full'"):
        full_bundle.iter_ready(prefetch=0)


@pytest.mark.parametrize("method", ["iter_device", "iter_ready"])
@pytest.mark.parametrize(
    ("prefetch_kwargs", "expect_background_thread"),
    [({}, False), ({"prefetch": 2}, True)],
    ids=["default", "explicit_prefetch_2"],
)
def test_num_workers_zero_reads_records_on_consumer_thread_by_default(
    method: str,
    prefetch_kwargs: dict[str, int],
    expect_background_thread: bool,
) -> None:
    reader_threads: list[threading.Thread] = []

    class _ThreadRecordingSource(InMemoryRecordSource):
        def __getitem__(self, index: int) -> dict[str, Any]:
            reader_threads.append(threading.current_thread())
            return super().__getitem__(index)

    base = _vision_source(4)
    source = _ThreadRecordingSource(records=base.records, name=base.name)
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=0, num_workers=0)
    bundle = xylax.load(
        source, _vision_spec(), loader_options=opts, topology=TopologySpec()
    )

    with getattr(bundle, method)(**prefetch_kwargs) as it:
        batches = [next(it)]
        alive_names = {t.name for t in threading.enumerate()}
        batches.extend(it)

    assert len(batches) == 2
    assert reader_threads
    if expect_background_thread:
        assert {t.name for t in reader_threads} == {"xylax-device-prefetch"}
    else:
        assert "xylax-device-prefetch" not in alive_names
        assert set(reader_threads) == {threading.current_thread()}


def test_both_modalities_have_registry_and_corruption_apis() -> None:
    assert DATASET_REGISTRY.has("cifar10")
    assert DATASET_REGISTRY.has("dcase2025_task1")
    assert PRESET_REGISTRY.has("cifar10")
    assert PRESET_REGISTRY.has("dcase2025_task1_efficientat_32k_1s")
    assert "noise" in list_corruptions()
    assert "additive_white_noise" in list_audio_corruptions()
    assert len(VISION_CORRUPTION_REGISTRY) > 0
    assert len(ACOUSTIC_CORRUPTION_REGISTRY) > 0

    topo = TopologySpec()
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=0, num_workers=0)

    vis_bundle = xylax.create_corruption_datasets(
        "vision",
        _vision_source(3),
        _vision_spec(),
        corruption_types="noise",
        severity=1,
        loader_options=opts,
        topology=topo,
    )
    aud_bundle = xylax.create_corruption_datasets(
        "acoustic",
        _acoustic_source(3),
        _acoustic_spec(),
        corruption_types="identity",
        severity=1,
        loader_options=opts,
        topology=topo,
    )
    assert isinstance(vis_bundle, PipelineBundle)
    assert isinstance(aud_bundle, PipelineBundle)
    assert vis_bundle.cardinality == aud_bundle.cardinality == 2
    with (
        vis_bundle.iter_ready(prefetch=0) as vit,
        aud_bundle.iter_ready(prefetch=0) as ait,
    ):
        v_batches = list(vit)
        a_batches = list(ait)
    np.testing.assert_array_equal(
        np.asarray(v_batches[-1]["padding_mask"]), [True, False]
    )
    np.testing.assert_array_equal(
        np.asarray(a_batches[-1]["padding_mask"]), [True, False]
    )


def test_cross_modal_auto_gated_stage_typed_cache_cutpoints(tmp_path: Path) -> None:
    topo = TopologySpec()
    eval_opts = LoaderOptions(global_batch_size=2, mode="eval", seed=0, num_workers=0)
    train_opts = LoaderOptions(
        global_batch_size=2, mode="train", seed=3, num_workers=0, drop_remainder=False
    )

    # Vision: deterministic eval -> host_ready; stochastic train -> host_preprocessed
    vis_src = _vision_source(4)
    vis_spec = _vision_spec()
    vis_eval_cached = xylax.load(
        vis_src,
        vis_spec,
        loader_options=eval_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "vis_eval", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert vis_eval_cached.config.to_dict()["cache"]["cutpoint"] == "host_ready"

    vis_train_cached = xylax.load(
        vis_src,
        vis_spec,
        loader_options=train_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "vis_train", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert vis_train_cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"

    with pytest.raises(CacheError) as vis_stoch_err:
        xylax.load(
            vis_src,
            vis_spec,
            loader_options=train_opts,
            topology=topo,
            cache=CachePolicy(
                tmp_path / "vis_blocked",
                cutpoint="host_ready",
                max_bytes=32 * 1024 * 1024,
                max_examples=100,
            ),
        )
    assert vis_stoch_err.value.code == "stochastic_upstream"

    # Acoustic: deterministic eval spectrogram -> device_frontend
    aud_src = _acoustic_source(4)
    aud_spec = _acoustic_spec()
    aud_eval_cached = xylax.load(
        aud_src,
        aud_spec,
        loader_options=eval_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "aud_eval", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert aud_eval_cached.config.to_dict()["cache"]["cutpoint"] == "device_frontend"
    with aud_eval_cached.iter_ready(prefetch=0) as it:
        assert len(list(it)) == 2

    # Text: Path A deterministic eval -> host_ready; Path B stochastic train -> host_preprocessed
    tok_path = build_synthetic_tokenizer_file(tmp_path / "tok_cache")
    txt_src = _text_source(4)
    txt_spec = _text_spec(tok_path, random_window=True)
    txt_eval_cached = xylax.load(
        txt_src,
        txt_spec,
        loader_options=eval_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "txt_eval", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert txt_eval_cached.config.to_dict()["cache"]["cutpoint"] == "host_ready"

    txt_train_cached = xylax.load(
        txt_src,
        txt_spec,
        loader_options=train_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "txt_train", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert txt_train_cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"
    with pytest.raises(CacheError) as txt_stoch_err:
        xylax.load(
            txt_src,
            txt_spec,
            loader_options=train_opts,
            topology=topo,
            cache=CachePolicy(
                tmp_path / "txt_blocked",
                cutpoint="host_ready",
                max_bytes=32 * 1024 * 1024,
                max_examples=100,
            ),
        )
    assert txt_stoch_err.value.code == "stochastic_upstream"

    # Multimodal: deterministic eval -> host_ready; stochastic train -> host_preprocessed
    mm_src = _multimodal_source(4)
    mm_spec = _multimodal_spec(tok_path)
    mm_eval_cached = xylax.load(
        mm_src,
        mm_spec,
        loader_options=eval_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "mm_eval", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert mm_eval_cached.config.to_dict()["cache"]["cutpoint"] == "host_ready"
    mm_train_cached = xylax.load(
        mm_src,
        mm_spec,
        loader_options=train_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "mm_train", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert mm_train_cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"


def test_cross_modal_metadata_sidecar_view_records(tmp_path: Path) -> None:
    topo = TopologySpec()
    opts = LoaderOptions(
        global_batch_size=2,
        mode="eval",
        seed=5,
        num_workers=0,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )

    vis_path = tmp_path / "vision_views.jsonl"
    vis_sidecar = MetadataSidecar(path=vis_path, policy="create")
    vis_bundle = create_minic_datasets(
        _vision_source(3),
        _vision_spec(),
        corruption_types="blur",
        severity=2,
        loader_options=opts,
        topology=topo,
        sidecar=vis_sidecar,
    )
    with vis_bundle.iter_ready(prefetch=0) as it:
        _ = list(it)
    vis_reloaded = MetadataSidecar.read_jsonl(os.fspath(vis_path))
    assert len(vis_reloaded.records) == 3
    assert len(vis_reloaded.view_records) == 3
    assert stable_int64_hash("vis-000") in vis_reloaded.records

    aud_path = tmp_path / "acoustic_views.jsonl"
    aud_sidecar = MetadataSidecar(path=aud_path, policy="create")
    aud_bundle = create_audio_corruption_datasets(
        _acoustic_source(3),
        _acoustic_spec(),
        corruption_types="additive_white_noise",
        severity=2,
        loader_options=opts,
        topology=topo,
        sidecar=aud_sidecar,
    )
    with aud_bundle.iter_ready(prefetch=0) as it:
        _ = list(it)
    aud_reloaded = MetadataSidecar.read_jsonl(os.fspath(aud_path))
    assert len(aud_reloaded.records) == 3
    assert len(aud_reloaded.view_records) == 3
    assert stable_int64_hash("aud-000") in aud_reloaded.records


@pytest.mark.parametrize("modality", ["vision", "acoustic", "text", "multimodal"])
def test_cross_modal_replay_state_v2_resume_parity(
    modality: str, tmp_path: Path
) -> None:
    source, spec, output_key = _modality_fixture(modality, tmp_path, num_examples=5)
    topo = TopologySpec()
    opts = LoaderOptions(
        global_batch_size=2,
        mode="train",
        seed=13,
        num_workers=0,
        drop_remainder=False,
    )

    full = xylax.load_replay_epoch(
        source, spec, loader_options=opts, epoch=1, topology=topo
    )
    assert full.state.schema == REPLAY_SCHEMA
    assert full.remaining_batches == 3
    assert full.remaining_examples == 5
    expected = jitted_ready_batches(full.bundle)

    saved = ReplayState.from_json(full.state.with_next_batch(1).to_json())
    resumed = xylax.load_replay_epoch(
        source, spec, loader_options=opts, epoch=1, state=saved, topology=topo
    )
    assert resumed.remaining_batches == 2
    assert resumed.remaining_examples == 3
    actual = jitted_ready_batches(resumed.bundle)

    for res_b, exp_b in zip(actual, expected[1:], strict=True):
        np.testing.assert_array_equal(
            np.asarray(res_b[output_key]), np.asarray(exp_b[output_key])
        )
        np.testing.assert_array_equal(
            np.asarray(res_b["global_record_index"]),
            np.asarray(exp_b["global_record_index"]),
        )


@pytest.mark.parametrize("modality", ["vision", "acoustic", "text", "multimodal"])
def test_cross_modal_single_xla_compilation_across_batches_and_sentinel_tail(
    modality: str, tmp_path: Path
) -> None:
    """All four modality DeviceStages compile exactly once across full and sentinel-padded tail batches."""
    source, base_spec, output_key = _modality_fixture(
        modality, tmp_path, num_examples=5
    )
    spec = (
        base_spec.replace(mixup_alpha=0.8)
        if modality == "vision"
        else base_spec.replace(one_hot_labels=True)
        if modality in ("text", "multimodal")
        else base_spec
    )
    topo = TopologySpec()

    # 5 examples with global_batch_size=2 -> 3 batches: [True, True], [True, True], [True, False].
    for mode in ("eval", "train"):
        opts = LoaderOptions(
            global_batch_size=2,
            mode=mode,
            seed=11,
            num_workers=0,
            drop_remainder=False,
        )
        bundle = xylax.load(source, spec, loader_options=opts, topology=topo)
        assert bundle.cardinality == 3
        key = bundle.run_key if bundle.device_transform.is_stochastic else None

        jitted = jax.jit(bundle.device_transform)
        with bundle.iter_device(prefetch=1, epoch=0) as dev_it:
            dev_batches = list(dev_it)
        assert len(dev_batches) == 3
        np.testing.assert_array_equal(
            np.asarray(dev_batches[-1]["padding_mask"]), [True, False]
        )
        for dev_batch in dev_batches:
            assert jitted(dev_batch, key)[output_key].shape[0] == 2
        assert jitted._cache_size() == 1, f"{modality} {mode} recompiled"


@pytest.mark.parametrize("modality", ["vision", "acoustic", "text", "multimodal"])
def test_cross_modal_non_corruption_metadata_sidecar_parity(
    modality: str, tmp_path: Path
) -> None:
    source, spec, _ = _modality_fixture(modality, tmp_path, num_examples=3)
    sidecar_path = tmp_path / f"{modality}_sidecar.jsonl"
    sidecar = MetadataSidecar(path=sidecar_path, policy="create")
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            seed=5,
            num_workers=0,
            drop_remainder=False,
        ),
        topology=TopologySpec(),
        sidecar=sidecar,
    )
    with bundle.iter_ready(prefetch=0) as it:
        _ = list(it)
    reloaded = MetadataSidecar.read_jsonl(os.fspath(sidecar_path))
    assert len(reloaded.records) == 3


def test_cross_modal_four_device_sharding_parity(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    if not require_4_devices(request):
        return

    for modality in ("vision", "acoustic", "text", "multimodal"):
        source, spec, output_key = _modality_fixture(modality, tmp_path, num_examples=8)
        for _label, batch_sharding, data_shards in data_parallel_shardings():
            bundle = xylax.load(
                source,
                spec,
                loader_options=LoaderOptions(
                    global_batch_size=8, mode="eval", num_workers=0
                ),
                topology=TopologySpec(data_shards=data_shards),
            )
            with bundle.iter_ready(sharding=batch_sharding, prefetch=0) as it:
                batch = next(iter(it))
            assert isinstance(batch[output_key], jax.Array)
            assert batch[output_key].sharding == batch_sharding


def test_empty_resolved_artifacts_omitted_and_wrapper_compile_preserves_corruptions(
    tmp_path: Path,
) -> None:
    topo = TopologySpec()
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=0, num_workers=0)

    # Empty resolved_artifacts omitted from ExecutedConfig on vision/acoustic
    vis_spec = _vision_spec()
    vis_bundle = xylax.load(
        _vision_source(2), vis_spec, loader_options=opts, topology=topo
    )
    assert "resolved_artifacts" not in vis_bundle.config.to_dict()["pipeline"]
    assert "[Artifacts]" not in vis_bundle.describe()

    # DecodeVisionImage upstream host descriptor stays path- and artifact-free
    vis_plan = vis_spec.compile("eval")
    upstream_json = describe_upstream_host_plan(vis_plan, "host_preprocessed")
    assert "DecodeVisionImage" in upstream_json
    assert "resolved_artifacts" not in upstream_json

    # Non-empty resolved_artifacts present on tokenized text/multimodal
    tok_path = build_synthetic_tokenizer_file(tmp_path / "tok")
    txt_bundle = xylax.load(
        _text_source(2),
        _text_spec(tok_path),
        loader_options=opts,
        topology=topo,
    )
    assert "tokenizer" in txt_bundle.config.to_dict()["pipeline"]["resolved_artifacts"]
    assert "[Artifacts]" in txt_bundle.describe()

    # Corrupted wrappers preserve corruption transforms under compile_with_artifacts
    vis_corr = CorruptedVisionSpec(
        base_spec=vis_spec,
        corruption_name="blur",
        corruption_version="2.0.0",
        corruption_identity="blur@2.0.0",
        severity=1,
    )
    vis_corr_plan = vis_corr.compile_with_artifacts(
        "eval", artifacts=vis_corr.resolve_artifacts()
    )
    assert any("Corrupt" in type(op).__name__ for op in vis_corr_plan.host.augment)

    aud_corr = CorruptedAudioSpec(
        base_spec=_acoustic_spec(), corruption_name="clipping", severity=1
    )
    aud_corr_plan = aud_corr.compile_with_artifacts(
        "eval", artifacts=aud_corr.resolve_artifacts()
    )
    assert any("Corrupt" in type(op).__name__ for op in aud_corr_plan.host.augment)
