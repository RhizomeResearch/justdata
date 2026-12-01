"""Cross-modal parity tests for vision and acoustic v2 pipelines, caching, sharding, sidecars, and replay."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import threading
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

import justdata
import justdata.acoustic  # noqa: F401
from justdata.acoustic.configs import AudioPreset
from justdata.acoustic.corruptions import (
    create_audio_corruption_datasets,
    list_audio_corruptions,
)
from justdata.acoustic.device.augment.batch import AudioMixup, WavMix
from justdata.core.cache import CacheError, CachePolicy
from justdata.core.metadata import MetadataSidecar, stable_int64_hash
from justdata.core.registry import (
    ACOUSTIC_CORRUPTION_REGISTRY,
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    VISION_CORRUPTION_REGISTRY,
)
from justdata.core.replay import REPLAY_SCHEMA_V2, ReplayError, ReplayState
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import PipelineBundle
import justdata.vision  # noqa: F401
from justdata.vision.device.mixing import MixupCutMixOp
from justdata.vision.host.corruptions import list_corruptions
from justdata.vision.minic import create_minic_datasets
from justdata.vision.specs import VisionClassificationSpec
from loader_harness import InMemoryRecordSource
from sharding_harness import assert_zero_collectives, require_4_devices

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def _iter_imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=os.fspath(path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module)
    return mods


def test_acyclic_justdata_jax_to_core_firewall() -> None:
    """Dependency DAG is strictly acyclic: core never imports jax/modalities; jax never imports modalities."""
    core_dir = REPO_ROOT / "src" / "justdata" / "core"
    jax_dir = REPO_ROOT / "src" / "justdata" / "jax"

    for path in sorted(core_dir.rglob("*.py")):
        mods = _iter_imported_modules(path)
        forbidden = [
            m
            for m in mods
            if m.startswith(
                (
                    "justdata.jax",
                    "justdata.vision",
                    "justdata.acoustic",
                    "jax",
                    "jaxlib",
                )
            )
        ]
        assert not forbidden, f"{path} broke core acyclicity: {forbidden}"

    jax_imports_core = False
    for path in sorted(jax_dir.rglob("*.py")):
        mods = _iter_imported_modules(path)
        if any(m == "justdata.core" or m.startswith("justdata.core.") for m in mods):
            jax_imports_core = True
        modality_leaks = [
            m for m in mods if m.startswith(("justdata.vision", "justdata.acoustic"))
        ]
        assert not modality_leaks, (
            f"{path} illegally imports modality: {modality_leaks}"
        )
    assert jax_imports_core


def test_both_modalities_have_hashable_serializable_presets() -> None:
    specs = [_vision_spec(), _acoustic_spec()]
    for spec in specs:
        payload = json.loads(spec.to_json())
        assert payload
        digest = spec.preset_hash()
        assert isinstance(digest, str) and len(digest) == 64
        round_tripped = type(spec).from_json(spec.to_json())
        assert round_tripped == spec
        assert round_tripped.preset_hash() == digest


@pytest.mark.parametrize("modality", ["vision", "acoustic"])
def test_both_modalities_metadata_modes_padding_mask_and_deterministic_eval(
    modality: str,
) -> None:
    source = _vision_source(3) if modality == "vision" else _acoustic_source(3)
    spec = _vision_spec() if modality == "vision" else _acoustic_spec()
    output_key = "image" if modality == "vision" else "features"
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
    b1 = justdata.load(source, None, spec, loader_options=num_opts, topology=topo)
    b2 = justdata.load(source, None, spec, loader_options=num_opts, topology=topo)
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
    none_bundle = justdata.load(
        source,
        None,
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
    full_bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=num_opts.replace(metadata_mode="full"),
        topology=topo,
    )
    with full_bundle.iter_host() as it:
        host_batch = next(it)
    assert "device" in host_batch["metadata"]
    with pytest.raises(ValueError, match="metadata_mode='full'"):
        full_bundle.iter_device(prefetch=0)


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
    bundle = justdata.load(
        source, None, _vision_spec(), loader_options=opts, topology=TopologySpec()
    )

    with getattr(bundle, method)(**prefetch_kwargs) as it:
        batches = [next(it)]
        alive_names = {t.name for t in threading.enumerate()}
        batches.extend(it)

    assert len(batches) == 2
    assert reader_threads
    if expect_background_thread:
        assert {t.name for t in reader_threads} == {"justdata-device-prefetch"}
    else:
        assert "justdata-device-prefetch" not in alive_names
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

    vis_bundle = justdata.create_corruption_datasets(
        "vision",
        _vision_source(3),
        None,
        _vision_spec(),
        corruption_types="noise",
        severity=1,
        loader_options=opts,
        topology=topo,
    )
    aud_bundle = justdata.create_corruption_datasets(
        "acoustic",
        _acoustic_source(3),
        None,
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


def test_cross_modal_padding_mask_sharded_mixing_zero_collectives() -> None:
    """Both vision MixupCutMixOp and acoustic AudioMixup/WavMix respect [D, B_local] padding_mask with 0 collectives."""
    if not require_4_devices(
        __file__, "test_cross_modal_padding_mask_sharded_mixing_zero_collectives"
    ):
        return
    devices = np.array(jax.devices()[:4])
    d_shards = len(devices)
    mesh = Mesh(devices, ("data",))
    sharded = NamedSharding(mesh, P("data"))
    replicated = NamedSharding(mesh, P())

    b_local = 4
    g_batch = d_shards * b_local
    # Each shard gets mixed valid/padded rows: shard 2 gets 1 valid and shard 3 gets 0 valid.
    mask_per_shard: list[list[bool]] = []
    for s in range(d_shards):
        if s == 0:
            mask_per_shard.append([True, True, True, True])
        elif s == 1:
            mask_per_shard.append([True, False, True, False])
        elif s == 2:
            mask_per_shard.append([False, True, False, False])
        else:
            mask_per_shard.append([False, False, False, False])
    mask_np = np.array(mask_per_shard, dtype=bool).reshape(g_batch)
    rng = np.random.default_rng(17)
    key = jax.device_put(jax.random.key(42), replicated)

    def _put(arr: np.ndarray) -> jax.Array:
        return jax.device_put(jnp.asarray(arr), sharded)

    # 1. Vision MixupCutMixOp
    vis_img = rng.uniform(0.0, 1.0, size=(g_batch, 8, 8, 3)).astype(np.float32)
    vis_img[~mask_np] = np.nan
    vis_lbl = np.arange(g_batch, dtype=np.int32) % 4
    vis_batch = {
        "image": _put(vis_img),
        "label": _put(vis_lbl),
        "padding_mask": _put(mask_np),
        "epoch": jax.device_put(jnp.int32(0), replicated),
        "view": jax.device_put(jnp.int32(0), replicated),
        "batch_index": jax.device_put(jnp.int32(1), replicated),
    }
    vis_op = MixupCutMixOp(
        mixup_alpha=0.8,
        cutmix_alpha=0.0,
        mix_prob=1.0,
        num_classes=4,
        mixing_scope="per_device",
        data_shards=d_shards,
    )
    vis_compiled = jax.jit(lambda b, k: vis_op(b, k)).lower(vis_batch, key).compile()
    assert_zero_collectives(vis_compiled.as_text(), "vision MixupCutMixOp")
    vis_out = np.asarray(vis_compiled(vis_batch, key)["image"])
    assert not np.any(np.isnan(vis_out[mask_np]))

    # 2. Acoustic AudioMixup (spectrogram)
    aud_feat = rng.normal(size=(g_batch, 12, 16, 1)).astype(np.float32)
    aud_feat[~mask_np] = np.nan
    aud_lbl = np.arange(g_batch, dtype=np.int32) % 4
    aud_batch = {
        "features": _put(aud_feat),
        "label": _put(aud_lbl),
        "padding_mask": _put(mask_np),
        "epoch": jax.device_put(jnp.int32(0), replicated),
        "view": jax.device_put(jnp.int32(0), replicated),
        "batch_index": jax.device_put(jnp.int32(1), replicated),
    }
    aud_op = AudioMixup(
        alpha=0.8,
        prob=1.0,
        num_classes=4,
        mixing_scope="per_device",
        data_shards=d_shards,
    )
    aud_compiled = jax.jit(lambda b, k: aud_op(b, k)).lower(aud_batch, key).compile()
    assert_zero_collectives(aud_compiled.as_text(), "acoustic AudioMixup")
    aud_out = np.asarray(aud_compiled(aud_batch, key)["features"])
    assert not np.any(np.isnan(aud_out[mask_np]))

    # 3. Acoustic WavMix (pre-STFT waveform)
    wf = rng.normal(size=(g_batch, 64, 1)).astype(np.float32)
    wf[~mask_np] = np.nan
    wf_batch = {
        "waveform": _put(wf),
        "waveform_length": _put(np.full((g_batch,), 64, dtype=np.int32)),
        "label": _put(aud_lbl),
        "padding_mask": _put(mask_np),
        "epoch": jax.device_put(jnp.int32(0), replicated),
        "view": jax.device_put(jnp.int32(0), replicated),
        "batch_index": jax.device_put(jnp.int32(1), replicated),
    }
    wav_op = WavMix(
        alpha=0.8,
        prob=1.0,
        num_classes=4,
        mixing_scope="per_device",
        data_shards=d_shards,
    )
    wav_compiled = jax.jit(lambda b, k: wav_op(b, k)).lower(wf_batch, key).compile()
    assert_zero_collectives(wav_compiled.as_text(), "acoustic WavMix")
    wav_out = np.asarray(wav_compiled(wf_batch, key)["waveform"])
    assert not np.any(np.isnan(wav_out[mask_np]))


def test_cross_modal_auto_gated_stage_typed_cache_cutpoints(tmp_path: Path) -> None:
    topo = TopologySpec()
    eval_opts = LoaderOptions(global_batch_size=2, mode="eval", seed=0, num_workers=0)
    train_opts = LoaderOptions(
        global_batch_size=2, mode="train", seed=3, num_workers=0, drop_remainder=False
    )

    # Vision: deterministic eval -> host_ready; stochastic train -> host_preprocessed
    vis_src = _vision_source(4)
    vis_spec = _vision_spec()
    vis_eval_cached = justdata.load(
        vis_src,
        None,
        vis_spec,
        loader_options=eval_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "vis_eval", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert vis_eval_cached.config.to_dict()["cache"]["cutpoint"] == "host_ready"

    vis_train_cached = justdata.load(
        vis_src,
        None,
        vis_spec,
        loader_options=train_opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "vis_train", max_bytes=32 * 1024 * 1024, max_examples=100
        ),
    )
    assert vis_train_cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"

    with pytest.raises(CacheError) as vis_stoch_err:
        justdata.load(
            vis_src,
            None,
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
    aud_eval_cached = justdata.load(
        aud_src,
        None,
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
        None,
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
        None,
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


@pytest.mark.parametrize("modality", ["vision", "acoustic"])
def test_cross_modal_replay_state_v2_resume_parity(modality: str) -> None:
    source = _vision_source(5) if modality == "vision" else _acoustic_source(5)
    spec = _vision_spec() if modality == "vision" else _acoustic_spec()
    output_key = "image" if modality == "vision" else "features"
    topo = TopologySpec()
    opts = LoaderOptions(
        global_batch_size=2,
        mode="train",
        seed=13,
        num_workers=0,
        drop_remainder=False,
    )

    full = justdata.load_replay_epoch(
        source, None, spec, loader_options=opts, epoch=1, topology=topo
    )
    assert full.state.schema == REPLAY_SCHEMA_V2
    assert full.remaining_batches == 3
    assert full.remaining_examples == 5
    with full.bundle.iter_ready(prefetch=0) as it:
        expected = list(it)

    saved = ReplayState.from_json(full.state.with_next_batch(1).to_json())
    resumed = justdata.load_replay_epoch(
        source, None, spec, loader_options=opts, epoch=1, state=saved, topology=topo
    )
    assert resumed.remaining_batches == 2
    assert resumed.remaining_examples == 3
    with resumed.bundle.iter_ready(prefetch=0) as it:
        actual = list(it)

    for res_b, exp_b in zip(actual, expected[1:], strict=True):
        np.testing.assert_array_equal(
            np.asarray(res_b[output_key]), np.asarray(exp_b[output_key])
        )
        np.testing.assert_array_equal(
            np.asarray(res_b["global_record_index"]),
            np.asarray(exp_b["global_record_index"]),
        )

    with pytest.raises(ReplayError) as v1_err:
        ReplayState.from_dict({"schema": "justdata.replay.v1"})
    assert v1_err.value.reason == "unsupported_v1_format"


def test_docs_and_examples_cover_both_modalities() -> None:
    for path in (
        "docs/vision.md",
        "docs/acoustic.md",
        "docs/presets.md",
        "docs/golden_tests.md",
    ):
        assert (REPO_ROOT / path).is_file()

    example_pairs = (
        (
            "examples/vision/cifar10_classification.py",
            "examples/acoustic/dcase2025_efficientat.py",
        ),
        (
            "examples/vision/hf_vision_dataset.py",
            "examples/acoustic/hf_audio_dataset.py",
        ),
        (
            "examples/vision/compute_cifar_channel_stats.py",
            "examples/acoustic/compute_dcase_source_stats.py",
        ),
        (
            "examples/vision/create_minic_corruptions.py",
            "examples/acoustic/create_audio_corruptions.py",
        ),
    )
    for vision_example, acoustic_example in example_pairs:
        assert (REPO_ROOT / vision_example).is_file()
        assert (REPO_ROOT / acoustic_example).is_file()


@pytest.mark.parametrize("modality", ["vision", "acoustic"])
def test_cross_modal_single_xla_compilation_across_batches_and_sentinel_tail(
    modality: str,
) -> None:
    """Both vision and acoustic DeviceStage + iter_ready compile exactly once across full and sentinel-padded tail batches."""
    source = _vision_source(5) if modality == "vision" else _acoustic_source(5)
    if modality == "vision":
        spec = _vision_spec().replace(mixup_alpha=0.8)
        output_key = "image"
    else:
        spec = _acoustic_spec()
        output_key = "features"
    topo = TopologySpec()

    # 5 examples with global_batch_size=2 -> 3 batches: [True, True], [True, True], [True, False].
    for mode in ("eval", "train"):
        opts = LoaderOptions(
            global_batch_size=2,
            mode=mode,
            seed=11,
            num_workers=1,
            drop_remainder=False,
        )
        bundle = justdata.load(source, None, spec, loader_options=opts, topology=topo)
        assert bundle.cardinality == 3

        # 1. Explicit jax.jit(bundle.device_transform) compiles once with zero recompilations.
        trace_calls = {"count": 0}
        if bundle.device_transform.is_stochastic:

            @jax.jit
            def _traced_stoch(b: dict, k: jax.Array) -> dict:
                trace_calls["count"] += 1
                return bundle.device_transform(b, k)

            jitted_direct = jax.jit(bundle.device_transform)
            with bundle.iter_device(prefetch=1, epoch=0) as dev_it:
                dev_batches = list(dev_it)
            assert len(dev_batches) == 3
            np.testing.assert_array_equal(
                np.asarray(dev_batches[-1]["padding_mask"]), [True, False]
            )
            for dev_batch in dev_batches:
                out_a = _traced_stoch(dev_batch, bundle.run_key)
                out_b = jitted_direct(dev_batch, bundle.run_key)
                np.testing.assert_array_equal(
                    np.asarray(out_a[output_key]), np.asarray(out_b[output_key])
                )
        else:

            @jax.jit
            def _traced_det(b: dict) -> dict:
                trace_calls["count"] += 1
                return bundle.device_transform(b, None)

            jitted_direct = jax.jit(lambda b: bundle.device_transform(b, None))
            with bundle.iter_device(prefetch=1, epoch=0) as dev_it:
                dev_batches = list(dev_it)
            assert len(dev_batches) == 3
            np.testing.assert_array_equal(
                np.asarray(dev_batches[-1]["padding_mask"]), [True, False]
            )
            for dev_batch in dev_batches:
                out_a = _traced_det(dev_batch)
                out_b = jitted_direct(dev_batch)
                np.testing.assert_array_equal(
                    np.asarray(out_a[output_key]), np.asarray(out_b[output_key])
                )

        assert trace_calls["count"] == 1
        assert jitted_direct._cache_size() == 1

        # 2. bundle.iter_ready() compiles exactly once across full and sentinel-padded tail batches.
        with bundle.iter_ready(prefetch=1, epoch=0) as ready_it:
            assert ready_it.is_jitted is True
            ready_batches = list(ready_it)
            assert len(ready_batches) == 3
            np.testing.assert_array_equal(
                np.asarray(ready_batches[-1]["padding_mask"]), [True, False]
            )
            compiled_fn = (
                ready_it._compiled_with_key
                if ready_it._key is not None
                else ready_it._compiled
            )
            assert compiled_fn._cache_size() == 1
