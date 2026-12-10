"""Offline tests for ``VisionTextSpec``, multimodal presets, plan merging, caching, and 4-device sharding."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
from PIL import Image
import pytest

from sharding_harness import data_parallel_shardings, require_4_devices
from text._helpers import build_synthetic_tokenizer_file
import xylax
from xylax.core.cache import CachePolicy
from xylax.core.protocols import ArraySpec, BatchSchema
from xylax.core.registry import PRESET_REGISTRY
from xylax.core.specs import LoaderOptions, SelectInputKeys, TopologySpec
import xylax.multimodal
from xylax.multimodal.specs import VisionTextSpec, _merge_batch_schemas
from xylax.sources import from_records
import xylax.text
from xylax.text.specs import TextSpec, TokenizerConfig
import xylax.vision
from xylax.vision.specs import EvalViewConfig, VisionClassificationSpec

PINNED_MULTIMODAL_PRESET_HASHES: dict[str, str] = {
    "multimodal_fusion_224": "055541f214d3c2ce5c669ede54d0dfa96830bf944ddfbc6d77d56a3a5adaddd2",
    "clip_224": "aa4e115101598415431dacc2a676e7908f0a7571122ccb45f206114904e82837",
    "siglip2_224": "891558937c3193e5ef65ad8df0f4e00b644cdec58dc4dfb2c491ad0e1746d3b0",
    "biomedclip_224": "0b3638c59802382a1a912507193c68aef468e2bf81134e69b5f354529696582b",
}


def _make_rgb_image(path: Path, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 32), color=color)
    img.save(path, format="JPEG")
    return str(path)


def test_multimodal_presets_pinned_hashes_json_roundtrip_and_with_tokenizer(
    tmp_path: Path,
) -> None:
    registered = {
        name: spec
        for name, spec in PRESET_REGISTRY.items()
        if isinstance(spec, VisionTextSpec)
    }
    assert set(registered) == set(PINNED_MULTIMODAL_PRESET_HASHES)
    for name, expected_hash in PINNED_MULTIMODAL_PRESET_HASHES.items():
        spec = registered[name]
        assert spec.preset_hash() == expected_hash
        roundtripped = VisionTextSpec.from_json(spec.to_json())
        assert roundtripped == spec
        assert roundtripped.preset_hash() == expected_hash

    fusion = registered["multimodal_fusion_224"]
    with pytest.raises(ValueError, match=r"with_tokenizer"):
        fusion.resolve_artifacts()
    with pytest.raises(ValueError, match=r"with_tokenizer"):
        fusion.compile("eval")

    tok_path = build_synthetic_tokenizer_file(tmp_path)
    bound = fusion.with_tokenizer(TokenizerConfig.from_file(tok_path))
    assert bound.text.tokenizer == TokenizerConfig.from_file(tok_path)
    assert bound.vision == fusion.vision
    versions = bound.backend_versions()
    assert "tokenizers" in versions


def test_from_branches_resets_unimodal_settings_and_rejects_invalid_branches() -> None:
    # From preset names
    composed = VisionTextSpec.from_branches(
        "transfer_224",
        "text_multilabel_512",
        labeled=True,
        label_mode="multi_label",
        num_classes=23,
    )
    assert composed.vision.labeled is False
    assert composed.vision.num_classes is None
    assert composed.text.labeled is False
    assert composed.text.label_mode == "single_label"
    assert composed.text.multi_label_encoding == "indices"
    assert composed.label_mode == "multi_label"
    assert composed.num_classes == 23

    # Resets multi_hot, mixup, num_repeats, smoothing, etc.
    dirty_vision = VisionClassificationSpec(
        image_size=32,
        labeled=True,
        num_classes=10,
        mixup_alpha=0.4,
        cutmix_alpha=0.4,
        label_smoothing=0.1,
        one_hot_labels=True,
        bce_target=True,
        augment_eval=True,
        num_repeats=2,
    )
    dirty_text = TextSpec(
        tokenizer=TokenizerConfig.pretokenized(),
        max_length=16,
        labeled=True,
        label_mode="multi_label",
        multi_label_encoding="multi_hot",
        num_classes=5,
        one_hot_labels=False,
    )
    cleaned = VisionTextSpec.from_branches(dirty_vision, dirty_text, labeled=False)
    assert cleaned.vision.labeled is False
    assert cleaned.vision.mixup_alpha == 0.0
    assert cleaned.vision.num_repeats == 1
    assert cleaned.text.multi_label_encoding == "indices"
    assert cleaned.text.num_classes is None

    # Direct construction rejects dirty branches
    with pytest.raises(ValueError, match="vision must have labeled=False"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=True), text=TextSpec(labeled=False)
        )
    with pytest.raises(ValueError, match="vision must have num_classes=None"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=False, num_classes=10),
            text=TextSpec(labeled=False),
        )
    with pytest.raises(ValueError, match="mixup_alpha"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=False, mixup_alpha=0.2),
            text=TextSpec(labeled=False),
        )
    with pytest.raises(ValueError, match="num_repeats"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=False, num_repeats=2),
            text=TextSpec(labeled=False),
        )
    with pytest.raises(ValueError, match="multi-view"):
        VisionTextSpec(
            vision=VisionClassificationSpec(
                labeled=False,
                eval_view_config=EvalViewConfig(mode="multi_crop", num_crops=5),
            ),
            text=TextSpec(labeled=False),
        )
    with pytest.raises(ValueError, match="text must have labeled=False"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=False),
            text=TextSpec(labeled=True),
        )
    with pytest.raises(ValueError, match="text must have num_classes=None"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=False),
            text=TextSpec(labeled=False, num_classes=3),
        )
    with pytest.raises(ValueError, match="label_mode"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=False),
            text=TextSpec(
                labeled=False,
                label_mode="multi_label",
                multi_label_encoding="multi_hot",
            ),
        )
    with pytest.raises(ValueError, match="one_hot_labels"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=False),
            text=TextSpec(labeled=False, one_hot_labels=True),
        )
    with pytest.raises(ValueError, match="label_smoothing"):
        VisionTextSpec(
            vision=VisionClassificationSpec(labeled=False),
            text=TextSpec(labeled=False, label_smoothing=0.1),
        )


def test_plan_merge_cutpoints_eval_view_metadata_and_schema_collision(
    tmp_path: Path,
) -> None:
    tok_path = build_synthetic_tokenizer_file(tmp_path)
    single_view_cfg = EvalViewConfig(
        mode="center_crop", num_crops=1, include_flip=False
    )
    spec = VisionTextSpec(
        vision=VisionClassificationSpec(
            image_size=32,
            val_resize_size=36,
            augment_type="none",
            labeled=False,
            eval_view_config=single_view_cfg,
        ),
        text=TextSpec(
            tokenizer=TokenizerConfig.from_file(tok_path),
            max_length=12,
            train_truncation="random_window",
            emit_token_type_ids=True,
            labeled=False,
        ),
        labeled=True,
        num_classes=4,
        one_hot_labels=True,
    )

    # Full eval plan preserves view_descriptors and nested view_metadata leaf schema
    eval_plan = spec.compile("eval")
    assert len(eval_plan.view_descriptors) == 1
    assert eval_plan.resolved_artifacts["tokenizer"]["kind"] == "file"
    assert eval_plan.layout is None
    assert eval_plan.num_repeats == 1
    sel = eval_plan.host.preprocess[0]
    assert isinstance(sel, SelectInputKeys)
    assert sel.accepted_keys == ("image", "label", "metadata", "path", "text")
    assert ("image", "path") in eval_plan.host.required_input_keys
    assert ("text",) in eval_plan.host.required_input_keys
    assert ("label",) in eval_plan.host.required_input_keys
    host_leaf_paths = {p for p, _ in eval_plan.host_schema.to_leaves()}
    assert ("image",) in host_leaf_paths
    assert ("input_ids",) in host_leaf_paths
    assert ("token_type_ids",) in host_leaf_paths
    assert ("label",) in host_leaf_paths
    assert any(p[0] == "view_metadata" for p in host_leaf_paths)
    # Device label converted to float32[B, 4] via PrepareLabelsOp
    assert eval_plan.device_schema.fields["label"] == ArraySpec((None, 4), "float32")

    # Train cutpoints preserve text scratch requirements alongside ("image",) and ("label",)
    art = spec.resolve_artifacts()
    tail_pre = spec.compile_with_artifacts(
        "train", artifacts=art, start_cutpoint="host_preprocessed"
    )
    assert tail_pre.host.preprocess == ()
    assert len(tail_pre.host.augment) >= 1
    assert tail_pre.host.required_input_keys == (
        ("image",),
        ("_token_ids",),
        ("label",),
    )

    tail_ready = spec.compile_with_artifacts(
        "train", artifacts=art, start_cutpoint="host_ready"
    )
    assert tail_ready.host.preprocess == ()
    assert tail_ready.host.augment == ()
    assert tail_ready.host.required_input_keys == ()

    # Non-coordinate leaf collision fails closed
    s1 = BatchSchema({"image": ArraySpec((None, 32, 32, 3), "uint8")})
    s2 = BatchSchema({"image": ArraySpec((None, 12), "int32")})
    with pytest.raises(ValueError, match="collision"):
        _merge_batch_schemas(s1, s2, label_spec=None)


def test_multimodal_end_to_end_caching_cutpoints(tmp_path: Path) -> None:
    tok_path = build_synthetic_tokenizer_file(tmp_path / "tok")
    records = [
        {
            "image": _make_rgb_image(
                tmp_path / "imgs" / f"img_{i}.jpg", (i * 40, 80, 120)
            ),
            "text": [f"hello world tok{i}", f"cat dog tok{i + 10}"],
            "label": [i % 3],
        }
        for i in range(4)
    ]
    source = from_records(
        records,
        path_columns=("image",),
        base_dir=tmp_path,
        dataset_name="mm_cache",
        split="train",
    )
    spec = VisionTextSpec(
        vision=VisionClassificationSpec(
            image_size=32,
            val_resize_size=32,
            augment_type="none",
            labeled=False,
        ),
        text=TextSpec(
            tokenizer=TokenizerConfig.from_file(tok_path),
            max_length=10,
            multi_text_policy="random_train_first_eval",
            labeled=False,
        ),
        labeled=True,
        label_mode="multi_label",
        num_classes=3,
    )

    for cutpoint in ("host_preprocessed", "host_ready"):
        policy = CachePolicy(
            path=tmp_path / f"cache_{cutpoint}",
            cutpoint=cutpoint,  # type: ignore[arg-type]
            max_bytes=32 * 1024 * 1024,
            max_examples=100,
            allow_stochastic_freeze=(cutpoint == "host_ready"),
        )
        opts = LoaderOptions(global_batch_size=2, mode="train", num_workers=0, seed=11)
        b_write = xylax.load(
            source,
            spec,
            loader_options=opts,
            topology=TopologySpec(data_shards=1),
            cache=policy,
        )
        b_hit = xylax.load(
            source,
            spec,
            loader_options=opts,
            topology=TopologySpec(data_shards=1),
            cache=policy,
        )
        with b_write.iter_ready() as it1:
            batch1 = next(iter(it1))
        with b_hit.iter_ready() as it2:
            batch2 = next(iter(it2))
        assert batch1["image"].shape == (2, 3, 32, 32)
        assert batch1["input_ids"].shape == (2, 10)
        assert batch1["attention_mask"].shape == (2, 10)
        assert batch1["label"].shape == (2, 3)
        np.testing.assert_array_equal(
            np.asarray(batch1["input_ids"]), np.asarray(batch2["input_ids"])
        )
        np.testing.assert_allclose(
            np.asarray(batch1["image"]), np.asarray(batch2["image"])
        )


def test_multimodal_four_device_sharding(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    if not require_4_devices(request):
        return

    tok_path = build_synthetic_tokenizer_file(tmp_path / "tok")
    records = [
        {
            "image": _make_rgb_image(
                tmp_path / "imgs" / f"s_{i}.jpg", (i * 25, 40, 200)
            ),
            "text": f"hello world tok{i}",
            "label": i % 4,
        }
        for i in range(8)
    ]
    source = from_records(
        records,
        path_columns=("image",),
        base_dir=tmp_path,
        dataset_name="mm_shard",
        split="eval",
    )
    spec = VisionTextSpec(
        vision=VisionClassificationSpec(
            image_size=32,
            val_resize_size=32,
            augment_type="none",
            labeled=False,
        ),
        text=TextSpec(
            tokenizer=TokenizerConfig.from_file(tok_path),
            max_length=12,
            labeled=False,
        ),
        labeled=True,
        num_classes=4,
        one_hot_labels=True,
    )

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
        assert batch["image"].shape == (8, 3, 32, 32)
        assert batch["input_ids"].shape == (8, 12)
        assert batch["attention_mask"].shape == (8, 12)
        assert batch["label"].shape == (8, 4)
        for key in ("image", "input_ids", "attention_mask", "label"):
            assert isinstance(batch[key], jax.Array)
            assert batch[key].sharding == batch_sharding
