"""Dense segmentation and panoptic graded preset contracts and photometry/padding invariants."""

from __future__ import annotations

import numpy as np
import pytest

import justdata
import justdata.vision  # noqa: F401
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.vision.host.geometry import (
    DenseGeometryConfig,
    PanopticGeometryConfig,
    replay_dense_geometry,
    replay_panoptic_geometry,
    sample_dense_geometry,
    sample_panoptic_geometry,
)
from justdata.vision.specs import (
    IMAGENET_NORM,
    PhotometricDistortionConfig,
    VisionSegmentationSpec,
)
from loader_harness import InMemoryRecordSource


PRESETS = {
    "segmentation_a3": ((0.8, 1.25), False),
    "segmentation_a2": ((0.5, 2.0), True),
    "segmentation_a1": ((0.1, 2.0), True),
}


def _semantic() -> dict[str, np.ndarray]:
    image = (
        (np.arange(4 * 6 * 3, dtype=np.uint32) * 3 % 256)
        .astype(np.uint8)
        .reshape(4, 6, 3)
    )
    mask = np.array(
        [
            [0, 0, 1, 1, 2, 2],
            [0, 0, 1, 1, 2, 2],
            [0, 0, 1, 1, 2, 2],
            [255, 0, 1, 1, 2, 2],
        ],
        dtype=np.int32,
    )
    return {"image": image, "mask": mask}


def _panoptic() -> dict[str, object]:
    sample = _semantic()
    return {
        "image": sample["image"],
        "panoptic_mask": np.where(sample["mask"] == 2, np.int64(16777217), np.int64(3)),
        "segments": {
            "segment_ids": np.array([3, 16777217], dtype=np.int64),
            "category_ids": np.array([1, 2], dtype=np.int32),
            "is_crowd": np.array([False, False], dtype=np.bool_),
            "valid_mask": np.array([True, True], dtype=np.bool_),
        },
    }


def test_fit_scale_has_explicit_anchor_and_preserves_large_ids() -> None:
    semantic = _semantic()
    panoptic = _panoptic()
    for factor, expected in ((1.0, [3, 4]), (2.0, [5, 8])):
        common = {
            "train_crop_size": 4,
            "train_resize_range": None,
            "train_scale_range": (factor, factor),
            "horizontal_flip_probability": 0.0,
            "patch_size": 1,
        }
        semantic_record = sample_dense_geometry(
            (4, 6),
            DenseGeometryConfig(class_values=(0, 1, 2), **common),
            is_training=True,
            seed=(1, 2),
        )
        panoptic_record = sample_panoptic_geometry(
            (4, 6),
            PanopticGeometryConfig(**common),
            void_value=0,
            is_training=True,
            seed=(1, 2),
        )
        np.testing.assert_array_equal(semantic_record["resized_size"], expected)
        np.testing.assert_array_equal(panoptic_record["resized_size"], expected)
        dense = replay_dense_geometry(semantic, semantic_record)
        pan = replay_panoptic_geometry(
            panoptic,
            panoptic_record,
            class_values=(1, 2),
            thing_class_values=(2,),
            void_value=0,
            max_segments=2,
        )
        assert dense["mask"].shape == pan["panoptic_mask"].shape == (4, 4)
        assert set(np.unique(pan["panoptic_mask"])) <= {0, 3, 16777217}
        for row in pan["segments"]["segment_ids"][pan["segments"]["valid_mask"]]:
            assert int(row) in (3, 16777217)


@pytest.mark.parametrize(
    "config",
    [
        {"train_resize_range": (1, 2), "train_scale_range": (0.5, 2.0)},
        {"train_resize_range": None, "train_scale_range": None},
        {"train_resize_range": None, "train_scale_range": (float("nan"), 2.0)},
        {"train_resize_range": None, "train_scale_range": (-1.0, 2.0)},
    ],
)
def test_scale_policy_rejects_ambiguous_or_invalid_ranges(config: dict) -> None:
    with pytest.raises(ValueError):
        DenseGeometryConfig(class_values=(0,), **config)
    with pytest.raises(ValueError):
        PanopticGeometryConfig(**config)


@pytest.mark.parametrize("name", PRESETS)
def test_preset_hash_and_resize_range_override(name: str) -> None:
    spec = VisionSegmentationSpec.from_preset(name)
    assert len(spec.preset_hash()) == 64
    assert spec.geometry is not None
    overridden = spec.replace(
        geometry=spec.geometry.replace(
            class_values=(0, 1),
            train_scale_range=None,
            train_resize_range=(256, 512),
        )
    )
    assert overridden.geometry is not None
    assert overridden.geometry.train_resize_range == (256, 512)
    assert overridden.geometry.train_scale_range is None
    assert overridden.preset_hash() != spec.preset_hash()


def test_invalid_photometric_config_fails_upfront() -> None:
    with pytest.raises(ValueError):
        PhotometricDistortionConfig(hue=float("inf"))


@pytest.mark.parametrize(
    "preset_name", ("segmentation_a1", "segmentation_a2", "segmentation_a3")
)
def test_v2_segmentation_presets_contract_specialization_and_determinism(
    preset_name: str,
) -> None:
    scale_range, has_photo = PRESETS[preset_name]
    preset = VisionSegmentationSpec.from_preset(preset_name)
    assert preset.recorded_geometry is True
    assert preset.geometry is not None
    assert preset.geometry.class_values == ()
    assert preset.geometry.train_scale_range == scale_range
    assert preset.geometry.train_resize_range is None
    assert preset.geometry.train_crop_size == 512
    assert preset.geometry.eval_long_side == 1024
    assert preset.geometry.patch_size == 16
    assert (preset.photometric is not None) is has_photo
    assert preset.normalization_params == IMAGENET_NORM
    assert preset.permute_image is True

    # Dataset-agnostic template rejects compile() until class_values is specialized.
    with pytest.raises(ValueError, match="class_values"):
        preset.compile("train")

    specialized = preset.replace(
        geometry=preset.geometry.replace(
            class_values=(0, 1, 2),
            ignore_value=255,
            train_crop_size=32,
            eval_long_side=32,
            patch_size=16,
        ),
        eval_canvas=(32, 32),
    )
    assert VisionSegmentationSpec.from_json(specialized.to_json()) == specialized
    assert len(specialized.preset_hash()) == 64

    image = (
        (np.arange(16 * 24 * 3, dtype=np.uint32) * 3 % 256)
        .astype(np.uint8)
        .reshape(16, 24, 3)
    )
    mask = np.zeros((16, 24), dtype=np.uint8)
    mask[:, 8:16] = 1
    mask[:, 16:22] = 2
    mask[:, 22:] = 255
    source = InMemoryRecordSource(
        records=(
            {"image": image, "mask": mask, "metadata": {"example_id": "s0"}},
            {"image": image, "mask": mask, "metadata": {"example_id": "s1"}},
        ),
        name=f"v2-seg-preset-{preset_name}",
    )

    for mode in ("train", "eval"):
        opts = LoaderOptions(
            global_batch_size=2,
            mode=mode,  # type: ignore[arg-type]
            seed=11,
            num_workers=0,
        )
        b1 = justdata.load(
            source, None, specialized, loader_options=opts, topology=TopologySpec()
        )
        b2 = justdata.load(
            source, None, specialized, loader_options=opts, topology=TopologySpec()
        )
        with b1.iter_ready() as it1, b2.iter_ready() as it2:
            out1 = next(iter(it1))
            out2 = next(iter(it2))
        assert out1["image"].shape == (2, 3, 32, 32)
        assert out1["targets"]["masks"].shape == (2, 3, 32, 32)
        assert out1["targets"]["target_index_map"].shape == (2, 32, 32)
        np.testing.assert_array_equal(
            np.asarray(out1["image"]), np.asarray(out2["image"])
        )
        np.testing.assert_array_equal(
            np.asarray(out1["pixel_valid_mask"]), np.asarray(out2["pixel_valid_mask"])
        )
        np.testing.assert_array_equal(
            np.asarray(out1["targets"]["masks"]), np.asarray(out2["targets"]["masks"])
        )
        if mode == "eval":
            assert not bool(np.any(np.asarray(out1["geometry"]["horizontal_flip"])))


@pytest.mark.parametrize("use_photometric", [False, True])
def test_v2_constant_pad_restores_exact_fractional_pad_value_with_and_without_photometry(
    use_photometric: bool,
) -> None:
    fractional_pad = (123.675, 116.28, 103.53)
    preset = VisionSegmentationSpec.from_preset(
        "segmentation_a2" if use_photometric else "segmentation_a3"
    )
    assert preset.geometry is not None
    spec = preset.replace(
        geometry=preset.geometry.replace(
            class_values=(0, 1, 2),
            ignore_value=255,
            train_crop_size=16,
            train_scale_range=(0.25, 0.25),
            patch_size=1,
            image_pad_mode="CONSTANT",
            image_pad_value=fractional_pad,
        ),
        normalize_image=False,
        permute_image=False,
    )
    image = np.full((16, 24, 3), 200, dtype=np.uint8)
    mask = np.zeros((16, 24), dtype=np.uint8)
    source = InMemoryRecordSource(
        records=({"image": image, "mask": mask, "metadata": {"example_id": "pad-0"}},),
        name=f"v2-pad-photo-{use_photometric}",
    )
    bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=1, mode="train", seed=3, num_workers=0
        ),
        topology=TopologySpec(),
    )
    with bundle.iter_ready() as it:
        batch = next(iter(it))
    out_img = np.asarray(batch["image"][0])
    support = np.asarray(batch["source_valid_mask"][0])
    assert np.any(support)
    assert np.any(~support)
    expected = np.asarray(fractional_pad, dtype=np.float32) / 255.0
    np.testing.assert_allclose(
        out_img[~support],
        np.broadcast_to(expected, out_img[~support].shape),
        atol=1e-7,
    )
