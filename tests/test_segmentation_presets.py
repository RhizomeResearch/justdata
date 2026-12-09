"""Dense segmentation and panoptic graded preset contracts and photometry/padding invariants."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
import xylax
from xylax.core.specs import LoaderOptions, TopologySpec
import xylax.vision  # noqa: F401
from xylax.vision.device import ExpandTargetIndexMapOp
from xylax.vision.host.geometry import (
    DenseGeometryConfig,
    replay_dense_geometry,
    sample_dense_geometry,
)
from xylax.vision.specs import (
    IMAGENET_NORM,
    PanopticTargetConfig,
    PhotometricDistortionConfig,
    SemanticTargetConfig,
    VisionDenseSpec,
)

SEMANTIC = SemanticTargetConfig(class_values=(0, 1, 2), ignore_value=255)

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
        record = sample_dense_geometry(
            (4, 6), DenseGeometryConfig(**common), is_training=True, seed=(1, 2)
        )
        np.testing.assert_array_equal(record["resized_size"], expected)
        view = replay_dense_geometry(
            semantic | panoptic,
            record,
            targets=(
                SEMANTIC,
                PanopticTargetConfig(
                    class_values=(1, 2),
                    thing_class_values=(2,),
                    void_value=0,
                    max_segments=2,
                    emit_targets=False,
                ),
            ),
        )
        dense, pan = view["semantic"], view["panoptic"]
        assert dense["target_index_map"].shape == pan["mask"].shape == (4, 4)
        assert set(np.unique(pan["mask"])) <= {0, 3, 16777217}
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
        DenseGeometryConfig(**config)


def test_invalid_photometric_config_fails_upfront() -> None:
    with pytest.raises(ValueError):
        PhotometricDistortionConfig(hue=float("inf"))


@pytest.mark.parametrize("preset_name", PRESETS)
def test_segmentation_presets_pin_their_recipe_and_specialize_by_family(
    preset_name: str,
) -> None:
    scale_range, has_photo = PRESETS[preset_name]
    preset = VisionDenseSpec.from_preset(preset_name)
    assert isinstance(preset, VisionDenseSpec)
    assert preset.target_families == ()
    assert preset.geometry.train_scale_range == scale_range
    assert preset.geometry.train_resize_range is None
    assert preset.geometry.train_crop_size == 512
    assert preset.geometry.eval_long_side == 1024
    assert preset.geometry.patch_size == 16
    assert (preset.photometric is not None) is has_photo
    assert preset.normalization_params == IMAGENET_NORM
    assert preset.permute_image is True
    assert len(preset.preset_hash()) == 64

    # The dataset-agnostic recipe compiles to image and geometry only until a
    # target family specializes it.
    assert not any(
        isinstance(op, ExpandTargetIndexMapOp)
        for op in preset.compile("train").device.ops
    )
    specialized = preset.replace(
        geometry=preset.geometry.replace(
            train_scale_range=None, train_resize_range=(256, 512)
        ),
        semantic=SEMANTIC,
    )
    assert specialized.geometry.train_scale_range is None
    assert VisionDenseSpec.from_json(specialized.to_json()) == specialized
    assert specialized.preset_hash() != preset.preset_hash()
    assert [
        op.targets_key
        for op in specialized.compile("train").device.ops
        if isinstance(op, ExpandTargetIndexMapOp)
    ] == ["semantic"]


@pytest.mark.parametrize("use_photometric", [False, True])
def test_v2_constant_pad_restores_exact_fractional_pad_value_with_and_without_photometry(
    use_photometric: bool,
) -> None:
    fractional_pad = (123.675, 116.28, 103.53)
    preset = VisionDenseSpec.from_preset(
        "segmentation_a2" if use_photometric else "segmentation_a3"
    )
    spec = preset.replace(
        semantic=SEMANTIC,
        geometry=preset.geometry.replace(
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
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=1, mode="train", seed=3, num_workers=0
        ),
        topology=TopologySpec(),
    )
    with bundle.iter_device() as it:
        batch = jax.jit(bundle.device_transform)(next(it), bundle.run_key)
    out_img = np.asarray(batch["image"][0])
    support = np.asarray(batch["source_valid_mask"][0])
    assert np.any(support)
    assert np.any(~support)
    # Photometry recolours the valid pixels but must leave the padding exact.
    recoloured = not np.allclose(out_img[support], 200.0 / 255.0, atol=1e-6)
    assert recoloured is use_photometric
    expected = np.asarray(fractional_pad, dtype=np.float32) / 255.0
    np.testing.assert_allclose(
        out_img[~support],
        np.broadcast_to(expected, out_img[~support].shape),
        atol=1e-7,
    )
