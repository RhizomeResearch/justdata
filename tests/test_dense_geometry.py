"""Tests for host dense geometry, eval_canvas, restoration, original mask lookup, RA/TA
guards, and geometry and target family config validation."""

from __future__ import annotations

import functools
import io
import os
import pickle
from typing import get_type_hints

import numpy as np
from PIL import Image
import pytest

from loader_harness import (
    InMemoryRecordSource,
    encode_jpeg_bytes,
    encode_rgb_png_bytes as _encode_png,
    quaternion_to_matrix,
    semantic_target_config as _semantic,
)
from xylax.vision.host.auto_augment import (
    RandAugment,
    TrivialAugment,
)
from xylax.vision.host.geometry import (
    DenseGeometryConfig,
    DenseGeometryTransform,
    PadMode,
    PairedSegmentationCropTransform,
    PairedSegmentationEvalTransform,
    SpatialView,
    ValidateDenseSample,
    center_dense_crop,
    decode_mask_png,
    dense_views_from_files,
    read_original_mask,
    replay_dense_geometry,
    resolve_eval_canvas,
    restore_boxes,
    restore_boxes_3d,
    restore_dense_predictions,
    restore_dense_scores,
    restore_flow,
    restore_intrinsics,
    sample_dense_geometry,
    train_input_size,
)
from xylax.vision.host.panoptic_targets import PanopticTargetConfig
from xylax.vision.host.semantic_targets import SemanticTargetConfig
from xylax.vision.specs import (
    CameraTargetConfig,
    DepthTargetConfig,
    FlowTargetConfig,
    InstanceTargetConfig,
)


def _sample(height=5, width=9, dtype=np.int32):
    # A thin boundary, isolated pixels, disconnected regions, and an ignored hole.
    mask = np.zeros((height, width), dtype=dtype)
    mask[:, width // 2] = 1
    mask[0, 0] = mask[-1, -1] = 2
    mask[height // 2, width // 3] = 255
    image = np.repeat(mask[..., None].astype(np.uint8), 3, axis=-1)
    return {"image": image, "mask": mask}


def _config(**kwargs):
    return DenseGeometryConfig(**kwargs)


def _replay(sample, record, semantic=None, **kwargs):
    return replay_dense_geometry(
        sample, record, targets=(semantic or _semantic(),), **kwargs
    )


VIEW_KEYS = ("image", "mask", "source_valid_mask", "pixel_valid_mask")


def _view(result):
    """The image, the semantic class map, and both validities of one replay."""
    semantic = result["semantic"]
    return {
        "image": result["image"],
        "mask": semantic["mask"],
        "source_valid_mask": result["source_valid_mask"],
        "pixel_valid_mask": semantic["pixel_valid_mask"],
    }


def _geometry(sample, config=None, *, train=False, seed=(5, 13), eval_canvas=None):
    return sample_dense_geometry(
        sample["image"].shape[:2],
        config or _config(),
        is_training=train,
        seed=seed if train else None,
        eval_canvas=eval_canvas,
    )


@pytest.mark.parametrize("shape", [(721, 1920), (1920, 721), (1, 4096)])
def test_evaluation_long_side_cap_rounds_half_up_and_retains_rectangles(shape):
    record = sample_dense_geometry(shape, _config(), is_training=False)
    expected = np.maximum(
        1, np.floor(np.asarray(shape, dtype=np.float64) * 1024 / max(shape) + 0.5)
    ).astype(int)
    np.testing.assert_array_equal(record["resized_size"], expected)
    np.testing.assert_array_equal(record["crop_box"], [0, 0, *expected])
    np.testing.assert_array_equal(record["pre_padding"], [0, 0, 0, 0])
    np.testing.assert_array_equal(
        record["model_input_size"], ((expected + 15) // 16) * 16
    )
    np.testing.assert_array_equal(record["grid_size"], (expected + 15) // 16)


@pytest.mark.parametrize("upscale,expected", [(False, [3, 8]), (True, [5, 12])])
def test_evaluation_upscale_is_explicit_and_ties_round_up(upscale, expected):
    record = sample_dense_geometry(
        [3, 8], _config(eval_long_side=12, eval_upscale=upscale), is_training=False
    )
    np.testing.assert_array_equal(record["resized_size"], expected)


def test_fixed_eval_canvas_supports_square_default_and_explicit_rectangles():
    cfg = _config(eval_long_side=100, patch_size=16)
    assert resolve_eval_canvas(cfg) == (112, 112)
    assert resolve_eval_canvas(cfg, (64, 128)) == (64, 128)
    assert train_input_size(_config(train_crop_size=500, patch_size=16)) == (512, 512)

    # Default fixed_eval_canvas=True pads arbitrary shapes onto the patch-aligned square.
    eval_tx = DenseGeometryTransform(cfg, is_training=False)
    assert eval_tx.output_size == (112, 112)
    assert not eval_tx.is_stochastic
    wide = eval_tx(_sample(40, 200), None)
    tall = eval_tx(_sample(200, 40), None)
    assert wide["image"].shape == tall["image"].shape == (112, 112, 3)
    assert wide["image"].dtype == np.uint8
    np.testing.assert_array_equal(wide["geometry"]["resized_size"], [20, 100])
    np.testing.assert_array_equal(wide["geometry"]["post_padding"], [0, 92, 0, 12])
    np.testing.assert_array_equal(tall["geometry"]["resized_size"], [100, 20])
    np.testing.assert_array_equal(tall["geometry"]["post_padding"], [0, 12, 0, 92])

    # Explicit rectangular 16:9 canvas fits wider, exact, and taller frames cleanly.
    rect_cfg = _config(eval_long_side=1024, eval_canvas=(576, 1024), patch_size=16)
    rec_16_9 = sample_dense_geometry((1080, 1920), rect_cfg, is_training=False)
    np.testing.assert_array_equal(rec_16_9["resized_size"], [576, 1024])
    np.testing.assert_array_equal(rec_16_9["post_padding"], [0, 0, 0, 0])
    np.testing.assert_array_equal(rec_16_9["model_input_size"], [576, 1024])

    rec_4_3 = sample_dense_geometry((1200, 1600), rect_cfg, is_training=False)
    np.testing.assert_array_equal(rec_4_3["resized_size"], [576, 768])
    np.testing.assert_array_equal(rec_4_3["post_padding"], [0, 0, 0, 256])
    np.testing.assert_array_equal(rec_4_3["model_input_size"], [576, 1024])

    # Logit restoration inverts fixed-canvas post_padding back to original_size.
    logits = np.random.default_rng(7).normal(size=(36, 64, 3)).astype(np.float32)
    restored = restore_dense_scores(logits, rec_4_3)
    assert restored.shape == (1200, 1600, 3)


def test_geometry_config_image_pad_mode_is_typed_as_pad_mode():
    assert get_type_hints(DenseGeometryConfig)["image_pad_mode"] == PadMode


@pytest.mark.parametrize(
    "config",
    [
        DenseGeometryConfig(eval_canvas=(576, 1024)),
        DenseGeometryConfig(train_resize_range=None, train_scale_range=(0.5, 2.0)),
        SemanticTargetConfig(
            class_values=(0, 1, 2), ignore_value=7, mask_dtype="uint16"
        ),
        PanopticTargetConfig(
            class_values=(1, 2), thing_class_values=(2,), max_targets=4
        ),
        InstanceTargetConfig(
            class_values=(0, 1),
            max_instances=8,
            overflow_policy="keep_largest",
            min_box_size=2.0,
            min_visible_fraction=0.5,
            masks=True,
            track_ids=True,
            boxes_3d=True,
        ),
        DepthTargetConfig(max_depth=80.0, interpolation="bilinear"),
        FlowTargetConfig(interpolation="bilinear"),
        CameraTargetConfig(extrinsics=True),
    ],
    ids=[
        "geometry",
        "scale-geometry",
        "semantic",
        "panoptic",
        "instances",
        "depth",
        "flow",
        "camera",
    ],
)
def test_geometry_and_target_family_configs_round_trip_through_json(config):
    restored = type(config).from_json(config.to_json())
    assert restored == config
    assert restored.hash() == config.hash()


def test_spatial_geometry_samples_and_replays_without_a_label_contract():
    template = DenseGeometryConfig(
        train_resize_range=None, train_scale_range=(0.5, 2.0), patch_size=8
    )
    sample = _sample(12, 20)
    record = sample_dense_geometry((12, 20), template, is_training=False)
    view = DenseGeometryTransform(template, is_training=False, fixed_eval_canvas=False)(
        sample, None
    )
    np.testing.assert_array_equal(view["geometry"]["resized_size"], [12, 20])
    assert set(view) == {"image", "mask", "geometry", "source_valid_mask"}
    # Without a family reading it, ``mask`` passes through in the original frame.
    assert view["mask"] is sample["mask"]
    for key in record:
        np.testing.assert_array_equal(view["geometry"][key], record[key])


@pytest.mark.parametrize(
    ("dtype", "channel"),
    [(np.uint8, False), (np.uint16, True), (np.int32, False), (np.int64, True)],
)
def test_evaluation_preserves_small_structures_and_separates_ignore_from_padding(
    dtype, channel
):
    sample = _sample(dtype=dtype)
    if channel:
        sample["mask"] = sample["mask"][..., None]
    record = _geometry(sample, _config(patch_size=4))
    result = _view(_replay(sample, record))
    mask = result["mask"]
    np.testing.assert_array_equal(mask[:5, :9], np.squeeze(sample["mask"]))
    assert result["mask"].dtype == sample["mask"].dtype
    assert mask.shape == (8, 12)
    assert np.all(mask[5:, :] == 255) and np.all(mask[:, 9:] == 255)
    support = result["source_valid_mask"]
    valid = result["pixel_valid_mask"]
    assert support.sum() == 45
    assert valid.sum() == 44
    assert support[2, 3] and not valid[2, 3]


@pytest.mark.parametrize("mode", ["CONSTANT", "REFLECT", "SYMMETRIC"])
def test_training_small_image_uses_independent_rgb_and_mask_padding(mode):
    sample = _sample(1, 3)
    config = _config(
        train_crop_size=8,
        train_resize_range=(1, 1),
        patch_size=4,
        horizontal_flip_probability=0,
        image_pad_mode=mode,
        image_pad_value=(10, 20, 30),
    )
    record = _geometry(sample, config, train=True)
    result = _view(_replay(sample, record))
    np.testing.assert_array_equal(record["resized_size"], [1, 3])
    np.testing.assert_array_equal(record["pre_padding"], [0, 7, 0, 5])
    np.testing.assert_array_equal(record["crop_box"], [0, 0, 8, 8])
    support = result["source_valid_mask"]
    assert support.sum() == 3
    assert np.all(result["mask"][~support] == 255)
    if mode == "CONSTANT":
        np.testing.assert_array_equal(result["image"][-1, -1], [10, 20, 30])
    else:
        expected = np.pad(sample["image"], ((0, 7), (0, 5), (0, 0)), mode=mode.lower())
        np.testing.assert_array_equal(result["image"], expected)


def test_nearest_mask_resize_matches_half_pixel_indices_including_large_ids():
    sample = _sample(3, 7, np.int64)
    sample["mask"] = np.where(sample["mask"] == 2, np.int64(16777217), sample["mask"])
    config = DenseGeometryConfig(eval_long_side=11, eval_upscale=True, patch_size=1)
    semantic = _semantic(class_values=(0, 1, 16777217))
    result = _view(_replay(sample, _geometry(sample, config), semantic))
    row = np.minimum(np.floor((np.arange(5) + 0.5) * 3 / 5).astype(int), 2)
    col = np.minimum(np.floor((np.arange(11) + 0.5) * 7 / 11).astype(int), 6)
    expected = sample["mask"][row[:, None], col[None, :]]
    np.testing.assert_array_equal(result["mask"], expected)


def test_training_crop_flip_and_validity_replay_after_numeric_storage(tmp_path):
    sample = _sample(11, 19)
    annotation = np.ones((11, 19), bool)
    annotation[:, :6] = False
    sample["annotation_valid_mask"] = annotation
    config = _config(
        train_crop_size=7,
        train_resize_range=(11, 11),
        patch_size=4,
        horizontal_flip_probability=1,
    )
    record = _geometry(sample, config, train=True)
    path = tmp_path / "view.npz"
    np.savez(path, **record)
    with np.load(path, allow_pickle=False) as stored:
        restored = dict(stored)
    first = _view(_replay(sample, record))
    replay = _view(_replay(sample, restored))
    for key in VIEW_KEYS:
        np.testing.assert_array_equal(first[key], replay[key])
    top, left, h, w = record["crop_box"]
    expected_mask = sample["mask"][top : top + h, left : left + w][:, ::-1]
    np.testing.assert_array_equal(first["mask"][:7, :7], expected_mask)
    np.testing.assert_array_equal(first["image"][:7, :7, 0], expected_mask)
    expected_valid = annotation[top : top + h, left : left + w][:, ::-1] & (
        expected_mask != 255
    )
    np.testing.assert_array_equal(first["pixel_valid_mask"][:7, :7], expected_valid)
    assert not np.any(first["source_valid_mask"][7:, :])
    assert first["mask"][7, 7] == 255
    different = [
        _geometry(sample, config, train=True, seed=(s, 17))["crop_box"].tolist()
        for s in range(5)
    ]
    assert len({tuple(box) for box in different}) > 1


def test_categorical_fields_replay_like_the_mask_with_their_own_fill():
    sample = _sample(11, 19)
    ids = np.arange(11 * 19, dtype=np.uint16).reshape(11, 19) + 300
    region = ids % 3 == 0
    config = _config(
        train_crop_size=7,
        train_resize_range=(11, 11),
        patch_size=4,
        horizontal_flip_probability=1,
    )
    record = _geometry(sample, config, train=True)
    view = _replay(
        sample | {"ids": ids[..., None], "region": region},
        record,
        categorical_fields={"ids": 0, "region": False},
    )
    ids_as_mask = _replay(
        {"image": sample["image"], "mask": ids},
        record,
        _semantic(class_values=tuple(int(v) for v in ids.ravel()), ignore_value=0),
    )
    assert view["ids"].dtype == np.uint16
    assert view["ids"].shape == (8, 8)
    np.testing.assert_array_equal(view["ids"], ids_as_mask["semantic"]["mask"])
    assert np.all(view["ids"][7] == 0)
    top, left, height, width = record["crop_box"]
    expected_region = np.zeros((8, 8), bool)
    expected_region[:7, :7] = region[top : top + height, left : left + width][:, ::-1]
    np.testing.assert_array_equal(view["region"], expected_region)
    plain = _view(_replay(sample, record))
    for key in VIEW_KEYS:
        np.testing.assert_array_equal(_view(view)[key], plain[key])


@pytest.mark.parametrize(
    "fields,error,match",
    [
        ({"absent": 0}, ValueError, "no categorical field"),
        ({"mask": 0}, ValueError, "own contract"),
        ({"semantic": 0}, ValueError, "own contract"),
        ({"ids": -1}, ValueError, "fits its dtype"),
        ({"ids": True}, ValueError, "fits its dtype"),
        ({"region": 0}, TypeError, "must be boolean"),
        ({"depth": 0}, TypeError, "dtype"),
        ({"small": 0}, ValueError, "size mismatch"),
    ],
)
def test_categorical_fields_reject_invalid_maps_and_fills(fields, error, match):
    sample = _sample() | {
        "ids": np.zeros([5, 9], np.uint16),
        "region": np.zeros([5, 9], bool),
        "depth": np.zeros([5, 9], np.float32),
        "small": np.zeros([4, 9], np.int32),
    }
    with pytest.raises(error, match=match):
        _replay(sample, _geometry(sample), categorical_fields=fields)


def test_centered_crop_scales_rounds_offsets_and_clips_the_corner():
    sample = _sample(10, 20)
    config = _config(
        train_crop_size=8,
        train_resize_range=(20, 20),
        patch_size=4,
        horizontal_flip_probability=0,
    )
    record = _geometry(sample, config, train=True)
    for center, offset, corner in [
        ((5, 10), (0, 0), [6, 16]),
        ((5, 10), (1, -1), [7, 15]),
        ((2.25, 2.25), (0, 0), [1, 1]),
        ((0, 0), (0, 0), [0, 0]),
        ((10, 20), (0, 0), [12, 32]),
        ((5, 10), (100, -100), [12, 0]),
    ]:
        centered = center_dense_crop(record, center, offset=offset)
        np.testing.assert_array_equal(centered["crop_box"], [*corner, 8, 8])
        for key in record.keys() - {"crop_box"}:
            np.testing.assert_array_equal(centered[key], record[key])
        resized = np.repeat(np.repeat(sample["mask"], 2, 0), 2, 1)
        top, left = corner
        np.testing.assert_array_equal(
            _replay(sample, centered)["semantic"]["mask"],
            resized[top : top + 8, left : left + 8],
        )
    padded = _geometry(
        _sample(3, 4), _config(train_crop_size=8, train_resize_range=(3, 3)), train=True
    )
    np.testing.assert_array_equal(
        center_dense_crop(padded, (3, 4))["crop_box"], [0, 0, 8, 8]
    )
    with pytest.raises(ValueError, match="only training crops"):
        center_dense_crop(_geometry(sample), (5, 10))
    with pytest.raises(TypeError, match="integer resized pixels"):
        center_dense_crop(record, (5, 10), offset=(0.5, 0))


@pytest.mark.parametrize("shape", [(1080, 1920), (400, 300), (1278, 958)])
def test_centering_a_sampled_crop_on_its_own_center_keeps_the_record(shape):
    for seed in range(8):
        record = sample_dense_geometry(
            shape, _config(), is_training=True, seed=[seed, 29]
        )
        box = record["crop_box"]
        scale = np.asarray(shape, dtype=np.float64) / record["resized_size"]
        centered = center_dense_crop(record, (box[:2] + box[2:] / 2.0) * scale)
        for key in record:
            np.testing.assert_array_equal(centered[key], record[key])


def test_all_ignore_and_unlabelled_views_have_no_pixel_supervision():
    sample = _sample()
    sample["mask"] = np.full([5, 9], 255, dtype=np.int32)
    for source in (sample, {"image": sample["image"]}):
        result = _replay(source, _geometry(source))
        assert not np.any(result["semantic"]["pixel_valid_mask"])
        assert np.sum(result["source_valid_mask"]) == 45


_panoptic = functools.partial(
    PanopticTargetConfig, class_values=(1, 2), thing_class_values=(2,)
)
_instances = functools.partial(InstanceTargetConfig, class_values=(0,))


@pytest.mark.parametrize(
    "build,invalid,error,match",
    [
        (_config, {"train_resize_range": (12, 3)}, ValueError, "ordered"),
        (_config, {"patch_size": 0}, ValueError, "positive"),
        (_config, {"eval_upscale": 1}, ValueError, "booleans"),
        (_config, {"eval_canvas": (10, 16)}, ValueError, "divisible"),
        (_config, {"image_pad_mode": "WRAP"}, ValueError, "image_pad_mode"),
        (_config, {"image_pad_value": (0, float("nan"), 0)}, ValueError, "finite"),
        (_semantic, {"class_values": (0, 0)}, ValueError, "unique"),
        (_semantic, {"ignore_value": 1}, ValueError, "distinct"),
        (_panoptic, {"thing_class_values": (3,)}, ValueError, "unique subset"),
        (_panoptic, {"max_targets": 0}, ValueError, "max_targets must be >= 1"),
        (_panoptic, {"overflow_policy": "drop"}, ValueError, "overflow_policy"),
        (_instances, {"max_instances": 32768}, ValueError, "<= 32767"),
        (
            _instances,
            {"overflow_policy": "merge_by_category"},
            ValueError,
            "overflow_policy",
        ),
        (_instances, {"min_box_size": 0.0}, ValueError, "min_box_size must be >"),
        (_instances, {"min_visible_fraction": 1.5}, ValueError, "<= 1"),
        (_instances, {"masks": 1}, TypeError, "masks must be a bool"),
        (
            DepthTargetConfig,
            {"min_depth": 2.0, "max_depth": 2.0},
            ValueError,
            "max_depth must be >",
        ),
        (FlowTargetConfig, {"interpolation": "bicubic"}, ValueError, "interpolation"),
        (CameraTargetConfig, {"extrinsics": "yes"}, TypeError, "must be a bool"),
    ],
)
def test_invalid_config_rejected(build, invalid, error, match):
    with pytest.raises(error, match=match):
        build(**invalid)


@pytest.mark.parametrize("kind", ["unknown", "float", "shape", "fill", "annotation"])
def test_invalid_source_rejected_before_transform(kind):
    sample = _sample()
    semantic = _semantic()
    if kind == "unknown":
        sample["mask"] = np.full([5, 9], 7, dtype=np.int32)
    elif kind == "float":
        sample["mask"] = sample["mask"].astype(np.float32)
    elif kind == "shape":
        sample["mask"] = np.zeros([4, 9], dtype=np.int32)
    elif kind == "fill":
        sample = _sample(dtype=np.uint8)
        semantic = _semantic(ignore_value=-1)
    else:
        sample["annotation_valid_mask"] = np.ones([5, 9], dtype=np.int32)
    with pytest.raises((TypeError, ValueError)):
        _replay(sample, _geometry(sample), semantic)


def _reference_bilinear(field, target):
    out = np.empty((*target, field.shape[-1]), dtype=np.float64)
    for y in range(target[0]):
        for x in range(target[1]):
            sy = np.clip(
                (y + 0.5) * field.shape[0] / target[0] - 0.5, 0, field.shape[0] - 1
            )
            sx = np.clip(
                (x + 0.5) * field.shape[1] / target[1] - 0.5, 0, field.shape[1] - 1
            )
            y0, x0 = int(np.floor(sy)), int(np.floor(sx))
            y1, x1 = min(y0 + 1, field.shape[0] - 1), min(x0 + 1, field.shape[1] - 1)
            dy, dx = sy - y0, sx - x0
            out[y, x] = (1 - dy) * (
                (1 - dx) * field[y0, x0] + dx * field[y0, x1]
            ) + dy * ((1 - dx) * field[y1, x0] + dx * field[y1, x1])
    return out


def test_logit_restoration_matches_independent_reference_and_argmax_order():
    record = sample_dense_geometry(
        [7, 11], _config(eval_long_side=8, patch_size=4), is_training=False
    )
    logits = np.random.default_rng(17).normal(size=(2, 2, 3)).astype(np.float32)
    padded = _reference_bilinear(logits, (8, 8))
    expected = _reference_bilinear(padded[:5, :8], (7, 11))
    result = restore_dense_scores(logits, record)
    np.testing.assert_allclose(result, expected, atol=1e-4)
    np.testing.assert_array_equal(
        restore_dense_predictions(logits, record), expected.argmax(-1)
    )
    wrong = _reference_bilinear(logits, (7, 11))
    assert not np.array_equal(wrong.argmax(-1), expected.argmax(-1))
    early = _reference_bilinear(np.eye(3)[logits.argmax(-1)], (8, 8))
    early = _reference_bilinear(early[:5, :8], (7, 11))
    assert not np.array_equal(early.argmax(-1), expected.argmax(-1))
    reduced = padded.astype(np.float32) ** 2
    np.testing.assert_allclose(
        restore_dense_scores(reduced, record, from_model_input=True),
        _reference_bilinear(reduced[:5, :8], (7, 11)),
        atol=1e-4,
    )


def test_rgb_resize_uses_same_half_pixel_frame_as_categorical_sampling():
    sample = _sample(5, 9)
    config = _config(eval_long_side=6, patch_size=1, image_antialias=False)
    result = _view(_replay(sample, _geometry(sample, config)))
    assert result["image"].dtype == np.uint8
    np.testing.assert_allclose(
        result["image"],
        np.rint(_reference_bilinear(sample["image"], (3, 6))),
        atol=1.0,
    )
    rows = np.floor((np.arange(3) + 0.5) * 5 / 3).astype(int)
    cols = np.floor((np.arange(6) + 0.5) * 9 / 6).astype(int)
    np.testing.assert_array_equal(
        result["mask"], sample["mask"][rows[:, None], cols[None, :]]
    )


def test_default_training_geometry_produces_paired_512_crop_with_int64_seed():
    sample = _sample()
    record = sample_dense_geometry(
        [5, 9],
        _config(),
        is_training=True,
        seed=np.array([2**40 + 7, 13], dtype=np.int64),
    )
    result = _view(_replay(sample, record))
    assert result["image"].shape == (512, 512, 3)
    assert result["image"].dtype == np.uint8
    assert result["mask"].shape == (512, 512)
    assert result["pixel_valid_mask"].shape == (512, 512)
    np.testing.assert_array_equal(record["grid_size"], [32, 32])
    resized = record["resized_size"]
    assert 512 <= min(resized) <= 1024
    assert abs(resized[1] - resized[0] * 9 / 5) <= 0.5


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("antialias", [True, False])
def test_windowed_versions_resample_the_crop_window_of_the_version_one_view(
    antialias, version
):
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, (9, 53, 3)).astype(np.uint8)
    sample = {
        "image": image,
        "mask": rng.choice([0, 1, 2, 255], (9, 53)).astype(np.int32),
    }
    for resize in ((20, 45), (9, 12)):
        config = _config(
            train_crop_size=16,
            train_resize_range=resize,
            patch_size=1,
            image_pad_mode="REFLECT",
            image_antialias=antialias,
        )
        records = [_geometry(sample, config, train=True, seed=(s, 3)) for s in range(4)]
        for sampled in [*records, _geometry(sample, config)]:
            assert int(sampled["version"]) == 3
            record = sampled | {"version": np.asarray(version, dtype=np.int32)}
            legacy = sampled | {"version": np.asarray(1, dtype=np.int32)}
            current = _view(_replay(sample, record))
            previous = _view(_replay(sample, legacy))
            for key in ("mask", "source_valid_mask", "pixel_valid_mask"):
                np.testing.assert_array_equal(current[key], previous[key])
            np.testing.assert_allclose(
                current["image"].astype(float),
                previous["image"].astype(float),
                atol=1.0,
            )


SPATIAL_RECORD_FIELDS = {
    "version",
    "original_size",
    "resized_size",
    "crop_box",
    "pre_padding",
    "post_padding",
    "horizontal_flip",
    "is_training",
    "model_input_size",
    "patch_size",
    "grid_size",
    "image_interpolation",
    "mask_interpolation",
    "alignment",
    "image_antialias",
    "image_pad_mode",
    "image_pad_value",
}


@pytest.mark.parametrize("train", [True, False])
def test_records_are_version_three_and_carry_no_label_contract(train):
    sample = _sample(11, 19)
    config = _config(train_crop_size=8, train_resize_range=(11, 15), patch_size=4)
    record = _geometry(sample, config, train=train)
    assert set(record) == SPATIAL_RECORD_FIELDS
    assert record["version"].dtype == np.int32 and int(record["version"]) == 3

    # Label fields of older records are ignored: the family supplies the fill.
    older = record | {
        "version": np.asarray(2, dtype=np.int32),
        "mask_fill_value": np.asarray(0, dtype=np.int32),
        "class_values": np.asarray([9], dtype=np.int32),
    }
    current, previous = _view(_replay(sample, record)), _view(_replay(sample, older))
    for key in VIEW_KEYS:
        np.testing.assert_array_equal(current[key], previous[key])
    assert np.all(current["mask"][~current["source_valid_mask"]] == 255)
    with pytest.raises(ValueError, match="unsupported geometry version"):
        _replay(sample, record | {"version": np.asarray(4, dtype=np.int32)})


def test_equal_seed_values_select_the_same_view_for_int32_and_int64():
    for seed in ([3, 7], [2**31 - 1, -5]):
        records = [
            sample_dense_geometry([1080, 1920], _config(), is_training=True, seed=value)
            for value in (
                seed,
                np.asarray(seed, dtype=np.int32),
                np.asarray(seed, dtype=np.int64),
            )
        ]
        for record in records[1:]:
            for key in records[0]:
                np.testing.assert_array_equal(records[0][key], record[key])


@pytest.mark.parametrize(
    ("seeds", "mask_dtype"),
    [
        (None, np.uint8),
        (np.array([[1, 2], [3, 4], [5, 6]]), np.uint16),
        ([7, -3, np.int32(2**31 - 1)], np.uint8),
        (
            [[-1, 5], np.array([3, -(2**63)]), np.array([2**31 - 1, -5], np.int32)],
            np.uint16,
        ),
    ],
    ids=["eval-uint8", "pairs-uint16", "ints-uint8", "negative-pairs-uint16"],
)
def test_file_views_match_eager_replay_in_input_order(tmp_path, seeds, mask_dtype):
    rng = np.random.default_rng(11)
    samples, image_paths, mask_paths = [], [], []
    for index, shape in enumerate([(5, 9), (12, 7), (9, 9)]):
        sample = _sample(*shape, dtype=mask_dtype)
        sample["image"] = rng.integers(0, 256, (*shape, 3), np.uint8)
        img_path = tmp_path / f"image-{index}.png"
        img_path.write_bytes(_encode_png(sample["image"]))
        image_paths.append(img_path)
        msk_path = tmp_path / f"mask-{index}.png"
        msk_path.write_bytes(_encode_png(sample["mask"]))
        mask_paths.append(msk_path)
        samples.append(sample)
    config = _config(train_crop_size=8, train_resize_range=(5, 12), patch_size=4)
    semantic = _semantic(mask_dtype=mask_dtype)
    training = seeds is not None
    source, transform = dense_views_from_files(
        image_paths,
        config,
        mask_paths=mask_paths,
        targets=(semantic,),
        seeds=seeds,
    )
    # Both returned components must be picklable for Grain workers.
    source_rt = pickle.loads(pickle.dumps(source))
    transform_rt = pickle.loads(pickle.dumps(transform))
    assert len(source_rt) == len(samples)
    for index, sample in enumerate(samples):
        output = transform_rt(source_rt[index], None)
        view = _view(output) | {"geometry": output["geometry"]}
        record = sample_dense_geometry(
            sample["image"].shape[:2],
            config,
            is_training=training,
            seed=None if seeds is None else seeds[index],
        )
        expected = _view(_replay(sample, record, semantic)) | {"geometry": record}
        for key in VIEW_KEYS:
            np.testing.assert_array_equal(view[key], expected[key])
        for gkey in expected["geometry"]:
            np.testing.assert_array_equal(
                view["geometry"][gkey], expected["geometry"][gkey]
            )


def _write_mask_pair(tmp_path, encoding):
    image_path = tmp_path / "image.png"
    image_path.write_bytes(_encode_png(_sample()["image"]))
    mask_bytes = {
        "uint16": _encode_png(np.full((5, 9), 2, dtype=np.uint16)),
        "rgb": _encode_png(np.ones((5, 9, 3), dtype=np.uint8)),
        "jpeg": encode_jpeg_bytes(np.zeros((5, 9), dtype=np.uint8)),
    }[encoding]
    mask_path = tmp_path / "mask.png"
    mask_path.write_bytes(mask_bytes)
    return image_path, mask_path


@pytest.mark.parametrize("encoding", ["uint16", "rgb", "jpeg"])
def test_file_views_reject_masks_that_png_decoding_would_rewrite(tmp_path, encoding):
    image_path, mask_path = _write_mask_pair(tmp_path, encoding)
    source, transform = dense_views_from_files(
        [image_path],
        _config(),
        mask_paths=[mask_path],
        targets=(_semantic(mask_dtype="uint8"),),
    )
    with pytest.raises(ValueError, match="8-bit grayscale PNG"):
        transform(source[0], None)


def test_file_views_reject_symlinked_files_unless_allowed(tmp_path):
    image_path, mask_path = _write_mask_pair(tmp_path, "uint16")
    link = tmp_path / "linked.png"
    os.symlink(image_path, link)
    with pytest.raises(ValueError, match="allow_symlinks=True"):
        dense_views_from_files(
            [link], _config(), mask_paths=[mask_path], targets=(_semantic(),)
        )
    source, _ = dense_views_from_files(
        [link],
        _config(),
        mask_paths=[mask_path],
        targets=(_semantic(),),
        allow_symlinks=True,
    )
    assert len(source) == 1


def test_file_views_require_a_target_family_that_reads_masks(tmp_path):
    image_path, mask_path = _write_mask_pair(tmp_path, "uint16")
    pan = PanopticTargetConfig(class_values=(1,), thing_class_values=())
    for targets in ((), (pan,)):
        with pytest.raises(ValueError, match="reads 'mask'"):
            dense_views_from_files(
                [image_path], _config(), mask_paths=[mask_path], targets=targets
            )


@pytest.mark.parametrize("encoding", ["rgb", "jpeg"])
def test_file_views_auto_mask_mode_rejects_non_grayscale_png(tmp_path, encoding):
    image_path, mask_path = _write_mask_pair(tmp_path, encoding)
    source, transform = dense_views_from_files(
        [image_path], _config(), mask_paths=[mask_path], targets=(_semantic(),)
    )
    with pytest.raises(ValueError, match="8-bit or 16-bit grayscale PNG"):
        transform(source[0], None)


def test_file_views_auto_mask_mode_accepts_16_bit_png(tmp_path):
    image_path, mask_path = _write_mask_pair(tmp_path, "uint16")
    source, transform = dense_views_from_files(
        [image_path], _config(), mask_paths=[mask_path], targets=(_semantic(),)
    )
    view = transform(source[0], None)["semantic"]
    assert view["mask"].dtype == np.uint16
    assert view["mask"].ndim == 2


@pytest.mark.parametrize(
    "dtype,ids", [(np.uint8, [0, 1, 200, 255]), (np.uint16, [0, 1, 300, 65535])]
)
def test_mask_png_decoding_keeps_ids_and_refuses_other_bit_depths(dtype, ids):
    stored = np.array([ids], dtype=dtype)
    contents = _encode_png(stored)
    decoded = decode_mask_png(contents, dtype=dtype)
    assert decoded.dtype == dtype
    np.testing.assert_array_equal(decoded, stored)
    other = np.uint16 if dtype == np.uint8 else np.uint8
    with pytest.raises(
        ValueError, match=f"{np.dtype(other).itemsize * 8}-bit grayscale PNG"
    ):
        decode_mask_png(contents, dtype=other)
    with pytest.raises(ValueError, match="mask dtype must be one of"):
        decode_mask_png(contents, dtype=np.int32)  # type: ignore[arg-type]


def test_read_original_mask_supports_materialized_png_bytes_paths_and_panoptic(
    tmp_path,
):
    mask8 = np.array([[0, 1, 255], [2, 0, 1]], dtype=np.uint8)
    mask16 = np.array([[0, 300, 65535], [1, 2, 3]], dtype=np.uint16)
    pan_rgb = np.array(
        [[[11, 0, 0], [1, 0, 1]], [[0, 2, 0], [0, 0, 0]]], dtype=np.uint8
    )
    expected_pan = np.array([[11, 65537], [512, 0]], dtype=np.int64)

    p8 = tmp_path / "m8.png"
    p8.write_bytes(_encode_png(mask8))
    p16 = tmp_path / "m16.png"
    p16.write_bytes(_encode_png(mask16))
    p_pan = tmp_path / "pan.png"
    p_pan.write_bytes(_encode_png(pan_rgb))

    paletted_buf = io.BytesIO()
    Image.fromarray(mask8, mode="L").convert("P").save(paletted_buf, format="PNG")

    source = InMemoryRecordSource(
        records=(
            {"mask": mask8},
            {"mask": mask16[..., None]},
            {"mask": _encode_png(mask8)},
            {"mask": p16},
            {"mask": {"bytes": _encode_png(mask16), "path": None}},
            {"panoptic_mask": p_pan},
            {"panoptic_mask": _encode_png(mask16)},
            {"mask": paletted_buf.getvalue()},
            {"mask": _encode_png(pan_rgb)},
        ),
        name="test-dict-source",
        digest="test-dict-source",
    )

    np.testing.assert_array_equal(read_original_mask(source, 0), mask8)
    assert read_original_mask(source, 1).shape == (2, 3)
    np.testing.assert_array_equal(read_original_mask(source, 1), mask16)
    np.testing.assert_array_equal(read_original_mask(source, 2), mask8)
    assert read_original_mask(source, 2).dtype == np.uint8
    np.testing.assert_array_equal(read_original_mask(source, 3), mask16)
    assert read_original_mask(source, 3).dtype == np.uint16
    np.testing.assert_array_equal(read_original_mask(source, 4), mask16)

    pan_decoded = read_original_mask(source, 5, key="panoptic_mask")
    assert pan_decoded.dtype == np.int64
    np.testing.assert_array_equal(pan_decoded, expected_pan)

    pan_gray = read_original_mask(source, 6, key="panoptic_mask")
    assert pan_gray.dtype == np.int64
    np.testing.assert_array_equal(pan_gray, mask16.astype(np.int64))

    with pytest.raises(ValueError, match="grayscale PNG"):
        read_original_mask(source, 7)
    with pytest.raises(ValueError, match="grayscale PNG"):
        read_original_mask(source, 8)


def test_restoration_rejects_crop_unknown_record_and_wrong_frame():
    sample = _sample()
    train = _geometry(
        sample, _config(train_crop_size=4, train_resize_range=(5, 5)), train=True
    )
    evaluation = _geometry(sample)
    logits = np.zeros([2, 2, 3], dtype=np.float32)
    with pytest.raises(ValueError, match="no defined scoring inverse"):
        restore_dense_scores(logits, train)
    with pytest.raises(ValueError, match="unsupported geometry version"):
        restore_dense_scores(logits, evaluation | {"version": np.asarray(4, np.int32)})
    with pytest.raises(ValueError, match="scalar"):
        restore_dense_scores(
            logits, evaluation | {"version": np.asarray([1, 3], np.int32)}
        )
    with pytest.raises(ValueError, match="padded model input"):
        restore_dense_scores(logits, evaluation, from_model_input=True)
    with pytest.raises(TypeError, match="before argmax"):
        restore_dense_scores(np.zeros([2, 2, 1], np.int32), evaluation)
    with pytest.raises(ValueError, match="original sample dimensions"):
        replay_dense_geometry(_sample(6, 9), evaluation)


FRAME = (7, 13)


def _spatial_records():
    """Pre-padded, windowed, and flipped training crops plus evaluation canvases."""
    train = _config(
        train_crop_size=8,
        train_resize_range=(5, 14),
        horizontal_flip_probability=0.5,
        patch_size=4,
    )
    records = [
        sample_dense_geometry(FRAME, train, is_training=True, seed=(seed, 3))
        for seed in range(12)
    ]
    for long_side, canvas in ((13, None), (10, (12, 16)), (20, (12, 20))):
        evaluation = _config(eval_long_side=long_side, eval_upscale=True, patch_size=4)
        records.append(
            sample_dense_geometry(
                FRAME, evaluation, is_training=False, eval_canvas=canvas
            )
        )
    assert any(bool(r["horizontal_flip"]) for r in records)
    assert any(not bool(r["horizontal_flip"]) for r in records)
    assert any(np.any(r["pre_padding"] > 0) for r in records)
    assert any(np.all(r["resized_size"] > r["crop_box"][2:]) for r in records)
    return records


def _source_points(view, shape):
    """Original-frame point that each output pixel center maps from."""
    rows, cols = np.indices(shape)
    x = (cols + 0.5 - view.bx) / view.ax
    y = (rows + 0.5 - view.by) / view.ay
    return x, y, (x >= 0) & (x < FRAME[1]) & (y >= 0) & (y < FRAME[0])


@pytest.mark.parametrize("version", [1, 2, 3])
def test_affine_coefficients_map_output_pixel_centers_into_their_sampled_pixels(
    version,
):
    ids = np.arange(FRAME[0] * FRAME[1], dtype=np.int32).reshape(FRAME)
    source_valid = ids % 3 != 0
    for sampled in _spatial_records():
        view = SpatialView(sampled | {"version": np.asarray(version, np.int32)})
        replayed = view.categorical(ids, -1)
        x, y, inside = _source_points(view, replayed.shape)
        np.testing.assert_array_equal(view.source_valid_mask, inside)
        np.testing.assert_array_equal(replayed >= 0, inside)
        np.testing.assert_array_equal(
            replayed[inside] // FRAME[1], np.floor(y[inside] + 1e-9)
        )
        np.testing.assert_array_equal(
            replayed[inside] % FRAME[1], np.floor(x[inside] + 1e-9)
        )

        values, valid = view.float_map(ids + 0.25, -1.0, "nearest", source_valid)
        expected_valid = inside & (replayed % 3 != 0)
        np.testing.assert_array_equal(valid, expected_valid)
        np.testing.assert_array_equal(
            values, np.where(expected_valid, replayed + 0.25, -1.0)
        )


def test_bilinear_float_map_matches_the_affine_reference_with_weighted_taps_valid():
    rng = np.random.default_rng(3)
    field = rng.normal(size=FRAME).astype(np.float32)
    source_valid = rng.random(FRAME) > 0.15
    field[~source_valid] = np.inf
    for record in _spatial_records():
        view = SpatialView(record)
        values, valid = view.float_map(field, -7.0, "bilinear", source_valid)
        x, y, inside = _source_points(view, values.shape)
        # Source positions are small-denominator rationals: snap float noise so
        # exact positions keep a zero weight on their next tap.
        sx = np.clip(np.round(x - 0.5, 9), 0, FRAME[1] - 1)
        sy = np.clip(np.round(y - 0.5, 9), 0, FRAME[0] - 1)
        x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
        x1, y1 = np.minimum(x0 + 1, FRAME[1] - 1), np.minimum(y0 + 1, FRAME[0] - 1)
        taps = [(y0, x0), (y0, x1), (y1, x0), (y1, x1)]
        fx, fy = sx - x0, sy - y0
        weights = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]
        expected_valid = inside & np.logical_and.reduce(
            [source_valid[tap] | (w == 0) for w, tap in zip(weights, taps, strict=True)]
        )
        np.testing.assert_array_equal(valid, expected_valid)
        with np.errstate(invalid="ignore"):
            expected = sum(
                np.where(w > 0, w * field[tap], 0.0)
                for w, tap in zip(weights, taps, strict=True)
            )
        np.testing.assert_allclose(
            values[expected_valid], expected[expected_valid], atol=1e-4
        )
        assert np.all(values[~expected_valid] == -7.0)
        # One channel and more than OpenCV's per-matrix channel cap.
        for channels in (1, 129):
            stacked = view.float_map(
                np.repeat(field[..., None], channels, axis=-1),
                -7.0,
                "bilinear",
                source_valid,
            )[0]
            assert stacked.shape == (*values.shape, channels)
            np.testing.assert_allclose(
                stacked[expected_valid],
                np.repeat(expected[expected_valid][:, None], channels, axis=-1),
                atol=1e-4,
            )


@pytest.mark.parametrize("interpolation", ["nearest", "bilinear"])
def test_vector_maps_scale_displacements_and_flip_their_x_sign(interpolation):
    flow = np.broadcast_to(np.float32([1.5, -2.0]), (*FRAME, 2))
    for record in _spatial_records():
        view = SpatialView(record)
        values, valid = view.vector_map(flow, interpolation)
        scale = record["resized_size"][::-1] / np.asarray(FRAME[::-1])
        sign = -1.0 if bool(record["horizontal_flip"]) else 1.0
        expected = np.float32([1.5, -2.0]) * scale * [sign, 1.0]
        np.testing.assert_array_equal(valid, view.source_valid_mask)
        np.testing.assert_allclose(
            values[valid], np.broadcast_to(expected, (valid.sum(), 2)), rtol=1e-5
        )
        assert np.all(values[~valid] == 0.0)


def _hand_record():
    """Original 4x8 resized to 8x16, cropped at (2, 4) to 6x8, flipped, padded below by 2.

    Hence x' = -2 x + 12 and y' = 2 y - 2, with content x' in [0, 8] and y' in [0, 6].
    """
    sampled = sample_dense_geometry(
        (4, 8),
        _config(train_crop_size=8, train_resize_range=(8, 8), patch_size=2),
        is_training=True,
        seed=(0, 0),
    )
    return sampled | {
        "resized_size": np.int32([8, 16]),
        "crop_box": np.int32([2, 4, 6, 8]),
        "pre_padding": np.int32([0, 0, 0, 0]),
        "post_padding": np.int32([0, 2, 0, 0]),
        "horizontal_flip": np.asarray(True),
        "model_input_size": np.int32([8, 8]),
        "grid_size": np.int32([4, 4]),
    }


def test_boxes_and_intrinsics_follow_a_hand_computed_flipped_crop():
    view = SpatialView(_hand_record())
    assert (view.ax, view.bx, view.ay, view.by) == (-2.0, 12.0, 2.0, -2.0)
    boxes, visible = view.boxes(
        [[1, 2, 3, 3], [5, 0, 6, 2], [0, 0, 0.5, 0.5], [1, 1, 1, 2]]
    )
    np.testing.assert_array_equal(
        boxes, [[6, 2, 8, 4], [0, 0, 2, 2], [8, 0, 8, 0], [8, 0, 8, 2]]
    )
    np.testing.assert_array_equal(visible, [0.5, 0.5, 0.0, 0.0])
    # A prediction reaching into the padding inverts to x in [5, 9], y in [-1, 6].
    overshoot = [[-6, -4, 2, 10]]
    np.testing.assert_array_equal(restore_boxes(overshoot, view.record), [[5, 0, 8, 4]])
    np.testing.assert_array_equal(
        restore_boxes(overshoot, view.record, clip=False), [[5, -1, 9, 6]]
    )
    np.testing.assert_array_equal(
        view.intrinsics([[10, 1, 4], [0, 12, 2], [0, 0, 1]]),
        [[20, -2, 4], [0, 24, 2], [0, 0, 1]],
    )


def _camera_annotations(rng):
    intrinsics = np.array([[9.0, 0.5, 6.0], [0.0, 8.0, 3.5], [0.0, 0.0, 1.0]])
    quaternions = rng.normal(size=(5, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    boxes_3d = np.concatenate(
        [rng.uniform(-3, 3, (5, 3)), rng.uniform(1, 4, (5, 3)), quaternions], axis=1
    )
    return intrinsics, boxes_3d


def test_camera_annotations_mirror_consistently_with_the_pixel_map():
    rng = np.random.default_rng(11)
    intrinsics, boxes_3d = _camera_annotations(rng)
    points = rng.uniform([-3, -3, 2], [3, 3, 9], size=(20, 3))
    rotation = quaternion_to_matrix(boxes_3d[0, 6:])
    extrinsics = np.vstack(
        [np.hstack([rotation, rng.normal(size=(3, 1))]), [0, 0, 0, 1]]
    )
    mirror_x = np.diag([-1.0, 1.0, 1.0])
    for record in _spatial_records():
        view = SpatialView(record)
        flip = bool(record["horizontal_flip"])
        mirror = mirror_x if flip else np.eye(3)

        projected = points @ intrinsics.T
        mapped = projected[:, :2] / projected[:, 2:] * [view.ax, view.ay]
        reprojected = points @ mirror @ view.intrinsics(intrinsics).astype(float).T
        np.testing.assert_allclose(
            reprojected[:, :2] / reprojected[:, 2:],
            mapped + [view.bx, view.by],
            rtol=1e-5,
            atol=1e-4,
        )

        moved = view.boxes_3d(boxes_3d).astype(float)
        np.testing.assert_allclose(moved[:, :3], boxes_3d[:, :3] @ mirror, atol=1e-6)
        np.testing.assert_allclose(moved[:, 3:6], boxes_3d[:, 3:6], atol=1e-6)
        assert np.all(moved[:, 6] >= 0)
        np.testing.assert_allclose(np.linalg.norm(moved[:, 6:], axis=1), 1, atol=1e-6)
        lateral = np.diag([1.0, 1.0, -1.0]) if flip else np.eye(3)
        for before, after in zip(boxes_3d, moved, strict=True):
            np.testing.assert_allclose(
                quaternion_to_matrix(after[6:]),
                mirror @ quaternion_to_matrix(before[6:]) @ lateral,
                atol=1e-5,
            )

        world = np.c_[points, np.ones(len(points))] @ extrinsics.T
        camera = np.c_[points @ mirror, np.ones(len(points))]
        np.testing.assert_allclose(
            camera @ view.extrinsics(extrinsics).astype(float).T, world, atol=1e-5
        )


@pytest.mark.parametrize("train", [False, True])
def test_restoration_inverts_boxes_camera_annotations_and_flow(train):
    rng = np.random.default_rng(23)
    if train:
        # The crop exceeds the resized frame, so every original box stays visible.
        config = _config(
            train_crop_size=16,
            train_resize_range=(5, 8),
            horizontal_flip_probability=1.0,
            patch_size=4,
        )
        record = sample_dense_geometry(FRAME, config, is_training=True, seed=(4, 1))
    else:
        config = _config(eval_long_side=10, patch_size=4)
        record = sample_dense_geometry(
            FRAME, config, is_training=False, eval_canvas=(12, 16)
        )
    view = SpatialView(record)
    corners = np.sort(rng.uniform(0, 1, (6, 2, 2)), axis=1) * FRAME[::-1]
    boxes = corners.reshape(6, 4)
    intrinsics, boxes_3d = _camera_annotations(rng)
    np.testing.assert_allclose(
        restore_boxes(view.boxes(boxes)[0], record), boxes, atol=1e-5
    )
    np.testing.assert_allclose(
        restore_intrinsics(view.intrinsics(intrinsics), record), intrinsics, atol=1e-5
    )
    # Quaternions come back with the canonical sign w >= 0.
    canonical = boxes_3d.copy()
    canonical[canonical[:, 6] < 0, 6:] *= -1
    np.testing.assert_allclose(
        restore_boxes_3d(view.boxes_3d(boxes_3d), record), canonical, atol=1e-6
    )

    flow = np.broadcast_to(np.float32([1.5, -2.0]), (*FRAME, 2))
    forward = view.vector_map(flow, "nearest")[0]
    if train:
        with pytest.raises(ValueError, match="no defined scoring inverse"):
            restore_flow(forward, record, from_model_input=True)
    else:
        np.testing.assert_allclose(
            restore_flow(forward, record, from_model_input=True), flow, rtol=1e-6
        )


def test_host_transforms_picklable_and_non_recorded_mask_synced_ra_ta():
    cfg = _config(train_crop_size=8, train_resize_range=(8, 12), patch_size=4)
    val_tx = pickle.loads(
        pickle.dumps(
            ValidateDenseSample(targets=(_semantic(),), keep_original_annotations=True)
        )
    )
    geo_tx = pickle.loads(
        pickle.dumps(
            DenseGeometryTransform(cfg, targets=(_semantic(),), is_training=True)
        )
    )
    raw_sample = _sample(10, 14)
    sample = val_tx(raw_sample, None)
    np.testing.assert_array_equal(
        sample["original"]["semantic"]["mask"], raw_sample["mask"]
    )
    view = geo_tx(sample, np.random.default_rng(7))
    assert view["image"].shape == (8, 8, 3)

    # Non-recorded paired crop + mask-synced RA/TA works on raw mask tensors.
    crop_tx = pickle.loads(
        pickle.dumps(
            PairedSegmentationCropTransform(
                image_size=16, crop_type="random_resized", mask_fill_value=255
            )
        )
    )
    eval_tx = pickle.loads(
        pickle.dumps(
            PairedSegmentationEvalTransform(
                image_size=16, patch_align=True, patch_size=8, mask_fill_value=255
            )
        )
    )
    raw = _sample(20, 24, dtype=np.uint8)
    cropped = crop_tx(raw, np.random.default_rng(1))
    assert cropped["image"].shape == (16, 16, 3)
    assert cropped["mask"].shape == (16, 16)
    # Without eval_canvas, patch_align fits each image into the 16x16 patch-aligned
    # square: 20x24 resizes to 16x19 on the short side, then shrinks to 13x16.
    assert eval_tx.eval_canvas == (16, 16)
    eval_out = eval_tx(raw, None)
    assert eval_out["image"].shape == (16, 16, 3)
    assert eval_out["mask"].shape == (16, 16)
    assert np.all(eval_out["mask"][13:] == 255)
    assert np.all(eval_out["image"][13:] == 0)

    ra = RandAugment(
        num_layers=2, magnitude=12, apply_to_mask=True, mask_fill_value=255
    )
    ta = TrivialAugment(apply_to_mask=True, mask_fill_value=255)
    out_ra = ra(cropped, np.random.default_rng(2))
    out_ta = ta(cropped, np.random.default_rng(3))
    assert out_ra["mask"].shape == (16, 16) and out_ra["mask"].dtype == np.uint8
    assert out_ta["mask"].shape == (16, 16) and out_ta["mask"].dtype == np.uint8

    # Affine RA/TA is forbidden on recorded-geometry or panoptic samples.
    with pytest.raises(ValueError, match="recorded-geometry or panoptic"):
        ra(view, np.random.default_rng(4))
    with pytest.raises(ValueError, match="recorded-geometry or panoptic"):
        ta(view, np.random.default_rng(5))
    pan_sample = {
        "image": np.zeros((16, 16, 3), np.uint8),
        "panoptic_mask": np.zeros((16, 16), np.int64),
    }
    with pytest.raises(ValueError, match="recorded-geometry or panoptic"):
        ra(pan_sample, np.random.default_rng(6))
