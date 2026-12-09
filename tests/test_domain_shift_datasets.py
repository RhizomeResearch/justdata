"""Release-layout fixtures for the public builders, host decode and device batches."""

import csv
import hashlib
import json
import os

import numpy as np
from PIL import Image
import pytest

import xylax
from xylax.core.specs import LoaderOptions
from xylax.vision import SemanticTargetConfig, VisionClassificationSpec, VisionDenseSpec
from xylax.vision.datasets import (
    from_acdc,
    from_muses,
    from_polypgen,
    from_real_iad,
    from_wild_time_fmow,
)
from xylax.vision.host import restore_dense_ids, sample_dense_geometry


def write_image(root, path, array):
    dest = root / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(dest)


def test_binary_threshold_is_reusable_and_only_confirmed_negatives_are_labeled():
    semantic = SemanticTargetConfig(class_values=(0, 1), foreground_threshold=42)
    np.testing.assert_array_equal(
        semantic.decode_mask({"mask": np.uint8([[0, 41, 42, 255]])}), [[0, 0, 1, 1]]
    )
    assert semantic.decode_mask({}) is None
    np.testing.assert_array_equal(
        semantic.decode_mask({"metadata": {"known_background": True}}, image_hw=(1, 2)),
        [[0, 0]],
    )


@pytest.mark.parametrize(
    ("name", "native", "resized"),
    [
        ("real_iad_anomaly", (256, 256), (1024, 1024)),
        ("polypgen_semantic", (288, 384), (384, 512)),
    ],
)
def test_whole_frame_presets_use_the_same_content_scale_in_train_and_eval(
    name, native, resized
):
    geometry = VisionDenseSpec.from_preset(name).geometry
    for training in (True, False):
        view = sample_dense_geometry(native, geometry, is_training=training, seed=7)
        np.testing.assert_array_equal(view["resized_size"], resized)


def batch(source, preset, *, mode="eval"):
    spec = VisionDenseSpec.from_preset(preset)
    spec = spec.replace(
        geometry=spec.geometry.replace(
            train_crop_size=4,
            train_resize_range=None,
            train_scale_range=(1.0, 1.0),
            horizontal_flip_probability=1.0,
            eval_long_side=4,
            eval_canvas=(4, 4),
            patch_size=1,
        )
    )
    assert VisionDenseSpec.from_json(spec.to_json()) == spec
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(
            mode=mode, global_batch_size=len(source), num_workers=0
        ),
    )
    with bundle.iter_ready() as batches:
        return next(batches)


def test_real_iad_manifest_normal_and_defective_views(tmp_path):
    root = tmp_path
    normal = "OK/S0001/audiojack_0001_OK_C1_time.jpg"
    defect = "NG/HS/S1013/audiojack_1013_NG_HS_C2_time.jpg"
    mask = defect.replace(".jpg", ".png")
    manifest = root / "realiad_jsons/realiad_jsons/audiojack.json"
    manifest.parent.mkdir(parents=True)
    samples = [
        {
            "category": "audiojack",
            "image_path": path,
            "anomaly_class": kind,
            "mask_path": gt,
        }
        for path, kind, gt in [(normal, "OK", None), (defect, "HS", mask)]
    ]
    manifest.write_text(json.dumps({"train": samples[:1], "test": samples}))
    prefix = root / "realiad_1024/audiojack"
    for path in (normal, defect):
        write_image(prefix, path, np.zeros((2, 4, 3)))
    write_image(prefix, mask, [[0, 0, 0, 1], [0, 0, 0, 255]])
    source = from_real_iad(root, category="audiojack", split="test")
    assert [source[i]["label"] for i in range(2)] == [0, 1]
    meta = source.get_record_metadata(1)
    assert (meta["object_id"], meta["camera_id"]) == ("audiojack/NG/HS/S1013", 2)
    result = batch(source, "real_iad_anomaly")
    ids = np.asarray(result["semantic"]["target_index_map"])
    np.testing.assert_array_equal(ids[0, :2], np.zeros((2, 4)))
    np.testing.assert_array_equal(ids[1, :2], [[0, 0, 0, 1]] * 2)
    assert (ids[:, 2:] == -1).all()
    # A border defect survives whole-frame training and moves with the horizontal flip.
    train = batch(source, "real_iad_anomaly", mode="train")
    row = np.flatnonzero(np.asarray(train["global_record_index"]) == 1).item()
    values = np.asarray(train["semantic"]["target_index_map"])[row]
    assert (values[:, 0] == 1).sum() == 2
    samples[1]["mask_path"] = None
    manifest.write_text(json.dumps({"test": samples}))
    with pytest.raises(ValueError, match="has no mask"):
        from_real_iad(root, category="audiojack", split="test")


def test_polypgen_center_holdout_keeps_sequences_and_decodes_jpeg_before_geometry(
    tmp_path,
):
    pixels = [[5, 5, 245, 245]] * 2
    pairs = [
        ("data_C3", "C3", "C3_EndoCV2021_00489_"),
        ("sequenceData/positive/seq15", "seq15", "a"),
        ("sequenceData/positive/seq16", "seq16", "b"),
    ]
    for directory, group, frame in pairs:
        write_image(tmp_path, f"{directory}/images_{group}/{frame}.jpg", pixels)
        write_image(
            tmp_path, f"{directory}/masks_{group}/{frame.rstrip('_')}_mask.jpg", pixels
        )
    for group in ("seq13_neg", "seq14_neg"):
        write_image(tmp_path, f"sequenceData/negativeOnly/{group}/0.jpg", pixels)
    train = from_polypgen(tmp_path, split="train")
    test = from_polypgen(tmp_path, split="test")
    assert [train.get_record_metadata(i)["group"] for i in range(len(train))] == [
        "C3",
        "seq15",
        "seq13_neg",
    ]
    assert [test.get_record_metadata(i)["group"] for i in range(len(test))] == [
        "seq16",
        "seq14_neg",
    ]
    maps = np.asarray(batch(test, "polypgen_semantic")["semantic"]["target_index_map"])
    np.testing.assert_array_equal(maps[0, :2], [[0, 0, 1, 1]] * 2)
    assert not maps[1, :2].any()
    semantic = VisionDenseSpec.from_preset("polypgen_semantic").semantic
    for i in range(len(test)):
        np.testing.assert_array_equal(semantic.decode_mask(test[i]), maps[i, :2])
    write_image(
        tmp_path, "sequenceData/positive/seq16/images_seq16/unpaired.jpg", pixels
    )
    with pytest.raises(FileNotFoundError, match="unpaired"):
        from_polypgen(tmp_path, split="test")


def test_acdc_invalid_pixels_can_still_have_semantic_labels(tmp_path):
    directory = "fog/val/sequence"
    image = [[0, 20, 200, 200]] * 2
    write_image(tmp_path, f"rgb_anon/{directory}/frame_rgb_anon.png", image)
    write_image(
        tmp_path, f"gt/{directory}/frame_gt_labelTrainIds.png", [[0, 7, 18, 255]] * 2
    )
    write_image(tmp_path, f"gt/{directory}/frame_gt_invIds.png", [[0, 1, 0, 1]] * 2)
    source = from_acdc(tmp_path, split="val", weather="fog")
    for mode in ("train", "eval"):
        result = batch(source, "acdc_semantic", mode=mode)
        valid = np.asarray(result["source_valid_mask"])
        slots = np.asarray(result["semantic"]["target_index_map"])[valid].reshape(2, 4)
        levels = np.asarray(result["uncertainty"]["map"])[valid].reshape(2, 4)
        col = slice(None, None, -1 if mode == "train" else 1)
        np.testing.assert_array_equal(slots[:, col], [[0, 7, 18, -1]] * 2)
        np.testing.assert_array_equal(levels[:, col], [[0, 1, 0, 1]] * 2)
    write_image(tmp_path, "rgb_anon/fog/test/sequence/t_rgb_anon.png", image)
    unseen = batch(from_acdc(tmp_path, split="test"), "acdc_semantic")
    assert not unseen["uncertainty"]["available"][0]
    assert not unseen["semantic"]["supervision_valid"][0]


def test_muses_panoptic_roundtrip_and_optional_sensor_packages(tmp_path):
    frame = "REC0011_frame_101391"
    directory = "val/fog/day"
    rgb_path = f"frame_camera/{directory}/{frame}_frame_camera.png"
    unc_path = f"gt_uncertainty/{directory}/{frame}_gt_uncertainty.png"
    scene = {
        "split": "val",
        "weather": "fog",
        "time_of_day": "day",
        "path_to_frame_camera": rgb_path,
        "path_to_gt_uncertainty": unc_path,
        "path_to_lidar": "lidar/uninstalled.bin",
    }
    (tmp_path / "meta.json").write_text(json.dumps({frame: scene}))
    write_image(tmp_path, rgb_path, np.zeros((2, 4, 3)))
    write_image(tmp_path, unc_path, [[0, 127, 255, 0]] * 2)
    write_image(
        tmp_path,
        f"gt_semantic/{directory}/{frame}_gt_labelTrainIds.png",
        [[0, 13, 13, 255]] * 2,
    )
    png = f"{directory}/{frame}_gt_panoptic.png"
    colors = [[1, 0, 0], [1, 1, 1], [1, 1, 1], [0, 0, 0]]
    write_image(tmp_path, f"gt_panoptic/{png}", [colors] * 2)
    segments = [
        {"id": 1, "category_id": 7, "iscrowd": 0},
        {"id": 65793, "category_id": 26, "iscrowd": 0},
    ]
    (tmp_path / "gt_panoptic/val.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": frame, "file_name": rgb_path.removeprefix("frame_camera/")}
                ],
                "annotations": [
                    {"image_id": frame, "file_name": png, "segments_info": segments}
                ],
            }
        )
    )
    semantic = batch(from_muses(tmp_path, split="val"), "muses_semantic")
    assert not semantic["uncertainty"]["available"][0]
    np.testing.assert_array_equal(
        semantic["semantic"]["target_index_map"][0, 0], [0, 13, 13, -1]
    )
    source = from_muses(tmp_path, split="val", task="panoptic", uncertainty=True)
    assert source.get_record_metadata(0)["path_to_lidar"] == "lidar/uninstalled.bin"
    result = batch(source, "muses_panoptic")
    geo = {key: value[0] for key, value in result["geometry"].items()}
    for ids, expected in (
        (result["panoptic"]["mask"][0], [1, 65793, 65793, 0]),
        (result["uncertainty"]["map"][0], [0, 127, 255, 0]),
    ):
        np.testing.assert_array_equal(
            restore_dense_ids(ids, geo, from_model_input=True), [expected] * 2
        )
    coarse = np.int64([[65793, 2**40], [0, 0]])
    np.testing.assert_array_equal(
        restore_dense_ids(coarse, geo), [[65793, 65793, 2**40, 2**40]] * 2
    )


def test_wild_time_ids_labels_order_and_temporal_boundaries(tmp_path):
    with (tmp_path / "rgb_metadata.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(("split", "timestamp", "category"))
        for split, year, name in [
            ("val", 2012, "zoo"),
            ("seq", 2012, "airport"),
            ("train", 2012, "dam"),
            ("test", 2012, "gas_station"),
            ("train", 2013, "airport"),
            *(("val", 2013, "airport") for _ in range(10)),
            ("val", 2016, "airport"),
            ("test", 2016, "zoo"),
        ]:
            writer.writerow((split, f"{year}-01-01T00:00:00Z", name))

    def select(years, split):
        table = from_wild_time_fmow(tmp_path, years=years, split=split).table
        return table["image_id"].to_pylist(), table["label"].to_pylist()

    assert select([2012], "train") == ([2, 0], [12, 61])
    assert select([2012], "heldout") == ([3], [20])
    assert select([2012, 2016], "all") == ([2, 0, 3, 16], [12, 61, 20, 61])
    assert select([2013], "train")[0] == [7, 13, 9, 14, 6, 11, 12, 8, 5]
    assert select([2013], "heldout")[0] == [10]
    assert select([2013], "all")[0] == list(range(5, 15))
    write_image(tmp_path, "images/rgb_img_16.png", np.full((224, 224, 3), [255, 0, 0]))
    source = from_wild_time_fmow(tmp_path, years=[2016], split="all")
    for mode in ("eval", "train"):
        bundle = xylax.load(
            source,
            VisionClassificationSpec.from_preset("wilds:fmow"),
            loader_options=LoaderOptions(global_batch_size=1, mode=mode, num_workers=0),
        )
        with bundle.iter_ready() as it:
            result = next(it)
        assert result["image"].shape == (1, 3, 224, 224)
        assert int(result["label"][0]) == 61
        np.testing.assert_allclose(
            result["image"][0, :, 0, 0],
            [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225],
            rtol=1e-6,
        )


@pytest.mark.live_sources
@pytest.mark.parametrize(
    ("split", "expected"),
    [
        ("train", "05b77bcd4ac93ddbcce203a964c7c85c8880825c9e913f46ad6b775afc0f03b4"),
        ("heldout", "a71bcdf648613af3e5988a7e8a786e9260623d13bcf5851be17ee835e2d69719"),
        ("all", "b3bb2c9c421478de01ecc4b4bd83fb5fc5b71d475690c37cad03425f1c8e61aa"),
    ],
)
def test_wild_time_matches_published_index(split, expected):
    root = os.getenv("XYLAX_FMOW_ROOT")
    if not root:
        pytest.skip(
            "set XYLAX_FMOW_ROOT to the directory containing WILDS v1.1 rgb_metadata.csv"
        )
    # Oracle: Wild-Time fmow.pkl (SHA-256 7af3531583ac0ad97ecb5caabc9dc912341a49493dc27cdcb2d6e441b3f3c4ed).
    # Stack (2002 + environment, image_idxs, labels) in environment and original row order for each upstream mode.
    table = from_wild_time_fmow(root, years=range(2002, 2018), split=split).table
    triples = np.column_stack(
        [table[name] for name in ("year", "image_id", "label")]
    ).astype("<i8")
    assert hashlib.sha256(triples.tobytes()).hexdigest() == expected
