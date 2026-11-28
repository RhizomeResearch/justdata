from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pytest
import tensorflow as tf

import justdata.vision  # noqa: F401
from justdata.core import get_pipeline, load_ds


@dataclass(frozen=True)
class VisionPipelineContract:
    dataset: str
    task: str
    dataset_type: str
    image_shape: tuple[int, ...]
    label_shape: tuple[int, ...]


VISION_PIPELINE_CONTRACTS = (
    VisionPipelineContract(
        "cifar10", "classification", "validation", (3, 32, 32), (10,)
    ),
    VisionPipelineContract("cifar10", "classification", "train", (3, 32, 32), (10,)),
    VisionPipelineContract("kitti_road", "segmentation", "validation", (3, 32, 32), ()),
    VisionPipelineContract("kitti_road", "segmentation", "train", (3, 32, 32), ()),
)


def _load_contract(contract, raw_ds, *, seed=17, as_numpy=False):
    pipeline = get_pipeline(
        dataset=contract.dataset,
        aug_kwargs={"image_size": 32},
        postproc_kwargs={"image_size": 32, "val_resize_size": None},
    )
    with patch("justdata.core.loader.fetch_ds", return_value=raw_ds):
        return load_ds(
            dataset_names_arg="synthetic",
            splits_arg=contract.dataset_type,
            dataset_type=contract.dataset_type,
            batch_size=2,
            seed=seed,
            num_classes=10,
            pipeline=pipeline,
            cache_dataset=False,
            deterministic=True,
            shuffle_buffer=1,
            metadata_mode="numeric_only",
            as_numpy=as_numpy,
        )


@pytest.mark.parametrize(
    "contract",
    VISION_PIPELINE_CONTRACTS,
    ids=lambda case: f"vision-{case.dataset}-{case.dataset_type}",
)
def test_vision_pipeline_contract_end_to_end(contract, make_synthetic_vision_ds):
    raw_ds = make_synthetic_vision_ds(task=contract.task)
    ds, cardinality = _load_contract(contract, raw_ds)
    batches = list(ds)

    assert cardinality == 2
    assert len(batches) == 2
    assert batches[0]["image"].shape == (2, *contract.image_shape)
    assert batches[0]["image"].dtype == tf.float32
    assert batches[0]["label"].shape == (2, *contract.label_shape)
    assert "camera_id" in batches[0]["metadata"]
    assert "camera_name" not in batches[0]["metadata"]
    np.testing.assert_array_equal(batches[-1]["padding_mask"], [True, False])
    if contract.task == "segmentation":
        assert batches[0]["mask"].shape == (2, 32, 32)
        assert batches[0]["mask"].dtype.is_integer


@pytest.mark.parametrize("dataset_type", ["validation", "train"])
def test_vision_pipeline_contract_is_seeded_and_supports_numpy(
    dataset_type, make_synthetic_vision_ds
):
    contract = next(
        case
        for case in VISION_PIPELINE_CONTRACTS
        if case.dataset == "cifar10" and case.dataset_type == dataset_type
    )

    def snapshot():
        raw_ds = make_synthetic_vision_ds(task="classification")
        iterator, _ = _load_contract(contract, raw_ds, seed=23, as_numpy=True)
        return list(iterator)

    first = snapshot()
    second = snapshot()
    assert isinstance(first[0]["image"], np.ndarray)
    for left, right in zip(first, second):
        np.testing.assert_allclose(left["image"], right["image"])
        np.testing.assert_allclose(left["label"], right["label"])


# ---------------------------------------------------------------------------
# v2.0 PipelineSpec end-to-end contracts (classification, semantic, panoptic)
# ---------------------------------------------------------------------------


def _make_v2_dense_semantic_source(num_examples: int = 3):
    from loader_harness import InMemoryRecordSource

    records = []
    for idx in range(num_examples):
        rng = np.random.default_rng(idx + 200)
        image = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
        mask = np.zeros((24, 32), dtype=np.uint8)
        mask[:, 10:20] = 1
        mask[:, 20:30] = 2
        mask[:, 30:] = 255
        records.append(
            {
                "image": image,
                "mask": mask,
                "metadata": {
                    "example_id": f"seg-{idx}",
                    "camera_id": np.int32(idx),
                    "camera_name": f"cam-{idx}",
                    "height": np.int32(24),
                    "width": np.int32(32),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="v2-contract-seg")


def _make_v2_panoptic_source(num_examples: int = 3):
    from loader_harness import InMemoryRecordSource

    records = []
    for idx in range(num_examples):
        rng = np.random.default_rng(idx + 300)
        image = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
        pmask = np.ones((24, 32), dtype=np.int64)
        pmask[:, 12:24] = 3
        pmask[:, 24:30] = 65547
        pmask[:, 30:] = 0
        segments = {
            "segment_ids": np.asarray([1, 3, 65547], dtype=np.int64),
            "category_ids": np.asarray([1, 3, 11], dtype=np.int32),
            "is_crowd": np.asarray([False, False, False], dtype=np.bool_),
            "valid_mask": np.asarray([True, True, True], dtype=np.bool_),
        }
        records.append(
            {
                "image": image,
                "panoptic_mask": pmask,
                "segments": segments,
                "metadata": {
                    "example_id": f"pan-{idx}",
                    "camera_id": np.int32(idx),
                    "camera_name": f"cam-{idx}",
                    "height": np.int32(24),
                    "width": np.int32(32),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="v2-contract-pan")


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_v2_non_recorded_kitti_road_pipeline_contract_end_to_end(mode):
    import justdata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionSegmentationSpec

    source = _make_v2_dense_semantic_source(num_examples=3)
    spec = VisionSegmentationSpec.from_preset("kitti_road").replace(image_size=32)
    bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode=mode,
            seed=17,
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
    )
    assert bundle.cardinality == 2
    with bundle.iter_ready() as it:
        batches = list(it)
    assert len(batches) == 2
    assert batches[0]["image"].shape == (2, 3, 32, 32)
    assert batches[0]["image"].dtype == np.float32
    assert batches[0]["mask"].shape == (2, 32, 32)
    assert "camera_id" in batches[0]["metadata"]
    assert "camera_name" not in batches[0]["metadata"]
    np.testing.assert_array_equal(
        np.asarray(batches[-1]["padding_mask"]), [True, False]
    )


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_v2_recorded_segmentation_pipeline_contract_end_to_end(mode):
    import justdata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionSegmentationSpec

    source = _make_v2_dense_semantic_source(num_examples=3)
    preset = VisionSegmentationSpec.from_preset("segmentation_a2")
    assert preset.geometry is not None
    spec = preset.replace(
        geometry=preset.geometry.replace(
            class_values=(0, 1, 2),
            ignore_value=255,
            train_crop_size=32,
            eval_long_side=32,
            patch_size=16,
        ),
        eval_canvas=(32, 32),
    )
    bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode=mode,
            seed=17,
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
    )
    assert bundle.cardinality == 2
    with bundle.iter_ready() as it:
        batches = list(it)
    assert len(batches) == 2
    assert batches[0]["image"].shape == (2, 3, 32, 32)
    assert batches[0]["targets"]["target_index_map"].shape == (2, 32, 32)
    assert batches[0]["targets"]["target_index_map"].dtype == np.int16
    assert batches[0]["targets"]["masks"].shape == (2, 3, 32, 32)
    assert batches[0]["targets"]["masks"].dtype == np.bool_
    assert "camera_id" in batches[0]["metadata"]
    assert "camera_name" not in batches[0]["metadata"]
    # Sentinel row must have -1 index map and all-False expanded masks.
    np.testing.assert_array_equal(
        np.asarray(batches[-1]["padding_mask"]), [True, False]
    )
    assert np.all(np.asarray(batches[-1]["targets"]["target_index_map"][1]) == -1)
    assert not np.any(np.asarray(batches[-1]["targets"]["masks"][1]))


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_v2_panoptic_pipeline_contract_end_to_end(mode):
    import justdata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.host.geometry import PanopticGeometryConfig
    from justdata.vision.specs import PhotometricDistortionConfig, VisionPanopticSpec

    source = _make_v2_panoptic_source(num_examples=3)
    spec = VisionPanopticSpec(
        geometry=PanopticGeometryConfig(
            train_crop_size=32,
            train_resize_range=None,
            train_scale_range=(0.5, 2.0),
            eval_long_side=32,
            patch_size=16,
        ),
        class_values=(1, 3, 11),
        thing_class_values=(11,),
        void_value=0,
        max_segments=6,
        eval_canvas=(32, 32),
        photometric=PhotometricDistortionConfig(),
    )
    bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode=mode,
            seed=23,
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
    )
    assert bundle.cardinality == 2
    with bundle.iter_ready() as it:
        batches = list(it)
    assert len(batches) == 2
    assert batches[0]["image"].shape == (2, 3, 32, 32)
    assert batches[0]["panoptic_mask"].shape == (2, 32, 32)
    assert batches[0]["segments"]["segment_ids"].shape == (2, 6)
    assert batches[0]["targets"]["target_index_map"].shape == (2, 32, 32)
    assert batches[0]["targets"]["masks"].shape == (2, 6, 32, 32)
    np.testing.assert_array_equal(
        np.asarray(batches[-1]["padding_mask"]), [True, False]
    )
    assert np.all(np.asarray(batches[-1]["targets"]["target_index_map"][1]) == -1)
    assert not np.any(np.asarray(batches[-1]["targets"]["masks"][1]))
