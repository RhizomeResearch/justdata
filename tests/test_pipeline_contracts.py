"""End-to-end PipelineSpec contract for non-recorded paired segmentation."""

from __future__ import annotations

import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
import xylax
from xylax.core.specs import LoaderOptions, TopologySpec
import xylax.vision  # noqa: F401
from xylax.vision.specs import VisionPairedSegmentationSpec


def _make_v2_dense_semantic_source(num_examples: int = 3) -> InMemoryRecordSource:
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


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_v2_non_recorded_kitti_road_pipeline_contract_end_to_end(mode: str) -> None:
    source = _make_v2_dense_semantic_source(num_examples=3)
    spec = VisionPairedSegmentationSpec.from_preset("kitti_road").replace(image_size=32)
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode=mode,  # type: ignore[arg-type]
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
