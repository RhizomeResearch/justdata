"""Build one recorded semantic view with compact host targets expanded on device."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import Any

import numpy as np

import justdata
from justdata.core.specs import LoaderOptions, TopologySpec
import justdata.vision  # noqa: F401
from justdata.vision.host.geometry import DenseGeometryConfig
from justdata.vision.specs import VisionSegmentationSpec


class _SyntheticSemanticSource:
    """Single-record in-memory RecordSource for offline segmentation inspection."""

    def __init__(self) -> None:
        self._sample = {
            "image": np.zeros((3, 5, 3), dtype=np.uint8),
            "mask": np.asarray(
                [[0, 0, 255, 2, 2], [0, 1, 255, 2, 2], [0, 0, 255, 2, 2]],
                dtype=np.int32,
            ),
            "metadata": {"example_id": "synthetic-1"},
        }

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index != 0:
            raise IndexError(index)
        return {
            "image": self._sample["image"].copy(),
            "mask": self._sample["mask"].copy(),
            "metadata": dict(self._sample["metadata"]),
        }

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        if index != 0:
            raise IndexError(index)
        return dict(self._sample["metadata"])

    def source_digest(self) -> str:
        return hashlib.sha256(b"synthetic-semantic-targets-example").hexdigest()


def main() -> None:
    source = _SyntheticSemanticSource()
    spec = VisionSegmentationSpec(
        recorded_geometry=True,
        geometry=DenseGeometryConfig(
            class_values=(0, 1, 2),
            ignore_value=255,
            eval_long_side=8,
            patch_size=4,
        ),
        normalize_image=False,
        emit_semantic_targets=True,
    )
    bundle = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=1,
            mode="eval",
            num_workers=0,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
    )
    with bundle.iter_ready() as batches:
        batch = next(iter(batches))

    record_idx = int(np.asarray(batch["global_record_index"])[0])
    example_id = source.get_record_metadata(record_idx)["example_id"]
    print("sample:", example_id)
    print("class IDs:", np.asarray(batch["targets"]["class_ids"])[0])
    print("present slots:", np.asarray(batch["targets"]["target_valid_mask"])[0])
    print("target_index_map shape:", tuple(batch["targets"]["target_index_map"].shape))
    print("expanded masks shape:", tuple(batch["targets"]["masks"].shape))
    print(
        "valid pixels:",
        int(np.sum(np.asarray(batch["targets"]["pixel_valid_mask"], dtype=np.int32))),
    )


if __name__ == "__main__":
    main()
