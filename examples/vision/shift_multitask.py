"""Load SHIFT with every selected annotation as one multi-task VisionDenseSpec batch.

Needs the discrete SHIFT files under ``--root`` in the Hugging Face repository layout
(``--root/discrete/images/<split>/<view>/``), fetched with
``hf download RhizomeResearch/SHIFT --repo-type dataset --local-dir <root>
discrete/images/<split>/<view>/...`` or by loading with ``download=True``. The URI form
reads ``<data_dir>/shift``, so with ``--root <data_dir>/shift`` it is
``xylax.load("shift:front?annotations=semseg,depth", spec, split="val", data_dir=<data_dir>)``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import get_args

import jax
import numpy as np

import xylax
from xylax.core.specs import LoaderOptions
from xylax.vision.host.geometry import restore_boxes
from xylax.vision.host.sources import (
    SHIFT_INSTANCE_CLASS_VALUES,
    SHIFT_SEMANTIC_CLASS_VALUES,
    ShiftAnnotation,
    ShiftSplit,
    ShiftView,
    load_shift_splits,
)
from xylax.vision.specs import (
    CameraTargetConfig,
    DepthTargetConfig,
    FlowTargetConfig,
    InstanceTargetConfig,
    SemanticTargetConfig,
    VisionDenseSpec,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--view", choices=get_args(ShiftView), default="front")
    parser.add_argument("--split", choices=get_args(ShiftSplit), default="val")
    all_annotations = ",".join(get_args(ShiftAnnotation))
    parser.add_argument(
        "--annotations",
        default=all_annotations,
        help=f"Comma-separated subset of {all_annotations} (default: all).",
    )
    parser.add_argument("--max-batches", type=int, default=1)
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Where to write the Arrow frame index (default: under --root).",
    )
    args = parser.parse_args()

    annotations = [name for name in args.annotations.split(",") if name]
    (source,) = load_shift_splits(
        args.view,
        [args.split],
        annotations=annotations,
        root=args.root,
        index_dir=args.index_dir,
    )
    # Each family needs its annotation; boxes, class/track ids, and camera always come
    # with det_2d.json.
    spec = VisionDenseSpec.from_preset("segmentation_a2").replace(
        semantic=SemanticTargetConfig(class_values=SHIFT_SEMANTIC_CLASS_VALUES)
        if "semseg" in annotations
        else None,
        instances=InstanceTargetConfig(
            class_values=SHIFT_INSTANCE_CLASS_VALUES,
            track_ids=True,
            masks="det_insseg_2d" in annotations,
            boxes_3d="det_3d" in annotations,
        ),
        depth=DepthTargetConfig() if "depth" in annotations else None,
        flow=FlowTargetConfig() if "flow" in annotations else None,
        camera=CameraTargetConfig(extrinsics=True),
    )
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", seed=0),
    )
    print(source.describe_source())
    with bundle.iter_ready() as batches:
        for _, batch in zip(range(args.max_batches), batches, strict=False):
            for path, leaf in jax.tree_util.tree_leaves_with_path(batch):
                print(f"{jax.tree_util.keystr(path)}: {leaf.dtype}{list(leaf.shape)}")
            # Ground-truth boxes stand in for a detector's model-input predictions.
            record = {k: np.asarray(v)[0] for k, v in batch["geometry"].items()}
            count = int(batch["instances"]["num_instances"][0])
            boxes = np.asarray(batch["instances"]["boxes"])[0, :count]
            print("first boxes in model-input pixels:\n", boxes[:3])
            print("restored to original pixels:\n", restore_boxes(boxes, record)[:3])


if __name__ == "__main__":
    main()
