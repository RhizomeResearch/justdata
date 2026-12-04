"""Load an ImageNet-style ``<split>/<synset>/<image>`` tree with ``from_folder``.

Expected layout (any image extension Pillow decodes)::

    <root>/train/n01440764/n01440764_10026.JPEG
    <root>/val/n01440764/ILSVRC2012_val_00000293.JPEG

Class indices come from the sorted union of synset directories across sibling split
directories, so a ``val`` split missing some synsets keeps the same label mapping as
``train``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import justdata
from justdata.core.specs import LoaderOptions
from justdata.sources import from_folder
import justdata.vision  # noqa: F401
from justdata.vision.specs import VisionClassificationSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Dataset root holding split folders.")
    parser.add_argument("--split", default="train")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    source = from_folder(
        args.root,
        split=args.split,
        layout="class_folders",
        dataset_name="imagenet",
    )
    spec = VisionClassificationSpec.from_preset("imagenet_resnet").replace(
        num_classes=args.num_classes,
    )
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="train" if args.split == "train" else "eval",
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
    )
    print(bundle.describe())
    with bundle.iter_ready() as batches:
        first = next(iter(batches))
    print(
        f"batches={bundle.cardinality} image={tuple(first['image'].shape)} "
        f"label={tuple(first['label'].shape)}"
    )


if __name__ == "__main__":
    main()
