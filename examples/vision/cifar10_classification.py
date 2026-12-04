"""Load CIFAR-10 for training with a local Arrow IPC host cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import justdata
from justdata.core.cache import CachePolicy
from justdata.core.specs import LoaderOptions
from justdata.sources import from_hf
import justdata.vision  # noqa: F401
from justdata.vision.specs import VisionClassificationSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/tmp/justdata-cache/cifar10-train"),
        help="Directory for the stage-typed Arrow IPC host cache.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    args.cache_dir.parent.mkdir(parents=True, exist_ok=True)
    spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
    # CIFAR-10 is small enough to cache decoded host-preprocessed records on local disk;
    # cutpoint="auto" stops before stochastic training crops and augmentations.
    cache = CachePolicy(
        args.cache_dir,
        cutpoint="auto",
        max_bytes=512 * 1024**2,
        max_examples=60_000,
    )
    # The Hub CIFAR-10 stores images under "img"; project it onto the canonical "image" key.
    cifar10 = from_hf("uoft-cs/cifar10", split="train", columns={"image": "img"})
    bundle = justdata.load(
        cifar10,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="train",
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
        cache=cache,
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
