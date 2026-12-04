"""Load WILDS FMoW with an auto-gated local-SSD Arrow IPC cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import justdata
from justdata.core.cache import CachePolicy
from justdata.core.specs import LoaderOptions
import justdata.vision  # noqa: F401
from justdata.vision.specs import VisionClassificationSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-ssd",
        type=Path,
        default=Path("/local_ssd/justdata"),
        help="Base local SSD directory for source data and Arrow IPC caches.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    wilds_ds = "wilds:fmow?split_scheme=time_after_2016"
    spec = VisionClassificationSpec.from_preset("wilds:fmow").replace(num_classes=62)
    # The wilds:fmow preset has deterministic host stages (crop_type="none",
    # augment_type="none"), so cutpoint="auto" safely caches compact uint8
    # host_ready records on local SSD without freezing stochastic augmentations.
    cache_path = args.local_ssd / "cache" / "fmow-train-224"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = CachePolicy(
        cache_path,
        cutpoint="auto",
        max_bytes=32 * 1024**3,
        max_examples=100_000,
    )
    bundle = justdata.load(
        wilds_ds,
        spec,
        split="train",
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="train",
            seed=0,
            num_workers=args.num_workers,
            metadata_mode="numeric_only",
        ),
        data_dir=args.local_ssd / "sources",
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
