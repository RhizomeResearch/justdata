"""Load one batch from an extracted vision benchmark, with its dataset-specific targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import xylax
from xylax.core.registry import DATASET_REGISTRY, PRESET_REGISTRY
from xylax.core.specs import LoaderOptions
from xylax.vision.datasets import (
    from_acdc,
    from_muses,
    from_polypgen,
    from_real_iad,
    from_wild_time_fmow,
)
from xylax.vision.host import restore_dense_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1)
    datasets = parser.add_subparsers(dest="dataset", required=True)
    for name in ("real_iad", "polypgen", "acdc", "muses", "wild_time_fmow"):
        sub = datasets.add_parser(name)
        sub.add_argument("root", type=Path)
        splits = ("train", "test")
        if name in ("acdc", "muses"):
            splits = ("train", "val", "test")
        if name == "wild_time_fmow":
            splits = ("train", "heldout", "all")
            sub.add_argument(
                "--years",
                type=int,
                nargs="+",
                help="Calendar years; defaults to Eval-Fix.",
            )
            sub.add_argument(
                "--strong",
                action="store_true",
                help="Use the stronger training augmentation.",
            )
        if name == "real_iad":
            sub.add_argument("--category", default="audiojack")
        if name == "acdc":
            sub.add_argument("--weather", choices=("fog", "night", "rain", "snow"))
        if name == "muses":
            sub.add_argument(
                "--task", choices=("semantic", "panoptic", "image"), default="semantic"
            )
            sub.add_argument("--uncertainty", action="store_true")
        sub.add_argument("--split", choices=splits, default="train")
    args = parser.parse_args()
    preset = DATASET_REGISTRY.get(args.dataset).default_preset
    if args.dataset == "real_iad":
        source = from_real_iad(args.root, category=args.category, split=args.split)
    elif args.dataset == "polypgen":
        source = from_polypgen(args.root, split=args.split)
    elif args.dataset == "acdc":
        source = from_acdc(args.root, split=args.split, weather=args.weather)
    elif args.dataset == "muses":
        source = from_muses(
            args.root, split=args.split, task=args.task, uncertainty=args.uncertainty
        )
        if args.task == "panoptic":
            preset = "muses_panoptic"
    else:
        years = args.years or (
            range(2016, 2018) if args.split == "all" else range(2002, 2016)
        )
        source = from_wild_time_fmow(args.root, years=years, split=args.split)
        if args.strong:
            preset = "wilds:fmow_strong"

    spec = PRESET_REGISTRY.get(preset)
    if args.dataset == "muses":
        if args.task == "image":
            spec = spec.replace(semantic=None)
        if not args.uncertainty:
            spec = spec.replace(uncertainty=None)
    mode = "train" if args.split == "train" else "eval"
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(
            mode=mode,
            seed=0,
            global_batch_size=args.batch_size,
            drop_remainder=False,
            num_workers=0,
        ),
    )
    with bundle.iter_ready() as batches:
        batch = next(batches)
    row = int(batch["global_record_index"][0])
    print(f"{len(source)} samples; {preset}; batch image shape {batch['image'].shape}")
    print("first record:", source.get_record_metadata(row))
    if "label" in batch:
        print("label:", np.asarray(batch["label"])[0])
    if mode == "eval" and ("semantic" in batch or "panoptic" in batch):
        # A geometry sanity check on targets. For model scores, restore logits
        # before thresholding / argmax (see docs/datasets.md).
        record = {key: value[0] for key, value in batch["geometry"].items()}
        if "panoptic" in batch:
            ids = batch["panoptic"]["mask"][0]
        elif bool(batch["semantic"]["supervision_valid"][0]):
            ids = batch["semantic"]["target_index_map"][0]
        else:
            print("unlabeled frame; original size:", tuple(record["original_size"]))
            return
        restored = restore_dense_ids(ids, record, from_model_input=True)
        print(
            "native target shape:", restored.shape, "unique IDs:", np.unique(restored)
        )


if __name__ == "__main__":
    main()
