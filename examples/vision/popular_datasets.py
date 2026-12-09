"""Load popular image classification datasets: one recipe per dataset.

Each recipe names the source (a catalog URI or a ``xylax.sources`` builder call), the
preset, and the label count. ``--list`` prints the table; ``--dataset NAME`` loads one
batch. Hugging Face Hub and Zenodo datasets download on first use (``[hf]`` /
``[vision]`` extras); WILDS needs ``[wilds]``; ImageNet and Imagenette need a local copy
passed with ``--root``:

    # Imagenette (fast.ai, 10 ImageNet classes, train/ and val/ class folders)
    curl -LO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
    tar -xzf imagenette2-320.tgz
    python examples/vision/popular_datasets.py --dataset imagenette --root imagenette2-320

Hub repository IDs and column names were checked against the Hub; repositories that
need a dataset loading script do not load with ``datasets>=4`` and are not listed.
See docs/datasets.md for download notes and segmentation datasets.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import xylax
from xylax.core import LoaderOptions
from xylax.sources import from_folder, from_hf
import xylax.vision  # noqa: F401 - registers presets and zenodo:/wilds: URIs
from xylax.vision import VisionClassificationSpec


@dataclass(frozen=True)
class Recipe:
    """How to build one dataset's source and spec."""

    # (args, split) -> a RecordSource, or a catalog URI string loaded with split=.
    source: Callable[[argparse.Namespace, str], Any]
    preset: str
    num_classes: int
    splits: tuple[str, ...]
    data: str
    overrides: tuple[tuple[str, Any], ...] = ()


def hf(repo: str, **kwargs: Any) -> Callable[[argparse.Namespace, str], Any]:
    return lambda args, split: from_hf(
        repo, split=split, data_dir=args.data_dir, **kwargs
    )


def folder(args: argparse.Namespace, split: str) -> Any:
    if args.root is None:
        raise SystemExit("this dataset needs --root pointing at its local copy")
    return from_folder(args.root, split=split)


def uri(value: str) -> Callable[[argparse.Namespace, str], str]:
    return lambda args, split: value


RECIPES: dict[str, Recipe] = {
    "cifar10": Recipe(
        hf("uoft-cs/cifar10", columns={"image": "img"}),
        "cifar10",
        10,
        ("train", "test"),
        "Hub, 144 MB",
    ),
    "cifar100": Recipe(
        hf("uoft-cs/cifar100", columns={"image": "img", "label": "fine_label"}),
        "cifar100",
        100,
        ("train", "test"),
        "Hub, 142 MB",
    ),
    # 28 px grayscale digits decode to RGB; keep their native size without horizontal flips.
    "mnist": Recipe(
        uri("hf:ylecun/mnist"), "grayscale_28", 10, ("train", "test"), "Hub, 18 MB"
    ),
    "fashion_mnist": Recipe(
        uri("hf:zalando-datasets/fashion_mnist"),
        "grayscale_28",
        10,
        ("train", "test"),
        "Hub, 36 MB",
    ),
    "tiny_imagenet": Recipe(
        uri("hf:zh-plus/tiny-imagenet"),
        "_default",
        200,
        ("train", "valid"),
        "Hub, 161 MB",
        (("image_size", 64),),
    ),
    "oxford_pets": Recipe(
        hf("timm/oxford-iiit-pet", metadata_columns=["label_cat_dog"]),
        "transfer_224",
        37,
        ("train", "test"),
        "Hub, 790 MB",
    ),
    "food101": Recipe(
        uri("hf:ethz/food101"),
        "transfer_224",
        101,
        ("train", "validation"),
        "Hub, 5.1 GB",
    ),
    "imagenette": Recipe(
        folder, "transfer_224", 10, ("train", "val"), "manual: fast.ai tarball, 341 MB"
    ),
    "imagenet": Recipe(
        folder,
        "imagenet",
        1000,
        ("train", "val"),
        "manual: ILSVRC-2012 as <root>/<split>/<wnid>/*.JPEG",
    ),
    "imagenet16": Recipe(
        uri("zenodo:8027520?file=imagenet16.zip"),
        "transfer_224",
        16,
        ("train", "val"),
        "Zenodo, auto-download",
    ),
    "camelyon17": Recipe(
        uri("wilds:camelyon17?download=true"),
        "wilds:camelyon17",
        2,
        ("train", "val", "test"),
        "WILDS, ~10 GB, [wilds] extra",
    ),
    "fmow": Recipe(
        uri("wilds:fmow?download=true"),
        "wilds:fmow",
        62,
        ("train", "val", "test"),
        "WILDS, ~50 GB, [wilds] extra",
    ),
    "iwildcam": Recipe(
        uri("wilds:iwildcam?download=true"),
        "wilds:iwildcam",
        182,
        ("train", "val", "test"),
        "WILDS, ~11 GB, [wilds] extra",
    ),
    "rxrx1": Recipe(
        uri("wilds:rxrx1?download=true"),
        "wilds:rxrx1",
        1139,
        ("train", "val", "test"),
        "WILDS, ~7 GB, [wilds] extra",
    ),
}


def build(name: str, args: argparse.Namespace, split: str) -> Any:
    """Return the ``PipelineBundle`` for ``name``/``split``."""
    recipe = RECIPES[name]
    spec = VisionClassificationSpec.from_preset(recipe.preset).replace(
        num_classes=recipe.num_classes, **dict(recipe.overrides)
    )
    source = recipe.source(args, split)
    return xylax.load(
        source,
        spec,
        # URIs name catalog datasets and need split=; RecordSources are one split.
        split=split if isinstance(source, str) else None,
        data_dir=args.data_dir,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode=args.mode,
            num_workers=args.num_workers,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(RECIPES))
    parser.add_argument("--split", default=None, help="Default: the first split.")
    parser.add_argument("--list", action="store_true", help="Print the recipes.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("train", "eval"), default="eval")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.list or args.dataset is None:
        for name, recipe in RECIPES.items():
            print(
                f"{name:14s} preset={recipe.preset:18s} classes={recipe.num_classes:<5d}"
                f" splits={','.join(recipe.splits):18s} {recipe.data}"
            )
        return
    split = args.split or RECIPES[args.dataset].splits[0]
    bundle = build(args.dataset, args, split)
    with bundle.iter_ready() as batches:
        batch = next(iter(batches))
    print(
        f"{args.dataset}/{split}: {bundle.cardinality} batches; "
        f"image {tuple(batch['image'].shape)} label {tuple(batch['label'].shape)}"
    )


if __name__ == "__main__":
    main()
