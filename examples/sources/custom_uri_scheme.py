"""Register a custom URI scheme so ``justdata.load("toyshapes:...", split=...)`` works.

A source loader is a function ``(uri, splits, *, data_dir=None) -> list[RecordSource]``
registered under a prefix with ``justdata.core.register_source_loader``; ``load`` picks
the longest matching prefix. ``source_cache_dir(data_dir, ...)`` resolves the same
cache root the built-in ``hf:``/``tfds:`` loaders use (``~/.cache/justdata`` when
``data_dir`` is ``None``). Here the loader renders a tiny synthetic shape dataset into
that cache once, then serves each split with ``from_columns``.

Runs offline; ``--data-dir`` defaults to a temporary directory.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import tempfile
from urllib.parse import parse_qsl

import numpy as np
from PIL import Image, ImageDraw

import justdata
from justdata.core import (
    LoaderOptions,
    RecordSource,
    register_source_loader,
    source_cache_dir,
)
from justdata.sources import from_columns
import justdata.vision  # noqa: F401 - registers vision presets
from justdata.vision import VisionClassificationSpec

PREFIX = "toyshapes:"
SHAPES = ("circle", "square")


def render(root: Path, split: str, count: int) -> list[str]:
    """Write ``count`` 48 px shape images for ``split`` under ``root`` (once)."""
    folder = root / split
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0 if split == "train" else 1)
    paths = []
    for i in range(count):
        path = folder / f"{i:04d}.png"
        if not path.exists():
            image = Image.new("RGB", (48, 48), tuple(rng.integers(0, 128, 3).tolist()))
            box = tuple(
                int(v) for v in (*rng.integers(4, 16, 2), *rng.integers(32, 44, 2))
            )
            draw = ImageDraw.Draw(image)
            if SHAPES[i % 2] == "circle":
                draw.ellipse(box, fill=(255, 220, 0))
            else:
                draw.rectangle(box, fill=(0, 220, 255))
            image.save(path)
        paths.append(str(path.relative_to(root)))
    return paths


@register_source_loader(PREFIX)
def load_toyshapes(
    uri: str,
    splits: Sequence[str],
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[RecordSource]:
    name, _, query = uri.removeprefix(PREFIX).partition("?")
    options = dict(parse_qsl(query))
    unknown = set(options) - {"count"}
    if name != "v1" or unknown:
        raise ValueError(f"expected toyshapes:v1[?count=N], got {uri!r}")
    count = int(options.get("count", 32))
    root = source_cache_dir(data_dir, "toyshapes", f"v1-{count}")
    sources = []
    for split in splits:
        if split not in ("train", "test"):
            raise ValueError(f"toyshapes has splits 'train' and 'test', got {split!r}")
        paths = render(root, split, count)
        sources.append(
            from_columns(
                {"image": paths, "label": [i % 2 for i in range(count)]},
                path_columns=("image",),
                base_dir=root,
                dataset_name="toyshapes",
                split=split,
            )
        )
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()

    spec = VisionClassificationSpec.from_preset("cifar10").replace(
        num_classes=len(SHAPES)
    )
    with tempfile.TemporaryDirectory() as scratch:
        data_dir = args.data_dir or Path(scratch)
        bundle = justdata.load(
            "toyshapes:v1?count=16",
            spec,
            split="train",
            data_dir=data_dir,
            loader_options=LoaderOptions(
                global_batch_size=8, mode="eval", num_workers=0
            ),
        )
        print(bundle.describe().splitlines()[0])
        with bundle.iter_ready() as batches:
            batch = next(iter(batches))
        print("image", batch["image"].shape, "label", batch["label"].shape)
        print("cache root:", source_cache_dir(data_dir, "toyshapes"))


if __name__ == "__main__":
    main()
