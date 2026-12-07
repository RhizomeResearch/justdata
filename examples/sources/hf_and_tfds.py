"""Load Hugging Face Hub and TFDS datasets by URI or with the Python builders.

``--backend hf`` (needs the ``[hf]`` extra and network on first use):

- ``"hf:ylecun/mnist"``: a URI passes columns through unchanged, which works because
  MNIST already names its columns ``image`` and ``label`` (grayscale is decoded to RGB).
- ``from_hf("uoft-cs/cifar10", columns={"image": "img"})``: the builder renames columns,
  maps string labels (``class_to_index``), and keeps metadata columns.

``--backend tfds`` (needs the ``[tfds]`` extra): justdata never downloads or prepares
TFDS data, so the script first prepares MNIST as ArrayRecord with TFDS itself, under
``<data_dir>/tfds`` where the ``tfds:`` URI looks, then reads it via ``"tfds:mnist"``
and ``from_tfds``. Preparing may need TensorFlow, depending on the dataset.

Downloads go to ``--data-dir`` (default ``~/.cache/justdata``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import justdata
from justdata.core import LoaderOptions, source_cache_dir
import justdata.vision  # noqa: F401 - registers vision presets and hf:/tfds: URIs
from justdata.vision import VisionClassificationSpec

OPTIONS = LoaderOptions(global_batch_size=8, mode="eval", num_workers=0)


def show(title: str, bundle: Any) -> None:
    with bundle.iter_ready() as batches:
        batch = next(iter(batches))
    print(
        f"{title}: {bundle.cardinality} batches; "
        f"image {tuple(batch['image'].shape)} label {batch['label'][:8]}"
    )


def run_hf(data_dir: Path | None) -> None:
    from justdata.sources import from_hf

    spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
    show(
        "hf:ylecun/mnist",
        justdata.load(
            "hf:ylecun/mnist",
            spec,
            split="test",
            data_dir=data_dir,
            loader_options=OPTIONS,
        ),
    )
    cifar = from_hf(
        "uoft-cs/cifar10",
        split="test",
        columns={"image": "img"},
        data_dir=data_dir,
    )
    print("from_hf record keys:", sorted(cifar[0]))
    show("from_hf(uoft-cs/cifar10)", justdata.load(cifar, spec, loader_options=OPTIONS))


def run_tfds(data_dir: Path | None) -> None:
    import tensorflow_datasets as tfds

    from justdata.sources import from_tfds

    tfds_dir = source_cache_dir(data_dir, "tfds")
    tfds.builder("mnist", data_dir=str(tfds_dir)).download_and_prepare(
        file_format="array_record"
    )
    spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
    show(
        "tfds:mnist",
        justdata.load(
            "tfds:mnist",
            spec,
            split="test",
            data_dir=data_dir,
            loader_options=OPTIONS,
        ),
    )
    source = from_tfds("mnist", split="test[:64]", data_dir=str(tfds_dir))
    show("from_tfds(test[:64])", justdata.load(source, spec, loader_options=OPTIONS))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backend", choices=("hf", "tfds"), default="hf")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.backend == "hf":
        run_hf(args.data_dir)
    else:
        run_tfds(args.data_dir)


if __name__ == "__main__":
    main()
