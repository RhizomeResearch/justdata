"""Serve any indexable Python object with ``wrap``.

``wrap`` duck-types ``__len__``/``__getitem__``, so lists, Grain data sources, and
map-style PyTorch datasets all work without importing ``grain`` or ``torch``:

- ``keys=`` names the items of tuple-returning datasets (``(image, label)``);
- ``adapter=`` turns any item into a record dict (it must be picklable to run in
  ``num_workers > 0`` workers, so use a module-level function, not a lambda);
- ``metadata_fn=`` answers metadata queries without reading items, which keeps
  ``filter_by_metadata`` cheap;
- ``fingerprint=`` names the data so caches and replay can verify it; without it the
  source is ``"unverified"`` and caching fails closed.

Unlike Arrow-backed builders, wrapped items may hold decoded arrays (images, masks,
waveforms). Runs offline.
"""

from __future__ import annotations

import argparse
from typing import Any

import jax
import numpy as np

import justdata
from justdata.acoustic import AudioPreset
from justdata.core import LoaderOptions
from justdata.core.filters import filter_by_metadata
from justdata.sources import wrap
import justdata.vision  # noqa: F401 - registers vision presets
from justdata.vision import VisionClassificationSpec


class TupleDataset:
    """Stand-in for a map-style PyTorch dataset returning ``(image, label)``."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        rng = np.random.default_rng(index)
        image = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
        return image, index % 10


def site_of(index: int) -> dict[str, Any]:
    return {"site": "north" if index % 2 else "south"}


def to_audio_record(item: dict[str, Any]) -> dict[str, Any]:
    return {"waveform": item["samples"], "sample_rate": item["rate"]}


def first_batch(source: Any, spec: Any, **load_kwargs: Any) -> dict[str, Any]:
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=4, mode="eval", num_workers=0),
        **load_kwargs,
    )
    with bundle.iter_ready() as batches:
        return next(iter(batches))


def shapes(source: Any, spec: Any) -> dict[str, Any]:
    return jax.tree.map(np.shape, first_batch(source, spec))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args()

    images = wrap(
        TupleDataset(16),
        keys=("image", "label"),
        metadata_fn=site_of,
        fingerprint="tuple-dataset-v1",
        dataset_name="tuples",
    )
    print("wrapped tuples:", len(images), "records; keys:", sorted(images[0]))
    print("  metadata 3:", images.get_record_metadata(3))
    spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=10)
    print("  batch:", shapes(images, spec))
    # pre_filter reads metadata_fn only; items are never decoded to filter them.
    north = first_batch(images, spec, pre_filter=filter_by_metadata(site="north"))
    # Labels are ``index % 10``, so only odd (north) items remain.
    print("  north-only labels:", north["label"])

    rng = np.random.default_rng(0)
    clips = [
        {"samples": rng.standard_normal(24000).astype(np.float32), "rate": 24000}
        for _ in range(6)
    ]
    audio = wrap(clips, adapter=to_audio_record, fingerprint="noise-clips-v1")
    print("wrapped waveforms:", len(audio), "records; keys:", sorted(audio[0]))
    # The preset resamples the 24 kHz clips to its 16 kHz target on the host.
    print(
        "  batch:", shapes(audio, AudioPreset.from_preset("audio_default_16k_waveform"))
    )


if __name__ == "__main__":
    main()
