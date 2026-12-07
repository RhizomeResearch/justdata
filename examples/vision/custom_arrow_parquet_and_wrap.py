"""Load custom image data from Arrow IPC shards, a Parquet file, or a wrapped sequence.

Every route yields the same ``{"image": <encoded bytes>, "label": int}`` records:

- ``arrow``: uncompressed Arrow IPC files (``*.arrow``) opened lazily with ``from_arrow``.
- ``parquet``: a caller-read ``pyarrow.Table`` served by ``from_arrow_table``; the
  ``fingerprint`` names the file content so caches and replay stay verifiable.
- ``wrap``: any indexable Python object (a list, Grain source, or PyTorch dataset)
  adapted with ``wrap``.

The script writes a tiny synthetic dataset under ``--work-dir`` and loads it through the
chosen ``--route``; replace ``_write_inputs`` with your own files to load real data.
"""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

import justdata
from justdata.core.specs import LoaderOptions
from justdata.sources import from_arrow, from_arrow_table, wrap
import justdata.vision  # noqa: F401
from justdata.vision.specs import VisionClassificationSpec

NUM_CLASSES = 10


def _encoded_png(seed: int) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def _synthetic_table(num_examples: int) -> pa.Table:
    return pa.table(
        {
            "img": pa.array(
                [_encoded_png(i) for i in range(num_examples)], pa.binary()
            ),
            "label": pa.array(
                [i % NUM_CLASSES for i in range(num_examples)], pa.int64()
            ),
            # A column named "example_id" becomes each record's stable metadata ID.
            "example_id": [f"sample-{i:05d}" for i in range(num_examples)],
        }
    )


def _write_inputs(work_dir: Path, num_examples: int) -> tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    table = _synthetic_table(num_examples)
    arrow_path = work_dir / "train-00000.arrow"
    # A few record batches per shard keep open-time indexing and row lookups cheap.
    with ipc.new_file(arrow_path, table.schema) as writer:
        writer.write_table(table, max_chunksize=max(1, num_examples // 4))
    parquet_path = work_dir / "train.parquet"
    pq.write_table(table, parquet_path)
    return arrow_path, parquet_path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_source(route: str, arrow_path: Path, parquet_path: Path) -> Any:
    if route == "arrow":
        return from_arrow(
            arrow_path,
            dataset_name="custom",
            split="train",
            columns={"image": "img"},
        )
    if route == "parquet":
        return from_arrow_table(
            pq.read_table(parquet_path),
            fingerprint=f"sha256:{_file_sha256(parquet_path)}",
            dataset_name="custom",
            split="train",
            columns={"image": "img"},
        )
    rows = pq.read_table(parquet_path).to_pylist()
    return wrap(
        rows,
        adapter=lambda row: {"image": row["img"], "label": row["label"]},
        dataset_name="custom",
        split="train",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--route", choices=("arrow", "parquet", "wrap"), default="arrow"
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/justdata-custom-sources"),
        help="Where the synthetic Arrow and Parquet inputs are written.",
    )
    parser.add_argument("--num-examples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    arrow_path, parquet_path = _write_inputs(args.work_dir, args.num_examples)
    source = build_source(args.route, arrow_path, parquet_path)
    spec = VisionClassificationSpec.from_preset("cifar").replace(
        num_classes=NUM_CLASSES
    )
    bundle = justdata.load(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=args.batch_size,
            mode="train",
            seed=0,
            # Wrapped Python closures are not picklable into spawned workers.
            num_workers=0 if args.route == "wrap" else 2,
            metadata_mode="numeric_only",
        ),
    )
    print(bundle.describe())
    with bundle.iter_ready() as batches:
        first = next(iter(batches))
    print(
        f"route={args.route} batches={bundle.cardinality} "
        f"image={tuple(first['image'].shape)} label={tuple(first['label'].shape)}"
    )


if __name__ == "__main__":
    main()
