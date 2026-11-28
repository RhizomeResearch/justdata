"""Admit one LaRS v1.0.0 split from local archives and inspect a dense view.

The two archives are supplied by the caller. This example reads annotated
keyframes only; LaRS temporal context lives in a separate archive.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import shutil
import stat
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from justdata import admit_inventory, load_inventory
import justdata.vision  # noqa: F401
from justdata.core._inventory_v2 import (
    InventoryAsset,
    InventoryRecord,
    InventorySource,
)
from justdata.core.metadata import MetadataSidecar, stable_int64_hash
from justdata.core.protocols import ArraySpec
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.vision.host.decode import decode_mask_png, decode_rgb_bytes
from justdata.vision.host.geometry import PanopticGeometryConfig
from justdata.vision.host.panoptic_targets import (
    decode_panoptic_rgb,
    panoptic_map_to_semantic,
    validate_panoptic_sample,
)
from justdata.vision.specs import VisionPanopticSpec, VisionSegmentationSpec

_MAX_MEMBERS = 100_000
_MAX_EXPANDED_BYTES = 100 * 1024**3
_MAX_MEMBER_BYTES = 32 * 1024**2
_MAX_PIXELS = 10_000_000
_STEM = re.compile(r"[A-Za-z0-9_-]+\Z")
_CLASSES = (0, 1, 2)
_IGNORE = 255


def _archive_members(archive: ZipFile) -> dict[str, ZipInfo]:
    """Reject ambiguous or unsafe members before reading any payload."""
    members: dict[str, ZipInfo] = {}
    expanded_bytes = 0
    for member in archive.infolist():
        name = member.filename
        path = PurePosixPath(name)
        windows_path = PureWindowsPath(name)
        mode = stat.S_IFMT(member.external_attr >> 16)
        if (
            not name
            or "\\" in name
            or path.is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or any(part in {"", ".", ".."} for part in name.rstrip("/").split("/"))
            or mode == stat.S_IFLNK
            or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
            or (mode == stat.S_IFDIR and not member.is_dir())
            or name.rstrip("/") in members
        ):
            raise ValueError(f"Unsafe or duplicate ZIP member: {name!r}")
        members[name.rstrip("/")] = member
        expanded_bytes += member.file_size
    if len(members) > _MAX_MEMBERS or expanded_bytes > _MAX_EXPANDED_BYTES:
        raise ValueError("LaRS archive exceeds the member or expansion budget")
    return members


def _read_member(archive: ZipFile, members: dict[str, ZipInfo], name: str) -> bytes:
    member = members.get(name)
    if member is None or member.is_dir():
        raise ValueError(f"Missing LaRS archive member: {name}")
    if member.file_size > _MAX_MEMBER_BYTES:
        raise ValueError(f"LaRS archive member exceeds 32 MiB: {name}")
    return archive.read(member)


def _json_member(archive: ZipFile, members: dict[str, ZipInfo], name: str) -> dict:
    value = json.loads(_read_member(archive, members, name))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {name}")
    return value


def _unique_index(rows: list[dict], key: str, expected: set[str], name: str) -> dict:
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {name}")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(key), str):
            raise ValueError(f"Invalid entry in {name}")
        if row[key] in indexed:
            raise ValueError(f"Duplicate {key} in {name}: {row[key]}")
        indexed[row[key]] = row
    if set(indexed) != expected:
        raise ValueError(f"LaRS listing and {name} disagree")
    return indexed


def _asset_names(members: dict[str, ZipInfo], prefix: str) -> set[str]:
    return {
        name
        for name, member in members.items()
        if name.startswith(prefix) and not member.is_dir()
    }


def _png_size(payload: bytes, *, grayscale: bool) -> tuple[int, int]:
    if (
        len(payload) < 29
        or payload[:8] != b"\x89PNG\r\n\x1a\n"
        or payload[12:16] != b"IHDR"
    ):
        raise ValueError("Invalid PNG header")
    if grayscale and (payload[24], payload[25]) != (8, 0):
        raise ValueError("LaRS semantic mask must be 8-bit grayscale")
    width = int.from_bytes(payload[16:20], "big")
    height = int.from_bytes(payload[20:24], "big")
    if not 0 < width * height <= _MAX_PIXELS:
        raise ValueError("LaRS PNG dimensions exceed the pixel budget")
    return height, width


def _jpeg_size(payload: bytes) -> tuple[int, int, str]:
    try:
        with Image.open(io.BytesIO(payload)) as img:
            width, height = img.size
            mode = img.mode
    except OSError as exc:
        raise ValueError("Invalid LaRS JPEG header") from exc
    return int(height), int(width), str(mode)


def _category_contract(categories):
    if not isinstance(categories, list) or not categories:
        raise ValueError("LaRS panoptic categories must be a nonempty list")
    rows = sorted(categories, key=lambda row: row["id"])
    ids = tuple(row["id"] for row in rows)
    things = tuple(row["id"] for row in rows if row.get("isthing") == 1)
    mapping = {"obstacle": 0, "water": 1, "sky": 2}
    if (
        any(type(value) is not int or value < 0 for value in ids)
        or len(set(ids)) != len(ids)
        or any(row.get("isthing") not in (0, 1) for row in rows)
        or any(row.get("supercategory") not in mapping for row in rows)
    ):
        raise ValueError("Invalid LaRS panoptic category table")
    return ids, things, tuple(mapping[row["supercategory"]] for row in rows)


def _read_pair(
    payloads: dict[str, bytes],
    metadata: dict,
    *,
    labels: str = "semantic",
    class_values: tuple[int, ...] = (),
    thing_class_values: tuple[int, ...] = (),
    semantic_values: tuple[int, ...] = (),
    max_segments: int = 1,
) -> dict:
    expected_size = (metadata["height"], metadata["width"])
    jpeg_h, jpeg_w, jpeg_mode = _jpeg_size(payloads["image"])
    if (jpeg_h, jpeg_w) != expected_size or jpeg_mode not in ("L", "RGB"):
        raise ValueError("LaRS image dimensions disagree with annotations")
    if not 0 < expected_size[0] * expected_size[1] <= _MAX_PIXELS:
        raise ValueError("LaRS image dimensions exceed the pixel budget")
    if _png_size(payloads["semantic"], grayscale=True) != expected_size:
        raise ValueError("LaRS semantic mask dimensions disagree with image")
    if _png_size(payloads["panoptic"], grayscale=False) != expected_size:
        raise ValueError("LaRS panoptic mask dimensions disagree with image")

    image = decode_rgb_bytes(payloads["image"], max_pixels=_MAX_PIXELS)
    mask = decode_mask_png(
        payloads["semantic"], dtype=np.uint8, max_pixels=_MAX_PIXELS
    )[:, :, 0]
    panoptic = decode_rgb_bytes(payloads["panoptic"], max_pixels=_MAX_PIXELS)
    if tuple(panoptic.shape[:2]) != expected_size:
        raise ValueError("LaRS panoptic mask dimensions disagree with image")
    allowed = np.asarray((*_CLASSES, _IGNORE), dtype=mask.dtype)
    if not bool(np.all(np.isin(mask, allowed))):
        raise ValueError("LaRS semantic mask contains an unknown class")

    record_meta = {
        "height": np.int32(expected_size[0]),
        "width": np.int32(expected_size[1]),
    }
    if labels == "semantic":
        return {"image": image, "mask": mask, "metadata": record_meta}

    panoptic_mask = decode_panoptic_rgb(panoptic)
    rows = metadata["panoptic_segments"]
    if any(
        not isinstance(row, dict)
        or type(row.get("id")) is not int
        or type(row.get("category_id")) is not int
        or row.get("iscrowd") not in (0, 1)
        for row in rows
    ):
        raise ValueError("Invalid LaRS panoptic segment table")
    sample = validate_panoptic_sample(
        {
            "image": image,
            "panoptic_mask": panoptic_mask,
            "segments": {
                "segment_ids": np.asarray([row["id"] for row in rows], dtype=np.int64),
                "category_ids": np.asarray(
                    [row["category_id"] for row in rows], dtype=np.int32
                ),
                "is_crowd": np.asarray(
                    [bool(row["iscrowd"]) for row in rows], dtype=np.bool_
                ),
                "valid_mask": np.ones((len(rows),), dtype=np.bool_),
            },
            "metadata": record_meta,
        },
        class_values=class_values,
        thing_class_values=thing_class_values,
        max_segments=max_segments,
    )
    projected = panoptic_map_to_semantic(
        panoptic_mask,
        sample["segments"],
        class_values=class_values,
        thing_class_values=thing_class_values,
        semantic_values=semantic_values,
        max_segments=max_segments,
    )
    if not np.array_equal(projected, mask.astype(np.int32)):
        raise ValueError("LaRS panoptic and semantic annotations disagree")
    return sample


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_inventory(
    images_archive: Path,
    annotations_archive: Path,
    split: str,
    output_dir: Path,
    *,
    limit: int | None = None,
    labels: str = "semantic",
    sample_seed: int | None = None,
):
    """Create one strict, self-contained v2 Arrow IPC snapshot for train or validation."""
    if split not in {"train", "val"}:
        raise ValueError("LaRS annotations are available for train and val")
    if labels not in {"semantic", "panoptic"}:
        raise ValueError("labels must be semantic or panoptic")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer")
    if sample_seed is not None and (type(sample_seed) is not int or limit is None):
        raise ValueError("sample_seed requires a limit and must be an integer")
    output_dir = Path(output_dir).absolute()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    with ZipFile(images_archive) as images, ZipFile(annotations_archive) as annotations:
        image_members = _archive_members(images)
        annotation_members = _archive_members(annotations)
        stems = (
            _read_member(images, image_members, f"{split}/image_list.txt")
            .decode("utf-8")
            .splitlines()
        )
        if (
            not stems
            or len(stems) != len(set(stems))
            or any(not _STEM.fullmatch(stem) for stem in stems)
        ):
            raise ValueError("LaRS image_list.txt has invalid or duplicate IDs")
        names = {f"{stem}.jpg" for stem in stems}
        if _asset_names(image_members, f"{split}/images/") != {
            f"{split}/images/{name}" for name in names
        }:
            raise ValueError("LaRS image list and image archive disagree")
        for folder in ("semantic_masks", "panoptic_masks"):
            expected = {f"{split}/{folder}/{stem}.png" for stem in stems}
            if _asset_names(annotation_members, f"{split}/{folder}/") != expected:
                raise ValueError(f"LaRS image list and {folder} disagree")

        scene = _json_member(
            annotations, annotation_members, f"{split}/image_annotations.json"
        )
        panoptic = _json_member(
            annotations, annotation_members, f"{split}/panoptic_annotations.json"
        )
        class_values, thing_class_values, semantic_values = _category_contract(
            panoptic.get("categories")
        )
        scenes = _unique_index(
            scene.get("annotations"), "file_name", names, "scene annotations"
        )
        images_by_name = _unique_index(
            panoptic.get("images"), "file_name", names, "panoptic images"
        )
        images_by_id = {}
        for item in images_by_name.values():
            image_id = item.get("id")
            if type(image_id) is not int or image_id in images_by_id:
                raise ValueError("Invalid or duplicate LaRS panoptic image ID")
            images_by_id[image_id] = item
        annotations_by_id = {}
        for item in panoptic.get("annotations", []):
            image_id = item.get("image_id")
            if image_id in annotations_by_id:
                raise ValueError("Duplicate LaRS panoptic annotation")
            annotations_by_id[image_id] = item
        if set(annotations_by_id) != set(images_by_id):
            raise ValueError("LaRS panoptic image and annotation IDs disagree")

        selected = (
            stems[:limit]
            if sample_seed is None
            else random.Random(sample_seed).sample(stems, min(limit, len(stems)))
        )
        max_segments = max(
            1,
            *(
                len(
                    annotations_by_id[images_by_name[f"{stem}.jpg"]["id"]][
                        "segments_info"
                    ]
                )
                for stem in selected
            ),
        )
        images_digest = _digest(Path(images_archive))
        annotations_digest = _digest(Path(annotations_archive))
        selected_digest = hashlib.sha256(
            "\n".join(selected).encode("utf-8")
        ).hexdigest()
        inventory_digest = hashlib.sha256(
            f"{images_digest}:{annotations_digest}:{split}:{selected_digest}:{labels}:v2".encode(
                "ascii"
            )
        ).hexdigest()
        expected_bytes = sum(
            images_by_name[f"{stem}.jpg"]["height"]
            * images_by_name[f"{stem}.jpg"]["width"]
            * 4
            + sum(
                archive_members[f"{split}/{folder}/{stem}.{suffix}"].file_size
                for archive_members, folder, suffix in (
                    (image_members, "images", "jpg"),
                    (annotation_members, "semantic_masks", "png"),
                    (annotation_members, "panoptic_masks", "png"),
                )
            )
            for stem in selected
        )
        if expected_bytes > shutil.disk_usage(output_dir.parent).free:
            raise ValueError("Insufficient free space for LaRS assets and snapshot")

        output_dir.mkdir(mode=0o700)
        try:
            asset_dir = output_dir / "assets"
            asset_dir.mkdir()
            records = []
            for stem in selected:
                image_name = f"{stem}.jpg"
                info = images_by_name[image_name]
                if (
                    type(info.get("height")) is not int
                    or type(info.get("width")) is not int
                    or not 0 < info["height"] * info["width"] <= _MAX_PIXELS
                ):
                    raise ValueError(f"Invalid LaRS image dimensions: {image_name}")
                annotation = annotations_by_id[info["id"]]
                if annotation.get("file_name") != f"{stem}.png" or not isinstance(
                    annotation.get("segments_info"), list
                ):
                    raise ValueError(f"Invalid LaRS panoptic annotation: {image_name}")
                assets = {}
                for role, archive, members, member_name in (
                    ("image", images, image_members, f"{split}/images/{image_name}"),
                    (
                        "semantic",
                        annotations,
                        annotation_members,
                        f"{split}/semantic_masks/{stem}.png",
                    ),
                    (
                        "panoptic",
                        annotations,
                        annotation_members,
                        f"{split}/panoptic_masks/{stem}.png",
                    ),
                ):
                    payload = _read_member(archive, members, member_name)
                    path = asset_dir / f"{role}-{stem}{Path(member_name).suffix}"
                    path.write_bytes(payload)
                    assets[role] = InventoryAsset(
                        path, hashlib.sha256(payload).hexdigest()
                    )
                records.append(
                    InventoryRecord(
                        f"lars/v1.0.0/{split}/{stem}",
                        assets,
                        {
                            "height": info["height"],
                            "width": info["width"],
                            "source_split": split,
                            "source_name": image_name,
                            "panoptic_image_id": info["id"],
                            "scene_attributes": scenes[image_name].get("labels"),
                            "panoptic_segments": annotation["segments_info"],
                        },
                    )
                )

            def read_selected(payloads, metadata):
                return _read_pair(
                    payloads,
                    metadata,
                    labels=labels,
                    class_values=class_values,
                    thing_class_values=thing_class_values,
                    semantic_values=semantic_values,
                    max_segments=max_segments,
                )

            meta_sig = {
                "height": ArraySpec((), "int32"),
                "width": ArraySpec((), "int32"),
            }
            signature = (
                {
                    "image": ArraySpec((None, None, 3), "uint8"),
                    "mask": ArraySpec((None, None), "uint8"),
                    "metadata": meta_sig,
                }
                if labels == "semantic"
                else {
                    "image": ArraySpec((None, None, 3), "uint8"),
                    "panoptic_mask": ArraySpec((None, None), "int64"),
                    "segments": {
                        "segment_ids": ArraySpec((max_segments,), "int64"),
                        "category_ids": ArraySpec((max_segments,), "int32"),
                        "is_crowd": ArraySpec((max_segments,), "bool"),
                        "valid_mask": ArraySpec((max_segments,), "bool"),
                    },
                    "metadata": meta_sig,
                }
            )
            admitted = admit_inventory(
                {"lars": InventorySource({split: records}, read_selected)},
                {"lars": [split]},
                inventory_id=f"lars/v1.0.0/{split}/{inventory_digest}",
                snapshot_dir=output_dir / "snapshot",
                output_signature=signature,
            )
            sidecar = MetadataSidecar.from_inventory(admitted)
            sidecar.write_jsonl(str(output_dir / "metadata.jsonl"), policy="create")
            source_record = {
                "release": "LaRS v1.0.0",
                "split": split,
                "selected_count": len(records),
                "available_count": len(stems),
                "images_archive_sha256": images_digest,
                "annotations_archive_sha256": annotations_digest,
                "selected_ids_sha256": selected_digest,
                "categories": panoptic.get("categories"),
                "labels": labels,
                "max_segments": max_segments,
                "semantic_values": list(semantic_values),
            }
            if sample_seed is not None:
                source_record["sample_seed"] = sample_seed
            (output_dir / "source.json").write_text(
                json.dumps(source_record, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            return admitted
        except Exception:
            shutil.rmtree(output_dir)
            raise


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("limit must be positive")
    return number


def _build_lars_spec(
    preset_name: str,
    labels: str,
    source_info: dict,
):
    preset = VisionSegmentationSpec.from_preset(preset_name)
    assert preset.geometry is not None
    if labels == "semantic":
        return preset.replace(
            geometry=preset.geometry.replace(
                class_values=_CLASSES,
                ignore_value=_IGNORE,
            ),
            emit_semantic_targets=True,
            keep_original_mask=False,
        )

    class_values, thing_class_values, _ = _category_contract(source_info["categories"])
    geom = preset.geometry
    panoptic_geom = PanopticGeometryConfig(
        train_crop_size=geom.train_crop_size,
        train_resize_range=geom.train_resize_range,
        train_scale_range=geom.train_scale_range,
        horizontal_flip_probability=geom.horizontal_flip_probability,
        eval_long_side=geom.eval_long_side,
        eval_upscale=geom.eval_upscale,
        eval_canvas=geom.eval_canvas,
        patch_size=geom.patch_size,
        image_pad_mode=geom.image_pad_mode,
        image_pad_value=geom.image_pad_value,
        image_antialias=geom.image_antialias,
    )
    return VisionPanopticSpec(
        geometry=panoptic_geom,
        class_values=class_values,
        thing_class_values=thing_class_values,
        void_value=0,
        max_segments=source_info["max_segments"],
        photometric=preset.photometric,
        emit_panoptic_targets=True,
        keep_original_annotations=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-archive", type=Path, required=True)
    parser.add_argument("--annotations-archive", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=_positive_int)
    parser.add_argument("--sample-seed", type=int)
    parser.add_argument(
        "--labels", choices=("semantic", "panoptic"), default="semantic"
    )
    parser.add_argument(
        "--preset",
        choices=("segmentation_a1", "segmentation_a2", "segmentation_a3"),
        default="segmentation_a2",
    )
    args = parser.parse_args()

    admitted = build_inventory(
        args.images_archive,
        args.annotations_archive,
        args.split,
        args.output_dir,
        limit=args.limit,
        labels=args.labels,
        sample_seed=args.sample_seed,
    )
    source_info = json.loads((args.output_dir / "source.json").read_text())
    spec = _build_lars_spec(args.preset, args.labels, source_info)
    sidecar = MetadataSidecar.from_inventory(admitted)
    bundle = load_inventory(
        admitted,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=2 if args.split == "train" else 1,
            mode="train" if args.split == "train" else "eval",
            seed=17,
            num_workers=0,
            metadata_mode="numeric_only",
        ),
        topology=TopologySpec(),
        sidecar=sidecar,
    )
    encoded = bundle.config.to_bytes()
    (args.output_dir / "executed_config.json").write_bytes(encoded)

    with bundle.iter_ready() as batches:
        first = next(iter(batches))

    real = np.asarray(first["padding_mask"], dtype=bool)
    record_indices = np.asarray(first["global_record_index"])[real]
    mask_key = "mask" if args.labels == "semantic" else "panoptic_mask"
    target_valid = np.asarray(first["targets"]["target_valid_mask"])[real][0]
    class_ids = np.asarray(first["targets"]["class_ids"])[real][0][target_valid]
    with admitted:
        first_batch_ids = [
            sidecar.records[
                stable_int64_hash(
                    admitted.get_record_metadata(int(record_idx))["example_id"]
                )
            ]["source_record"]["record_id"]
            for record_idx in record_indices
        ]
    print(
        json.dumps(
            {
                "retained": admitted.report["retained_count"],
                "batches": bundle.cardinality,
                "first_batch_ids": first_batch_ids,
                "image_shape": list(first["image"].shape),
                "labels": args.labels,
                "preset": args.preset,
                "mask_shape": list(first[mask_key].shape),
                "target_shape": list(first["targets"]["masks"].shape),
                "category_ids": class_ids.tolist(),
                "present_targets": np.asarray(first["targets"]["num_targets"])[
                    real
                ].tolist(),
                "valid_pixels": np.sum(
                    np.asarray(first["pixel_valid_mask"], dtype=np.int32),
                    axis=(1, 2),
                )[real].tolist(),
                "original_sizes": np.asarray(first["geometry"]["original_size"])[
                    real
                ].tolist(),
                "executed_config_sha256": hashlib.sha256(encoded).hexdigest(),
                "output_dir": str(args.output_dir.absolute()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
