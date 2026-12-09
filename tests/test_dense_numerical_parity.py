"""Frozen characterization of recorded dense geometry, dense targets, and dense pipelines.

``tests/fixtures/dense_v2_record_reference.npz`` pins what the recorded dense code
path produced at source revision ``07b47e37f7cafe9f7e6afb5e830fbd69e87c6fda`` on the
deterministic synthetic inputs built below:

- sampled semantic and panoptic geometry records (resize- and scale-range training views
  with and without flips and pre-padding; capped, upscaled, and fixed-canvas evaluation
  views; odd, portrait, and landscape sizes) and crops re-centered by
  ``center_dense_crop``;
- dense replay of ``uint8`` and ``float32`` images, ``uint8``/``uint16``/``int32``
  masks, annotation validity, and extra categorical maps, across antialiasing, every
  image pad mode, flips, training and evaluation records, and version-1 records;
- semantic target packing, and panoptic replay plus target packing under every overflow
  policy (stuff, things, crowds, segments cropped out of the view, a non-zero void ID,
  invalid examples, and a class order that is not numeric);
- score and prediction restoration from patch grids and from padded model inputs, for
  single- and multi-channel scores;
- host and device-ready batches of recorded segmentation (with and without semantic
  targets and annotation validity, and the ``segmentation_a1``/``a2``/``a3`` recipes at
  a small crop size), panoptic pipelines, bucketed evaluation, and file-backed dense
  loading, with a padded evaluation tail row; single-record evaluation batches also
  keep the validated original-frame annotations.

Metadata and loader coordinate leaves are not captured; ``padding_mask`` is. OpenCV
runs without Intel IPP, whose kernels change the last bits of resized floats with the
CPU feature set.

Each case maps names that describe what a value means (``semantic/mask``,
``record/crop_box``, ``ready/image``) to arrays. Input builders, case parameters, and
the fixture describe behavior; only the runner functions know how today's API lays the
values out, so an API change rewrites the runners and keeps the names and the fixture.
The fixture was written once from that revision by a capture script importing this
module's runners. Never regenerate it from newer code: it is the oracle newer code must
reproduce.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import functools
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
import xylax
from xylax.core.protocols import PipelineMode
from xylax.core.specs import LoaderOptions, TopologySpec
import xylax.vision as xylax_vision
from xylax.vision.host.geometry import (
    DenseGeometryConfig,
    SpatialView,
    center_dense_crop,
    replay_dense_geometry,
    restore_dense_predictions,
    restore_dense_scores,
    sample_dense_geometry,
)
from xylax.vision.host.panoptic_targets import (
    OverflowPolicy,
    PanopticTargetConfig,
    panoptic_map_to_targets,
)
from xylax.vision.host.semantic_targets import (
    SemanticTargetConfig,
    semantic_map_to_targets,
)
from xylax.vision.pipelines import load_dense_from_files
from xylax.vision.specs import (
    ColorJitterConfig,
    PhotometricDistortionConfig,
    VisionDenseSpec,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "dense_v2_record_reference.npz"
)
SOURCE_REVISION = "07b47e37f7cafe9f7e6afb5e830fbd69e87c6fda"
MAX_FIXTURE_BYTES = 2 * 1024 * 1024
CASE_SEPARATOR = "::"
META_SOURCE_REVISION = f"meta{CASE_SEPARATOR}source_revision"
# Names with this path segment come out of the JAX device stage. XLA CPU code
# generation may contract or reorder the normalization and photometric arithmetic
# differently across machines and XLA versions: changing only the XLA backend
# optimization level moved photometrically distorted, normalized images (|x| < 2.5) by
# up to 2.6e-6. 1e-5 absorbs about four times that while staying far below the ~0.017
# one uint8 input level makes after normalization.
DEVICE_SEGMENT = "ready"
DEVICE_FLOAT_ATOL = 1e-5
# Every frozen version-2 record was sampled by the code, which now samples version 3:
# the version-2 layout without its label fields (see ``_REMOVED_BY_DESIGN``). Version-1
# records set by a case and zero-filled padding rows keep their frozen version.
FROZEN_SAMPLED_VERSION = 2
SAMPLED_VERSION = 3


# ---------------------------------------------------------------------------
# Input builders (pure NumPy, seeded, no files)
# ---------------------------------------------------------------------------


class Labels(NamedTuple):
    """A semantic label contract and the values its synthetic masks contain."""

    dtype: type[np.integer[Any]]
    class_values: tuple[int, ...]
    ignore_value: int
    present: tuple[int, ...]


# Each set leaves one declared class out of its masks.
LABELS: dict[str, Labels] = {
    "uint8": Labels(np.uint8, (0, 1, 2, 5), 255, (0, 1, 2, 255)),
    "uint16": Labels(np.uint16, (3, 300, 4000, 9), 65535, (3, 300, 4000, 65535)),
    "int32": Labels(np.int32, (-7, 0, 9, 100000), -1, (-7, 0, 100000, -1)),
}

# Spatial settings only; label contracts are combined with them by the runners.
GEOMETRY: dict[str, dict[str, Any]] = {
    "resize_range": {
        "train_crop_size": 32,
        "train_resize_range": (20, 48),
        "eval_long_side": 40,
        "patch_size": 16,
    },
    "scale_range": {
        "train_crop_size": 30,
        "train_resize_range": None,
        "train_scale_range": (0.5, 2.0),
        "eval_long_side": 50,
        "eval_upscale": True,
        "patch_size": 8,
    },
    "flip_prepad": {
        "train_crop_size": 24,
        "train_resize_range": (8, 12),
        "horizontal_flip_probability": 1.0,
        "eval_long_side": 24,
        "patch_size": 16,
    },
    "noflip_crop": {
        "train_crop_size": 24,
        "train_resize_range": (64, 80),
        "horizontal_flip_probability": 0.0,
        "eval_long_side": 96,
        "eval_upscale": True,
        "patch_size": 8,
    },
    "fixed_canvas": {
        "train_crop_size": 32,
        "train_resize_range": (24, 40),
        "eval_long_side": 64,
        "eval_canvas": (48, 64),
        "patch_size": 16,
    },
}
RECORD_SIZES: tuple[tuple[int, int], ...] = (
    (37, 53),
    (64, 48),
    (41, 29),
    (23, 23),
    (17, 61),
)
RECORD_SEEDS: tuple[Any, ...] = (0, 1, 2, 7, 2**40, np.asarray([3, 4], np.int32))
CONSTANT_FILL = (12.5, 200.0, 77.7)

# Neither numeric nor stuff-first order, so stuff slots, thing ordering, and merged
# slots must follow the configured order rather than category IDs.
PANOPTIC_CLASS_VALUES = (7, 13, 1, 11, 3)
PANOPTIC_THING_CLASS_VALUES = (13, 11)
# No synthetic segment uses this ID, so void fill and void segment IDs differ from the
# zeros of padding rows and sentinel examples.
PANOPTIC_NONZERO_VOID = 5
PANOPTIC_MAX_SEGMENTS = 12
# (segment id, category, is_crowd, rows [start, stop), cols [start, stop)) in fractions
# of the frame; stuff 1 fills the frame first, so later rows paint over it.
PANOPTIC_LAYOUT: tuple[
    tuple[int, int, bool, tuple[float, float], tuple[float, float]], ...
] = (
    (1, 1, False, (0.0, 1.0), (0.0, 1.0)),
    (7, 7, False, (0.0, 0.34), (0.0, 1.0)),
    (3, 3, False, (0.34, 1.0), (0.5, 1.0)),
    (65547, 11, False, (0.40, 0.60), (0.05, 0.25)),
    (65548, 11, False, (0.45, 0.75), (0.30, 0.45)),
    (65549, 11, False, (0.70, 0.95), (0.05, 0.20)),
    (300, 11, True, (0.15, 0.30), (0.10, 0.35)),
    (200, 13, False, (0.10, 0.30), (0.55, 0.75)),
    (201, 13, False, (0.50, 0.70), (0.60, 0.80)),
    (202, 13, False, (0.85, 1.0), (0.85, 0.97)),
)
# An invalid table row that replay and packing must ignore.
PANOPTIC_INVALID_ROW = (999, 1, False)
PIPELINE_SIZES: tuple[tuple[int, int], ...] = ((37, 53), (64, 48), (41, 29))


def _span(fractions: tuple[float, float], length: int) -> slice:
    start = int(fractions[0] * length)
    return slice(start, max(start + 1, int(fractions[1] * length)))


def build_image(seed: int, height: int, width: int) -> np.ndarray:
    """Hard-edged bands, a checkerboard, and isolated speckles for the resamplers.

    Resampling is exercised at every edge and speckle; the flat regions between them
    keep the frozen outputs compressible.
    """
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:height, 0:width]
    image = np.stack(
        [
            (cols * 5 // width) * 60 + 10,
            (rows * 4 // height) * 80,
            (((rows + seed) // 5 + cols // 5) % 2) * 200 + 20,
        ],
        axis=-1,
    ).astype(np.uint8)
    count = max(1, height * width // 100)
    image[rng.integers(0, height, count), rng.integers(0, width, count)] = rng.integers(
        0, 256, size=(count, 3), dtype=np.uint8
    )
    return image


def build_float_image(seed: int, height: int, width: int) -> np.ndarray:
    """``build_image`` as ``float32``, nudged to both sides of and onto rounding ties.

    A few pixels fall outside ``[0, 255]`` so clipping is exercised too.
    """
    rng = np.random.default_rng(seed + 2000)
    image = build_image(seed, height, width).astype(np.float32)
    offsets = np.asarray([-0.51, -0.5, -0.49, 0.49, 0.5, 0.51], dtype=np.float32)
    image += rng.choice(offsets, size=image.shape)
    count = max(1, height * width // 50)
    out_of_range = np.asarray([-40.5, -0.75, 255.75, 300.5], dtype=np.float32)
    image[rng.integers(0, height, count), rng.integers(0, width, count)] = rng.choice(
        out_of_range, size=(count, 3)
    )
    return image


def build_semantic_mask(
    seed: int, height: int, width: int, labels: Labels
) -> np.ndarray:
    """Blocky label regions plus single-pixel speckles that nearest sampling can drop."""
    rng = np.random.default_rng(seed)
    grid = rng.choice(np.asarray(labels.present, dtype=np.int64), size=(5, 7))
    mask = grid[np.arange(height) * 5 // height][:, np.arange(width) * 7 // width]
    rows = rng.integers(0, height, size=6)
    cols = rng.integers(0, width, size=6)
    mask[rows, cols] = rng.choice(np.asarray(labels.present, dtype=np.int64), size=6)
    return mask.astype(labels.dtype)


def build_annotation_valid_mask(height: int, width: int) -> np.ndarray:
    valid = np.ones((height, width), dtype=np.bool_)
    valid[_span((0.0, 0.2), height), _span((0.75, 1.0), width)] = False
    valid[_span((0.6, 0.65), height), :] = False
    return valid


def build_categorical_fields(
    seed: int, height: int, width: int, names: Sequence[str]
) -> tuple[dict[str, np.ndarray], dict[str, int | bool]]:
    """Extra aligned maps and their fills: ``int16`` instance ids and a boolean region."""
    rng = np.random.default_rng(seed + 1000)
    maps: dict[str, np.ndarray] = {}
    fills: dict[str, int | bool] = {}
    for name in names:
        if name == "instance_ids":
            grid = rng.integers(0, 10, size=(4, 6))
            maps[name] = grid[np.arange(height) * 4 // height][
                :, np.arange(width) * 6 // width
            ].astype(np.int16)
            fills[name] = -1
        elif name == "road_mask":
            maps[name] = np.zeros((height, width), dtype=np.bool_)
            maps[name][_span((0.5, 1.0), height), _span((0.2, 0.9), width)] = True
            fills[name] = False
        else:
            raise ValueError(f"unknown categorical field {name}")
    return maps, fills


def replay_categorical_fields(
    geometry: Mapping[str, Any],
    maps: Mapping[str, np.ndarray],
    fills: Mapping[str, int | bool],
) -> dict[str, np.ndarray]:
    """Extra aligned maps replayed on a replay's emitted ``geometry`` record."""
    view = SpatialView(geometry)
    return {
        name: view.categorical(values, fills[name]) for name, values in maps.items()
    }


def build_panoptic(
    height: int, width: int, void_value: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Stuff, things, a crowd, a void column, and a small corner thing, plus its table."""
    mask = np.zeros((height, width), dtype=np.int64)
    for seg_id, _, _, rows, cols in PANOPTIC_LAYOUT:
        mask[_span(rows, height), _span(cols, width)] = seg_id
    mask[:, -1] = void_value
    rows = [(seg_id, cat, crowd) for seg_id, cat, crowd, _, _ in PANOPTIC_LAYOUT]
    # Unsorted table order, so validation has to sort it.
    rows = rows[3:] + rows[:3] + [PANOPTIC_INVALID_ROW]
    segments = {
        "segment_ids": np.asarray([r[0] for r in rows], dtype=np.int64),
        "category_ids": np.asarray([r[1] for r in rows], dtype=np.int32),
        "is_crowd": np.asarray([r[2] for r in rows], dtype=np.bool_),
        "valid_mask": np.asarray([True] * (len(rows) - 1) + [False], dtype=np.bool_),
    }
    return mask, segments


def build_semantic_records(
    labels: Labels,
    seed: int,
    *,
    annotated: bool = False,
    mask_channel_axis: bool = False,
) -> tuple[dict[str, Any], ...]:
    records = []
    for idx, (height, width) in enumerate(PIPELINE_SIZES):
        mask = build_semantic_mask(seed + idx, height, width, labels)
        record = {
            "image": build_image(seed + idx, height, width),
            "mask": mask[..., np.newaxis] if mask_channel_axis else mask,
            "metadata": {
                "example_id": f"dense-{idx}",
                "height": np.int32(height),
                "width": np.int32(width),
            },
        }
        if annotated:
            record["annotation_valid_mask"] = build_annotation_valid_mask(height, width)
        records.append(record)
    return tuple(records)


def build_panoptic_records(
    seed: int, *, void_value: int, annotated: bool = False
) -> tuple[dict[str, Any], ...]:
    records = []
    for idx, (height, width) in enumerate(PIPELINE_SIZES):
        mask, segments = build_panoptic(height, width, void_value)
        record = {
            "image": build_image(seed + idx, height, width),
            "panoptic_mask": mask,
            "segments": segments,
            "metadata": {
                "example_id": f"pan-{idx}",
                "height": np.int32(height),
                "width": np.int32(width),
            },
        }
        if annotated:
            record["annotation_valid_mask"] = build_annotation_valid_mask(height, width)
        records.append(record)
    return tuple(records)


def write_dense_files(
    directory: Path, labels: Labels, seed: int
) -> tuple[list[Path], list[Path]]:
    from PIL import Image

    image_paths, mask_paths = [], []
    for record in build_semantic_records(labels, seed):
        name = record["metadata"]["example_id"]
        image_path = directory / f"{name}.png"
        mask_path = directory / f"{name}_mask.png"
        Image.fromarray(record["image"], mode="RGB").save(image_path)
        Image.fromarray(record["mask"], mode="L").save(mask_path)
        image_paths.append(image_path)
        mask_paths.append(mask_path)
    return image_paths, mask_paths


# ---------------------------------------------------------------------------
# Runners: the only code that knows today's API and output layout
# ---------------------------------------------------------------------------

# Loader coordinates and metadata describe iteration, not numerical behavior.
_SKIPPED_ROOTS = frozenset(
    {"metadata", "global_record_index", "epoch", "view", "batch_index"}
)
# Today's leaf path prefix -> the canonical name it reproduces. The longest listed
# prefix of a path wins and the rest of the path is appended. Each target family
# writes one key named after itself; validated original-frame inputs live under
# ``original/<family>/<input key>``.
_CANONICAL_PREFIXES: dict[tuple[str, ...], str] = {
    ("geometry",): "record",
    ("image",): "image",
    ("source_valid_mask",): "source_valid_mask",
    ("annotation_valid_mask",): "annotation_valid_mask",
    ("padding_mask",): "padding_mask",
    ("instance_ids",): "categorical/instance_ids",
    ("road_mask",): "categorical/road_mask",
    ("semantic",): "semantic",
    ("panoptic",): "panoptic",
    ("panoptic", "segment_ids"): "panoptic/target_segment_ids",
    ("original", "semantic", "mask"): "original/semantic/mask",
    ("original", "panoptic", "panoptic_mask"): "original/panoptic/mask",
    ("original", "panoptic", "segments"): "original/panoptic/segments",
    ("original", "annotation_valid_mask"): "original/annotation_valid_mask",
}
_TARGET_FAMILIES = ("semantic", "panoptic")


def _canonical_name(path: tuple[str, ...]) -> str:
    for length in range(len(path), 0, -1):
        if path[:length] in _CANONICAL_PREFIXES:
            return "/".join((_CANONICAL_PREFIXES[path[:length]], *path[length:]))
    raise KeyError(f"no canonical name for {'/'.join(path)}")


def _flatten(
    tree: Mapping[str, Any], prefix: tuple[str, ...] = ()
) -> dict[str, np.ndarray]:
    flat: dict[str, np.ndarray] = {}
    for key, value in tree.items():
        path = (*prefix, key)
        if path[0] in _SKIPPED_ROOTS:
            continue
        if isinstance(value, Mapping):
            flat |= _flatten(value, path)
        else:
            flat[_canonical_name(path)] = np.asarray(value)
    return flat


class LabelContract(NamedTuple):
    """The label fields a version-2 record carried for the family it was sampled for.

    Field names match the frozen ``record/<field>`` names they stand for.
    """

    mask_fill_value: np.ndarray
    class_values: np.ndarray


# Version-3 records drop these version-2 fields because the family config now supplies
# them. They are left out of the output comparison, and each frozen record's values
# are checked against the case's ``LabelContract`` instead.
_REMOVED_BY_DESIGN = frozenset({"record/mask_fill_value", "record/class_values"})


class CaseOutputs(NamedTuple):
    """Canonical outputs of a case and the label contract its frozen records carried."""

    values: dict[str, np.ndarray]
    contract: LabelContract


def _semantic_contract(config: SemanticTargetConfig) -> LabelContract:
    return LabelContract(
        np.asarray(config.ignore_value), np.asarray(config.class_values)
    )


def _panoptic_contract(config: PanopticTargetConfig) -> LabelContract:
    # Panoptic records carried their void fill and no class list.
    return LabelContract(np.asarray(config.void_value), np.zeros((0,), dtype=np.int32))


def _supervised(
    index_map: np.ndarray, padding_mask: np.ndarray | None = None
) -> np.ndarray:
    """Supervised pixels of a packed ``target_index_map``; padded batch rows have none."""
    valid = np.asarray(index_map) >= 0
    if padding_mask is not None:
        valid &= np.asarray(padding_mask, dtype=bool).reshape(-1, 1, 1)
    return valid


def _canonical(tree: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Canonical outputs of one replayed sample, record, or batch.

    A packed family ships each pixel's validity once, as ``target_index_map >= 0``,
    where the frozen layout kept a replay ``pixel_valid_mask`` and an equal
    ``supervised_pixel_valid_mask``; it must reproduce both.
    """
    flat = _flatten(tree)
    for family in _TARGET_FAMILIES:
        index_map = flat.get(f"{family}/target_index_map")
        if index_map is not None:
            valid = _supervised(index_map, flat.get("padding_mask"))
            flat[f"{family}/pixel_valid_mask"] = valid
            flat[f"{family}/supervised_pixel_valid_mask"] = valid
    return flat


def _packed_targets(family: str, targets: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Canonical target leaves and the supervised validity of their index map."""
    named = _flatten({family: targets})
    named[f"{family}/supervised_pixel_valid_mask"] = _supervised(
        targets["target_index_map"]
    )
    return named


# Semantic leaves that frozen layouts captured without packing never carried.
_SEMANTIC_PACKED_LEAVES = frozenset(
    {
        "class_ids",
        "class_indices",
        "target_index_map",
        "target_valid_mask",
        "num_targets",
        "supervision_valid",
        "supervised_pixel_valid_mask",
    }
)


def _prefixed(prefix: str, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {f"{prefix}/{name}": value for name, value in values.items()}


def _stacked(items: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    names = sorted(items[0])
    assert all(sorted(item) == names for item in items)
    return {name: np.stack([item[name] for item in items]) for name in names}


def _geometry_config(geometry: str, **overrides: Any) -> DenseGeometryConfig:
    return DenseGeometryConfig(**(GEOMETRY[geometry] | overrides))


def _semantic_family(labels: Labels, **overrides: Any) -> SemanticTargetConfig:
    return SemanticTargetConfig(
        class_values=labels.class_values, ignore_value=labels.ignore_value, **overrides
    )


def _panoptic_family(void_value: int, **overrides: Any) -> PanopticTargetConfig:
    return PanopticTargetConfig(
        class_values=PANOPTIC_CLASS_VALUES,
        thing_class_values=PANOPTIC_THING_CLASS_VALUES,
        void_value=void_value,
        max_segments=PANOPTIC_MAX_SEGMENTS,
        **overrides,
    )


# Records sampled without a family were captured with this semantic label contract.
_RECORD_CONTRACT = _semantic_contract(_semantic_family(LABELS["uint8"]))


def run_records(
    geometry: str,
    *,
    is_training: bool,
    contract: LabelContract,
    eval_canvas: tuple[int, int] | None = None,
) -> CaseOutputs:
    config = _geometry_config(geometry)
    seeds = RECORD_SEEDS if is_training else (None,)
    records = [
        sample_dense_geometry(
            size, config, is_training=is_training, seed=seed, eval_canvas=eval_canvas
        )
        for size in RECORD_SIZES
        for seed in seeds
    ]
    return CaseOutputs(
        _stacked([_canonical({"geometry": r}) for r in records]), contract
    )


def run_centered_crops(geometry: str) -> CaseOutputs:
    config = _geometry_config(geometry)
    records = []
    for size in RECORD_SIZES:
        record = sample_dense_geometry(size, config, is_training=True, seed=5)
        height, width = size
        for center in (
            (0.0, 0.0),
            (height / 2, width / 2),
            (height - 0.5, width - 0.5),
        ):
            for offset in ((0, 0), (3, -2)):
                records.append(center_dense_crop(record, center, offset=offset))
    return CaseOutputs(
        _stacked([_canonical({"geometry": r}) for r in records]), _RECORD_CONTRACT
    )


def _with_version(
    record: dict[str, np.ndarray], version: int | None
) -> dict[str, np.ndarray]:
    """Replay the sampled record, or relabel it as an older version to replay."""
    if version is None:
        return record
    return record | {"version": np.asarray(version, dtype=np.int32)}


def run_semantic_replay(
    *,
    geometry: str,
    size: tuple[int, int],
    labels: str,
    seed: int | None,
    overrides: Mapping[str, Any] | None = None,
    version: int | None = None,
    with_mask: bool = True,
    with_annotation: bool = False,
    categorical: tuple[str, ...] = (),
    eval_canvas: tuple[int, int] | None = None,
    example_valid: bool = True,
    float_image: bool = False,
) -> CaseOutputs:
    label_set = LABELS[labels]
    height, width = size
    config = _geometry_config(geometry, **(overrides or {}))
    if seed is None:
        record = sample_dense_geometry(
            size, config, is_training=False, eval_canvas=eval_canvas
        )
    else:
        record = sample_dense_geometry(size, config, is_training=True, seed=seed)
    record = _with_version(record, version)

    image_seed = 0 if seed is None else seed
    image_builder = build_float_image if float_image else build_image
    sample: dict[str, Any] = {"image": image_builder(image_seed, height, width)}
    if with_mask:
        sample["mask"] = build_semantic_mask(image_seed, height, width, label_set)
    if with_annotation:
        sample["annotation_valid_mask"] = build_annotation_valid_mask(height, width)
    maps, fills = build_categorical_fields(image_seed, height, width, categorical)

    family = _semantic_family(label_set)
    replayed = replay_dense_geometry(sample, record, targets=(family,))
    outputs = _canonical(
        replayed | replay_categorical_fields(replayed["geometry"], maps, fills)
    )
    if with_mask:
        # The frozen layout shipped the replayed class map, which the semantic leaves
        # now carry only as slots; the public SpatialView path reproduces it.
        outputs["semantic/mask"] = SpatialView(replayed["geometry"]).categorical(
            sample["mask"], family.ignore_value
        )
    contract = _semantic_contract(family)
    if example_valid:
        return CaseOutputs(outputs, contract)
    # Invalid (padded) examples were captured with targets packed from no valid pixel.
    targets = semantic_map_to_targets(
        None,
        class_values=family.class_values,
        ignore_value=family.ignore_value,
        pixel_valid_mask=np.zeros(replayed["source_valid_mask"].shape, dtype=bool),
    )
    return CaseOutputs(outputs | _packed_targets("semantic", targets), contract)


PANOPTIC_POLICY_CAPACITY: dict[OverflowPolicy, int] = {
    "error": 16,
    "exclude_supervision": 6,
    "merge_by_category": 6,
}


def run_panoptic_replay(
    *,
    geometry: str,
    size: tuple[int, int],
    seed: int | None,
    overrides: Mapping[str, Any] | None = None,
    version: int | None = None,
    center: tuple[float, float] | None = None,
    with_annotation: bool = False,
    categorical: tuple[str, ...] = (),
    void_value: int = 0,
    example_valid: bool = True,
) -> CaseOutputs:
    height, width = size
    config = _geometry_config(geometry, **(overrides or {}))
    record = sample_dense_geometry(
        size, config, is_training=seed is not None, seed=seed
    )
    if center is not None:
        record = center_dense_crop(record, (center[0] * height, center[1] * width))
    record = _with_version(record, version)

    image_seed = 0 if seed is None else seed
    mask, segments = build_panoptic(height, width, void_value)
    sample: dict[str, Any] = {
        "image": build_image(image_seed, height, width),
        "panoptic_mask": mask,
        "segments": segments,
    }
    if with_annotation:
        sample["annotation_valid_mask"] = build_annotation_valid_mask(height, width)
    maps, fills = build_categorical_fields(image_seed, height, width, categorical)

    family = _panoptic_family(void_value, emit_targets=False)
    replayed = replay_dense_geometry(sample, record, targets=(family,))
    outputs = _canonical(
        replayed | replay_categorical_fields(replayed["geometry"], maps, fills)
    )
    panoptic = replayed["panoptic"]
    for policy, capacity in PANOPTIC_POLICY_CAPACITY.items():
        if example_valid:
            packing = family.replace(
                emit_targets=True, max_targets=capacity, overflow_policy=policy
            )
            packed = replay_dense_geometry(sample, record, targets=(packing,))
            # Packing adds the target leaves; its index map marks supervised pixels.
            targets = {
                key: value
                for key, value in packed["panoptic"].items()
                if key not in panoptic
            }
        else:
            # The family packs targets for valid examples only; an invalid
            # (padded) example has no valid pixel.
            targets = panoptic_map_to_targets(
                panoptic["mask"],
                panoptic["segments"],
                class_values=family.class_values,
                thing_class_values=family.thing_class_values,
                void_value=void_value,
                max_segments=capacity,
                pixel_valid_mask=np.zeros_like(panoptic["pixel_valid_mask"]),
                overflow_policy=policy,
            )
        outputs |= _prefixed(policy, _packed_targets("panoptic", targets))
    return CaseOutputs(outputs, _panoptic_contract(family))


def run_restore(
    *, geometry: str, size: tuple[int, int], channels: int, from_model_input: bool
) -> CaseOutputs:
    record = sample_dense_geometry(size, _geometry_config(geometry), is_training=False)
    grid = record["model_input_size"] if from_model_input else record["grid_size"]
    scores = (
        np.random.default_rng(channels)
        .normal(size=(int(grid[0]), int(grid[1]), channels))
        .astype(np.float32)
    )
    restored = {
        "restore/scores": restore_dense_scores(
            scores, record, from_model_input=from_model_input
        ),
        "restore/predictions": restore_dense_predictions(
            scores, record, from_model_input=from_model_input
        ),
    }
    return CaseOutputs(_canonical({"geometry": record}) | restored, _RECORD_CONTRACT)


def _spec_contract(spec: VisionDenseSpec) -> LabelContract:
    if spec.panoptic is not None:
        return _panoptic_contract(spec.panoptic)
    assert spec.semantic is not None
    return _semantic_contract(spec.semantic)


def _bundle_outputs(
    bundle: Any, *, stack_batches: bool = True
) -> dict[str, np.ndarray]:
    outputs: dict[str, np.ndarray] = {}
    for stage, iterate in (("host", bundle.iter_host), ("ready", bundle.iter_ready)):
        with iterate() as batches:
            flat = [_canonical(batch) for batch in batches]
        if stack_batches:
            outputs |= _prefixed(stage, _stacked(flat))
        else:
            for index, values in enumerate(flat):
                outputs |= _prefixed(f"{stage}/batch_{index}", values)
    return outputs


def _loader_options(mode: PipelineMode, batch_size: int = 2) -> LoaderOptions:
    return LoaderOptions(
        global_batch_size=batch_size, mode=mode, seed=11, num_workers=0
    )


def _segmentation_spec(variant: str) -> VisionDenseSpec:
    if variant == "targets_photometric":
        return VisionDenseSpec(
            geometry=_geometry_config(
                "resize_range",
                train_resize_range=(24, 56),
                eval_long_side=48,
                image_pad_mode="REFLECT",
            ),
            semantic=_semantic_family(LABELS["uint8"]),
            eval_canvas=(32, 48),
            photometric=PhotometricDistortionConfig(probability=1.0),
        )
    if variant == "no_targets_color_jitter":
        return VisionDenseSpec(
            geometry=_geometry_config(
                "resize_range",
                train_resize_range=(24, 56),
                eval_long_side=32,
                image_pad_value=CONSTANT_FILL,
            ),
            semantic=_semantic_family(LABELS["uint16"], expand_masks=False),
            color_jitter=ColorJitterConfig(
                brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05
            ),
        )
    # The registered recipes, shrunk to 32-pixel crops and evaluation sides so batches
    # stay small.
    preset = VisionDenseSpec.from_preset(variant)
    return preset.replace(
        geometry=preset.geometry.replace(train_crop_size=32, eval_long_side=32),
        semantic=_semantic_family(LABELS["uint8"]),
    )


# Original-frame leaves differ in shape between records, so they only batch singly and
# their batches are kept apart rather than stacked.
KEEP_ORIGINAL_BATCH_SIZE = 1


def run_segmentation_pipeline(
    *,
    variant: str,
    mode: PipelineMode,
    annotated: bool = False,
    keep_original: bool = False,
    mask_channel_axis: bool = False,
) -> CaseOutputs:
    spec = _segmentation_spec(variant).replace(keep_original_annotations=keep_original)
    batch_size = KEEP_ORIGINAL_BATCH_SIZE if keep_original else 2
    labels = "uint16" if variant == "no_targets_color_jitter" else "uint8"
    source = InMemoryRecordSource(
        records=build_semantic_records(
            LABELS[labels],
            seed=40,
            annotated=annotated,
            mask_channel_axis=mask_channel_axis,
        ),
        name=f"dense-parity-{variant}",
    )
    bundle = xylax.load(
        source,
        spec,
        loader_options=_loader_options(mode, batch_size),
        topology=TopologySpec(),
    )
    return CaseOutputs(
        _bundle_outputs(bundle, stack_batches=not keep_original), _spec_contract(spec)
    )


def run_panoptic_pipeline(
    *,
    emit_targets: bool,
    mode: PipelineMode,
    void_value: int = 0,
    annotated: bool = False,
    keep_original: bool = False,
) -> CaseOutputs:
    spec = VisionDenseSpec(
        geometry=_geometry_config(
            "resize_range",
            train_resize_range=(24, 56),
            eval_long_side=48,
            image_pad_mode="SYMMETRIC",
        ),
        panoptic=_panoptic_family(
            void_value,
            max_targets=6,
            overflow_policy="merge_by_category",
            emit_targets=emit_targets,
        ),
        eval_canvas=(32, 48),
        photometric=PhotometricDistortionConfig(probability=1.0),
        keep_original_annotations=keep_original,
    )
    source = InMemoryRecordSource(
        records=build_panoptic_records(
            seed=60, void_value=void_value, annotated=annotated
        ),
        name=f"panoptic-parity-{emit_targets}",
    )
    batch_size = KEEP_ORIGINAL_BATCH_SIZE if keep_original else 2
    bundle = xylax.load(
        source,
        spec,
        loader_options=_loader_options(mode, batch_size),
        topology=TopologySpec(),
    )
    return CaseOutputs(
        _bundle_outputs(bundle, stack_batches=not keep_original), _spec_contract(spec)
    )


def run_bucketed_eval() -> CaseOutputs:
    spec = _segmentation_spec("targets_photometric").replace(eval_canvas=None)
    source = InMemoryRecordSource(
        records=build_semantic_records(LABELS["uint8"], seed=80),
        name="dense-parity-buckets",
    )
    bundles = xylax_vision.load_bucketed_eval(
        source,
        spec,
        loader_options=_loader_options("eval"),
        buckets=[(32, 48), (48, 32), (32, 32)],
        topology=TopologySpec(),
    )
    outputs: dict[str, np.ndarray] = {}
    for (height, width), bundle in bundles:
        outputs |= _prefixed(f"{height}x{width}", _bundle_outputs(bundle))
    return CaseOutputs(outputs, _spec_contract(spec))


def run_dense_files(directory: Path) -> CaseOutputs:
    labels = LABELS["uint8"]
    image_paths, mask_paths = write_dense_files(directory, labels, seed=90)
    config = _geometry_config(
        "resize_range", train_resize_range=(24, 56), eval_long_side=48
    )
    semantic = _semantic_family(labels)
    spec = VisionDenseSpec(geometry=config, semantic=semantic)
    evaluation = load_dense_from_files(
        image_paths,
        spec.replace(eval_canvas=(32, 48)),
        mask_paths=mask_paths,
        loader_options=_loader_options("eval"),
        topology=TopologySpec(),
    )
    seeded = load_dense_from_files(
        image_paths,
        spec,
        mask_paths=mask_paths,
        seeds=np.asarray([[1, 2], [3, 4], [5, 6]], dtype=np.int32),
        loader_options=_loader_options("train"),
        topology=TopologySpec(),
    )
    outputs = _prefixed("eval", _bundle_outputs(evaluation)) | _prefixed(
        "seeded", _bundle_outputs(seeded)
    )
    return CaseOutputs(outputs, _semantic_contract(semantic))


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

_SEMANTIC_REPLAYS: dict[str, dict[str, Any]] = {
    "train_flip_prepad_constant_antialias": {
        "geometry": "flip_prepad",
        "size": (37, 53),
        "labels": "uint8",
        "seed": 3,
        "overrides": {"image_pad_value": CONSTANT_FILL},
        "with_annotation": True,
        "categorical": ("instance_ids", "road_mask"),
    },
    "train_crop_reflect_no_antialias": {
        "geometry": "noflip_crop",
        "size": (64, 48),
        "labels": "uint16",
        "seed": 5,
        "overrides": {"image_antialias": False, "image_pad_mode": "REFLECT"},
    },
    "train_flip_prepad_symmetric_antialias": {
        "geometry": "flip_prepad",
        "size": (41, 29),
        "labels": "int32",
        "seed": 1,
        "overrides": {"image_pad_mode": "SYMMETRIC"},
        "with_annotation": True,
    },
    "train_flip_prepad_constant_no_antialias": {
        "geometry": "flip_prepad",
        "size": (17, 61),
        "labels": "uint8",
        "seed": 2,
        "overrides": {"image_antialias": False, "image_pad_value": CONSTANT_FILL},
        "categorical": ("instance_ids",),
    },
    "train_scale_range_reflect": {
        "geometry": "scale_range",
        "size": (64, 48),
        "labels": "uint8",
        "seed": 9,
        "overrides": {"image_pad_mode": "REFLECT"},
    },
    # Version-1 records resample the full frame and then crop; version 2 resamples only
    # the crop window. These seeds make the two round some pixels differently, so the
    # fixture tells the paths apart.
    "train_version1_crop_antialias": {
        "geometry": "noflip_crop",
        "size": (37, 53),
        "labels": "uint8",
        "seed": 7,
        "version": 1,
    },
    "train_version1_flip_reflect_no_antialias": {
        "geometry": "resize_range",
        "size": (41, 29),
        "labels": "uint16",
        "seed": 21,
        "version": 1,
        "overrides": {
            "horizontal_flip_probability": 1.0,
            "image_antialias": False,
            "image_pad_mode": "REFLECT",
        },
        "with_annotation": True,
    },
    # A crop starting 7 columns into the resized frame: mirroring before the crop would
    # select a different window, unlike the case above whose crop spans the whole width.
    "train_version1_flip_column_offset_reflect_no_antialias": {
        "geometry": "resize_range",
        "size": (37, 53),
        "labels": "uint16",
        "seed": 21,
        "version": 1,
        "overrides": {
            "horizontal_flip_probability": 1.0,
            "image_antialias": False,
            "image_pad_mode": "REFLECT",
        },
        "with_annotation": True,
    },
    "train_without_mask": {
        "geometry": "resize_range",
        "size": (37, 53),
        "labels": "uint8",
        "seed": 8,
        "with_mask": False,
    },
    "train_invalid_example": {
        "geometry": "resize_range",
        "size": (64, 48),
        "labels": "uint8",
        "seed": 10,
        "example_valid": False,
    },
    "eval_patch_multiple_antialias": {
        "geometry": "resize_range",
        "size": (37, 53),
        "labels": "uint8",
        "seed": None,
        "overrides": {"image_pad_value": CONSTANT_FILL},
    },
    "eval_fixed_canvas_reflect_no_antialias": {
        "geometry": "fixed_canvas",
        "size": (64, 48),
        "labels": "uint16",
        "seed": None,
        "overrides": {"image_antialias": False, "image_pad_mode": "REFLECT"},
        "with_annotation": True,
    },
    "eval_upscale_symmetric": {
        "geometry": "scale_range",
        "size": (41, 29),
        "labels": "int32",
        "seed": None,
        "overrides": {"image_pad_mode": "SYMMETRIC"},
        "categorical": ("instance_ids", "road_mask"),
    },
    "eval_canvas_argument": {
        "geometry": "resize_range",
        "size": (17, 61),
        "labels": "uint8",
        "seed": None,
        "eval_canvas": (48, 64),
    },
    "eval_unresized_canvas": {
        "geometry": "fixed_canvas",
        "size": (32, 48),
        "labels": "uint8",
        "seed": None,
        "overrides": {"image_pad_mode": "SYMMETRIC"},
    },
    "train_float_image_crop_no_antialias": {
        "geometry": "noflip_crop",
        "size": (37, 53),
        "labels": "uint8",
        "seed": 11,
        "overrides": {"image_antialias": False},
        "float_image": True,
    },
    "eval_float_image_antialias": {
        "geometry": "resize_range",
        "size": (41, 29),
        "labels": "uint8",
        "seed": None,
        "float_image": True,
    },
}

_PANOPTIC_REPLAYS: dict[str, dict[str, Any]] = {
    "train_flip_centered_constant_antialias": {
        "geometry": "resize_range",
        "size": (37, 53),
        "seed": 3,
        "overrides": {
            "horizontal_flip_probability": 1.0,
            "train_resize_range": (40, 48),
            "image_pad_value": CONSTANT_FILL,
        },
        "center": (0.3, 0.25),
        "with_annotation": True,
        "categorical": ("instance_ids",),
    },
    # Version-1 records resample the full frame and then crop; version 2 resamples only
    # the crop window. These seeds make the two round some pixels differently, so the
    # fixture tells the paths apart.
    "train_version1_symmetric_no_antialias": {
        "geometry": "noflip_crop",
        "size": (64, 48),
        "seed": 7,
        "version": 1,
        "overrides": {"image_antialias": False, "image_pad_mode": "SYMMETRIC"},
    },
    "train_prepad_reflect": {
        "geometry": "flip_prepad",
        "size": (41, 29),
        "seed": 1,
        "overrides": {"image_pad_mode": "REFLECT"},
    },
    "eval_fixed_canvas": {
        "geometry": "fixed_canvas",
        "size": (37, 53),
        "seed": None,
    },
    "eval_upscale_annotated": {
        "geometry": "scale_range",
        "size": (41, 29),
        "seed": None,
        "with_annotation": True,
    },
    "train_prepad_annotated_void_5": {
        "geometry": "flip_prepad",
        "size": (37, 53),
        "seed": 2,
        "with_annotation": True,
        "void_value": PANOPTIC_NONZERO_VOID,
    },
    "eval_fixed_canvas_void_5": {
        "geometry": "fixed_canvas",
        "size": (41, 29),
        "seed": None,
        "void_value": PANOPTIC_NONZERO_VOID,
    },
    "train_invalid_example": {
        "geometry": "resize_range",
        "size": (64, 48),
        "seed": 10,
        "example_valid": False,
    },
}

_RESTORES: dict[str, dict[str, Any]] = {
    "patch_grid": {"geometry": "resize_range", "size": (37, 53), "channels": 3},
    "patch_grid_fixed_canvas": {
        "geometry": "fixed_canvas",
        "size": (41, 29),
        "channels": 2,
    },
    "patch_grid_upscale": {"geometry": "scale_range", "size": (23, 23), "channels": 3},
    "patch_grid_single_channel": {
        "geometry": "resize_range",
        "size": (41, 29),
        "channels": 1,
    },
}

CASES: dict[str, Callable[[], CaseOutputs]] = {}
for _geometry in (
    "resize_range",
    "scale_range",
    "flip_prepad",
    "noflip_crop",
    "fixed_canvas",
):
    for _mode, _is_training in (("train", True), ("eval", False)):
        CASES[f"semantic_records/{_geometry}/{_mode}"] = functools.partial(
            run_records,
            _geometry,
            is_training=_is_training,
            contract=_RECORD_CONTRACT,
        )
CASES["semantic_records/resize_range/eval_canvas_argument"] = functools.partial(
    run_records,
    "resize_range",
    is_training=False,
    contract=_RECORD_CONTRACT,
    eval_canvas=(48, 64),
)
CASES["panoptic_records/scale_range/train"] = functools.partial(
    run_records,
    "scale_range",
    is_training=True,
    contract=_panoptic_contract(_panoptic_family(0)),
)
CASES["panoptic_records/fixed_canvas/eval_void_5"] = functools.partial(
    run_records,
    "fixed_canvas",
    is_training=False,
    contract=_panoptic_contract(_panoptic_family(PANOPTIC_NONZERO_VOID)),
)
CASES["centered_crops/resize_range"] = functools.partial(
    run_centered_crops, "resize_range"
)
CASES["centered_crops/flip_prepad"] = functools.partial(
    run_centered_crops, "flip_prepad"
)
for _name, _params in _SEMANTIC_REPLAYS.items():
    CASES[f"semantic_replay/{_name}"] = functools.partial(
        run_semantic_replay, **_params
    )
for _name, _params in _PANOPTIC_REPLAYS.items():
    CASES[f"panoptic_replay/{_name}"] = functools.partial(
        run_panoptic_replay, **_params
    )
for _name, _params in _RESTORES.items():
    CASES[f"restore/{_name}"] = functools.partial(
        run_restore, **_params, from_model_input=False
    )
    CASES[f"restore/{_name}/from_model_input"] = functools.partial(
        run_restore, **_params, from_model_input=True
    )
for _variant in (
    "targets_photometric",
    "no_targets_color_jitter",
    "segmentation_a1",
    "segmentation_a2",
    "segmentation_a3",
):
    for _mode in ("train", "eval"):
        CASES[f"segmentation_pipeline/{_variant}/{_mode}"] = functools.partial(
            run_segmentation_pipeline, variant=_variant, mode=_mode
        )
for _mode in ("train", "eval"):
    CASES[f"segmentation_pipeline/targets_photometric_annotated/{_mode}"] = (
        functools.partial(
            run_segmentation_pipeline,
            variant="targets_photometric",
            mode=_mode,
            annotated=True,
        )
    )
    CASES[f"panoptic_pipeline/targets/{_mode}"] = functools.partial(
        run_panoptic_pipeline, emit_targets=True, mode=_mode
    )
    CASES[f"panoptic_pipeline/targets_annotated_void_5/{_mode}"] = functools.partial(
        run_panoptic_pipeline,
        emit_targets=True,
        mode=_mode,
        void_value=PANOPTIC_NONZERO_VOID,
        annotated=True,
    )
CASES["segmentation_pipeline/keep_original/eval"] = functools.partial(
    run_segmentation_pipeline,
    variant="targets_photometric",
    mode="eval",
    annotated=True,
    keep_original=True,
    mask_channel_axis=True,
)
CASES["panoptic_pipeline/no_targets/eval"] = functools.partial(
    run_panoptic_pipeline, emit_targets=False, mode="eval"
)
CASES["panoptic_pipeline/keep_original/eval"] = functools.partial(
    run_panoptic_pipeline,
    emit_targets=True,
    mode="eval",
    void_value=PANOPTIC_NONZERO_VOID,
    annotated=True,
    keep_original=True,
)
CASES["bucketed_eval"] = run_bucketed_eval

FILE_CASES: dict[str, Callable[[Path], CaseOutputs]] = {
    "dense_files": run_dense_files,
}

# The same version-1 replay cases with version-2 records.
VERSION_TWO_COUNTERPARTS: dict[str, Callable[[], CaseOutputs]] = {
    f"{kind}/{name}": functools.partial(run, **(params | {"version": 2}))
    for kind, run, replays in (
        ("semantic_replay", run_semantic_replay, _SEMANTIC_REPLAYS),
        ("panoptic_replay", run_panoptic_replay, _PANOPTIC_REPLAYS),
    )
    for name, params in replays.items()
    if params.get("version") == 1
}


# ---------------------------------------------------------------------------
# Comparison against the frozen fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _opencv_without_ipp() -> Iterator[None]:
    """Use OpenCV's own resize kernels, as the fixture capture did.

    Intel IPP picks resize kernels by CPU feature set: AVX-512, AVX2, and SSE4.2
    kernels moved restored float scores by up to 6.7e-6 and rounded replayed pixels
    differently. OpenCV's own kernels gave identical bits at every dispatch level down
    to its SSE3 baseline. The switch is per thread; OpenCV runs here only in direct
    replay and restore calls on the test thread.
    """
    import cv2

    previous = cv2.ipp.useIPP()
    cv2.ipp.setUseIPP(False)
    yield
    cv2.ipp.setUseIPP(previous)


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    assert FIXTURE_PATH.is_file(), f"Missing frozen dense reference: {FIXTURE_PATH}"
    with np.load(FIXTURE_PATH, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _case_reference(
    reference: Mapping[str, np.ndarray], case: str
) -> dict[str, np.ndarray]:
    needle = f"{case}{CASE_SEPARATOR}"
    return {
        key[len(needle) :]: value
        for key, value in reference.items()
        if key.startswith(needle)
    }


def _assert_removed_fields_match_contract(
    case: str, expected: dict[str, np.ndarray], contract: LabelContract
) -> None:
    """Pop the frozen removed-by-design fields and check them against ``contract``.

    Batched values are checked on real rows only: padded rows were zero-filled.
    """
    removed = [
        name
        for name in sorted(expected)
        if "/".join(name.split("/")[-2:]) in _REMOVED_BY_DESIGN
    ]
    assert removed, f"{case}: no frozen record label fields"
    for name in removed:
        *stage, _, field = name.split("/")
        want = getattr(contract, field)
        frozen = expected.pop(name)
        rows = frozen if frozen.ndim > want.ndim else frozen[np.newaxis]
        real = expected.get("/".join((*stage, "padding_mask")))
        if real is not None:
            rows = rows[real]
        assert len(rows), f"{case}: {name} has no real rows"
        for row in rows:
            np.testing.assert_array_equal(row, want, err_msg=f"{case}: {name}")


def _assert_class_maps_match_index_maps(
    case: str, expected: dict[str, np.ndarray], actual: CaseOutputs
) -> None:
    """Pop each frozen batch ``semantic/mask`` and check it against its index map.

    Batches no longer ship the replayed class map: supervised pixels must hold their
    slot's class value and every other real pixel the ignore value, except
    annotation-invalid pixels, whose class no longer ships.
    """
    contract = actual.contract
    lookup = np.append(contract.class_values, contract.mask_fill_value)
    for name in sorted(expected):
        if not name.endswith("semantic/mask") or name in actual.values:
            continue
        frozen = expected.pop(name)
        root = name[: -len("semantic/mask")]
        derived = lookup[actual.values[f"{root}semantic/target_index_map"]]
        checked = np.ones(frozen.shape, dtype=bool)
        for key in ("annotation_valid_mask", "padding_mask"):
            gate = actual.values.get(f"{root}{key}")
            if gate is not None:
                checked &= np.asarray(gate, dtype=bool).reshape(
                    gate.shape + (1,) * (frozen.ndim - gate.ndim)
                )
        assert checked.any(), f"{case}: {name} has no checked pixel"
        np.testing.assert_array_equal(
            derived[checked], frozen[checked], err_msg=f"{case}: {name}"
        )
        if f"{root}semantic/target_index_map" not in expected:
            # Captured before semantic batches always carried packed targets.
            for leaf in _SEMANTIC_PACKED_LEAVES:
                actual.values.pop(f"{root}semantic/{leaf}", None)


def _assert_matches_reference(
    reference: Mapping[str, np.ndarray], case: str, actual: CaseOutputs
) -> None:
    expected = _case_reference(reference, case)
    assert expected, f"no frozen outputs for case {case!r}"
    _assert_removed_fields_match_contract(case, expected, actual.contract)
    _assert_class_maps_match_index_maps(case, expected, actual)
    assert sorted(actual.values) == sorted(expected)
    for name, want in expected.items():
        got = np.asarray(actual.values[name])
        if name.endswith("record/version"):
            sampled = want == FROZEN_SAMPLED_VERSION
            want = np.where(sampled, SAMPLED_VERSION, want).astype(want.dtype)
        assert got.dtype == want.dtype, (
            f"{case}: {name} dtype {got.dtype} != {want.dtype}"
        )
        assert got.shape == want.shape, (
            f"{case}: {name} shape {got.shape} != {want.shape}"
        )
        from_device = DEVICE_SEGMENT in name.split("/")
        if from_device and np.issubdtype(want.dtype, np.floating):
            np.testing.assert_allclose(
                got, want, rtol=0, atol=DEVICE_FLOAT_ATOL, err_msg=f"{case}: {name}"
            )
        else:
            np.testing.assert_array_equal(got, want, err_msg=f"{case}: {name}")


def test_reference_fixture_is_small_and_covers_every_case(
    reference: dict[str, np.ndarray],
) -> None:
    size_bytes = FIXTURE_PATH.stat().st_size
    assert 0 < size_bytes <= MAX_FIXTURE_BYTES
    assert str(reference[META_SOURCE_REVISION]) == SOURCE_REVISION
    captured = {
        key.split(CASE_SEPARATOR, 1)[0]
        for key in reference
        if key != META_SOURCE_REVISION
    }
    assert captured == set(CASES) | set(FILE_CASES)


@pytest.mark.parametrize("case", sorted(CASES))
def test_dense_outputs_match_frozen_reference(
    case: str, reference: dict[str, np.ndarray]
) -> None:
    _assert_matches_reference(reference, case, CASES[case]())


@pytest.mark.parametrize("case", sorted(FILE_CASES))
def test_file_backed_dense_outputs_match_frozen_reference(
    case: str, reference: dict[str, np.ndarray], tmp_path: Path
) -> None:
    _assert_matches_reference(reference, case, FILE_CASES[case](tmp_path))


@pytest.mark.parametrize("case", sorted(VERSION_TWO_COUNTERPARTS))
def test_version_one_replay_cases_tell_versions_apart(
    case: str, reference: dict[str, np.ndarray]
) -> None:
    frozen = _case_reference(reference, case)["image"]
    windowed = VERSION_TWO_COUNTERPARTS[case]().values["image"]
    assert not np.array_equal(frozen, windowed)
