"""Paste annotated instances into a frame and update its dense labels (pure NumPy/Pillow).

``composite_instances`` places each requested instance by its anchor (the
bottom centre of its crop, at the waterline), checks the placement constraints,
blends it, and writes its class on the object's pixels whose rendered weight
(the final alpha) is at least 0.5. Every blending mode composites with an
explicit alpha, so labels describe the pixels that were rendered. Every instance
is either placed or rejected with counted reasons; nothing is substituted. An
instance without a class is a null paste: it takes background pixels from
another allowed location of the same frame at about the same depth, checked like
a destination, goes through the same placement and blending, and writes no label,
which measures how much a model reacts to compositing seams alone (Dwibedi et
al., ICCV 2017; Blum et al., Fishyscapes, IJCV 2021).

Each paste draws its blending mode from the rule's weighted mix, because mixing
modes keeps a model from learning any one mode's seams (Dwibedi et al.). Draws
use deterministic PCG64 generators seeded from ``seed``, the instance index, and
the attempt index or a fixed salt for the mode.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
import hashlib
import math
from typing import Any

import numpy as np
from PIL import Image

from justdata.core.executed_config import canonical_config_json
from justdata.vision.host.colorspace import (
    estimate_illuminant,
    linear_to_srgb,
    srgb_to_linear,
)
from justdata.vision.host.filters import gaussian_blur_hwc
from justdata.vision.host.horizon import Horizon, horizon_coordinates

COMPOSITE_VERSION = "2.1.0"
LABEL_ALPHA_THRESHOLD = 0.5
REFERENCE_WIDTH = 1024
PLACEMENT_SCALES = ("keep_row", "horizon")
BLENDING_MODES = ("hard", "soft_edge", "harmonized")
_BLENDING_DRAW = 0x424C4E44
_NO_ANCHOR = "no_allowed_anchor"
_SCALE_OUT_OF_RANGE = "scale_out_of_range"


@dataclass(frozen=True, eq=False)
class Instance:
    """An annotated object crop to paste.

    ``image`` is ``[h, w, 3]`` uint8 and ``alpha`` ``[h, w]`` bool or float in
    ``[0, 1]``. The crop's bottom row is the waterline, at
    ``anchor_row_fraction`` of the source image height. ``class_id=None`` makes
    a null paste. ``source_horizon_offset_px`` is the distance in source pixels
    from the source horizon down to the waterline, needed for horizon scaling.
    ``has_context`` states that the crop's pixels where alpha is below 0.5 are
    the real surroundings from the source frame, which soft edges may then
    show. Without context those pixels are replaced by the nearest object
    colours before any resampling or blending, so they never reach the output.
    ``source_illuminant`` is ``estimate_illuminant`` of the source frame;
    harmonized blending adapts the object from it to the destination frame's.
    """

    image: Any
    alpha: Any
    class_id: int | None
    source_id: str
    anchor_row_fraction: float
    source_horizon_offset_px: float | None = None
    has_context: bool = False
    source_illuminant: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class PlacementRule:
    """Where and at what scale instances may be placed."""

    scale: str = "keep_row"
    max_outside_allowed_share: float = 0.05
    min_visible_pixels: int = 64
    allow_overlap: bool = False
    border_margin_px: int = 0
    max_attempts: int = 50
    min_scale: float = 0.0
    max_scale: float = 2.0
    null_source_max_shift: float | None = 0.5

    def __post_init__(self) -> None:
        if self.scale not in PLACEMENT_SCALES:
            raise ValueError(f"PlacementRule scale must be one of {PLACEMENT_SCALES}.")
        if not (
            math.isfinite(self.min_scale)
            and math.isfinite(self.max_scale)
            and 0.0 <= self.min_scale <= self.max_scale
            and self.max_scale > 0.0
        ):
            raise ValueError(
                "PlacementRule needs finite 0 <= min_scale <= max_scale with "
                "max_scale > 0."
            )
        if not 0.0 <= self.max_outside_allowed_share <= 1.0:
            raise ValueError("max_outside_allowed_share must be in [0, 1].")
        if self.min_visible_pixels < 1 or self.border_margin_px < 0:
            raise ValueError(
                "min_visible_pixels must be positive and border_margin_px non-negative."
            )
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive.")
        if self.null_source_max_shift is not None and not (
            math.isfinite(self.null_source_max_shift)
            and self.null_source_max_shift >= 0.0
        ):
            raise ValueError("null_source_max_shift must be None or finite and >= 0.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "max_outside_allowed_share": self.max_outside_allowed_share,
            "min_visible_pixels": self.min_visible_pixels,
            "allow_overlap": self.allow_overlap,
            "border_margin_px": self.border_margin_px,
            "max_attempts": self.max_attempts,
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
            "null_source_max_shift": self.null_source_max_shift,
        }


@dataclass(frozen=True, slots=True)
class BlendingRule:
    """How placed instances are blended."""

    mix: tuple[tuple[str, float], ...] = (("hard", 1.0),)
    edge_sigma_px: float = 1.0
    harmonization_strength: float = 1.0

    def __post_init__(self) -> None:
        mix = tuple((str(mode), float(weight)) for mode, weight in self.mix)
        object.__setattr__(self, "mix", mix)
        modes = [mode for mode, _weight in mix]
        if not mix or len(set(modes)) != len(modes):
            raise ValueError("BlendingRule mix needs at least one mode, each once.")
        for mode, weight in mix:
            if mode not in BLENDING_MODES:
                raise ValueError(f"BlendingRule modes must be in {BLENDING_MODES}.")
            if not (math.isfinite(weight) and weight > 0.0):
                raise ValueError(
                    "BlendingRule mix weights must be finite and positive."
                )
        if not self.edge_sigma_px > 0:
            raise ValueError("edge_sigma_px must be positive.")
        if not 0.0 <= self.harmonization_strength <= 1.0:
            raise ValueError("harmonization_strength must be in [0, 1].")

    def draw_mode(self, draw: float) -> str:
        """The mode whose share of the total weight contains ``draw`` in [0, 1)."""
        total = sum(weight for _mode, weight in self.mix)
        cumulative = 0.0
        for mode, weight in self.mix:
            cumulative += weight / total
            if draw < cumulative:
                return mode
        return self.mix[-1][0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mix": [[mode, weight] for mode, weight in self.mix],
            "edge_sigma_px": self.edge_sigma_px,
            "harmonization_strength": self.harmonization_strength,
        }


@dataclass(frozen=True, slots=True)
class CompositeDescriptor:
    """Versioned, serializable semantics of one compositing configuration."""

    placement: PlacementRule
    blending: BlendingRule
    version: str = COMPOSITE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "placement": self.placement.to_dict(),
            "blending": self.blending.to_dict(),
            "label_alpha_threshold": LABEL_ALPHA_THRESHOLD,
            "reference_width": REFERENCE_WIDTH,
            "anchor": "crop_bottom_row_and_centre_column",
            "draws": "stateless_fold_in_seed_instance_then_attempt_pcg64",
            "mode_draw": f"stateless_fold_in_seed_instance_then_{_BLENDING_DRAW}",
            "scale_limits": "anchors_restricted_to_scale_range",
            "null_source": (
                "uniform_over_allowed_anchors_in_depth_band_window_in_image_"
                "box_clear_of_destination"
            ),
            "null_source_depth": "distance_below_horizon_else_row",
            "null_source_checks": (
                "alpha_weighted_outside_allowed_share_and_no_drawn_pixel_outside_valid"
            ),
            "resize": "bilinear_antialias_round_size",
            "without_context": "outside_alpha_filled_from_nearest_object_pixels",
            "soft_edge": "gaussian_blur_reflect_101_of_binary_alpha",
            "harmonization": (
                "linear_light_von_kries_gains_of_frame_illuminant_ratio_"
                "strength_as_exponent"
            ),
            "illuminant_estimate": (
                "grey_edge_order_1_minkowski_6_sigma_width_over_1024_"
                "gradients_per_reference_pixel"
            ),
            "composite": "background_times_one_minus_alpha_plus_object_times_alpha",
            "label_write": "object_pixels_with_final_alpha_at_least_threshold_and_valid",
        }

    @property
    def identity(self) -> str:
        payload = canonical_config_json(self.to_dict())
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"composite@{self.version}:sha256:{digest}"


@dataclass(frozen=True, slots=True)
class PasteRecord:
    """Outcome of one requested instance."""

    source_id: str
    class_id: int | None
    status: str
    reason: str | None
    attempts: int
    rejections: tuple[tuple[str, int], ...]
    box: tuple[int, int, int, int] | None
    anchor: tuple[int, int] | None
    null_source_anchor: tuple[int, int] | None
    null_source_box: tuple[int, int, int, int] | None
    null_source_outside_allowed_share: float | None
    scale: float | None
    visible_pixels: int
    instance_id: int | None
    blending: tuple[tuple[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "class_id": self.class_id,
            "status": self.status,
            "reason": self.reason,
            "attempts": self.attempts,
            "rejections": dict(self.rejections),
            "box": None if self.box is None else list(self.box),
            "anchor": None if self.anchor is None else list(self.anchor),
            "null_source_anchor": (
                None
                if self.null_source_anchor is None
                else list(self.null_source_anchor)
            ),
            "null_source_box": (
                None if self.null_source_box is None else list(self.null_source_box)
            ),
            "null_source_outside_allowed_share": self.null_source_outside_allowed_share,
            "scale": self.scale,
            "visible_pixels": self.visible_pixels,
            "instance_id": self.instance_id,
            "blending": dict(self.blending),
        }


@dataclass(frozen=True, eq=False)
class CompositeResult:
    image: np.ndarray
    mask: np.ndarray
    instance_map: np.ndarray | None
    pasted: np.ndarray
    null_pasted: np.ndarray
    records: tuple[PasteRecord, ...]
    identity: str


@dataclass(frozen=True)
class _NullSource:
    anchor: tuple[int, int]
    box: tuple[int, int, int, int]
    outside_allowed_share: float


@dataclass(frozen=True)
class _Placement:
    anchor: tuple[int, int]
    scale: float
    box: tuple[int, int, int, int]
    canvas: tuple[int, int, int, int]
    alpha: np.ndarray
    footprint: np.ndarray
    rgb: np.ndarray
    source_illuminant: np.ndarray | None
    mode: str
    null_source: _NullSource | None


class _Scene:
    """Mutable state of one compositing call."""

    @property
    def illuminant(self) -> np.ndarray:
        """Grey-Edge estimate of the original frame, computed once when needed."""
        if self._illuminant is None:
            self._illuminant = estimate_illuminant(
                self.original / np.float32(255.0), self.valid
            ).astype(np.float64)
        return self._illuminant

    def depth(self, row: int, column: int) -> float:
        """Distance of a pixel centre below the horizon, or its row without one."""
        if self.horizon is None:
            return row + 0.5
        below, _along = horizon_coordinates(
            (self.horizon.left_row, self.horizon.right_row),
            self.width,
            column + 0.5,
            row + 0.5,
        )
        return float(below)

    def __init__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        allowed: np.ndarray,
        valid: np.ndarray,
        instance_map: np.ndarray | None,
        horizon: Horizon | None,
    ) -> None:
        self.original = image.astype(np.float32)
        self.canvas = self.original.copy()
        self.original_mask = mask
        self.mask = mask.copy()
        self.original_instances = instance_map
        self.instances = None if instance_map is None else instance_map.copy()
        self.allowed = allowed
        self.valid = valid
        self.horizon = horizon
        self.height, self.width = int(mask.shape[0]), int(mask.shape[1])
        self.pixel_scale = self.width / REFERENCE_WIDTH
        self.pasted = np.zeros_like(allowed)
        self.null_pasted = np.zeros_like(allowed)
        self.occupied = np.zeros_like(allowed)
        self.owner = np.full(mask.shape, -1, np.int64)
        self.anchors = np.argwhere(allowed)
        self._illuminant: np.ndarray | None = None
        self.anchor_below: np.ndarray | None = None
        if horizon is not None and self.anchors.size:
            below, _along = horizon_coordinates(
                (horizon.left_row, horizon.right_row),
                self.width,
                self.anchors[:, 1] + 0.5,
                self.anchors[:, 0] + 0.5,
            )
            self.anchor_below = below.astype(np.float64)
        self.anchor_depth = (
            self.anchors[:, 0] + 0.5 if self.anchor_below is None else self.anchor_below
        )
        self.next_instance_id = (
            None if instance_map is None else int(instance_map.max()) + 1
        )


def _validated_seed_words(
    seed: int | Sequence[int] | np.ndarray | np.random.Generator,
) -> tuple[int, ...]:
    if isinstance(seed, np.random.Generator):
        return tuple(
            int(word) for word in seed.integers(0, 2**32, size=2, dtype=np.uint64)
        )
    if isinstance(seed, (bool, np.bool_)):
        raise ValueError(
            "seed must be an integer, a 2-element integer sequence, or a Generator."
        )
    if isinstance(seed, (int, np.integer)):
        iv = int(seed)
        if iv < 0:
            raise ValueError("seed must be non-negative.")
        return (iv,)
    arr = np.asarray(seed)
    if (
        arr.dtype == np.bool_
        or not np.issubdtype(arr.dtype, np.integer)
        or arr.shape != (2,)
    ):
        raise ValueError(
            "seed must be an integer array of shape [2], a non-negative int, or a Generator."
        )
    return tuple(int(v) & 0xFFFFFFFFFFFFFFFF for v in arr.tolist())


def _draw_rng(
    seed_words: tuple[int, ...], instance_index: int, salt: int
) -> np.random.Generator:
    entropy = [*seed_words, int(instance_index), int(salt)]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def composite_instances(
    image: Any,
    mask: Any,
    instances: Sequence[Instance],
    *,
    allowed: Any,
    placement: PlacementRule,
    blending: BlendingRule,
    seed: int | Sequence[int] | np.ndarray | np.random.Generator,
    horizon: Horizon | None = None,
    instance_map: Any = None,
    valid: Any = None,
) -> CompositeResult:
    """Paste ``instances`` into ``image`` (HWC uint8) and its class map ``mask``.

    ``allowed`` (HW bool) is where an anchor may fall; the caller chooses it,
    from labels or not. ``valid`` (HW bool) marks pixels that may be
    overwritten. ``instance_map`` (HW integer) receives new IDs from its maximum
    plus one. ``horizon`` is required for ``PlacementRule(scale="horizon")``.
    """
    scene = _validated_scene(image, mask, allowed, valid, instance_map, horizon)
    seed_words = _validated_seed_words(seed)
    if placement.scale == "horizon" and horizon is None:
        raise ValueError("Horizon scaling needs the target horizon.")

    records: list[PasteRecord] = []
    for index, instance in enumerate(instances):
        records.append(_paste(scene, index, instance, placement, blending, seed_words))
    records = [
        replace(record, visible_pixels=int(np.sum(scene.owner == index)))
        for index, record in enumerate(records)
    ]
    descriptor = CompositeDescriptor(placement=placement, blending=blending)
    image_out = np.rint(np.clip(scene.canvas, 0.0, 255.0)).astype(np.uint8)
    return CompositeResult(
        image=np.ascontiguousarray(image_out),
        mask=np.ascontiguousarray(scene.mask),
        instance_map=None
        if scene.instances is None
        else np.ascontiguousarray(scene.instances),
        pasted=np.ascontiguousarray(scene.pasted),
        null_pasted=np.ascontiguousarray(scene.null_pasted),
        records=tuple(records),
        identity=descriptor.identity,
    )


def _validated_scene(
    image: Any,
    mask: Any,
    allowed: Any,
    valid: Any,
    instance_map: Any,
    horizon: Horizon | None,
) -> _Scene:
    image_arr = np.asarray(image)
    if image_arr.dtype != np.uint8 or image_arr.ndim != 3 or image_arr.shape[-1] != 3:
        raise ValueError("image must be HWC uint8 RGB.")
    shape = image_arr.shape[:2]
    mask_arr = np.asarray(mask)
    if not np.issubdtype(mask_arr.dtype, np.integer) or mask_arr.shape != shape:
        raise ValueError("mask must be an integer HW class map matching the image.")
    allowed_arr = np.asarray(allowed)
    if allowed_arr.dtype != bool or allowed_arr.shape != shape:
        raise ValueError("allowed must be a bool HW map matching the image.")
    if valid is None:
        valid_arr = np.ones(shape, bool)
    else:
        valid_arr = np.asarray(valid)
        if valid_arr.dtype != bool or valid_arr.shape != shape:
            raise ValueError("valid must be a bool HW map matching the image.")
    inst_arr: np.ndarray | None = None
    if instance_map is not None:
        inst_arr = np.asarray(instance_map)
        if not np.issubdtype(inst_arr.dtype, np.integer) or inst_arr.shape != shape:
            raise ValueError(
                "instance_map must be an integer HW map matching the image."
            )
    if horizon is not None and not isinstance(horizon, Horizon):
        raise TypeError("horizon must be a justdata.vision.host.horizon.Horizon.")
    return _Scene(image_arr, mask_arr, allowed_arr, valid_arr, inst_arr, horizon)


def _instance_arrays(
    instance: Instance,
    mask_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.asarray(instance.image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(
            f"Instance '{instance.source_id}' image must be HWC uint8 RGB."
        )
    alpha = np.asarray(instance.alpha)
    if alpha.shape != rgb.shape[:2]:
        raise ValueError(f"Instance '{instance.source_id}' alpha must match its image.")
    alpha = alpha.astype(np.float32)
    if alpha.min() < 0.0 or alpha.max() > 1.0:
        raise ValueError(f"Instance '{instance.source_id}' alpha must be in [0, 1].")
    if not 0.0 <= instance.anchor_row_fraction <= 1.0:
        raise ValueError(
            f"Instance '{instance.source_id}' anchor_row_fraction must be in [0, 1]."
        )
    if instance.source_illuminant is not None:
        illuminant = np.asarray(instance.source_illuminant, np.float64)
        if illuminant.shape != (3,) or not np.all(
            np.isfinite(illuminant) & (illuminant > 0)
        ):
            raise ValueError(
                f"Instance '{instance.source_id}' source_illuminant must be three "
                "positive finite numbers."
            )
    if instance.class_id is not None:
        limits = np.iinfo(mask_dtype)
        if not limits.min <= instance.class_id <= limits.max:
            raise ValueError(
                f"Instance '{instance.source_id}' class_id does not fit the mask."
            )
    rgb_f32 = rgb.astype(np.float32)
    if not instance.has_context:
        rgb_f32 = _extend_object_colours(rgb_f32, alpha >= LABEL_ALPHA_THRESHOLD)
    return rgb_f32, alpha


def _extend_object_colours(rgb: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Replace pixels outside the object, ring by ring, with their object neighbours' mean."""
    rgb = rgb.copy()
    known = inside.copy()
    if not known.any():
        return rgb
    while not known.all():
        padded_known = np.pad(known, 1).astype(np.float32)
        padded_rgb = np.pad(rgb * known[..., None], [(1, 1), (1, 1), (0, 0)])
        count = np.zeros(known.shape, np.float32)
        total = np.zeros(rgb.shape, np.float32)
        for dy in range(3):
            for dx in range(3):
                window = (
                    slice(dy, dy + known.shape[0]),
                    slice(dx, dx + known.shape[1]),
                )
                count += padded_known[window]
                total += padded_rgb[window]
        frontier = ~known & (count > 0)
        rgb[frontier] = total[frontier] / count[frontier][:, None]
        known |= frontier
    return rgb


def _paste(
    scene: _Scene,
    index: int,
    instance: Instance,
    placement: PlacementRule,
    blending: BlendingRule,
    seed_words: tuple[int, ...],
) -> PasteRecord:
    rgb, alpha = _instance_arrays(instance, scene.mask.dtype)
    if (
        placement.scale == "horizon"
        and not (instance.source_horizon_offset_px or 0) > 0
    ):
        raise ValueError(
            f"Instance '{instance.source_id}' needs a positive source_horizon_offset_px "
            "for horizon scaling."
        )
    mode_draw = float(_draw_rng(seed_words, index, _BLENDING_DRAW).random())
    mode = blending.draw_mode(mode_draw)
    rejections: Counter[str] = Counter()
    attempts = 0
    for attempt in range(placement.max_attempts):
        attempts += 1
        draws = _draw_rng(seed_words, index, attempt).random(2)
        proposal = _propose(
            scene, instance, rgb, alpha, placement, blending, mode, draws
        )
        if isinstance(proposal, str):
            rejections[proposal] += 1
            if proposal in (_NO_ANCHOR, _SCALE_OUT_OF_RANGE):
                break
            continue
        resolved = _blend(scene, proposal, blending)
        instance_id = _write_labels(scene, index, instance, proposal)
        null = proposal.null_source
        return PasteRecord(
            source_id=instance.source_id,
            class_id=instance.class_id,
            status="placed",
            reason=None,
            attempts=attempts,
            rejections=tuple(sorted(rejections.items())),
            box=proposal.box,
            anchor=proposal.anchor,
            null_source_anchor=None if null is None else null.anchor,
            null_source_box=None if null is None else null.box,
            null_source_outside_allowed_share=(
                None if null is None else null.outside_allowed_share
            ),
            scale=proposal.scale,
            visible_pixels=0,
            instance_id=instance_id,
            blending=resolved,
        )
    return PasteRecord(
        source_id=instance.source_id,
        class_id=instance.class_id,
        status="rejected",
        reason=max(rejections, key=lambda reason: (rejections[reason], reason)),
        attempts=attempts,
        rejections=tuple(sorted(rejections.items())),
        box=None,
        anchor=None,
        null_source_anchor=None,
        null_source_box=None,
        null_source_outside_allowed_share=None,
        scale=None,
        visible_pixels=0,
        instance_id=None,
        blending=(),
    )


def _propose(
    scene: _Scene,
    instance: Instance,
    rgb: np.ndarray,
    alpha: np.ndarray,
    placement: PlacementRule,
    blending: BlendingRule,
    mode: str,
    draws: np.ndarray,
) -> str | _Placement:
    """A checked placement, or the reason this attempt failed."""
    if placement.scale == "keep_row":
        if not placement.min_scale <= 1.0 <= placement.max_scale:
            return _SCALE_OUT_OF_RANGE
        row = min(scene.height - 1, int(instance.anchor_row_fraction * scene.height))
        columns = np.flatnonzero(scene.allowed[row])
        if columns.size == 0:
            return _NO_ANCHOR
        anchor = (
            row,
            int(columns[min(int(draws[0] * columns.size), columns.size - 1)]),
        )
        scale = 1.0
    else:
        if scene.anchors.size == 0:
            return _NO_ANCHOR
        assert scene.anchor_below is not None and instance.source_horizon_offset_px
        offset_px = instance.source_horizon_offset_px
        below = scene.anchor_below
        fits = np.flatnonzero(
            (below > 0.0)
            & (below >= placement.min_scale * offset_px)
            & (below <= placement.max_scale * offset_px)
        )
        if fits.size == 0:
            return _SCALE_OUT_OF_RANGE
        chosen = fits[min(int(draws[0] * fits.size), fits.size - 1)]
        anchor = (int(scene.anchors[chosen][0]), int(scene.anchors[chosen][1]))
        scale = float(below[chosen]) / offset_px

    height = max(1, round(scale * alpha.shape[0]))
    width = max(1, round(scale * alpha.shape[1]))
    top, left = anchor[0] - height + 1, anchor[1] - width // 2
    box = (top, left, top + height, left + width)
    margin = placement.border_margin_px
    if (
        top < margin
        or left < margin
        or box[2] > scene.height - margin
        or box[3] > scene.width - margin
    ):
        return "outside_margin"

    scaled_rgb, scaled_alpha = _resized(rgb, alpha, (height, width))
    pad = _canvas_pad(blending, mode, scene.pixel_scale)
    canvas = (
        max(0, top - pad),
        max(0, left - pad),
        min(scene.height, box[2] + pad),
        min(scene.width, box[3] + pad),
    )
    offset = (top - canvas[0], left - canvas[1])
    canvas_shape = (canvas[2] - canvas[0], canvas[3] - canvas[1])
    binary = np.zeros(canvas_shape, np.float32)
    binary[offset[0] : offset[0] + height, offset[1] : offset[1] + width] = (
        scaled_alpha >= LABEL_ALPHA_THRESHOLD
    )
    if mode == "hard":
        final_alpha = binary
    else:
        sigma = blending.edge_sigma_px * scene.pixel_scale
        final_alpha = gaussian_blur_hwc(binary[..., None], sigma, sigma)[..., 0]
    window = (slice(canvas[0], canvas[2]), slice(canvas[1], canvas[3]))
    final_alpha = final_alpha * scene.valid[window]
    # A soft edge can reach half weight just outside the object, at concave
    # corners; those pixels show the crop's surroundings, not the object.
    footprint = (final_alpha >= LABEL_ALPHA_THRESHOLD) & (binary > 0)

    covered = int(footprint.sum())
    if covered == 0:
        return "too_small"
    outside = float(np.sum(footprint & ~scene.allowed[window])) / covered
    if outside > placement.max_outside_allowed_share:
        return "outside_allowed"
    if not placement.allow_overlap and np.any(footprint & scene.occupied[window]):
        return "overlap"
    if covered < placement.min_visible_pixels:
        return "too_small"

    null_source: _NullSource | None = None
    if instance.class_id is None:
        drawn = _null_source(
            scene, placement, anchor, box, canvas, final_alpha, float(draws[1])
        )
        if isinstance(drawn, str):
            return drawn
        null_source, canvas_rgb = drawn
    else:
        canvas_rgb = np.pad(
            scaled_rgb,
            [
                [offset[0], canvas_shape[0] - offset[0] - height],
                [offset[1], canvas_shape[1] - offset[1] - width],
                [0, 0],
            ],
            mode="edge",
        )
    return _Placement(
        anchor=anchor,
        scale=scale,
        box=box,
        canvas=canvas,
        alpha=final_alpha,
        footprint=footprint,
        rgb=canvas_rgb,
        source_illuminant=(
            None
            if instance.class_id is None or instance.source_illuminant is None
            else np.asarray(instance.source_illuminant, np.float64)
        ),
        mode=mode,
        null_source=null_source,
    )


def _resize_float32_channel(channel: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Antialiased bilinear resize of one 2D float32 plane via Pillow mode 'F'."""
    target_h, target_w = size
    pil_img = Image.fromarray(np.ascontiguousarray(channel, dtype=np.float32), mode="F")
    resized = pil_img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    return np.array(resized, dtype=np.float32, copy=True)


def _resized(
    rgb: np.ndarray,
    alpha: np.ndarray,
    size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    if size == alpha.shape:
        return rgb, alpha
    resized_rgb = np.stack(
        [_resize_float32_channel(rgb[..., c], size) for c in range(3)],
        axis=-1,
    )
    resized_alpha = np.clip(_resize_float32_channel(alpha, size), 0.0, 1.0)
    return resized_rgb, resized_alpha


def _canvas_pad(blending: BlendingRule, mode: str, pixel_scale: float) -> int:
    if mode == "hard":
        return 0
    return max(1, math.ceil(3.0 * blending.edge_sigma_px * pixel_scale))


def _null_source(
    scene: _Scene,
    placement: PlacementRule,
    anchor: tuple[int, int],
    box: tuple[int, int, int, int],
    canvas: tuple[int, int, int, int],
    final_alpha: np.ndarray,
    draw: float,
) -> str | tuple[_NullSource, np.ndarray]:
    """The source and original background of a null paste, or why none qualifies."""
    height, width = box[2] - box[0], box[3] - box[1]
    candidates = np.ones(len(scene.anchors), bool)
    if placement.null_source_max_shift is not None:
        depth = scene.depth(*anchor)
        band = placement.null_source_max_shift * height
        candidates = np.abs(scene.anchor_depth - depth) <= band
    shifts = scene.anchors - np.asarray(anchor)
    candidates &= (
        (canvas[0] + shifts[:, 0] >= 0)
        & (canvas[1] + shifts[:, 1] >= 0)
        & (canvas[2] + shifts[:, 0] <= scene.height)
        & (canvas[3] + shifts[:, 1] <= scene.width)
    )
    candidates &= (np.abs(shifts[:, 0]) >= height) | (np.abs(shifts[:, 1]) >= width)
    indices = np.flatnonzero(candidates)
    if indices.size == 0:
        return "no_null_source"
    chosen = indices[min(int(draw * indices.size), indices.size - 1)]
    shift_row, shift_column = (int(value) for value in shifts[chosen])
    window = (
        slice(canvas[0] + shift_row, canvas[2] + shift_row),
        slice(canvas[1] + shift_column, canvas[3] + shift_column),
    )
    if np.any((final_alpha > 0.0) & ~scene.valid[window]):
        return "null_source_outside_valid"
    outside = float(np.sum(final_alpha * ~scene.allowed[window]) / np.sum(final_alpha))
    if outside > placement.max_outside_allowed_share:
        return "null_source_outside_allowed"
    source = _NullSource(
        anchor=(anchor[0] + shift_row, anchor[1] + shift_column),
        box=(
            box[0] + shift_row,
            box[1] + shift_column,
            box[2] + shift_row,
            box[3] + shift_column,
        ),
        outside_allowed_share=outside,
    )
    return source, scene.original[window].copy()


def _blend(
    scene: _Scene,
    proposal: _Placement,
    blending: BlendingRule,
) -> tuple[tuple[str, Any], ...]:
    window = (
        slice(proposal.canvas[0], proposal.canvas[2]),
        slice(proposal.canvas[1], proposal.canvas[3]),
    )
    current = scene.canvas[window]
    rgb = proposal.rgb
    gains = None
    strength = blending.harmonization_strength
    if proposal.mode == "harmonized" and proposal.source_illuminant is not None:
        gains = np.power(scene.illuminant / proposal.source_illuminant, strength)
        linear = srgb_to_linear(rgb / np.float32(255.0)).astype(np.float64) * gains
        rgb = linear_to_srgb(np.clip(linear, 0.0, 1.0)) * np.float32(255.0)

    alpha = proposal.alpha[..., None]
    scene.canvas[window] = current * (1.0 - alpha) + np.clip(rgb, 0.0, 255.0) * alpha
    return (
        ("mode", proposal.mode),
        (
            "edge_sigma_px",
            None
            if proposal.mode == "hard"
            else blending.edge_sigma_px * scene.pixel_scale,
        ),
        ("harmonization_strength", strength if proposal.mode == "harmonized" else None),
        ("gains", None if gains is None else [float(g) for g in gains]),
    )


def _write_labels(
    scene: _Scene,
    index: int,
    instance: Instance,
    proposal: _Placement,
) -> int | None:
    window = (
        slice(proposal.canvas[0], proposal.canvas[2]),
        slice(proposal.canvas[1], proposal.canvas[3]),
    )
    footprint = proposal.footprint
    scene.occupied[window] |= footprint
    scene.owner[window][footprint] = index
    if instance.class_id is None:
        restore = footprint & scene.pasted[window]
        scene.mask[window][restore] = scene.original_mask[window][restore]
        if scene.instances is not None and scene.original_instances is not None:
            scene.instances[window][restore] = scene.original_instances[window][restore]
        scene.pasted[window] &= ~footprint
        scene.null_pasted[window] |= footprint
        return None
    scene.mask[window][footprint] = instance.class_id
    scene.pasted[window] |= footprint
    scene.null_pasted[window] &= ~footprint
    if scene.instances is None:
        return None
    assert scene.next_instance_id is not None
    instance_id = scene.next_instance_id
    scene.instances[window][footprint] = instance_id
    scene.next_instance_id += 1
    return instance_id


__all__ = [
    "BLENDING_MODES",
    "COMPOSITE_VERSION",
    "LABEL_ALPHA_THRESHOLD",
    "PLACEMENT_SCALES",
    "REFERENCE_WIDTH",
    "BlendingRule",
    "CompositeDescriptor",
    "CompositeResult",
    "Instance",
    "PasteRecord",
    "PlacementRule",
    "composite_instances",
]
