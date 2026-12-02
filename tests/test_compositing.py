"""Tests for host colorspace, horizon, compositing, Poisson cloning, and heatmaps."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json

import cv2
import numpy as np
import pytest

from justdata.vision.host.colorspace import (
    estimate_illuminant,
    lab_to_rgb,
    linear_to_srgb,
    rgb_to_lab,
    srgb_to_linear,
)
from justdata.vision.host.compositing import (
    BLENDING_MODES,
    BlendingRule,
    CompositeDescriptor,
    Instance,
    PlacementRule,
    composite_instances,
)
from justdata.vision.host.heatmaps import (
    bboxes_to_gaussian_heatmaps,
    bboxes_to_heatmaps,
)
from justdata.vision.host.horizon import (
    Horizon,
    horizon_coordinates,
    horizon_pixel_coordinates,
)
from justdata.vision.host.poisson import seamless_clone, solve_poisson_dirichlet

HEIGHT, WIDTH = 96, 128
HORIZON_ROW = 40
SKY, WATER, BOAT = 1, 0, 3
SEED = np.array([5, 8], dtype=np.int32)


def _scene():
    rng = np.random.default_rng(0)
    coarse = rng.uniform(0, 255, size=(HEIGHT // 8, WIDTH // 8, 3)).astype(np.float32)
    image = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    image[:HORIZON_ROW] = np.clip(image[:HORIZON_ROW] * 0.3 + 160, 0, 255)
    mask = np.full([HEIGHT, WIDTH], WATER, np.uint8)
    mask[:HORIZON_ROW] = SKY
    allowed = mask == WATER
    return np.round(image).astype(np.uint8), mask, allowed


def _boat(class_id=BOAT, size=(12, 16), source_id="boat", **kwargs):
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(*size, 3), dtype=np.uint8)
    rows, columns = np.mgrid[: size[0], : size[1]]
    alpha = (
        ((rows - size[0] / 2 + 0.5) / (size[0] / 2)) ** 2
        + ((columns - size[1] / 2 + 0.5) / (size[1] / 2)) ** 2
    ) <= 1.0
    fields = dict(
        image=image,
        alpha=alpha,
        class_id=class_id,
        source_id=source_id,
        anchor_row_fraction=0.75,
    )
    return Instance(**(fields | kwargs))


def _composite(instances, *, placement=None, blending=None, seed=SEED, **kwargs):
    image, mask, allowed = _scene()
    arguments = dict(
        allowed=allowed,
        placement=placement or PlacementRule(min_visible_pixels=16),
        blending=blending or BlendingRule(),
        seed=seed,
    )
    return composite_instances(image, mask, instances, **(arguments | kwargs))


def test_hard_paste_copies_pixels_and_labels_only_its_footprint():
    image, mask, _allowed = _scene()
    boat = _boat()
    result = _composite([boat])
    (record,) = result.records
    assert record.status == "placed" and record.scale == 1.0
    assert record.box is not None
    top, left, bottom, right = record.box
    assert bottom - 1 == int(0.75 * HEIGHT)

    pasted = result.pasted
    labels = result.mask
    assert np.array_equal(pasted[top:bottom, left:right], boat.alpha)
    assert not pasted[:top].any() and not pasted[bottom:].any()
    assert np.all(labels[pasted] == BOAT)
    np.testing.assert_array_equal(labels[~pasted], mask[~pasted])
    output = result.image[top:bottom, left:right]
    np.testing.assert_array_equal(output[boat.alpha], boat.image[boat.alpha])
    np.testing.assert_array_equal(result.image[~pasted], image[~pasted])
    assert record.visible_pixels == int(boat.alpha.sum())


def test_every_request_is_placed_or_rejected_with_counted_reasons():
    sky_anchor = _boat(source_id="sky", anchor_row_fraction=0.1)
    too_wide = _boat(source_id="wide", size=(12, 200))
    instances = [_boat(source_id="a"), sky_anchor, too_wide, _boat(source_id="b")]
    placement = PlacementRule(min_visible_pixels=16, max_attempts=20)
    result = _composite(instances, placement=placement)
    records = {record.source_id: record for record in result.records}
    assert len(result.records) == len(instances)
    assert records["a"].status == records["b"].status == "placed"
    assert records["sky"].status == "rejected"
    assert records["sky"].reason == "no_allowed_anchor"
    assert records["wide"].reason == "outside_margin"
    assert records["wide"].attempts == 20
    assert dict(records["wide"].rejections) == {"outside_margin": 20}
    assert json.loads(json.dumps(records["wide"].to_dict()))["status"] == "rejected"


def test_pasted_instances_never_overlap_and_respect_constraints():
    placement = PlacementRule(
        scale="horizon",
        max_outside_allowed_share=0.0,
        min_visible_pixels=16,
        border_margin_px=4,
        max_attempts=200,
    )
    instances = [
        _boat(source_id=f"boat{i}", source_horizon_offset_px=30.0) for i in range(12)
    ]
    result = _composite(
        instances,
        placement=placement,
        horizon=Horizon(HORIZON_ROW, HORIZON_ROW),
        instance_map=np.zeros([HEIGHT, WIDTH], np.int32),
    )
    placed = [record for record in result.records if record.status == "placed"]
    assert len(placed) >= 3
    assert sum(record.visible_pixels for record in placed) == result.pasted.sum()
    _image, _mask, allowed = _scene()
    assert not np.any(result.pasted & ~allowed)
    ids = result.instance_map
    assert ids is not None
    assert sorted(
        record.instance_id for record in placed if record.instance_id is not None
    ) == list(range(1, len(placed) + 1))
    for record in placed:
        assert record.box is not None and record.anchor is not None
        top, left, bottom, right = record.box
        assert top >= 4 and left >= 4 and bottom <= HEIGHT - 4 and right <= WIDTH - 4
        assert np.sum(ids == record.instance_id) == record.visible_pixels
        below = record.anchor[0] + 0.5 - HORIZON_ROW
        assert record.scale == pytest.approx(below / 30.0, rel=1e-5)


def test_null_paste_moves_background_and_writes_no_label():
    image, mask, _allowed = _scene()
    result = _composite([_boat(class_id=None, source_id="null")])
    (record,) = result.records
    assert record.status == "placed" and record.null_source_anchor is not None
    assert record.box is not None and record.anchor is not None
    assert record.null_source_box is not None
    np.testing.assert_array_equal(result.mask, mask)
    assert not result.pasted.any()
    null = result.null_pasted
    assert null.sum() == record.visible_pixels > 0
    shift = np.subtract(record.null_source_anchor, record.anchor)
    np.testing.assert_array_equal(
        record.null_source_box, np.add(record.box, [*shift, *shift])
    )
    assert record.null_source_outside_allowed_share == 0.0
    rows, columns = np.nonzero(null)
    np.testing.assert_array_equal(
        result.image[rows, columns], image[rows + shift[0], columns + shift[1]]
    )
    saved = json.loads(json.dumps(record.to_dict()))
    assert saved["null_source_box"] == list(record.null_source_box)


def _depth(horizon: Horizon, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    below, _along = horizon_coordinates(
        (horizon.left_row, horizon.right_row),
        WIDTH,
        columns + 0.5,
        rows + 0.5,
    )
    return below


@pytest.mark.parametrize("horizon", [Horizon(40.0, 40.0), Horizon(20.0, 60.0)])
def test_null_sources_lie_within_the_depth_band(horizon: Horizon):
    rows, columns = np.mgrid[:HEIGHT, :WIDTH]
    image = np.stack([rows, columns, np.zeros_like(rows)], axis=-1).astype(np.uint8)
    mask = np.zeros([HEIGHT, WIDTH], np.uint8)
    allowed = _depth(horizon, rows, columns) > 0

    def shifts_in_paste_heights(max_shift):
        shifts = []
        for seed in range(12):
            result = composite_instances(
                image,
                mask,
                [_boat(class_id=None, source_id="null")],
                allowed=allowed,
                placement=PlacementRule(
                    min_visible_pixels=16, null_source_max_shift=max_shift
                ),
                blending=BlendingRule(),
                seed=np.array([seed, 1], dtype=np.int32),
                horizon=horizon,
            )
            (record,) = result.records
            assert record.status == "placed" and record.box is not None
            target_rows, target_columns = np.nonzero(result.null_pasted)
            source = result.image[target_rows, target_columns].astype(int)
            depth_shift = _depth(horizon, source[:, 0], source[:, 1]) - _depth(
                horizon, target_rows, target_columns
            )
            height = record.box[2] - record.box[0]
            shifts.append(
                (
                    np.abs(depth_shift).max() / height,
                    np.abs(source[:, 0] - target_rows).max() / height,
                )
            )
        return np.array(shifts)

    banded = shifts_in_paste_heights(0.5)
    assert banded[:, 0].max() <= 0.5 + 1e-4
    assert shifts_in_paste_heights(None)[:, 0].max() > 0.5
    if horizon.left_row != horizon.right_row:
        assert banded[:, 1].max() > 0.5


def _single(mode: str, **kwargs) -> BlendingRule:
    return BlendingRule(mix=((mode, 1.0),), **kwargs)


@pytest.mark.parametrize(
    ("blocked", "share", "mode"),
    [
        ("allowed", 0.0, "hard"),
        ("allowed", 0.3, "hard"),
        ("allowed", 0.0, "soft_edge"),
        ("valid", 1.0, "hard"),
        ("valid", 1.0, "soft_edge"),
    ],
)
def test_null_sources_obey_the_allowed_share_and_never_copy_invalid_pixels(
    blocked: str, share: float, mode: str
):
    image, mask, allowed = _scene()
    posts = np.zeros([HEIGHT, WIDTH], bool)
    for column in (30, 70, 100):
        posts[HORIZON_ROW:, column : column + 4] = True
    valid = np.ones([HEIGHT, WIDTH], bool)
    if blocked == "allowed":
        allowed = allowed & ~posts
    else:
        valid = ~posts
    copied_shares = []
    rejections: Counter[str] = Counter()
    for seed in range(20):
        result = composite_instances(
            image,
            mask,
            [_boat(class_id=None, source_id="null")],
            allowed=allowed,
            valid=valid,
            placement=PlacementRule(
                min_visible_pixels=16, max_outside_allowed_share=share
            ),
            blending=_single(mode, edge_sigma_px=16.0),
            seed=np.array([seed, 2], dtype=np.int32),
            horizon=Horizon(HORIZON_ROW, HORIZON_ROW),
        )
        (record,) = result.records
        rejections.update(dict(record.rejections))
        if record.status != "placed":
            continue
        assert record.null_source_box is not None and record.box is not None
        np.testing.assert_array_equal(result.mask, mask)
        shift = np.subtract(record.null_source_box[:2], record.box[:2])
        rows, columns = np.nonzero(np.any(result.image != image, axis=-1))
        drawn_from = (rows + shift[0], columns + shift[1])
        assert valid[drawn_from].all()
        if share == 0.0:
            assert allowed[drawn_from].all()
        if mode == "hard":
            rows, columns = np.nonzero(result.null_pasted)
            copied = ~allowed[rows + shift[0], columns + shift[1]]
            share_copied = float(np.mean(copied))
            assert share_copied == pytest.approx(
                record.null_source_outside_allowed_share
            )
            copied_shares.append(share_copied)
    if mode == "hard":
        assert copied_shares and max(copied_shares) <= share
    if blocked == "allowed" and share > 0:
        assert max(copied_shares) > 0
    else:
        assert rejections[f"null_source_outside_{blocked}"] > 0


def test_null_paste_over_an_earlier_paste_restores_its_labels():
    _image, mask, _allowed = _scene()
    placement = PlacementRule(min_visible_pixels=16, allow_overlap=True)
    boat = _boat()
    result = _composite(
        [boat, _boat(class_id=None, source_id="null", size=(12, 30))],
        placement=placement,
    )
    labels = result.mask
    pasted = result.pasted
    null = result.null_pasted
    assert not np.any(pasted & null)
    np.testing.assert_array_equal(labels[~pasted], mask[~pasted])
    assert result.records[0].visible_pixels == pasted.sum()


def test_invalid_pixels_are_never_written():
    image, mask, _allowed = _scene()
    valid = np.ones([HEIGHT, WIDTH], bool)
    valid[:, WIDTH // 2 :] = False
    for mode in BLENDING_MODES:
        result = _composite(
            [_boat(source_id=str(i)) for i in range(4)],
            valid=valid,
            blending=_single(mode, edge_sigma_px=16.0),
        )
        np.testing.assert_array_equal(result.image[~valid], image[~valid])
        np.testing.assert_array_equal(result.mask[~valid], mask[~valid])


def test_compositing_is_deterministic_for_a_seed():
    instances = [_boat(source_id=str(i)) for i in range(3)]
    instances.append(_boat(class_id=None, source_id="null", size=(8, 10)))
    first = _composite(instances)
    second = _composite(instances)
    other = _composite(instances, seed=SEED + 1)
    np.testing.assert_array_equal(first.image, second.image)
    np.testing.assert_array_equal(first.mask, second.mask)
    assert [r.to_dict() for r in first.records] == [r.to_dict() for r in second.records]
    assert [r.anchor for r in first.records] != [r.anchor for r in other.records]

    # Generator and integer seeds are also deterministic.
    gen_a = _composite(instances, seed=np.random.default_rng(42))
    gen_b = _composite(instances, seed=np.random.default_rng(42))
    np.testing.assert_array_equal(gen_a.image, gen_b.image)
    int_a = _composite(instances, seed=42)
    int_b = _composite(instances, seed=42)
    np.testing.assert_array_equal(int_a.image, int_b.image)


def _flat_scene(value=0):
    image = np.full([HEIGHT, WIDTH, 3], value, np.uint8)
    return image, np.zeros([HEIGHT, WIDTH], np.uint8), np.ones([HEIGHT, WIDTH], bool)


def _mast_boat(object_rgb, context_rgb, **kwargs):
    """A hull with a one-pixel mast: the mast is thinner than any soft edge."""
    alpha = np.zeros([20, 24], bool)
    alpha[10:, 4:20] = True
    alpha[:10, 11] = True
    crop = np.where(alpha[..., None], object_rgb, context_rgb).astype(np.uint8)
    return Instance(crop, alpha, BOAT, "mast_boat", 0.75, **kwargs)


@pytest.mark.parametrize("mode", BLENDING_MODES)
def test_labels_mark_exactly_the_pixels_rendered_at_least_half_object(mode: str):
    image, mask, allowed = _flat_scene(0)
    result = composite_instances(
        image,
        mask,
        [_mast_boat((255, 255, 255), (0, 0, 0), has_context=True)],
        allowed=allowed,
        placement=PlacementRule(min_visible_pixels=16),
        blending=_single(mode, edge_sigma_px=16.0),
        seed=SEED,
    )
    weight_at_least_half = result.image[..., 0] >= 128
    np.testing.assert_array_equal(result.pasted, weight_at_least_half)
    assert result.records[0].visible_pixels == weight_at_least_half.sum() > 100


@pytest.mark.parametrize(("has_context", "bleeds"), [(False, False), (True, True)])
def test_soft_edges_stay_near_the_object_and_use_context_only_when_declared(
    has_context: bool, bleeds: bool
):
    image, mask, allowed = _flat_scene(0)
    result = composite_instances(
        image,
        mask,
        [_mast_boat((128, 128, 128), (255, 0, 255), has_context=has_context)],
        allowed=allowed,
        placement=PlacementRule(min_visible_pixels=16),
        blending=_single("soft_edge", edge_sigma_px=16.0),
        seed=SEED,
    )
    output = result.image.astype(int)
    assert result.records[0].box is not None
    top, left, bottom, right = result.records[0].box
    reach = 6  # three edge sigmas: 16 px at width 1024 is 2 px here
    near = np.zeros([HEIGHT, WIDTH], bool)
    near[top - reach : bottom + reach, left - reach : right + reach] = True
    assert not np.any(output[~near])
    magenta = output[..., 0] - output[..., 1]
    assert (magenta.max() > 2) == bleeds


def _linear(srgb_uint8: np.ndarray) -> np.ndarray:
    return srgb_to_linear(np.asarray(srgb_uint8, np.float32) / 255.0)


def _textured_mast_boat(context_rgb, **kwargs):
    boat = _mast_boat((0, 0, 0), context_rgb, **kwargs)
    texture = np.random.default_rng(3).integers(120, 200, size=boat.image.shape)
    image = np.where(boat.alpha[..., None], texture, boat.image).astype(np.uint8)
    return replace(boat, image=image)


def _paste_on(image, boat, mode="harmonized", strength=1.0):
    mask = np.zeros([HEIGHT, WIDTH], np.uint8)
    return composite_instances(
        image,
        mask,
        [boat],
        allowed=np.ones([HEIGHT, WIDTH], bool),
        placement=PlacementRule(min_visible_pixels=16),
        blending=_single(mode, harmonization_strength=strength),
        seed=SEED,
    )


def _pasted_object(result, boat):
    top, left, bottom, right = result.records[0].box
    return result.image[top:bottom, left:right][boat.alpha]


@pytest.mark.parametrize("strength", [1.0, 0.5])
def test_harmonized_applies_the_ratio_of_frame_illuminants(strength: float):
    image, _mask, _allowed = _scene()
    destination = estimate_illuminant(image / 255.0)
    warmer_and_brighter = destination * np.array([2.5, 2.0, 1.5], np.float32)
    boat = _textured_mast_boat(
        (0, 0, 0), source_illuminant=tuple(warmer_and_brighter.tolist())
    )
    result = _paste_on(image, boat, strength=strength)
    gains = (destination / warmer_and_brighter) ** strength
    expected = linear_to_srgb(_linear(boat.image[boat.alpha]) * gains) * 255.0
    np.testing.assert_allclose(_pasted_object(result, boat), expected, atol=1.0)
    recorded = dict(result.records[0].blending)["gains"]
    np.testing.assert_allclose(recorded, gains, rtol=1e-5)


def test_harmonized_ignores_the_surroundings_of_the_object():
    image, _mask, _allowed = _scene()
    light = tuple(estimate_illuminant(image / 255.0).tolist())
    boat = _textured_mast_boat(
        (100, 100, 100), has_context=True, source_illuminant=light
    )
    rows, columns = np.nonzero(boat.alpha)
    interior = (rows >= 12) & (columns >= 6) & (columns < 18)
    harmonized = _pasted_object(_paste_on(image, boat), boat)
    np.testing.assert_allclose(
        harmonized[interior], boat.image[boat.alpha][interior], atol=1.0
    )

    without_light = replace(boat, source_illuminant=None)
    plain = _paste_on(image, without_light)
    soft = _paste_on(image, without_light, mode="soft_edge")
    np.testing.assert_array_equal(plain.image, soft.image)
    assert dict(plain.records[0].blending)["gains"] is None


def test_colorspace_lab_roundtrip_and_estimate_illuminant_scale_invariance():
    rng = np.random.default_rng(5)
    rgb = rng.uniform(0.0, 1.0, size=(16, 20, 3)).astype(np.float32)
    np.testing.assert_allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=1e-5)

    coarse = rng.uniform(0.0, 0.75, size=(12, 16, 3)).astype(np.float32)
    scene = cv2.resize(coarse, (128, 96), interpolation=cv2.INTER_LINEAR)
    plain = estimate_illuminant(linear_to_srgb(scene))
    gains = np.array([1.2, 0.9, 0.6], np.float32)
    lit = estimate_illuminant(linear_to_srgb(scene * gains))
    np.testing.assert_allclose(lit / plain, gains, rtol=1e-4)
    larger = cv2.resize(coarse, (256, 192), interpolation=cv2.INTER_LINEAR)
    np.testing.assert_allclose(
        estimate_illuminant(linear_to_srgb(larger)), plain, rtol=0.1
    )
    with pytest.raises(ValueError, match="edges"):
        estimate_illuminant(np.full([16, 16, 3], 0.5, np.float32))


@pytest.mark.parametrize(
    "illuminant", [(1.0, 1.0), (1.0, 0.0, 1.0), (1.0, float("nan"), 1.0)]
)
def test_instance_rejects_invalid_source_illuminants(illuminant):
    with pytest.raises(ValueError, match="source_illuminant"):
        _composite([_boat(source_illuminant=illuminant)])


def test_each_paste_draws_its_mode_from_the_mix():
    rule = BlendingRule(mix=(("hard", 1.0), ("soft_edge", 1.0), ("harmonized", 2.0)))
    assert [rule.draw_mode(d) for d in (0.0, 0.24, 0.26, 0.49, 0.51, 0.99)] == [
        "hard",
        "hard",
        "soft_edge",
        "soft_edge",
        "harmonized",
        "harmonized",
    ]
    instances = [_boat(source_id=str(i), size=(4, 6)) for i in range(24)]
    placement = PlacementRule(min_visible_pixels=4, allow_overlap=True)
    first = _composite(instances, placement=placement, blending=rule)
    again = _composite(instances, placement=placement, blending=rule)
    modes = [dict(record.blending)["mode"] for record in first.records]
    assert set(modes) == set(BLENDING_MODES)
    assert modes == [dict(record.blending)["mode"] for record in again.records]


def test_horizon_scaling_places_crops_only_where_their_scale_fits():
    horizon = Horizon(HORIZON_ROW, HORIZON_ROW)
    placement = PlacementRule(
        scale="horizon", min_scale=0.8, max_scale=1.2, min_visible_pixels=4
    )
    fits = [
        _boat(source_id=f"fits{i}", source_horizon_offset_px=30.0) for i in range(4)
    ]
    too_far = _boat(source_id="too_far", source_horizon_offset_px=100.0)
    result = _composite(fits + [too_far], placement=placement, horizon=horizon)
    placed = [record for record in result.records if record.status == "placed"]
    assert len(placed) == 4
    assert all(
        record.scale is not None and 0.8 <= record.scale <= 1.2 for record in placed
    )
    rejected = result.records[-1]
    assert (rejected.reason, rejected.attempts) == ("scale_out_of_range", 1)

    keep_row = _composite(
        [_boat()], placement=PlacementRule(min_scale=1.5, max_scale=2.0)
    )
    assert keep_row.records[0].reason == "scale_out_of_range"

    below_grid, along_grid = horizon_pixel_coordinates(
        (HORIZON_ROW, HORIZON_ROW), 8, 10
    )
    assert below_grid.shape == (8, 10) and along_grid.shape == (8, 10)
    assert below_grid.dtype == np.float32


def test_composite_identity_follows_the_rules():
    first = CompositeDescriptor(PlacementRule(), BlendingRule())
    second = CompositeDescriptor(PlacementRule(), _single("soft_edge"))
    any_depth = CompositeDescriptor(
        PlacementRule(null_source_max_shift=None), BlendingRule()
    )
    assert first.identity == (
        "composite@2.1.0:sha256:"
        "fc0eea83e6440ff2f67acb27960826e811fdc617ca1527bc1cb2864f730e05ef"
    )
    assert first.identity != second.identity
    assert first.identity != any_depth.identity
    assert (
        _composite([_boat()]).identity
        == CompositeDescriptor(
            PlacementRule(min_visible_pixels=16), BlendingRule()
        ).identity
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mix": ()},
        {"mix": (("poisson", 1.0),)},
        {"mix": (("hard", 1.0), ("hard", 2.0))},
        {"mix": (("hard", 0.0),)},
        {"edge_sigma_px": 0.0},
        {"harmonization_strength": 1.5},
    ],
)
def test_blending_rule_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError, match="BlendingRule|edge_sigma|harmonization"):
        BlendingRule(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_scale": 2.0, "max_scale": 1.0},
        {"max_scale": float("inf")},
        {"max_scale": 0.0},
        {"null_source_max_shift": -0.5},
        {"null_source_max_shift": float("nan")},
    ],
)
def test_placement_rule_rejects_invalid_ranges(kwargs):
    with pytest.raises(ValueError, match="min_scale|null_source_max_shift"):
        PlacementRule(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"placement": PlacementRule(scale="horizon")}, "horizon"),
        ({"seed": np.array([1.0, 2.0], dtype=np.float32)}, "seed"),
        ({"seed": np.array([1, 2, 3], dtype=np.int32)}, "seed"),
        ({"valid": np.ones([HEIGHT, WIDTH - 1], bool)}, "valid"),
    ],
)
def test_composite_rejects_invalid_calls(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _composite([_boat(source_horizon_offset_px=10.0)], **kwargs)


def test_poisson_solver_recovers_a_known_solution():
    rng = np.random.default_rng(2)
    expected = rng.uniform(0, 1, size=(2, 13, 17))
    laplacian = np.zeros_like(expected)
    laplacian[:, 1:-1, 1:-1] = (
        expected[:, :-2, 1:-1]
        + expected[:, 2:, 1:-1]
        + expected[:, 1:-1, :-2]
        + expected[:, 1:-1, 2:]
        - 4 * expected[:, 1:-1, 1:-1]
    )
    solution = solve_poisson_dirichlet(expected, laplacian)
    np.testing.assert_allclose(solution, expected, atol=1e-12)


def test_seamless_clone_of_the_destination_keeps_it():
    image, _mask, _allowed = _scene()
    patch_mask = np.zeros([30, 40], bool)
    patch_mask[3:-3, 3:-3] = True
    patch = image[20:50, 30:70]
    cloned = seamless_clone(image, patch, patch_mask, (20, 30))
    assert np.abs(cloned.astype(int) - image.astype(int)).max() <= 1
    with pytest.raises(ValueError, match="inside"):
        seamless_clone(image, patch, patch_mask, (HEIGHT - 10, 30))


def test_bboxes_to_heatmaps_and_gaussian_heatmaps():
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    bboxes = np.array([[0.2, 0.25, 0.6, 0.75], [0.2, 0.25, 0.6, 0.75]], np.float32)
    labels = np.array([1, 1], np.int32)
    binary = bboxes_to_heatmaps(image, bboxes, labels, num_classes=3)
    assert binary.shape == (10, 20, 3) and binary.dtype == np.float32
    assert binary.max() == 1.0
    assert np.all(binary[2:6, 5:15, 1] == 1.0)
    assert not np.any(binary[:, :, 0]) and not np.any(binary[:, :, 2])

    gauss = bboxes_to_gaussian_heatmaps(image, bboxes[:1], labels[:1], num_classes=3)
    assert gauss.shape == (10, 20, 3) and gauss.dtype == np.float32
    assert gauss[4, 10, 1] == pytest.approx(1.0, abs=1e-5)
    assert gauss[0, 0, 1] == 0.0
    assert not np.any(gauss[:, :, 0])
