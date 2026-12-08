"""Numerical parity tests comparing v2.0 transforms against frozen v1.7.0 references.

Reference arrays in ``tests/fixtures/v1_7_reference.npz`` were captured deterministically
(fixed seed ``0``) from the v1.7.0 TensorFlow modules and pinned Pillow resizers over
structured synthetic inputs:

- ``64x64x3`` ``uint8`` RGB image (gradients, texture, and sharp geometric edges)
- ``64x48x3`` ``uint8`` rectangular RGB crop for aspect-preserving resize checks
- ``64x64`` ``uint8`` multi-class segmentation mask (classes ``0..3`` + ``ignore=255``)
- ``32x32x4`` ``float32`` dense score/logit tensor
- ``4x16x8`` ``float64`` multi-scale feature batch (including high-offset channels)

This suite intentionally contains zero ``tensorflow`` imports so v2.0 verifies numerical
parity continuously without TensorFlow installed.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xylax.core.stats import WelfordAccumulator, accumulate_batch_stats
from xylax.vision.device.geometry import upsample_logits_to_canvas
from xylax.vision.device.normalize import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NormalizeImage,
    PermuteNHWCToNCHW,
    ScaleUint8ToFloat32,
    normalize_mean_std,
    normalize_per_image,
    permute_nhwc_to_nchw,
    scale_uint8_to_float32,
)
from xylax.vision.host.corruptions import (
    apply_corruption,
    apply_corruption_at,
    get_corruption_descriptor,
)
from xylax.vision.host.crops import (
    EvalCropTransform,
    EvalViewTransform,
    center_crop_uint8,
    resize_rgb_uint8,
    resize_short_side_uint8,
)
from xylax.vision.host.geometry import (
    DenseGeometryConfig,
    center_dense_crop,
    replay_dense_geometry,
    restore_dense_predictions,
    restore_dense_scores,
    sample_dense_geometry,
)
from xylax.vision.host.semantic_targets import SemanticTargetConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "v1_7_reference.npz"
MAX_FIXTURE_BYTES = 2 * 1024 * 1024
# The frozen geometry records are version 2, which also carried this label contract
# as ``mask_fill_value`` and ``class_values``. Version 3 records keep the rest of that
# layout and leave the contract to the semantic family.
SEMANTIC = SemanticTargetConfig(class_values=(0, 1, 2, 3), ignore_value=255)
FROZEN_RECORD_VERSION = 2
RECORD_VERSION = 3

CAPTURED_CORRUPTIONS = (
    "blur",
    "digital",
    "gaussian_blur",
    "jpeg_compression",
    "contrast_reduction",
    "brightness_reduction",
    "overexposure",
    "white_balance_warm",
    "white_balance_cool",
    "haze",
)
CONTINUOUS_CORRUPTIONS = (
    "overexposure",
    "white_balance_warm",
    "white_balance_cool",
    "haze",
)


@pytest.fixture(scope="module")
def ref() -> dict[str, np.ndarray]:
    assert FIXTURE_PATH.is_file(), (
        f"Missing frozen v1.7.0 reference fixture: {FIXTURE_PATH}"
    )
    with np.load(FIXTURE_PATH, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _extract_record(ref: dict[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    needle = f"{prefix}__"
    record = {
        key[len(needle) :]: value
        for key, value in ref.items()
        if key.startswith(needle)
    }
    assert record, f"No geometry record entries found for prefix {prefix!r}"
    return record


def _psnr_uint8_scale(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0**2) / mse)


def _gradient_energy(image: np.ndarray) -> float:
    arr = image.astype(np.float64)
    dy = np.mean(np.abs(np.diff(arr, axis=0)))
    dx = np.mean(np.abs(np.diff(arr, axis=1)))
    return float(dy + dx)


def _spatial_transition_rate(image: np.ndarray) -> float:
    row_changes = np.mean(np.any(image[1:, :, :] != image[:-1, :, :], axis=-1))
    col_changes = np.mean(np.any(image[:, 1:, :] != image[:, :-1, :], axis=-1))
    return float(0.5 * (row_changes + col_changes))


def _rmse(image: np.ndarray, clean: np.ndarray) -> float:
    diff = image.astype(np.float64) - clean.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def _rms_contrast(image: np.ndarray) -> float:
    return float(np.std(image.astype(np.float64)))


def _mean_intensity(image: np.ndarray) -> float:
    return float(np.mean(image.astype(np.float64)))


def _red_over_blue(image: np.ndarray) -> float:
    arr = image.astype(np.float64)
    return float(np.mean(arr[..., 0]) / np.mean(arr[..., 2]))


# ---------------------------------------------------------------------------
# 1. Fixture contract & zero-TensorFlow guarantees
# ---------------------------------------------------------------------------


def test_reference_fixture_metadata_and_size_budget(ref: dict[str, np.ndarray]) -> None:
    size_bytes = FIXTURE_PATH.stat().st_size
    assert 0 < size_bytes < MAX_FIXTURE_BYTES, (
        f"{FIXTURE_PATH.name} must stay under 2 MiB; got {size_bytes:,} bytes."
    )
    assert int(ref["meta_seed"]) == 0
    assert str(ref["meta_source_version"].item()) == "1.7.0"
    assert ref["input_rgb_image"].shape == (64, 64, 3)
    assert ref["input_rgb_image"].dtype == np.uint8
    assert ref["input_class_mask"].shape == (64, 64)
    assert ref["input_class_mask"].dtype == np.uint8
    assert ref["input_dense_scores"].shape == (32, 32, 4)
    assert ref["input_dense_scores"].dtype == np.float32
    assert ref["input_welford_batch"].shape == (4, 16, 8)
    assert ref["input_welford_batch"].dtype == np.float64


def test_parity_suite_has_zero_tensorflow_imports() -> None:
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=os.fspath(Path(__file__)))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported_roots.add(node.module.split(".")[0])
    assert "tensorflow" not in imported_roots
    assert "tensorflow_datasets" not in imported_roots

    # Host vision modules tested here never load TensorFlow in a fresh process.
    probe = (
        "import sys\n"
        "import xylax.vision.host.crops\n"
        "import xylax.vision.host.geometry\n"
        "import xylax.vision.host.corruptions\n"
        "assert 'tensorflow' not in sys.modules, 'tensorflow leaked into host vision import'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=os.fspath(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Once TensorFlow is removed from the environment, confirm it is absent in-process.
    if importlib.util.find_spec("tensorflow") is None:
        assert "tensorflow" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Deterministic cast, scale, channel norm, per-image norm, and layout
# ---------------------------------------------------------------------------


def test_deterministic_scale_imagenet_norm_and_layout_parity(
    ref: dict[str, np.ndarray],
) -> None:
    rgb = ref["input_rgb_image"]
    rgb_j = jnp.asarray(rgb)

    scaled_eager = np.asarray(scale_uint8_to_float32(rgb_j))
    scaled_jit = np.asarray(jax.jit(ScaleUint8ToFloat32())({"image": rgb_j})["image"])
    np.testing.assert_allclose(
        scaled_eager, ref["v1_scale_float32"], atol=1e-6, rtol=0.0
    )
    np.testing.assert_allclose(scaled_jit, ref["v1_scale_float32"], atol=1e-6, rtol=0.0)

    norm_op = NormalizeImage(
        normalization_mode="mean_std",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )
    norm_eager = np.asarray(
        normalize_mean_std(jnp.asarray(scaled_eager), IMAGENET_MEAN, IMAGENET_STD)
    )
    norm_jit = np.asarray(jax.jit(norm_op)({"image": jnp.asarray(scaled_jit)})["image"])
    np.testing.assert_allclose(
        norm_eager, ref["v1_norm_imagenet_nhwc"], atol=1e-6, rtol=0.0
    )
    np.testing.assert_allclose(
        norm_jit, ref["v1_norm_imagenet_nhwc"], atol=1e-6, rtol=0.0
    )

    nchw_3d = np.asarray(permute_nhwc_to_nchw(jnp.asarray(norm_eager)))
    np.testing.assert_allclose(
        nchw_3d, ref["v1_norm_imagenet_nchw"], atol=1e-6, rtol=0.0
    )

    # Exact 0 diff on layout permutation itself when fed identical NHWC floats.
    nchw_direct = np.asarray(
        permute_nhwc_to_nchw(jnp.asarray(ref["v1_norm_imagenet_nhwc"]))
    )
    np.testing.assert_array_equal(nchw_direct, ref["v1_norm_imagenet_nchw"])

    batch_rgb = np.stack([rgb[:16, :16, :], rgb[:16, :16, :][:, ::-1, :]], axis=0)
    batch_scaled = scale_uint8_to_float32(jnp.asarray(batch_rgb))
    batch_norm = normalize_mean_std(batch_scaled, IMAGENET_MEAN, IMAGENET_STD)
    batch_nchw = np.asarray(
        jax.jit(PermuteNHWCToNCHW())({"image": batch_norm})["image"]
    )
    np.testing.assert_allclose(
        batch_nchw, ref["v1_norm_imagenet_batch_nchw"], atol=1e-6, rtol=0.0
    )


def test_per_image_standardization_parity(ref: dict[str, np.ndarray]) -> None:
    # 16x16 crop: direct float32 match against v1.7.0 TensorFlow within 1e-6.
    crop16 = ref["input_rgb_image"][:16, :16, :]
    scaled16 = scale_uint8_to_float32(jnp.asarray(crop16))
    pi16 = np.asarray(normalize_per_image(scaled16))
    np.testing.assert_allclose(pi16, ref["v1_norm_per_image_16"], atol=1e-6, rtol=0.0)

    # Full 64x64 image: JAX pairwise float32 reduction matches exact float64 within 1e-6;
    # v1.7.0 TF sequential float32 sum over 4096 pixels drifts by ~4.3e-6 relative to exact float64.
    rgb64 = ref["input_rgb_image"]
    scaled64 = scale_uint8_to_float32(jnp.asarray(rgb64))
    op = NormalizeImage(normalization_mode="per_image", mean=None, std=None)
    pi64_eager = np.asarray(normalize_per_image(scaled64))
    pi64_jit = np.asarray(jax.jit(op)({"image": scaled64})["image"])

    f64 = rgb64.astype(np.float64) / 255.0
    mean64 = np.mean(f64, axis=(0, 1), keepdims=True)
    std64 = np.sqrt(np.mean((f64 - mean64) ** 2, axis=(0, 1), keepdims=True))
    exact64 = ((f64 - mean64) / std64).astype(np.float32)

    np.testing.assert_allclose(pi64_eager, exact64, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(pi64_jit, exact64, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(
        pi64_eager, ref["v1_norm_per_image_64"], atol=5e-6, rtol=0.0
    )


# ---------------------------------------------------------------------------
# 3. Pinned Pillow center_crop / bilinear & bicubic resize (0 uint8 diff)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic"])
@pytest.mark.parametrize(
    ("input_key", "ref_suffix"),
    [
        ("input_rgb_image", "sq"),
        ("input_rgb_rect", "rect"),
    ],
)
def test_pinned_pillow_center_crop_exact_uint8_parity(
    ref: dict[str, np.ndarray],
    interpolation: str,
    input_key: str,
    ref_suffix: str,
) -> None:
    image = ref[input_key]
    expected = ref[f"ref_pillow_{interpolation}_center_crop_{ref_suffix}"]

    eval_crop = EvalCropTransform(
        image_size=48,
        val_resize_size=56,
        interpolation=interpolation,  # type: ignore[arg-type]
    )
    out_crop = eval_crop({"image": image})["image"]
    assert out_crop.dtype == np.uint8
    np.testing.assert_array_equal(out_crop, expected)

    eval_view = EvalViewTransform(
        image_size=48,
        mode="center_crop",
        resize_size=56,
        interpolation=interpolation,  # type: ignore[arg-type]
    )
    out_view = eval_view({"image": image})["image"]
    assert out_view.dtype == np.uint8
    np.testing.assert_array_equal(out_view, expected)

    resized, _scale = resize_short_side_uint8(
        image,
        56,
        interpolation=interpolation,  # type: ignore[arg-type]
    )
    out_helper = center_crop_uint8(resized, 48)
    np.testing.assert_array_equal(out_helper, expected)


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic"])
def test_pinned_pillow_direct_resize_exact_uint8_parity(
    ref: dict[str, np.ndarray],
    interpolation: str,
) -> None:
    image = ref["input_rgb_image"]
    expected = ref[f"ref_pillow_{interpolation}_direct_resize"]

    out_direct = resize_rgb_uint8(
        image,
        48,
        interpolation=interpolation,  # type: ignore[arg-type]
    )
    out_eval = EvalCropTransform(
        image_size=48,
        val_resize_size=None,
        interpolation=interpolation,  # type: ignore[arg-type]
    )({"image": image})["image"]

    np.testing.assert_array_equal(out_direct, expected)
    np.testing.assert_array_equal(out_eval, expected)


# ---------------------------------------------------------------------------
# 4. float64 geometry coordinates (sample_dense_geometry & center_dense_crop)
# ---------------------------------------------------------------------------


def test_float64_dense_geometry_coordinates_parity(ref: dict[str, np.ndarray]) -> None:
    cases = [
        (
            "v1_geo_eval_64",
            (64, 64),
            DenseGeometryConfig(
                eval_long_side=48,
                eval_upscale=False,
                patch_size=16,
                image_antialias=True,
            ),
        ),
        (
            "v1_geo_eval_rect",
            (53, 61),
            DenseGeometryConfig(
                eval_long_side=48,
                eval_upscale=False,
                patch_size=16,
                image_antialias=True,
            ),
        ),
        (
            "v1_geo_eval_tie",
            (3, 8),
            DenseGeometryConfig(
                eval_long_side=12,
                eval_upscale=True,
                patch_size=16,
                image_antialias=True,
            ),
        ),
        (
            "v1_geo_eval_hd",
            (721, 1920),
            DenseGeometryConfig(
                eval_long_side=1024,
                eval_upscale=False,
                patch_size=16,
                image_antialias=True,
            ),
        ),
    ]

    label_fields = {
        "mask_fill_value": SEMANTIC.ignore_value,
        "class_values": SEMANTIC.class_values,
    }
    v2_scales: list[np.ndarray] = []
    for prefix, orig_size, cfg in cases:
        v1_rec = _extract_record(ref, prefix)
        v2_rec = sample_dense_geometry(orig_size, cfg, is_training=False)
        for field, supplied in label_fields.items():
            np.testing.assert_array_equal(v1_rec.pop(field), supplied)
        assert int(v1_rec.pop("version")) == FROZEN_RECORD_VERSION
        assert int(v2_rec.pop("version")) == RECORD_VERSION
        assert set(v2_rec.keys()) == set(v1_rec.keys())
        for field, expected_val in v1_rec.items():
            np.testing.assert_array_equal(
                v2_rec[field], expected_val, err_msg=f"{prefix}.{field}"
            )
        v2_scales.append(
            v2_rec["resized_size"].astype(np.float64)
            / v2_rec["original_size"].astype(np.float64)
        )

    np.testing.assert_allclose(
        np.stack(v2_scales, axis=0),
        ref["v1_geo_eval_scales_f64"],
        atol=1e-12,
        rtol=0.0,
    )

    # center_dense_crop parity on the frozen v1 training record.
    train_rec = _extract_record(ref, "v1_geo_train_aa")
    scale_f64 = train_rec["resized_size"].astype(np.float64) / train_rec[
        "original_size"
    ].astype(np.float64)
    before_f64 = train_rec["pre_padding"][::2].astype(np.float64)

    centers = ref["v1_geo_center_inputs_f64"]
    offsets = ref["v1_geo_center_offsets_i32"]
    expected_points = ref["v1_geo_center_points_f64"]
    expected_boxes = ref["v1_geo_center_crop_boxes_i32"]

    for idx in range(centers.shape[0]):
        point_f64 = centers[idx] * scale_f64 + before_f64
        np.testing.assert_allclose(
            point_f64, expected_points[idx], atol=1e-12, rtol=0.0
        )
        centered = center_dense_crop(train_rec, centers[idx], offset=offsets[idx])
        np.testing.assert_array_equal(centered["crop_box"], expected_boxes[idx])


# ---------------------------------------------------------------------------
# 5. Welford compute_feature_stats float64 accumulation & float32 outputs
# ---------------------------------------------------------------------------


def test_welford_float64_and_float32_stats_parity(ref: dict[str, np.ndarray]) -> None:
    batch = ref["input_welford_batch"]

    # Single-batch accumulation
    acc_full = WelfordAccumulator(axes=("time",), feature_key="features", layout="btf")
    acc_full.update(batch)
    assert acc_full.count == int(ref["v1_welford_all_count"])
    assert acc_full._mean is not None and acc_full._m2 is not None

    mean_f64 = np.asarray(acc_full._mean, dtype=np.float64)
    std_f64 = np.sqrt(np.asarray(acc_full._m2, dtype=np.float64) / acc_full.count)
    np.testing.assert_allclose(
        mean_f64, ref["v1_welford_all_mean_f64"], atol=1e-12, rtol=0.0
    )
    np.testing.assert_allclose(
        std_f64, ref["v1_welford_all_std_f64"], atol=1e-12, rtol=0.0
    )

    fin_full = acc_full.finalize()
    np.testing.assert_allclose(
        fin_full["mean"], ref["v1_welford_all_mean_f32"], atol=1e-6, rtol=0.0
    )
    np.testing.assert_allclose(
        fin_full["std"], ref["v1_welford_all_std_f32"], atol=1e-6, rtol=0.0
    )
    assert fin_full["count"] == int(ref["v1_welford_all_count"])

    # Parallel Chan merge across split chunks matches within float64 1e-12.
    acc_left = WelfordAccumulator(axes=("time",), feature_key="features", layout="btf")
    acc_right = WelfordAccumulator(axes=("time",), feature_key="features", layout="btf")
    acc_left.update(batch[:2])
    acc_right.update(batch[2:])
    acc_left.merge(acc_right)
    assert acc_left._mean is not None and acc_left._m2 is not None
    np.testing.assert_allclose(
        np.asarray(acc_left._mean, dtype=np.float64),
        ref["v1_welford_all_mean_f64"],
        atol=1e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        np.sqrt(np.asarray(acc_left._m2, dtype=np.float64) / acc_left.count),
        ref["v1_welford_all_std_f64"],
        atol=1e-12,
        rtol=0.0,
    )

    # Grouped accumulation parity ("a", "b", "a", "b")
    grouped_inputs = [
        ("a", batch[0:1]),
        ("b", batch[1:2]),
        ("a", batch[2:3]),
        ("b", batch[3:4]),
    ]
    grouped_fin = accumulate_batch_stats(
        grouped_inputs,
        axes=("time",),
        feature_key="features",
        layout="btf",
    )
    for group_name, indices in (("a", (0, 2)), ("b", (1, 3))):
        acc_g = WelfordAccumulator(axes=("time",), feature_key="features", layout="btf")
        for idx in indices:
            acc_g.update(batch[idx : idx + 1])
        assert acc_g._mean is not None and acc_g._m2 is not None
        np.testing.assert_allclose(
            np.asarray(acc_g._mean, dtype=np.float64),
            ref[f"v1_welford_group_{group_name}_mean_f64"],
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            np.sqrt(np.asarray(acc_g._m2, dtype=np.float64) / acc_g.count),
            ref[f"v1_welford_group_{group_name}_std_f64"],
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            grouped_fin[group_name]["mean"],
            ref[f"v1_welford_group_{group_name}_mean_f32"],
            atol=1e-6,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            grouped_fin[group_name]["std"],
            ref[f"v1_welford_group_{group_name}_std_f32"],
            atol=1e-6,
            rtol=0.0,
        )
        assert grouped_fin[group_name]["count"] == int(
            ref[f"v1_welford_group_{group_name}_count"]
        )


# ---------------------------------------------------------------------------
# 6. replay_dense_geometry RGB & mask parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("record_prefix", "replay_tag"),
    [
        ("v1_geo_eval_64", "eval"),
        ("v1_geo_train_aa", "train_aa"),
        ("v1_geo_train_reflect_noaa", "train_noaa"),
    ],
)
def test_replay_dense_geometry_rgb_and_mask_parity(
    ref: dict[str, np.ndarray],
    record_prefix: str,
    replay_tag: str,
) -> None:
    record = _extract_record(ref, record_prefix)
    sample = {
        "image": ref["input_rgb_image"],
        "mask": ref["input_class_mask"],
    }
    out = replay_dense_geometry(
        sample, record, targets=(SEMANTIC.replace(emit_targets=False),)
    )

    # Exact categorical mask and validity masks.
    np.testing.assert_array_equal(
        out["semantic"]["mask"], ref[f"v1_replay_{replay_tag}_mask"]
    )
    np.testing.assert_array_equal(
        out["source_valid_mask"], ref[f"v1_replay_{replay_tag}_source_valid"]
    )
    np.testing.assert_array_equal(
        out["semantic"]["pixel_valid_mask"], ref[f"v1_replay_{replay_tag}_pixel_valid"]
    )

    # RGB parity: max pixel diff <= 1/255 (1.0 in [0, 255]) or PSNR >= 45 dB.
    v1_img = ref[f"v1_replay_{replay_tag}_image"]
    v2_img_f32 = out["image"].astype(np.float32)
    max_diff_01 = float(np.max(np.abs(v2_img_f32 - v1_img))) / 255.0
    psnr_db = _psnr_uint8_scale(v2_img_f32, v1_img)
    assert max_diff_01 <= (1.0 / 255.0) + 1e-6 or psnr_db >= 45.0, (
        f"{replay_tag}: max_diff={max_diff_01:.6f}, PSNR={psnr_db:.2f} dB"
    )
    assert psnr_db >= 45.0, (
        f"{replay_tag}: expected PSNR >= 45 dB, got {psnr_db:.2f} dB"
    )

    # For CONSTANT padding with fractional RGB fill, device scaling restores exact float fill.
    if int(record["image_pad_mode"]) == 0 and not np.all(out["source_valid_mask"]):
        pad_rgb = tuple(float(v) for v in record["image_pad_value"].tolist())
        scaled = np.asarray(
            scale_uint8_to_float32(
                jnp.asarray(out["image"]),
                image_pad_value=pad_rgb,
                source_valid_mask=jnp.asarray(out["source_valid_mask"]),
                image_pad_mode="CONSTANT",
            )
        )
        invalid = ~out["source_valid_mask"]
        expected_pad = (v1_img / np.float32(255.0))[invalid]
        np.testing.assert_allclose(scaled[invalid], expected_pad, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# 7. restore_dense_scores & upsample_logits_to_canvas parity (atol <= 1e-4)
# ---------------------------------------------------------------------------


def test_restore_dense_scores_and_upsample_logits_parity(
    ref: dict[str, np.ndarray],
) -> None:
    scores = ref["input_dense_scores"]
    rec_64 = _extract_record(ref, "v1_geo_eval_64")
    rec_rect = _extract_record(ref, "v1_geo_eval_rect")

    restored_64 = restore_dense_scores(scores, rec_64)
    np.testing.assert_allclose(
        restored_64, ref["v1_restore_scores_64"], atol=1e-4, rtol=0.0
    )
    preds_64 = restore_dense_predictions(scores, rec_64)
    np.testing.assert_array_equal(preds_64, ref["v1_restore_preds_64"])

    restored_rect = restore_dense_scores(scores, rec_rect)
    np.testing.assert_allclose(
        restored_rect, ref["v1_restore_scores_rect"], atol=1e-4, rtol=0.0
    )
    preds_rect = restore_dense_predictions(scores, rec_rect)
    np.testing.assert_array_equal(preds_rect, ref["v1_restore_preds_rect"])

    restored_from_input = restore_dense_scores(
        ref["v1_tf_eager_upsample_48x48"], rec_rect, from_model_input=True
    )
    np.testing.assert_allclose(
        restored_from_input,
        ref["v1_restore_scores_rect"],
        atol=1e-4,
        rtol=0.0,
    )

    # Pure-JAX static canvas upsampling vs v1 eager tf.image.resize(..., antialias=False).
    scores_j = jnp.asarray(scores)
    up_48x48 = np.asarray(
        upsample_logits_to_canvas(
            scores_j, (48, 48), method="bilinear", antialias=False
        )
    )
    up_48x64 = np.asarray(
        jax.jit(
            lambda x: upsample_logits_to_canvas(
                x, (48, 64), method="bilinear", antialias=False
            )
        )(scores_j)
    )
    np.testing.assert_allclose(
        up_48x48, ref["v1_tf_eager_upsample_48x48"], atol=1e-4, rtol=0.0
    )
    np.testing.assert_allclose(
        up_48x64, ref["v1_tf_eager_upsample_48x64"], atol=1e-4, rtol=0.0
    )


# ---------------------------------------------------------------------------
# 8. Vision corruptions v2.0.0 vs v1.7.0 (PSNR >= 35 dB & monotonicity)
# ---------------------------------------------------------------------------


_MONOTONICITY_METRICS: dict[str, tuple[Any, int]] = {
    "blur": (_gradient_energy, -1),
    "digital": (_spatial_transition_rate, -1),
    "gaussian_blur": (_gradient_energy, -1),
    "jpeg_compression": (None, +1),  # RMSE from clean image
    "contrast_reduction": (_rms_contrast, -1),
    "brightness_reduction": (_mean_intensity, -1),
    "overexposure": (_mean_intensity, +1),
    "white_balance_warm": (_red_over_blue, +1),
    "white_balance_cool": (_red_over_blue, -1),
    "haze": (_rms_contrast, -1),
}


@pytest.mark.parametrize("name", CAPTURED_CORRUPTIONS)
def test_vision_corruption_psnr_and_severity_monotonicity(
    ref: dict[str, np.ndarray],
    name: str,
) -> None:
    clean = ref["input_rgb_image"]
    v1_stack = ref[f"v1_corr_{name}"]
    assert v1_stack.shape == (5, 64, 64, 3)
    assert v1_stack.dtype == np.uint8

    descriptor = get_corruption_descriptor(name, "2.0.0")
    assert descriptor.version == "2.0.0"

    seed = np.array([0, 0], dtype=np.int32)
    metric_fn, direction = _MONOTONICITY_METRICS[name]
    curve_values: list[float] = []

    for sev in range(1, 6):
        v2_out = apply_corruption(
            clean,
            name=name,
            version="2.0.0",
            severity=sev,
            seed=seed,
        )
        assert v2_out.shape == clean.shape
        assert v2_out.dtype == np.uint8

        psnr_db = _psnr_uint8_scale(v2_out, v1_stack[sev - 1])
        assert psnr_db >= 35.0, (
            f"{name} severity {sev}: expected PSNR >= 35.0 dB vs v1.7.0, got {psnr_db:.2f} dB"
        )

        value = _rmse(v2_out, clean) if metric_fn is None else metric_fn(v2_out)
        curve_values.append(value)

    steps = np.diff(curve_values) * direction
    assert np.all(steps > 0.0), (
        f"{name} severity curve is not strictly monotonic (direction={direction}): {curve_values}"
    )

    if name in CONTINUOUS_CORRUPTIONS:
        identity = apply_corruption_at(
            clean, name=name, version="2.0.0", strength=0.0, seed=seed
        ).image
        np.testing.assert_array_equal(identity, clean)
        for sev in (1, 3, 5):
            at_sev = apply_corruption_at(
                clean, name=name, version="2.0.0", strength=float(sev), seed=seed
            ).image
            direct = apply_corruption(
                clean, name=name, version="2.0.0", severity=sev, seed=seed
            )
            np.testing.assert_array_equal(at_sev, direct)
