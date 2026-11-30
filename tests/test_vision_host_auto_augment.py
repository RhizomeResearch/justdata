"""Tests for host CPU Pillow/OpenCV RA/TA, decode guards, crops, eval views, and filters."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
import pickle
import struct
import sys
from typing import Any

import numpy as np
from PIL import Image
import pytest

from justdata.core.protocols import HostTransform
from justdata.vision.host.auto_augment import (
    RAND_AUGMENT_OPS,
    RAND_AUGMENT_SPATIAL_OPS,
    RandAugment,
    TrivialAugment,
    TrivialAugmentWide,
    apply_pil_op,
    apply_trivial_augment,
)
from justdata.vision.host.crops import (
    VALID_CROP_TYPES,
    ClassificationCropTransform,
    DINOv2MultiCropTransform,
    EvalCropTransform,
    EvalViewTransform,
    eval_view_count,
    resolve_eval_resize_size,
)
from justdata.vision.host.decode import (
    DecodeVisionImage,
    NormalizeVisionRecord,
    decode_mask_payload,
    decode_mask_png,
    decode_rgb_bytes,
    decode_rgb_payload,
    validate_image_bytes,
)
from justdata.vision.host.filters import (
    correlate_hwc,
    depthwise_hwc,
    gaussian_blur_hwc,
    gaussian_filter2d,
    reflect_indices,
    reflect_pad_hwc,
    splat_points,
)


def _patterned_rgb(height: int = 64, width: int = 64) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.linspace(0, 255, height, dtype=np.float32),
        np.linspace(0, 255, width, dtype=np.float32),
        indexing="ij",
    )
    r = np.clip(yy, 0, 255).astype(np.uint8)
    g = np.clip(xx, 0, 255).astype(np.uint8)
    b = np.clip(0.5 * (255.0 - yy) + 0.5 * xx, 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


def _encode_png(array: np.ndarray, *, mode: str | None = None) -> bytes:
    buf = io.BytesIO()
    img = (
        Image.fromarray(array, mode=mode)
        if mode is not None
        else Image.fromarray(array)
    )
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestRandAugmentPrimitives:
    def test_canonical_14_op_pool_matches_contract(self) -> None:
        assert RAND_AUGMENT_OPS == (
            "Identity",
            "AutoContrast",
            "Equalize",
            "Rotate",
            "Posterize",
            "Solarize",
            "Color",
            "Contrast",
            "Brightness",
            "Sharpness",
            "ShearX",
            "ShearY",
            "TranslateX",
            "TranslateY",
        )
        assert len(RAND_AUGMENT_OPS) == 14
        assert set(RAND_AUGMENT_SPATIAL_OPS) == {
            "Rotate",
            "ShearX",
            "ShearY",
            "TranslateX",
            "TranslateY",
        }

    @pytest.mark.parametrize("op_name", RAND_AUGMENT_OPS)
    def test_every_op_returns_uint8_rgb_with_preserved_shape(
        self, op_name: str
    ) -> None:
        arr = _patterned_rgb(48, 56)
        pil_in = Image.fromarray(arr, mode="RGB")
        pil_out = apply_pil_op(pil_in, op_name, level=15.0, sign=1.0)
        out = np.asarray(pil_out)
        assert out.shape == arr.shape
        assert out.dtype == np.uint8

    def test_zero_magnitude_is_identity_for_magnitude_dependent_ops(self) -> None:
        arr = _patterned_rgb(32, 32)
        # Keep max pixel < 255 so Solarize(threshold=255) is also exact identity.
        arr = np.minimum(arr, 254)
        pil_in = Image.fromarray(arr, mode="RGB")
        for op_name in (
            "Identity",
            "Rotate",
            "Posterize",
            "Solarize",
            "Color",
            "Contrast",
            "Brightness",
            "Sharpness",
            "ShearX",
            "ShearY",
            "TranslateX",
            "TranslateY",
        ):
            out = np.asarray(apply_pil_op(pil_in, op_name, level=0.0, sign=1.0))
            np.testing.assert_array_equal(out, arr, err_msg=f"{op_name} at level=0")

    def test_posterize_31_bin_standard_and_wide_bounds(self) -> None:
        arr = _patterned_rgb(32, 32)
        pil_in = Image.fromarray(arr, mode="RGB")

        # Standard max level 30 -> 8 - 4 = 4 bits kept (low 4 bits cleared).
        out_std = np.asarray(
            apply_pil_op(
                pil_in, "Posterize", level=30.0, sign=1.0, posterize_max_bits=4
            )
        )
        assert np.all((out_std & 0x0F) == 0)
        assert np.any((out_std & 0x10) != 0)

        # Wide max level 30 -> 8 - 6 = 2 bits kept (low 6 bits cleared).
        out_wide = np.asarray(
            apply_pil_op(
                pil_in, "Posterize", level=30.0, sign=1.0, posterize_max_bits=6
            )
        )
        assert np.all((out_wide & 0x3F) == 0)

    def test_solarize_31_bin_threshold_semantics(self) -> None:
        grad = np.broadcast_to(
            np.arange(256, dtype=np.uint8)[None, :, None], (4, 256, 3)
        ).copy()
        pil_in = Image.fromarray(grad, mode="RGB")

        out_mid = np.asarray(apply_pil_op(pil_in, "Solarize", level=15.0, sign=1.0))
        thresh = int(255.0 * (1.0 - 15.0 / 30.0))  # 127
        expected_mid = np.where(grad < thresh, grad, 255 - grad)
        np.testing.assert_array_equal(out_mid, expected_mid)

        out_max = np.asarray(apply_pil_op(pil_in, "Solarize", level=30.0, sign=1.0))
        np.testing.assert_array_equal(out_max, 255 - grad)

    def test_autocontrast_and_equalize_stretch_low_contrast_image(self) -> None:
        low = np.linspace(80, 140, 32 * 32, dtype=np.uint8).reshape(32, 32)
        arr = np.stack([low, low, low], axis=-1)
        pil_in = Image.fromarray(arr, mode="RGB")

        auto = np.asarray(apply_pil_op(pil_in, "AutoContrast", level=0.0, sign=1.0))
        assert int(auto.min()) == 0
        assert int(auto.max()) == 255

        eq = np.asarray(apply_pil_op(pil_in, "Equalize", level=0.0, sign=1.0))
        assert int(eq.min()) == 0
        assert int(eq.max()) == 255

    def test_translate_fills_vacated_region_with_neutral_gray_128(self) -> None:
        arr = np.full((32, 32, 3), 20, dtype=np.uint8)
        pil_in = Image.fromarray(arr, mode="RGB")
        out = np.asarray(
            apply_pil_op(
                pil_in, "TranslateX", level=30.0, sign=1.0, translate_const=10.0
            )
        )
        # Pillow AFFINE tx=+10 maps output x -> source x+10, so rightmost 10 cols are filled.
        assert np.all(out[:, -10:, :] == 128)
        assert np.all(out[:, :22, :] == 20)


class TestAutoAugmentTransforms:
    def test_protocol_pickling_and_pcg64_determinism(self) -> None:
        arr = _patterned_rgb(48, 48)
        transforms = [
            RandAugment(num_layers=2, magnitude=9.0, magnitude_std=0.5),
            TrivialAugment(),
            TrivialAugment(wide=True),
            TrivialAugmentWide(),
        ]
        for op in transforms:
            assert isinstance(op, HostTransform)
            assert op.is_stochastic is True
            restored = pickle.loads(pickle.dumps(op))
            assert restored == op

            out_a = op({"image": arr, "label": np.int64(3)}, _rng(1234))
            out_b = restored({"image": arr, "label": np.int64(3)}, _rng(1234))
            np.testing.assert_array_equal(out_a["image"], out_b["image"])
            assert out_a["image"].dtype == np.uint8
            assert out_a["label"] == np.int64(3)

            with pytest.raises(ValueError, match="PCG64 rng"):
                op({"image": arr}, None)

    def test_zero_layers_rand_augment_is_deterministic_noop(self) -> None:
        arr = _patterned_rgb(32, 32)
        op = RandAugment(num_layers=0)
        assert op.is_stochastic is False
        out = op({"image": arr}, None)
        np.testing.assert_array_equal(out["image"], arr)

    def test_prob_to_apply_zero_is_identity_and_exclude_ops_enforced(self) -> None:
        arr = _patterned_rgb(32, 32)
        noop = RandAugment(num_layers=3, magnitude=25.0, prob_to_apply=0.0)
        out = noop({"image": arr}, _rng(7))
        np.testing.assert_array_equal(out["image"], arr)

        only_identity = RandAugment(
            num_layers=3,
            magnitude=30.0,
            exclude_ops=tuple(op for op in RAND_AUGMENT_OPS if op != "Identity"),
        )
        np.testing.assert_array_equal(
            only_identity({"image": arr}, _rng(9))["image"], arr
        )

        with pytest.raises(ValueError, match="at least one non-excluded operation"):
            RandAugment(exclude_ops=RAND_AUGMENT_OPS)

    def test_trivial_augment_translate_const_resolution_standard_vs_wide(self) -> None:
        # Image width 331 -> standard translate_const = (150/331) * 331 = 150 px;
        # wide translate_const = 32 px fixed.
        img = np.full((16, 331, 3), 20, dtype=np.uint8)
        only_tx = tuple(op for op in RAND_AUGMENT_OPS if op != "TranslateX")

        std_shifts = []
        wide_shifts = []
        for seed in range(80):
            out_std = apply_trivial_augment(
                img, _rng(seed), wide=False, exclude_ops=only_tx
            )
            out_wide = apply_trivial_augment(
                img, _rng(seed), wide=True, exclude_ops=only_tx
            )
            assert isinstance(out_std, np.ndarray)
            assert isinstance(out_wide, np.ndarray)
            # Count columns filled with neutral gray 128 on row 8.
            std_shifts.append(int(np.sum(out_std[8, :, 0] == 128)))
            wide_shifts.append(int(np.sum(out_wide[8, :, 0] == 128)))

        assert max(wide_shifts) <= 33
        assert max(wide_shifts) >= 20
        assert max(std_shifts) > 80

    def test_trivial_augment_wide_reaches_wide_posterize_and_rotate_bounds(
        self,
    ) -> None:
        arr = _patterned_rgb(32, 32)
        only_post = tuple(op for op in RAND_AUGMENT_OPS if op != "Posterize")
        min_bits_seen_std = 8
        min_bits_seen_wide = 8

        for seed in range(120):
            out_s = TrivialAugment(wide=False, exclude_ops=only_post)(
                {"image": arr}, _rng(seed)
            )["image"]
            out_w = TrivialAugmentWide(exclude_ops=only_post)(
                {"image": arr}, _rng(seed)
            )["image"]
            if np.all((out_s & 0x3F) == 0):
                min_bits_seen_std = min(min_bits_seen_std, 2)
            elif np.all((out_s & 0x0F) == 0):
                min_bits_seen_std = min(min_bits_seen_std, 4)
            if np.all((out_w & 0x3F) == 0):
                min_bits_seen_wide = min(min_bits_seen_wide, 2)

        assert min_bits_seen_std == 4
        assert min_bits_seen_wide == 2

    def test_distributional_statistics_across_rand_and_trivial_augment(self) -> None:
        arr = _patterned_rgb(48, 48)
        base_mean = float(arr.mean())
        n_draws = 160

        ra = RandAugment(num_layers=2, magnitude=9.0, translate_const=16.0)
        ta = TrivialAugment(wide=False)
        taw = TrivialAugmentWide()

        for label, op, seed_base in (
            ("RandAugment", ra, 1000),
            ("TrivialAugment", ta, 2000),
            ("TrivialAugmentWide", taw, 3000),
        ):
            means = [
                float(op({"image": arr}, _rng(seed_base + i))["image"].mean())
                for i in range(n_draws)
            ]
            assert abs(float(np.mean(means)) - base_mean) < 25.0, label
            assert float(np.std(means)) > 2.0, label

    @pytest.mark.parametrize("mask_shape", [(40, 40), (40, 40, 1)])
    @pytest.mark.parametrize("mask_dtype", [np.uint8, np.uint16, np.int32])
    @pytest.mark.parametrize("spatial_op", RAND_AUGMENT_SPATIAL_OPS)
    def test_mask_synced_affine_warps_preserve_dtype_shape_and_nearest_labels(
        self,
        mask_shape: tuple[int, ...],
        mask_dtype: type[np.integer],
        spatial_op: str,
    ) -> None:
        # Image with all pixels = 20 so neutral gray 128 uniquely identifies vacated border.
        image = np.full((40, 40, 3), 20, dtype=np.uint8)
        mask = np.full(mask_shape, 7, dtype=mask_dtype)
        mask[:20, :] = 3
        fill_val = 255
        exclude = tuple(op for op in RAND_AUGMENT_OPS if op != spatial_op)

        op = RandAugment(
            num_layers=1,
            magnitude=24.0,
            translate_const=12.0,
            exclude_ops=exclude,
            apply_to_mask=True,
            mask_fill_value=fill_val,
        )
        out = op({"image": image, "mask": mask}, _rng(42))
        out_img = out["image"]
        out_mask = out["mask"]

        assert out_mask.shape == mask_shape
        assert out_mask.dtype == mask_dtype
        unique_labels = set(np.unique(out_mask).tolist())
        # Nearest interpolation must never synthesize interpolated label values.
        assert unique_labels <= {3, 7, fill_val}
        assert fill_val in unique_labels

        # Vacated image pixels (128) must align with mask_fill_value pixels.
        img_vacated = out_img[:, :, 0] == 128
        mask_2d = out_mask[:, :, 0] if out_mask.ndim == 3 else out_mask
        mask_vacated = mask_2d == fill_val
        overlap = np.mean(img_vacated == mask_vacated)
        assert overlap > 0.98

    def test_mask_untouched_when_apply_to_mask_false_or_non_spatial_ops(self) -> None:
        image = _patterned_rgb(32, 32)
        mask = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32, 1) % 10

        op_disabled = RandAugment(
            num_layers=2, magnitude=25.0, apply_to_mask=False, mask_fill_value=255
        )
        out_disabled = op_disabled({"image": image, "mask": mask}, _rng(5))
        np.testing.assert_array_equal(out_disabled["mask"], mask)

        op_color_only = TrivialAugment(
            wide=True,
            exclude_ops=RAND_AUGMENT_SPATIAL_OPS,
            apply_to_mask=True,
            mask_fill_value=255,
        )
        out_color = op_color_only({"image": image, "mask": mask}, _rng(6))
        np.testing.assert_array_equal(out_color["mask"], mask)


class TestHostDecodeAndGuards:
    def test_decode_mask_png_supports_8bit_and_16bit_grayscale(self) -> None:
        m8 = np.array([[0, 1, 255], [4, 5, 6]], dtype=np.uint8)
        dec8 = decode_mask_png(_encode_png(m8, mode="L"), dtype=np.uint8)
        assert dec8.shape == (2, 3, 1)
        assert dec8.dtype == np.uint8
        np.testing.assert_array_equal(dec8[:, :, 0], m8)

        m16 = np.array([[0, 256, 65535], [10, 1024, 4096]], dtype=np.uint16)
        dec16 = decode_mask_png(_encode_png(m16), dtype=np.uint16)
        assert dec16.shape == (2, 3, 1)
        assert dec16.dtype == np.uint16
        np.testing.assert_array_equal(dec16[:, :, 0], m16)

    def test_decode_mask_png_rejects_rgb_rgba_paletted_jpeg_and_bit_depth_mismatch(
        self,
    ) -> None:
        rgb_png = _encode_png(np.zeros((4, 4, 3), dtype=np.uint8), mode="RGB")
        rgba_png = _encode_png(np.zeros((4, 4, 4), dtype=np.uint8), mode="RGBA")
        paletted_buf = io.BytesIO()
        pal = Image.fromarray(np.zeros((4, 4), dtype=np.uint8), mode="P")
        pal.save(paletted_buf, format="PNG")
        pal_png = paletted_buf.getvalue()

        jpeg_buf = io.BytesIO()
        Image.fromarray(np.zeros((4, 4), dtype=np.uint8), mode="L").save(
            jpeg_buf, format="JPEG"
        )
        jpeg_bytes = jpeg_buf.getvalue()

        gray8_png = _encode_png(np.zeros((4, 4), dtype=np.uint8), mode="L")
        gray16_png = _encode_png(np.zeros((4, 4), dtype=np.uint16))

        for bad in (rgb_png, rgba_png, pal_png, jpeg_bytes, gray16_png):
            with pytest.raises(ValueError, match="8-bit grayscale PNG"):
                decode_mask_png(bad, dtype=np.uint8)

        with pytest.raises(ValueError, match="16-bit grayscale PNG"):
            decode_mask_png(gray8_png, dtype=np.uint16)

        with pytest.raises(ValueError, match="uint8 or uint16"):
            decode_mask_png(gray8_png, dtype=np.int32)  # type: ignore[arg-type]

    def test_decode_mask_payload_rejects_float_and_out_of_range_arrays(self) -> None:
        with pytest.raises(ValueError, match=r"\[300, 300\].*uint8"):
            decode_mask_payload(np.array([[300]], dtype=np.int32), dtype=np.uint8)
        with pytest.raises(ValueError, match=r"\[-1, -1\].*uint8"):
            decode_mask_payload(np.array([[-1]], dtype=np.int64), dtype=np.uint8)
        with pytest.raises(ValueError, match="bool or integer"):
            decode_mask_payload(np.array([[2.0, 1.0]]), dtype=np.uint8)

        in_range = decode_mask_payload(
            np.array([[0, 7], [255, 3]], dtype=np.int32), dtype=np.uint8
        )
        assert in_range.shape == (2, 2, 1)
        assert in_range.dtype == np.uint8
        np.testing.assert_array_equal(
            in_range[:, :, 0], np.array([[0, 7], [255, 3]], dtype=np.uint8)
        )

        from_bool = decode_mask_payload(np.array([[True, False]]), dtype=np.uint8)
        assert from_bool.shape == (1, 2, 1)
        assert from_bool.dtype == np.uint8
        np.testing.assert_array_equal(
            from_bool[:, :, 0], np.array([[1, 0]], dtype=np.uint8)
        )

    def test_decode_rgb_and_mask_enforce_byte_dim_and_pixel_header_guards(self) -> None:
        png = _encode_png(np.zeros((8, 10, 3), dtype=np.uint8), mode="RGB")
        assert validate_image_bytes(png) == (10, 8)
        assert decode_rgb_bytes(png).shape == (8, 10, 3)

        with pytest.raises(ValueError, match="encoded-file limit"):
            decode_rgb_bytes(png, max_bytes=10)
        with pytest.raises(ValueError, match="per-dimension limit"):
            decode_rgb_bytes(png, max_dim=9)
        with pytest.raises(ValueError, match="decoded pixels"):
            decode_rgb_bytes(png, max_pixels=79)

        # Craft a tiny PNG header declaring 40,000 x 10 pixels (exceeds 32,768 dim guard).
        fake_ihdr = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
            + struct.pack(">II", 40_000, 10)
            + b"\x08\x00\x00\x00\x00"
        )
        with pytest.raises(ValueError, match="per-dimension limit"):
            decode_mask_png(fake_ihdr, dtype=np.uint8)

    def test_decode_and_normalize_host_transforms_are_picklable(self) -> None:
        png = _encode_png(_patterned_rgb(12, 14), mode="RGB")
        mask_png = _encode_png(np.full((12, 14), 5, dtype=np.uint8), mode="L")
        dec = pickle.loads(pickle.dumps(DecodeVisionImage(mask_key="mask")))
        norm = pickle.loads(pickle.dumps(NormalizeVisionRecord()))
        assert isinstance(dec, HostTransform) and not dec.is_stochastic
        assert isinstance(norm, HostTransform) and not norm.is_stochastic

        sample = dec({"image": {"bytes": png, "path": "a.png"}, "mask": mask_png}, None)
        assert sample["image"].shape == (12, 14, 3)
        assert sample["image"].dtype == np.uint8
        assert sample["mask"].shape == (12, 14, 1)
        assert sample["mask"].dtype == np.uint8

        # CHW grayscale / RGBA normalization
        chw = np.zeros((3, 10, 12), dtype=np.uint8)
        assert norm({"image": chw}, None)["image"].shape == (10, 12, 3)
        gray2d = np.zeros((10, 12), dtype=np.uint8)
        assert norm({"image": gray2d}, None)["image"].shape == (10, 12, 3)
        rgba = np.zeros((10, 12, 4), dtype=np.uint8)
        assert decode_rgb_payload(rgba).shape == (10, 12, 3)


class TestHostCropsEvalViewsAndDINOv2:
    @pytest.mark.parametrize("crop_type", sorted(VALID_CROP_TYPES))
    def test_all_7_classification_crop_modes_and_pickling(self, crop_type: str) -> None:
        arr = _patterned_rgb(48, 52)
        op = ClassificationCropTransform(
            image_size=32,
            crop_type=crop_type,  # type: ignore[arg-type]
            padding=4 if crop_type == "random_pad" else 0,
            pad_mode="REFLECT" if crop_type == "random_pad" else "CONSTANT",
            interpolation="bicubic",
        )
        assert isinstance(op, HostTransform)
        assert op.is_stochastic is (crop_type != "none")
        restored = pickle.loads(pickle.dumps(op))
        rng = _rng(99) if op.is_stochastic else None
        out_a = op({"image": arr}, rng)
        out_b = restored({"image": arr}, _rng(99) if op.is_stochastic else None)
        assert out_a["image"].shape == (32, 32, 3)
        assert out_a["image"].dtype == np.uint8
        np.testing.assert_array_equal(out_a["image"], out_b["image"])

    def test_eval_crop_and_eval_view_transforms(self) -> None:
        assert resolve_eval_resize_size(224, "auto") == 256
        assert resolve_eval_resize_size(32, None) is None
        assert eval_view_count("center_crop", 5, False) == 1
        assert eval_view_count("center_crop", 1, True) == 2
        assert eval_view_count("multi_crop", 5, False) == 5
        assert eval_view_count("multi_crop", 5, True) == 10

        arr = _patterned_rgb(64, 80)
        eval_crop = EvalCropTransform(image_size=32, val_resize_size="auto")
        assert not eval_crop.is_stochastic
        assert eval_crop({"image": arr}, None)["image"].shape == (32, 32, 3)

        # Single-view center_crop emits [H, W, 3]
        single = EvalViewTransform(
            image_size=32, mode="center_crop", include_flip=False
        )
        out_single = single({"image": arr}, None)
        assert out_single["image"].shape == (32, 32, 3)
        assert out_single["view_metadata"]["view_index"].tolist() == [0]

        # 5-crop + flip => 10 views [10, 32, 32, 3]
        ten_crop = pickle.loads(
            pickle.dumps(
                EvalViewTransform(
                    image_size=32,
                    mode="multi_crop",
                    resize_size="auto",
                    num_crops=5,
                    include_flip=True,
                )
            )
        )
        out_ten = ten_crop({"image": arr}, None)
        assert out_ten["image"].shape == (10, 32, 32, 3)
        assert out_ten["view_metadata"]["crop_box"].shape == (10, 4)
        assert out_ten["view_metadata"]["flip"].tolist() == [False] * 5 + [True] * 5
        assert len(ten_crop.view_descriptors) == 10
        # Verify flipped half equals horizontal flip of unflipped half.
        np.testing.assert_array_equal(
            out_ten["image"][5:], out_ten["image"][:5, :, ::-1, :]
        )

        # Grid crops for num_crops=3
        three_crop = EvalViewTransform(image_size=32, mode="multi_crop", num_crops=3)
        out_three = three_crop({"image": arr}, None)
        assert out_three["image"].shape == (3, 32, 32, 3)

    def test_eval_view_multi_crop_uses_2d_grid_coverage(self) -> None:
        arr = _patterned_rgb(64, 80)

        # 2x2 full corner grid for num_crops=4 (max_y=32, max_x=48).
        four_crop = EvalViewTransform(image_size=32, mode="multi_crop", num_crops=4)
        boxes_4 = four_crop({"image": arr}, None)["view_metadata"]["crop_box"]
        np.testing.assert_array_equal(
            boxes_4,
            np.array(
                [
                    [0, 0, 32, 32],
                    [0, 48, 32, 32],
                    [32, 0, 32, 32],
                    [32, 48, 32, 32],
                ],
                dtype=np.int32,
            ),
        )

        # 3x3 evenly spaced 2D grid for num_crops=9.
        nine_crop = EvalViewTransform(image_size=32, mode="multi_crop", num_crops=9)
        boxes_9 = nine_crop({"image": arr}, None)["view_metadata"]["crop_box"]
        expected_9 = np.array(
            [[y, x, 32, 32] for y in (0, 16, 32) for x in (0, 24, 48)],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(boxes_9, expected_9)

        # Non-square num_crops=3 takes first 3 row-major points of 2x2 grid (not 1D diagonal).
        three_crop = EvalViewTransform(image_size=32, mode="multi_crop", num_crops=3)
        boxes_3 = three_crop({"image": arr}, None)["view_metadata"]["crop_box"]
        np.testing.assert_array_equal(
            boxes_3,
            np.array(
                [[0, 0, 32, 32], [0, 48, 32, 32], [32, 0, 32, 32]],
                dtype=np.int32,
            ),
        )

        # 1x2 grid centers vertically while spanning width.
        two_crop = EvalViewTransform(image_size=32, mode="multi_crop", num_crops=2)
        boxes_2 = two_crop({"image": arr}, None)["view_metadata"]["crop_box"]
        np.testing.assert_array_equal(
            boxes_2,
            np.array([[16, 0, 32, 32], [16, 48, 32, 32]], dtype=np.int32),
        )

        # Degenerate 1D slack (height == crop_size) distributes evenly across width without duplicates.
        wide = _patterned_rgb(32, 80)
        boxes_wide = three_crop({"image": wide}, None)["view_metadata"]["crop_box"]
        np.testing.assert_array_equal(
            boxes_wide,
            np.array(
                [[0, 0, 32, 32], [0, 24, 32, 32], [0, 48, 32, 32]],
                dtype=np.int32,
            ),
        )

    def test_dinov2_multicrop_transform_shapes_and_determinism(self) -> None:
        arr = _patterned_rgb(128, 128)
        op = DINOv2MultiCropTransform(
            global_crop_size=64,
            local_crop_size=32,
            n_global_crops=2,
            n_local_crops=6,
            interpolation="bicubic",
        )
        assert isinstance(op, HostTransform) and op.is_stochastic
        restored = pickle.loads(pickle.dumps(op))

        out_a = op({"image": arr, "label": np.int64(1)}, _rng(123))
        out_b = restored({"image": arr, "label": np.int64(1)}, _rng(123))
        assert "image" not in out_a
        assert out_a["global_crops"].shape == (2, 64, 64, 3)
        assert out_a["local_crops"].shape == (6, 32, 32, 3)
        assert out_a["global_crops"].dtype == np.uint8
        assert out_a["local_crops"].dtype == np.uint8
        np.testing.assert_array_equal(out_a["global_crops"], out_b["global_crops"])
        np.testing.assert_array_equal(out_a["local_crops"], out_b["local_crops"])


class TestHostFilters:
    def test_reflect_pad_gaussian_blur_correlate_and_splat_match_v1(self) -> None:
        assert reflect_indices(1, 3).tolist() == [0] * 7
        assert reflect_indices(4, 2).tolist() == [2, 1, 0, 1, 2, 3, 2, 1]

        img = _patterned_rgb(16, 18).astype(np.float32) / 255.0
        padded = reflect_pad_hwc(img, 2, 3)
        assert padded.shape == (20, 24, 3)

        blurred = gaussian_blur_hwc(img, 1.2, 0.8)
        assert blurred.shape == img.shape and blurred.dtype == np.float32
        np.testing.assert_allclose(gaussian_blur_hwc(img, 0.0, 0.0), img)

        k = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=np.float32) / 8.0
        corr = correlate_hwc(img, k)
        dw = depthwise_hwc(reflect_pad_hwc(img, 1, 1), k)
        np.testing.assert_allclose(corr, dw, atol=1e-5)

        splat = splat_points(
            np.array([[1.5, 2.5], [-10.0, 0.0]], dtype=np.float32),
            np.array([4.0, 100.0], dtype=np.float32),
            (5, 6),
        )
        assert splat.shape == (5, 6)
        np.testing.assert_allclose(splat[1:3, 2:4], np.ones((2, 2), dtype=np.float32))
        np.testing.assert_allclose(splat.sum(), 4.0)

    @pytest.mark.parametrize("shape", [(9, 10), (9, 10, 3), (2, 9, 10, 3)])
    @pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
    @pytest.mark.parametrize("padding", ["REFLECT", "SYMMETRIC", "CONSTANT"])
    def test_gaussian_filter2d_preserves_shape_dtype_and_impulse(
        self,
        shape: tuple[int, ...],
        dtype: type[np.generic],
        padding: str,
    ) -> None:
        arr = np.full(shape, 32, dtype=dtype)
        out = gaussian_filter2d(arr, 4, 0.8, padding, constant_values=32)  # type: ignore[arg-type]
        assert out.shape == shape
        assert out.dtype == dtype
        np.testing.assert_allclose(out, arr, atol=1 if dtype == np.uint8 else 1e-5)

        impulse = np.zeros((9, 9), dtype=np.float32)
        impulse[4, 4] = 1.0
        imp_out = gaussian_filter2d(impulse, 3, 1.0, "CONSTANT")
        np.testing.assert_allclose(imp_out.sum(), 1.0, atol=1e-6)
        np.testing.assert_array_equal(imp_out, imp_out.T)
        np.testing.assert_array_equal(imp_out, imp_out[::-1, ::-1])
        assert np.count_nonzero(imp_out) == 9

        assert np.isnan(
            gaussian_filter2d(np.ones((5, 5), dtype=np.float32), sigma=0.0)
        ).all()
        with pytest.raises(ValueError, match="sigma_h must be >= 0"):
            gaussian_filter2d(np.ones((5, 5), dtype=np.float32), sigma=-1.0)


@dataclass(frozen=True)
class WorkerIsolationAuditTransform:
    """TF/torch/wilds/JAX-free picklable HostTransform for spawned Grain worker audits."""

    forbidden_modules: tuple[str, ...] = (
        "torch",
        "wilds",
        "pandas",
        "tensorflow",
        "justdata.jax",
        "justdata.vision.device",
    )
    is_stochastic: bool = False

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator | None
    ) -> dict[str, Any]:
        del rng
        leaked = [m for m in self.forbidden_modules if m in sys.modules]
        assert not leaked, f"Forbidden modules leaked into Grain worker: {leaked}"
        out = dict(sample)
        out["worker_pid"] = np.int64(os.getpid())
        return out


@dataclass(frozen=True)
class NoopHostDeviceTransform:
    """Picklable dummy DeviceTransform for host-only Grain iterator tests."""

    is_stochastic: bool = False

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        del key
        return batch
