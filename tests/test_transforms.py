"""Tests for pure-JAX vision device transforms and Pillow host crop transforms."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from justdata.core.protocols import PipelineMode
from justdata.jax.prng import fold_sample_keys
from justdata.vision.device import (
    IMAGENET_NORM,
    ColorJitterOp,
    DINOv2PhotometricOp,
    GaussianBlur9x9Op,
    NormalizeImage,
    PermuteNHWCToNCHW,
    PhotometricDistortionOp,
    RandomGrayscaleOp,
    ScaleUint8ToFloat32,
    SolarizeOp,
    adjust_brightness,
    adjust_contrast,
    adjust_hue,
    adjust_saturation,
    build_classification_device_stage,
    build_dinov2_device_stage,
    gaussian_blur_9x9,
    hsv_to_rgb,
    normalize_mean_std,
    normalize_per_image,
    permute_nhwc_to_nchw,
    rgb_to_hsv,
    solarize_image,
)
from justdata.vision.host.crops import (
    EvalCropTransform,
    EvalViewTransform,
    center_crop_uint8,
    resize_rgb_uint8,
    resize_short_side_uint8,
)


class TestScaleUint8ToFloat32:
    def test_scales_4d_5d_and_dinov2_crops(self) -> None:
        arr4 = np.array([[[[0, 128, 255], [64, 192, 1]]]], dtype=np.uint8)
        op = ScaleUint8ToFloat32()
        out4 = jax.jit(op)({"image": jnp.asarray(arr4)})["image"]
        assert out4.dtype == jnp.float32
        np.testing.assert_allclose(
            np.asarray(out4), arr4.astype(np.float32) / 255.0, atol=1e-7
        )
        assert float(out4[0, 0, 0, 0]) == 0.0
        assert float(out4[0, 0, 0, 2]) == 1.0

        # 5D multi-crop [B, V, H, W, 3]
        arr5 = np.broadcast_to(arr4[:, None], (2, 5, 1, 2, 3)).copy()
        out5 = jax.jit(op)({"image": jnp.asarray(arr5)})["image"]
        assert out5.shape == (2, 5, 1, 2, 3)
        np.testing.assert_allclose(
            np.asarray(out5), arr5.astype(np.float32) / 255.0, atol=1e-7
        )

        # DINOv2 stacked global/local crops
        dino_op = ScaleUint8ToFloat32(keys=("global_crops", "local_crops"))
        glob = np.full((2, 2, 8, 8, 3), 255, dtype=np.uint8)
        loc = np.full((2, 4, 4, 4, 3), 51, dtype=np.uint8)
        out_d = jax.jit(dino_op)(
            {"global_crops": jnp.asarray(glob), "local_crops": jnp.asarray(loc)}
        )
        np.testing.assert_allclose(np.asarray(out_d["global_crops"]), 1.0, atol=1e-7)
        np.testing.assert_allclose(
            np.asarray(out_d["local_crops"]), 51.0 / 255.0, atol=1e-7
        )

    def test_constant_pad_restoration_avoids_uint8_quantization_drift(self) -> None:
        pad_rgb = (123.675, 116.28, 103.53)
        img = np.full((2, 4, 4, 3), 100, dtype=np.uint8)
        valid_mask = np.ones((2, 4, 4), dtype=bool)
        valid_mask[:, 2:, :] = False
        # Simulate host uint8 quantization on padded region
        img[:, 2:, :, :] = np.round(pad_rgb).astype(np.uint8)

        op = ScaleUint8ToFloat32(
            image_pad_value=pad_rgb,
            image_pad_mode="CONSTANT",
        )
        out = jax.jit(op)(
            {
                "image": jnp.asarray(img),
                "source_valid_mask": jnp.asarray(valid_mask),
            }
        )["image"]
        out_np = np.asarray(out)
        np.testing.assert_allclose(out_np[:, :2, :, :], 100.0 / 255.0, atol=1e-7)
        expected_pad = np.asarray(pad_rgb, dtype=np.float32) / np.float32(255.0)
        np.testing.assert_allclose(
            out_np[:, 2:, :, :],
            np.broadcast_to(expected_pad, (2, 2, 4, 3)),
            atol=1e-7,
        )

        # REFLECT mode must not overwrite border pixels
        op_reflect = ScaleUint8ToFloat32(
            image_pad_value=pad_rgb,
            image_pad_mode="REFLECT",
        )
        out_ref = np.asarray(
            op_reflect(
                {
                    "image": jnp.asarray(img),
                    "source_valid_mask": jnp.asarray(valid_mask),
                }
            )["image"]
        )
        np.testing.assert_allclose(out_ref, img.astype(np.float32) / 255.0, atol=1e-7)


class TestNormalizeImage:
    def test_mean_std_matches_analytical_formula_4d_and_5d(self) -> None:
        mean = (0.5, 0.25, 0.75)
        std = (0.25, 0.5, 1.0)
        rng = np.random.default_rng(11)
        x4 = rng.uniform(0.0, 1.0, size=(3, 8, 10, 3)).astype(np.float32)
        expected4 = (x4 - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)

        op = NormalizeImage(normalization_mode="mean_std", mean=mean, std=std)
        out4 = np.asarray(jax.jit(op)({"image": jnp.asarray(x4)})["image"])
        np.testing.assert_allclose(out4, expected4, atol=1e-6)

        # 5D multi-crop [B, V, H, W, 3]
        x5 = rng.uniform(0.0, 1.0, size=(2, 10, 8, 8, 3)).astype(np.float32)
        expected5 = (x5 - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
        out5 = np.asarray(jax.jit(op)({"image": jnp.asarray(x5)})["image"])
        assert out5.shape == x5.shape
        np.testing.assert_allclose(out5, expected5, atol=1e-6)

        # DINOv2 multi-key
        dino_op = NormalizeImage(
            normalization_mode="mean_std",
            mean=IMAGENET_NORM[0],
            std=IMAGENET_NORM[1],
            keys=("global_crops", "local_crops"),
        )
        glob = rng.uniform(0.0, 1.0, size=(2, 2, 8, 8, 3)).astype(np.float32)
        loc = rng.uniform(0.0, 1.0, size=(2, 4, 4, 4, 3)).astype(np.float32)
        out_d = jax.jit(dino_op)(
            {"global_crops": jnp.asarray(glob), "local_crops": jnp.asarray(loc)}
        )
        m_arr = np.asarray(IMAGENET_NORM[0], np.float32)
        s_arr = np.asarray(IMAGENET_NORM[1], np.float32)
        np.testing.assert_allclose(
            np.asarray(out_d["global_crops"]), (glob - m_arr) / s_arr, atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(out_d["local_crops"]), (loc - m_arr) / s_arr, atol=1e-6
        )

    def test_per_image_standardization_and_min_std_clamp(self) -> None:
        # High-variance 16x16x3 image -> mean 0, std 1 per image and per channel
        raw = (np.arange(2 * 16 * 16 * 3) % 256).astype(np.float32) / 255.0
        img4 = raw.reshape(2, 16, 16, 3)
        op = NormalizeImage(normalization_mode="per_image", mean=None, std=None)
        out4 = np.asarray(jax.jit(op)({"image": jnp.asarray(img4)})["image"])

        np.testing.assert_allclose(out4.mean(axis=(1, 2)), np.zeros((2, 3)), atol=1e-6)
        np.testing.assert_allclose(out4.std(axis=(1, 2)), np.ones((2, 3)), atol=1e-6)

        # 5D multi-crop [B, V, H, W, C]
        img5 = np.broadcast_to(img4[:, None], (2, 5, 16, 16, 3)).copy()
        out5 = np.asarray(jax.jit(op)({"image": jnp.asarray(img5)})["image"])
        np.testing.assert_allclose(
            out5.mean(axis=(2, 3)), np.zeros((2, 5, 3)), atol=1e-6
        )
        np.testing.assert_allclose(out5.std(axis=(2, 3)), np.ones((2, 5, 3)), atol=1e-6)

        # Constant channel produces exact zeros (no NaN)
        const = np.full((2, 16, 16, 3), 7.0 / 255.0, dtype=np.float32)
        out_const = np.asarray(normalize_per_image(jnp.asarray(const)))
        np.testing.assert_array_equal(out_const, np.zeros_like(const))

        # Low-variance channel (std < 1 / sqrt(H * W)) clamps std to 1 / sqrt(N)
        low_var = np.full((1, 16, 16, 3), 0.5, dtype=np.float32)
        low_var[0, 0, 0, :] = 0.5 + 1e-3  # std << 1/16 = 0.0625
        mean_ref = low_var.mean(axis=(1, 2), keepdims=True)
        min_std = 1.0 / np.sqrt(16.0 * 16.0)
        expected_low = (low_var - mean_ref) / min_std
        out_low = np.asarray(normalize_per_image(jnp.asarray(low_var)))
        np.testing.assert_allclose(out_low, expected_low, atol=1e-6)

    def test_validation_rejects_bad_params(self) -> None:
        with pytest.raises(ValueError, match="mean"):
            NormalizeImage(normalization_mode="mean_std", mean=None, std=None)
        with pytest.raises(ValueError, match="strictly positive"):
            normalize_mean_std(
                jnp.zeros((2, 4, 4, 3)), mean=(0.0, 0.0, 0.0), std=(1.0, 0.0, 1.0)
            )


class TestPermuteNHWCToNCHW:
    def test_3d_4d_5d_and_dinov2_permutations(self) -> None:
        rng = np.random.default_rng(3)
        img3 = rng.uniform(0.0, 1.0, size=(12, 16, 3)).astype(np.float32)
        out3 = np.asarray(permute_nhwc_to_nchw(jnp.asarray(img3)))
        assert out3.shape == (3, 12, 16)
        np.testing.assert_array_equal(out3, np.transpose(img3, (2, 0, 1)))

        img4 = rng.uniform(0.0, 1.0, size=(4, 12, 16, 3)).astype(np.float32)
        op = PermuteNHWCToNCHW()
        out4 = np.asarray(jax.jit(op)({"image": jnp.asarray(img4)})["image"])
        assert out4.shape == (4, 3, 12, 16)
        np.testing.assert_array_equal(out4, np.transpose(img4, (0, 3, 1, 2)))

        img5 = rng.uniform(0.0, 1.0, size=(2, 10, 12, 16, 3)).astype(np.float32)
        out5 = np.asarray(jax.jit(op)({"image": jnp.asarray(img5)})["image"])
        assert out5.shape == (2, 10, 3, 12, 16)
        np.testing.assert_array_equal(out5, np.transpose(img5, (0, 1, 4, 2, 3)))

        dino_op = PermuteNHWCToNCHW(keys=("global_crops", "local_crops"))
        out_d = jax.jit(dino_op)(
            {
                "global_crops": jnp.zeros((2, 2, 16, 16, 3), dtype=jnp.float32),
                "local_crops": jnp.zeros((2, 8, 8, 8, 3), dtype=jnp.float32),
            }
        )
        assert out_d["global_crops"].shape == (2, 2, 3, 16, 16)
        assert out_d["local_crops"].shape == (2, 8, 3, 8, 8)


class TestDevicePhotometricsAndPipelines:
    def test_rgb_hsv_roundtrip_and_pointwise_analytical_parity(self) -> None:
        corners = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [0.5, 0.5, 0.5],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
                [1.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        rng = np.random.default_rng(19)
        rand_rgb = rng.uniform(0.0, 1.0, size=(32, 3)).astype(np.float32)
        samples = np.concatenate([corners, rand_rgb], axis=0)

        hsv = rgb_to_hsv(jnp.asarray(samples))
        reconstructed = np.asarray(hsv_to_rgb(hsv))
        np.testing.assert_allclose(reconstructed, samples, atol=1e-6)

        # Analytical brightness, contrast, saturation, hue, solarize
        img = rng.uniform(0.0, 1.0, size=(8, 10, 3)).astype(np.float32)
        img_j = jnp.asarray(img)
        luma = np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)

        np.testing.assert_allclose(
            np.asarray(adjust_brightness(img_j, 1.25)),
            np.clip(img * 1.25, 0.0, 1.0),
            atol=1e-6,
        )

        gray = np.sum(img * luma, axis=-1)
        mean_gray = float(gray.mean())
        np.testing.assert_allclose(
            np.asarray(adjust_contrast(img_j, 0.7)),
            np.clip(mean_gray + 0.7 * (img - mean_gray), 0.0, 1.0),
            atol=1e-6,
        )

        gray_3 = gray[..., None]
        np.testing.assert_allclose(
            np.asarray(adjust_saturation(img_j, 1.4)),
            np.clip(gray_3 + 1.4 * (img - gray_3), 0.0, 1.0),
            atol=1e-6,
        )

        # Hue shift by 0 is exact identity (within float32 tolerance)
        np.testing.assert_allclose(np.asarray(adjust_hue(img_j, 0.0)), img, atol=1e-6)

        # Solarize at 0.5 matches analytical formula
        expected_sol = np.where(img < 0.5, img, 1.0 - img)
        np.testing.assert_allclose(
            np.asarray(solarize_image(img_j, 0.5)), expected_sol, atol=1e-6
        )

    def test_color_jitter_grayscale_solarize_and_photometric_distortion_ops(
        self,
    ) -> None:
        rng = np.random.default_rng(29)
        imgs = jnp.asarray(
            rng.uniform(0.0, 1.0, size=(4, 12, 12, 3)), dtype=jnp.float32
        )
        keys = fold_sample_keys(
            jax.random.key(10), 0, 0, jnp.arange(4, dtype=jnp.int32), op_index=0
        )

        # ColorJitter: p=0 exact identity, p=1 deterministic & bounded in [0, 1]
        cj_off = ColorJitterOp(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, probability=0.0
        )
        np.testing.assert_array_equal(
            np.asarray(cj_off({"image": imgs}, keys)["image"]), np.asarray(imgs)
        )
        cj_on = ColorJitterOp(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, probability=1.0
        )
        out_cj1 = np.asarray(jax.jit(cj_on)({"image": imgs}, keys)["image"])
        out_cj2 = np.asarray(jax.jit(cj_on)({"image": imgs}, keys)["image"])
        np.testing.assert_array_equal(out_cj1, out_cj2)
        assert np.all((out_cj1 >= 0.0) & (out_cj1 <= 1.0))
        assert not np.allclose(out_cj1, np.asarray(imgs))

        # ColorJitter randomly permutes active sub-ops (matching torchvision), not fixed B->C->S->H.
        single_img = jnp.broadcast_to(imgs[0:1], (32, 12, 12, 3))
        perm_keys = fold_sample_keys(
            jax.random.key(99), 0, 0, jnp.arange(32, dtype=jnp.int32), op_index=0
        )
        perm_outs = np.asarray(
            jax.jit(cj_on)({"image": single_img}, perm_keys)["image"]
        )

        def _fixed_order(k: jax.Array) -> jax.Array:
            _, _, k_b, k_c, k_s, k_h = jax.random.split(k, 6)
            bf = jax.random.uniform(k_b, (), dtype=jnp.float32, minval=0.6, maxval=1.4)
            cf = jax.random.uniform(k_c, (), dtype=jnp.float32, minval=0.6, maxval=1.4)
            sf = jax.random.uniform(k_s, (), dtype=jnp.float32, minval=0.6, maxval=1.4)
            hd = jax.random.uniform(k_h, (), dtype=jnp.float32, minval=-0.1, maxval=0.1)
            return adjust_hue(
                adjust_saturation(
                    adjust_contrast(adjust_brightness(imgs[0], bf), cf), sf
                ),
                hd,
            )

        fixed_outs = np.asarray(jax.jit(jax.vmap(_fixed_order))(perm_keys))
        fixed_matches = int(
            np.sum(np.all(np.isclose(perm_outs, fixed_outs, atol=1e-5), axis=(1, 2, 3)))
        )
        assert fixed_matches < 12  # ~1/24 expected under uniform random permutation

        # RandomGrayscale: p=1 matches BT.601 luma
        gray_out = np.asarray(
            jax.jit(RandomGrayscaleOp(probability=1.0))({"image": imgs}, keys)["image"]
        )
        luma = np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)
        expected_gray = np.broadcast_to(
            np.sum(np.asarray(imgs) * luma, axis=-1, keepdims=True), imgs.shape
        )
        np.testing.assert_allclose(gray_out, expected_gray, atol=1e-6)

        # SolarizeOp: p=1 matches solarize_image
        sol_out = np.asarray(
            jax.jit(SolarizeOp(threshold=0.5, probability=1.0))({"image": imgs}, keys)[
                "image"
            ]
        )
        np.testing.assert_allclose(
            sol_out, np.asarray(solarize_image(imgs, 0.5)), atol=1e-6
        )

        # PhotometricDistortionOp with source_valid_mask:
        # invalid border pixels do not affect valid-region contrast mean and get restored.
        valid_mask = np.zeros((4, 12, 12), dtype=bool)
        valid_mask[:, :8, :8] = True
        imgs_a = np.asarray(imgs).copy()
        imgs_b = imgs_a.copy()
        imgs_a[:, 8:, :, :] = 0.0
        imgs_b[:, 8:, :, :] = 1.0
        pad_rgb = (123.675, 116.28, 103.53)
        photo = PhotometricDistortionOp(
            brightness=0.0,
            contrast=0.5,
            saturation=0.0,
            hue=0.0,
            probability=1.0,
            image_pad_mode="CONSTANT",
            image_pad_value=pad_rgb,
        )
        out_a = np.asarray(
            jax.jit(photo)(
                {
                    "image": jnp.asarray(imgs_a),
                    "source_valid_mask": jnp.asarray(valid_mask),
                },
                keys,
            )["image"]
        )
        out_b = np.asarray(
            jax.jit(photo)(
                {
                    "image": jnp.asarray(imgs_b),
                    "source_valid_mask": jnp.asarray(valid_mask),
                },
                keys,
            )["image"]
        )
        # Valid interior is identical regardless of border contents
        np.testing.assert_allclose(out_a[:, :8, :8, :], out_b[:, :8, :8, :], atol=1e-6)
        # Invalid border is restored to exact pad_rgb / 255.0
        expected_pad = np.asarray(pad_rgb, dtype=np.float32) / np.float32(255.0)
        np.testing.assert_allclose(
            out_a[:, 8:, :, :],
            np.broadcast_to(expected_pad, (4, 4, 12, 3)),
            atol=1e-7,
        )

        # Empty source_valid_mask guard in adjust_contrast produces zero NaNs
        empty_mask = jnp.zeros((12, 12), dtype=jnp.bool_)
        out_empty = np.asarray(
            adjust_contrast(imgs[0], 1.5, source_valid_mask=empty_mask)
        )
        np.testing.assert_array_equal(out_empty, np.asarray(imgs[0]))

    def test_dinov2_photometric_op_asymmetry_and_device_stages(self) -> None:
        rng = np.random.default_rng(41)
        g_crops = jnp.asarray(
            rng.uniform(0.0, 1.0, size=(3, 2, 16, 16, 3)), dtype=jnp.float32
        )
        l_crops = jnp.asarray(
            rng.uniform(0.0, 1.0, size=(3, 4, 10, 10, 3)), dtype=jnp.float32
        )
        keys = fold_sample_keys(
            jax.random.key(7), 0, 0, jnp.arange(3, dtype=jnp.int32), op_index=0
        )

        # Isolate asymmetric per-crop blur vs solarize:
        # global crop 0 -> blur=1.0, solarize=0.0; global crop 1 -> blur=0.0, solarize=1.0
        op = DINOv2PhotometricOp(
            color_jitter_prob=0.0,
            grayscale_prob=0.0,
            global_blur_probs=(1.0, 0.0),
            local_blur_prob=0.0,
            global_solarize_probs=(0.0, 1.0),
            local_solarize_prob=0.0,
            blur_sigma_range=(1.0, 1.0),
            solarize_threshold=0.5,
        )
        out = jax.jit(op)({"global_crops": g_crops, "local_crops": l_crops}, keys)

        expected_g0 = gaussian_blur_9x9(g_crops[:, 0], 1.0)
        expected_g1 = solarize_image(g_crops[:, 1], 0.5)
        np.testing.assert_allclose(
            np.asarray(out["global_crops"][:, 0]), np.asarray(expected_g0), atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(out["global_crops"][:, 1]), np.asarray(expected_g1), atol=1e-6
        )
        np.testing.assert_array_equal(
            np.asarray(out["local_crops"]), np.asarray(l_crops)
        )

        # Also works when local_crops is omitted
        out_g_only = jax.jit(op)({"global_crops": g_crops}, keys)
        assert "local_crops" not in out_g_only
        np.testing.assert_allclose(
            np.asarray(out_g_only["global_crops"][:, 0]),
            np.asarray(expected_g0),
            atol=1e-6,
        )

        # Full DINOv2 DeviceStage (train & eval)
        dino_train = build_dinov2_device_stage(mode="train", permute_image=True)
        assert dino_train.is_stochastic
        batch_u8 = {
            "global_crops": jnp.full((2, 2, 16, 16, 3), 128, dtype=jnp.uint8),
            "local_crops": jnp.full((2, 8, 10, 10, 3), 128, dtype=jnp.uint8),
            "global_record_index": jnp.array([0, 1], dtype=jnp.int32),
            "epoch": jnp.int32(0),
            "view": jnp.int32(0),
        }
        dino_out = jax.jit(dino_train)(batch_u8, jax.random.key(5))
        assert dino_out["global_crops"].shape == (2, 2, 3, 16, 16)
        assert dino_out["local_crops"].shape == (2, 8, 3, 10, 10)
        assert dino_out["global_crops"].dtype == jnp.float32
        assert "ibot_masks" not in dino_out

        # DINOv2 DeviceStage with iBOT block masking enabled
        dino_ibot = build_dinov2_device_stage(
            mode="train",
            global_crop_size=56,
            ibot_masking={"patch_size": 14, "mask_probability": 0.5},
            permute_image=True,
        )
        ibot_out = jax.jit(dino_ibot)(batch_u8, jax.random.key(5))
        assert ibot_out["ibot_masks"].shape == (2, 2, 4, 4)
        assert ibot_out["ibot_masks"].dtype == jnp.bool_
        assert ibot_out["ibot_mask_weights"].shape == (2, 2, 4, 4)
        assert ibot_out["ibot_mask_weights"].dtype == jnp.float32

        dino_eval = build_dinov2_device_stage(mode="eval", permute_image=True)
        assert not dino_eval.is_stochastic
        eval_out = jax.jit(dino_eval)(
            {"image": jnp.full((2, 16, 16, 3), 255, dtype=jnp.uint8)}
        )
        assert eval_out["image"].shape == (2, 3, 16, 16)

        # Classification eval stage with 5D multi-crop + per_image normalization
        cls_eval = build_classification_device_stage(
            mode="eval",
            normalization_mode="per_image",
            normalization_params=None,
            permute_image=True,
            keep_hard_label_in_metadata=True,
        )
        assert not cls_eval.is_stochastic
        eval_mc = jax.jit(cls_eval)(
            {
                "image": jnp.asarray(
                    rng.integers(0, 256, size=(2, 10, 16, 16, 3), dtype=np.uint8)
                ),
                "label": jnp.array([1, 3], dtype=jnp.int32),
            }
        )
        assert eval_mc["image"].shape == (2, 10, 3, 16, 16)
        np.testing.assert_allclose(
            np.asarray(eval_mc["image"]).mean(axis=(3, 4)),
            np.zeros((2, 10, 3)),
            atol=1e-5,
        )
        np.testing.assert_array_equal(
            np.asarray(eval_mc["metadata"]["hard_label"]), np.array([1, 3])
        )

        # Ensure GaussianBlur9x9Op is wired cleanly in standalone DeviceStage
        blur_stage = build_classification_device_stage(
            mode="train",
            augment_type="color_jitter",
            color_jitter={
                "brightness": 0.2,
                "contrast": 0.2,
                "saturation": 0.2,
                "hue": 0.05,
                "probability": 1.0,
            },
            permute_image=False,
            normalize_image=False,
        )
        assert blur_stage.is_stochastic
        cj_batch = jax.jit(blur_stage)(
            {
                "image": jnp.asarray(
                    rng.integers(0, 256, size=(2, 12, 12, 3), dtype=np.uint8)
                ),
                "label": jnp.array([0, 1], dtype=jnp.int32),
                "global_record_index": jnp.array([0, 1], dtype=jnp.int32),
                "epoch": jnp.int32(0),
                "view": jnp.int32(0),
            },
            jax.random.key(9),
        )
        assert cj_batch["image"].shape == (2, 12, 12, 3)
        assert float(cj_batch["image"].min()) >= 0.0
        assert float(cj_batch["image"].max()) <= 1.0
        assert isinstance(GaussianBlur9x9Op(), GaussianBlur9x9Op)

    @pytest.mark.parametrize("mode", ["train", "eval"])
    def test_dinov2_device_stage_rejects_global_probs_not_matching_n_global_crops(
        self, mode: PipelineMode
    ) -> None:
        with pytest.raises(
            ValueError,
            match=r"global_blur_probs length \(2\) must match n_global_crops \(3\)",
        ):
            build_dinov2_device_stage(mode=mode, n_global_crops=3)
        with pytest.raises(
            ValueError,
            match=r"global_solarize_probs length \(2\) must match n_global_crops \(3\)",
        ):
            build_dinov2_device_stage(
                mode=mode, n_global_crops=3, global_blur_probs=(1.0, 0.1, 0.5)
            )
        with pytest.raises(
            ValueError,
            match=r"global_blur_probs length \(1\) must match n_global_crops \(2\)",
        ):
            build_dinov2_device_stage(mode=mode, global_blur_probs=(1.0,))

        stage = build_dinov2_device_stage(
            mode=mode,
            n_global_crops=3,
            global_blur_probs=(1.0, 0.1, 0.5),
            global_solarize_probs=(0.0, 0.2, 0.1),
        )
        if mode == "train":
            assert stage.is_stochastic
            (photometric,) = [
                op for op in stage.ops if isinstance(op, DINOv2PhotometricOp)
            ]
            assert photometric.global_blur_probs == (1.0, 0.1, 0.5)
            assert photometric.global_solarize_probs == (0.0, 0.2, 0.1)
        else:
            assert not stage.is_stochastic

    def test_dinov2_train_stage_scales_carried_local_crops_without_n_local_crops(
        self,
    ) -> None:
        stage = build_dinov2_device_stage(
            mode="train",
            n_local_crops=0,
            normalize_image=False,
            permute_image=False,
            grayscale_prob=0.0,
            global_blur_probs=(0.0,),
            local_blur_prob=0.0,
            global_solarize_probs=(0.0,),
            local_solarize_prob=0.0,
            color_jitter={"probability": 0.0},
            n_global_crops=1,
        )
        batch = {
            "global_crops": jnp.full((2, 1, 8, 8, 3), 128, dtype=jnp.uint8),
            "local_crops": jnp.full((2, 2, 4, 4, 3), 128, dtype=jnp.uint8),
            "global_record_index": jnp.array([0, 1], dtype=jnp.int32),
            "epoch": jnp.int32(0),
            "view": jnp.int32(0),
        }
        out = jax.jit(stage)(batch, jax.random.key(3))
        for key in ("global_crops", "local_crops"):
            assert out[key].dtype == jnp.float32
            np.testing.assert_allclose(
                np.asarray(out[key]), 128.0 / 255.0, rtol=0, atol=1e-6
            )


class TestHostCropsAndResize:
    def test_resize_short_side_and_center_crop(self) -> None:
        square = np.zeros((32, 32, 3), dtype=np.uint8)
        res_sq, scale_sq = resize_short_side_uint8(square, 64)
        assert res_sq.shape == (64, 64, 3)
        assert scale_sq == pytest.approx(2.0)

        rect = np.zeros((100, 200, 3), dtype=np.uint8)
        res_rect, scale_rect = resize_short_side_uint8(rect, 50)
        assert res_rect.shape == (50, 100, 3)
        assert scale_rect == pytest.approx(0.5)

        marker = np.zeros((10, 10, 3), dtype=np.uint8)
        marker[5, 5, 0] = 255
        cropped = center_crop_uint8(marker, 4)
        assert cropped.shape == (4, 4, 3)
        assert int(cropped[2, 2, 0]) == 255

        direct = resize_rgb_uint8(rect, 16, interpolation="bicubic")
        assert direct.shape == (16, 16, 3)
        assert direct.dtype == np.uint8

    def test_eval_crop_and_eval_view_transforms(self) -> None:
        image = np.zeros((100, 120, 3), dtype=np.uint8)
        eval_crop = EvalCropTransform(image_size=32, val_resize_size=40)
        out = eval_crop({"image": image}, rng=None)
        assert out["image"].shape == (32, 32, 3)
        assert out["image"].dtype == np.uint8

        multi = EvalViewTransform(
            image_size=32,
            mode="multi_crop",
            resize_size=40,
            num_crops=5,
            include_flip=True,
        )
        out_multi = multi({"image": image}, rng=None)
        assert out_multi["image"].shape == (10, 32, 32, 3)
        assert out_multi["image"].dtype == np.uint8
