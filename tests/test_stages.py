"""Host and device vision stage unit tests (decoding, eval views, normalization, layout)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xylax.jax.prefetch import compile_device_runner
from xylax.jax.stages import DeviceStage
from xylax.vision.device.normalize import (
    NormalizeImage,
    PermuteNHWCToNCHW,
    ScaleUint8ToFloat32,
)
from xylax.vision.host.crops import EvalViewTransform
from xylax.vision.host.decode import DecodeVisionImage
from xylax.vision.specs import EvalViewConfig


class TestV2VisionStages:
    def test_decode_vision_image_normalizes_layouts_and_channels(
        self, classification_sample
    ) -> None:
        op = DecodeVisionImage()
        assert op.is_stochastic is False

        # HWC RGB passthrough preserves other keys
        out_rgb = op(classification_sample)
        assert out_rgb["image"].shape == (32, 32, 3)
        assert out_rgb["image"].dtype == np.uint8
        assert out_rgb["label"] == classification_sample["label"]

        # 2D grayscale -> HWC RGB
        out_2d = op({"image": np.zeros((16, 20), dtype=np.uint8)})
        assert out_2d["image"].shape == (16, 20, 3)
        assert out_2d["image"].dtype == np.uint8

        # Single-channel HWC -> 3-channel RGB
        out_gray = op({"image": np.full((16, 20, 1), 7, dtype=np.uint8)})
        assert out_gray["image"].shape == (16, 20, 3)
        np.testing.assert_array_equal(out_gray["image"], 7)

        # CHW -> HWC
        out_chw = op({"image": np.zeros((3, 16, 20), dtype=np.uint8)})
        assert out_chw["image"].shape == (16, 20, 3)

        # RGBA -> RGB
        out_rgba = op({"image": np.zeros((16, 20, 4), dtype=np.uint8)})
        assert out_rgba["image"].shape == (16, 20, 3)

    def test_v2_eval_view_config_serialization_and_view_counts(self) -> None:
        cfg = EvalViewConfig(
            mode="multi_crop",
            resize_size=256,
            num_crops=5,
            include_flip=True,
            interpolation="bicubic",
        )
        assert cfg.effective_num_crops == 5
        assert cfg.num_views == 10
        assert cfg.is_multi_view is True
        assert EvalViewConfig.from_json(cfg.to_json()) == cfg

        single = EvalViewConfig(mode="center_crop", num_crops=5, include_flip=False)
        assert single.effective_num_crops == 1
        assert single.num_views == 1
        assert single.is_multi_view is False

    @pytest.mark.parametrize(
        ("mode", "num_crops", "include_flip", "expected_shape"),
        [
            ("center_crop", 1, False, (32, 32, 3)),
            ("resize_crop", 1, False, (32, 32, 3)),
            ("center_crop", 1, True, (2, 32, 32, 3)),
            ("multi_crop", 5, False, (5, 32, 32, 3)),
            ("multi_crop", 5, True, (10, 32, 32, 3)),
            ("multi_crop", 3, False, (3, 32, 32, 3)),
        ],
    )
    def test_v2_eval_view_transform_shapes_and_metadata(
        self,
        mode: str,
        num_crops: int,
        include_flip: bool,
        expected_shape: tuple[int, ...],
    ) -> None:
        cfg = EvalViewConfig(
            mode=mode,  # type: ignore[arg-type]
            resize_size=40,
            num_crops=num_crops,
            include_flip=include_flip,
        )
        transform = EvalViewTransform.from_config(cfg, image_size=32)
        image = np.arange(48 * 64 * 3, dtype=np.uint32).reshape(48, 64, 3) % 256
        out = transform({"image": image.astype(np.uint8)})
        assert out["image"].shape == expected_shape
        assert out["image"].dtype == np.uint8
        expected_v = cfg.num_views
        assert out["view_metadata"]["crop_box"].shape == (expected_v, 4)
        assert out["view_metadata"]["flip"].shape == (expected_v,)
        assert out["view_metadata"]["view_index"].tolist() == list(range(expected_v))

    def test_v2_device_normalize_and_permute_4d_and_5d(self) -> None:
        # Per-image channel standardization handles both varied and constant channels.
        rng = np.random.default_rng(7)
        varied = rng.integers(0, 256, size=(2, 16, 16, 3), dtype=np.uint8)
        constant = np.full((1, 16, 16, 3), 17, dtype=np.uint8)
        stage_per_img = jax.jit(
            DeviceStage(
                (
                    ScaleUint8ToFloat32(keys=("image",)),
                    NormalizeImage(normalization_mode="per_image", keys=("image",)),
                )
            )
        )
        out_varied = stage_per_img({"image": jnp.asarray(varied)})["image"]
        np.testing.assert_allclose(
            np.asarray(out_varied).mean(axis=(1, 2)), np.zeros((2, 3)), atol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(out_varied).std(axis=(1, 2)), np.ones((2, 3)), atol=1e-2
        )
        out_const = stage_per_img({"image": jnp.asarray(constant)})["image"]
        np.testing.assert_allclose(
            np.asarray(out_const), np.zeros((1, 16, 16, 3)), atol=1e-6
        )

        # 5D multi-crop mean_std + NHWC->NCHW.
        stage_5d = jax.jit(
            DeviceStage(
                (
                    ScaleUint8ToFloat32(keys=("image",)),
                    NormalizeImage(
                        normalization_mode="mean_std",
                        mean=(0.5, 0.5, 0.5),
                        std=(0.5, 0.5, 0.5),
                        keys=("image",),
                    ),
                    PermuteNHWCToNCHW(keys=("image",)),
                )
            )
        )
        multi = rng.integers(0, 256, size=(2, 5, 16, 16, 3), dtype=np.uint8)
        out_5d = stage_5d({"image": jnp.asarray(multi)})["image"]
        assert out_5d.shape == (2, 5, 3, 16, 16)
        assert out_5d.dtype == jnp.float32


# eq=True without frozen=True sets __hash__ to None, so instances are unhashable.
@dataclass
class _UnhashableAddOne:
    scope: str = "per_batch"
    is_stochastic: bool = False
    cutpoint: str | None = None

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        return {"x": batch["x"] + 1.0}


def test_jitted_deterministic_stage_accepts_unhashable_custom_op() -> None:
    stage = DeviceStage((_UnhashableAddOne(),))
    runner = compile_device_runner(stage, key=None, jit_compile=True)
    out = runner({"x": jnp.zeros((2,), dtype=jnp.float32)})
    np.testing.assert_array_equal(np.asarray(out["x"]), np.ones(2, dtype=np.float32))
