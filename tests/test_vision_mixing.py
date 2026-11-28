"""Tests for pure-JAX RandomErasing, label preparation, and scoped Mixup/CutMix."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from justdata.jax.mixing import smooth_labels
from justdata.jax.prng import fold_sample_keys
from justdata.jax.stages import DeviceStage
from justdata.vision.device.mixing import (
    MixupCutMixOp,
    PrepareLabelsOp,
    RandomErasingOp,
    random_erasing_batch,
)
from justdata.vision.device.normalize import permute_nhwc_to_nchw
from justdata.vision.device.pipelines import build_classification_device_stage

REPO_ROOT = Path(__file__).resolve().parents[1]
COLLECTIVE_HLO_OPS = (
    "all-gather",
    "all-reduce",
    "collective-permute",
    "all-to-all",
    "reduce-scatter",
)


def _assert_zero_collectives(hlo_text: str, label: str) -> None:
    found = [op for op in COLLECTIVE_HLO_OPS if op in hlo_text]
    assert not found, f"{label} emitted cross-device collectives: {found}"


def _require_4_devices(test_name: str) -> bool:
    """Return True if 4+ JAX devices are live; otherwise re-run this test in a 4-device subprocess."""
    if len(jax.devices()) >= 4:
        return True
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", f"{__file__}::{test_name}"],
        cwd=os.fspath(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return False


class TestRandomErasing:
    @pytest.mark.parametrize("channels", [1, 3, 7])
    @pytest.mark.parametrize("dtype", [jnp.uint8, jnp.float32])
    def test_erasing_shares_spatial_mask_across_channels(
        self, channels: int, dtype: Any
    ) -> None:
        mono_np = (np.arange(1, 1 + 4 * 13 * 17) % 253 + 1).reshape(4, 13, 17, 1)
        mono = jnp.asarray(mono_np, dtype=dtype)
        images = jnp.repeat(mono, channels, axis=-1)
        key = jax.random.key(13)

        for prob in (0.0, 0.5, 1.0):
            expected = jnp.repeat(
                random_erasing_batch(mono, key, prob=prob), channels, axis=-1
            )
            actual = random_erasing_batch(images, key, prob=prob)
            assert actual.shape == images.shape
            assert actual.dtype == dtype
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_nhwc_and_nchw_layouts_match_bit_identically(self) -> None:
        rng = np.random.default_rng(7)
        nhwc = jnp.asarray(
            rng.uniform(-1.0, 2.0, size=(6, 16, 20, 3)), dtype=jnp.float32
        )
        nchw = permute_nhwc_to_nchw(nhwc)
        keys = fold_sample_keys(
            jax.random.key(5), 0, 0, jnp.arange(6, dtype=jnp.int32), op_index=0
        )

        op_nhwc = RandomErasingOp(prob=1.0, replace=-0.5, channels_first=False)
        op_nchw = RandomErasingOp(prob=1.0, replace=-0.5, channels_first=True)

        out_nhwc = jax.jit(op_nhwc)({"image": nhwc}, keys)["image"]
        out_nchw = jax.jit(op_nchw)({"image": nchw}, keys)["image"]

        np.testing.assert_array_equal(
            np.asarray(permute_nhwc_to_nchw(out_nhwc)),
            np.asarray(out_nchw),
        )
        # Verify erasing actually modified pixels to the replace fill value.
        assert np.any(np.asarray(out_nchw) == np.float32(-0.5))

    def test_respects_padding_mask_and_requires_key(self) -> None:
        images = jnp.ones((4, 12, 12, 3), dtype=jnp.float32) * 3.0
        mask = jnp.array([True, False, True, False], dtype=jnp.bool_)
        op = RandomErasingOp(prob=1.0, replace=0.0)

        with pytest.raises(ValueError, match="PRNG key"):
            op({"image": images, "padding_mask": mask}, key=None)

        out = op({"image": images, "padding_mask": mask}, key=jax.random.key(99))
        out_np = np.asarray(out["image"])
        # Valid rows had a patch erased; padded rows are bit-exact unchanged.
        assert np.any(out_np[0] == 0.0)
        assert np.any(out_np[2] == 0.0)
        np.testing.assert_array_equal(out_np[1], np.asarray(images[1]))
        np.testing.assert_array_equal(out_np[3], np.asarray(images[3]))


class TestPrepareLabelsAndSmoothLabels:
    def test_smooth_labels_and_prepare_labels_single_label(self) -> None:
        labels = jnp.array([0, 2, 4, 1], dtype=jnp.int32)
        mask = jnp.array([True, True, True, False], dtype=jnp.bool_)

        # Analytical label smoothing parity
        smoothed = smooth_labels(labels[:3], num_classes=5, label_smoothing=0.1)
        expected = np.full((3, 5), 0.1 / 5.0, dtype=np.float32)
        for row, cls_idx in enumerate((0, 2, 4)):
            expected[row, cls_idx] += 0.9
        np.testing.assert_allclose(np.asarray(smoothed), expected, atol=1e-6)
        np.testing.assert_allclose(
            np.asarray(smoothed).sum(axis=-1), np.ones(3), atol=1e-6
        )

        # PrepareLabelsOp preserves hard_label in metadata and zeros padded rows
        op = PrepareLabelsOp(
            num_classes=5,
            one_hot_labels=True,
            label_smoothing=0.1,
            keep_hard_label_in_metadata=True,
        )
        out = op(
            {
                "label": labels,
                "padding_mask": mask,
                "metadata": {"camera_id": jnp.array([10, 11, 12, 0], dtype=jnp.int32)},
            }
        )
        assert out["label"].shape == (4, 5)
        assert out["label"].dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(out["label"][:3]), expected, atol=1e-6)
        np.testing.assert_array_equal(
            np.asarray(out["label"][3]), np.zeros(5, dtype=np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(out["metadata"]["hard_label"]), np.array([0, 2, 4, 1])
        )
        np.testing.assert_array_equal(
            np.asarray(out["metadata"]["camera_id"]), np.array([10, 11, 12, 0])
        )

    def test_prepare_labels_sparse_identity_and_multi_label_modes(self) -> None:
        labels = jnp.array([1, 3], dtype=jnp.int32)
        op_keep = PrepareLabelsOp(
            num_classes=None,
            one_hot_labels=False,
            label_smoothing=0.0,
            bce_target=False,
            keep_hard_label_in_metadata=True,
        )
        out_keep = op_keep({"label": labels})
        np.testing.assert_array_equal(np.asarray(out_keep["label"]), np.array([1, 3]))
        np.testing.assert_array_equal(
            np.asarray(out_keep["metadata"]["hard_label"]), np.array([1, 3])
        )

        # Multi-label & event_frames cast to float32 without applying label smoothing
        ml = jnp.array([[1, 0, 1], [0, 1, 0]], dtype=jnp.int32)
        op_ml = PrepareLabelsOp(
            one_hot_labels=True,
            label_smoothing=0.2,
            label_mode="multi_label",
            keep_hard_label_in_metadata=True,
        )
        out_ml = op_ml({"label": ml})
        assert out_ml["label"].dtype == jnp.float32
        np.testing.assert_array_equal(
            np.asarray(out_ml["label"]), ml.astype(np.float32)
        )
        assert "metadata" not in out_ml

        with pytest.raises(ValueError, match="num_classes"):
            PrepareLabelsOp(num_classes=None, one_hot_labels=True)


class TestMixupCutMixOp:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mixup_alpha": 0.8, "cutmix_alpha": 0.0},
            {"mixup_alpha": 0.0, "cutmix_alpha": 1.0},
            {"mixup_alpha": 0.8, "cutmix_alpha": 1.0, "switch_prob": 0.5},
            {"mixup_alpha": 0.8, "cutmix_alpha": 1.0, "mix_prob": 0.0},
            {"mixup_alpha": 0.2, "cutmix_alpha": 1.0, "bce_target": True},
            {"mixup_alpha": 0.0, "cutmix_alpha": 0.0},
        ],
    )
    def test_layouts_modes_and_exact_equivalence_nhwc_vs_nchw(
        self, kwargs: dict[str, Any]
    ) -> None:
        rng = np.random.default_rng(17)
        # Include square 3x3 spatial shape to verify unambiguous explicit layout handling.
        nhwc = jnp.asarray(rng.uniform(-1.0, 1.0, size=(8, 3, 3, 3)), dtype=jnp.float32)
        labels = jnp.array([0, 1, 2, 3, 4, 0, 1, 2], dtype=jnp.int32)
        key = jax.random.key(21)

        op_nhwc = MixupCutMixOp(
            num_classes=5,
            label_smoothing=0.1,
            channels_first=False,
            mixing_scope="per_device",
            data_shards=2,
            **kwargs,
        )
        op_nchw = MixupCutMixOp(
            num_classes=5,
            label_smoothing=0.1,
            channels_first=True,
            mixing_scope="per_device",
            data_shards=2,
            **kwargs,
        )

        out_nhwc = jax.jit(op_nhwc)({"image": nhwc, "label": labels}, key)
        out_nchw = jax.jit(op_nchw)(
            {"image": permute_nhwc_to_nchw(nhwc), "label": labels}, key
        )

        np.testing.assert_array_equal(
            np.asarray(out_nchw["image"]),
            np.asarray(permute_nhwc_to_nchw(out_nhwc["image"])),
        )
        np.testing.assert_array_equal(
            np.asarray(out_nchw["label"]), np.asarray(out_nhwc["label"])
        )
        assert out_nhwc["label"].shape == (8, 5)
        assert out_nhwc["label"].dtype == jnp.float32

        if kwargs.get("bce_target", False):
            # BCE union targets equal max(y_i, y_partner) -> max value <= 1.0, >= 0.0,
            # and for mixed rows with distinct partners sum exceeds 1.0.
            lbl_np = np.asarray(out_nhwc["label"])
            assert np.all(lbl_np >= 0.0) and np.all(lbl_np <= 1.0)
            assert np.any(lbl_np.sum(axis=-1) > 1.0)
        else:
            np.testing.assert_allclose(
                np.asarray(out_nhwc["label"]).sum(axis=-1), np.ones(8), atol=1e-5
            )

    def test_cutmix_exact_pixel_area_matches_label_weights(self) -> None:
        # Each sample i is filled with constant value i; each class is unique one-hot.
        b, h, w, c = 8, 64, 64, 3
        vals = jnp.arange(b, dtype=jnp.float32)[:, None, None, None]
        images = jnp.broadcast_to(vals, (b, h, w, c))
        labels = jnp.arange(b, dtype=jnp.int32)

        op = MixupCutMixOp(
            mixup_alpha=0.0,
            cutmix_alpha=1.0,
            mix_prob=1.0,
            label_smoothing=0.0,
            bce_target=False,
            num_classes=b,
            mixing_scope="global",
        )
        out = jax.jit(op)({"image": images, "label": labels}, jax.random.key(42))
        mixed_imgs = np.asarray(out["image"])
        mixed_lbls = np.asarray(out["label"])

        for i in range(b):
            own_fraction = np.mean(mixed_imgs[i, :, :, 0] == float(i))
            np.testing.assert_allclose(mixed_lbls[i, i], own_fraction, atol=1e-6)
            np.testing.assert_allclose(mixed_lbls[i].sum(), 1.0, atol=1e-6)

    @pytest.mark.parametrize("label_mode", ["multi_label", "event_frames"])
    def test_multi_label_and_event_frames_modes(self, label_mode: str) -> None:
        b = 4
        images = jnp.arange(b * 8 * 8 * 3, dtype=jnp.float32).reshape(b, 8, 8, 3)
        if label_mode == "multi_label":
            labels = jnp.array(
                [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=jnp.float32,
            )
        else:
            # Rank-3 [B, T, C] event frames
            labels = jnp.broadcast_to(
                jnp.eye(4, 3, dtype=jnp.float32)[:, None, :], (b, 5, 3)
            )

        # label_smoothing must be ignored for multi_label and event_frames
        op_no_mix = MixupCutMixOp(
            mixup_alpha=0.8,
            cutmix_alpha=0.0,
            mix_prob=0.0,
            label_smoothing=0.2,
            label_mode=label_mode,  # type: ignore[arg-type]
            num_classes=None,
            mixing_scope="global",
        )
        unmixed = op_no_mix({"image": images, "label": labels}, jax.random.key(3))
        np.testing.assert_array_equal(np.asarray(unmixed["label"]), np.asarray(labels))

        op_bce = MixupCutMixOp(
            mixup_alpha=0.8,
            cutmix_alpha=0.0,
            mix_prob=1.0,
            bce_target=True,
            label_mode=label_mode,  # type: ignore[arg-type]
            num_classes=None,
            mixing_scope="global",
        )
        mixed = op_bce({"image": images, "label": labels}, jax.random.key(3))
        assert mixed["label"].shape == labels.shape
        # BCE union of binary labels produces only 0.0 or 1.0 entries
        unique_vals = set(np.unique(np.asarray(mixed["label"])).tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_padding_mask_partner_isolation_and_0_1_valid_row_fallback(self) -> None:
        # 4 shards of B_local=4:
        # shard 0: 4 valid, shard 1: 2 valid + 2 padded (sentinel 1e6 / NaN),
        # shard 2: 1 valid (identity), shard 3: 0 valid (identity, zero NaNs).
        mask_np = np.array(
            [
                True,
                True,
                True,
                True,
                True,
                False,
                True,
                False,
                False,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
            ],
            dtype=bool,
        )
        rng = np.random.default_rng(101)
        imgs_np = rng.uniform(-1.0, 1.0, size=(16, 8, 8, 3)).astype(np.float32)
        imgs_np[~mask_np] = 1e6
        sparse_lbl_np = np.arange(16, dtype=np.int32) % 5
        dense_lbl_np = np.eye(5, dtype=np.float32)[sparse_lbl_np]
        dense_lbl_np[~mask_np] = 0.0

        op = MixupCutMixOp(
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            mix_prob=1.0,
            switch_prob=0.5,
            label_smoothing=0.0,
            num_classes=5,
            mixing_scope="per_device",
            data_shards=4,
        )
        run_fn = jax.jit(op)
        key = jax.random.key(77)

        # Dense labels: padded rows & 0/1-valid shards stay bit-exact identical
        batch_dense = {
            "image": jnp.asarray(imgs_np),
            "label": jnp.asarray(dense_lbl_np),
            "padding_mask": jnp.asarray(mask_np),
            "epoch": jnp.int32(0),
            "view": jnp.int32(0),
            "batch_index": jnp.int32(1),
        }
        out_dense = run_fn(batch_dense, key)
        out_img = np.asarray(out_dense["image"])
        out_lbl = np.asarray(out_dense["label"])

        assert not np.any(np.isnan(out_img))
        assert not np.any(np.isnan(out_lbl))
        # Shard 1: valid rows 4 and 6 mixed strictly with each other (no 1e6 leak)
        assert np.all(np.abs(out_img[4]) < 10.0)
        assert np.all(np.abs(out_img[6]) < 10.0)
        assert out_img[5].tobytes() == imgs_np[5].tobytes()
        assert out_img[7].tobytes() == imgs_np[7].tobytes()
        # Shard 2 (1 valid) & Shard 3 (0 valid): bit-exact identity
        assert out_img[8:12].tobytes() == imgs_np[8:12].tobytes()
        assert out_lbl[8:12].tobytes() == dense_lbl_np[8:12].tobytes()
        assert out_img[12:16].tobytes() == imgs_np[12:16].tobytes()
        assert out_lbl[12:16].tobytes() == dense_lbl_np[12:16].tobytes()

        # Sparse labels: padded rows zeroed; shard 2 valid row 9 gets exact one-hot
        batch_sparse = dict(batch_dense, label=jnp.asarray(sparse_lbl_np))
        out_sparse = run_fn(batch_sparse, key)
        out_s_lbl = np.asarray(out_sparse["label"])
        np.testing.assert_array_equal(out_s_lbl[~mask_np], 0.0)
        np.testing.assert_array_equal(out_s_lbl[9], dense_lbl_np[9])

        # NaNs in padded image rows must NEVER contaminate valid rows
        nan_imgs = imgs_np.copy()
        nan_imgs[~mask_np] = np.nan
        out_nan = run_fn(dict(batch_dense, image=jnp.asarray(nan_imgs)), key)
        assert not np.any(np.isnan(np.asarray(out_nan["image"])[mask_np]))
        assert not np.any(np.isnan(np.asarray(out_nan["label"])[mask_np]))

    def test_keep_hard_label_in_metadata_preserves_original_sparse_labels(self) -> None:
        rng = np.random.default_rng(23)
        images = jnp.asarray(
            rng.uniform(-1.0, 1.0, size=(4, 8, 8, 3)), dtype=jnp.float32
        )
        labels = jnp.array([0, 2, 4, 1], dtype=jnp.int32)
        cam_ids = jnp.array([10, 11, 12, 13], dtype=jnp.int32)
        key = jax.random.key(31)

        op_keep = MixupCutMixOp(
            mixup_alpha=0.8,
            cutmix_alpha=0.0,
            mix_prob=1.0,
            num_classes=5,
            mixing_scope="per_device",
            data_shards=2,
            keep_hard_label_in_metadata=True,
        )
        out_keep = jax.jit(op_keep)(
            {"image": images, "label": labels, "metadata": {"camera_id": cam_ids}},
            key,
        )
        assert out_keep["label"].shape == (4, 5)
        np.testing.assert_array_equal(
            np.asarray(out_keep["metadata"]["hard_label"]),
            np.array([0, 2, 4, 1], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            np.asarray(out_keep["metadata"]["camera_id"]),
            np.asarray(cam_ids),
        )

        op_drop = MixupCutMixOp(
            mixup_alpha=0.8,
            cutmix_alpha=0.0,
            mix_prob=1.0,
            num_classes=5,
            mixing_scope="per_device",
            data_shards=2,
            keep_hard_label_in_metadata=False,
        )
        out_drop = jax.jit(op_drop)({"image": images, "label": labels}, key)
        assert "metadata" not in out_drop


def test_4_device_compiled_hlo_zero_collectives_for_vision_mixing() -> None:
    """Verify MixupCutMixOp and full classification DeviceStage emit zero HLO collectives on 4 devices."""
    if not _require_4_devices(
        "test_4_device_compiled_hlo_zero_collectives_for_vision_mixing"
    ):
        return

    devices = np.array(jax.devices()[:4])
    mesh_1d = Mesh(devices, ("data",))
    sharded_1d = NamedSharding(mesh_1d, P("data"))
    replicated_1d = NamedSharding(mesh_1d, P())

    rng = np.random.default_rng(123)
    images_u8 = rng.integers(0, 256, size=(16, 16, 16, 3), dtype=np.uint8)
    labels_i32 = (np.arange(16) % 5).astype(np.int32)
    mask_np = np.array(
        [
            True,
            True,
            True,
            True,
            True,
            False,
            True,
            False,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
        ],
        dtype=bool,
    )
    rec_idx = np.where(mask_np, np.arange(16, dtype=np.int32), -1).astype(np.int32)

    batch_1d = {
        "image": jax.device_put(jnp.asarray(images_u8), sharded_1d),
        "label": jax.device_put(jnp.asarray(labels_i32), sharded_1d),
        "padding_mask": jax.device_put(jnp.asarray(mask_np), sharded_1d),
        "global_record_index": jax.device_put(jnp.asarray(rec_idx), sharded_1d),
        "epoch": jax.device_put(jnp.int32(1), replicated_1d),
        "view": jax.device_put(jnp.int32(0), replicated_1d),
        "batch_index": jax.device_put(jnp.int32(2), replicated_1d),
    }
    key_1d = jax.device_put(jax.random.key(55), replicated_1d)

    # Full classification DeviceStage: scale -> norm -> NCHW -> RandomErasing -> MixupCutMix (per_device)
    stage_1d: DeviceStage = build_classification_device_stage(
        mode="train",
        mixing_scope="per_device",
        data_shards=4,
        normalize_image=True,
        permute_image=True,
        random_erasing_prob=0.25,
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        mix_prob=1.0,
        switch_prob=0.5,
        label_smoothing=0.1,
        bce_target=False,
        num_classes=5,
    )
    compiled_1d = jax.jit(stage_1d).lower(batch_1d, key_1d).compile()
    _assert_zero_collectives(
        compiled_1d.as_text(),
        "classification DeviceStage (RandomErasing + MixupCutMix per_device) on 1D D=4 mesh",
    )
    out_1d = compiled_1d(batch_1d, key_1d)
    assert out_1d["image"].shape == (16, 3, 16, 16)
    assert out_1d["label"].shape == (16, 5)
    assert not np.any(np.isnan(np.asarray(out_1d["image"])))
    assert not np.any(np.isnan(np.asarray(out_1d["label"])))
    # Padded rows have zeroed labels
    np.testing.assert_array_equal(np.asarray(out_1d["label"])[~mask_np], 0.0)

    # Also verify BCE target + 2D (dp=2, mp=2) mesh emits zero collectives
    mesh_2d = Mesh(devices.reshape(2, 2), ("dp", "mp"))
    sharded_2d = NamedSharding(mesh_2d, P("dp"))
    replicated_2d = NamedSharding(mesh_2d, P())
    batch_2d = {
        "image": jax.device_put(jnp.asarray(images_u8), sharded_2d),
        "label": jax.device_put(jnp.asarray(labels_i32), sharded_2d),
        "padding_mask": jax.device_put(jnp.asarray(mask_np), sharded_2d),
        "global_record_index": jax.device_put(jnp.asarray(rec_idx), sharded_2d),
        "epoch": jax.device_put(jnp.int32(1), replicated_2d),
        "view": jax.device_put(jnp.int32(0), replicated_2d),
        "batch_index": jax.device_put(jnp.int32(2), replicated_2d),
    }
    key_2d = jax.device_put(jax.random.key(55), replicated_2d)

    stage_2d = build_classification_device_stage(
        mode="train",
        mixing_scope="per_device",
        data_shards=2,
        normalize_image=True,
        permute_image=True,
        random_erasing_prob=0.25,
        mixup_alpha=0.2,
        cutmix_alpha=1.0,
        bce_target=True,
        num_classes=5,
    )
    compiled_2d = jax.jit(stage_2d).lower(batch_2d, key_2d).compile()
    _assert_zero_collectives(
        compiled_2d.as_text(),
        "classification DeviceStage (BCE MixupCutMix per_device) on 2D (dp=2, mp=2) mesh",
    )
    out_2d = compiled_2d(batch_2d, key_2d)
    assert out_2d["image"].shape == (16, 3, 16, 16)
    assert out_2d["label"].shape == (16, 5)
    np.testing.assert_array_equal(np.asarray(out_2d["label"])[~mask_np], 0.0)
