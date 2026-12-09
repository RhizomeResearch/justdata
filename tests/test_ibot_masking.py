"""Tests for pure-JAX DINOv2 / iBOT rectangular block masking and spec integration."""

from __future__ import annotations

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
import xylax
from xylax.core.specs import LoaderOptions, TopologySpec
import xylax.vision  # noqa: F401
from xylax.vision import IBOTMaskingConfig, VisionDINOv2Spec
from xylax.vision.device.masking import (
    IBOTBlockMaskOp,
    compute_ibot_mask_weights,
    sample_ibot_block_mask,
    sample_ibot_block_masks_batch,
)


class TestIBOTMaskingValidation:
    def test_patch_alignment_only_applies_to_active_local_crops(self):
        preset = VisionDINOv2Spec.from_preset("ibot_vitb16")
        with pytest.raises(ValueError, match="local_crop_size must be divisible"):
            preset.replace(local_crop_size=98)
        assert preset.replace(n_local_crops=0, local_crop_size=98).n_local_crops == 0

    def test_config_roundtrip_and_invalid_bounds(self) -> None:
        cfg = IBOTMaskingConfig()
        assert IBOTMaskingConfig.from_json(cfg.to_json()) == cfg
        assert IBOTMaskingConfig.from_dict(cfg.to_dict()) == cfg

        with pytest.raises(ValueError, match="patch_size"):
            IBOTMaskingConfig(patch_size=0)
        with pytest.raises(ValueError, match="mask_probability"):
            IBOTMaskingConfig(mask_probability=1.2)
        with pytest.raises(ValueError, match="mask_ratio_min_max"):
            IBOTMaskingConfig(mask_ratio_min_max=(0.6, 0.2))
        with pytest.raises(ValueError, match="min_num_patches"):
            IBOTMaskingConfig(min_num_patches=0)
        with pytest.raises(ValueError, match="max_num_patches"):
            IBOTMaskingConfig(min_num_patches=8, max_num_patches=4)
        with pytest.raises(ValueError, match="min_aspect"):
            IBOTMaskingConfig(min_aspect=0.0)
        with pytest.raises(ValueError, match="min_aspect"):
            IBOTMaskingConfig(min_aspect=1.5, max_aspect=None)
        with pytest.raises(ValueError, match="max_aspect"):
            IBOTMaskingConfig(min_aspect=0.5, max_aspect=0.4)

    def test_dinov2_spec_validates_patch_grid_constraints(self) -> None:
        with pytest.raises(ValueError, match="divisible by ibot_masking.patch_size"):
            VisionDINOv2Spec(global_crop_size=32, ibot_masking=IBOTMaskingConfig(14))
        with pytest.raises(ValueError, match="must be >= 2"):
            VisionDINOv2Spec(global_crop_size=14, ibot_masking=IBOTMaskingConfig(14))
        with pytest.raises(ValueError, match="largest strict sub-block"):
            VisionDINOv2Spec(
                global_crop_size=28,
                ibot_masking=IBOTMaskingConfig(patch_size=14, min_num_patches=4),
            )
        with pytest.raises(ValueError, match="exceeds total patches"):
            VisionDINOv2Spec(
                global_crop_size=56,
                ibot_masking=IBOTMaskingConfig(patch_size=14, max_num_patches=20),
            )

        # Disabling iBOT masking lifts the patch divisibility requirement.
        no_ibot = VisionDINOv2Spec(
            global_crop_size=32, local_crop_size=16, ibot_masking=None
        )
        assert no_ibot.ibot_masking is None
        plan = no_ibot.compile("train")
        assert "ibot_masks" not in plan.device_schema
        assert "ibot_mask_weights" not in plan.device_schema


class TestIBOTBlockMaskKernels:
    def test_zero_target_produces_empty_mask(self) -> None:
        mask = np.asarray(
            jax.jit(lambda k: sample_ibot_block_mask(k, (16, 16), 0))(jax.random.key(0))
        )
        assert mask.shape == (16, 16)
        assert mask.dtype == np.bool_
        assert not mask.any()

    @pytest.mark.parametrize(
        ("grid_size", "target"),
        [((14, 14), 70), ((16, 16), 100), ((37, 37), 500)],
    )
    def test_single_mask_hits_target_and_respects_bounds(
        self, grid_size: tuple[int, int], target: int
    ) -> None:
        fn = jax.jit(
            lambda k: sample_ibot_block_mask(
                k, grid_size, target, min_num_patches=4, min_aspect=0.3
            )
        )
        keys = jax.random.split(jax.random.key(11), 24)
        masks = np.asarray(jax.vmap(fn)(keys))
        assert masks.shape == (24, *grid_size)
        assert masks.dtype == np.bool_

        counts = masks.sum(axis=(1, 2))
        assert np.all(counts <= target)
        assert np.all(counts >= target - 4)
        assert float(np.mean(target - counts)) < 1.0

        # Deterministic for the same key and distinct across different keys.
        np.testing.assert_array_equal(np.asarray(fn(keys[0])), masks[0])
        assert not np.array_equal(masks[0], masks[1])

    def test_small_max_num_patches_scales_proposals_and_reaches_target(self) -> None:
        mask = np.asarray(
            jax.jit(
                lambda k: sample_ibot_block_mask(
                    k, (16, 16), 64, min_num_patches=4, max_num_patches=4
                )
            )(jax.random.key(3))
        )
        count = int(mask.sum())
        assert 56 <= count <= 64

    def test_compute_ibot_mask_weights_normalizes_per_crop(self) -> None:
        masks = np.zeros((2, 2, 4, 4), dtype=bool)
        masks[0, 0, :2, :2] = True  # 4 masked patches
        masks[0, 1, 0, :3] = True  # 3 masked patches
        # masks[1, 0] empty, masks[1, 1] 1 masked patch
        masks[1, 1, 3, 3] = True

        weights = np.asarray(compute_ibot_mask_weights(jax.numpy.asarray(masks)))
        assert weights.dtype == np.float32
        assert weights.shape == masks.shape
        np.testing.assert_allclose(weights[0, 0].sum(), 1.0, atol=1e-6)
        np.testing.assert_allclose(weights[0, 1].sum(), 1.0, atol=1e-6)
        np.testing.assert_allclose(weights[1, 0].sum(), 0.0, atol=1e-6)
        np.testing.assert_allclose(weights[1, 1].sum(), 1.0, atol=1e-6)
        np.testing.assert_array_equal(weights[~masks], 0.0)
        np.testing.assert_allclose(weights[0, 0][masks[0, 0]], 0.25, atol=1e-6)

    def test_stratified_batch_counts_ratios_and_padding_mask_safety(self) -> None:
        # 16 samples * 2 global crops = 32 crops -> 16 masked, stratified over [0.1, 0.5].
        masks = np.asarray(
            jax.jit(
                lambda k: sample_ibot_block_masks_batch(
                    k,
                    batch_size=16,
                    n_global_crops=2,
                    grid_size=(16, 16),
                    mask_probability=0.5,
                    mask_ratio_min_max=(0.1, 0.5),
                )
            )(jax.random.key(21))
        )
        assert masks.shape == (16, 2, 16, 16)
        counts = masks.sum(axis=(2, 3)).reshape(-1)
        masked_counts = counts[counts > 0]
        assert len(masked_counts) == 16
        ratios = np.sort(masked_counts / 256.0)
        # Stratified draws cover both low and high ends of [0.1, 0.5].
        assert ratios[0] < 0.16
        assert ratios[-1] > 0.44
        assert np.all(ratios <= 0.5 + 1e-6)

        # Padding-mask safety: padded rows stay all-False and never steal masked slots.
        padding = jax.numpy.asarray([True, True, False, False], dtype=jax.numpy.bool_)
        padded_masks = np.asarray(
            jax.jit(
                lambda k, pm: sample_ibot_block_masks_batch(
                    k,
                    batch_size=4,
                    n_global_crops=2,
                    grid_size=(16, 16),
                    mask_probability=0.5,
                    mask_ratio_min_max=(0.1, 0.5),
                    padding_mask=pm,
                )
            )(jax.random.key(22), padding)
        )
        assert not padded_masks[2:].any()
        valid_masked = int((padded_masks[:2].sum(axis=(2, 3)) > 0).sum())
        assert valid_masked == 2  # 4 valid crops * 0.5

        # Single valid row still masks 1 of its 2 global crops; all-False produces zeros.
        one_valid = jax.numpy.asarray(
            [True, False, False, False], dtype=jax.numpy.bool_
        )
        one_masks = np.asarray(
            jax.jit(
                lambda k, pm: sample_ibot_block_masks_batch(
                    k, 4, 2, (16, 16), mask_probability=0.5, padding_mask=pm
                )
            )(jax.random.key(23), one_valid)
        )
        assert not one_masks[1:].any()
        assert int((one_masks[0].sum(axis=(1, 2)) > 0).sum()) == 1

        none_valid = jax.numpy.zeros((4,), dtype=jax.numpy.bool_)
        zero_masks = np.asarray(
            jax.jit(
                lambda k, pm: sample_ibot_block_masks_batch(
                    k, 4, 2, (16, 16), mask_probability=0.5, padding_mask=pm
                )
            )(jax.random.key(24), none_valid)
        )
        assert not zero_masks.any()


class TestIBOTBlockMaskOpAndEndToEnd:
    def test_op_outputs_weights_opt_out_and_missing_key(self) -> None:
        op = IBOTBlockMaskOp(grid_size=(16, 16), data_shards=1)
        batch = {
            "global_crops": jax.numpy.zeros((4, 2, 3, 8, 8), dtype=jax.numpy.float32),
            "padding_mask": jax.numpy.asarray([True, True, True, False]),
            "epoch": jax.numpy.int32(0),
            "view": jax.numpy.int32(0),
            "batch_index": jax.numpy.int32(0),
        }
        out = jax.jit(op)(batch, jax.random.key(5))
        masks = np.asarray(out["ibot_masks"])
        weights = np.asarray(out["ibot_mask_weights"])
        assert masks.shape == (4, 2, 16, 16)
        assert masks.dtype == np.bool_
        assert weights.shape == (4, 2, 16, 16)
        assert weights.dtype == np.float32
        assert not masks[3].any()
        np.testing.assert_array_equal(weights[3], 0.0)
        assert int((masks[:3].sum(axis=(2, 3)) > 0).sum()) == 3  # 6 valid crops * 0.5

        # weights_key=None omits weights; missing global_crops passes through untouched.
        op_no_w = IBOTBlockMaskOp(grid_size=(16, 16), weights_key=None)
        out_no_w = jax.jit(op_no_w)(batch, jax.random.key(5))
        assert "ibot_masks" in out_no_w
        assert "ibot_mask_weights" not in out_no_w

        out_missing = op({"other": jax.numpy.ones((2,))}, jax.random.key(5))
        assert "ibot_masks" not in out_missing

    def test_per_device_sharding_matches_shard_local_execution(self) -> None:
        key = jax.random.key(19)
        local_batch = {
            "global_crops": jax.numpy.zeros((4, 2, 1, 1, 1), dtype=jax.numpy.float32),
            "padding_mask": jax.numpy.ones((4,), dtype=jax.numpy.bool_),
            "epoch": jax.numpy.int32(1),
            "view": jax.numpy.int32(0),
            "batch_index": jax.numpy.int32(3),
        }
        global_batch = {
            "global_crops": jax.numpy.zeros((16, 2, 1, 1, 1), dtype=jax.numpy.float32),
            "padding_mask": jax.numpy.ones((16,), dtype=jax.numpy.bool_),
            "epoch": jax.numpy.int32(1),
            "view": jax.numpy.int32(0),
            "batch_index": jax.numpy.int32(3),
        }
        op_1 = IBOTBlockMaskOp(
            grid_size=(4, 4), mixing_scope="per_device", data_shards=1
        )
        op_4 = IBOTBlockMaskOp(
            grid_size=(4, 4), mixing_scope="per_device", data_shards=4
        )
        out_1 = jax.jit(op_1)(local_batch, key)
        out_4 = jax.jit(op_4)(global_batch, key)

        # Shard 0 under data_shards=4 is bit-identical to standalone data_shards=1.
        np.testing.assert_array_equal(
            np.asarray(out_4["ibot_masks"][:4]), np.asarray(out_1["ibot_masks"])
        )
        np.testing.assert_allclose(
            np.asarray(out_4["ibot_mask_weights"][:4]),
            np.asarray(out_1["ibot_mask_weights"]),
            atol=1e-7,
        )
        # Distinct shards draw independent keys.
        assert not np.array_equal(
            np.asarray(out_4["ibot_masks"][:4]), np.asarray(out_4["ibot_masks"][4:8])
        )

        # Global scope differs from per_device when data_shards > 1.
        op_global = IBOTBlockMaskOp(
            grid_size=(4, 4), mixing_scope="global", data_shards=4
        )
        out_global = jax.jit(op_global)(global_batch, key)
        assert not np.array_equal(
            np.asarray(out_global["ibot_masks"]), np.asarray(out_4["ibot_masks"])
        )

        # Under a real 4-device Mesh, per_device executes cleanly on sharded batches.
        devices = jax.local_devices()
        if len(devices) >= 4:
            mesh = Mesh(np.array(devices[:4]), ("data",))
            data_sharding = NamedSharding(mesh, PartitionSpec("data"))
            rep_sharding = NamedSharding(mesh, PartitionSpec())
            sharded_batch = {
                "global_crops": jax.device_put(
                    global_batch["global_crops"], data_sharding
                ),
                "padding_mask": jax.device_put(
                    global_batch["padding_mask"], data_sharding
                ),
                "epoch": jax.device_put(global_batch["epoch"], rep_sharding),
                "view": jax.device_put(global_batch["view"], rep_sharding),
                "batch_index": jax.device_put(
                    global_batch["batch_index"], rep_sharding
                ),
            }
            out_sharded = jax.jit(op_4)(sharded_batch, key)
            np.testing.assert_array_equal(
                np.asarray(out_sharded["ibot_masks"]),
                np.asarray(out_4["ibot_masks"]),
            )

    def test_dinov2_preset_end_to_end_shapes_and_schemas(self) -> None:
        spec = VisionDINOv2Spec.from_preset("dinov2")
        plan = spec.compile("train")
        assert plan.device_schema["global_crops"].shape == (None, 2, 3, 224, 224)
        assert plan.device_schema["local_crops"].shape == (None, 8, 3, 98, 98)
        assert plan.device_schema["ibot_masks"].shape == (None, 2, 16, 16)
        assert plan.device_schema["ibot_masks"].dtype == "bool"
        assert plan.device_schema["ibot_mask_weights"].shape == (None, 2, 16, 16)
        assert plan.device_schema["ibot_mask_weights"].dtype == "float32"

        # Iterate a downsized preset: 56 px global crops give a 4x4 patch grid.
        small_spec = spec.replace(
            global_crop_size=56, local_crop_size=28, n_local_crops=2
        )
        rng = np.random.default_rng(7)
        records = tuple(
            {"image": rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)}
            for _ in range(3)
        )
        source = InMemoryRecordSource(records=records, name="dinov2-ibot-e2e")
        bundle = xylax.load(
            source,
            small_spec,
            loader_options=LoaderOptions(
                global_batch_size=4,
                mode="train",
                seed=0,
                num_workers=0,
                drop_remainder=False,
            ),
            topology=TopologySpec(),
        )
        # Jit the stage as a training loop would; eager dispatch compiles every primitive.
        with bundle.iter_device() as batches:
            batch = jax.jit(bundle.device_transform)(next(batches), bundle.run_key)
        assert batch["global_crops"].shape == (4, 2, 3, 56, 56)
        assert batch["local_crops"].shape == (4, 2, 3, 28, 28)
        assert batch["ibot_masks"].shape == (4, 2, 4, 4)
        assert batch["ibot_mask_weights"].shape == (4, 2, 4, 4)
        # 4th row is padded (only 3 real records).
        assert not np.asarray(batch["ibot_masks"][3]).any()
        np.testing.assert_array_equal(np.asarray(batch["ibot_mask_weights"][3]), 0.0)
        assert (
            int((np.asarray(batch["ibot_masks"][:3]).sum(axis=(2, 3)) > 0).sum()) == 3
        )
