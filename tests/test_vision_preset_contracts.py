"""PRESET_REGISTRY contracts for built-in vision recipes."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from loader_harness import InMemoryRecordSource
import xylax
from xylax.core.registry import PRESET_REGISTRY
from xylax.core.specs import LoaderOptions, TopologySpec
import xylax.vision  # noqa: F401
from xylax.vision.specs import (
    IBOTMaskingConfig,
    VisionClassificationSpec,
    VisionDINOv2Spec,
)

EXPECTED_CONTRACTS = {
    "cifar10": {
        "image_size": 32,
        "train_image_size": None,
        "train_crop": "random_pad",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        "num_classes": 10,
    },
    "cifar100": {
        "image_size": 32,
        "train_image_size": None,
        "train_crop": "random_pad",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        "num_classes": 100,
    },
    "imagenet": {
        "image_size": 224,
        "train_image_size": None,
        "train_crop": "random_resized",
        "padding": 4,
        "val_resize_size": "auto",
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 1000,
    },
    "imagenet_resnet": {
        "image_size": 224,
        "train_image_size": None,
        "train_crop": "random_resized",
        "padding": 4,
        "val_resize_size": "auto",
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 1000,
    },
    "imagenet_a1": {
        "image_size": 224,
        "train_image_size": None,
        "train_crop": "random_resized",
        "padding": 4,
        "val_resize_size": 235,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 1000,
    },
    "imagenet_a2": {
        "image_size": 224,
        "train_image_size": None,
        "train_crop": "random_resized",
        "padding": 4,
        "val_resize_size": 235,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 1000,
    },
    "imagenet_a3": {
        "image_size": 224,
        "train_image_size": 160,
        "train_crop": "random_resized",
        "padding": 4,
        "val_resize_size": 235,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 1000,
    },
    "dinov2": {
        "image_size": 224,
        "train_image_size": None,
        "train_crop": "ssl_multi_crop",
        "padding": 4,
        "val_resize_size": "auto",
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 1000,
    },
    "wilds:camelyon17": {
        "image_size": 96,
        "train_image_size": None,
        "train_crop": "disabled",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 2,
    },
    "wilds:camelyon17_strong": {
        "image_size": 96,
        "train_image_size": None,
        "train_crop": "random_rot90_hflip",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 2,
    },
    "wilds:fmow": {
        "image_size": 224,
        "train_image_size": None,
        "train_crop": "disabled",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 62,
    },
    "wilds:fmow_strong": {
        "image_size": 224,
        "train_image_size": None,
        "train_crop": "resize_random_hflip",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 62,
    },
    "wilds:iwildcam": {
        "image_size": 448,
        "train_image_size": None,
        "train_crop": "disabled",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 182,
    },
    "wilds:iwildcam_strong": {
        "image_size": 448,
        "train_image_size": None,
        "train_crop": "resize_random_hflip",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 182,
    },
    "wilds:rxrx1": {
        "image_size": 256,
        "train_image_size": None,
        "train_crop": "random_rot90_hflip",
        "padding": 4,
        "val_resize_size": None,
        "normalization": "sample_std",
        "num_classes": 1139,
    },
    "wilds:rxrx1_strong": {
        "image_size": 256,
        "train_image_size": None,
        "train_crop": "random_rot90_hflip",
        "padding": 4,
        "val_resize_size": None,
        "normalization": "sample_std",
        "num_classes": 1139,
    },
}

V2_EXPECTED_CANONICAL_PRESETS = (
    "_default",
    "cifar",
    "cifar100",
    "imagenet_resnet",
    "imagenet_a1",
    "imagenet_a2",
    "imagenet_a3",
    "dinov2",
    "wilds:camelyon17",
    "wilds:fmow",
    "wilds:iwildcam",
    "wilds:rxrx1",
    "wilds:camelyon17_strong",
    "wilds:fmow_strong",
    "wilds:iwildcam_strong",
    "wilds:rxrx1_strong",
)

V2_EXPECTED_ALIASES = {
    "cifar10": "cifar",
    "imagenet": "_default",
}

# Frozen `preset_hash()` values: any change here is a preset contract change.
PINNED_PRESET_HASHES = {
    "acdc_semantic": "dcec991fc106af0cbd0f505130c75718d5aa4008f14bae1711dbbbeb4e889e90",
    "muses_semantic": "8e3c78f2b144b547bc9388a57af1fc541b65cc32dc5ab0119140be40188dcb13",
    "muses_panoptic": "708cc609af053f879a95c870322adf4b317ba6b728f3e15433c62cb767556d8c",
    "polypgen_semantic": "bcd54ba81d0d0028e9b3125bc2b095c6990b48f71d7915593d32f33d95043fe6",
    "real_iad_anomaly": "0db30ef0629de97cbf123aafb31eaf2465d8e80ae5b2c6f503846c90bf59c641",
    "_default": "90e551f20d642b7b5beb011c5b1823367d2d42c9c0735a7312670764557705fb",
    "ade20k_semantic": "2eabc0ac332d317a3468333a3308fc80f3c98a237a897a0a77644d8c13f7eb84",
    "cifar": "e02d93c166416aef23189ced1d670b7d2efb9edfb4b72882b32b05e1ac2071c4",
    "cifar100": "44b3fae5cf6abea9ee156695652b400029be650e3cce4559e74351a794b5b08c",
    "cifar100_standard": "5e90ac844f4677eaea32fd2b7a79dcee690506cf1c0f5de56ea9afe00571e470",
    "cifar10_standard": "6c1fc16069643f6ae8027071f7d502671e0157f7d0b39a3180b105c998aea462",
    "cityscapes_semantic": "27b5d6e5927c279c60c493d8748b70bdc0c89e38afed0d96be3177e8b1b53415",
    "clip_image_224": "711be8262767a4e853758a77637129242c8930641ef89a9d2868da0b37d0ed0d",
    "coco_panoptic_lsj": "bfc150642f2208e0a3c6770cc4b88b0ee413d966743e68cdac17eb150e087b72",
    "dino": "24c03f960ed5393661b468cabd61d8f7e9d404678e032003f7043b6f68ea93d4",
    "dinov2": "9daeea0875a966af1bfb73338f015bc1512f988a202370de6543df2e3254e36a",
    "grayscale_28": "e497c421a7cafbf768b0f6887f720116a007983058a5ba5106e252c1b4343e86",
    "ibot_vitb16": "8e49b7868f8767dad6ad14b631440ef8c0818804cf082bf98ebf6c2040ab6e88",
    "imagenet_a1": "51bbb5bc828957d0e3c5ebbe745f31af927e530d9d81519f3a8c28b91f2527c5",
    "imagenet_a2": "2ccc50b051dca45a33e195071c0804a4cc59bb749cf699c33d0edc1ba39cb989",
    "imagenet_a3": "45723e8537cf67000103a20a2974fe305ef8c1259edb42b56eee709b299883c1",
    "imagenet_resnet": "8f004abbb21a526c1116134557defba41effa1cd3ad981c587de0a3d34a9a611",
    "kitti_road": "852df5461c890c5c25c393444cf51543a6b2fefb725ca41fd6e2890b1c77282e",
    "kitti_road_semantic": "21c469a1a1f86931fd593ae0db551b2ea1c1982371e217bc0b0fba8214af49c3",
    "mae": "53568554f92877f9db695807acdd615a1f58bf3d3dced2b09f3476b991afded3",
    "segmentation_a1": "c9726ed42a6e03b2bdef225a092e029a4a75fe7935f348819e8aab085bf033fb",
    "segmentation_a2": "a1468526cc9bd90dca90f2e66ade3fc32a9c64a9190550785035e8672ec7282b",
    "segmentation_a3": "3b4b5e588c58b2eebf6ac27e2020ea106b8da851fed0ab200835e77cf6d51097",
    "shift_detection": "2da1dc0be7080afe8fed74b6c7e87efd62e5cf3c698cb43a7d7883b866c6d7a9",
    "shift_multitask": "95df1b4ce0219be524996d494c88eca90ffc898418b80860f3af1bade725b7a8",
    "simsiam": "d52f306c7cd396e81f9462423a26fff6b2d87bba094a57e26f170595c4a78edf",
    "transfer_224": "ce555d67b42f2d6087c3527d1bc84fd7b75428903f6eac9ed91496e2dc841df2",
    "wilds:camelyon17": "e665637b11818fe4c610a4e45f21df8bfe03a308bf8996429a44faa92570604c",
    "wilds:camelyon17_strong": "73e7f990f24ed7f8ab98509ae71e723810ceb285d17cb2600b8dbebf7efed163",
    "wilds:fmow": "1d771a01d9816b74656f84ce45c51573440b8125aea47a1b0a4cd56758115f8d",
    "wilds:fmow_strong": "de47a66849c4fb4c1adfa5dd8210a15ee65dc8b003c6e2a8dc1fc97c775e7b72",
    "wilds:iwildcam": "ec2aafd90ec62944bc8634e1c62560bba7c3c7528ac53a411864fa296d3538c3",
    "wilds:iwildcam_strong": "f6fab24519846adc875efca5cc5774fe93fe0018a50e890428220efa9cc8a537",
    "wilds:rxrx1": "bac5ac30c844c3da40c7b5e54f69383be557fa013b238f72952e1201159f4864",
    "wilds:rxrx1_strong": "e4750b6dee69010e766e35184f075c5c3b457ed2c8f3c3c1883b1596be1a9932",
}


def _builtin_preset_names(modality_module: str) -> set[str]:
    """List built-in presets from a fresh interpreter, free of test-registered presets."""
    code = (
        f"import json, {modality_module}\n"
        "from xylax.core.registry import PRESET_REGISTRY\n"
        "print(json.dumps(PRESET_REGISTRY.list()))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(json.loads(result.stdout))


def test_classification_registry_and_aliases() -> None:
    registered = set(PRESET_REGISTRY.list())
    assert set(V2_EXPECTED_CANONICAL_PRESETS).issubset(registered)

    hashes = {
        PRESET_REGISTRY.get(name).preset_hash()
        for name in V2_EXPECTED_CANONICAL_PRESETS
    }
    assert len(hashes) == len(V2_EXPECTED_CANONICAL_PRESETS)

    aliases = PRESET_REGISTRY.aliases()
    assert not {"imagenette", "stanford_dogs", "zenodo"}.intersection(aliases)
    for alias, target in V2_EXPECTED_ALIASES.items():
        assert aliases[alias] == target
        assert PRESET_REGISTRY.resolve_name(alias) == target
        assert VisionClassificationSpec.from_preset(alias) == (
            VisionClassificationSpec.from_preset(target)
        )

    with pytest.raises(TypeError, match="VisionDINOv2Spec"):
        VisionClassificationSpec.from_preset("dinov2")
    with pytest.raises(TypeError, match="VisionClassificationSpec"):
        VisionDINOv2Spec.from_preset("cifar")


def test_every_builtin_vision_preset_hash_is_pinned() -> None:
    assert _builtin_preset_names("xylax.vision") == set(PINNED_PRESET_HASHES)


@pytest.mark.parametrize("name", sorted(PINNED_PRESET_HASHES))
def test_vision_preset_hash_matches_pinned_value(name: str) -> None:
    spec = PRESET_REGISTRY.get(name)
    assert spec.preset_hash() == PINNED_PRESET_HASHES[name]
    assert type(spec).from_json(spec.to_json()) == spec


@pytest.mark.parametrize(
    ("name", "n_local", "local_size"),
    [("dino", 8, 96), ("ibot_vitb16", 10, 96), ("simsiam", 0, 98)],
)
def test_ssl_training_views_and_mask_contract(name, n_local, local_size):
    spec = VisionDINOv2Spec.from_preset(name)
    assert (
        spec.global_crop_size,
        spec.n_global_crops,
        spec.local_crop_size,
        spec.n_local_crops,
    ) == (224, 2, local_size, n_local)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    source = InMemoryRecordSource(records=({"image": image},), name=name)
    bundle = xylax.load(
        source,
        spec,
        loader_options=LoaderOptions(global_batch_size=1, mode="train", num_workers=0),
    )
    with bundle.iter_ready() as it:
        batch = next(it)
    assert batch["global_crops"].shape == (1, 2, 3, 224, 224)
    if n_local:
        assert batch["local_crops"].shape == (1, n_local, 3, local_size, local_size)
    if name == "ibot_vitb16":
        assert spec.ibot_masking.independent_crops
        assert batch["ibot_masks"].shape == (1, 2, 14, 14)
    else:
        assert "ibot_masks" not in batch


@pytest.mark.parametrize("name", V2_EXPECTED_CANONICAL_PRESETS)
def test_v2_preset_roundtrip_hash_and_contract_parity(name: str) -> None:
    spec = PRESET_REGISTRY.get(name)
    digest = spec.preset_hash()
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)
    assert type(spec).from_json(spec.to_json()) == spec
    assert type(spec).from_dict(spec.to_dict()).preset_hash() == digest

    contract_key = {"cifar": "cifar10", "_default": "imagenet"}.get(name, name)
    expected = EXPECTED_CONTRACTS[contract_key]

    if name == "dinov2":
        assert isinstance(spec, VisionDINOv2Spec)
        assert spec.global_crop_size == 224
        assert spec.local_crop_size == 98
        assert spec.n_global_crops == 2
        assert spec.n_local_crops == 8
        assert spec.global_crop_scale == (0.32, 1.0)
        assert spec.local_crop_scale == (0.05, 0.32)
        assert spec.color_jitter.brightness == 0.4
        assert spec.color_jitter.contrast == 0.4
        assert spec.color_jitter.saturation == 0.2
        assert spec.color_jitter.hue == 0.1
        assert spec.color_jitter.probability == 0.8
        assert spec.grayscale_prob == 0.2
        assert spec.global_blur_probs == (1.0, 0.1)
        assert spec.local_blur_prob == 0.5
        assert spec.global_solarize_probs == (0.0, 0.2)
        assert spec.local_solarize_prob == 0.0
        assert spec.ibot_masking == IBOTMaskingConfig(
            patch_size=14,
            mask_probability=0.5,
            mask_ratio_min_max=(0.1, 0.5),
            min_num_patches=4,
            max_num_patches=None,
            min_aspect=0.3,
            max_aspect=None,
        )
        assert spec.normalization_params == expected["normalization"]
        assert spec.permute_image is True
        return

    assert isinstance(spec, VisionClassificationSpec)
    assert spec.image_size == expected["image_size"]
    assert spec.train_image_size == expected["train_image_size"]
    assert spec.val_resize_size == expected["val_resize_size"]
    assert spec.permute_image is True
    assert spec.num_repeats == (3 if name in ("imagenet_a1", "imagenet_a2") else 1)

    if expected["normalization"] == "sample_std":
        assert spec.normalization_mode == "sample_std"
        assert spec.normalization_params is None
    else:
        assert spec.normalization_mode == "mean_std"
        assert spec.normalization_params == expected["normalization"]

    if expected["train_crop"] == "disabled":
        assert spec.crop_type == "none"
        assert spec.augment_type == "none"
    else:
        assert spec.crop_type == expected["train_crop"]


def test_v2_preset_recipe_details() -> None:
    default = VisionClassificationSpec.from_preset("_default")
    assert default.augment_type == "rand_augment"
    assert default.ra_config is not None
    assert (default.ra_config.num_layers, default.ra_config.magnitude) == (2, 9.0)
    assert default.ra_config.translate_const == 101.0
    assert (default.mixup_alpha, default.cutmix_alpha, default.random_erasing_prob) == (
        0.8,
        1.0,
        0.25,
    )

    cifar = VisionClassificationSpec.from_preset("cifar")
    assert cifar.padding == 4
    assert cifar.pad_mode == "CONSTANT"
    assert cifar.augment_type == "trivial_augment_wide"
    assert cifar.ta_config is not None and cifar.ta_config.wide is True

    resnet = VisionClassificationSpec.from_preset("imagenet_resnet")
    assert resnet.augment_type == "color_jitter"
    assert resnet.color_jitter is not None
    assert (
        resnet.color_jitter.brightness,
        resnet.color_jitter.contrast,
        resnet.color_jitter.saturation,
        resnet.color_jitter.hue,
    ) == (0.4, 0.4, 0.4, 0.1)
    assert resnet.mixup_alpha == 0.2

    a1 = VisionClassificationSpec.from_preset("imagenet_a1")
    assert a1.ra_config is not None and a1.ra_config.magnitude == 7.0
    assert (a1.mixup_alpha, a1.cutmix_alpha, a1.random_erasing_prob) == (0.2, 1.0, 0.0)

    a2 = VisionClassificationSpec.from_preset("imagenet_a2")
    assert a2.ra_config is not None and a2.ra_config.magnitude == 7.0
    assert (a2.mixup_alpha, a2.cutmix_alpha, a2.random_erasing_prob) == (0.1, 1.0, 0.0)

    a3 = VisionClassificationSpec.from_preset("imagenet_a3")
    assert all(spec.bce_target for spec in (a1, a2, a3))
    assert (a3.image_size, a3.train_image_size, a3.val_resize_size) == (224, 160, 235)
    assert (
        a3.ra_config is not None
        and a3.ra_config.magnitude == 6
        and a3.ra_config.timm_increasing
    )
    assert (a3.mixup_alpha, a3.cutmix_alpha, a3.random_erasing_prob) == (0.1, 1.0, 0.0)

    iwild_s = VisionClassificationSpec.from_preset("wilds:iwildcam_strong")
    assert iwild_s.ra_config is not None and iwild_s.ra_config.translate_const == 203.0
    assert (iwild_s.mixup_alpha, iwild_s.cutmix_alpha) == (0.0, 0.0)

    rx_s = VisionClassificationSpec.from_preset("wilds:rxrx1_strong")
    assert rx_s.random_erasing_prob == 0.25
    assert (rx_s.mixup_alpha, rx_s.cutmix_alpha) == (0.0, 0.0)


@pytest.mark.parametrize("name", V2_EXPECTED_CANONICAL_PRESETS)
def test_v2_preset_deterministic_eval_end_to_end(name: str) -> None:
    spec = PRESET_REGISTRY.get(name)
    if hasattr(spec, "image_size"):
        run_spec = spec.replace(
            image_size=min(spec.image_size, 64),
            val_resize_size=(
                "auto"
                if spec.val_resize_size == "auto"
                else (None if spec.val_resize_size is None else 72)
            ),
        )
        expected_size = min(spec.image_size, 64)
    else:
        run_spec = spec.replace(global_crop_size=56, local_crop_size=28)
        expected_size = 56

    image = (
        (np.arange(80 * 96 * 3, dtype=np.uint32) % 256)
        .astype(np.uint8)
        .reshape(80, 96, 3)
    )
    source = InMemoryRecordSource(
        records=(
            {"image": image, "label": np.int64(1), "metadata": {"example_id": "e0"}},
            {"image": image, "label": np.int64(2), "metadata": {"example_id": "e1"}},
        ),
        name=f"preset-eval-{name}",
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=0, num_workers=0)
    b1 = xylax.load(source, run_spec, loader_options=opts, topology=TopologySpec())
    b2 = xylax.load(source, run_spec, loader_options=opts, topology=TopologySpec())
    assert b1.device_transform.is_stochastic is False

    with b1.iter_ready() as it1, b2.iter_ready() as it2:
        out1 = next(iter(it1))
        out2 = next(iter(it2))

    assert out1["image"].shape == (2, 3, expected_size, expected_size)
    np.testing.assert_array_equal(np.asarray(out1["image"]), np.asarray(out2["image"]))
