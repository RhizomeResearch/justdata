"""PRESET_REGISTRY contracts for all 16 vision classification/SSL presets and 5 aliases."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import justdata
from justdata.core.registry import PRESET_REGISTRY
from justdata.core.specs import LoaderOptions, TopologySpec
import justdata.vision  # noqa: F401
from justdata.vision.specs import (
    IBOTMaskingConfig,
    VisionClassificationSpec,
    VisionDINOv2Spec,
)
from loader_harness import InMemoryRecordSource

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
        "val_resize_size": None,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 1000,
    },
    "imagenet_a2": {
        "image_size": 224,
        "train_image_size": None,
        "train_crop": "random_resized",
        "padding": 4,
        "val_resize_size": None,
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "num_classes": 1000,
    },
    "imagenet_a3": {
        "image_size": 224,
        "train_image_size": 160,
        "train_crop": "random_resized",
        "padding": 4,
        "val_resize_size": 236,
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
        "normalization": "per_image",
        "num_classes": 1139,
    },
    "wilds:rxrx1_strong": {
        "image_size": 256,
        "train_image_size": None,
        "train_crop": "random_rot90_hflip",
        "padding": 4,
        "val_resize_size": None,
        "normalization": "per_image",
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
    "imagenette": "_default",
    "stanford_dogs": "_default",
    "zenodo": "_default",
}

# Frozen `preset_hash()` values: any change here is a preset contract change.
V2_PINNED_PRESET_HASHES = {
    "_default": "f9ab22493787517dcc6dfdb37a54f1584e42af6741628695bbcd563b0efb0a86",
    "cifar": "aa1a4f5597b80179b651316fcf28a31a5711b18387cabb61daddee7c85a1972c",
    "cifar100": "6908a0a31f46383255dea92665cb281abbfb4c7a45c70675740c20750325241e",
    "dinov2": "86ce97c86176e5c4ddb22d3b92dcfcc7f932047e5eee916ac2f5f2224f53de72",
    "imagenet_a1": "2b32b6188ac4e85cbfba61bcaeb85d0981e869de1e79f7b53994e413e71f1b03",
    "imagenet_a2": "858c69856663002bcbacdd006140924fa0dbeaa397a127756b0be17a9ac68198",
    "imagenet_a3": "68a08bf769136820b30f0640912174d770b0328f36980e3962344b7c6b4bbe6e",
    "imagenet_resnet": "ed2d50ce3e715e4196096a62f78d47fffb74b0d225966b257b575551e9e2422c",
    "kitti_road": "ea93900561bbbcf04c4e2a555fa8e2e4cf021751193d9ea45cd3536f97618477",
    "segmentation_a1": "c173bed7f1c70929fedea0f28cac47823e54e7552cd9e81f2e2f71c8ef129056",
    "segmentation_a2": "ee568f506c96ff2b7a3703a95123a5b6914cca4aee0784f939c8cf6cd2978011",
    "segmentation_a3": "8deccd2ec21b19ef1790cc6e8b3f4e9777485fecd6851a375b74ad25e5c8c4eb",
    "wilds:camelyon17": "d36e5abb84c90248cb2357ae9e5cf6fa05fb4f9c3da655cd197c8f0ff5913724",
    "wilds:camelyon17_strong": "5d1cca2e6e80a2cb49561d06a771676c2e6b0b74e2e0ff4e2eb79bf17fb3af36",
    "wilds:fmow": "c150dbe17339209fbc3a8ecbf022ccfcfb09c7f8f9d73c4bb0bf7199808efe65",
    "wilds:fmow_strong": "2b0650be12df55805893b01188c865abe5fd98049fbe81b39989883b1ae927a7",
    "wilds:iwildcam": "2a3eeffff56835d60dcbce6644751e4965f3e9f04fa34ba137fc65741b4e809d",
    "wilds:iwildcam_strong": "a2a12a8098db9af283149931eb495657be826ff29776fe1d8dd41d7ef70caf80",
    "wilds:rxrx1": "06b00ec40225012443a2f880b2c340f13b309c430e222806d8be2291d97ed340",
    "wilds:rxrx1_strong": "d4467b3b77b1907ec35600de4145e34bd3f2861c1776559afcd0b0328b19706d",
}


def _builtin_preset_names(modality_module: str) -> set[str]:
    """List built-in presets from a fresh interpreter, free of test-registered presets."""
    code = (
        f"import json, {modality_module}\n"
        "from justdata.core.registry import PRESET_REGISTRY\n"
        "print(json.dumps(PRESET_REGISTRY.list()))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(json.loads(result.stdout))


def test_v2_preset_registry_contains_all_16_presets_and_5_aliases() -> None:
    registered = set(PRESET_REGISTRY.list())
    assert set(V2_EXPECTED_CANONICAL_PRESETS).issubset(registered)

    hashes = {
        PRESET_REGISTRY.get(name).preset_hash()
        for name in V2_EXPECTED_CANONICAL_PRESETS
    }
    assert len(hashes) == len(V2_EXPECTED_CANONICAL_PRESETS)

    aliases = PRESET_REGISTRY.aliases()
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
    assert _builtin_preset_names("justdata.vision") == set(V2_PINNED_PRESET_HASHES)


@pytest.mark.parametrize("name", sorted(V2_PINNED_PRESET_HASHES))
def test_vision_preset_hash_matches_pinned_value(name: str) -> None:
    assert PRESET_REGISTRY.get(name).preset_hash() == V2_PINNED_PRESET_HASHES[name]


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
    assert spec.num_repeats == 1

    if expected["normalization"] == "per_image":
        assert spec.normalization_mode == "per_image"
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
    assert (a1.mixup_alpha, a1.cutmix_alpha, a1.random_erasing_prob) == (0.2, 1.0, 0.35)

    a2 = VisionClassificationSpec.from_preset("imagenet_a2")
    assert a2.ra_config is not None and a2.ra_config.magnitude == 6.0
    assert (a2.mixup_alpha, a2.cutmix_alpha, a2.random_erasing_prob) == (0.2, 1.0, 0.25)

    a3 = VisionClassificationSpec.from_preset("imagenet_a3")
    assert (a3.image_size, a3.train_image_size, a3.val_resize_size) == (224, 160, 236)
    assert a3.ra_config is not None and a3.ra_config.translate_const == 72.0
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
    b1 = justdata.load(source, run_spec, loader_options=opts, topology=TopologySpec())
    b2 = justdata.load(source, run_spec, loader_options=opts, topology=TopologySpec())
    assert b1.device_transform.is_stochastic is False

    with b1.iter_ready() as it1, b2.iter_ready() as it2:
        out1 = next(iter(it1))
        out2 = next(iter(it2))

    assert out1["image"].shape == (2, 3, expected_size, expected_size)
    np.testing.assert_array_equal(np.asarray(out1["image"]), np.asarray(out2["image"]))
