"""PRESET_REGISTRY contracts for all 16 vision classification/SSL presets and 5 aliases."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import justdata
import justdata.vision  # noqa: F401
from justdata.core.registry import PRESET_REGISTRY
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.vision.specs import VisionClassificationSpec, VisionDINOv2Spec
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
    "_default": "ad7d3233f99bdf973aa224821ce19c9d993ba0170f3b08b033f79ca8f220dce9",
    "cifar": "26269997b6c57a449d919f927603236e3963d950ba1fae470633da739028798a",
    "cifar100": "0702e3520b8bc0c16577bc3040ba13388de1fb8f309f0324ae3ba0c0e35c6d12",
    "dinov2": "e64beb3835e6db5072c455ece6e9e3c2f6f21958f26d45d7861d390119d95cb1",
    "imagenet_a1": "4ce7f6a6e34dc922518cbb00d2e1ee28a434ba24cc7ac28757e60c0742d09fc2",
    "imagenet_a2": "efb206e33b9b93d36c363e2ec4c7c6346c1680a52dbb70de68c2f353da2fe790",
    "imagenet_a3": "c53742dbec1654b4828dca0c269307a62fcea32afbc2027bcfe258051a02d808",
    "imagenet_resnet": "57891e032c6a42af5428daa8329f98ba7a642d8bcdc29cbee3d8a5952ebbef9e",
    "kitti_road": "ea93900561bbbcf04c4e2a555fa8e2e4cf021751193d9ea45cd3536f97618477",
    "segmentation_a1": "c173bed7f1c70929fedea0f28cac47823e54e7552cd9e81f2e2f71c8ef129056",
    "segmentation_a2": "ee568f506c96ff2b7a3703a95123a5b6914cca4aee0784f939c8cf6cd2978011",
    "segmentation_a3": "8deccd2ec21b19ef1790cc6e8b3f4e9777485fecd6851a375b74ad25e5c8c4eb",
    "wilds:camelyon17": "21b02e5cebf1d8abd4572c212ef147572a6428c85f789c7b495ab6bd9d8918dd",
    "wilds:camelyon17_strong": "7d642d147d4532820ebaa8ffb5d81dcffce3452a4291f21e2b8e2df5680a5a85",
    "wilds:fmow": "20f5936fd9f2a890f748e5e3aa18921cd81f07c731039b80fad2636e8e8b1cf9",
    "wilds:fmow_strong": "b6078c6cc2b32223f1d82ff2478752493a22334cdd11f2fba91c8d8f070c3192",
    "wilds:iwildcam": "304184c4983a16c6d51de53bfcf3d68043cd848fa776354bb21b85b8237a4e13",
    "wilds:iwildcam_strong": "bc90f73fdc6454cb45c0b650084e20957fe9cdaa65652576fdbb7ed232bc583b",
    "wilds:rxrx1": "def7c88bcaecb51583abc9e5afdb2ec8321a9b28d254956988697abcb824ddbc",
    "wilds:rxrx1_strong": "d7b3cc477221d874fe0826ed0d038a4d3704034923c46c0dd4cce10c2951fe87",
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
        assert spec.local_crop_size == 96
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
        run_spec = spec.replace(global_crop_size=64, local_crop_size=32)
        expected_size = 64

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
    b1 = justdata.load(
        source, None, run_spec, loader_options=opts, topology=TopologySpec()
    )
    b2 = justdata.load(
        source, None, run_spec, loader_options=opts, topology=TopologySpec()
    )
    assert b1.device_transform.is_stochastic is False

    with b1.iter_ready() as it1, b2.iter_ready() as it2:
        out1 = next(iter(it1))
        out2 = next(iter(it2))

    assert out1["image"].shape == (2, 3, expected_size, expected_size)
    np.testing.assert_array_equal(np.asarray(out1["image"]), np.asarray(out2["image"]))
