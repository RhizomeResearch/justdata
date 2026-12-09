"""Modality boundary tests: core neutrality, removed xylax.audio alias, and registries."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import xylax.acoustic  # noqa: F401
from xylax.acoustic.configs import AudioPreset
from xylax.core.registry import (
    ACOUSTIC_CORRUPTION_REGISTRY,
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    VISION_CORRUPTION_REGISTRY,
    get_corruption_registry,
)
import xylax.vision  # noqa: F401
from xylax.vision.specs import VisionClassificationSpec


def test_core_has_no_vision_acoustic_jax_or_legacy_framework_imports() -> None:
    core_dir = Path(__file__).parents[1] / "src" / "xylax" / "core"
    forbidden_prefixes = (
        "xylax.vision",
        "xylax.acoustic",
        "xylax.jax",
        "xylax.sources",
        "tensorflow",
        "torch",
        "torchcodec",
    )
    for path in sorted(core_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            else:
                continue
            for name in names:
                assert not any(
                    name == prefix or name.startswith(f"{prefix}.")
                    for prefix in forbidden_prefixes
                ), f"{path} illegally imports {name!r}"


def test_vision_and_acoustic_register_presets_datasets_and_corruptions_cleanly() -> (
    None
):
    assert DATASET_REGISTRY.get("cifar10").modality == "vision"
    assert DATASET_REGISTRY.get("dcase2025_task1").modality == "acoustic"

    vision_spec = PRESET_REGISTRY.get("cifar10")
    acoustic_spec = PRESET_REGISTRY.get("dcase2025_task1_efficientat_32k_1s")
    assert isinstance(vision_spec, VisionClassificationSpec)
    assert isinstance(acoustic_spec, AudioPreset)

    # Cross-modality preset lookups enforce PipelineSpec subclass type safety.
    with pytest.raises(TypeError):
        VisionClassificationSpec.from_preset("dcase2025_task1_efficientat_32k_1s")
    with pytest.raises(TypeError):
        AudioPreset.from_preset("cifar10")

    import xylax.acoustic.host.corruptions  # noqa: F401
    import xylax.vision.host.corruptions  # noqa: F401

    assert get_corruption_registry("vision") is VISION_CORRUPTION_REGISTRY
    assert get_corruption_registry("acoustic") is ACOUSTIC_CORRUPTION_REGISTRY
    assert VISION_CORRUPTION_REGISTRY.has("gaussian_noise@2.0.0")
    assert VISION_CORRUPTION_REGISTRY.has("blur@2.0.0")
    assert ACOUSTIC_CORRUPTION_REGISTRY.has("additive_white_noise")
    with pytest.raises(ValueError, match="modality"):
        get_corruption_registry("invalid_modality")
