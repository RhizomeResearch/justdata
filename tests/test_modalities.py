"""Modality boundary tests: core neutrality, removed xylax.audio alias, and registries."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
from typing import get_args

import pytest

import xylax.acoustic  # noqa: F401
from xylax.acoustic.configs import AudioPreset
from xylax.core.registry import (
    ACOUSTIC_CORRUPTION_REGISTRY,
    DATASET_REGISTRY,
    PRESET_REGISTRY,
    VISION_CORRUPTION_REGISTRY,
    CorruptionModality,
    Modality,
    get_corruption_registry,
)
import xylax.multimodal  # noqa: F401
from xylax.multimodal.specs import VisionTextSpec
import xylax.text  # noqa: F401
from xylax.text.specs import TextSpec
import xylax.vision  # noqa: F401
from xylax.vision.specs import VisionClassificationSpec


def test_core_has_no_vision_acoustic_jax_or_legacy_framework_imports() -> None:
    core_dir = Path(__file__).parents[1] / "src" / "xylax" / "core"
    forbidden_prefixes = (
        "xylax.vision",
        "xylax.acoustic",
        "xylax.text",
        "xylax.multimodal",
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
    assert set(get_args(Modality)) == {"vision", "acoustic", "text", "multimodal"}
    assert set(get_args(CorruptionModality)) == {"vision", "acoustic"}
    with pytest.raises(ValueError, match="modality"):
        get_corruption_registry("invalid_modality")
    with pytest.raises(ValueError, match="modality"):
        get_corruption_registry("text")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="modality"):
        get_corruption_registry("multimodal")  # type: ignore[arg-type]

    assert DATASET_REGISTRY.get("uk_lex").modality == "text"
    assert DATASET_REGISTRY.get("mm_imdb").modality == "multimodal"
    assert isinstance(PRESET_REGISTRY.get("modernbert"), TextSpec)
    assert isinstance(PRESET_REGISTRY.get("clip_224"), VisionTextSpec)
    with pytest.raises(TypeError):
        TextSpec.from_preset("cifar10")
    with pytest.raises(TypeError):
        VisionTextSpec.from_preset("modernbert")


def test_text_and_multimodal_explicit_registration_and_lazy_exports() -> None:
    code = (
        "import sys\n"
        "import xylax\n"
        "from xylax.core.registry import DATASET_REGISTRY, PRESET_REGISTRY\n"
        "assert not PRESET_REGISTRY.has('modernbert')\n"
        "assert not PRESET_REGISTRY.has('clip_224')\n"
        "assert not DATASET_REGISTRY.has('uk_lex')\n"
        "assert not DATASET_REGISTRY.has('mm_imdb')\n"
        "import xylax.text\n"
        "assert PRESET_REGISTRY.has('modernbert')\n"
        "assert DATASET_REGISTRY.has('uk_lex')\n"
        "assert 'xylax.text.host' not in sys.modules\n"
        "assert xylax.text.host is sys.modules['xylax.text.host']\n"
        "assert 'xylax.text.host.sources' not in sys.modules\n"
        "assert 'xylax.text.host.tokenizer' not in sys.modules\n"
        "assert 'xylax.text.host.transforms' not in sys.modules\n"
        "assert len(xylax.text.host.sources.UK_LEX_69_LABELS) == 69\n"
        "assert 'xylax.text.host.sources.uk_lex' in sys.modules\n"
        "assert callable(xylax.text.from_uk_lex)\n"
        "assert callable(xylax.text.host.tokenizer.resolve_tokenizer)\n"
        "assert hasattr(xylax.text.host.transforms, 'TokenizeAndPackTextOp')\n"
        "assert 'tokenizers' not in sys.modules\n"
        "assert not PRESET_REGISTRY.has('clip_224')\n"
        "import xylax.multimodal\n"
        "assert PRESET_REGISTRY.has('clip_224')\n"
        "assert DATASET_REGISTRY.has('mm_imdb')\n"
        "assert 'xylax.multimodal.host' not in sys.modules\n"
        "assert xylax.multimodal.host is sys.modules['xylax.multimodal.host']\n"
        "assert 'xylax.multimodal.host.sources' not in sys.modules\n"
        "assert len(xylax.multimodal.host.sources.MM_IMDB_23_GENRES) == 23\n"
        "assert 'xylax.multimodal.host.sources.mm_imdb' in sys.modules\n"
        "assert callable(xylax.multimodal.from_mm_imdb)\n"
        "assert 'PIL' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
