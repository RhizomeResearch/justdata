"""Host/device import firewall tests (zero TF/torch/torchcodec, AST, subprocess & worker isolation)."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
import functools
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from loader_harness import make_synthetic_record_source
from xylax.core.protocols import ArraySpec, BatchSchema
from xylax.core.specs import HostStage, LoaderOptions, PipelinePlan, TopologySpec

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_XYLAX_DIR = REPO_ROOT / "src" / "xylax"
CORE_DIR = SRC_XYLAX_DIR / "core"

BANNED_REPO_IMPORTS = {"tensorflow", "torch", "torchcodec"}
OPTIONAL_LAZY_TFDS_MODULES = frozenset({"src/xylax/sources/tfds.py"})
BANNED_HOST_IMPORTS = {"jax", "jaxlib", "scipy"}
FORBIDDEN_WORKER_MODULES = (
    "xylax.jax",
    "xylax.vision.device",
    "xylax.acoustic.device",
)


def _run_python_subprocess(
    code: str, *, env_extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=os.fspath(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _iter_imported_roots(tree: ast.AST, *, top_level_only: bool = False) -> set[str]:
    nodes = (
        tree.body
        if (top_level_only and isinstance(tree, ast.Module))
        else ast.walk(tree)
    )
    roots: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def _iter_imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
    return modules


@functools.cache
def _src_trees() -> dict[Path, ast.Module]:
    """Parse every module under ``src/xylax`` once; the static checks only read the trees."""
    return {
        path: ast.parse(path.read_text(encoding="utf-8"), filename=os.fspath(path))
        for path in sorted(SRC_XYLAX_DIR.rglob("*.py"))
    }


def test_static_ast_zero_tensorflow_torch_torchcodec_across_src_xylax() -> None:
    """Zero tensorflow/torch/torchcodec imports anywhere; tensorflow_datasets only lazily in sources/tfds.py."""
    py_files = sorted(SRC_XYLAX_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under src/xylax/"
    violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = _src_trees()[path]
        all_roots = _iter_imported_roots(tree, top_level_only=False)
        top_roots = _iter_imported_roots(tree, top_level_only=True)
        bad = sorted(all_roots & BANNED_REPO_IMPORTS)
        if bad:
            violations.append(f"{rel}: {bad}")
        if "tensorflow_datasets" in top_roots:
            violations.append(f"{rel}: top-level tensorflow_datasets import")
        elif (
            "tensorflow_datasets" in all_roots and rel not in OPTIONAL_LAZY_TFDS_MODULES
        ):
            violations.append(
                f"{rel}: tensorflow_datasets only allowed lazily in "
                f"{sorted(OPTIONAL_LAZY_TFDS_MODULES)}"
            )
    assert not violations, (
        "Forbidden legacy ML framework imports found under src/xylax/:\n"
        + "\n".join(violations)
    )


def test_literal_type_aliases_have_a_single_definition() -> None:
    """Shared ``Literal`` aliases are defined once and imported, so allowed values cannot diverge."""
    definitions: dict[str, list[str]] = {}
    for path in sorted((REPO_ROOT / "src" / "xylax").rglob("*.py")):
        tree = _src_trees()[path]
        for node in tree.body:
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                continue
            value = node.value
            if (
                isinstance(value, ast.Subscript)
                and isinstance(value.value, ast.Name)
                and value.value.id == "Literal"
            ):
                location = f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
                definitions.setdefault(node.targets[0].id, []).append(location)

    repeated = {name: locs for name, locs in definitions.items() if len(locs) > 1}
    assert not repeated, f"Literal aliases defined more than once: {repeated}"


def test_ast_recipe_constants_are_declared_once() -> None:
    """AST normalization statistics and preset helpers have one source, so device and spec cannot disagree."""
    from xylax.acoustic.presets import AST_RECIPE_CONFIGS

    # Negative literals parse as ``-Constant``, so compare magnitudes.
    stats = {
        abs(float(recipe[key]))
        for recipe in AST_RECIPE_CONFIGS.values()
        for key in ("mean", "std")
    }
    helper_names = {"_AST_TIME_AXIS", "_ast_config_dict", "_resolve_ast_target_length"}
    stat_locations: list[str] = []
    helper_locations: list[str] = []
    for path in sorted(SRC_XYLAX_DIR.rglob("*.py")):
        rel = path.relative_to(SRC_XYLAX_DIR).as_posix()
        tree = _src_trees()[path]
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, float)
                and abs(node.value) in stats
                and rel != "acoustic/presets.py"
            ):
                stat_locations.append(f"{rel}:{node.lineno}")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names = {node.name}
            elif isinstance(node, ast.Assign):
                names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = {node.target.id}
            else:
                continue
            if names & helper_names and rel != "acoustic/configs.py":
                helper_locations.append(f"{rel}:{node.lineno}")

    assert not stat_locations, (
        f"AST recipe mean/std literals repeated outside acoustic/presets.py: {stat_locations}"
    )
    assert not helper_locations, (
        f"AST preset helpers redefined outside acoustic/configs.py: {helper_locations}"
    )


def _literal_alias_values(node: ast.stmt) -> tuple[str, frozenset[object]] | None:
    if not (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Subscript)
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "Literal"
    ):
        return None
    values = _literal_members(node.value)
    if values is None or len(values) < 2:
        return None
    return node.targets[0].id, values


def _literal_members(node: ast.Subscript) -> frozenset[object] | None:
    members = node.slice
    elts = members.elts if isinstance(members, ast.Tuple) else [members]
    if not all(isinstance(elt, ast.Constant) for elt in elts):
        return None
    return frozenset(elt.value for elt in elts if isinstance(elt, ast.Constant))


def _string_collection_members(
    node: ast.Set | ast.Tuple | ast.List,
) -> frozenset[object] | None:
    """Return the ``str`` members of a collection of ``str``/``None`` constants;
    ``None`` is ignored so an optional value set still matches its alias."""
    if not all(
        isinstance(elt, ast.Constant)
        and (elt.value is None or isinstance(elt.value, str))
        for elt in node.elts
    ):
        return None
    strings = frozenset(
        elt.value
        for elt in node.elts
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
    )
    return strings or None


def test_literal_alias_value_sets_are_declared_once() -> None:
    """A ``Literal`` value set is declared once: an alias's values are never
    redeclared (as a second alias, an inline ``Literal[...]``, or a string
    set/tuple), and an inline ``Literal[...]`` used more than once needs an alias;
    code uses the alias or ``get_args``."""
    trees = _src_trees()
    aliases: dict[frozenset[object], list[str]] = {}
    for path, tree in trees.items():
        for node in tree.body:
            found = _literal_alias_values(node)
            if found is not None:
                aliases.setdefault(found[1], []).append(
                    f"{found[0]} ({path.relative_to(REPO_ROOT)}:{node.lineno})"
                )
    redeclared = [names for names in aliases.values() if len(names) > 1]
    assert not redeclared, (
        f"Literal value sets declared by several aliases: {redeclared}"
    )

    repeats: list[str] = []
    inline_sets: dict[frozenset[object], list[str]] = {}
    string_collections: dict[frozenset[object], list[str]] = {}
    for path, tree in trees.items():
        alias_nodes = {
            id(child)
            for node in tree.body
            if _literal_alias_values(node) is not None
            for child in ast.walk(node)
        }
        for node in ast.walk(tree):
            if id(node) in alias_nodes:
                continue
            values: frozenset[object] | None = None
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "Literal"
            ):
                alias_nodes.update(id(child) for child in ast.walk(node.slice))
                values = _literal_members(node)
            elif (
                isinstance(node, (ast.Set, ast.Tuple, ast.List))
                and (strings := _string_collection_members(node)) is not None
            ):
                values = strings
            if values is None:
                continue
            location = f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
            if values in aliases:
                repeats.append(f"{location} repeats {aliases[values][0]}")
            elif len(values) > 1:
                target = (
                    inline_sets
                    if isinstance(node, ast.Subscript)
                    else string_collections
                )
                target.setdefault(values, []).append(location)
    assert not repeats, "Inline repeats of Literal alias values:\n" + "\n".join(repeats)

    unaliased = [
        sorted(map(str, values)) + inline_locations + string_collections.get(values, [])
        for values, inline_locations in inline_sets.items()
        if len(inline_locations) + len(string_collections.get(values, [])) > 1
    ]
    assert not unaliased, f"Repeated Literal value sets without an alias: {unaliased}"


def test_host_cutpoints_are_declared_once() -> None:
    """The host-only cutpoints are declared once, in ``ResolvedCutpoint`` order
    so ``"host_preprocessed"`` stays the first supported cutpoint; code uses
    ``HOST_CUTPOINTS`` instead of spelling the pair out."""
    from xylax.core.protocols import HOST_CUTPOINTS

    assert HOST_CUTPOINTS == ("host_preprocessed", "host_ready")
    expected = frozenset(HOST_CUTPOINTS)
    repeats = [
        f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
        for path in sorted((REPO_ROOT / "src" / "xylax").rglob("*.py"))
        for node in ast.walk(_src_trees()[path])
        if isinstance(node, (ast.Set, ast.Tuple, ast.List))
        and _string_collection_members(node) == expected
    ]
    assert not repeats, "Inline host cutpoint sets:\n" + "\n".join(repeats)


@pytest.mark.parametrize(
    ("module_name", "attr", "source_module", "source_attr"),
    [
        (
            "xylax.acoustic.device.layouts",
            "unbatched_shape_for_layout",
            "xylax.acoustic.configs",
            "unbatched_shape_for_layout",
        ),
        (
            "xylax.acoustic.host.adapters",
            "WAVEFORM",
            "xylax.acoustic.schema",
            "WAVEFORM",
        ),
        (
            "xylax.acoustic.host.adapters",
            "END_TIME",
            "xylax.acoustic.schema",
            "END_TIME",
        ),
        (
            "xylax.acoustic.host.metadata",
            "python_value",
            "xylax.core.metadata",
            "python_value",
        ),
        (
            "xylax.acoustic.host.metadata",
            "stable_int64_hash",
            "xylax.core.metadata",
            "stable_int64_hash",
        ),
        (
            "xylax.acoustic.host.metadata",
            "numeric_metadata",
            "xylax.core.metadata",
            "numeric_metadata",
        ),
        (
            "xylax.acoustic.host.metadata",
            "VALID_METADATA_MODES",
            "xylax.core.metadata",
            "VALID_METADATA_MODES",
        ),
        (
            "xylax.acoustic.host.resampling",
            "ResampleMethod",
            "xylax.acoustic.configs",
            "ResamplerMode",
        ),
        (
            "xylax.acoustic.device.labels",
            "AudioLabelMode",
            "xylax.acoustic.configs",
            "LabelTransformMode",
        ),
        (
            "xylax.acoustic.host.segment",
            "PadPosition",
            "xylax.acoustic.configs",
            "PadPosition",
        ),
        (
            "xylax.acoustic.host.waveform_augment",
            "NoiseKind",
            "xylax.acoustic.configs",
            "NoiseKind",
        ),
        (
            "xylax.acoustic.device.normalization",
            "FeatureNormKind",
            "xylax.acoustic.configs",
            "FeatureNormKind",
        ),
        (
            "xylax.acoustic.device.augment.batch",
            "CutMixAxes",
            "xylax.acoustic.configs",
            "CutMixAxes",
        ),
        (
            "xylax.vision.device.normalize",
            "IMAGENET_NORM",
            "xylax.vision.specs",
            "IMAGENET_NORM",
        ),
        (
            "xylax.vision.host.semantic_targets",
            "_MAX_INT16_TARGETS",
            "xylax.vision.host._targets",
            "_MAX_INT16_TARGETS",
        ),
        (
            "xylax.vision.host.instance_targets",
            "_MAX_INT16_TARGETS",
            "xylax.vision.host._targets",
            "_MAX_INT16_TARGETS",
        ),
        (
            "xylax.vision.specs",
            "_require_float",
            "xylax.core.specs",
            "_require_float",
        ),
        (
            "xylax.vision.host.semantic_targets",
            "_CATEGORICAL_DTYPES",
            "xylax.vision.host.geometry",
            "_CATEGORICAL_DTYPES",
        ),
        (
            "xylax.vision.host.panoptic_targets",
            "_CATEGORICAL_DTYPES",
            "xylax.vision.host.geometry",
            "_CATEGORICAL_DTYPES",
        ),
        (
            "xylax.jax.mixing",
            "MixingScope",
            "xylax.core.protocols",
            "MixingScope",
        ),
        (
            "xylax.jax.mixing",
            "LabelMixMode",
            "xylax.core.protocols",
            "LabelMixMode",
        ),
        (
            "xylax.vision.specs",
            "LabelMode",
            "xylax.core.protocols",
            "LabelMixMode",
        ),
        (
            "xylax.core.cache",
            "ResolvedCutpoint",
            "xylax.core.protocols",
            "ResolvedCutpoint",
        ),
        (
            "xylax.core.specs",
            "MixingScope",
            "xylax.core.protocols",
            "MixingScope",
        ),
        (
            "xylax.vision.specs",
            "PadMode",
            "xylax.vision.host.geometry",
            "PadMode",
        ),
        (
            "xylax.vision.specs",
            "CropType",
            "xylax.vision.host.geometry",
            "CropType",
        ),
        (
            "xylax.acoustic.host.corruptions.registry",
            "CorruptionDomain",
            "xylax.acoustic.configs",
            "AudioDomain",
        ),
        (
            "xylax.vision.minic",
            "_LEGACY_MINIC_VERSIONS",
            "xylax.vision.host.corruptions.registry",
            "_MINIC_VERSIONS",
        ),
        (
            "xylax.vision.specs",
            "_coerce_nested_config",
            "xylax.core.specs",
            "_coerce_nested_config",
        ),
        (
            "xylax.text.specs",
            "_coerce_nested_config",
            "xylax.core.specs",
            "_coerce_nested_config",
        ),
        (
            "xylax.multimodal.specs",
            "_coerce_nested_config",
            "xylax.core.specs",
            "_coerce_nested_config",
        ),
        (
            "xylax.vision.device.mixing",
            "PrepareLabelsOp",
            "xylax.jax.mixing",
            "PrepareLabelsOp",
        ),
        (
            "xylax.vision.device.mixing",
            "_prepare_target_labels",
            "xylax.jax.mixing",
            "_prepare_target_labels",
        ),
        (
            "xylax.vision.presets",
            "CLIP_NORM",
            "xylax.vision.specs",
            "CLIP_NORM",
        ),
        (
            "xylax.multimodal.presets",
            "CLIP_NORM",
            "xylax.vision.specs",
            "CLIP_NORM",
        ),
        (
            "xylax.vision.host.sources._catalog",
            "TrainValSplit",
            "xylax.sources._types",
            "TrainValSplit",
        ),
        (
            "xylax.vision.host.sources._catalog",
            "TrainTestSplit",
            "xylax.sources._types",
            "TrainTestSplit",
        ),
        (
            "xylax.vision.host.sources._catalog",
            "TrainValTestSplit",
            "xylax.sources._types",
            "TrainValTestSplit",
        ),
        (
            "xylax.multimodal.host.sources.mm_imdb",
            "TrainValTestSplit",
            "xylax.sources._types",
            "TrainValTestSplit",
        ),
    ],
)
def test_shared_definitions_are_imported_not_redefined(
    module_name: str, attr: str, source_module: str, source_attr: str
) -> None:
    import importlib

    module = importlib.import_module(module_name)
    source = importlib.import_module(source_module)
    assert getattr(module, attr) is getattr(source, source_attr)


def test_geometry_pad_mode_codes_cover_pad_mode() -> None:
    """Persisted ``image_pad_mode`` integer codes must cover exactly the ``PadMode`` values."""
    from typing import get_args

    from xylax.vision.host import geometry

    assert set(geometry._PAD_MODE_CODES) == set(get_args(geometry.PadMode))
    assert geometry._PAD_MODE_CODES == {"CONSTANT": 0, "REFLECT": 1, "SYMMETRIC": 2}


def test_core_acyclic_from_jax_and_modalities() -> None:
    """Dependency DAG is strictly acyclic: core -> sources -> jax -> leaf modalities -> multimodal."""
    forbidden_core_prefixes = (
        "xylax.jax",
        "xylax.sources",
        "xylax.vision",
        "xylax.acoustic",
        "xylax.text",
        "xylax.multimodal",
    )
    for path in sorted(CORE_DIR.rglob("*.py")):
        tree = _src_trees()[path]
        mods = _iter_imported_modules(tree)
        leaked = sorted(
            m
            for m in mods
            if any(m == p or m.startswith(f"{p}.") for p in forbidden_core_prefixes)
        )
        assert not leaked, (
            f"{path.relative_to(REPO_ROOT)} violates core acyclicity: {leaked}"
        )

    sources_dir = SRC_XYLAX_DIR / "sources"
    forbidden_sources_prefixes = (
        "xylax.jax",
        "xylax.vision",
        "xylax.acoustic",
        "xylax.text",
        "xylax.multimodal",
    )
    sources_imports_core = False
    for path in sorted(sources_dir.rglob("*.py")):
        tree = _src_trees()[path]
        mods = _iter_imported_modules(tree)
        if any(m.startswith("xylax.core.") for m in mods):
            sources_imports_core = True
        leaked = sorted(
            m
            for m in mods
            if any(m == p or m.startswith(f"{p}.") for p in forbidden_sources_prefixes)
        )
        assert not leaked, (
            f"{path.relative_to(REPO_ROOT)} violates sources acyclicity: {leaked}"
        )
    assert sources_imports_core

    jax_dir = SRC_XYLAX_DIR / "jax"
    forbidden_jax_prefixes = (
        "xylax.vision",
        "xylax.acoustic",
        "xylax.text",
        "xylax.multimodal",
    )
    jax_imports_core = False
    for path in sorted(jax_dir.rglob("*.py")):
        tree = _src_trees()[path]
        mods = _iter_imported_modules(tree)
        if any(m == "xylax.core" or m.startswith("xylax.core.") for m in mods):
            jax_imports_core = True
        leaked = sorted(
            m
            for m in mods
            if any(m == p or m.startswith(f"{p}.") for p in forbidden_jax_prefixes)
        )
        assert not leaked, (
            f"{path.relative_to(REPO_ROOT)} illegally imports modality: {leaked}"
        )
    assert jax_imports_core

    # Zero cross-leaf imports, strict multimodal composition boundary, and
    # third-party modality backend isolation for text/multimodal.
    modality_forbidden: dict[str, tuple[str, ...]] = {
        "vision": ("xylax.acoustic", "xylax.text", "xylax.multimodal"),
        "acoustic": ("xylax.vision", "xylax.text", "xylax.multimodal"),
        "text": (
            "xylax.vision",
            "xylax.acoustic",
            "xylax.multimodal",
            "PIL",
            "cv2",
            "soundfile",
            "soxr",
            "av",
            "transformers",
            "sentencepiece",
        ),
        "multimodal": (
            "xylax.acoustic",
            "soundfile",
            "soxr",
            "av",
            "transformers",
            "sentencepiece",
        ),
    }
    for modality_name, forbidden_prefixes in modality_forbidden.items():
        mod_dir = SRC_XYLAX_DIR / modality_name
        for path in sorted(mod_dir.rglob("*.py")):
            mods = _iter_imported_modules(_src_trees()[path])
            leaked = sorted(
                m
                for m in mods
                if any(m == p or m.startswith(f"{p}.") for p in forbidden_prefixes)
            )
            assert not leaked, (
                f"{path.relative_to(REPO_ROOT)} violates modality DAG: {leaked}"
            )


def test_static_ast_host_firewall() -> None:
    """Host and eager modality modules never import jax/jaxlib/scipy; grain and tokenizers stay lazy."""
    host_dirs = [
        CORE_DIR,
        SRC_XYLAX_DIR / "sources",
        SRC_XYLAX_DIR / "vision" / "host",
        SRC_XYLAX_DIR / "acoustic" / "host",
        SRC_XYLAX_DIR / "text" / "host",
        SRC_XYLAX_DIR / "multimodal" / "host",
    ]
    eager_modality_files = [
        SRC_XYLAX_DIR / "vision" / "specs.py",
        SRC_XYLAX_DIR / "vision" / "presets.py",
        SRC_XYLAX_DIR / "vision" / "datasets.py",
        SRC_XYLAX_DIR / "acoustic" / "configs.py",
        SRC_XYLAX_DIR / "acoustic" / "presets.py",
        SRC_XYLAX_DIR / "acoustic" / "datasets.py",
        SRC_XYLAX_DIR / "acoustic" / "schema.py",
        SRC_XYLAX_DIR / "acoustic" / "evals.py",
        SRC_XYLAX_DIR / "text" / "schema.py",
        SRC_XYLAX_DIR / "text" / "specs.py",
        SRC_XYLAX_DIR / "text" / "presets.py",
        SRC_XYLAX_DIR / "text" / "datasets.py",
        SRC_XYLAX_DIR / "multimodal" / "schema.py",
        SRC_XYLAX_DIR / "multimodal" / "specs.py",
        SRC_XYLAX_DIR / "multimodal" / "presets.py",
        SRC_XYLAX_DIR / "multimodal" / "datasets.py",
    ]

    paths_to_check: list[Path] = []
    for directory in host_dirs:
        assert directory.is_dir(), f"Missing expected host directory: {directory}"
        paths_to_check.extend(sorted(directory.rglob("*.py")))
    for path in eager_modality_files:
        assert path.is_file(), f"Missing expected eager JAX-free modality file: {path}"
        paths_to_check.append(path)

    for path in paths_to_check:
        tree = _src_trees()[path]
        all_roots = _iter_imported_roots(tree, top_level_only=False)
        forbidden = all_roots & BANNED_HOST_IMPORTS
        assert not forbidden, f"{path} imports banned host modules: {sorted(forbidden)}"
        if path == CORE_DIR / "engine.py":
            top_roots = _iter_imported_roots(tree, top_level_only=True)
            assert "grain" not in top_roots, (
                "src/xylax/core/engine.py must keep `import grain` lazy inside functions."
            )
        else:
            assert "grain" not in all_roots, (
                f"{path} must not import grain; only xylax.core.engine may import grain."
            )

    # Zero top-level tokenizers/huggingface_hub imports anywhere in src/xylax/
    # (lazy function-local imports only, e.g. text/host/tokenizer.py and vision/host/sources/shift.py).
    for path, tree in _src_trees().items():
        top_roots = _iter_imported_roots(tree, top_level_only=True)
        eager_tok = sorted(top_roots & {"tokenizers", "huggingface_hub"})
        assert not eager_tok, (
            f"{path.relative_to(REPO_ROOT)} has top-level {eager_tok} import; keep lazy inside functions."
        )


HOST_IMPORTS = (
    "import xylax; assert xylax.__version__ == '2.0.0'",
    "from xylax import admit_inventory, open_inventory; assert callable(admit_inventory) and callable(open_inventory)",
    (
        "import xylax.core, xylax.core.protocols, xylax.core.specs, "
        "xylax.core._storage, xylax.core.inventory, xylax.core.cache, "
        "xylax.core.replay, xylax.core.engine"
    ),
    "import xylax.sources",
    (
        "import xylax.sources.arrow, xylax.sources.hf, xylax.sources.mapping, "
        "xylax.sources.tabular, xylax.sources.tfds, xylax.sources.uris, "
        "xylax.sources.wrapping"
    ),
    "import xylax.vision",
    "import xylax.vision.pipelines",
    "import xylax.vision.host",
    "import xylax.acoustic",
    "import xylax.acoustic.host",
    "import xylax.text",
    "import xylax.text.host",
    "import xylax.multimodal",
    "import xylax.multimodal.host",
)


def test_subprocess_host_imports_keep_jax_and_grain_out_of_sys_modules() -> None:
    """Importing top-level, core, vision, acoustic, text, or multimodal host packages never loads jax/grain/tf/torch/tokenizers.

    ``sys.modules`` only grows, so one interpreter checking after every statement names
    the first import that leaks, as a fresh interpreter per statement would.
    """
    code = (
        "import sys\n"
        f"for statement in {HOST_IMPORTS!r}:\n"
        "    exec(statement)\n"
        "    leaked = [\n"
        "        m for m in (\n"
        "            'jax', 'jaxlib', 'scipy', 'grain', 'xylax.jax',\n"
        "            'tensorflow', 'torch', 'torchcodec',\n"
        "            'tokenizers', 'huggingface_hub', 'transformers',\n"
        "        ) if m in sys.modules\n"
        "    ]\n"
        "    assert not leaked, f'{statement!r} leaked into host process: {leaked}'\n"
    )
    proc = _run_python_subprocess(code)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_sources_import_loads_no_backend_and_registers_catalog_uris() -> None:
    """``xylax.sources`` imports no backend; catalog URI registration is idempotent."""
    code = (
        "import sys\n"
        "import xylax.sources\n"
        "from xylax.sources.uris import register_builtin_uri_loaders\n"
        "from xylax.core.sources import list_source_prefixes\n"
        "assert {'hf:', 'tfds:'} <= set(list_source_prefixes()), list_source_prefixes()\n"
        "register_builtin_uri_loaders()\n"
        "assert {'hf:', 'tfds:'} <= set(list_source_prefixes()), list_source_prefixes()\n"
        "leaked = [m for m in ('pyarrow', 'datasets', 'tensorflow_datasets', 'grain', "
        "'jax', 'scipy', 'PIL', 'cv2', 'soundfile', 'soxr', 'av', 'torch', 'tensorflow', "
        "'tokenizers', 'huggingface_hub', "
        "'xylax.vision', 'xylax.acoustic', 'xylax.text', 'xylax.multimodal', 'xylax.jax') "
        "if m in sys.modules]\n"
        "assert not leaked, f'Leaked modules: {leaked}'\n"
    )
    proc = _run_python_subprocess(code)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_acoustic_import_keeps_host_submodule_lazy() -> None:
    """Importing xylax.acoustic keeps xylax.acoustic.host lazy until accessed."""
    code = (
        "import sys\n"
        "import xylax.acoustic\n"
        "assert 'xylax.acoustic.host' not in sys.modules\n"
        "assert 'xylax.acoustic.host.sources' not in sys.modules\n"
        "assert 'xylax.acoustic.device' not in sys.modules\n"
        "assert len(xylax.acoustic.DCASE_CLASSES) == 10\n"
        "host_mod = xylax.acoustic.host\n"
        "assert 'xylax.acoustic.host' in sys.modules\n"
        "from xylax.acoustic.host.sources._dcase import DCASE_CLASSES\n"
        "assert host_mod is not None and DCASE_CLASSES is xylax.acoustic.DCASE_CLASSES\n"
        "leaked = [m for m in ('jax', 'jaxlib', 'scipy', 'grain') if m in sys.modules]\n"
        "assert not leaked, f'Leaked modules: {leaked}'\n"
    )
    proc = _run_python_subprocess(code)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_vision_import_registers_shift_without_loading_the_adapter() -> None:
    """``shift:`` catalog entries and their URI loader register without the adapter."""
    code = (
        "import sys\n"
        "import xylax.vision\n"
        "from xylax.core.registry import DATASET_REGISTRY\n"
        "from xylax.core.sources import get_source_loader\n"
        "assert DATASET_REGISTRY.get('shift:left_45').task_type == 'dense'\n"
        "get_source_loader('shift:front')\n"
        "assert 'xylax.vision.host.sources.shift' not in sys.modules\n"
    )
    proc = _run_python_subprocess(code)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_top_level_lazy_exports_resolve_cleanly() -> None:
    """Top-level PEP 562 lazy exports expose all v2 entrypoints."""
    code = (
        "import xylax\n"
        "for name in ('admit_inventory', 'open_inventory', 'load', 'load_inventory', "
        "'load_replay_epoch', 'compute_feature_stats', 'PipelineBundle', 'ReplayEpoch', "
        "'create_corruption_datasets', 'sources'):\n"
        "    assert getattr(xylax, name) is not None, name\n"
        "assert callable(xylax.sources.from_folder)\n"
    )
    proc = _run_python_subprocess(code)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@dataclass(frozen=True)
class _WorkerFirewallAuditTransform:
    """Picklable host transform verifying worker sys.modules and CPU-only backend invariants."""

    is_stochastic: bool = False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None,
    ) -> dict[str, Any]:
        del rng
        leaked_device = [m for m in FORBIDDEN_WORKER_MODULES if m in sys.modules]
        assert not leaked_device, (
            f"Device package leaked into Grain worker: {leaked_device}"
        )

        jax_mod = sys.modules.get("jax")
        non_cpu_backends = 0
        if jax_mod is not None:
            assert os.environ.get("JAX_PLATFORMS") == "cpu", (
                f"Expected JAX_PLATFORMS='cpu' inside worker, got {os.environ.get('JAX_PLATFORMS')!r}"
            )
            # `jax.extend.backend.backends()` would initialize XLA clients, so read
            # the backend cache the way `assert_worker_isolation()` does.
            xla_bridge = sys.modules.get("jax._src.xla_bridge")
            if xla_bridge is None:
                raise RuntimeError(
                    "jax is loaded in the worker but jax._src.xla_bridge is not."
                )
            initialized = getattr(xla_bridge, "_backends", None)
            if not isinstance(initialized, Mapping):
                raise RuntimeError(
                    "jax._src.xla_bridge._backends is not a Mapping: "
                    f"{type(initialized).__name__}."
                )
            non_cpu_backends = sum(1 for k in initialized if k != "cpu")

        out = dict(sample)
        out["worker_pid"] = np.int64(os.getpid())
        out["non_cpu_backends"] = np.int32(non_cpu_backends)
        out["jax_loaded"] = np.int32(jax_mod is not None)
        return out


@dataclass(frozen=True)
class _NoopDeviceTransform:
    is_stochastic: bool = False

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        return batch


def test_worker_isolation_check_observes_without_initializing_jax_backends() -> None:
    """The worker backend check inspects XLA backends and never creates a client itself."""
    result = _run_python_subprocess(
        "import jax.extend.backend\n"
        "from jax._src import xla_bridge\n"
        "from xylax.core.engine import assert_worker_isolation\n"
        "assert_worker_isolation()\n"
        "assert not xla_bridge.backends_are_initialized(), 'check initialized backends'\n"
    )
    assert result.returncode == 0, result.stderr


def test_worker_firewall_audit_reads_backend_cache_after_grain_import() -> None:
    """After `import grain`, the audit counts non-CPU entries in the XLA backend cache.

    Grain loads `jax` and `jax._src.xla_bridge` into every worker without importing
    `jax.extend`, so the audit must read the cache directly to observe a GPU client.
    """
    result = _run_python_subprocess(
        "import importlib.util\n"
        "import sys\n"
        "import grain\n"
        "assert 'jax' in sys.modules and 'jax._src.xla_bridge' in sys.modules\n"
        "assert not hasattr(sys.modules['jax'], 'extend')\n"
        "sys.modules['jax._src.xla_bridge']._backends['gpu'] = object()\n"
        "sys.path.insert(0, 'tests')\n"
        "spec = importlib.util.spec_from_file_location(\n"
        "    '_firewall_under_test', 'tests/test_import_firewall.py'\n"
        ")\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "out = mod._WorkerFirewallAuditTransform()({'x': 0}, None)\n"
        "assert int(out['non_cpu_backends']) == 1, out\n"
        "assert int(out['jax_loaded']) == 1, out\n"
        "assert 'jax.extend.backend' not in sys.modules\n",
        env_extra={"JAX_PLATFORMS": "cpu"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_spawned_grain_workers_isolate_device_packages_and_gpu_backends() -> None:
    """Spawned Grain workers forbid device packages and never initialize GPU/TPU backends."""
    from xylax.core.engine import build_host_iterator

    source = make_synthetic_record_source(num_examples=8, feature_shape=(4, 4))
    schema = BatchSchema(
        {
            "features": ArraySpec((None, 4, 4), "float32"),
            "label": ArraySpec((None,), "int32"),
            "worker_pid": ArraySpec((None,), "int64"),
            "non_cpu_backends": ArraySpec((None,), "int32"),
            "jax_loaded": ArraySpec((None,), "int32"),
        }
    )
    plan = PipelinePlan(
        host=HostStage(preprocess=(_WorkerFirewallAuditTransform(),)),
        device=_NoopDeviceTransform(),
        host_schema=schema,
        device_schema=schema,
    )
    options = LoaderOptions(
        global_batch_size=4,
        mode="eval",
        num_workers=2,
        per_worker_buffer_size=1,
    )
    topo = TopologySpec()
    main_pid = os.getpid()

    worker_pids: set[int] = set()
    with build_host_iterator(
        source,
        plan,
        loader_options=options,
        topology=topo,
        epoch=0,
    ) as host_iter:
        for batch in host_iter:
            assert np.all(np.asarray(batch["non_cpu_backends"]) == 0)
            # Grain imports jax into every worker, so the backend cache read must run.
            assert np.all(np.asarray(batch["jax_loaded"]) == 1)
            worker_pids.update(int(p) for p in np.asarray(batch["worker_pid"]).tolist())

    assert worker_pids and any(pid != main_pid for pid in worker_pids), (
        f"Expected spawned worker processes distinct from main pid {main_pid}, got {worker_pids}"
    )
