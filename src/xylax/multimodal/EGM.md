# `xylax.multimodal`

## Overview

Composite vision+text modality package layering cleanly over `xylax.vision` and `xylax.text` without duplicating image
preprocessing or adding a `*.device` subpackage. Provides `VisionTextSample`, declarative `VisionTextSpec` with
`from_branches(...)` / `with_tokenizer(...)` and branch `PipelinePlan` merging, 4 built-in presets
(`multimodal_fusion_224`, `clip_224`, `siglip2_224`, `biomedclip_224`), multimodal dataset registrations (`mm_imdb`,
`arxivcap`, `biomedica`), and local `from_mm_imdb` release loading (`./host/EGM.md`).

## Interface

- **Package Entry (`__init__.py`)**: Eagerly imports JAX-free `datasets`, `presets`, `schema`, and `specs` (registering
  multimodal datasets and presets) and re-exports `SIGLIP_NORM`, `VisionTextSpec`, `VisionTextSample`, and canonical key
  constants. Lazily exposes `host` and `[host/sources/mm_imdb.py:from_mm_imdb]` via PEP 562
  `xylax._lazy.bind_lazy_exports`.
- **Canonical Schema (`schema.py`)**: Defines `IMAGE = "image"` and `PATH = "path"`, re-exports `TEXT`, `TEXT_PAIR`,
  `INPUT_IDS`, `ATTENTION_MASK`, `TOKEN_TYPE_IDS`, `LABEL`, `METADATA` from `xylax.text.schema`, and defines
  `[schema.py:VisionTextSample]`.
- **Declarative Composite Spec & Plan Merger (`specs.py`)**:
  - `[specs.py:VisionTextSpec]` (`PipelineSpec` subclass) holding frozen `vision: VisionClassificationSpec`,
    `text: TextSpec`, and the shared 7-field label contract (`labeled`, `label_mode`, `multi_label_encoding`,
    `num_classes`, `one_hot_labels`, `label_smoothing`, `keep_hard_label_in_metadata`).
  - `VisionTextSpec.from_branches(vision, text, ...)` resolves preset names from `PRESET_REGISTRY`, resets unimodal
    label/mixing/repeat settings on both branches, validates single-view eval, and constructs `VisionTextSpec`.
  - `VisionTextSpec.with_tokenizer(tokenizer)` returns `self.replace(text=self.text.replace(tokenizer=tokenizer))`.
  - `resolve_artifacts(*, data_dir=None)` fails fast naming `spec.with_tokenizer(...)` when
    `self.text.tokenizer is None` and delegates to `self.text.resolve_artifacts(data_dir=data_dir)`.
  - `[specs.py:_merge_branch_plans]` merges compiled `vision_plan` and `text_plan` across
    `start_cutpoint in (None, *HOST_CUTPOINTS)`: unifies leading `SelectInputKeys` and `required_input_keys` (preserving
    `(("image",), *text_plan.host.required_input_keys, ...)` at `"host_preprocessed"`), appends
    `NormalizeLabelTransform` when labeled, concatenates `HostStage.augment` (`vision -> text`), flattens `DeviceStage`
    ops (`vision -> text -> PrepareLabelsOp`), merges `host_schema` and `device_schema` leaf-by-leaf via
    `[specs.py:_merge_batch_schemas]` (preserving nested `view_metadata` and raising `ValueError` on non-coordinate leaf
    collisions), intersects `supported_cutpoints` (`HOST_CUTPOINTS`), and forwards `view_descriptors` and
    `resolved_artifacts`.
- **Presets & Datasets (`presets.py`, `datasets.py`)**:
  - Defines `[presets.py:SIGLIP_NORM]` (`((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`), imports `CLIP_NORM` from
    `xylax.vision.specs`, and registers `multimodal_fusion_224`, `clip_224`, `siglip2_224`, and `biomedclip_224` in
    `PRESET_REGISTRY`.
  - Registers `DatasetInfo` entries for `mm_imdb` (`builder="xylax.multimodal.datasets.from_mm_imdb"`), `arxivcap`
    (`builder=None`), and `biomedica` (`builder=None`), calls `xylax.sources.uris.register_builtin_uri_loaders()`, and
    lazily exports `from_mm_imdb`.
- **Subdirectories**:
  - `./host/EGM.md`: Local `MM-IMDb` 1.0 & 2.0 release builder (`from_mm_imdb`).

## Invariants

- **4-Tier Acyclic DAG & Zero-JAX Eager Import**: `xylax.multimodal` may import `xylax.core`, `xylax.sources`,
  `xylax.vision`, `xylax.text`, and (lazily inside `compile_with_artifacts`) `xylax.jax.{stages,mixing}`, and never
  imports `xylax.acoustic`. Importing `xylax.multimodal` keeps `jax`, `jaxlib`, `scipy`, `grain`, `tokenizers`,
  `huggingface_hub`, `PIL`, `cv2`, `torch`, `tensorflow`, and `xylax.multimodal.host` out of `sys.modules`.
- **Branch Isolation**: `VisionTextSpec.validate()` enforces `labeled=False`, `label_mode="single_label"`,
  `num_classes=None`, zero mixing/smoothing/one-hot/BCE/repeats, and single-view-only `eval_view_config` on `vision`,
  and `labeled=False`, `label_mode="single_label"`, `num_classes=None`, `multi_label_encoding="indices"`, and zero
  one-hot/smoothing on `text`.
- **Fail-Closed Leaf Schema Merge**: Duplicate non-coordinate leaves across branches raise `ValueError`; coordinate
  leaves (`coordinate_schema_fields(include_repetition_index=True)`) must match identically.

## Side Effects

- Importing `xylax.multimodal` transitively imports `xylax.vision.specs` and `xylax.text.specs` (JAX-free) and registers
  multimodal datasets, presets, and shared `hf:`/`tfds:` URI loaders in process-global `xylax.core` registries.
- Calling `resolve_artifacts()` / `compile()` may fetch pinned HF tokenizer artifacts and lazily import `xylax.jax` and
  `xylax.vision.device`.

## Verification

- Multimodal specs, presets, 4-device sharding, `from_mm_imdb`, and benchmark recipes:
  `uv run pytest tests/multimodal/ tests/test_cross_modal_parity.py tests/test_import_firewall.py tests/test_registry.py`
- Opt-in golden tokenizer parity for `clip_224`, `siglip2_224`, and `biomedclip_224`:
  `uv run pytest -o addopts= -m golden tests/text/golden/test_tokenizer_golden.py`
