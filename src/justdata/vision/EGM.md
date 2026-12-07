# `justdata.vision`

## Overview

Vision modality package owning declarative vision `PipelineSpec` definitions, dataset and preset registrations, Mini-C
corruption builders, bucketed dense evaluation, and dense file loading. Splits execution cleanly across JAX-free CPU
host preprocessing/augmentation/sources (`./host/EGM.md`) and pure-JAX `jit`-compilable device transforms
(`./device/EGM.md`).

## Interface

- **Package Entry (`__init__.py`)**: Eagerly imports JAX-free `datasets`, `presets`, and `specs` (registering built-in
  vision datasets, URI source loaders, and presets) and re-exports the spec/config classes and `IMAGENET_*` constants.
  Lazily exposes submodules (`device`, `eval_buckets`, `host`, `minic`, `pipelines`) and
  `[eval_buckets.py:load_bucketed_eval]` via PEP 562 `__getattr__`.
- **Declarative Specs (`specs.py`)**:
  - Normalization constants `[specs.py:IMAGENET_MEAN]`, `[specs.py:IMAGENET_STD]`, `[specs.py:IMAGENET_NORM]` and 8
    exported `Literal` aliases (`AugmentType`, `CropType`, `EvalViewMode`, `InterpolationMode`, `LabelMode`,
    `NormalizationMode`, `OverflowPolicy`, `PadMode`).
  - Config dataclasses `[specs.py:RandAugmentConfig]`, `[specs.py:TrivialAugmentConfig]`,
    `[specs.py:ColorJitterConfig]`, `[specs.py:PhotometricDistortionConfig]`, `[specs.py:IBOTMaskingConfig]`,
    `[specs.py:EvalViewConfig]`, plus re-exported `[host/geometry.py:DenseGeometryConfig]` and
    `[host/geometry.py:PanopticGeometryConfig]`.
  - `PipelineSpec` implementations `[specs.py:VisionClassificationSpec]`, `[specs.py:VisionDINOv2Spec]`,
    `[specs.py:VisionSegmentationSpec]`, and `[specs.py:VisionPanopticSpec]`, plus shared eval geometry helper
    `[specs.py:resolve_eval_resize_size]` (re-exported by `vision/host/crops.py`). Each spec compiles via
    `.compile(...)` into a `justdata.core.specs.PipelinePlan` with
    `supported_cutpoints=("host_preprocessed", "host_ready")` and an eagerly built `DeviceStage` (`compile()` imports
    `vision/device/pipelines.py`, and therefore JAX, only when called). Full plans (`start_cutpoint=None`) prepend
    `justdata.core.specs.SelectInputKeys` and set `HostStage.required_input_keys` (`image` or `path`; classification
    also `label` unless `labeled=False`, which strips `label` and drops it from both schemas and the host label
    normalization; panoptic also `panoptic_mask` and `segments`); segmentation decodes masks with `mask_dtype="auto"`
    and panoptic with `mask_dtype="panoptic"`.
  - `[specs.py:_NormalizeClassificationLabel]` is the classification host label normalizer: `multi_label` /
    `event_frames` labels become `float32`, integer scalars `np.int64`, and other floating arrays `float32`; records
    without `label` pass through.
- **Dataset & Source Registration (`datasets.py`)**: Registers built-in `DatasetInfo` entries (`cifar10`, `cifar100`,
  `imagenet`, `imagenette`, `stanford_dogs`, `kitti_road`, `wilds:camelyon17`, `wilds:fmow`, `wilds:iwildcam`,
  `wilds:rxrx1`) in `DATASET_REGISTRY`, registers lazy `zenodo:` and `wilds:` URI source loaders into
  `justdata.core.sources`, and calls `justdata.sources.uris.register_builtin_uri_loaders()` for the shared `hf:` /
  `tfds:` catalog loaders (column renaming uses `justdata.sources.from_hf(..., columns=...)`, not URI query options).
- **Preset Registration (`presets.py`)**: Registers built-in vision presets in `PRESET_REGISTRY`: `_default` (aliases
  `imagenet`, `imagenette`, `stanford_dogs`, `zenodo`), `cifar` (alias `cifar10`), `cifar100`, `imagenet_resnet`,
  `imagenet_a1`–`imagenet_a3`, `dinov2`, four `wilds:*` presets and four `wilds:*_strong` variants, `kitti_road`, and
  `segmentation_a3`–`segmentation_a1` (abstract templates with `class_values=()`).
- **Mini-C Corruptions (`minic.py`)**: `[minic.py:CorruptedVisionSpec]` wraps a base vision `PipelineSpec`; full and
  `host_preprocessed` tail plans prepend a host `[host/corruptions/registry.py:VisionCorruptionTransform]` to
  `HostStage.augment`, while `host_ready` tail plans keep the base host stage (cached records already carry the
  corruption); every plan carries the corruption view descriptor, merged into any base view descriptors.
  `[minic.py:create_minic_datasets]` builds single or multi-bundle corruption `PipelineBundle`s (enforcing
  `justdata.core.cache._corruption_base_cache` so shared corruption-independent base caches allow only `cutpoint="auto"`
  or `"host_preprocessed"`). `[minic.py:_resolve_corruption_version]` takes each name's version from the caller's
  `corruption_versions` entry, then `[host/corruptions/registry.py:_MINIC_VERSIONS]` (`blur`/`digital`/`noise`/`weather`
  at `2.0.0`), then the name's only registered version; an unknown name, or several registered versions without an
  explicit choice, raises `ValueError`. `severity` (an `int`, not `bool`) must be in every resolved descriptor's
  `severity_values`, checked before the source is loaded.
- **Bucketed Dense Evaluation (`eval_buckets.py`)**: `[eval_buckets.py:MAX_EVAL_BUCKETS]` (`6`) and
  `[eval_buckets.py:load_bucketed_eval]` partition recorded-geometry dense eval datasets into fixed-canvas
  `PipelineBundle`s using manifest `(H, W)` metadata without decoding image pixels. The source is prepared once through
  `justdata.jax.loader._prepare_source` (input keys and provenance checked before the metadata scan, one worker
  preflight), and each bucket's bundle is built with `_bundle_from_setup` over an `IndexedRecordSource`, recording the
  caller's source plus `ExecutedConfig["source"]["eval_bucket_digest"]`.
- **Dense File Loader (`pipelines.py`)**: `[pipelines.py:load_dense_from_files]` routes the lazy path source and
  `DecodeAndDenseGeometryTransform` from `[host/geometry.py:dense_views_from_files]` through `justdata.load`'s bundle
  builder (so `CachePolicy`, sidecars, and worker preflight apply); explicit `mask_dtype` swaps the plan's
  `DecodeVisionImage` (hashed into cache fingerprints), and explicit per-file `seeds` (cache-incompatible) compile a
  replay plan recorded as `ExecutedConfig["source"]["record_seeds_sha256"]`. The replay plan is the spec's train plan
  with its decode and geometry ops swapped for the per-file decode and seeded geometry, keeping its `SelectInputKeys`,
  `ValidateDenseSample`, and optional `SemanticTargetsTransform` ops, all in `HostStage.preprocess` (empty `augment`,
  `op_index_offset=0`), with `num_repeats=1`, no view descriptors, and the device stage compiled for
  `loader_options.mode`. Symlinked files are rejected unless `allow_symlinks=True`.
- **Subdirectories**:
  - `./host/EGM.md`: JAX-free CPU decode, crops, Pillow RA/TA auto-augment, dense/panoptic geometry and targets,
    compositing, Poisson blending, corruptions, and record sources.
  - `./device/EGM.md`: Pure-JAX `jit`-compilable normalization, photometric distortion, color jitter, solarize/blur,
    random erasing, zero-collective Mixup/CutMix, late target index expansion, and logit upsampling ops.

## Invariants

- **Zero-JAX Eager Import Firewall**: Importing `justdata.vision` (including `datasets`, `presets`, `specs`) must never
  import `jax`, `jaxlib`, `scipy`, `grain`, `tensorflow`, `torch`, or `torchcodec`.
  `[specs.py:_collect_vision_backend_versions]` (invoked by `.backend_versions()` on each vision spec class) reads
  installed `pillow` and `opencv` metadata via `importlib.metadata` without importing C extensions or JAX. `[specs.py]`
  eagerly imports only JAX-free host modules: `DenseGeometryConfig`, `PanopticGeometryConfig`, the `CropType` /
  `InterpolationMode` / `PadMode` aliases, and the private `_VALID_INTERPOLATIONS` / `_VALID_PAD_MODES` sets from
  `[host/geometry.py]`; `OverflowPolicy` from `[host/panoptic_targets.py]`; and the private `_MAX_INT16_TARGETS` bound
  from `[host/semantic_targets.py]`. These modules keep Pillow/OpenCV lazy and import no JAX/SciPy.
- **Explicit Spec Validation & Cutpoints**:
  - `VisionSegmentationSpec(recorded_geometry=True)` requires non-empty `geometry.class_values` at compile time, rejects
    `augment_type != "none"`, `ra_config`, and `ta_config` (spatial RA/TA would invalidate recorded geometry), and
    rejects mutually non-`None` `photometric` and `color_jitter`.
  - `VisionSegmentationSpec(recorded_geometry=False)` forbids `geometry`, `photometric`, `color_jitter`,
    `augment_type="color_jitter"`, `emit_semantic_targets=True`, and `keep_original_mask=True`.
  - `VisionPanopticSpec` requires `thing_class_values <= class_values`, `max_segments`/`max_targets <= 32767` (compact
    `int16` index map limit), `overflow_policy in {"error", "exclude_supervision", "merge_by_category"}`, and rejects
    mutually non-`None` `photometric` and `color_jitter`.
  - `VisionClassificationSpec` rejects a non-`None` `color_jitter` unless `augment_type="color_jitter"`, the only type
    whose stage adds `ColorJitterOp` (`[specs.py:_validate_classification_color_jitter]`).
  - `VisionDINOv2Spec` defaults to `global_crop_size=224`, `local_crop_size=98` (ViT-\*/14 aligned), and
    `ibot_masking=IBOTMaskingConfig(patch_size=14)`; when `ibot_masking` is not `None`, validation requires
    `global_crop_size % patch_size == 0`, `grid = global_crop_size // patch_size >= 2`,
    `min_num_patches <= (grid - 1) ** 2`, and `max_num_patches <= grid ** 2` (when set), and train `device_schema`
    declares `ibot_masks` (`bool[B, n_global, grid, grid]`) and `ibot_mask_weights`
    (`float32[B, n_global, grid, grid]`).
  - `EvalViewConfig` has no `image_size` field and always inherits `image_size` from the parent classification spec.
- **Static-Shape Dense Eval Buckets**: `load_bucketed_eval` accepts only
  `VisionSegmentationSpec(recorded_geometry=True)` or `VisionPanopticSpec` in eval mode, caps active buckets at
  `MAX_EVAL_BUCKETS = 6`, omits empty buckets deterministically across hosts in caller bucket order, and reads `(H, W)`
  strictly from `get_record_metadata` without decoding pixels. `[eval_buckets.py:_assign_bucket]` sends each record to
  the bucket that fits its eval-resized size with minimum padding waste (canvas area minus resized area), breaking ties
  by aspect-ratio log-distance; when none fits, it picks the closest aspect ratio, then the largest fit scale (capped at
  `1` without `eval_upscale`).
- **Seeded File Replay Contract**: `load_dense_from_files` forbids `cache` when explicit per-file `seeds` are supplied
  and hashes `record_seeds_sha256` into `ExecutedConfig` for replay identity.
- **No Device Auto-Augment**: CPU Pillow RandAugment/TrivialAugment is compiled into `HostStage.augment` via
  `justdata.vision.host.auto_augment`, never into `justdata.vision.device`.

## Side Effects

- Importing `justdata.vision` mutates the process-global `DATASET_REGISTRY`, `PRESET_REGISTRY`, and
  `justdata.core.sources` URI loader table to register vision datasets, presets, and URI prefixes.
- `load_bucketed_eval` and `create_minic_datasets` resolve (and may download) their dataset source,
  `load_dense_from_files` builds its source from local file paths, and all three lazily initialize `justdata.jax` device
  pipelines when executed; `create_minic_datasets` and `load_dense_from_files` also materialize Arrow IPC stage caches
  when given a `CachePolicy` (`load_bucketed_eval` takes no `cache` and never caches).

## Verification

- Specs, classification, and pipelines:
  `uv run pytest tests/test_classification.py tests/test_pipelines.py tests/test_presets.py tests/test_vision_preset_contracts.py`
- Dense segmentation, panoptic, and bucketed eval:
  `uv run pytest tests/test_segmentation.py tests/test_segmentation_presets.py tests/test_dense_geometry.py`
- Mini-C corruption bundles and modality/firewall contracts:
  `uv run pytest tests/test_corruptions.py tests/test_modalities.py tests/test_import_firewall.py`
