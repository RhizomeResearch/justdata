# `xylax.vision`

## Overview

Vision modality package owning declarative vision `PipelineSpec` definitions, dataset and preset registrations, Mini-C
corruption builders, bucketed dense evaluation, and dense file loading. Splits execution cleanly across JAX-free CPU
host preprocessing/augmentation/sources (`./host/EGM.md`) and pure-JAX `jit`-compilable device transforms
(`./device/EGM.md`).

## Interface

- **Package Entry (`__init__.py`)**: Eagerly imports JAX-free `datasets`, `presets`, and `specs` (registering built-in
  vision datasets, URI source loaders, and presets) and re-exports the spec/config classes, `IMAGENET_*`, and
  `CLIP_NORM` constants. Lazily exposes submodules (`device`, `eval_buckets`, `host`, `minic`, `pipelines`) and
  `[eval_buckets.py:load_bucketed_eval]` via PEP 562 `__getattr__`.
- **Declarative Specs (`specs.py`)**:
  - Normalization constants `[specs.py:IMAGENET_MEAN]`, `[specs.py:IMAGENET_STD]`, `[specs.py:IMAGENET_NORM]`,
    `[specs.py:CLIP_NORM]` and 10 exported `Literal` aliases (`AugmentType`, `CropType`, `EvalViewMode`,
    `InstanceOverflowPolicy`, `InterpolationMode`, `LabelMode`, `MapInterpolation`, `NormalizationMode`,
    `OverflowPolicy`, `PadMode`); reuses `xylax.core.specs._coerce_nested_config`.
  - Config dataclasses `[specs.py:RandAugmentConfig]`, `[specs.py:TrivialAugmentConfig]`,
    `[specs.py:ColorJitterConfig]`, `[specs.py:PhotometricDistortionConfig]`, `[specs.py:IBOTMaskingConfig]`,
    `[specs.py:EvalViewConfig]`, plus re-exported `[host/geometry.py:DenseGeometryConfig]` and the seven target family
    configs (`SemanticTargetConfig`, `PanopticTargetConfig`, `InstanceTargetConfig`, `DepthTargetConfig`,
    `FlowTargetConfig`, `CameraTargetConfig`, `UncertaintyTargetConfig`).
  - `[specs.py:VisionDenseSpec]` has one optional field per target family, named after the family's batch key; the
    family configs listed in `[specs.py:_DENSE_TARGET_FAMILIES]` drive mapping coercion and `target_families` (field
    order), so a new family needs its field and one entry there.
  - `PipelineSpec` implementations `[specs.py:VisionClassificationSpec]`, `[specs.py:VisionDINOv2Spec]`,
    `[specs.py:VisionDenseSpec]`, and `[specs.py:VisionPairedSegmentationSpec]`, plus shared eval geometry helper
    `[specs.py:resolve_eval_resize_size]` (re-exported by `vision/host/crops.py`). Each spec compiles via
    `.compile(...)` into a `xylax.core.specs.PipelinePlan` with
    `supported_cutpoints=("host_preprocessed", "host_ready")` and an eagerly built `DeviceStage` (`compile()` imports
    `vision/device/pipelines.py`, and therefore JAX, only when called). Full plans (`start_cutpoint=None`) prepend
    `xylax.core.specs.SelectInputKeys` and set `HostStage.required_input_keys` (`image` or `path`; classification also
    `label` unless `labeled=False`, which strips `label` and drops it from both schemas and the host label
    normalization; dense specs also each configured family's `required_input_keys`, e.g. `panoptic_mask` and
    `segments`); the semantic family decodes masks with `SemanticTargetConfig.mask_dtype` and the panoptic family with
    the `"panoptic"` decode mode.
  - `[specs.py:_NormalizeClassificationLabel]` is the classification host label normalizer: `multi_label` /
    `event_frames` labels become `float32`, integer scalars `np.int64`, and other floating arrays `float32`; records
    without `label` pass through.
- **Dataset & Source Registration (`datasets.py`)**: Registers built-in `DatasetInfo` entries (`cifar10`, `cifar100`,
  `imagenet`, `imagenette`, `stanford_dogs`, `kitti_road`, `cityscapes`, `ade20k`, `coco_panoptic`, `acdc`, `muses`,
  `polypgen`, `real_iad`, `wild_time_fmow`, `wilds:camelyon17`, `wilds:fmow`, `wilds:iwildcam`, `wilds:rxrx1`, and
  `task_type="dense"` `shift:<view>` per `ShiftView`, default preset `shift_detection`) in `DATASET_REGISTRY` (the
  `shift:` views come from `host/sources/_catalog.py:ShiftView`), registers lazy `zenodo:`, `wilds:`, and `shift:` URI
  source loaders (each adapter imports only when its prefix resolves) into `xylax.core.sources`, and calls
  `xylax.sources.uris.register_builtin_uri_loaders()` for the shared `hf:` / `tfds:` catalog loaders (column renaming
  uses `xylax.sources.from_hf(..., columns=...)`, not URI query options).
- **Preset Registration (`presets.py`)**: Groups registrations by classification, SSL, WILDS and dense targets.
  `imagenet` and `cifar10` are the two preset aliases. See `docs/presets.md` for the canonical names and references.
  Official semantic ID conversions and COCO `segments_info` adaptation live in `annotations.py`.
- **Local benchmark builders (`datasets.py`)**: Lazy `from_cityscapes`, `from_ade20k`, `from_kitti_road`,
  `from_coco_panoptic`, `from_real_iad`, `from_polypgen`, `from_acdc`, `from_muses` and `from_wild_time_fmow` return
  ordinary tabular sources. These releases are downloaded by the user, so they have a builder and no URI:
  `[datasets.py:_release]` registers each with `DatasetInfo.builder`, and loading one by name fails in
  `xylax.core.sources.get_source_loader` naming the builder. Wild-Time uses the `wilds:fmow` transform with distinct
  temporal membership. Binary foreground thresholds and independent uncertainty levels are serialized only when
  configured. The Real-IAD and PolypGen whole-frame presets fit the long edge to the same size in both modes, including
  when the source image is smaller than the canvas.
- **Mini-C Corruptions (`minic.py`)**: `[minic.py:CorruptedVisionSpec]` wraps a base vision `PipelineSpec` (overriding
  `compile_with_artifacts` to compile `base_spec.compile_with_artifacts(..., artifacts=artifacts)` and forward
  `resolved_artifacts=base_plan.resolved_artifacts`, with `compile` delegating to it); full and `host_preprocessed` tail
  plans prepend a host `[host/corruptions/registry.py:VisionCorruptionTransform]` to `HostStage.augment`, while
  `host_ready` tail plans keep the base host stage (cached records already carry the corruption); every plan carries the
  corruption view descriptor, merged into any base view descriptors. `[minic.py:create_minic_datasets]` builds single or
  multi-bundle corruption `PipelineBundle`s (enforcing `xylax.core.cache._corruption_base_cache` so shared
  corruption-independent base caches allow only `cutpoint="auto"` or `"host_preprocessed"`).
  `[minic.py:_resolve_corruption_version]` takes each name's version from the caller's `corruption_versions` entry, then
  `[host/corruptions/registry.py:_MINIC_VERSIONS]` (`blur`/`digital`/`noise`/`weather` at `2.0.0`), then the name's only
  registered version; an unknown name, or several registered versions without an explicit choice, raises `ValueError`.
  `severity` (an `int`, not `bool`) must be in every resolved descriptor's `severity_values`, checked before the source
  is loaded.
- **Bucketed Dense Evaluation (`eval_buckets.py`)**: `[eval_buckets.py:MAX_EVAL_BUCKETS]` (`6`) and
  `[eval_buckets.py:load_bucketed_eval]` partition recorded-geometry dense eval datasets into fixed-canvas
  `PipelineBundle`s using manifest `(H, W)` metadata without decoding image pixels. The source is prepared once through
  `xylax.jax.loader._prepare_source` (input keys and provenance checked before the metadata scan, one
  `preflight_worker_source` whose `source_bytes` forwards into `_bundle_from_setup` for per-bucket transform preflight),
  and each bucket's bundle is built with `_bundle_from_setup` over an `IndexedRecordSource`, recording the caller's
  source plus `ExecutedConfig["source"]["eval_bucket_digest"]`.
- **Dense File Loader (`pipelines.py`)**: `[pipelines.py:load_dense_from_files]` routes the lazy path source from
  `[host/geometry.py:dense_views_from_files]` and the spec's own plan through `xylax.load`'s bundle builder (so
  `CachePolicy`, sidecars, and worker preflight apply); it takes only a `VisionDenseSpec`, and `mask_paths` requires a
  family reading `mask` (the semantic family, whose `mask_dtype` decodes it). Explicit per-file `seeds`
  (cache-incompatible) compile a replay plan recorded as `ExecutedConfig["source"]["record_seeds_sha256"]`: the spec's
  train plan with its geometry op swapped for the seeded `DenseGeometryTransform`, keeping its `SelectInputKeys`,
  `DecodeVisionImage`, and `ValidateDenseSample` ops, all in `HostStage.preprocess` (empty `augment`,
  `op_index_offset=0`), with `num_repeats=1`, no view descriptors, and the device stage compiled for
  `loader_options.mode`. Symlinked files are rejected unless `allow_symlinks=True`.
- **Subdirectories**:
  - `./host/EGM.md`: JAX-free CPU decode, crops, Pillow RA/TA auto-augment, recorded dense geometry and target families,
    compositing, Poisson blending, corruptions, and record sources (Zenodo, WILDS, SHIFT).
  - `./device/EGM.md`: Pure-JAX `jit`-compilable normalization, photometric distortion, color jitter, solarize/blur,
    random erasing, zero-collective Mixup/CutMix, late target index expansion, and logit upsampling ops.

## Invariants

- **Zero-JAX Eager Import Firewall**: Importing `xylax.vision` (including `datasets`, `presets`, `specs`) must never
  import `jax`, `jaxlib`, `scipy`, `grain`, `tensorflow`, `torch`, or `torchcodec`.
  `[specs.py:_collect_vision_backend_versions]` (invoked by `.backend_versions()` on each vision spec class) reads
  installed `pillow` and `opencv` metadata via `importlib.metadata` without importing C extensions or JAX. `[specs.py]`
  eagerly imports only JAX-free host modules: `DenseGeometryConfig`, the `CropType` / `InterpolationMode` /
  `MapInterpolation` / `PadMode` aliases, and the private `_VALID_INTERPOLATIONS` / `_VALID_PAD_MODES` sets from
  `[host/geometry.py]`; the family configs (and `OverflowPolicy` / `InstanceOverflowPolicy`) from
  `[host/semantic_targets.py]`, `[host/panoptic_targets.py]`, `[host/instance_targets.py]`, and
  `[host/field_targets.py]`. These modules keep Pillow/OpenCV lazy and import no JAX/SciPy.
- **Explicit Spec Validation & Cutpoints**:
  - `VisionDenseSpec` coerces `geometry` and each family field from mappings, rejects mutually non-`None` `photometric`
    and `color_jitter`, and leaves per-family contracts to the family configs (e.g. panoptic
    `thing_class_values <= class_values` and `max_segments <= 32767`, instance `max_instances <= 32767`: compact `int16`
    index map limit).
  - `VisionPairedSegmentationSpec` (no recorded geometry) forbids `augment_type="color_jitter"`.
  - `VisionClassificationSpec` rejects a non-`None` `color_jitter` unless `augment_type="color_jitter"`, the only type
    whose stage adds `ColorJitterOp` (`[specs.py:_validate_classification_color_jitter]`).
  - `VisionDINOv2Spec` defaults to `global_crop_size=224`, `local_crop_size=98` (ViT-\*/14 aligned), and
    `ibot_masking=IBOTMaskingConfig(patch_size=14)`; when `ibot_masking` is not `None`, validation requires
    `global_crop_size % patch_size == 0`, `grid = global_crop_size // patch_size >= 2`,
    `min_num_patches <= (grid - 1) ** 2`, and `max_num_patches <= grid ** 2` (when set), and train `device_schema`
    declares `ibot_masks` (`bool[B, n_global, grid, grid]`) and `ibot_mask_weights`
    (`float32[B, n_global, grid, grid]`).
  - `EvalViewConfig` has no `image_size` field and always inherits `image_size` from the parent classification spec.
- **Static-Shape Dense Eval Buckets**: `load_bucketed_eval` accepts only a `VisionDenseSpec` in eval mode, caps active
  buckets at `MAX_EVAL_BUCKETS = 6`, omits empty buckets deterministically across hosts in caller bucket order, and
  reads `(H, W)` strictly from `get_record_metadata` without decoding pixels. `[eval_buckets.py:_assign_bucket]` sends
  each record to the bucket that fits its eval-resized size with minimum padding waste (canvas area minus resized area),
  breaking ties by aspect-ratio log-distance; when none fits, it picks the closest aspect ratio, then the largest fit
  scale (capped at `1` without `eval_upscale`).
- **Seeded File Replay Contract**: `load_dense_from_files` forbids `cache` when explicit per-file `seeds` are supplied
  and hashes `record_seeds_sha256` into `ExecutedConfig` for replay identity.
- **No Device Auto-Augment**: CPU Pillow RandAugment/TrivialAugment is compiled into `HostStage.augment` via
  `xylax.vision.host.auto_augment`, never into `xylax.vision.device`.

## Side Effects

- Importing `xylax.vision` mutates the process-global `DATASET_REGISTRY`, `PRESET_REGISTRY`, and `xylax.core.sources`
  URI loader table to register vision datasets, presets, and URI prefixes.
- `load_bucketed_eval` and `create_minic_datasets` resolve (and may download) their dataset source,
  `load_dense_from_files` builds its source from local file paths, and all three lazily initialize `xylax.jax` device
  pipelines when executed; `create_minic_datasets` and `load_dense_from_files` also materialize Arrow IPC stage caches
  when given a `CachePolicy` (`load_bucketed_eval` takes no `cache` and never caches).

## Verification

- Specs, classification, pipelines, and dataset/preset registration:
  `uv run pytest tests/test_classification.py tests/test_pipelines.py tests/test_presets.py tests/test_vision_preset_contracts.py tests/test_registry.py`
- Dense specs, target families, file loading, and bucketed eval:
  `uv run pytest tests/test_segmentation.py tests/test_segmentation_presets.py tests/test_dense_geometry.py tests/test_dense_families.py`
- Benchmark sources through device batches and native-frame evaluation:
  `uv run pytest tests/test_domain_shift_datasets.py`
- Mini-C corruption bundles and modality/firewall contracts:
  `uv run pytest tests/test_loader.py tests/test_corruptions.py tests/test_modalities.py tests/test_import_firewall.py`
