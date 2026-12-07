# `justdata.vision.device`

## Overview

Pure-JAX device-side vision operations and `DeviceStage` builders for classification, DINOv2 asymmetric multi-crop SSL
(including stratified iBOT rectangular block masking), semantic segmentation, and panoptic segmentation. This package
owns float32 `[0, 1]` scaling, channel normalization, NHWC-to-NCHW permutation, pointwise photometric/blur/solarize
augmentations, iBOT block masking, `RandomErasing`, label preparation, mesh-agnostic zero-collective Mixup/CutMix, late
4D boolean target mask expansion, and static-shape logit upsampling. Host-side CPU Pillow RandAugment and TrivialAugment
live in [`../host/EGM.md`](../host/EGM.md), not here.

## Interface

- `[__init__.py:__all__]` — Re-exports 43 public symbols across `geometry`, `masking`, `mixing`, `normalize`,
  `photometric`, `pipelines`, and `targets`.
- `[normalize.py:ScaleUint8ToFloat32]`, `[normalize.py:NormalizeImage]`, `[normalize.py:PermuteNHWCToNCHW]`,
  `[normalize.py:scale_uint8_to_float32]`, `[normalize.py:normalize_mean_std]`, `[normalize.py:normalize_per_image]`,
  `[normalize.py:permute_nhwc_to_nchw]`, `[normalize.py:IMAGENET_MEAN]`, `[normalize.py:IMAGENET_STD]`,
  `[normalize.py:IMAGENET_NORM]`, `[../specs.py:NormalizationMode]`, `[../specs.py:PadMode]` — Deterministic
  `[0, 255] -> [0, 1]` float32 scaling (with optional unquantized `CONSTANT` border-value restoration via
  `source_valid_mask`), `mean_std` / `per_image` channel standardization, and trailing
  `[..., H, W, C] -> [..., C, H, W]` transposition.
- `[photometric.py:ColorJitterOp]`, `[photometric.py:RandomGrayscaleOp]`, `[photometric.py:SolarizeOp]`,
  `[photometric.py:GaussianBlur9x9Op]`, `[photometric.py:DINOv2PhotometricOp]`,
  `[photometric.py:PhotometricDistortionOp]`, `[photometric.py:rgb_to_hsv]`, `[photometric.py:hsv_to_rgb]`,
  `[photometric.py:rgb_to_grayscale_3ch]`, `[photometric.py:adjust_brightness]`, `[photometric.py:adjust_contrast]`,
  `[photometric.py:adjust_saturation]`, `[photometric.py:adjust_hue]`, `[photometric.py:solarize_image]`,
  `[photometric.py:gaussian_blur_9x9]` — Pure-JAX `[0, 1]` float32 per-sample photometric ops (with per-sample/crop
  random op-order permutation in `ColorJitter`), BT.601 luminance grayscale, unconditional dense 2-pass separable 9x9
  Gaussian blur, valid-mask-aware dense photometric distortion, and DINOv2 asymmetric per-crop transforms (applying blur
  with probability `p`, matching the intended BYOL/DINO/DINOv2 design).
- `[masking.py:IBOTBlockMaskOp]`, `[masking.py:sample_ibot_block_mask]`, `[masking.py:sample_ibot_block_masks_batch]`,
  `[masking.py:compute_ibot_mask_weights]` — Static-shape pure-JAX BEiT/iBOT rectangular block masking (`lax.scan`,
  10-failure bailout, zero `while_loop`) with shard-local ratio stratification matching `dinov2/data/collate.py`,
  emitting `ibot_masks` (`bool[B, n_global, H_p, W_p]`) and `ibot_mask_weights` (`float32` inverse-count weights).
- `[mixing.py:RandomErasingOp]`, `[mixing.py:random_erasing_batch]`, `[mixing.py:PrepareLabelsOp]`,
  `[mixing.py:MixupCutMixOp]`, `[../../core/protocols.py:LabelMixMode]` — Pure-JAX NHWC/NCHW `RandomErasing`,
  deterministic label preparation/smoothing with optional `metadata["hard_label"]` retention, and `per_device`/`global`
  padding-mask-aware Mixup/CutMix built on `justdata.jax.mixing`.
- `[targets.py:ExpandTargetIndexMapOp]`, `[targets.py:expand_target_index_map]` — Late expansion of compact
  `int16[B, H, W]` `target_index_map` (`-1` void) into `bool[B, T, H, W]` `targets["masks"]` with sentinel-row masking.
- `[geometry.py:upsample_logits_to_canvas]` — Static-shape bilinear/configurable upsampling of 3D or 4D floating-point
  logits (`[H, W, C]`, `[C, H, W]`, `[B, H, W, C]`, or `[B, C, H, W]`) to a fixed Python-integer `(canvas_h, canvas_w)`.
- `[pipelines.py:build_classification_device_stage]`, `[pipelines.py:build_dinov2_device_stage]`,
  `[pipelines.py:build_segmentation_device_stage]`, `[pipelines.py:build_panoptic_device_stage]` — `DeviceStage`
  compilers accepting duck-typed vision specs or explicit keyword overrides (including `photometric` and `augment_eval`
  overrides on `build_classification_device_stage`).

## Invariants

- **Pure-JAX Device Boundary**: Exempt from Ruff `TID251`; imports `jax`, `justdata.core.protocols`,
  `justdata.core.specs`, `justdata.jax.*`, and shared normalization constants/aliases from `justdata.vision.specs` (in
  `normalize.py`, which transitively imports `justdata.vision.host.{geometry,panoptic_targets,semantic_targets}`), with
  no direct Pillow, OpenCV, TensorFlow, or PyTorch usage; never loaded inside spawned Grain workers (enforced by
  `justdata.core.engine.assert_worker_isolation`).
- **Exact Scaling, Normalization & Layout Contracts**: `[normalize.py:scale_uint8_to_float32]` divides by `255.0` and,
  under `image_pad_mode == "CONSTANT"` with `source_valid_mask`, restores exact unquantized `image_pad_value / 255.0` on
  invalid border pixels; `[normalize.py:normalize_per_image]` floors per-channel std at `1 / sqrt(H * W)` and maps
  constant channels to `0.0`; `[normalize.py:NormalizeImage]` supports 3D, 4D, and 5D (`[B, V, H, W, C]`) channel-last
  inputs; `[normalize.py:permute_nhwc_to_nchw]` requires rank >= 3.
- **Op-Owned Multi-View Handling**: Multi-view `[B, V, H, W, C]` eval batches are handled inside each `DeviceOp`
  (rank-generic broadcasting, nested `jax.vmap` over samples then views, or axis-aware transposes); `DeviceStage` adds
  no `vmap`.
- **Branchless Photometric & Blur Execution**: `[photometric.py:gaussian_blur_9x9]` executes an unconditional dense
  2-pass 9-tap separable convolution (`sigma == 0.0` yields an exact Dirac delta kernel) across `REFLECT`, `SYMMETRIC`,
  or `CONSTANT` padding; `[photometric.py:PhotometricDistortionOp]` computes contrast luminance mean strictly over
  `source_valid_mask` (with empty-mask guard) and restores `CONSTANT` border pixels;
  `[pipelines.py:_build_dense_device_stage_common]` forbids setting both `photometric` and `color_jitter`, and
  `[pipelines.py:build_segmentation_device_stage]` forbids both `photometric` and `color_jitter` when
  `recorded_geometry=False`; `[pipelines.py:build_classification_device_stage]` raises `ValueError` for a `color_jitter`
  (keyword or spec) unless `augment_type="color_jitter"`.
- **Zero-Collective Scoped Mixing & Padding Safety**: `[mixing.py:MixupCutMixOp]` delegates to
  `justdata.jax.mixing.apply_scoped_batch_mix` with `sample_beta` and `sample_valid_partner_indices` so `per_device`
  mixing emits zero cross-device collectives, zero-fills converted sparse labels on padded rows, and leaves padded rows
  and `<= 1`-valid-row shards unchanged; `[mixing.py:RandomErasingOp]` masks erased pixels by `padding_mask`;
  `[mixing.py:PrepareLabelsOp]` and `[mixing.py:MixupCutMixOp]` require `num_classes` whenever
  `label_mode='single_label'` activates one-hot, smoothing, BCE, or mixing.
  `[pipelines.py:build_classification_device_stage]` adds neither op with `labeled=False` and raises `ValueError` when
  Mixup/CutMix would be active, since `MixupCutMixOp` silently skips image mixing on label-free batches.
  `[masking.py:IBOTBlockMaskOp]` (`scope="per_batch"`) stratifies target ratios across valid global crops per shard via
  `jax.vmap` with zero cross-device collectives under `mixing_scope="per_device"`, always zeroes `ibot_masks` and
  `ibot_mask_weights` on `padding_mask == False` rows without letting padded rows steal masked slots, and skips silently
  when `global_crops` is absent.
- **Late HBM-Safe Target Expansion & Static Shapes**: `[pipelines.py:build_segmentation_device_stage]` and
  `[pipelines.py:build_panoptic_device_stage]` place `[targets.py:ExpandTargetIndexMapOp]` last in `DeviceStage` so 4D
  boolean `targets["masks"]` never inflate intermediate HBM, and `[targets.py:ExpandTargetIndexMapOp]` masks
  `padding_mask == False` sentinel rows to `-1` (all-`False`) before expansion;
  `[geometry.py:upsample_logits_to_canvas]` requires floating-point inputs and positive Python-integer `canvas_size` to
  avoid dynamic-shape XLA recompilations.
  - `[targets.py:ExpandTargetIndexMapOp]` reads `target_index_map` from the `targets_key` (`"targets"`) mapping when it
    holds `index_map_key` (`"target_index_map"`), else from the top-level batch, returning the batch unchanged when
    neither holds it; it masks only when `padding_mask` is a `[B]` vector matching the map's batch dimension, writes the
    `-1`-masked map back to each place that held it, stores masks under `masks_key` (`"masks"`) in a copy of the targets
    mapping (creating `{masks_key: masks}` when `batch[targets_key]` is not a mapping), and never passes
    `target_valid_mask` to the kernel because host-built maps hold only active slot indices.
  - `[targets.py:expand_target_index_map]` raises `ValueError` for a non-positive or non-`int` `max_targets` or a map of
    rank other than 2 or 3, and `TypeError` for a non-integer dtype. `[geometry.py:upsample_logits_to_canvas]` raises
    `ValueError` unless `canvas_size` is a pair of positive `int`s, `method` is a non-empty string, and logits are 3D/4D
    with positive dimensions, and `TypeError` for non-`bool` `channels_first`/`antialias` or non-floating logits; it
    returns input already at the canvas shape unchanged, else calls `jax.image.resize`.

## Side Effects

- **JAX/XLA Tracing & Compilation**: Calling `DeviceStage` ops or pure array functions inside `jax.jit` populates JAX
  compilation caches and allocates device buffers; all functions and frozen `DeviceOp` dataclasses are otherwise
  referentially transparent and never mutate caller batch dicts or arrays in place.

## Verification

- Run:
  `XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/test_ibot_masking.py tests/test_vision_mixing.py tests/test_transforms.py tests/test_classification.py tests/test_segmentation.py`
- Run: `uv run pytest tests/test_pipelines.py tests/test_import_firewall.py`
