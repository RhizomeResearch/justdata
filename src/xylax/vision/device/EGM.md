# `xylax.vision.device`

## Overview

Pure-JAX device-side vision operations and `DeviceStage` builders for classification, DINOv2 asymmetric multi-crop SSL
(including stratified iBOT rectangular block masking), recorded-geometry dense target families, and non-recorded paired
segmentation. This package owns float32 `[0, 1]` scaling, channel normalization, NHWC-to-NCHW permutation, pointwise
photometric/blur/solarize augmentations, iBOT block masking, `RandomErasing`, label preparation, mesh-agnostic
zero-collective Mixup/CutMix, late 4D boolean target mask expansion, and static-shape logit upsampling. Host-side CPU
Pillow RandAugment and TrivialAugment live in [`../host/EGM.md`](../host/EGM.md), not here.

## Interface

- `[__init__.py:__all__]` — Re-exports 42 public symbols across `geometry`, `masking`, `mixing`, `normalize`,
  `photometric`, `pipelines`, and `targets`.
- `[normalize.py:ScaleUint8ToFloat32]`, `[normalize.py:NormalizeImage]`, `[normalize.py:PermuteNHWCToNCHW]`,
  `[normalize.py:scale_uint8_to_float32]`, `[normalize.py:normalize_mean_std]`, `[normalize.py:normalize_per_image]`,
  `[normalize.py:permute_nhwc_to_nchw]`, `[normalize.py:IMAGENET_MEAN]`, `[normalize.py:IMAGENET_STD]`,
  `[normalize.py:IMAGENET_NORM]`, `[../specs.py:NormalizationMode]`, `[../specs.py:PadMode]` — Deterministic
  `[0, 255] -> [0, 1]` float32 scaling (with optional unquantized `CONSTANT` border-value restoration via
  `source_valid_mask`), `mean_std`, `per_image`, or RxRx1 `sample_std` channel standardization, and trailing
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
- `[mixing.py:RandomErasingOp]`, `[mixing.py:random_erasing_batch]`, `[mixing.py:PrepareLabelsOp]` (re-exported from
  `xylax.jax.mixing` alongside `_prepare_target_labels`), `[mixing.py:MixupCutMixOp]`,
  `[../../core/protocols.py:LabelMixMode]` — Pure-JAX NHWC/NCHW `RandomErasing`, deterministic label
  preparation/smoothing with optional `metadata["hard_label"]` retention, and `per_device`/`global` padding-mask-aware
  Mixup/CutMix built on `xylax.jax.mixing`.
- `[targets.py:ExpandTargetIndexMapOp]`, `[targets.py:expand_target_index_map]` — Late expansion of a dense target
  family's compact `int16[B, H, W]` index map (`-1` void) into `bool[B, T, H, W]` `batch[family]["masks"]` with
  sentinel-row masking.
- `[geometry.py:upsample_logits_to_canvas]` — Static-shape bilinear/configurable upsampling of 3D or 4D floating-point
  logits (`[H, W, C]`, `[C, H, W]`, `[B, H, W, C]`, or `[B, C, H, W]`) to a fixed Python-integer `(canvas_h, canvas_w)`.
- `[pipelines.py:build_classification_device_stage]`, `[pipelines.py:build_dinov2_device_stage]`,
  `[pipelines.py:build_dense_device_stage]` — `DeviceStage` compilers accepting duck-typed vision specs; the
  classification and DINOv2 builders also take explicit keyword overrides (including `photometric` and `augment_eval` on
  `build_classification_device_stage`), while `build_dense_device_stage` takes only the spec and `mode`, reading
  `geometry` (pad mode/value, else `CONSTANT` zeros), `photometric`, `color_jitter`, normalization fields, and
  `target_families` when present.

## Invariants

- **Pure-JAX Device Boundary**: Exempt from Ruff `TID251`; imports `jax`, `xylax.core.protocols`, `xylax.core.specs`,
  `xylax.jax.*`, and shared normalization constants/aliases from `xylax.vision.specs` (in `normalize.py`, which
  transitively imports the JAX-free `xylax.vision.host.{decode,geometry,_targets}` and the four target-family modules),
  with no direct Pillow, OpenCV, TensorFlow, or PyTorch usage; never loaded inside spawned Grain workers (enforced by
  `xylax.core.engine.assert_worker_isolation`).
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
  `[pipelines.py:build_dense_device_stage]` forbids setting both `photometric` and `color_jitter`, and
  `[pipelines.py:build_classification_device_stage]` raises `ValueError` for a `color_jitter` (keyword or spec) unless
  `augment_type="color_jitter"`.
- **Zero-Collective Scoped Mixing & Padding Safety**: `[mixing.py:MixupCutMixOp]` delegates to
  `xylax.jax.mixing.apply_scoped_batch_mix` with `sample_beta` and `sample_valid_partner_indices` so `per_device` mixing
  emits zero cross-device collectives, zero-fills converted sparse labels on padded rows, and leaves padded rows and
  `<= 1`-valid-row shards unchanged; `[mixing.py:RandomErasingOp]` masks erased pixels by `padding_mask`;
  `[mixing.py:PrepareLabelsOp]` and `[mixing.py:MixupCutMixOp]` require `num_classes` whenever
  `label_mode='single_label'` activates one-hot, smoothing, BCE, or mixing.
  `[pipelines.py:build_classification_device_stage]` adds neither op with `labeled=False` and raises `ValueError` when
  Mixup/CutMix would be active, since `MixupCutMixOp` silently skips image mixing on label-free batches.
  `[masking.py:IBOTBlockMaskOp]` (default `scope="per_batch"`; `independent_crops=True` uses per-record keys for
  original iBOT) stratifies target ratios across valid global crops per shard via `jax.vmap` with zero cross-device
  collectives under `mixing_scope="per_device"`, always zeroes `ibot_masks` and `ibot_mask_weights` on
  `padding_mask == False` rows without letting padded rows steal masked slots, and skips silently when `global_crops` is
  absent.
- **Late HBM-Safe Target Expansion & Static Shapes**: `[pipelines.py:build_dense_device_stage]` appends one
  `[targets.py:ExpandTargetIndexMapOp]` per target family whose `index_map` is `(leaf, capacity)` (semantic
  `target_index_map` when `expand_masks=True`, panoptic `target_index_map` when `emit_targets=True`, instances
  `mask_index_map` when `masks=True`; depth, flow, and camera have none), last in `DeviceStage`, so 4D boolean
  `batch[family]["masks"]` never inflate intermediate HBM, and `[targets.py:ExpandTargetIndexMapOp]` masks
  `padding_mask == False` sentinel rows to `-1` (all-`False`) before expansion;
  `[geometry.py:upsample_logits_to_canvas]` requires floating-point inputs and positive Python-integer `canvas_size` to
  avoid dynamic-shape XLA recompilations.
  - `[targets.py:ExpandTargetIndexMapOp]` reads only `batch[targets_key][index_map_key]` (default `"target_index_map"`),
    raising `KeyError` naming both keys when `batch[targets_key]` is not a mapping holding it; it masks only when
    `padding_mask` is a `[B]` vector matching the map's batch dimension, writes the `-1`-masked map and the masks (under
    `masks_key`, `"masks"`) into a copy of the targets mapping, and never passes `target_valid_mask` to the kernel
    because host-built maps hold only active slot indices.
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

- Run (4-device zero-collective checks re-run themselves in one forced-4-device subprocess via
  `tests/sharding_harness.py`):
  `uv run pytest tests/test_ibot_masking.py tests/test_vision_mixing.py tests/test_transforms.py tests/test_classification.py tests/test_segmentation.py tests/test_dense_families.py`
- Run: `uv run pytest tests/test_pipelines.py tests/test_import_firewall.py`
