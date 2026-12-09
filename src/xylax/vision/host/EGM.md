# `xylax.vision.host`

## Overview

JAX-, SciPy-, TensorFlow-, and PyTorch-free CPU host transforms for vision pipelines running inside Grain worker
processes. Owns bounded image/mask decoding, classification/DINOv2/eval-view crops, CPU Pillow RandAugment and
TrivialAugment, recorded dense geometry with semantic, panoptic, instance, depth, flow, and camera target families,
Poisson blending, stateless instance compositing, reflect-101 image filters, color-space transforms, horizon geometry,
bounding-box heatmaps, corruptions, and benchmark catalog record sources (Zenodo, WILDS, SHIFT).

## Interface

- **Lazy Package Facade (`__init__.py`)**: Exposes host classes, functions, and constants via PEP 562 `__getattr__` (as
  does `sources/__init__.py`), so importing the package, `decode`, `geometry`, the four target-family modules,
  `poisson`, `heatmaps`, `horizon`, or `sources.*` loads neither Pillow nor OpenCV. `crops`, `auto_augment`, and
  `compositing` import Pillow at module scope, `filters` (and so `colorspace` and `compositing`) imports OpenCV, and the
  `corruptions` package eagerly imports its Pillow/OpenCV operator submodules.
- **Bounded Decoding (`decode.py`)**:
  - Bomb guards `[decode.py:MAX_IMAGE_BYTES]` (`256 MiB`), `[decode.py:MAX_IMAGE_DIM]` (`32_768`),
    `[decode.py:MAX_IMAGE_PIXELS]` (`64_000_000`; `max_bytes`/`max_dim`/`max_pixels` arguments may only tighten them),
    and validators `[decode.py:validate_image_dimensions]`, `[decode.py:validate_image_bytes]`,
    `[decode.py:validate_image_file]`. `decode.__all__` also exports the private originals `_MAX_IMAGE_BYTES`,
    `_MAX_IMAGE_DIM`, and `_MAX_IMAGE_PIXELS` that the public caps alias.
  - `[decode.py:_resolve_limits]` resolves the optional overrides against those caps (`ValueError` outside `[1, cap]`)
    and is shared with `./sources/wilds.py`, which calls it to fail fast at source construction.
  - Decoders `[decode.py:normalize_rgb_array]`, `[decode.py:decode_rgb_bytes]`, `[decode.py:decode_rgb_file]`,
    `[decode.py:decode_rgb_payload]`, `[decode.py:decode_mask_png]`, `[decode.py:decode_mask_payload]`,
    `[decode.py:decode_panoptic_mask_payload]`, and `HostTransform` `[decode.py:DecodeVisionImage]` (default
    `mask_dtype="auto"`; always pops top-level `"path"`, decoding it when the image is absent or `None` and recording
    `metadata["path"]` / `metadata["filename"]` when absent; skips `None` masks).
  - Mode aliases `[decode.py:MaskDtype]` (`"uint8"`, `"uint16"`; strict PNG bit depth), `[decode.py:PngMaskDecodeMode]`
    (adds `"auto"`), and `[decode.py:MaskDecodeMode]` (adds `"panoptic"`); every mask decoder returns a contiguous 2-D
    `[H, W]` array and also accepts `np.uint8` / `np.uint16` dtypes.
- **Crops & Eval Views (`crops.py`)**: Re-exported `[../specs.py:resolve_eval_resize_size]`,
  `[crops.py:eval_view_count]`, `[crops.py:eval_view_descriptors]`, shared crop helpers
  (`[crops.py:validate_crop_params]`, `[crops.py:apply_paired_crop_uint8]`), uint8 resize/crop primitives
  (`[crops.py:resize_rgb_uint8]`, `[crops.py:resize_short_side_uint8]`, `[crops.py:center_crop_uint8]`,
  `[crops.py:sample_random_resized_crop_box]`, `[crops.py:random_resized_crop_uint8]`,
  `[crops.py:random_crop_with_pad_uint8]`), `HostTransform`s `[crops.py:ClassificationCropTransform]`,
  `[crops.py:EvalCropTransform]`, `[crops.py:EvalViewTransform]`, `[crops.py:DINOv2MultiCropTransform]`, plus
  re-exported mode aliases and validation sets (`CropType`, `EvalViewMode`, `InterpolationMode`, `PadMode`,
  `VALID_CROP_TYPES`, `VALID_EVAL_VIEW_MODES`, `VALID_INTERPOLATIONS`, `VALID_PAD_MODES`).
- **CPU Auto-Augment (`auto_augment.py`)**: 14-op `[auto_augment.py:RAND_AUGMENT_OPS]`, 5 spatial
  `[auto_augment.py:RAND_AUGMENT_SPATIAL_OPS]`, functional ops `[auto_augment.py:apply_pil_op]`,
  `[auto_augment.py:apply_rand_augment]`, `[auto_augment.py:apply_trivial_augment]`, and `HostTransform`s
  `[auto_augment.py:RandAugment]`, `[auto_augment.py:TrivialAugment]`, `[auto_augment.py:TrivialAugmentWide]`.
- **Recorded Dense Geometry (`geometry.py`)**: `[geometry.py:DenseGeometryConfig]`, `[geometry.py:train_input_size]`,
  `[geometry.py:eval_resized_size]`, `[geometry.py:resolve_eval_canvas]`, `[geometry.py:sample_dense_geometry]`,
  `[geometry.py:center_dense_crop]`, `[geometry.py:validate_dense_sample]`, `[geometry.py:replay_dense_geometry]`,
  `[geometry.py:restore_dense_scores]`, `[geometry.py:restore_dense_predictions]`, `[geometry.py:restore_flow]`,
  `[geometry.py:restore_boxes]`, `[geometry.py:restore_intrinsics]`, `[geometry.py:restore_boxes_3d]`,
  `[geometry.py:SpatialView]` (field kinds `image`, `categorical`, `float_map`, `vector_map`, `boxes`, `intrinsics`,
  `boxes_3d`, `extrinsics`; interpolation alias `[geometry.py:MapInterpolation]`), `[geometry.py:read_original_mask]`
  (delegating to `decode_mask_payload` with `"panoptic"` for `key="panoptic_mask"`, else `"auto"`),
  `[geometry.py:dense_views_from_files]` (returning a lazy `from_columns` path source, rejecting symlinked files unless
  `allow_symlinks=True`, forwarding raw per-record `seeds` (int or length-2 integer, normalized once by
  `DenseGeometryTransform`), and a `[geometry.py:DecodeAndDenseGeometryTransform]` that decodes with `DecodeVisionImage`
  before applying the pure `DenseGeometryTransform` after `validate_dense_sample`; `mask_paths` requires a family whose
  `input_keys` hold `mask`), and `HostTransform`s `[geometry.py:ValidateDenseSample]`,
  `[geometry.py:DenseGeometryTransform]`, `[geometry.py:PairedSegmentationCropTransform]`,
  `[geometry.py:PairedSegmentationEvalTransform]`, lazy re-export `[geometry.py:decode_mask_png]`, plus the
  `[geometry.py:CropType]`, `[geometry.py:PadMode]`, and `[geometry.py:InterpolationMode]` aliases (module-level exports
  re-exported by `[../specs.py]`, not exposed on `vision/host/__init__.py`) and the persisted
  `[geometry.py:_PAD_MODE_CODES]` table.
- **Dense Target Families (`semantic_targets.py`, `panoptic_targets.py`, `instance_targets.py`, `field_targets.py`)**:
  Frozen `[_targets.py:_TargetFamilyConfig]`s implementing `[geometry.py:TargetFamily]` (host-leaf schemas typed
  `[geometry.py:FamilySchema]`; `VisionDenseSpec` adds the device `masks` leaf from each family's `index_map`), each
  writing one batch key named after it: `[semantic_targets.py:SemanticTargetConfig]` (`semantic`),
  `[panoptic_targets.py:PanopticTargetConfig]` (`panoptic`), `[instance_targets.py:InstanceTargetConfig]` (`instances`;
  overflow alias `[instance_targets.py:InstanceOverflowPolicy]`), `[field_targets.py:DepthTargetConfig]` (`depth`),
  `[field_targets.py:FlowTargetConfig]` (`flow`), and `[field_targets.py:CameraTargetConfig]` (`camera`).
  - `[semantic_targets.py:expand_target_index_map]`, `[semantic_targets.py:semantic_map_to_targets]`,
    `[semantic_targets.py:semantic_class_map]` (index map back to `int32` class values, `-1` to `ignore_value`);
    semantic and panoptic share packed leaves through `[_targets.py:_packed_target_schema]` and pixel validity through
    `[geometry.py:SpatialView.label_valid_mask]` (source-backed, labelled, annotation-valid). Each pixel's supervision
    ships once: semantic always packs and ships no class map or `pixel_valid_mask` (`expand_masks` gates only the device
    `masks`), and panoptic (which always ships its raw `mask` ids) ships `pixel_valid_mask` only without `emit_targets`,
    so `-1` in a packed `target_index_map` is the family's supervision mask and records with and without a mask batch
    together.
  - `_targets.py` (no family imports a sibling family) holds the int16 capacity `_MAX_INT16_TARGETS` (`32767`) and
    `_require_target_capacity`, `_class_values`, `_pad_rows`, the finite-`float32` coercion `_finite_float32`, and the
    nested `instances` / `camera` input readers `_nested_inputs` / `_required_field`; config validation uses
    `xylax.core.specs` `_require_*` validators.
  - `[panoptic_targets.py:OverflowPolicy]`, `[panoptic_targets.py:decode_panoptic_rgb]`,
    `[panoptic_targets.py:validate_panoptic_sample]`, `[panoptic_targets.py:panoptic_map_to_semantic]`,
    `[panoptic_targets.py:panoptic_map_to_targets]`.
- **Signal Processing, Color, Blending & Compositing**:
  - `[filters.py:reflect_indices]`, `[filters.py:reflect_pad_hwc]`, `[filters.py:gaussian_kernel_1d]`,
    `[filters.py:depthwise_hwc]`, `[filters.py:gaussian_blur_hwc]`, `[filters.py:correlate_hwc]`,
    `[filters.py:splat_points]`, `[filters.py:gaussian_filter2d]`.
  - `[colorspace.py:MINKOWSKI_ORDER]`, `[colorspace.py:GREY_EDGE_SIGMA_PER_1024_PX]`, `[colorspace.py:srgb_to_linear]`,
    `[colorspace.py:linear_to_srgb]`, `[colorspace.py:rgb_to_lab]`, `[colorspace.py:lab_to_rgb]`,
    `[colorspace.py:estimate_illuminant]`.
  - `[horizon.py:Horizon]`, `[horizon.py:horizon_coordinates]`, `[horizon.py:horizon_pixel_coordinates]`.
  - `[poisson.py:ERODE_ITERATIONS]`, `[poisson.py:solve_poisson_dirichlet]`, `[poisson.py:clone_bounds]`,
    `[poisson.py:clone_region]`, `[poisson.py:seamless_clone]`.
  - `[compositing.py:COMPOSITE_VERSION]`, `[compositing.py:LABEL_ALPHA_THRESHOLD]`, `[compositing.py:REFERENCE_WIDTH]`,
    `[compositing.py:PLACEMENT_SCALES]`, `[compositing.py:BLENDING_MODES]`, `[compositing.py:Instance]`,
    `[compositing.py:PlacementRule]`, `[compositing.py:BlendingRule]`, `[compositing.py:CompositeDescriptor]`,
    `[compositing.py:PasteRecord]`, `[compositing.py:CompositeResult]`, `[compositing.py:composite_instances]`.
  - `[heatmaps.py:bboxes_to_heatmaps]`, `[heatmaps.py:bboxes_to_gaussian_heatmaps]`.
- **Subdirectories**:
  - `./corruptions/EGM.md`: 19 registered Mini-C, standard, and continuous-strength photometric image corruptions and
    stack execution.
  - `./sources/EGM.md`: Zenodo, WILDS, and SHIFT catalog `RecordSource` adapters (generic sources live in
    `xylax.sources`).

## Invariants

- Single-view classification eval uses torchvision floor sizing of the long edge and rounded half-offsets. The RSB
  increasing RA policy uses the timm 0–10 scale; the default native policy retains its 31 bins.

- Semantic encoding runs once during family preparation, before nearest-neighbor geometry replay or a host-preprocessed
  cache. COCO segment rows are converted to columns at the same boundary.

- `SemanticTargetConfig.decode_mask` also decodes original-resolution ground truth for evaluation. An optional
  `foreground_threshold` binarizes achromatic masks before geometry. Only explicit `metadata.known_background` permits
  synthesizing a supervised zero map for a missing binary mask.

- `[field_targets.py:UncertaintyTargetConfig]` preserves discrete uint8 levels independently of semantic supervision
  (`uncertainty.map`, `uncertainty.available`). `[geometry.py:restore_dense_ids]` shares the full-frame evaluation
  inverse with `restore_dense_scores` but nearest-resamples integer IDs without floating-point conversion.

- **Strict Import Firewall**: No module under `src/xylax/vision/host/` may import `jax`, `jaxlib`, `scipy`,
  `tensorflow`, `tensorflow_datasets`, `torch`, `torchcodec`, or `grain`. The package facades (PEP 562) and `geometry`
  and the target-family modules, which `../specs.py` imports eagerly, keep Pillow/OpenCV lazy.

- **Picklable Stateless `HostTransform`s**: Every host transform is a frozen dataclass returning owned, contiguous NumPy
  arrays and using only the passed record-addressed `np.random.Generator` (never global RNG state).

- **Decompression Bomb & Strict Mask PNG Validation**: `decode.py` inspects encoded byte size and image headers before
  pixel allocation (`<= 256 MiB`, `<= 32,768` per axis, `<= 64,000,000` pixels). `decode_mask_png` validates the 16-byte
  PNG signature and IHDR header to accept only 8-bit or 16-bit grayscale masks without lossy conversion; `"auto"` keeps
  materialized `uint8`/`uint16`/`int16`/`int32`/`int64` masks (including negative ignore ids) unchanged, and
  `"panoptic"` decodes COCO RGB/RGBA PNGs as `R + 256*G + 65536*B` (`int64`). `normalize_rgb_array` raises on
  non-finite, negative, or `> 255` pixels instead of clipping. `_as_rgb_image` calls `image.load()` before checking the
  Pillow mode, because the ICO, ICNS, and JPEG 2000 plugins settle their mode only while loading;
  `[decode.py:_pil_to_rgb_uint8]` validates an already-decoded PIL image's dimensions against the caps before RGB
  conversion.

- **Mask Payload Acceptance**: `[decode.py:decode_mask_payload]` (`"auto"`) decodes PNG bytes, paths, and
  `{bytes, path}` mappings via single-channel `decode_mask_png`; PIL images must be grayscale `L`/`I;16`/`I;16B`/
  `I;16L`/`I`; `[H, W]` or `[H, W, 1]` arrays are squeezed to 2-D, bool arrays cast to `uint8`, and non-integer arrays
  or dtypes other than `uint8`/`uint16`/`int16`/`int32`/`int64` raise `ValueError`.
  `[decode.py:decode_panoptic_mask_payload]` decodes 8-bit RGB/RGBA PNGs, RGB/RGBA PIL images, and `uint8[H, W, 3|4]`
  arrays via `decode_panoptic_rgb`, casts 8/16-bit grayscale PNGs, grayscale PIL images, and integer arrays to `int64`,
  and raises `ValueError` for any other PIL mode (`P` included), bool array, or non-integer array.

- **Crop Placement**: `[crops.py:_eval_view_crop_boxes]` places `multi_crop` views as one center crop at `num_crops=1`,
  4 corners + center at `num_crops=5`, otherwise `np.linspace`-spaced crops in one row (column) when only `W` (`H`)
  exceeds the crop size, else a `ceil(sqrt(num_crops))`-column grid read row-major and truncated to `num_crops`.
  `[crops.py:DINOv2MultiCropTransform]` (default `global_crop_size=224`, `local_crop_size=98`) resizes each sampled
  RandomResizedCrop box to the crop size in a single Pillow `resize(..., box=...)` call.

- **Recorded-Geometry Safety**:

  - `auto_augment.py` uses a 31-bin scale (`_B = 30.0`), rejects spatial ops on recorded-geometry or panoptic samples
    (`_assert_non_recorded_sample`: a `geometry`, `panoptic_mask`, or `segments` key, since every recorded replay emits
    `geometry`), and optionally synchronizes masks with nearest-neighbor resampling (`apply_to_mask=True`) only for
    non-recorded segmentation.
  - `geometry.py` samples coordinates in `np.float64`, emits purely spatial version-3 numeric `"geometry"` sample
    payloads (replay and restoration also accept version 1 and 2 records, ignoring their label fields), and
    `restore_dense_scores` resizes via OpenCV `cv2.INTER_LINEAR` while enforcing `is_training=False`, unflipped, no
    pre-pad, and full eval crop. Every OpenCV float resize goes through `[geometry.py:_cv2_bilinear]`, which restores
    the dropped single-channel axis and chunks at OpenCV 5's 128-channel matrix limit (`CV_CN_MAX`).
    `[geometry.py:_bilinear_window_no_antialias]` (`image_antialias=False`) resizes a full window by converting the
    `uint8` image to `float32`, applying `cv2.INTER_LINEAR`, and rounding (`np.rint`, clipped to `[0, 255]`) back to
    `uint8`; partial windows apply the same half-pixel bilinear grid in NumPy to the native-dtype source rectangle their
    taps span (a crop never casts the whole frame; `uint8` taps promote exactly). Both paths live in the `float32` core
    `[geometry.py:_bilinear_window]`, which `SpatialView.float_map` reuses unrounded, so its output never depends on the
    record's window for any channel count.
  - `SpatialView` maps continuous original coordinates as `x' = ax x + bx`, `y' = ay y + by` (`ax < 0` under a flip),
    from `[geometry.py:_affine_coefficients]`, which forward maps and the `restore_*` inverses share. Float maps never
    rescale values; their validity is `source_valid_mask` AND the source validity of the nearest pixel or of every
    positively weighted bilinear tap, with `fill` elsewhere; `finite=True` also invalidates source pixels with a
    non-finite channel (checked on the samples for `"nearest"`, which copies values). `categorical` takes a `bool` fill
    for a boolean map and an `int` fill that fits a `_CATEGORICAL_DTYPES` map, else raises, because padding would wrap
    it. Nearest fields gather through `[geometry.py:_gather]` (a strided slice when the indices step evenly, else
    row-major `take`), always into a new C-contiguous array. `vector_map` (`[H, W, 2]` only) scales `(dx, dy)` by
    `(ax, ay)` in place. `boxes` clip to the bounding rectangle of `source_valid_mask` and report clipped / unclipped
    mapped area. Under a flip the camera frame is mirrored across `x = 0`: `intrinsics` returns
    `A K diag(sign(ax), 1, 1)`, `boxes_3d` negates the center x and maps rotation `R` to `M R M_lat`
    (`M = diag(-1, 1, 1)`, `M_lat = diag(1, 1, -1)`), and `extrinsics` right-multiplies `diag(-1, 1, 1, 1)`. `boxes_3d`
    and `restore_boxes_3d` return every quaternion with the canonical sign `w >= 0`, flipped or not. `restore_flow`
    keeps the `restore_dense_scores` evaluation contract; `restore_boxes`, `restore_intrinsics`, and `restore_boxes_3d`
    accept any record.
  - `[geometry.py:DenseGeometryConfig.validate]` requires positive integer `train_crop_size`, `eval_long_side`, and
    `patch_size`, exactly one of `train_resize_range` (two ordered positive ints) and `train_scale_range` (two ordered
    positive finite numbers), `horizontal_flip_probability` in `[0, 1]`, boolean `eval_upscale` and `image_antialias`,
    an `eval_canvas` (when set) of two positive integers divisible by `patch_size`, an `image_pad_mode` in `PadMode`,
    and three finite `image_pad_value` entries in `[0, 255]`.
  - `[geometry.py:_normalize_seed_pair]` masks int64-range seed values to `uint64` words before `SeedSequence` (so equal
    `int32`/`int64` seeds match), and `[geometry.py:_resolve_rng]` accepts at most one of `seed`/`rng`. The semantic
    family's validation also raises when `ignore_value` lies outside the mask dtype range.
    `[geometry.py:center_dense_crop]` scales the original-frame point to the resized frame in `float64`, shifts it by
    `pre_padding`, sets the corner to `floor(point - size / 2 + 0.5)` plus the integer `offset`, and clips it to valid
    corners.
  - In training, `[geometry.py:DenseGeometryTransform]` with `record_seeds` looks up
    `record_seeds[int(metadata["example_id"])]`, else `record_seeds[global_record_index]`, else raises `ValueError`; its
    `is_stochastic` is `is_training and record_seeds is None`.
  - `[geometry.py:validate_dense_sample]` raises `ValueError` naming the family and key when a family's
    `required_input_keys` entry is absent or `None`; `[geometry.py:replay_dense_geometry]` (validation then
    `[geometry.py:_replay_prepared]`) raises rather than overwrite an existing sample key with a family output.
    Validation runs once per sample per pass: `DenseGeometryTransform` replays input that `ValidateDenseSample` (or its
    cached output, or `DecodeAndDenseGeometryTransform`) already prepared and never re-validates (composing it without
    `ValidateDenseSample` is unsupported), and family replay packs targets through the private `_pack_semantic` /
    `_pack_panoptic` without re-validating. `ValidateDenseSample.to_dict` describes each family by its `prepare_fields`
    only (the preprocess cache fingerprint), while `DenseGeometryTransform.to_dict` describes full family configs. With
    `keep_original_annotations`, `ValidateDenseSample` also stores the validated inputs as
    `original[<family>][<input key>]` (and `original["annotation_valid_mask"]`), which replay passes through.
  - `[instance_targets.py:InstanceTargetConfig]` accepts only the `instances` fields `boxes`, `class_ids`, `track_ids`,
    `boxes_3d`, `mask_index_map` (dropping disabled ones in `prepare`), keeps rows in input order, filters by clipped
    width/height `>= min_box_size`, visible fraction `>= min_visible_fraction`, and (with `masks`) at least one replayed
    mask pixel, then pads to `max_instances` (`<= 32767`); `"error"` overflow raises with count and capacity (the engine
    adds the record id), `"keep_largest"` keeps the largest clipped boxes with stable ties and reports `num_overflow`.
    The replayed `mask_index_map` is renumbered to kept rows (`-1` elsewhere). Depth validity is finite, `> min_depth`,
    and `<= max_depth` when set; flow validity is finite; neither honors `annotation_valid_mask`, which only semantic
    and panoptic validity compose.
  - `semantic_targets.py` (sparse `class_values` slot indices `0..len(class_values)-1`) and `panoptic_targets.py`
    (contiguously packed active target indices `0..count-1`) store masks as compact `int16[H, W]` `target_index_map`
    arrays (`-1` for void, cap `32767` targets); `decode_panoptic_rgb` uses exact `R + 256*G + 65536*B` (`int64`).
    Semantic label checks and slot packing of `uint8`/`uint16` masks use per-value lookup tables; other dtypes use
    `np.unique` / `searchsorted`. `[semantic_targets.py:expand_target_index_map]` requires a positive `int`
    `max_targets` and an integer rank-2 (`[H, W] -> [T, H, W]`) or rank-3 (`[B, H, W] -> [B, T, H, W]`) map, raising
    `ValueError` or `TypeError` otherwise. `[panoptic_targets.py:validate_panoptic_sample]` requires a positive
    `[H, W, 3]` image, a non-negative `uint8`/`uint16`/`int16`/`int32`/`int64` `[H, W]` `panoptic_mask` of the image
    size, an optional boolean `annotation_valid_mask` of that size, and `segments` holding exactly `segment_ids`,
    `category_ids`, `is_crowd`, `valid_mask` (or those plus both `area` and `bbox`) as equal-length 1-D arrays.

- **Non-Recorded Paired Segmentation**: `[geometry.py:PairedSegmentationCropTransform]` modes: `"none"` resizes to the
  `image_size` square without RNG; `random_resized` and `random_resized_hvflip` crop one shared box; `random_pad` first
  resizes to the square when either padded side is shorter than `image_size`, pads the image with `pad_mode` and the
  mask with `mask_fill_value`, then crops one shared window; `random_hflip` and `resize_random_hflip` resize to the
  square; `random_rot90_hflip` rotates by `k` quarter turns before the square resize. Every mode except `"none"` applies
  one shared `horizontal_flip_probability` draw (before the resize for `random_rot90_hflip`), and
  `random_resized_hvflip` adds a shared `vertical_flip_probability` draw.
  `[geometry.py:PairedSegmentationEvalTransform]` with `patch_align=True` and no `eval_canvas` stores the resolved
  patch-aligned square back into `eval_canvas`.

- **Non-Mutating Numerical Primitives**: `poisson.py` solves 2D Dirichlet Poisson systems in pure-NumPy `float64` DST-I
  (`ERODE_ITERATIONS = 3`) without mutating caller masks; `filters.py` `gaussian_blur_hwc` (`cv2.filter2D`) and
  `correlate_hwc` (2D `rfft`) pre-pad with reflect-101 `reflect_pad_hwc` and keep spatial size, `depthwise_hwc` is an
  unpadded VALID correlation (callers pre-pad its input), and all three return `float32`, while `gaussian_filter2d` pads
  with `PadMode` `REFLECT` (default, reflect-101), `SYMMETRIC`, or `CONSTANT`, computes in `float32` or the input's
  floating dtype, and returns the input shape and dtype (uint8 truncation included); `compositing.py`
  (`COMPOSITE_VERSION = "2.1.0"`) runs stateless PCG64 object/null-paste compositing; `horizon.py:Horizon` requires
  finite `left_row`/`right_row` and paired (`None` or finite `> 0`) `camera_height_m`/`focal_length_px`.

## Side Effects

- `decode_rgb_file`, `validate_image_file`, `decode_rgb_payload`, `decode_mask_payload`, `decode_panoptic_mask_payload`
  (path and `{path}` mapping payloads), `read_original_mask`, `dense_views_from_files`, the `DecodeVisionImage` /
  `DecodeAndDenseGeometryTransform` transforms (when given a path), and the semantic and panoptic families' `prepare`
  (run by `ValidateDenseSample`, for path mask payloads) perform read-only local filesystem I/O (whereas
  `decode_mask_png` operates strictly on in-memory `bytes | bytearray | memoryview`).
- All other host transforms and numerical primitives are pure in-memory NumPy/Pillow/OpenCV computations with zero
  global state mutation.

## Verification

- Auto-augment & transforms:
  `uv run pytest tests/test_vision_host_auto_augment.py tests/test_transforms.py tests/test_gaussian_filter.py`
- Dense/panoptic geometry, targets, and replay:
  `uv run pytest tests/test_dense_geometry.py tests/test_semantic_targets.py tests/test_panoptic_targets.py tests/test_domain_shift_datasets.py`
- Instance, depth, flow, and camera families and the frozen semantic/panoptic oracle:
  `uv run pytest tests/test_dense_families.py tests/test_dense_numerical_parity.py`
- Compositing and import firewall: `uv run pytest tests/test_compositing.py tests/test_import_firewall.py`
- Poisson parity against OpenCV (opt-in `golden` marker):
  `uv run pytest -o addopts= -m golden tests/test_golden_poisson.py`
