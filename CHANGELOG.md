# Changelog

## Unreleased

### Fixed

- **Frozen `"host_preprocessed"` caches keep host augment RNG streams:** With
  `CachePolicy(allow_stochastic_freeze=True)` and a stochastic `host_preprocess` op, the cached tail plan restarted
  `host_augment` at host `op_index` 0, reusing the frozen preprocess op's `PCG64` stream at epoch 0. `HostStage` now
  carries `op_index_offset`, which `load()` sets to the number of frozen stochastic preprocess ops, so cached epoch 0
  matches the uncached run.
- **`describe_upstream_host_plan` reproduces `load()` cache fingerprints:** The public helper omitted the device ops
  through the frontend cutpoint, so a `"device_frontend"` fingerprint built with it never matched the cache `load()`
  wrote. It now takes `device_ops=` (required for `"device_frontend"`, rejected otherwise) and is the descriptor
  `load()` itself uses; fingerprints of existing caches are unchanged.

### Changed

- `justdata.acoustic.configs.__all__` now lists all 18 acoustic `Literal` aliases.

## 2.0.0 — 2026-11-28

This breaking major release replaces the TensorFlow, `tf.data`, `torch`, and `torchcodec` runtime stack with a **Google
Grain + NumPy host layer** and a **pure-JAX device layer** across core, vision, and acoustic pipelines. All 47 built-in
presets (plus 5 explicit vision aliases), dense recorded-geometry segmentation and panoptic pipelines, vision and audio
corruptions, DCASE 2025 split-safety guards, offline inventory admission, stage-typed caching, committed-batch replay,
and all 26 external-oracle golden tests are preserved on the zero-TensorFlow runtime.

See [the v2.0 migration guide](docs/migration_v2.md) for a complete API-by-API upgrade map.

### Breaking Changes

- **New public loading API (`PipelineBundle`, `LoaderOptions`, `TopologySpec`):** `justdata.load`,
  `justdata.load_inventory`, and `justdata.load_replay_epoch` replace `load_ds`, `fetch_ds`, and `return_raw_ds=True` /
  `finalize_epoch`. Callers construct an immutable `PipelineBundle` holding zero OS resources and consume
  context-managed iterators via `bundle.iter_host()`, `bundle.iter_device()`, or `bundle.iter_ready()`, or fuse pure
  `bundle.device_transform(batch, bundle.run_key)` inside `@eqx.filter_jit` / `jax.jit` training steps. `LoaderOptions`
  is now the single owner of runtime execution parameters (`global_batch_size` required, `mode`, `seed`, `view`,
  `num_workers`, `drop_remainder`, `mixing_scope`, `metadata_mode`).
- **Declarative frozen `PipelineSpec` presets:** Vision and acoustic recipes are frozen `_SerializableConfig`
  `PipelineSpec` subclasses (`VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionSegmentationSpec`,
  `VisionPanopticSpec`, `AudioPreset`) registered in `PRESET_REGISTRY` with 5 explicit exact-key vision aliases
  (`cifar10`, `imagenet`, `imagenette`, `stanford_dogs`, `zenodo`). Construct and customize presets with
  `Spec.from_preset(...).replace(...)` instead of `get_pipeline(..., overrides=...)` or `smart_merge`. v2 preset hashes
  use `spec.preset_hash()` with the `"justdata.preset.v2:"` SHA-256 namespace.
- **Schema and inventory contract updates:** `ArraySpec` and `BatchSchema` replace `tf.TensorSpec` in
  `admit_inventory(..., output_signature=...)` and `PipelineBundle.{host_schema,device_schema}`. `InventoryFilter` now
  takes `(name, version, predicate)` instead of `(transformation_id, predicate)`. `InventorySource.adapter` accepts a
  callable or `None` only.
- **Explicit pre-index filtering only:** Post-index dynamic `filter_fn` is removed across all topologies. Load-time
  filtering uses serializable `MetadataFilter` (`filter_by_metadata`, `groupby_metadata`) via `pre_filter=` on `load`
  and `load_replay_epoch`, while admitted inventories enforce admission-time `InventoryFilter` and forbid post-admission
  `pre_filter` (`load_inventory` omits `pre_filter`; `load` and `load_replay_epoch` raise `ValueError`).
- **Vision API updates:** `EvalViewConfig` inherits `image_size` from `VisionClassificationSpec` (and uses `resize_size`
  or `val_resize_size`). Dense evaluation batches onto a static patch-aligned `eval_canvas` (with opt-in
  `justdata.vision.load_bucketed_eval` for multi-aspect datasets) and retrieves original-resolution ground truth on host
  via `justdata.vision.host.geometry.read_original_mask`. All vision corruption descriptors bump to version `2.0.0`.
- **Acoustic API updates:** `AudioPreprocessConfig.resampler` is restricted to `Literal["soxr", "identity"] = "soxr"`
  across all 27 acoustic presets. `MelConfig.filterbank_impl` replaces `"librosa"` with `"slaney"` (updating
  `panns_frontend()`). `justdata.acoustic.stats.compute_feature_stats` now accepts a single-host eval-mode
  `PipelineBundle`, validates DCASE split safety, and defaults `feature_key="features"` (was `"inputs"`) and
  `cutpoint="device_frontend"`. AST presets compile directly through `AudioPreset` without a separate `ast_pipeline`.
  `justdata.acoustic.corruptions` replaces the old `corruptions/` subpackage for `create_audio_corruption_datasets`.
- **Versioned v2 storage, cache, config, and replay schemas:** Persisted snapshots (`justdata.inventory.v2`), eager
  stage-typed caches (`justdata.cache.v2`), executed configs (`schema_version=2`), and replay cursors
  (`justdata.replay.v2`) use uncompressed Arrow IPC (`metadata.arrow` + `records.arrow` + `manifest.json`). Opening
  legacy v1 artifacts (`records.tfrecord`, `justdata.inventory.v1`, `justdata.cache.v1`, `justdata.replay.v1`) fails
  fast with `"unsupported_v1_format"`.

### Removed

- Removed `tensorflow`, `tensorflow-datasets`, `torch`, `torchcodec`, and `librosa` from base `justdata`, `[vision]`,
  `[acoustic]`, and `[hf]` runtime dependencies.
- Removed the `justdata.audio` v1 compatibility alias for `justdata.acoustic`.
- Removed `load_ds`, `fetch_ds`, `get_pipeline`, `smart_merge`, `configure_tensorflow_cpu`, `make_stats_iterator`,
  `ast_pipeline`, `justdata.core.adapters`, `justdata.core.presets`, `justdata.core.loader`, post-index `filter_fn`, v1
  in-graph lazy cache materialization, and the unused `justdata.vision.tasks.depth` stub.

### Added

- **Acyclic host/device architecture & import firewall:** Separated JAX- and SciPy-free host packages (`justdata.core`,
  `justdata.vision.host`, `justdata.acoustic.host`) from pure-JAX device packages (`justdata.jax`,
  `justdata.vision.device`, `justdata.acoustic.device`), enforced via Ruff `TID251`, subprocess isolation tests, and
  spawned Grain worker guards (including `grain._src.core.tree_lib` CPU-platform locking and per-thread
  BLAS/OpenMP/PyArrow/OpenCV threadpool clamping).
- **Grain random-access host engine (`justdata.core.engine`):** Stateless Feistel index shuffling, block-interleaved
  global-batch sharding with pre-stride sentinel `-1` tail padding, Repeated Augmentation (`num_repeats`), record-
  addressed `PCG64` host RNG, selective `SharedMemoryArray` IPC (`>= 64 KiB` leaves), Linux `/dev/shm` preflight checks,
  structured `HostWorkerError` attribution, and buffered main-process `MetadataSidecar` flushing.
- **Pure-JAX device runtime (`justdata.jax`):** Ordered `DeviceStage` of typed `DeviceOp`s, double-buffered async H2D
  `DevicePrefetcher` with per-leaf `NamedSharding` and rank-0 scalar replication, coordinate-folded Threefry PRNG,
  `topology_from_jax` (1D DDP and 2D `(dp, mp)` meshes), `justdata.jax.etl` batched JIT driver, and zero-collective
  GSPMD `[D, B_local]` `padding_mask`-aware batch mixing via fixed-step log-space Marsaglia-Tsang `sample_beta`.
- **Vision host/device stack:** Shared Pillow `uint8` decode with 256 MiB / 32,768 px / 64M-pixel header guards across
  all vision sources, forced `Image(decode=False)` on `hf:`, worker-isolated `wilds:` and optional `[tfds]` ArrayRecord
  sources, permanent host CPU Pillow `RandAugment`/`TrivialAugment`/`TrivialAugmentWide`
  (`justdata.vision.host.auto_augment`), pure-JAX photometrics and DINOv2 9×9 separable `GaussianBlur`, compact `int16`
  `target_index_map` with late device `ExpandTargetIndexMapOp`, OpenCV `restore_dense_scores` /
  `restore_dense_predictions`, `load_bucketed_eval`, `load_dense_from_files`, `read_original_mask`, and pure-NumPy
  `np.float64` FFT DST-I Poisson cloning.
- **Torch-free acoustic host/device stack:** `AudioDecoder` (`soundfile` + optional `[acoustic-ffmpeg]` `av` with 256
  MiB / 67,108,864-sample decode budgets), forced `Audio(decode=False)` on `hf_audio:`, direct `soxr` resampling,
  `WAVEFORM_LENGTH` schema key, AST static buffer sizing with masked DC removal and `valid_frames` zero-masking,
  pure-JAX `jax.lax.Precision.HIGHEST` frontends (STFT, Mel, LogMel, MFCC, PCEN, Kaldi fbank, AST, EfficientAT/DyMN,
  PaSST, CED, PANNs), pre-STFT `WavMix`, `SpecAugment`, `Patchout`, and pure-NumPy waveform/spectrogram corruptions.
- **Auto-gated stage-typed `CachePolicy` v2 & `ReplayState` v2:** Eager canonical Arrow IPC caching across
  `"host_preprocessed"`, `"host_ready"`, and `"device_frontend"` cutpoints with narrow upstream-only fingerprints, and
  $O(1)$ committed-batch `ReplayState` v2 resume across built-in sources.
- **Strict static typing and isolated extras:** Removed `replace-imports-with-any = ["tensorflow.**"]` so
  `ty check src/` passes cleanly across the entire codebase, and isolated `[golden]` vs. `[wilds]` via
  `[tool.uv] conflicts` with `pytorch-cpu` scoped exclusively to `[golden]`.

### Compatibility

- All 26 external-oracle golden tests — 23 acoustic golden tests (17 frontend + 6 fixture-policy) against unmodified
  `tests/acoustic/golden/` fixtures plus 3 vision Poisson seamless cloning tests — pass with zero skips via
  `check_report.py --expected 26`.
- Deterministic numerical parity against v1.7.0 is verified in `tests/test_v1_numerical_parity.py` against
  `tests/fixtures/v1_7_reference.npz` with zero TensorFlow installed.
- Users requiring TensorFlow or v1.x APIs should pin `justdata>=1.7,<2.0`.

## 1.7.0 — 2026-11-16

This release makes null pastes measure compositing seams alone: their background now comes from checked windows at the
paste's depth.

### Fixed

- A null paste's background window is now checked. At most `max_outside_allowed_share` of what it draws, weighted by its
  final alpha so soft edges count as faintly as they are drawn, may come from outside `allowed`, and no pixel it draws
  may come from outside `valid`; failing sources are rejected as `null_source_outside_allowed` or
  `null_source_outside_valid`. Only the source anchor was checked before, so a null paste could copy shore, ignore
  regions, or real obstacles into the frame without a label.

### Changed

- Compositing is version 2.1.0. Null pastes draw their source among the allowed anchors within
  `PlacementRule.null_source_max_shift` paste heights of the destination's depth (default 0.5), measured below the
  horizon when one is given and by row otherwise. They drew from the whole frame, where the water has another texture
  scale and perspective. Sources whose window leaves the image or whose box meets the destination box are excluded
  before the draw instead of failing the attempt.

### Added

- `PlacementRule.null_source_max_shift`; `None` keeps whole-frame draws.
- `PasteRecord.null_source_box` and `PasteRecord.null_source_outside_allowed_share` record what a null paste copied.

### Compatibility

- Null pastes render differently under the default rule, and composite identities change to `composite@2.1.0`. Real
  pastes draw exactly as before, but a later real paste can land elsewhere when an earlier null paste moved or was
  rejected, because the overlap check sees different occupied pixels.

## 1.6.0 — 2026-11-16

This release makes composited labels match the rendered pixels in every blending mode.

### Changed

- Compositing is version 2.0.0, and its blending API changes. `BlendingRule(mode=..., feather_sigma_px=...)` becomes
  `BlendingRule(mix=..., edge_sigma_px=..., harmonization_strength=...)`, and each paste draws its mode from the
  weighted `mix` of `hard`, `soft_edge`, and `harmonized`. Every mode composites with an explicit alpha, and labels mark
  the object's pixels rendered at least half from the object. See
  [compositing](docs/vision.md#16-compositing-annotated-instances).
- `harmonized` replaces the `poisson` mode and the CIELAB harmonization option. It adapts the object to the
  destination's light and exposure with per-channel linear-light gains, the ratio of the two frames' Grey-Edge
  illuminants. Poisson cloning and CIELAB matching took the colour and brightness of the water around the object, which
  tinted objects blue and pushed white ones toward black, and Poisson cloning's mask erosion erased parts thinner than
  about 7 pixels while leaving their labels.
- `feather` becomes `soft_edge`, centred on the edge with a default sigma of 1 px at width 1024 instead of 2. The wider
  blur drew a halo of the source frame's background around objects.

### Added

- `Instance.has_context` declares that a crop's pixels outside its alpha are the source frame's surroundings. Without
  it, those pixels are replaced by the nearest object colours before use.
- `Instance.source_illuminant` and `justdata.vision.colorspace.estimate_illuminant`, a Grey-Edge estimate of a frame's
  illuminant colour and level, adapt objects between frames.
- `PlacementRule(min_scale=0.0, max_scale=2.0)`: horizon scaling draws anchors only where the crop's scale is in range,
  and an instance with no such anchor is rejected with `scale_out_of_range`.

### Compatibility

- Code that builds `BlendingRule` with `mode`, `feather_sigma_px`, `harmonization_ring_px`, or `poisson` must move to
  `mix` and the new modes. Composite identities change to `composite@2.0.0`, and the `above_horizon` rejection reason is
  gone: anchors above the horizon are never drawn. `seamless_clone` and its golden test are unchanged.

## 1.5.0 — 2026-11-15

This release renders controlled scene conditions, such as haze, low light, glitter, and lens droplets, at continuous
strengths with episode-persistent structure, and stacks them. It also composites annotated instances into dense labels.

### Added

- Corruption descriptors can declare a continuous-strength contract: an identity row, a per-parameter `linear`, `log`,
  or `nearest` interpolation rule, a `relative_to_width` spatial scale, episode and frame draws, auxiliary inputs with
  ordered modes, and a `label_effect`. See
  [continuous strength](docs/vision.md#continuous-strength-episodes-and-scene-inputs).
- `apply_corruption_at(image, *, name, version, strength, seed, episode_seed=None, depth_m=None, horizon=None, region=None)`
  returns the image and a `CorruptionRecord` with the resolved parameters, the mode that ran, and the inputs given.
  `resolve_parameters(name, version, strength)` returns those parameters without rendering.
- `apply_corruption_stack(image, *, steps, seed, episode_seed=None, ...)` applies ordered steps in float, rounds once,
  and records a stack identity over the ordered step identities and strengths.
- `justdata.vision.horizon.Horizon` describes a horizon line and, optionally, the camera height and focal length.
- `justdata.vision.compositing.composite_instances` pastes annotated instances, or background null pastes, into a frame.
  It updates the class and instance maps, enforces placement constraints, blends with hard, feathered, or Poisson edges
  and optional CIELAB harmonization, and records each request as placed or rejected with counted reasons. See
  [compositing](docs/vision.md#16-compositing-annotated-instances).
- `justdata.vision.poisson.seamless_clone` reproduces OpenCV `seamlessClone(NORMAL_CLONE)` with an FFT-based sine
  transform solver; a golden test compares them.
- Ten version-1.0.0 photometric conditions: `haze`, `low_light`, `sun_glitter`, `lens_droplets`, `rain`, `motion_blur`,
  `overexposure`, `white_balance_warm`, `white_balance_cool`, and `shot_noise`. See
  [scene condition corruptions](docs/vision.md#scene-condition-corruptions).

### Compatibility

- The nine existing descriptors keep their identities and outputs; the continuous-strength fields are serialized only
  when declared. Mini-C datasets accept the new names at integer severities.
- The `golden` extra adds `opencv-python-headless==5.0.0.93`, and the golden suite now has 26 tests.
- Byte identity holds within one execution mode. Inside a caller's `tf.function`, constant folding can change at most
  one level on rare pixels compared with eager calls.

### Fixed

- Seeded training loads with both per-sample and late augmentation are reproducible. Both stages drew from one random
  generator while running concurrently, so batches traded late-augmentation seeds between identical runs. Late
  augmentation now has its own generator and runs serially when `deterministic=True`. Per-sample augmentation keeps its
  seeds; late-augmentation outputs for a given seed differ from earlier releases and stay fixed.

## 1.4.0 — 2026-10-21

This release adds composable object-centric dense views, exact 16-bit mask decoding, and independent panoptic target
budgets with explicit overflow policies.

### Added

- `justdata.vision.geometry.decode_mask_png(contents, dtype=tf.uint8)` decodes 8-bit or 16-bit grayscale PNG label IDs
  without rescaling. The requested dtype must match the stored bit depth; palette, color, and JPEG masks remain
  rejected. `dense_views_from_files` accepts `mask_dtype=tf.uint16` for 16-bit masks and retains its 8-bit default.
- `center_dense_crop(record, center, offset=(0, 0))` centers a sampled semantic or panoptic training crop on an
  original-coordinate point, with optional integer offsets in resized pixels. It preserves the sampled resize, flip,
  padding, and record version, and clips the corner to valid crop origins. Evaluation records are rejected.
- `replay_dense_geometry` and `replay_panoptic_geometry` accept `categorical_fields={name: fill}` for further paired
  integer or boolean HW/HW1 maps. They preserve IDs and dtypes, validate source dimensions and fills, and return HW maps
  without changing pixel supervision. See the composed example in
  [numeric records and replay](docs/vision.md#numeric-records-and-replay).
- Panoptic `postproc_kwargs.max_targets` sets a target budget independently of the source table's `max_segments`.
  `overflow_policy="error"` retains strict failure by default; `"exclude_supervision"` keeps the largest things that fit
  and excludes overflow pixels from supervision; `"merge_by_category"` retains the largest things that fit alongside
  per-category overflow targets, preserving class-mask coverage. Ties follow configured category order, then segment ID.
  See [panoptic segmentation](docs/vision.md#13-panoptic-segmentation).

### Fixed

- Direct `panoptic_map_to_targets` and `with_panoptic_targets` calls no longer apply their target capacity to the
  segment table. Crowd rows and multiple stuff segments of one category can now exceed the target budget when the
  resulting targets fit; map/table consistency and category validation remain strict.

### Compatibility

- Geometry records and sampling streams are unchanged. Extra categorical fields still pass through untransformed unless
  explicitly selected, and file-list mask decoding remains 8-bit by default.
- Panoptic targets always include the scalar int32 `num_overflow_things`, counting visible things without their own
  target. This adds a key to the dataset element structure, including when the default `"error"` policy is used.
- The executed panoptic configuration gains `max_targets` and `overflow_policy`; its `target_set` is version 2 and
  records the resolved target capacity and policy. Executed-configuration digests change for existing panoptic
  pipelines, so configurations and caches keyed by those digests must be regenerated.
- Merged overflow targets have `is_thing=False` and the void segment ID. They preserve semantic coverage but not
  individual instance supervision. Use `"error"` or `"exclude_supervision"` when each emitted thing-class target must
  remain an individual instance.

## 1.3.0 — 2026-10-16

This release replays dense training views without resampling the whole frame, makes their seeds independent of the
integer dtype, and builds dense views directly from image and mask file lists.

### Added

- `justdata.vision.geometry.dense_views_from_files` builds one dense view per image file, in input order, with a
  deterministic parallel `tf.data` map and no registered source. An `[N, 2]` int32 or int64 `seeds` array selects
  per-example training views; without seeds, every element is the evaluation view. Masks must be 8-bit grayscale PNG
  files: 16-bit, palette, RGB, and JPEG masks fail instead of decoding to rewritten class IDs. See
  [numeric records and replay](docs/vision.md#numeric-records-and-replay).

### Performance

- New dense geometry records use version 2, whose replay resamples RGB and gathers masks and validity only for the part
  of the crop inside the resized frame. Before, it resized the whole frame and then cropped. For a 512 × 512 training
  view of a 1080 × 1920 frame on one CPU thread, replay takes 14.9 ms instead of 41.4 ms for RGB alone, and 29.4 ms
  instead of 56.2 ms with a uint8 mask, where source label validation now accounts for most of the remaining time.

### Fixed

- Select the same dense view for equal int32 and int64 seed values. `sample_dense_geometry`, `sample_panoptic_geometry`,
  and the recorded-geometry segmentation and panoptic augmentation stages now widen seeds to int64 before splitting
  them. Before, Python-list seeds, which TensorFlow makes int32, and NumPy or `tf.data` seeds, which default to int64,
  sampled unrelated views.

### Compatibility

- Seeds supplied by `load_ds`, `finalize_epoch`, and inventory epoch replay were already int64 and keep their sampled
  geometry. Direct callers passing int32 seeds, including Python lists, get different views than with 1.2.
- `sample_dense_geometry` and `sample_panoptic_geometry` emit version-2 records, and the executed configuration of the
  recorded-geometry pipelines reports `record_version: 2`, which changes its digest. Version-2 masks and validity equal
  version 1, as do evaluation views with the default antialiasing. Other RGB values differ by float32 rounding of kernel
  positions, below 0.1 on the 0–255 scale. Version-1 records saved with 1.2 still replay exactly as before.

## 1.2.1 — 2026-09-24

This patch release adds static type checking to the lint checks and fixes the defects it exposed.

### Fixed

- Resample with soxr again. `resampler="soxr"`, and `kaiser_best` when librosa is unavailable, failed because soxr does
  not accept an `axis` argument; `[T, C]` waveforms are now resampled per channel.
- Report the existing owner when a name is registered twice even if that owner has no `__qualname__`, such as a
  `functools.partial` or a callable instance. This covers the pipeline, adapter, vision strategy and corruption, and
  acoustic registries, which previously raised `AttributeError` instead of the descriptive `ValueError`.
- Pass the seed to classification augment strategies by keyword, as `AugmentStrategyFn` declares, so custom strategies
  with a keyword-only `seed` work.
- Require exactly one of `sidecar` or `path` in `attach_sidecar_views` and `verify_sidecar_keys` when the dataset is
  built. Passing neither previously failed only during iteration. `finalize_dataset` already enforced this.
- Raise a `ValueError` from `ast_pipeline`, instead of a `TypeError`, when `static_shape` has no static time dimension
  and `metadata["ast"]["target_length"]` is absent.

### Maintenance and compatibility

- Type check `src/` with ty in `tests/doctor/test_lint.sh`. The check resolves imports against the locked development
  environment, so the GitLab lint job now installs it. TensorFlow imports are treated as untyped because `Tensor`
  operators are attached at runtime.
- Acoustic config `from_dict` accepts a mapping or an instance of the same config class and raises a descriptive
  `TypeError` otherwise. Sequences of key-value pairs are no longer accepted.
- Correct annotations without changing runtime behavior: optional parameter defaults, audio layouts, and new
  `SegmentPadMode`, `DurationPolicy`, and `LabelTransformMode` aliases in `justdata.acoustic.configs`.

## 1.2.0 — 2026-09-24

This release adds strict offline inventory admission and reproducible, bounded data execution for dense vision tasks,
while keeping the existing loader route available.

### Added

- Admit an ordered local inventory with verified content hashes, complete identity reconciliation, declared filtering,
  structured failures, and an offline snapshot. The existing `fetch_ds` and `load_ds` route retains its permissive
  source handling.
- Apply explicit, recursively merged pipeline overrides, including values equal to defaults, and export a canonical
  snapshot of the executed stages and loader settings for full-digest fingerprinting.
- Produce replayable paired image and categorical-mask geometry with explicit ignore padding, pixel validity,
  original-coordinate records, and evaluation logit restoration.
- Preserve complete source identities in immutable metadata sidecars and keep per-view geometry distinct across
  shuffling, batching, cache reuse, and resumed iteration.
- Reconstruct deterministic epochs from admitted inventories at committed batch positions. Partial evaluation batches
  retain every real sample and expose row validity and real-example counts.
- Configure bounded prefetch and CPU-only TensorFlow input execution. Protected caches expose completion, quotas,
  failures, and content/configuration checks.
- Convert semantic maps to fixed-capacity class-mask target sets with absent slots, spatial validity, and explicit
  all-ignore disposition. Add panoptic target conversion and graded segmentation augmentation presets.

See [inventory admission](docs/inventory.md), [executed configuration](docs/presets.md#executed-configuration), and
[dense segmentation](docs/vision.md#12-replayable-dense-segmentation) for the public contracts.

## 1.1.0 — 2026-09-05

This release adds reusable seeded training epochs, more vision corruption and source-metadata options, and performance
improvements across vision, acoustic, and shared data pipelines.

### Added

- `tools["finalize_epoch"]` for datasets prepared with `load_ds(..., return_raw_ds=True)`. Reuse loader and graph
  preparation while choosing an explicit seed for each complete epoch. With `deterministic=True`, repeating a seed
  reproduces augmentation and shuffle independently of earlier iterator consumption. Replaced in v2.0.0 by
  `bundle.iter_*(epoch=...)` and [deterministic epoch replay](docs/inventory.md#deterministic-epoch-replay).
- Optional `augment_is_stateless=True` on `finalize_epoch` to parallelize per-sample augmentation while retaining output
  order and indexed seeds with `deterministic=True`. The callback must depend only on its sample and supplied seed,
  without stateful RNG, mutable state, or side effects. The default remains `False`.
- `load_ds` concurrency controls: `map_parallel_calls`, `private_threadpool_size`, and `max_intra_op_parallelism`.
  Omitted values retain TensorFlow defaults; deterministic standard augmentation remains serial unless explicitly
  enabled through the stateless epoch option.
- Five versioned TensorFlow vision corruptions: `gaussian_blur`, `gaussian_noise`, `jpeg_compression`,
  `contrast_reduction`, and `brightness_reduction`. The `apply_corruption` API takes an exact operator version,
  severity, and stateless seed. Immutable descriptors expose numerical and seed contracts. Mini-C supports these names
  and adds corruption identity, version, domain, and hash metadata. See
  [vision corruptions](docs/vision.md#10-versioned-image-corruptions).
- Classification `crop_kwargs` and the `random_resized_hvflip` strategy, combining a random resized crop with
  independently seeded horizontal and vertical flips. Existing presets retain their hashes and crop behavior.
- Optional WILDS FMoW `source_metadata=location_id,timestamp`, aligned through the public-to-raw index mapping and
  validated against authoritative source fields. Requested strings appear under `metadata["wilds_source"]`; omitting the
  option leaves the source schema unchanged. See [WILDS sources](docs/vision.md#5-wilds-source-loading).

### Performance

- Tensorize materialized local audio, DCASE, and Zenodo image records to remove Python generator overhead during
  iteration. Media reading and decoding remain lazy, and conversion failures preserve iteration-time validation errors.
- Avoid extra tensor loops for single-view vision evaluation and mono acoustic convolution, retaining the existing
  multi-view and multichannel paths.
- Reduce NumPy allocations in statistics accumulation and Hugging Face waveform conversion without changing arithmetic
  or input ownership.
- Apply spectrogram augmentation to feature tensors without copying unchanged waveform and metadata fields through
  per-sample maps. Preserve shape validation and debug metadata behavior.
- Use scatter-based patchout masks for large grids to avoid large pairwise comparison matrices; retain the original path
  for small grids.
- Run eligible Mixup and CutMix batches directly in NCHW when random erasing is disabled. Broadcast random-erasing masks
  across channels, and skip solarization pixel arithmetic when its probability gate is off.
- Fuse safe metadata filtering into postprocessing for `numeric_only` and `none`. Preserve separate stages where
  required for sidecar writers, hooks, or errors from computed fields that are subsequently discarded.
- Add standalone source/evaluation and training benchmarks with output hashes. All 29 benchmark cases matched their
  respective saved baseline outputs.

Representative CPU measurements from the September audit:

| Workload                                                        |   Before |   After |
| --------------------------------------------------------------- | -------: | ------: |
| 257 PNG records, including decoding                             |   176 ms |   89 ms |
| Spectrogram masking, 32 rows retaining 320,000-sample waveforms | 13.12 ms | 7.57 ms |
| Patchout, 12,800 positions and 1,000 dropped positions          |  3.20 ms | 1.18 ms |
| NCHW CutMix, 32 × 224 × 224 RGB batch                           | 14.31 ms | 8.44 ms |
| Seeded 512-image epoch, serial to four augmentation workers     | 1,430 ms |  549 ms |

These measure CPU input-pipeline work, not end-to-end training or GPU throughput. Record tensorization trades additional
construction work for faster iteration. See [benchmark methodology and results](benchmarks/README.md) for environments,
baselines, memory measurements, and compatibility checks.

### Fixed

- Apply constant fill directly in geometric augmentation operations, including rotation, translation, and shear, without
  temporary alpha-channel wrapping.
- Honor `map_parallel_calls` when writing metadata sidecars.

### Maintenance and compatibility

- Consolidate shared acoustic manifest, signal, RNG, augmentation, and padding helpers, and simplify vision preset and
  augmentation internals.
- Retain the fixed 14-operation automatic-augmentation pool. The compatibility argument `cutout_const` remains accepted
  and has no effect.
- Preserve legacy Mini-C `noise`, `blur`, `weather`, and `digital` behavior. Corruption operator version `1.0.0` is
  independent of this package release.
- The performance changes preserve existing arithmetic, RNG assignment, pipeline stage order, and default concurrency.
  The new epoch parallelism is opt-in.
- Use CPU PyTorch wheels for uv development/golden dependencies to reduce CI disk usage; repair direnv activation and
  run GitLab lint in a compatible image using a dedicated lint dependency group.
