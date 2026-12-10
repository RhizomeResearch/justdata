# Public API Map

Where each public name lives and which page explains it. Every module listed here declares `__all__`; names outside it
are internal. Docstrings are the reference for arguments.

## `xylax`

| Name                                          | Purpose                                             | Docs                                                        |
| :-------------------------------------------- | :-------------------------------------------------- | :---------------------------------------------------------- |
| `load`, `load_inventory`, `load_replay_epoch` | Compile a source and spec into a `PipelineBundle`   | [getting_started.md](getting_started.md)                    |
| `PipelineBundle`, `ReplayEpoch`               | Compiled pipeline; replay result                    | [getting_started.md](getting_started.md#iterating-a-bundle) |
| `admit_inventory`, `open_inventory`           | Content-pinned Arrow IPC snapshots                  | [inventory.md](inventory.md)                                |
| `compute_feature_stats`                       | Exact `float64` dataset statistics                  | [extending.md](extending.md#dataset-statistics)             |
| `create_corruption_datasets`                  | Corruption benchmark bundles for vision or acoustic | [vision.md §10](vision.md#10-versioned-image-corruptions)   |
| `sources`, `__version__`                      | The source builders; the installed version          | [sources.md](sources.md)                                    |

`import xylax` imports no JAX until one of the runtime functions is first used.

## `xylax.sources`

| Name                                                                                                                                                         | Purpose                                               |
| :----------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------- |
| `from_folder`, `from_manifest`                                                                                                                               | Directory trees; CSV, TSV, and JSONL manifests        |
| `from_records`, `from_columns`, `from_arrow_table`, `from_arrow`                                                                                             | In-memory records and columns; Arrow tables and files |
| `from_hf`, `from_tfds`                                                                                                                                       | Hugging Face and prepared TFDS datasets               |
| `wrap`, `project`                                                                                                                                            | Any indexable object; post-hoc column projection      |
| `FolderLayout`, `FolderExtensions`, `ManifestFormat`, `JsonlStorageMode`, `SchemaProjection`                                                                 | Option types                                          |
| `ArrowIPCRecordSource`, `HFRecordSource`, `TFDSRecordSource`, `TabularRecordSource`, `LazyJsonlRecordSource`, `WrappedRecordSource`, `ProjectedRecordSource` | Returned source classes                               |

All are explained in [sources.md](sources.md), with runnable versions in
[`examples/sources/`](../examples/README.md#sources).

## `xylax.core`

JAX-free building blocks shared by every modality.

| Group                  | Names                                                                                                                                                                                                                                          | Docs                                                           |
| :--------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------- |
| Options and topology   | `LoaderOptions`, `TopologySpec`                                                                                                                                                                                                                | [getting_started.md](getting_started.md#topology-and-sharding) |
| Specs and plans        | `PipelineSpec`, `PipelinePlan`, `ResolvedArtifacts`, `HostStage`, `HostTransform`, `DeviceOp`, `DeviceTransform`, `SelectInputKeys`, `NormalizeLabelTransform`, `ArraySpec`, `BatchSchema`                                                     | [presets.md](presets.md)                                       |
| Executed configuration | `ExecutedConfig`, `canonical_config_json`                                                                                                                                                                                                      | [presets.md](presets.md#executed-configuration)                |
| Sources and URIs       | `RecordSource`, `register_source_loader`, `get_source_loader`, `source_cache_dir`, `get_record_keys`, `walk_record_sources`, `describe_source_tree`, `release_source_handles`; `sources.split_uri_options`, `parse_uri_bool`, `parse_uri_list` | [extending.md](extending.md#custom-uri-schemes)                |
| Provenance             | `SourceProvenance`, `ProvenanceMode`, `get_source_provenance`                                                                                                                                                                                  | [sources.md](sources.md#provenance-caching-and-replay)         |
| Caches                 | `CachePolicy`, `CacheError`, `inspect_cache`                                                                                                                                                                                                   | [inventory.md](inventory.md#stage-typed-arrow-ipc-caches)      |
| Inventories            | `admit_inventory`, `open_inventory`, `AdmittedInventory`, `InventoryAsset`, `InventoryRecord`, `InventorySource`, `InventoryFilter`, `InventoryLoadError`                                                                                      | [inventory.md](inventory.md)                                   |
| Replay                 | `ReplayState`, `ReplayError`, `count_real_examples`                                                                                                                                                                                            | [inventory.md](inventory.md#deterministic-epoch-replay)        |
| Metadata               | `MetadataFilter`, `filter_by_metadata`, `groupby_metadata`, `MetadataSidecar`, `ColumnarMetadataSource`, `apply_metadata_mode`, `numeric_metadata`, `RESERVED_METADATA_KEYS`, `stable_int64_hash`                                              | [inventory.md](inventory.md#metadata-sidecars)                 |
| Statistics             | `WelfordAccumulator`, `accumulate_batch_stats`                                                                                                                                                                                                 | [extending.md](extending.md#dataset-statistics)                |
| Registries             | `Registry`, `PRESET_REGISTRY`, `DATASET_REGISTRY`, `DatasetInfo`, `CORRUPTION_REGISTRIES`, `VISION_CORRUPTION_REGISTRY`, `ACOUSTIC_CORRUPTION_REGISTRY`, `get_corruption_registry`                                                             | [presets.md](presets.md)                                       |

## `xylax.jax`

The pure-JAX runtime. Most code needs only `topology_from_jax`; the rest is for custom device stages and launchers.

| Group                 | Names                                                                                                                                                                |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Loading               | `load`, `load_inventory`, `load_replay_epoch`, `PipelineBundle`, `ReplayEpoch`, `compute_feature_stats`                                                              |
| Topology and sharding | `topology_from_jax`, `resolve_device_sharding`, `build_leaf_shardings`, `batch_axis_shard_count`, `validate_sharding_for_topology`, `validate_host_batch_for_device` |
| Iteration             | `DevicePrefetcher`, `DeviceBatchIterator`, `ReadyBatchIterator`, `DeviceStage`                                                                                       |
| Random keys           | `fold_sample_keys`, `fold_batch_key`, `require_key`                                                                                                                  |
| Batch mixing          | `PrepareLabelsOp`, `apply_scoped_batch_mix`, `sample_beta`, `sample_valid_partner_indices`, `smooth_labels`, `MixingScope`                                           |
| Offline transforms    | `etl`                                                                                                                                                                |

Custom batch mixers must sample through `sample_beta` via `apply_scoped_batch_mix`, never `jax.random.beta`, whose
rejection loop emits cross-device collectives under `vmap` and `NamedSharding`.

## `xylax.vision`

Importing it registers the vision presets and the `zenodo:`, `wilds:`, and `shift:` URIs without importing JAX.

| Group               | Names                                                                                                                                                                                                                 | Docs                                                                           |
| :------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------- |
| Specs               | `VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionDenseSpec`, `VisionPairedSegmentationSpec`                                                                                                                     | [vision.md §4](vision.md#4-how-to-choose-a-preset)                             |
| Augmentation config | `RandAugmentConfig`, `TrivialAugmentConfig`, `ColorJitterConfig`, `PhotometricDistortionConfig`, `IBOTMaskingConfig`, `EvalViewConfig`                                                                                | [vision.md §3](vision.md#3-hostdevice-architecture-and-locked-cpu-pillow-rata) |
| Dense geometry      | `DenseGeometryConfig`, `load_bucketed_eval`, `eval_buckets`; `host.restore_dense_scores`, `restore_dense_predictions`, `restore_dense_ids`, `restore_boxes`, `restore_flow`, `restore_intrinsics`, `restore_boxes_3d` | [vision.md §12](vision.md#12-replayable-dense-targets)                         |
| Dense targets       | `SemanticTargetConfig`, `PanopticTargetConfig`, `InstanceTargetConfig`, `DepthTargetConfig`, `FlowTargetConfig`, `CameraTargetConfig`, `UncertaintyTargetConfig`                                                      | [vision.md §12](vision.md#12-replayable-dense-targets)                         |
| Local dense sources | `datasets.from_cityscapes`, `datasets.from_ade20k`, `datasets.from_kitti_road`, `datasets.from_coco_panoptic` (see [source layouts](presets.md#dense-vision))                                                         |                                                                                |
| Benchmark sources   | `datasets.from_real_iad`, `datasets.from_polypgen`, `datasets.from_acdc`, `datasets.from_muses`, `datasets.from_wild_time_fmow`                                                                                       | [Layouts and examples](datasets.md#local-benchmark-releases)                   |
| Catalog sources     | `host.sources.load_shift_splits`, `ShiftRecordSource`, `SHIFT_SEMANTIC_CLASS_VALUES`, `SHIFT_INSTANCE_CLASS_VALUES`, `load_wilds_vision_splits`, `load_zenodo_imagefolder_splits`                                     | [datasets.md](datasets.md)                                                     |
| Normalization       | `IMAGENET_MEAN`, `IMAGENET_STD`, `IMAGENET_NORM`, `CLIP_NORM`                                                                                                                                                         | [vision.md §3](vision.md#3-hostdevice-architecture-and-locked-cpu-pillow-rata) |
| Corruptions         | `minic.create_minic_datasets`; `host.corruptions.apply_corruption`, `apply_corruption_at`, `apply_corruption_stack`, `apply_minic_corruption`, `register_corruption`, `list_corruptions`, `severity_table`, `Horizon` | [vision.md §10](vision.md#10-versioned-image-corruptions)                      |
| Subpackages         | `host` (CPU transforms), `device` (JAX ops), `presets`, `pipelines`, `datasets`, `specs`                                                                                                                              |                                                                                |

## `xylax.acoustic`

Importing it registers the acoustic presets without importing JAX.

| Group             | Names                                                                                                                                                                                                                                                                                            | Docs                                                                        |
| :---------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------- |
| Spec and presets  | `AudioPreset.from_preset(name)`, plus model-family factories (`ast_esc50_16k_5s_fbank128`, `efficientat_32k_10s_logmel128`, ...)                                                                                                                                                                 | [acoustic.md §4](acoustic.md#4-choosing-a-preset-and-loading-data)          |
| Frontend config   | `FrontendConfig`, `STFTConfig`, `MelConfig`, `LogCompressionConfig`, `FeatureNormConfig`, `*_frontend` helpers                                                                                                                                                                                   | [extending.md](extending.md#custom-acoustic-frontends)                      |
| Preprocess config | `AudioPreprocessConfig`, `SegmentStrategyConfig`, `LabelTransformConfig`                                                                                                                                                                                                                         | [acoustic.md §3](acoustic.md#3-hostdevice-architecture-and-execution-order) |
| Augment config    | `RandomGainConfig`, `RandomTimeShiftConfig`, `AdditiveNoiseConfig`, `RIRConvolutionConfig`, `SpeedPerturbConfig`, `RandomClippingConfig`, `CodecSimulationConfig`, `DynamicRangeCompressionConfig`, `AudioMixupConfig`, `AudioCutMixSpecConfig`, `AudioWavMixConfig`, `AudioBatchMixStyleConfig` | [acoustic.md](acoustic.md#configuring-augmentations-train_augment)          |
| Corruptions       | `apply_audio_corruption`, `register_audio_corruption`, `list_audio_corruptions`, `create_audio_corruption_datasets`, `CorruptedAudioSpec`, `CorruptedSpectrogramSpec`                                                                                                                            | [acoustic.md §8](acoustic.md#8-audio-corruption-benchmark)                  |
| DCASE 2025        | `datasets.from_dcase2025`, `make_source_dataset`, `make_target_dataset`, `SplitLeakageError`, `assert_stats_allowed`, `allow_stats_on_split`, the `parse_*` helpers, and device lists                                                                                                            | [dcase2025.md](dcase2025.md)                                                |
| Evaluation        | `macro_classwise_accuracy`, `per_device_accuracy`, `per_scene_accuracy`, `confusion_matrix`                                                                                                                                                                                                      | [dcase2025.md](dcase2025.md)                                                |
| Statistics        | `compute_feature_stats`                                                                                                                                                                                                                                                                          | [extending.md](extending.md#dataset-statistics)                             |
| Schema keys       | `WAVEFORM`, `FEATURES`, `LABEL`, `WAVEFORM_LENGTH`, `SAMPLE_RATE`, `METADATA`, ...                                                                                                                                                                                                               | [acoustic.md §2](acoustic.md#2-acoustic-canonical-schema)                   |

## `xylax.text`

Importing it registers the 4 text presets and `uk_lex` dataset without importing JAX or `tokenizers`.

| Group           | Names                                                                                                                   | Docs                                                                    |
| :-------------- | :---------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------- |
| Specs & config  | `TextSpec`, `TokenizerConfig`, `TokenizerSourceKind`, `TextTruncationMode`, `TextEvalTruncationMode`, `MultiTextPolicy` | [text.md](text.md)                                                      |
| Local sources   | `from_uk_lex` (`datasets.from_uk_lex`), `host.sources.{UK_LEX_18_LABELS,UK_LEX_69_LABELS,UKLexSplit,UKLexSubset}`       | [datasets.md](datasets.md#text-and-multimodal-benchmarks)               |
| Host transforms | `host.{TokenizeAndPackTextOp,TokenizeUnwindowedTextOp,PackPretokenizedTextOp,SampleWindowAndFrameOp,resolve_tokenizer}` | [text.md §3](text.md#3-textspec-truncation-multi-text-pairs-and-labels) |
| Schema keys     | `TEXT`, `TEXT_PAIR`, `INPUT_IDS`, `ATTENTION_MASK`, `TOKEN_TYPE_IDS`, `LABEL`, `METADATA`, `TextSample`                 | [text.md §1](text.md#1-canonical-text-schema)                           |

## `xylax.multimodal`

Importing it registers the 4 multimodal presets and `mm_imdb`/`arxivcap`/`biomedica` datasets without importing JAX.

| Group         | Names                                                                                                                          | Docs                                                            |
| :------------ | :----------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------- |
| Spec & norms  | `VisionTextSpec` (`from_branches`, `with_tokenizer`), `SIGLIP_NORM`                                                            | [multimodal.md](multimodal.md)                                  |
| Local sources | `from_mm_imdb` (`datasets.from_mm_imdb`), `host.sources.{MM_IMDB_23_GENRES,MMImdbVersion}`                                     | [datasets.md](datasets.md#text-and-multimodal-benchmarks)       |
| Schema keys   | `IMAGE`, `PATH`, `TEXT`, `TEXT_PAIR`, `INPUT_IDS`, `ATTENTION_MASK`, `TOKEN_TYPE_IDS`, `LABEL`, `METADATA`, `VisionTextSample` | [multimodal.md §1](multimodal.md#1-canonical-multimodal-schema) |
