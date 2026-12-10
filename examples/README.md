# Examples

Runnable scripts for every major xylax feature. Each one takes `--help`. Run them from the repository root with the
extras listed (`pip install "xylax[vision,acoustic,text,hf]" matplotlib` covers most of them). In the **Data** column:

- **offline:** the script makes its own small data or uses the committed sample photo and clip.
- **network:** the script downloads on first use.
- **local:** the script needs a dataset you download yourself (its `--help` says where from).

`tests/test_examples.py` runs every `--help`, plus every offline script, on each test run.

## Sources

One script per `xylax.sources` builder family; see [docs/sources.md](../docs/sources.md).

| Script                                                                               | Shows                                                                   | Data    | Extras             |
| :----------------------------------------------------------------------------------- | :---------------------------------------------------------------------- | :------ | :----------------- |
| [`sources/folder_layouts.py`](sources/folder_layouts.py)                             | `from_folder` class folders, splits, pinned classes, unlabeled, audio   | offline | vision, acoustic   |
| [`sources/manifests.py`](sources/manifests.py)                                       | `from_manifest` CSV windows, TSV folds, multi-label JSONL               | offline | acoustic           |
| [`sources/in_memory.py`](sources/in_memory.py)                                       | `from_records`, `from_columns`, and `project`                           | offline | vision             |
| [`sources/wrap_any_sequence.py`](sources/wrap_any_sequence.py)                       | `wrap` with `keys`, `adapter`, `metadata_fn`, and a metadata pre-filter | offline | vision, acoustic   |
| [`sources/custom_uri_scheme.py`](sources/custom_uri_scheme.py)                       | `register_source_loader` and `source_cache_dir` for a new URI prefix    | offline | vision             |
| [`sources/hf_and_tfds.py`](sources/hf_and_tfds.py)                                   | `hf:` / `from_hf` and `tfds:` / `from_tfds`                             | network | vision, hf or tfds |
| [`vision/custom_arrow_parquet_and_wrap.py`](vision/custom_arrow_parquet_and_wrap.py) | `from_arrow` shards, Parquet via `from_arrow_table`, `wrap`             | offline | vision             |

## Popular datasets

Recipe catalogs with `--list` and `--dataset NAME`; see [docs/datasets.md](../docs/datasets.md).

| Script                                                                             | Datasets                                                                                                    | Data           |
| :--------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- | :------------- |
| [`vision/popular_datasets.py`](vision/popular_datasets.py)                         | CIFAR-10/100, MNIST, Fashion-MNIST, Tiny-ImageNet, Pets, Food-101, Imagenette, ImageNet, ImageNet-16, WILDS | network, local |
| [`acoustic/popular_datasets.py`](acoustic/popular_datasets.py)                     | Speech Commands, ESC-50, UrbanSound8K, AudioSet, DCASE 2025, LibriSpeech                                    | network, local |
| [`vision/cifar10_classification.py`](vision/cifar10_classification.py)             | CIFAR-10 training with a local Arrow IPC cache                                                              | network        |
| [`vision/hf_vision_dataset.py`](vision/hf_vision_dataset.py)                       | A Hub image dataset through `from_hf`                                                                       | network        |
| [`vision/imagenet_class_folder.py`](vision/imagenet_class_folder.py)               | An ImageNet-style class-folder tree                                                                         | local          |
| [`vision/imagenet16_zenodo.py`](vision/imagenet16_zenodo.py)                       | ImageNet-16 from Zenodo, plotted with class names                                                           | network        |
| [`vision/wilds_fmow.py`](vision/wilds_fmow.py)                                     | WILDS FMoW with an auto-gated cache (`[wilds]` extra)                                                       | network        |
| [`vision/benchmark_datasets.py`](vision/benchmark_datasets.py)                     | Real-IAD, PolypGen, ACDC, RGB MUSES and Wild-Time FMoW from extracted releases                              | local          |
| [`acoustic/hf_audio_dataset.py`](acoustic/hf_audio_dataset.py)                     | A Hub audio dataset through an `hf:` URI                                                                    | network        |
| [`acoustic/esc50_and_speech_commands.py`](acoustic/esc50_and_speech_commands.py)   | ESC-50 from its CSV, Speech Commands from the Hub                                                           | local, network |
| [`acoustic/dcase2025_efficientat.py`](acoustic/dcase2025_efficientat.py)           | DCASE 2025 Task 1 with the EfficientAT 1 s preset                                                           | local          |
| [`text/uk_lex_and_text_classification.py`](text/uk_lex_and_text_classification.py) | UK-LEX 69-class multi-label text, cross-encoder pairs (`text_pair_512`), and pretokenized classification    | offline, local |
| [`multimodal/vision_text_benchmarks.py`](multimodal/vision_text_benchmarks.py)     | MM-IMDb 2.0/1.0, ArxivCap-60k, BIOMEDICA-15k, and BiomedCLIP vision+text pipelines                          | offline, local |

## Training, statistics, and benchmarks

| Script                                                                             | Shows                                                                 | Data    |
| :--------------------------------------------------------------------------------- | :-------------------------------------------------------------------- | :------ |
| [`vision/equinox_training_loop.py`](vision/equinox_training_loop.py)               | A sharded Equinox (or pure JAX) loop with mid-epoch replay and resume | offline |
| [`vision/compute_cifar_channel_stats.py`](vision/compute_cifar_channel_stats.py)   | Exact per-channel mean and standard deviation                         | network |
| [`acoustic/compute_dcase_source_stats.py`](acoustic/compute_dcase_source_stats.py) | Split-safe per-device feature statistics                              | local   |
| [`vision/create_minic_corruptions.py`](vision/create_minic_corruptions.py)         | Mini-C corruption benchmark bundles for CIFAR-10                      | network |
| [`acoustic/create_audio_corruptions.py`](acoustic/create_audio_corruptions.py)     | Audio corruption benchmark bundles for DCASE                          | local   |

## Segmentation

| Script                                                                                 | Shows                                                                                    | Data    |
| :------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------- | :------ |
| [`vision/semantic_targets.py`](vision/semantic_targets.py)                             | One recorded semantic view with compact host targets                                     | offline |
| [`vision/lars_local_inventory.py`](vision/lars_local_inventory.py)                     | Admitting a LaRS split into an inventory snapshot                                        | local   |
| [`vision/lars_segmentation_presets_plot.py`](vision/lars_segmentation_presets_plot.py) | LaRS samples under the three segmentation presets                                        | local   |
| [`vision/maritime_conditions.py`](vision/maritime_conditions.py)                       | A scene condition drifting over an episode of frames (positional arguments, no `--help`) | local   |
| [`vision/shift_multitask.py`](vision/shift_multitask.py)                               | SHIFT with semantic, instance, depth, flow, and camera targets in one spec               | local   |

## Figures

These scripts render the figures in the docs from the committed CC0 inputs in
[`docs/assets/inputs/`](../docs/assets/inputs/ATTRIBUTION.md). They need `matplotlib` and write to `docs/assets/` unless
you pass `--output-dir`. Rerun them after changing a preset, an augmentation, or a corruption that a figure shows.

| Script                                                             | Figure                                                | Extras   |
| :----------------------------------------------------------------- | :---------------------------------------------------- | :------- |
| [`vision/plot_augmentations.py`](vision/plot_augmentations.py)     | `vision-augmentations.jpg`, `vision-dinov2-crops.jpg` | vision   |
| [`vision/plot_segmentation.py`](vision/plot_segmentation.py)       | `vision-segmentation.jpg`                             | vision   |
| [`vision/plot_corruptions.py`](vision/plot_corruptions.py)         | `vision-corruptions.jpg`, `vision-conditions.jpg`     | vision   |
| [`acoustic/plot_frontends.py`](acoustic/plot_frontends.py)         | `acoustic-frontends.jpg`                              | acoustic |
| [`acoustic/plot_augmentations.py`](acoustic/plot_augmentations.py) | `acoustic-augmentations.jpg`                          | acoustic |
| [`acoustic/plot_corruptions.py`](acoustic/plot_corruptions.py)     | `acoustic-corruptions.jpg`                            | acoustic |
