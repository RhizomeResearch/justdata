# xylax documentation

Start with [Getting Started](getting_started.md), then read the guide for your data and modality. The runnable scripts
behind every page are indexed in [examples/README.md](../examples/README.md).

## Guides

| Page                                     | Read it for                                                                                                                       |
| :--------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| [getting_started.md](getting_started.md) | How source, spec, `LoaderOptions`, and `PipelineBundle` fit together; training loops; tuning.                                     |
| [sources.md](sources.md)                 | Every `xylax.sources` builder, catalog URIs, projection, provenance, and cloud storage.                                           |
| [datasets.md](datasets.md)               | Recipes for CIFAR, ImageNet, WILDS, SHIFT, Speech Commands, ESC-50, AudioSet, and more.                                           |
| [vision.md](vision.md)                   | Image classification, DINOv2, dense targets (segmentation, instances, depth, flow, camera), augmentations, and image corruptions. |
| [acoustic.md](acoustic.md)               | Audio decoding, frontends, augmentations, model presets, and audio corruptions.                                                   |
| [text.md](text.md)                       | Standalone text tokenization, windowing, pairs, multi-label targets, and zero-dependency pre-tokenized pipelines.                 |
| [multimodal.md](multimodal.md)           | Composing vision and text specs (`VisionTextSpec`), CLIP/SigLIP 2/BiomedCLIP presets, and multimodal fusion.                      |
| [presets.md](presets.md)                 | The catalog of 82 presets, preset hashes, frontend contracts, and `ExecutedConfig`.                                               |
| [inventory.md](inventory.md)             | Content-pinned inventories, stage caches, metadata sidecars, and mid-epoch replay.                                                |
| [dcase2025.md](dcase2025.md)             | DCASE 2025 Task 1 builders, manifest format, split safety, and per-device statistics.                                             |
| [extending.md](extending.md)             | Custom URI schemes, corruptions, and acoustic frontends; dataset statistics.                                                      |

## Reference

| Page                                               | Read it for                                                                           |
| :------------------------------------------------- | :------------------------------------------------------------------------------------ |
| [api.md](api.md)                                   | Where every public name lives and which page explains it.                             |
| [golden_tests.md](golden_tests.md)                 | The opt-in suite certifying numerical parity with external reference implementations. |
| [designs/SITEMAP.md](designs/SITEMAP.md)           | Design specs, for contributors.                                                       |
| [../benchmarks/README.md](../benchmarks/README.md) | Throughput, memory, and step-time benchmarks.                                         |
