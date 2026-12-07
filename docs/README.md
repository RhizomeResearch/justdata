# justdata documentation

Start with [Getting Started](getting_started.md), then read the guide for your data and modality. The runnable scripts
behind every page are indexed in [examples/README.md](../examples/README.md).

## Guides

| Page                                     | Read it for                                                                                   |
| :--------------------------------------- | :-------------------------------------------------------------------------------------------- |
| [getting_started.md](getting_started.md) | How source, spec, `LoaderOptions`, and `PipelineBundle` fit together; training loops; tuning. |
| [sources.md](sources.md)                 | Every `justdata.sources` builder, catalog URIs, projection, provenance, and cloud storage.    |
| [datasets.md](datasets.md)               | Recipes for CIFAR, ImageNet, WILDS, Speech Commands, ESC-50, AudioSet, and more.              |
| [vision.md](vision.md)                   | Image classification, DINOv2, segmentation, augmentations, and image corruptions.             |
| [acoustic.md](acoustic.md)               | Audio decoding, frontends, augmentations, model presets, and audio corruptions.               |
| [presets.md](presets.md)                 | The catalog of 47 presets, preset hashes, frontend contracts, and `ExecutedConfig`.           |
| [inventory.md](inventory.md)             | Content-pinned inventories, stage caches, metadata sidecars, and mid-epoch replay.            |
| [dcase2025.md](dcase2025.md)             | DCASE 2025 Task 1 builders, manifest format, split safety, and per-device statistics.         |
| [extending.md](extending.md)             | Custom URI schemes, corruptions, and acoustic frontends; dataset statistics.                  |

## Reference

| Page                                               | Read it for                                                                           |
| :------------------------------------------------- | :------------------------------------------------------------------------------------ |
| [api.md](api.md)                                   | Where every public name lives and which page explains it.                             |
| [golden_tests.md](golden_tests.md)                 | The opt-in suite certifying numerical parity with external reference implementations. |
| [migration_v2.md](migration_v2.md)                 | Upgrading from justdata 1.x.                                                          |
| [designs/SITEMAP.md](designs/SITEMAP.md)           | Design specs, for contributors.                                                       |
| [../benchmarks/README.md](../benchmarks/README.md) | Throughput, memory, and step-time benchmarks.                                         |
