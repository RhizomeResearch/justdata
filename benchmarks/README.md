# Benchmarks

The `benchmarks/` suite measures v2.0.0 Grain + NumPy + pure-JAX input throughput, host-wait and H2D-wait latency,
end-to-end Equinox/JAX training step time, bounded host RSS and `/dev/shm` usage, multi-host per-host input scaling
efficiency, and non-regression against frozen `justdata 1.7.0` TensorFlow pipelines.

All v2.0.0 benchmark scripts keep top-level imports strictly host-safe (no top-level `jax`, `equinox`, or `justdata.jax`
imports) so spawned Grain workers satisfy worker isolation, require zero downloads by generating deterministic synthetic
fixtures locally, and clean up temporary fixtures and `/dev/shm` segments on exit.

## Suite overview

- `benchmarks/gpu_preflight.py`: Verifies that the main process runs JAX (enforcing GPU placement on `cuda:0` whenever a
  GPU device is present and skipping GPU-only device assertions on CPU-only hosts) while spawned Grain workers remain
  strictly CPU-only (`worker_non_cpu_backends == 0`, `worker_justdata_jax_loaded == False`) and match `num_workers=0`
  CPU reference outputs.
- `benchmarks/benchmark_input_resources.py`: Audits bounded dense-input streaming profiles (`512 × 512`,
  `1,024 × 1,024`, `576 × 1,024`, `1,024 × 576` across 32 and 256 records and prefetch depths 1 and 2, enforcing a 1 GiB
  additional peak RSS ceiling, peak `/dev/shm` within each cell's recorded `dev_shm_budget_mib`, and zero leaked
  `/dev/shm` segments), Arrow IPC v2 (`justdata.cache.v2`) cache materialization and 1-byte `quota_exceeded` abort
  safety, and simulated `jax.distributed` multi-host per-host input scaling (`P = 1, 2, 4` processes at constant
  `host_batch_size`, verifying `>= 90%` per-host scaling efficiency).
- `benchmarks/benchmark_performance.py`: Benchmarks standalone v2.0.0 input pipelines (Grain host workers + async
  `DevicePrefetcher` H2D + JIT-compiled `device_transform`) across both `cold_disk` (`posix_fadvise` page-cache
  eviction) and `warm_cache` (mmap-backed `justdata.cache.v2` at `cutpoint="host_preprocessed"`):
  - `imagenet_classification`: ImageNet-224 classification baseline.
  - `imagenet_rsb_a2`: ImageNet-224 RSB A2 with host CPU Pillow RandAugment and JAX device Mixup/CutMix/RandomErasing.
  - `dinov2_10crop`: DINOv2 10-crop SSL with JAX device 9×9 separable `GaussianBlur`.
  - `dcase_32k_efficientat`: DCASE 32 kHz 10 s acoustic pipeline with JAX `Precision.HIGHEST` EfficientAT STFT/LogMel
    and SpecAugment.
- `benchmarks/benchmark_training.py`: Benchmarks end-to-end Equinox/JAX (with identical pure-JAX fallback when `equinox`
  is absent) training steps fusing `bundle.device_transform` with forward/backward + AdamW updates across ResNet-50
  (`imagenet_rsb_a2_resnet50`), ViT-B/16 (`imagenet_classification_vit_b16`, `imagenet_rsb_a2_vit_b16`), ViT-S/16
  student+teacher (`dinov2_10crop_vits16`), and EfficientAT-MobileNet (`dcase_32k_efficientat`).
- `benchmarks/compare_v1_vs_v2.py`: Pure-stdlib non-regression gate comparing JSON reports produced separately in a
  frozen `justdata 1.7.0` TensorFlow environment and a `justdata 2.0.0` zero-TensorFlow environment.

## Running the benchmarks

Run all commands from the repository root:

```bash
# 1. GPU preflight & Grain worker isolation check (enforces GPU placement on GPU hosts; skips GPU-only assertions on CPU-only hosts)
uv run python benchmarks/gpu_preflight.py

# 2. Bounded dense-input RSS, /dev/shm leak, Arrow IPC cache, and multi-host P=1/2/4 scaling audit
uv run python benchmarks/benchmark_input_resources.py \
    --multihost-counts 1 2 4 \
    --multihost-steps 30 \
    --json-out /tmp/resources_report.json

# 3. Standalone input pipeline throughput across cold_disk and warm_cache
uv run python benchmarks/benchmark_performance.py \
    --read-modes cold_disk warm_cache \
    --batch-sizes 64 \
    --warmup 10 --steps 40 --num-wavs 256 \
    --json-out /tmp/v2_perf_report.json

# 4. End-to-end Equinox/JAX training step benchmark
uv run python benchmarks/benchmark_training.py \
    --workloads imagenet_rsb_a2_resnet50 imagenet_classification_vit_b16 dinov2_10crop_vits16 dcase_32k_efficientat \
    --read-modes cold_disk warm_cache \
    --batch-sizes 64 \
    --warmup 10 --steps 40 --num-wavs 256 \
    --merge-resources-json /tmp/resources_report.json \
    --json-out /tmp/v2_report.json
```

These commands use the run lengths and fixture counts of the recorded results below; the script defaults are
`--warmup 5`, `--steps 20`, `--num-wavs 128`, and `--multihost-steps 20`.

### Two-environment v1.7.0 vs v2.0.0 non-regression gate

Because `justdata 2.0.0` is strictly TensorFlow-free while `justdata 1.7.0` requires TensorFlow, generate the baseline
and candidate JSON reports in two separate virtual environments on identical synthetic fixtures. No script in this
repository emits the v1.7.0 report; produce it with your own harness over the v1.7.0 pipelines as a JSON object whose
`workloads` list holds one entry per `(workload, read_mode, batch_size)` cell (`read_mode` defaults to `cold_disk`),
each carrying either nested `v1_det_false` and optional `v1_det_true` metric objects or one flat entry per
`deterministic` value, with the v2 metric keys (`input_samples_per_sec`, `input_host_wait`, `input_h2d_wait` or
`input_h2d_put`, and, for training cells, `step_time`, `e2e_host_wait`, and `e2e_h2d_wait`; latencies as milliseconds or
as an object with `mean_ms`). Then run the gate:

```bash
uv run python benchmarks/compare_v1_vs_v2.py \
    --v1-json /path/to/v1_report.json \
    --v2-json /path/to/v2_report.json \
    --resources-json /path/to/resources_report.json
```

`--resources-json` may be omitted when `benchmark_training.py --merge-resources-json` merged `multihost_scaling`,
`dense_profiles`, and `cache_check` into `v2_report.json`. When `--resources-json` is passed, its `dense_profiles` and
`cache_check` replace the merged copies in `--v2-json`, and its `multihost_scaling` takes precedence. For local
diagnostic runs without multi-host data, pass `--allow-missing-multihost` to report the scaling check as `SKIPPED`
instead of failing; such a run does not pass the release gate. Pass `--markdown-out /path/to/report.md` to also write
the report to a file. `--min-scaling-efficiency` (default `0.90`, kept for the release gate) sets the multi-host
threshold, and `--tolerance` (default `0.0`) is a fractional allowance that relaxes every throughput and latency
comparison; keep it at `0.0` for the release gate. The gate enforces:

- Zero TensorFlow installation in the v2.0.0 report (`tensorflow_installed == false`).
- Input throughput (samples/sec) `>= v1.7.0 (deterministic=False)` for every matched `(workload, read_mode, batch_size)`
  cell.
- Host-wait latency, H2D-wait latency, and end-to-end training step latency `<= v1.7.0 (deterministic=False)`. Every
  matched `(workload, read_mode, batch_size)` cell must report host-wait and H2D-wait latency (and step time when the
  v1.7.0 cell has one) under the same metric key on both sides; a missing metric fails the gate, and cells present only
  in the v2.0.0 report are not compared.
- `>= 90%` per-host multi-host input scaling efficiency for every `P > 1` run, failing when no `P > 1` run is present
  unless `--allow-missing-multihost` is set.
- Zero leaked `/dev/shm` segments across every benchmark cell and resource audit.
- Peak `/dev/shm` within the `dev_shm_budget_mib` that `benchmark_input_resources.py` records for every dense-input
  cell, cache check, and multi-host run: the `psm_` `/dev/shm` segment bytes present at the run's start plus, per host,
  twice `(num_workers * (per_worker_buffer_size + 1) + prefetch + 1)` times the engine's `estimate_shm_batch_bytes`.
  Peak usage is measured over `psm_` segments only. Resource data without `dense_profiles` cells or a `cache_check` (for
  example from `--skip-dense`) fails the gate.

It also prints speedup ratios against `v1.7.0 (deterministic=True)` and exits `0` on full PASS or `1` on any regression.

## Verified v1.7.0 vs v2.0.0 GPU benchmark results (2026-11-28)

These results cover a single GPU at batch size 64 only. The release benchmark matrix also covers multi-GPU setups and
per-device batch sizes 128 and 256; those cells have not been run yet. These runs also predate the per-cell
`dev_shm_budget_mib` that `benchmark_input_resources.py` now records and the mandatory multi-host check, so the current
`compare_v1_vs_v2.py` would fail their reports. The peak-`/dev/shm`-within-budget gate awaits a rerun of
`benchmark_input_resources.py`, and the release gate stays open until it passes.

### Hardware and software

- **Accelerator**: NVIDIA Tesla T4 (15,360 MiB VRAM, driver `580.82.07`), 2 vCPUs, 5.62 GiB `/dev/shm`, Linux `6.6.159`,
  Python `3.12.3`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- **Shared JAX / model stack**: `jax 0.12.1`, `jaxlib 0.12.1`, `equinox 0.13.8`, `numpy 2.5.5`, `pillow 13.0.0`, `fp16`
  compute precision, `batch_size=64`, `warmup=10`, `steps=40`.
- **Frozen v1.7.0 environment**: `justdata 1.7.0` (TensorFlow `2.21.0`, `tensorflow_datasets 4.9.10`, CPU-only TF
  configured after JAX GPU initialization).
- **v2.0.0 environment**: `justdata 2.0.0` (`grain 0.2.19`, `pyarrow 26.0.1`, `opencv-python-headless 5.1.0.95`,
  `soundfile 0.14.0`, `soxr 1.1.0`, `workers=2`, **TensorFlow not installed**).
- **GPU preflight (`benchmarks/gpu_preflight.py`)**: PASS on `cuda:0` (`cpu:0` reference, `batches_checked=2`,
  `max_abs_diff_vs_cpu=4.77e-7`, `worker_justdata_jax_loaded=false` across 2 spawned Grain workers; the worker non-CPU
  backend count awaits a GPU rerun).
- **Equinox models**: ResNet-50 (`25,557,032` params), ViT-B/16 (`86,567,656` params), DINOv2 ViT-S/16 (`22,059,904`
  student params + teacher), and EfficientAT-MobileNet (`1,447,042` params) on identical 512 synthetic 256×256 RGB JPEGs
  and 256 synthetic 32 kHz 10 s mono PCM-16 WAV clips.

### End-to-end training and input comparison (`B = 64`, `fp16`)

At recording time, `compare_v1_vs_v2.py` exited `0` (`VERDICT: PASS`) across all 8 workload cells with zero regressions
against unthrottled `v1.7.0 (deterministic=False)` and zero leaked `/dev/shm` segments:

| Workload                          | Mode         |   B | v1 det=F in/step   | v1 det=T in/step   | v2.0 in/step       | vs det=F (in/step) | vs det=T (in/step) | Host wait (v1F→v2)   | H2D wait (v1F→v2)  | SHM (MiB/leak) | Gate |
| --------------------------------- | ------------ | --: | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | -------------------- | ------------------ | -------------- | ---- |
| `dcase_32k_efficientat`           | `cold_disk`  |  64 | 55.3/s / 1258.51ms | 52.8/s / 1239.70ms | 330.4/s / 186.40ms | 5.98x / 6.75x      | 6.26x / 6.65x      | 1093.88ms -> 16.86ms | 18.78ms -> 14.38ms | 859.4 / 0      | PASS |
| `dcase_32k_efficientat`           | `warm_cache` |  64 | 68.4/s / 980.98ms  | 67.7/s / 988.29ms  | 391.1/s / 154.60ms | 5.72x / 6.35x      | 5.77x / 6.39x      | 822.51ms -> 0.00ms   | 19.40ms -> 0.00ms  | 859.4 / 0      | PASS |
| `dinov2_10crop_vits16`            | `cold_disk`  |  64 | 9.6/s / 6894.74ms  | 9.7/s / 7387.12ms  | 181.3/s / 691.14ms | 18.86x / 9.98x     | 18.73x / 10.69x    | 6099.85ms -> 0.00ms  | 55.06ms -> 0.00ms  | 350.6 / 0      | PASS |
| `dinov2_10crop_vits16`            | `warm_cache` |  64 | 9.6/s / 7075.71ms  | 9.6/s / 7371.11ms  | 203.7/s / 690.77ms | 21.13x / 10.24x    | 21.15x / 10.67x    | 6309.44ms -> 0.00ms  | 45.21ms -> 0.00ms  | 350.6 / 0      | PASS |
| `imagenet_classification_vit_b16` | `cold_disk`  |  64 | 214.8/s / 479.46ms | 208.3/s / 488.72ms | 470.1/s / 443.41ms | 2.19x / 1.08x      | 2.26x / 1.10x      | 6.76ms -> 0.00ms     | 20.80ms -> 0.00ms  | 101.1 / 0      | PASS |
| `imagenet_classification_vit_b16` | `warm_cache` |  64 | 243.4/s / 489.40ms | 235.3/s / 490.98ms | 612.5/s / 447.30ms | 2.52x / 1.09x      | 2.60x / 1.10x      | 6.64ms -> 0.00ms     | 19.18ms -> 0.00ms  | 101.1 / 0      | PASS |
| `imagenet_rsb_a2_resnet50`        | `cold_disk`  |  64 | 92.6/s / 720.16ms  | 87.1/s / 769.12ms  | 302.8/s / 197.47ms | 3.27x / 3.65x      | 3.48x / 3.89x      | 513.82ms -> 0.00ms   | 22.83ms -> 0.00ms  | 101.1 / 0      | PASS |
| `imagenet_rsb_a2_resnet50`        | `warm_cache` |  64 | 97.3/s / 713.82ms  | 90.8/s / 713.45ms  | 348.7/s / 193.69ms | 3.58x / 3.69x      | 3.84x / 3.68x      | 508.99ms -> 0.00ms   | 21.02ms -> 0.00ms  | 101.1 / 0      | PASS |

Key observations:

- **Input throughput**: v2.0.0 delivers **2.19×–21.13×** higher input throughput than unthrottled
  `v1.7.0 (deterministic=False)` (and **2.26×–21.15×** vs `v1.7.0 (deterministic=True)`) while remaining fully
  deterministic by default via record-addressed host `PCG64` and coordinate-folded JAX Threefry RNG.
- **End-to-end training step latency**: v2.0.0 eliminates input starvation across ResNet-50 RSB A2 (**3.65×–3.69×**
  faster step), DINOv2 10-crop ViT-S/16 (**9.98×–10.24×** faster step), and DCASE 32 kHz EfficientAT (**6.35×–6.75×**
  faster step), and reduces GPU-compute-bound ViT-B/16 step latency by **1.08×–1.09×** by overlapping H2D transfers with
  step execution (`0.00 ms` exposed host and H2D wait).

## Multi-host per-host input scaling and bounded resource audit (2026-11-28)

Measured locally on an AMD Ryzen 9 7940HS (8 physical cores / 16 logical CPUs, Linux `7.3.5`, Python `3.12.16`,
`justdata 2.0.0`, `jax 0.12.1`, `grain 0.2.19`, zero TensorFlow) via `benchmarks/benchmark_input_resources.py`.

### Simulated `jax.distributed` multi-host scaling (`imagenet_rsb_a2`, `B_host = 32`)

Each simulated host process is pinned to disjoint physical CPU cores (1 Grain worker + 1 main/prefetcher per host,
constant `host_batch_size=32`, 30 measured batches after warmup):

| Hosts (`P`) | `B_host` | `B_global` | Per-host samp/s | Aggregate samp/s | Scaling efficiency | Peak `/dev/shm` (MiB) | Leaked SHM | Gate |
| ----------: | -------: | ---------: | --------------: | ---------------: | -----------------: | --------------------: | ---------: | ---- |
|           1 |       32 |         32 |            48.2 |             48.2 |             100.0% |                  31.9 |          0 | PASS |
|           2 |       32 |         64 |            47.7 |             95.4 |              99.0% |                  59.4 |          0 | PASS |
|           4 |       32 |        128 |            48.0 |            192.2 |              99.7% |                 114.5 |          0 | PASS |

Both `P = 2` (**99.0%**) and `P = 4` (**99.7%**) exceed the `>= 90%` per-host scaling efficiency gate with zero leaked
`/dev/shm` segments.

### Bounded dense-input streaming and Arrow IPC v2 cache check

All 16 fresh-subprocess dense streaming cases (4 shapes × 32 and 256 synthetic records × prefetch depths 1 and 2,
`batch_size=2`, `num_workers=2`) stayed far below the 1 GiB additional peak RSS ceiling with zero leaked `/dev/shm`
segments:

| Input shape   | Maximum additional peak RSS | Peak `/dev/shm` | Leaked SHM |
| ------------- | --------------------------: | --------------: | ---------: |
| 512 × 512     |                   136.2 MiB |        33.3 MiB |          0 |
| 1,024 × 1,024 |                   313.8 MiB |        52.3 MiB |          0 |
| 576 × 1,024   |                   215.9 MiB |        48.2 MiB |          0 |
| 1,024 × 576   |                   221.6 MiB |        48.2 MiB |          0 |

- **Arrow IPC v2 cache (`justdata.cache.v2`)**: The 32-record, 512 × 512 protected cache build completed cleanly
  (`state: "complete"`, `67,114,596` bytes total: `67,113,866` bytes `records.arrow` + `730` bytes `metadata.arrow`,
  `302.9 MiB` additional peak RSS, `24.3 MiB` peak `/dev/shm`, `0` leaked SHM segments).
- **Multi-worker quota abort safety**: The 1-byte `CachePolicy` quota probe (`num_workers=2`) failed fast with
  `failure_code: "quota_exceeded"`, left `state: "missing"` (no partial reusable cache), and leaked `0` `/dev/shm`
  segments.
