"""v2.0 Grain + NumPy + Pure-JAX input pipeline performance benchmarks.

Run from the repository root:

    uv run python benchmarks/benchmark_performance.py --json-out v2_perf.json

Keep top-level imports strictly host-safe so spawned Grain workers unpickling
``__mp_main__`` never load ``jax``, ``justdata.jax``, or device modules.

Benchmarks the core v2.0 modality matrix across both ``cold_disk`` (OS page-cache
evicted reads via ``posix_fadvise``) and ``warm_cache`` (materialized v2 Arrow IPC
``CachePolicy`` mmap reads):
- ``imagenet_classification``: ImageNet-224 classification (no-RA baseline)
- ``imagenet_rsb_a2``: ImageNet-224 RSB A2 with locked host CPU Pillow RA/TA +
  JAX Mixup/CutMix/RandomErasing
- ``dinov2_10crop``: DINOv2 10-crop SSL with JAX 9x9 separable ``GaussianBlur``
- ``dcase_32k_efficientat``: DCASE 32 kHz acoustic with JAX ``Precision.HIGHEST``
  EfficientAT STFT/LogMel + SpecAugment
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import importlib.util
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import wave

import numpy as np

from justdata.core.cache import CachePolicy, inspect_cache
from justdata.core.protocols import RecordSource
from justdata.core.specs import LoaderOptions, PipelineSpec

WORKLOAD_CHOICES: tuple[str, ...] = (
    "imagenet_classification",
    "imagenet_rsb_a2",
    "dinov2_10crop",
    "dcase_32k_efficientat",
)
READ_MODE_CHOICES: tuple[str, ...] = ("cold_disk", "warm_cache")


def _rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    raw_bytes = peak * 1024 if sys.platform != "darwin" else peak
    return round(raw_bytes / (1024 * 1024), 2)


def snapshot_dev_shm() -> tuple[int, set[str]]:
    """Return ``(total_bytes_used_by_psm_files, psm_filenames)`` in ``/dev/shm``."""
    shm_dir = Path("/dev/shm")
    if not shm_dir.is_dir():
        return 0, set()
    total = 0
    names: set[str] = set()
    for entry in shm_dir.iterdir():
        if entry.name.startswith("psm_"):
            try:
                total += entry.stat().st_size
                names.add(entry.name)
            except FileNotFoundError:
                pass
    return total, names


def wait_shm_clean(before_names: set[str], timeout_s: float = 3.0) -> int:
    """Wait briefly for Grain SHM unlink threads to finish and return leaked count."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        gc.collect()
        _, cur = snapshot_dev_shm()
        if not (cur - before_names):
            return 0
        time.sleep(0.05)
    _, cur = snapshot_dev_shm()
    return len(cur - before_names)


def summarize_ms(values_ms: Sequence[float]) -> dict[str, float]:
    """Return mean/p50/p95 millisecond summary statistics."""
    if not values_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def _interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def collect_hardware_info() -> dict[str, Any]:
    """Inspect active JAX devices, CPU/RAM/SHM, and installed package versions."""
    import jax

    gpu_info = "none"
    try:
        gpu_info = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    shm_total_gb = 0.0
    try:
        st = os.statvfs("/dev/shm")
        shm_total_gb = round((st.f_blocks * st.f_frsize) / (1024**3), 2)
    except Exception:
        pass

    packages: dict[str, str] = {"python": platform.python_version()}
    for pkg in (
        "justdata",
        "jax",
        "jaxlib",
        "grain",
        "numpy",
        "pyarrow",
        "pillow",
        "opencv-python-headless",
        "soundfile",
        "soxr",
        "equinox",
        "tensorflow",
    ):
        try:
            packages[pkg] = package_version(pkg)
        except PackageNotFoundError:
            packages[pkg] = "not_installed"

    return {
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(d) for d in jax.devices()],
        "device_count": jax.device_count(),
        "gpu_nvidia_smi": gpu_info,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "dev_shm_gb": shm_total_gb,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "tensorflow_installed": importlib.util.find_spec("tensorflow") is not None,
        "packages": packages,
    }


def evict_os_page_cache(paths: Sequence[str | os.PathLike[str]]) -> bool:
    """Advise the Linux kernel to evict ``paths`` from page cache for cold-disk reads."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    evicted_any = False
    for raw_path in paths:
        try:
            fd = os.open(os.fspath(raw_path), os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            evicted_any = True
        except OSError:
            pass
        finally:
            os.close(fd)
    return evicted_any


def generate_jpeg_fixtures(
    out_dir: Path,
    *,
    num_images: int = 512,
    size: int = 256,
    quality: int = 90,
    seed: int = 42,
    workers: int = 8,
) -> list[str]:
    """Generate deterministic non-degenerate RGB JPEG fixtures on local disk."""
    from PIL import Image

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    paths = [str(img_dir / f"img_{idx:05d}.jpg") for idx in range(num_images)]
    if (
        num_images > 0
        and Path(paths[0]).exists()
        and Path(paths[-1]).exists()
        and len(list(img_dir.glob("*.jpg"))) >= num_images
    ):
        return paths

    y = np.linspace(0.0, 2.0 * np.pi, size, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi, size, dtype=np.float32)[None, :]
    base_noise = np.random.default_rng(seed).integers(
        0, 64, size=(32, size, size, 3), dtype=np.uint8
    )

    def _write_one(idx: int) -> str:
        path = paths[idx]
        fx = 1.0 + (idx % 7) * 0.5
        fy = 1.0 + ((idx // 7) % 5) * 0.5
        phase = (idx * 0.37) % (2.0 * np.pi)
        r = (np.sin(fx * x + phase) * 0.5 + 0.5) * 190.0
        g = (np.cos(fy * y + phase * 0.7) * 0.5 + 0.5) * 190.0
        b = (np.sin(fx * x * 0.5 + fy * y * 0.5 + phase) * 0.5 + 0.5) * 190.0
        rgb = np.stack([r + 0.0 * y, g + 0.0 * x, b], axis=-1).astype(np.uint8)
        rgb = rgb + base_noise[idx % 32]
        Image.fromarray(rgb, mode="RGB").save(path, format="JPEG", quality=quality)
        return path

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_write_one, range(num_images)))
    return paths


def generate_wav_fixtures(
    out_dir: Path,
    *,
    num_clips: int = 256,
    sample_rate: int = 32000,
    duration_s: float = 10.0,
    seed: int = 43,
    workers: int = 8,
) -> list[str]:
    """Generate deterministic 32 kHz mono PCM-16 WAV fixtures on local disk."""
    tag = f"audio_{sample_rate}hz_{int(round(duration_s * 1000))}ms"
    wav_dir = out_dir / tag
    wav_dir.mkdir(parents=True, exist_ok=True)
    paths = [str(wav_dir / f"clip_{idx:05d}.wav") for idx in range(num_clips)]
    if (
        num_clips > 0
        and Path(paths[0]).exists()
        and Path(paths[-1]).exists()
        and len(list(wav_dir.glob("*.wav"))) >= num_clips
    ):
        return paths

    n_samples = int(round(sample_rate * duration_s))
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    templates = []
    for k in range(16):
        f1 = 220.0 + k * 75.0
        f2 = 1200.0 + k * 210.0
        sig = (
            0.35 * np.sin(2.0 * np.pi * f1 * t)
            + 0.25 * np.sin(2.0 * np.pi * f2 * t)
            + 0.15 * rng.standard_normal(n_samples).astype(np.float32)
        )
        templates.append(np.clip(sig * 32767.0, -32768.0, 32767.0).astype("<i2"))

    def _write_one(idx: int) -> str:
        path = paths[idx]
        shift = (idx * 997) % n_samples
        data = np.roll(templates[idx % 16], shift)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(data.tobytes())
        return path

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_write_one, range(num_clips)))
    return paths


# ---------------------------------------------------------------------------
# Picklable Host-Safe RecordSources (strictly JAX-free)
# ---------------------------------------------------------------------------


class CyclicImageFileSource:
    """Picklable cyclic RecordSource decoding RGB JPEGs via ``justdata.vision.host``."""

    def __init__(
        self,
        paths: Sequence[str],
        *,
        num_classes: int = 1000,
        total_items: int | None = None,
    ) -> None:
        self._paths = tuple(str(p) for p in paths)
        self._num_classes = int(num_classes)
        self._total = len(self._paths) if total_items is None else int(total_items)

    def __len__(self) -> int:
        return self._total

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        real_idx = int(index) % len(self._paths)
        return {
            "dataset": "synthetic_vision",
            "split": "train",
            "example_id": str(index),
            "path": self._paths[real_idx],
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        from justdata.vision.host.decode import decode_rgb_file

        real_idx = int(index) % len(self._paths)
        image = decode_rgb_file(self._paths[real_idx])
        return {
            "image": image,
            "label": np.int64(real_idx % self._num_classes),
            "metadata": dict(self.get_record_metadata(index)),
        }

    def source_digest(self) -> str:
        return (
            f"cyclic-images:{len(self._paths)}:{self._total}:"
            f"{self._num_classes}:{self._paths[0] if self._paths else ''}"
        )


class CyclicAudioFileSource:
    """Picklable cyclic RecordSource decoding WAV clips via ``justdata.acoustic.host``."""

    def __init__(
        self,
        paths: Sequence[str],
        *,
        num_classes: int = 10,
        total_items: int | None = None,
    ) -> None:
        self._paths = tuple(str(p) for p in paths)
        self._num_classes = int(num_classes)
        self._total = len(self._paths) if total_items is None else int(total_items)

    def __len__(self) -> int:
        return self._total

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        real_idx = int(index) % len(self._paths)
        return {
            "dataset": "synthetic_dcase32k",
            "split": "train",
            "example_id": str(index),
            "clip_id": f"clip_{real_idx:05d}",
            "path": self._paths[real_idx],
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        from justdata.acoustic.host.adapters import infer_duration
        from justdata.acoustic.host.decoding import AudioDecoder

        real_idx = int(index) % len(self._paths)
        decoder = AudioDecoder(allow_ffmpeg=False)
        waveform, sample_rate = decoder.decode_file(self._paths[real_idx])
        duration = infer_duration(int(waveform.shape[0]), int(sample_rate))
        meta = dict(self.get_record_metadata(index))
        meta["original_sample_rate"] = sample_rate
        meta["duration"] = duration
        return {
            "waveform": waveform,
            "sample_rate": sample_rate,
            "duration": duration,
            "label": np.int64(real_idx % self._num_classes),
            "metadata": meta,
        }

    def source_digest(self) -> str:
        return (
            f"cyclic-audio:{len(self._paths)}:{self._total}:"
            f"{self._num_classes}:{self._paths[0] if self._paths else ''}"
        )


class CyclicCachedRecordSource:
    """Picklable cyclic view over a materialized v2 Arrow IPC ``RecordSource``."""

    def __init__(self, inner: RecordSource, total_items: int) -> None:
        self._inner = inner
        self._base_len = len(inner)
        self._total = int(total_items)

    def __len__(self) -> int:
        return self._total

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        return self._inner.get_record_metadata(int(index) % self._base_len)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._inner[int(index) % self._base_len]

    def source_digest(self) -> str:
        return f"cyclic-cached:{self._inner.source_digest()}:{self._total}"


# ---------------------------------------------------------------------------
# Spec Builders (using real v2.0 public specs & presets)
# ---------------------------------------------------------------------------


def build_workload_spec(
    workload: str,
    *,
    num_classes: int | None = None,
    audio_duration_s: float = 10.0,
) -> PipelineSpec:
    """Build the canonical v2.0 ``PipelineSpec`` for ``workload``."""
    import justdata.acoustic.presets  # noqa: F401
    import justdata.vision.presets  # noqa: F401
    from justdata.acoustic.configs import (
        AudioPreset,
        LabelTransformConfig,
        SegmentStrategyConfig,
    )
    from justdata.vision.specs import (
        IMAGENET_NORM,
        VisionClassificationSpec,
        VisionDINOv2Spec,
    )

    if workload in ("imagenet_classification", "imagenet_classification_vit_b16"):
        return VisionClassificationSpec(
            image_size=224,
            val_resize_size="auto",
            crop_type="random_resized",
            interpolation="bicubic",
            augment_type="none",
            mixup_alpha=0.0,
            cutmix_alpha=0.0,
            label_smoothing=0.0,
            random_erasing_prob=0.0,
            num_classes=1000 if num_classes is None else num_classes,
            one_hot_labels=False,
            keep_hard_label_in_metadata=False,
            normalize_image=True,
            normalization_mode="mean_std",
            normalization_params=IMAGENET_NORM,
            permute_image=True,
        )

    if workload in (
        "imagenet_rsb_a2",
        "imagenet_rsb_a2_resnet50",
        "imagenet_rsb_a2_vit_b16",
    ):
        return VisionClassificationSpec.from_preset("imagenet_a2").replace(
            num_classes=1000 if num_classes is None else num_classes,
            keep_hard_label_in_metadata=False,
        )

    if workload in ("dinov2_10crop", "dinov2_10crop_vits16"):
        return VisionDINOv2Spec.from_preset("dinov2")

    if workload == "dcase_32k_efficientat":
        base = AudioPreset.from_preset("efficientat_32k_10s_logmel128")
        frames = round(audio_duration_s * 100)
        time_mask = 100 if audio_duration_s >= 5.0 else 20
        return base.replace(
            input_duration=audio_duration_s,
            segment=SegmentStrategyConfig(
                clip_duration=audio_duration_s,
                train_mode="random_crop",
                eval_mode="center_crop",
                pad_mode="zero",
                pad_position="right",
            ),
            static_shape=(1, 128, frames),
            label_transform=LabelTransformConfig(
                mode="index",
                num_classes=10 if num_classes is None else num_classes,
            ),
            train_augment={
                "spec_augment": {
                    "freq_mask_max_width": 24,
                    "num_freq_masks": 2,
                    "time_mask_max_width": time_mask,
                    "num_time_masks": 2,
                    "prob": 1.0,
                }
            },
        )

    raise ValueError(f"Unsupported workload: {workload!r}")


# ---------------------------------------------------------------------------
# Timed DevicePrefetcher wrapping real v2.0 PipelineBundle + DevicePrefetcher
# ---------------------------------------------------------------------------


class _TimedHostIterator:
    """Thin timing proxy over ``bundle.iter_host()`` capturing host-wait intervals."""

    def __init__(self, inner: Iterator[dict[str, Any]]) -> None:
        self._inner = inner
        self.host_wait_ms: list[float] = []
        self.host_intervals: list[tuple[float, float]] = []
        self.peak_shm_bytes: int = 0
        self._lock = threading.Lock()

    def __iter__(self) -> _TimedHostIterator:
        return self

    def __next__(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        item = next(self._inner)
        t1 = time.perf_counter()
        shm_bytes, _ = snapshot_dev_shm()
        with self._lock:
            self.host_wait_ms.append((t1 - t0) * 1000.0)
            self.host_intervals.append((t0, t1))
            if shm_bytes > self.peak_shm_bytes:
                self.peak_shm_bytes = shm_bytes
        return item

    def close(self) -> None:
        close_fn = getattr(self._inner, "close", None)
        if callable(close_fn):
            close_fn()


def open_timed_prefetcher(
    bundle: Any,
    *,
    sharding: Any | None = None,
    prefetch: int = 2,
    epoch: int = 0,
) -> Any:
    """Open an instrumented subclass of ``justdata.jax.prefetch.DevicePrefetcher``.

    Measures per-batch:
    - ``producer_host_wait_ms``: time spent inside ``next(host_iter)`` on producer thread.
    - ``h2d_dma_ms``: time spent inside ``_put_batch_to_device`` + device sync.
    - ``consumer_prefetch_wait_ms``: total time consumer blocks in ``next(prefetcher)``.
    - ``exposed_host_wait_ms`` & ``exposed_h2d_wait_ms``: exact overlap of consumer wait
      interval with producer host-wait and H2D DMA intervals.
    """
    import jax

    from justdata.jax.prefetch import DevicePrefetcher, resolve_device_sharding

    host_iter = _TimedHostIterator(bundle.iter_host(epoch=epoch))
    resolved_sharding = resolve_device_sharding(sharding, bundle.topology)

    class _TimedDevicePrefetcher(DevicePrefetcher):
        def __init__(self) -> None:
            self._timed_host = host_iter
            self._h2d_intervals: list[tuple[float, float]] = []
            self.h2d_dma_ms: list[float] = []
            self.consumer_prefetch_wait_ms: list[float] = []
            self.exposed_host_wait_ms: list[float] = []
            self.exposed_h2d_wait_ms: list[float] = []
            self._batch_cursor = 0
            self._meta_lock = threading.Lock()
            super().__init__(
                host_iter,
                topology=bundle.topology,
                global_batch_size=bundle._loader_options.global_batch_size,
                sharding=resolved_sharding,
                prefetch=prefetch,
                expected_schema=bundle.host_schema,
                metadata_mode=bundle._loader_options.metadata_mode,
                cardinality=bundle.cardinality,
            )

        @property
        def producer_host_wait_ms(self) -> list[float]:
            return self._timed_host.host_wait_ms

        @property
        def peak_shm_bytes(self) -> int:
            return self._timed_host.peak_shm_bytes

        def _prepare_item(self, raw_item: Any) -> tuple[dict[str, Any], Any]:
            t0 = time.perf_counter()
            device_batch, tracking = super()._prepare_item(raw_item)
            jax.block_until_ready(device_batch)
            t1 = time.perf_counter()
            with self._meta_lock:
                self.h2d_dma_ms.append((t1 - t0) * 1000.0)
                self._h2d_intervals.append((t0, t1))
            return device_batch, tracking

        def __next__(self) -> dict[str, Any]:
            c0 = time.perf_counter()
            batch = super().__next__()
            c1 = time.perf_counter()
            idx = self._batch_cursor
            self._batch_cursor += 1
            self.consumer_prefetch_wait_ms.append((c1 - c0) * 1000.0)
            with self._timed_host._lock:
                h_iv = (
                    self._timed_host.host_intervals[idx]
                    if idx < len(self._timed_host.host_intervals)
                    else (0.0, 0.0)
                )
            with self._meta_lock:
                d_iv = (
                    self._h2d_intervals[idx]
                    if idx < len(self._h2d_intervals)
                    else (0.0, 0.0)
                )
            self.exposed_host_wait_ms.append(
                _interval_overlap(c0, c1, h_iv[0], h_iv[1]) * 1000.0
            )
            self.exposed_h2d_wait_ms.append(
                _interval_overlap(c0, c1, d_iv[0], d_iv[1]) * 1000.0
            )
            return batch

    return _TimedDevicePrefetcher()


def build_v2_bundle(
    workload: str,
    *,
    read_mode: str,
    batch_size: int,
    total_batches: int,
    num_workers: int,
    jpeg_paths: Sequence[str],
    wav_paths: Sequence[str],
    cache_root: Path,
    audio_duration_s: float = 10.0,
    per_worker_buffer_size: int | None = None,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """Build a real v2.0 ``PipelineBundle`` for ``cold_disk`` or ``warm_cache``."""
    from justdata.jax.loader import load

    spec = build_workload_spec(workload, audio_duration_s=audio_duration_s)
    total_items = total_batches * batch_size
    buf_size = (
        per_worker_buffer_size
        if per_worker_buffer_size is not None
        else (1 if batch_size >= 128 else 2)
    )
    options = LoaderOptions(
        global_batch_size=batch_size,
        mode="train",
        seed=seed,
        num_workers=num_workers,
        per_worker_buffer_size=buf_size,
        drop_remainder=True,
        metadata_mode="none",
    )

    is_audio = workload == "dcase_32k_efficientat"
    paths = wav_paths if is_audio else jpeg_paths

    if read_mode == "cold_disk":
        evicted = evict_os_page_cache(paths)
        source: RecordSource = (
            CyclicAudioFileSource(paths, num_classes=10, total_items=total_items)
            if is_audio
            else CyclicImageFileSource(paths, num_classes=1000, total_items=total_items)
        )
        bundle = load(source, None, spec, loader_options=options)
        return bundle, {"read_mode": "cold_disk", "page_cache_evicted": evicted}

    if read_mode == "warm_cache":
        base_source: RecordSource = (
            CyclicAudioFileSource(paths, num_classes=10, total_items=len(paths))
            if is_audio
            else CyclicImageFileSource(paths, num_classes=1000, total_items=len(paths))
        )
        cache_dir = cache_root / f"cache_{workload}_{int(round(audio_duration_s))}s"
        policy = CachePolicy(
            path=cache_dir,
            cutpoint="host_preprocessed",
            max_bytes=8 * (1 << 30),
            max_examples=max(len(paths), 1),
            mmap=True,
        )
        base_opts = LoaderOptions(
            global_batch_size=min(batch_size, max(1, len(paths))),
            mode="train",
            seed=seed,
            num_workers=num_workers,
            per_worker_buffer_size=1,
            drop_remainder=False,
            metadata_mode="none",
        )
        t_mat0 = time.perf_counter()
        cached_bundle = load(
            base_source, None, spec, loader_options=base_opts, cache=policy
        )
        mat_s = time.perf_counter() - t_mat0
        cache_status = inspect_cache(cache_dir)
        if cache_status.get("state") != "complete":
            raise RuntimeError(f"Expected complete v2 cache, got {cache_status}")

        # Reuse the real mmap ArrowRecordStore and compiled host_preprocessed plan.
        cyclic_cached = CyclicCachedRecordSource(cached_bundle._source, total_items)
        final_bundle = replace(
            cached_bundle,
            cardinality=total_batches,
            _source=cyclic_cached,
            _loader_options=options,
        )
        return final_bundle, {
            "read_mode": "warm_cache",
            "cache_cutpoint": "host_preprocessed",
            "cache_bytes": cache_status.get("bytes", 0),
            "cache_count": cache_status.get("count", 0),
            "cache_open_or_build_s": round(mat_s, 3),
        }

    raise ValueError(f"Unsupported read_mode: {read_mode!r}")


def benchmark_input_workload(
    workload: str,
    *,
    read_mode: str,
    batch_size: int,
    warmup: int,
    steps: int,
    num_workers: int,
    jpeg_paths: Sequence[str],
    wav_paths: Sequence[str],
    cache_root: Path,
    audio_duration_s: float = 10.0,
    prefetch: int | None = None,
) -> dict[str, Any]:
    """Run one v2.0 input-stage benchmark cell (Grain host + async H2D + JIT device_transform)."""
    import jax

    total_batches = warmup + steps
    eff_prefetch = prefetch if prefetch is not None else (1 if batch_size >= 128 else 2)
    _, shm_before = snapshot_dev_shm()
    bundle, mode_meta = build_v2_bundle(
        workload,
        read_mode=read_mode,
        batch_size=batch_size,
        total_batches=total_batches,
        num_workers=num_workers,
        jpeg_paths=jpeg_paths,
        wav_paths=wav_paths,
        cache_root=cache_root,
        audio_duration_s=audio_duration_s,
    )
    jit_dt = jax.jit(bundle.device_transform)
    step_key = jax.random.key(0)
    dt_ms: list[float] = []
    t_start = 0.0

    with open_timed_prefetcher(bundle, prefetch=eff_prefetch, epoch=0) as pref:
        for idx in range(total_batches):
            if idx == warmup:
                t_start = time.perf_counter()
            dev_batch = next(pref)
            t0 = time.perf_counter()
            ready_batch = jit_dt(dev_batch, jax.random.fold_in(step_key, idx))
            jax.block_until_ready(ready_batch)
            t1 = time.perf_counter()
            if idx >= warmup:
                dt_ms.append((t1 - t0) * 1000.0)
        t_end = time.perf_counter()
        host_wait = summarize_ms(pref.producer_host_wait_ms[warmup : warmup + steps])
        h2d_put = summarize_ms(pref.h2d_dma_ms[warmup : warmup + steps])
        h2d_wait = summarize_ms(pref.exposed_h2d_wait_ms[warmup : warmup + steps])
        prefetch_wait = summarize_ms(
            pref.consumer_prefetch_wait_ms[warmup : warmup + steps]
        )
        peak_shm_mib = round(pref.peak_shm_bytes / (1024 * 1024), 2)

    del bundle, jit_dt, dev_batch, ready_batch
    jax.clear_caches()
    gc.collect()
    leaked_shm = wait_shm_clean(shm_before)

    elapsed = max(t_end - t_start, 1e-9)
    return {
        "workload": workload,
        "read_mode": read_mode,
        "batch_size": batch_size,
        "warmup": warmup,
        "steps": steps,
        "num_workers": num_workers,
        "prefetch": eff_prefetch,
        "input_samples_per_sec": round((steps * batch_size) / elapsed, 2),
        "input_host_wait": host_wait,
        "input_h2d_put": h2d_put,
        "input_h2d_wait": h2d_wait,
        "input_prefetch_wait": prefetch_wait,
        "device_transform": summarize_ms(dt_ms),
        "peak_dev_shm_mib": peak_shm_mib,
        "leaked_shm_segments": leaked_shm,
        "peak_rss_mib": _rss_mib(),
        "mode_details": mode_meta,
    }


def _parse_int_list(raw: list[str]) -> list[int]:
    out: list[int] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                out.append(int(tok))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workloads",
        nargs="+",
        default=list(WORKLOAD_CHOICES),
        choices=list(WORKLOAD_CHOICES),
    )
    parser.add_argument(
        "--read-modes",
        nargs="+",
        default=list(READ_MODE_CHOICES),
        choices=list(READ_MODE_CHOICES),
    )
    parser.add_argument("--batch-sizes", nargs="+", default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--num-wavs", type=int, default=128)
    parser.add_argument("--audio-duration", type=float, default=10.0)
    parser.add_argument("--fixture-dir", type=Path, default=None)
    parser.add_argument("--keep-fixtures", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    hw = collect_hardware_info()
    is_accel = hw["jax_backend"] in ("gpu", "tpu")
    batch_sizes = (
        _parse_int_list(args.batch_sizes)
        if args.batch_sizes is not None
        else ([64] if is_accel else [16])
    )
    num_workers = (
        args.workers
        if args.workers is not None
        else min(4, max(1, (hw["cpu_count"] or 2)))
    )

    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="justdata-perf-")
        if args.fixture_dir is None
        else None
    )
    root_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.fixture_dir
    assert root_dir is not None
    root_dir.mkdir(parents=True, exist_ok=True)
    cache_root = root_dir / "v2_caches"
    cache_root.mkdir(parents=True, exist_ok=True)

    try:
        need_images = any(w != "dcase_32k_efficientat" for w in args.workloads)
        need_wavs = "dcase_32k_efficientat" in args.workloads
        jpeg_paths = (
            generate_jpeg_fixtures(root_dir, num_images=args.num_images, size=256)
            if need_images
            else []
        )
        wav_paths = (
            generate_wav_fixtures(
                root_dir,
                num_clips=args.num_wavs,
                sample_rate=32000,
                duration_s=args.audio_duration,
            )
            if need_wavs
            else []
        )

        entries: list[dict[str, Any]] = []
        for workload in args.workloads:
            for read_mode in args.read_modes:
                for batch_size in batch_sizes:
                    res = benchmark_input_workload(
                        workload,
                        read_mode=read_mode,
                        batch_size=batch_size,
                        warmup=args.warmup,
                        steps=args.steps,
                        num_workers=num_workers,
                        jpeg_paths=jpeg_paths,
                        wav_paths=wav_paths,
                        cache_root=cache_root,
                        audio_duration_s=args.audio_duration,
                    )
                    entries.append(res)
                    print(
                        f"[perf] {workload} | {read_mode} | B={batch_size}: "
                        f"{res['input_samples_per_sec']:.1f} samp/s | "
                        f"host={res['input_host_wait']['mean_ms']:.2f}ms | "
                        f"h2d_dma={res['input_h2d_put']['mean_ms']:.2f}ms | "
                        f"dev_t={res['device_transform']['mean_ms']:.2f}ms | "
                        f"shm={res['peak_dev_shm_mib']:.1f} MiB (leaked={res['leaked_shm_segments']})",
                        flush=True,
                    )

        total_leaked = sum(int(e["leaked_shm_segments"]) for e in entries)
        report = {
            "schema_version": 2,
            "benchmark": "performance",
            "justdata_version": hw["packages"].get("justdata", "unknown"),
            "tensorflow_installed": hw["tensorflow_installed"],
            "hardware": hw,
            "config": {
                "workloads": args.workloads,
                "read_modes": args.read_modes,
                "batch_sizes": batch_sizes,
                "warmup": args.warmup,
                "steps": args.steps,
                "num_workers": num_workers,
                "audio_duration_s": args.audio_duration,
            },
            "workloads": entries,
            "shm_audit": {
                "total_leaked_segments": total_leaked,
                "peak_dev_shm_mib": round(
                    max((float(e["peak_dev_shm_mib"]) for e in entries), default=0.0), 2
                ),
            },
        }
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Wrote performance report to {args.json_out}", flush=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        elif not args.keep_fixtures:
            shutil.rmtree(cache_root, ignore_errors=True)


if __name__ == "__main__":
    main()
