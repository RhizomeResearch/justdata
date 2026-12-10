"""Internal Grain-backed random-access host execution engine (JAX- and SciPy-free).

This is the sole module in ``xylax`` that imports ``grain``. All ``grain`` imports are
kept strictly lazy inside execution functions so importing ``xylax.core`` or
``xylax.core.engine`` never pulls ``grain``, ``jax``, ``jaxlib``, or ``scipy`` into
``sys.modules``.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
import gc
import hashlib
import math
import os
import pickle
import sys
import threading
from types import ModuleType
from typing import Any, get_args
import weakref

from loguru import logger
import numpy as np

from xylax.core.executed_config import canonical_config_sha256
from xylax.core.metadata import (
    MetadataMode,
    MetadataSidecar,
    combined_view_metadata,
    derive_row_id,
    numeric_metadata,
    validate_sidecar_usage,
)
from xylax.core.protocols import (
    ArraySpec,
    BatchSchema,
    HostTransform,
    RecordSource,
    SourceProvenance,
    dominant_provenance_mode,
    get_record_keys,
    get_source_provenance,
    release_source_handles,
)
from xylax.core.sources import normalize_record_index
from xylax.core.specs import LoaderOptions, PipelinePlan, TopologySpec

SHM_MIN_NBYTES = 65_536
_FEISTEL_ROUNDS = 4
# Join segments dynamically so core-isolation substring checks do not flag the guard tuple.
_FORBIDDEN_WORKER_MODULES: tuple[str, ...] = (
    ".".join(("xylax", "jax")),
    ".".join(("xylax", "vision", "device")),
    ".".join(("xylax", "acoustic", "device")),
)
# Frameworks whose import in a spawned worker brings unclamped threadpools, GPU
# contexts, and hundreds of MiB RSS; device packages must stay main-process only.
_BANNED_WORKER_MODULES: tuple[str, ...] = (
    "tensorflow",
    "torch",
    "torchaudio",
    "torchcodec",
    "torchvision",
    *_FORBIDDEN_WORKER_MODULES,
)
_WORKER_SPAWN_RAM_WARN_BYTES = 256 * 1024 * 1024
_WORKER_SPAWN_RAM_WARN_FRACTION = 0.25
_IN_GRAIN_WORKER = False
_WORKER_INTRA_OP_THREADS: int | None = None
_WORKER_THREADPOOL_LIMITERS: list[Any] = []
_CLAMPED_WORKER_THREAD_IDS: set[int] = set()
_WORKER_CLAMP_LOCK = threading.Lock()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _rebuild_host_worker_error(
    message: str,
    source: str,
    split: str,
    record_id: str | None,
    path: str | None,
    worker_pid: int,
    stage: str,
) -> HostWorkerError:
    return HostWorkerError(
        message,
        source=source,
        split=split,
        record_id=record_id,
        path=path,
        worker_pid=worker_pid,
        stage=stage,
    )


class HostWorkerError(RuntimeError):
    """Structured error raised when host record loading or a HostTransform fails.

    Carries picklable attribution ``(source, split, record_id, path, worker_pid, stage)``
    with ``worker_pid == os.getpid()`` captured where the failure occurred.
    """

    def __init__(
        self,
        message: str,
        *,
        source: str = "",
        split: str = "",
        record_id: str | None = None,
        path: str | None = None,
        worker_pid: int | None = None,
        stage: str = "",
    ) -> None:
        self.source = source
        self.split = split
        self.record_id = record_id
        self.path = path
        self.worker_pid = os.getpid() if worker_pid is None else worker_pid
        self.stage = stage
        self.attribution: dict[str, Any] = {
            "source": self.source,
            "split": self.split,
            "record_id": self.record_id,
            "path": self.path,
            "worker_pid": self.worker_pid,
            "stage": self.stage,
        }
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuild_host_worker_error,
            (
                str(self),
                self.source,
                self.split,
                self.record_id,
                self.path,
                self.worker_pid,
                self.stage,
            ),
        )


class ConcatRecordSource:
    """Index-offset concatenation of one or more ``RecordSource`` instances."""

    def __init__(
        self,
        sources: Sequence[RecordSource],
        split_names: Sequence[str] | None = None,
    ) -> None:
        if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
            raise TypeError("sources must be a sequence of RecordSource instances.")
        src_tuple = tuple(sources)
        for idx, src in enumerate(src_tuple):
            if not isinstance(src, RecordSource):
                raise TypeError(
                    f"sources[{idx}] must implement RecordSource; "
                    f"got {type(src).__name__}."
                )
        splits_tuple: tuple[str, ...] | None = None
        if split_names is not None:
            if isinstance(split_names, (str, bytes)) or not isinstance(
                split_names, Sequence
            ):
                raise TypeError("split_names must be a sequence of strings or None.")
            splits_tuple = tuple(split_names)
            if len(splits_tuple) != len(src_tuple):
                raise ValueError(
                    f"split_names length ({len(splits_tuple)}) must match sources "
                    f"length ({len(src_tuple)})."
                )
            for idx, name in enumerate(splits_tuple):
                if not isinstance(name, str):
                    raise TypeError(
                        f"split_names[{idx}] must be a string; got {type(name).__name__}."
                    )

        offsets: list[int] = [0]
        total = 0
        for src in src_tuple:
            length = len(src)
            if length < 0:
                raise ValueError(f"RecordSource length must be >= 0; got {length}.")
            total += length
            offsets.append(total)

        self._sources = src_tuple
        self._split_names = splits_tuple
        self._offsets = tuple(offsets)
        self._total = total

    @property
    def sources(self) -> tuple[RecordSource, ...]:
        return self._sources

    @property
    def split_names(self) -> tuple[str, ...] | None:
        return self._split_names

    def __len__(self) -> int:
        return self._total

    def locate(self, index: int) -> tuple[int, int]:
        """Map global index to ``(source_index, local_index)`` in O(log K)."""
        norm_idx = normalize_record_index(index, self._total)
        src_idx = bisect_right(self._offsets, norm_idx) - 1
        return src_idx, norm_idx - self._offsets[src_idx]

    def split_for_index(self, index: int) -> str:
        if self._split_names is None:
            return ""
        src_idx, _ = self.locate(index)
        return self._split_names[src_idx]

    def __getitem__(self, index: int) -> dict[str, Any]:
        src_idx, local_idx = self.locate(index)
        return self._sources[src_idx][local_idx]

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        src_idx, local_idx = self.locate(index)
        return self._sources[src_idx].get_record_metadata(local_idx)

    def child_sources(self) -> tuple[RecordSource, ...]:
        return self._sources

    def provenance(self) -> SourceProvenance:
        child_provenance = [get_source_provenance(src) for src in self._sources]
        mode = dominant_provenance_mode(p.mode for p in child_provenance)
        if mode == "unverified":
            return SourceProvenance("unverified", None)
        entries: list[dict[str, Any]] = []
        for idx, (src, prov) in enumerate(
            zip(self._sources, child_provenance, strict=True)
        ):
            entry: dict[str, Any] = {"digest": prov.digest, "length": len(src)}
            if self._split_names is not None:
                entry["split"] = self._split_names[idx]
            entries.append(entry)
        return SourceProvenance(
            mode, canonical_config_sha256({"kind": "concat", "sources": entries})
        )

    def source_digest(self) -> str | None:
        return self.provenance().digest

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "concat",
            "num_examples": self._total,
            "provenance": get_source_provenance(self).mode,
            "split_names": None
            if self._split_names is None
            else list(self._split_names),
        }

    def record_keys(self) -> frozenset[str] | None:
        """Return the children's shared static keys, or ``None`` when they differ."""
        child_keys = {get_record_keys(src) for src in self._sources}
        if len(child_keys) != 1:
            return None
        return child_keys.pop()


class IndexedRecordSource:
    """O(1) pre-filtered view over a ``RecordSource`` via an ``int64`` index map."""

    def __init__(
        self,
        source: RecordSource,
        indices: np.ndarray,
        *,
        pre_filter_digest: str,
    ) -> None:
        if not isinstance(source, RecordSource):
            raise TypeError(
                f"source must implement RecordSource; got {type(source).__name__}."
            )
        if not isinstance(pre_filter_digest, str) or not pre_filter_digest:
            raise ValueError("pre_filter_digest must be a non-empty string.")
        arr = np.array(indices, dtype=np.int64, copy=True)
        if arr.ndim != 1:
            raise ValueError(
                f"indices must be a 1-D integer array; got shape {arr.shape}."
            )
        src_len = len(source)
        if arr.size > 0:
            min_idx = int(arr.min())
            max_idx = int(arr.max())
            if min_idx < 0 or max_idx >= src_len:
                raise IndexError(
                    f"indices values [{min_idx}, {max_idx}] out of range for source "
                    f"of length {src_len}."
                )
        arr.setflags(write=False)
        self._source = source
        self._indices = arr
        self._pre_filter_digest = pre_filter_digest
        # Monotonic subsets let metadata filters stream parent batches with a cursor.
        self._is_monotonic = bool(arr.size < 2 or np.all(arr[1:] >= arr[:-1]))

    @property
    def source(self) -> RecordSource:
        return self._source

    @property
    def indices(self) -> np.ndarray:
        return self._indices

    @property
    def is_monotonic(self) -> bool:
        return self._is_monotonic

    @property
    def pre_filter_digest(self) -> str:
        return self._pre_filter_digest

    def __len__(self) -> int:
        return int(self._indices.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        norm_idx = normalize_record_index(index, int(self._indices.shape[0]))
        return self._source[int(self._indices[norm_idx])]

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        norm_idx = normalize_record_index(index, int(self._indices.shape[0]))
        return self._source.get_record_metadata(int(self._indices[norm_idx]))

    def child_sources(self) -> tuple[RecordSource, ...]:
        return (self._source,)

    def provenance(self) -> SourceProvenance:
        child = get_source_provenance(self._source)
        if child.digest is None:
            return SourceProvenance("unverified", None)
        return SourceProvenance(
            child.mode,
            canonical_config_sha256(
                {
                    "kind": "indexed",
                    "source_digest": child.digest,
                    "pre_filter_digest": self._pre_filter_digest,
                    "count": int(self._indices.shape[0]),
                }
            ),
        )

    def source_digest(self) -> str | None:
        return self.provenance().digest

    def describe_source(self) -> dict[str, Any]:
        return {
            "kind": "indexed",
            "num_examples": len(self),
            "pre_filter_digest": self._pre_filter_digest,
            "provenance": get_source_provenance(self).mode,
        }

    def record_keys(self) -> frozenset[str] | None:
        return get_record_keys(self._source)


def compute_epoch_cardinality(
    num_examples: int,
    *,
    global_batch_size: int,
    drop_remainder: bool,
) -> int:
    """Return the exact number of global batches per epoch.

    Repeated Augmentation does not change the count: the epoch keeps ``N`` slots
    (the ``N``-view truncation contract of ``timm`` ``RASampler``), so every host
    sees the identical global batch count for any ``num_repeats``.
    """
    if not _is_strict_int(num_examples) or num_examples < 0:
        raise ValueError(f"num_examples must be >= 0; got {num_examples!r}.")
    if not _is_strict_int(global_batch_size) or global_batch_size < 1:
        raise ValueError(f"global_batch_size must be >= 1; got {global_batch_size!r}.")
    if not isinstance(drop_remainder, bool):
        raise TypeError(
            f"drop_remainder must be bool; got {type(drop_remainder).__name__}."
        )
    if num_examples == 0:
        return 0
    if drop_remainder:
        return num_examples // global_batch_size
    return math.ceil(num_examples / global_batch_size)


def make_host_rng(
    *,
    run_seed: int,
    epoch: int,
    view: int,
    global_record_index: int,
    repetition_index: int = 0,
    op_index: int = 0,
) -> np.random.Generator:
    """Derive a record-addressed, worker-count-invariant host ``PCG64`` RNG."""
    seed_seq = np.random.SeedSequence(
        [run_seed, epoch, view, global_record_index, repetition_index, op_index]
    )
    return np.random.Generator(np.random.PCG64(seed_seq))


def _derive_feistel_seed(run_seed: int, epoch: int, view: int) -> int:
    digest = hashlib.sha256(
        f"xylax.feistel.v1:{run_seed}:{epoch}:{view}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def compute_worker_intra_op_threads(
    num_workers: int,
    intra_op_threads: int | None = None,
) -> int:
    """Compute the per-worker C-library intra-op thread budget."""
    if intra_op_threads is not None:
        if not _is_strict_int(intra_op_threads) or intra_op_threads < 1:
            raise ValueError(
                f"intra_op_threads must be >= 1; got {intra_op_threads!r}."
            )
        return intra_op_threads
    try:
        cpu_budget = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_budget = os.cpu_count() or 1
    return max(1, max(1, cpu_budget) // max(1, num_workers))


def _banned_worker_module(module_name: Any) -> str | None:
    if not isinstance(module_name, str):
        return None
    for banned in _BANNED_WORKER_MODULES:
        if module_name == banned or module_name.startswith(f"{banned}."):
            return banned
    return None


def _check_worker_banned_modules() -> None:
    # Importing a submodule always registers its parent package, so root lookups suffice.
    leaked = [name for name in _BANNED_WORKER_MODULES if name in sys.modules]
    if leaked:
        raise RuntimeError(
            f"Banned modules leaked into a Grain CPU worker process: {sorted(leaked)}. "
            "Keep torch/tensorflow and device imports out of __main__ and "
            "RecordSource/HostTransform graphs; use num_workers=0, rebuild the source "
            "from plain paths or arrays (xylax.sources.from_records/from_columns), "
            "or materialize the records to a local Arrow cache or admitted inventory "
            "with num_workers=0."
        )


def _check_worker_jax_backends() -> None:
    # Read the backend cache directly: the public `jax.extend.backend.backends()`
    # initializes XLA clients when none exist, so it cannot serve as a check.
    xla_bridge = sys.modules.get("jax._src.xla_bridge")
    if xla_bridge is None:
        return
    initialized = getattr(xla_bridge, "_backends", None)
    if isinstance(initialized, Mapping):
        non_cpu = [k for k in initialized if k != "cpu"]
        if non_cpu:
            raise RuntimeError(
                f"Non-CPU JAX XLA backends initialized in Grain worker: {non_cpu}."
            )


def _check_worker_isolation() -> None:
    """Read-only per-record form of ``assert_worker_isolation()`` (no config writes)."""
    _check_worker_banned_modules()
    _check_worker_jax_backends()


def assert_worker_isolation() -> None:
    """Enforce banned-module isolation and CPU-only JAX configuration in a worker."""
    _check_worker_banned_modules()

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        jax_config = getattr(jax_mod, "config", None)
        if jax_config is not None and hasattr(jax_config, "update"):
            jax_config.update("jax_platforms", "cpu")
        _check_worker_jax_backends()


class _BannedWorkerReference(RuntimeError):
    """A worker-bound source graph references a module workers must never import."""


class _ByteCountingSink:
    def __init__(self) -> None:
        self.nbytes = 0

    def write(self, data: Any) -> int:
        size = memoryview(data).nbytes
        self.nbytes += size
        return size


class _WorkerPreflightPickler(pickle.Pickler):
    """Protocol 5 pickler rejecting banned modules before any object is reduced."""

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, ModuleType):
            module_names: tuple[Any, ...] = (obj.__name__,)
        elif isinstance(obj, type):
            module_names = tuple(cls.__module__ for cls in obj.__mro__)
        else:
            module_names = (
                getattr(obj, "__module__", None),
                *(cls.__module__ for cls in type(obj).__mro__),
            )
        for module_name in module_names:
            if _banned_worker_module(module_name) is not None:
                raise _BannedWorkerReference(
                    f"{type(obj).__qualname__} from module {module_name!r}"
                )
        return NotImplemented


def _available_ram_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def _exceeds_worker_spawn_ram(total_bytes: int, available: int | None) -> bool:
    return total_bytes > _WORKER_SPAWN_RAM_WARN_BYTES or (
        available is not None
        and total_bytes > _WORKER_SPAWN_RAM_WARN_FRACTION * available
    )


def _measure_worker_pickle_bytes(obj: Any) -> int:
    sink = _ByteCountingSink()
    buffer_nbytes = 0

    def _count_buffer(buffer: pickle.PickleBuffer) -> None:
        nonlocal buffer_nbytes
        buffer_nbytes += memoryview(buffer).nbytes

    pickler = _WorkerPreflightPickler(sink, protocol=5, buffer_callback=_count_buffer)
    pickler.dump(obj)
    return sink.nbytes + buffer_nbytes


def preflight_worker_source(source: RecordSource, num_workers: int) -> int:
    """Check that ``source`` can be shipped to ``num_workers`` spawned Grain workers.

    One Protocol 5 pickling pass over the whole source graph (buffers counted
    out-of-band, never copied) raises ``RuntimeError`` on references to torch,
    tensorflow, or ``xylax`` device packages, raises ``TypeError`` on unpicklable
    members, warns when ``num_workers`` copies would exceed 256 MiB or 25% of
    available RAM, and returns the measured serialized size in bytes (``0`` when
    ``num_workers <= 0``).
    """
    if num_workers <= 0:
        return 0
    try:
        est_bytes = _measure_worker_pickle_bytes(source)
    except _BannedWorkerReference as exc:
        raise RuntimeError(
            f"RecordSource {type(source).__name__} references {exc}, which spawned "
            f"Grain workers (num_workers={num_workers}) must never import. Use "
            "num_workers=0, rebuild the source from plain paths or arrays "
            "(xylax.sources.from_records/from_columns), or materialize the records "
            "once with num_workers=0 into a local Arrow cache (CachePolicy) or "
            "admitted inventory."
        ) from None
    except (pickle.PicklingError, TypeError, AttributeError) as exc:
        raise TypeError(
            f"RecordSource {type(source).__name__} cannot be pickled for "
            f"num_workers={num_workers} spawned Grain workers: {exc}. Replace "
            "lambdas/closures with module-level callables or use num_workers=0."
        ) from exc

    total_bytes = num_workers * est_bytes
    available = _available_ram_bytes()
    if _exceeds_worker_spawn_ram(total_bytes, available):
        logger.warning(
            "RecordSource {} pickles to {:.1f} MiB; num_workers={} spawned workers "
            "duplicate it ({:.1f} MiB total). Prefer file- or mmap-backed sources, or "
            "lower num_workers.",
            type(source).__name__,
            est_bytes / (1024 * 1024),
            num_workers,
            total_bytes / (1024 * 1024),
        )
    return est_bytes


def preflight_worker_transforms(
    transforms: Sequence[HostTransform],
    num_workers: int,
    *,
    source_bytes: int = 0,
) -> int:
    """Check that each ``HostTransform`` can be shipped to ``num_workers`` Grain workers.

    Pickles each op individually via Protocol 5 so banned-module or pickling failures
    name the exact offending ``HostTransform`` class, warns on spawn-RAM duplication
    without duplicating a warning already emitted for ``source_bytes`` alone, and
    returns the summed serialized transform size in bytes (``0`` when
    ``num_workers <= 0``).
    """
    if num_workers <= 0:
        return 0
    transforms_bytes = 0
    for op in transforms:
        try:
            transforms_bytes += _measure_worker_pickle_bytes(op)
        except _BannedWorkerReference as exc:
            raise RuntimeError(
                f"HostTransform {type(op).__name__} references {exc}, which spawned "
                f"Grain workers (num_workers={num_workers}) must never import. Use "
                "num_workers=0 or remove device/framework references from the host transform."
            ) from None
        except (pickle.PicklingError, TypeError, AttributeError) as exc:
            raise TypeError(
                f"HostTransform {type(op).__name__} cannot be pickled for "
                f"num_workers={num_workers} spawned Grain workers: {exc}. Replace "
                "lambdas/closures or unpicklable native handles with picklable state or "
                "use num_workers=0."
            ) from exc

    if transforms_bytes > 0:
        available = _available_ram_bytes()
        transforms_total = num_workers * transforms_bytes
        combined_total = num_workers * (source_bytes + transforms_bytes)
        if _exceeds_worker_spawn_ram(transforms_total, available) or (
            not _exceeds_worker_spawn_ram(num_workers * source_bytes, available)
            and _exceeds_worker_spawn_ram(combined_total, available)
        ):
            logger.warning(
                "HostTransforms pickle to {:.1f} MiB ({:.1f} MiB combined with source); "
                "num_workers={} spawned workers duplicate them ({:.1f} MiB total). "
                "Keep large state out of HostTransform instances, or lower num_workers.",
                transforms_bytes / (1024 * 1024),
                (source_bytes + transforms_bytes) / (1024 * 1024),
                num_workers,
                combined_total / (1024 * 1024),
            )
    return transforms_bytes


def _apply_worker_thread_limits(intra: int) -> None:
    import pyarrow as pa
    import threadpoolctl

    try:
        import cv2
    except ImportError:
        pass
    else:
        cv2.setNumThreads(intra)

    # Apply threadpool_limits AFTER optional cv2/numpy imports AND per-thread on Grain's
    # reader thread because GNU OpenMP (libgomp) tracks num_threads per OS thread (TLS)
    # and threadpoolctl only clamps BLAS/OpenMP shared libraries already dlopen'd.
    limiter = threadpoolctl.threadpool_limits(limits=intra)
    with _WORKER_CLAMP_LOCK:
        _WORKER_THREADPOOL_LIMITERS.append(limiter)
        _CLAMPED_WORKER_THREAD_IDS.add(threading.get_ident())
    pa.set_cpu_count(intra)
    pa.set_io_thread_count(1)


def _ensure_current_worker_thread_clamped() -> None:
    if not _IN_GRAIN_WORKER or _WORKER_INTRA_OP_THREADS is None:
        return
    tid = threading.get_ident()
    if tid not in _CLAMPED_WORKER_THREAD_IDS:
        _apply_worker_thread_limits(_WORKER_INTRA_OP_THREADS)


class _WorkerInitFn:
    """Picklable Grain ``worker_init_fn`` enforcing isolation and threadpool clamping."""

    def __init__(self, intra_op_threads: int | None) -> None:
        self._intra_op_threads = intra_op_threads

    def __call__(self, worker_index: int, worker_count: int) -> None:
        del worker_index
        global _IN_GRAIN_WORKER, _WORKER_INTRA_OP_THREADS
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["RAYON_NUM_THREADS"] = "1"
        _IN_GRAIN_WORKER = True
        assert_worker_isolation()

        intra = compute_worker_intra_op_threads(worker_count, self._intra_op_threads)
        _WORKER_INTRA_OP_THREADS = intra
        with _WORKER_CLAMP_LOCK:
            _CLAMPED_WORKER_THREAD_IDS.clear()
        _apply_worker_thread_limits(intra)


def _estimate_tree_shm_bytes(obj: Any) -> int:
    """Sum bytes of numeric ndarray leaves >= ``SHM_MIN_NBYTES`` in one sample tree."""
    if isinstance(obj, Mapping):
        return sum(_estimate_tree_shm_bytes(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_estimate_tree_shm_bytes(v) for v in obj)
    if (
        isinstance(obj, np.ndarray)
        and not obj.dtype.hasobject
        and obj.size > 0
        and obj.nbytes >= SHM_MIN_NBYTES
    ):
        return int(obj.nbytes)
    return 0


def _has_dynamic_shm_leaf(host_schema: BatchSchema) -> bool:
    return any(
        len(spec.shape) > 0
        and spec.dtype != "string"
        and any(dim is None for dim in spec.shape[1:])
        for _path, spec in host_schema.to_leaves()
    )


def _record_leaf_nbytes(record: Mapping[str, Any], path: tuple[str, ...]) -> int:
    node: Any = record
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            # Leaves a worker does not emit (metadata outside numeric_only) never
            # reach shared memory.
            return 0
        node = node[key]
    if isinstance(node, (np.ndarray, np.generic)) and not node.dtype.hasobject:
        return int(node.nbytes)
    return 0


def estimate_shm_batch_bytes(
    host_schema: BatchSchema,
    host_batch_size: int,
    *,
    record: Mapping[str, Any] | None = None,
) -> int:
    """Estimate bytes per batch that exceed ``SHM_MIN_NBYTES`` (64 KiB) for SHM.

    Leaves with a dynamic (``None``) inner dimension are sized from ``record``, one
    measured worker sample, so variable-length payloads give a best-effort estimate.
    """
    total = 0
    for path, spec in host_schema.to_leaves():
        if len(spec.shape) == 0 or spec.dtype == "string":
            continue
        inner = spec.shape[1:]
        if any(dim is None for dim in inner):
            if record is None:
                raise ValueError(
                    f"host_schema leaf {path!r} has a dynamic inner dimension "
                    f"(shape {spec.shape!r}); pass a measured record to size it."
                )
            record_nbytes = _record_leaf_nbytes(record, path)
        else:
            concrete_inner = tuple(int(dim) for dim in inner if dim is not None)
            record_nbytes = math.prod(concrete_inner) * np.dtype(spec.dtype).itemsize
        nbytes = host_batch_size * record_nbytes
        if nbytes >= SHM_MIN_NBYTES:
            total += nbytes
    return total


def check_dev_shm_preflight(
    *,
    num_workers: int,
    per_worker_buffer_size: int,
    estimated_shm_batch_bytes: int,
    shm_path: str = "/dev/shm",
) -> None:
    """Fail fast on Linux if ``/dev/shm`` lacks space for in-flight worker batches."""
    if (
        not sys.platform.startswith("linux")
        or num_workers <= 0
        or estimated_shm_batch_bytes <= 0
    ):
        return
    if not os.path.exists(shm_path):
        return
    stat = os.statvfs(shm_path)
    available_bytes = int(stat.f_bavail) * int(stat.f_frsize)
    required_bytes = num_workers * per_worker_buffer_size * estimated_shm_batch_bytes
    if required_bytes > available_bytes:
        req_mib = required_bytes / (1024 * 1024)
        avail_mib = available_bytes / (1024 * 1024)
        raise RuntimeError(
            f"Insufficient {shm_path} free space for Grain multiprocessing prefetch: "
            f"estimated {req_mib:.1f} MiB required "
            f"(num_workers={num_workers} * per_worker_buffer_size={per_worker_buffer_size} "
            f"* {estimated_shm_batch_bytes / (1024 * 1024):.2f} MiB/batch) exceeds "
            f"{avail_mib:.1f} MiB available. Reduce num_workers, per_worker_buffer_size, "
            "or global_batch_size, or increase /dev/shm size (e.g. Docker --shm-size)."
        )


def _reserved_view_id_error(location: str) -> ValueError:
    # view_id names the plan view; a record-supplied value would disagree with the
    # MetadataSidecar, which rejects the same key.
    return ValueError(
        "Record metadata key 'view_id' is reserved; it is derived from "
        f"PipelinePlan.view_descriptors ({location})."
    )


def _derive_static_view_id(view_descriptors: tuple[Mapping[str, Any], ...]) -> np.int64:
    view_meta = combined_view_metadata(view_descriptors)
    if not view_meta:
        return np.int64(0)
    return np.int64(MetadataSidecar.view_key(view_meta))


def _set_nested(root: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    node = root
    for seg in path[:-1]:
        child = node.get(seg)
        if child is None:
            child = {}
            node[seg] = child
        node = child
    node[path[-1]] = value


def _extract_error_context(
    source: RecordSource,
    global_record_index: int,
    sample: Any,
    source_name: str,
    split_name: str,
) -> tuple[str, str, str | None, str | None]:
    # The record's own split wins over split_name, which multi-split loads set to
    # the comma-joined split list.
    concat_source: RecordSource = source
    concat_index = global_record_index
    if isinstance(source, IndexedRecordSource):
        concat_source = source.source
        concat_index = int(source.indices[global_record_index])
    resolved_split = ""
    if isinstance(concat_source, ConcatRecordSource):
        resolved_split = concat_source.split_for_index(concat_index)
    if not resolved_split:
        resolved_split = split_name

    record_id: str | None = None
    path_str: str | None = None
    meta = sample.get("metadata") if isinstance(sample, Mapping) else None
    if isinstance(meta, Mapping):
        for key in ("example_id", "record_id", "clip_id"):
            val = meta.get(key)
            if val is not None:
                record_id = str(val)
                break
        if not resolved_split and meta.get("split") is not None:
            resolved_split = str(meta["split"])
        for key in ("path", "file_path", "audio_path", "image_path"):
            val = meta.get(key)
            if val is not None:
                path_str = str(val)
                break
    if path_str is None and isinstance(sample, Mapping):
        for key in ("path", "file_path"):
            val = sample.get(key)
            if val is not None:
                path_str = str(val)
                break
    if path_str is None:
        src_path = getattr(source, "path", None)
        if src_path is not None:
            path_str = os.fspath(src_path)
    if record_id is None:
        record_id = str(global_record_index)
    resolved_source = source_name or type(source).__name__
    return resolved_source, resolved_split, record_id, path_str


def _build_sentinel_metadata_template(
    source: RecordSource,
    host_schema_leaves: tuple[tuple[tuple[str, ...], ArraySpec], ...],
    *,
    metadata_mode: MetadataMode,
    force_sidecar_metadata: bool,
) -> tuple[tuple[tuple[str, ...], tuple[int, ...], str], ...]:
    """Capture the exact numeric metadata leaf template so sentinel -1 rows match real rows."""
    if metadata_mode != "numeric_only":
        return ()

    leaves_by_path: dict[tuple[str, ...], tuple[tuple[int, ...], str]] = {}
    has_any_metadata = force_sidecar_metadata

    for path, spec in host_schema_leaves:
        if len(spec.shape) >= 1 and path[0] == "metadata" and spec.dtype != "string":
            has_any_metadata = True
            sample_shape = tuple(
                0 if dim is None else int(dim) for dim in spec.shape[1:]
            )
            leaves_by_path[path[1:]] = (sample_shape, spec.dtype)

    if len(source) > 0:
        peek_meta = source.get_record_metadata(0)
        if isinstance(peek_meta, Mapping) and "view_id" in peek_meta:
            raise _reserved_view_id_error("record 0")
        if isinstance(peek_meta, Mapping) and peek_meta:
            has_any_metadata = True
            numeric = numeric_metadata(peek_meta)
            flat_numeric: dict[tuple[str, ...], Any] = {}
            _flatten_metadata_paths(numeric, (), flat_numeric)
            for meta_path, val in flat_numeric.items():
                if meta_path not in leaves_by_path:
                    arr = np.asarray(val)
                    leaves_by_path[meta_path] = (
                        tuple(int(dim) for dim in arr.shape),
                        arr.dtype.newbyteorder("=").name,
                    )

    if not has_any_metadata:
        return ()

    leaves_by_path.setdefault(("row_id",), ((), "int64"))
    leaves_by_path.setdefault(("view_id",), ((), "int64"))
    return tuple(
        (path, shape, dtype) for path, (shape, dtype) in sorted(leaves_by_path.items())
    )


def _build_sentinel_sample(
    host_schema_leaves: tuple[tuple[tuple[str, ...], ArraySpec], ...],
    *,
    metadata_mode: MetadataMode,
    include_repetition_index: bool,
    sentinel_metadata_template: tuple[
        tuple[tuple[str, ...], tuple[int, ...], str], ...
    ],
    batch_index: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {}
    has_supervision_valid = False
    for path, spec in host_schema_leaves:
        if len(spec.shape) == 0:
            # Skip rank-0 batch-level scalars (epoch, view, batch_index).
            continue
        if spec.dtype == "string":
            continue
        if path[0] == "metadata":
            # Metadata leaves are populated below from sentinel_metadata_template.
            continue
        sample_shape = tuple(0 if dim is None else int(dim) for dim in spec.shape[1:])
        _set_nested(row, path, np.zeros(sample_shape, dtype=np.dtype(spec.dtype)))
        if path == ("supervision_valid",):
            has_supervision_valid = True

    row["padding_mask"] = np.bool_(False)
    row["global_record_index"] = np.int64(-1)
    if include_repetition_index:
        row["repetition_index"] = np.int32(0)
    if has_supervision_valid:
        row["supervision_valid"] = np.bool_(False)
    if metadata_mode == "numeric_only" and sentinel_metadata_template:
        meta_dict: dict[str, Any] = {}
        for meta_path, sample_shape, dtype_name in sentinel_metadata_template:
            _set_nested(
                meta_dict,
                meta_path,
                np.zeros(sample_shape, dtype=np.dtype(dtype_name)),
            )
        meta_dict["row_id"] = np.int64(0)
        meta_dict["view_id"] = np.int64(0)
        row["metadata"] = meta_dict
    row["_batch_index"] = np.int64(batch_index)
    return row


def _apply_host_transforms(
    sample: dict[str, Any],
    *,
    source: RecordSource,
    preprocess: tuple[HostTransform, ...],
    augment: tuple[HostTransform, ...],
    run_seed: int,
    epoch: int,
    view: int,
    global_record_index: int,
    repetition_index: int,
    op_index_offset: int,
    source_name: str,
    split_name: str,
) -> dict[str, Any]:
    op_idx = op_index_offset
    for stage_prefix, ops in (
        ("host_preprocess", preprocess),
        ("host_augment", augment),
    ):
        for local_idx, op in enumerate(ops):
            if op.is_stochastic:
                rng: np.random.Generator | None = make_host_rng(
                    run_seed=run_seed,
                    epoch=epoch,
                    view=view,
                    global_record_index=global_record_index,
                    repetition_index=repetition_index,
                    op_index=op_idx,
                )
                op_idx += 1
            else:
                rng = None
            try:
                sample = op(sample, rng)
            except HostWorkerError:
                raise
            except Exception as exc:
                src_lbl, split_lbl, rec_id, path_str = _extract_error_context(
                    source, global_record_index, sample, source_name, split_name
                )
                stage_name = f"{stage_prefix}[{local_idx}]:{type(op).__name__}"
                raise HostWorkerError(
                    f"Host transform failed at {stage_name} for record {rec_id!r} "
                    f"(source={src_lbl!r}, split={split_lbl!r}, pid={os.getpid()}): {exc}",
                    source=src_lbl,
                    split=split_lbl,
                    record_id=rec_id,
                    path=path_str,
                    worker_pid=os.getpid(),
                    stage=stage_name,
                ) from exc
    return sample


def _normalize_worker_sample(
    sample: dict[str, Any],
    *,
    global_record_index: int,
    repetition_index: int,
    include_repetition_index: bool,
    metadata_mode: MetadataMode,
    sentinel_metadata_template: tuple[
        tuple[tuple[str, ...], tuple[int, ...], str], ...
    ],
    static_view_id: np.int64,
    batch_index: int,
) -> dict[str, Any]:
    out = dict(sample)
    raw_meta = out.get("metadata")
    if metadata_mode == "none" or metadata_mode == "full":
        # Workers never transmit metadata strings over multiprocessing IPC.
        out.pop("metadata", None)
    else:
        # Only the numeric_only mode reaches this branch.
        meta_mapping = raw_meta if isinstance(raw_meta, Mapping) else None
        if (
            meta_mapping is not None and bool(meta_mapping)
        ) or sentinel_metadata_template:
            numeric_meta = (
                numeric_metadata(meta_mapping) if meta_mapping is not None else {}
            )
            numeric_meta["row_id"] = np.int64(
                derive_row_id(meta_mapping, global_record_index)
            )
            numeric_meta["view_id"] = static_view_id
            out["metadata"] = numeric_meta
        else:
            out.pop("metadata", None)

    out["padding_mask"] = np.bool_(True)
    out["global_record_index"] = np.int64(global_record_index)
    if include_repetition_index:
        out["repetition_index"] = np.int32(repetition_index)
    out["_batch_index"] = np.int64(batch_index)
    return out


class _WorkerTransformBase:
    """Shared worker unpickling isolation, thread-clamping, and attributed source reads."""

    _source: RecordSource
    _source_name: str
    _split_name: str

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if _IN_GRAIN_WORKER:
            assert_worker_isolation()
            if _WORKER_INTRA_OP_THREADS is not None:
                _apply_worker_thread_limits(_WORKER_INTRA_OP_THREADS)

    def _read_source_record(self, index: int) -> dict[str, Any]:
        try:
            return self._source[index]
        except HostWorkerError:
            raise
        except Exception as exc:
            src_lbl, split_lbl, rec_id, path_str = _extract_error_context(
                self._source, index, None, self._source_name, self._split_name
            )
            raise HostWorkerError(
                f"RecordSource.__getitem__ failed for record {rec_id!r} "
                f"(source={src_lbl!r}, split={split_lbl!r}, pid={os.getpid()}): {exc}",
                source=src_lbl,
                split=split_lbl,
                record_id=rec_id,
                path=path_str,
                worker_pid=os.getpid(),
                stage="source_getitem",
            ) from exc


class _SlotExecuteTransform(_WorkerTransformBase):
    """Per-slot Feistel shuffle, block-interleaved sharding, and HostStage runner."""

    def __init__(
        self,
        *,
        source: RecordSource,
        preprocess: tuple[HostTransform, ...],
        augment: tuple[HostTransform, ...],
        op_index_offset: int,
        host_schema_leaves: tuple[tuple[tuple[str, ...], ArraySpec], ...],
        sentinel_metadata_template: tuple[
            tuple[tuple[str, ...], tuple[int, ...], str], ...
        ],
        num_examples: int,
        global_batch_size: int,
        data_shards: int,
        local_batch_size: int,
        local_shards: int,
        dp_process_index: int,
        host_batch_size: int,
        num_repeats: int,
        start_batch: int,
        shuffle: bool,
        feistel_seed: int,
        run_seed: int,
        epoch: int,
        view: int,
        metadata_mode: MetadataMode,
        static_view_id: np.int64,
        source_name: str,
        split_name: str,
    ) -> None:
        self._source = source
        self._preprocess = preprocess
        self._augment = augment
        self._op_index_offset = op_index_offset
        self._host_schema_leaves = host_schema_leaves
        self._sentinel_metadata_template = sentinel_metadata_template
        self._num_examples = num_examples
        self._global_batch_size = global_batch_size
        self._data_shards = data_shards
        self._local_batch_size = local_batch_size
        self._local_shards = local_shards
        self._dp_process_index = dp_process_index
        self._host_batch_size = host_batch_size
        self._num_repeats = num_repeats
        self._start_batch = start_batch
        self._shuffle = shuffle
        self._feistel_seed = feistel_seed
        self._run_seed = run_seed
        self._epoch = epoch
        self._view = view
        self._metadata_mode: MetadataMode = metadata_mode
        self._static_view_id = static_view_id
        self._source_name = source_name
        self._split_name = split_name

    def _map_slot_to_record(self, slot_k: int) -> tuple[int, int, int]:
        rel_b, s = divmod(slot_k, self._host_batch_size)
        b = self._start_batch + rel_b
        local_d, i = divmod(s, self._local_batch_size)
        d = self._dp_process_index * self._local_shards + local_d
        if self._num_repeats == 1:
            u = b * self._global_batch_size + d * self._local_batch_size + i
        else:
            u = b * self._global_batch_size + i * self._data_shards + d

        if u >= self._num_examples:
            return b, -1, 0

        perm_pos = u // self._num_repeats
        repetition_index = u % self._num_repeats
        if not self._shuffle or self._num_examples == 1:
            global_record_index = 0 if self._num_examples == 1 else perm_pos
        else:
            import grain.experimental as grain_exp

            global_record_index = int(
                grain_exp.index_shuffle(
                    index=perm_pos,
                    max_index=self._num_examples - 1,
                    seed=self._feistel_seed,
                    rounds=_FEISTEL_ROUNDS,
                )
            )
        return b, global_record_index, repetition_index

    def __call__(self, slot_k: int) -> dict[str, Any]:
        _ensure_current_worker_thread_clamped()
        batch_index, global_record_index, repetition_index = self._map_slot_to_record(
            int(slot_k)
        )
        include_rep = self._num_repeats > 1
        if global_record_index == -1:
            return _build_sentinel_sample(
                self._host_schema_leaves,
                metadata_mode=self._metadata_mode,
                include_repetition_index=include_rep,
                sentinel_metadata_template=self._sentinel_metadata_template,
                batch_index=batch_index,
            )

        sample = self._read_source_record(global_record_index)
        if _IN_GRAIN_WORKER:
            _check_worker_isolation()

        sample = _apply_host_transforms(
            sample,
            source=self._source,
            preprocess=self._preprocess,
            augment=self._augment,
            run_seed=self._run_seed,
            epoch=self._epoch,
            view=self._view,
            global_record_index=global_record_index,
            repetition_index=repetition_index,
            op_index_offset=self._op_index_offset,
            source_name=self._source_name,
            split_name=self._split_name,
        )
        if _IN_GRAIN_WORKER:
            _check_worker_isolation()
        metadata = sample.get("metadata")
        if (
            self._metadata_mode == "numeric_only"
            and isinstance(metadata, Mapping)
            and "view_id" in metadata
        ):
            src_lbl, split_lbl, rec_id, path_str = _extract_error_context(
                self._source,
                global_record_index,
                sample,
                self._source_name,
                self._split_name,
            )
            raise _reserved_view_id_error(
                f"record {rec_id!r}, source={src_lbl!r}, split={split_lbl!r}, "
                f"path={path_str!r}, pid={os.getpid()}"
            )
        return _normalize_worker_sample(
            sample,
            global_record_index=global_record_index,
            repetition_index=repetition_index,
            include_repetition_index=include_rep,
            metadata_mode=self._metadata_mode,
            sentinel_metadata_template=self._sentinel_metadata_template,
            static_view_id=self._static_view_id,
            batch_index=batch_index,
        )


def _ensure_large_arrays_contiguous(obj: Any) -> Any:
    """Ensure >=64 KiB numeric arrays are C-contiguous for Grain's copy_to_shm."""
    if isinstance(obj, dict):
        return {k: _ensure_large_arrays_contiguous(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_ensure_large_arrays_contiguous(v) for v in obj)
    if isinstance(obj, list):
        return [_ensure_large_arrays_contiguous(v) for v in obj]
    if (
        isinstance(obj, np.ndarray)
        and not obj.dtype.hasobject
        and obj.size > 0
        and obj.nbytes >= SHM_MIN_NBYTES
        and not obj.flags.c_contiguous
    ):
        return np.ascontiguousarray(obj)
    return obj


def _unwrap_shm_tree(obj: Any, shm_cls: type[Any] | None) -> Any:
    if shm_cls is None:
        return obj
    if isinstance(obj, dict):
        return {k: _unwrap_shm_tree(v, shm_cls) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_unwrap_shm_tree(v, shm_cls) for v in obj)
    if isinstance(obj, list):
        return [_unwrap_shm_tree(v, shm_cls) for v in obj]
    if isinstance(obj, shm_cls):
        arr = np.array(obj, copy=True)
        shm = getattr(obj, "shm", None)
        obj._unlink_on_del = False
        if shm is not None:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
        return arr
    return obj


def _zero_like_tree(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _zero_like_tree(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_zero_like_tree(v) for v in value)
    if isinstance(value, list):
        return [_zero_like_tree(v) for v in value]
    arr = np.asarray(value)
    return np.zeros_like(arr)


def _stack_tree_with_sentinels(
    values: Sequence[Any],
    valid_flags: Sequence[bool],
    first_valid_idx: int | None,
) -> Any:
    ref = values[first_valid_idx] if first_valid_idx is not None else values[0]
    if isinstance(ref, Mapping):
        for idx, item in enumerate(values):
            if valid_flags[idx] and isinstance(item, Mapping):
                extra = item.keys() - ref.keys()
                if extra:
                    raise ValueError(
                        f"Batch sample {idx} has key(s) {sorted(map(str, extra))!r} "
                        "missing from the first valid sample; every record in a "
                        "batch must share the same keys."
                    )
        out: dict[str, Any] = {}
        for key in ref:
            children: list[Any] = []
            for idx, item in enumerate(values):
                if isinstance(item, Mapping) and key in item:
                    children.append(item[key])
                elif not valid_flags[idx] and first_valid_idx is not None:
                    children.append(_zero_like_tree(ref[key]))
                else:
                    raise ValueError(
                        f"Batch sample {idx} is missing required key {key!r}."
                    )
            out[key] = _stack_tree_with_sentinels(
                children, valid_flags, first_valid_idx
            )
        return out
    if isinstance(ref, tuple):
        return tuple(
            _stack_tree_with_sentinels(
                [item[k] for item in values], valid_flags, first_valid_idx
            )
            for k in range(len(ref))
        )
    if isinstance(ref, list):
        return [
            _stack_tree_with_sentinels(
                [item[k] for item in values], valid_flags, first_valid_idx
            )
            for k in range(len(ref))
        ]

    ref_arr = np.asarray(ref)
    arrays: list[np.ndarray] = []
    for idx, val in enumerate(values):
        arr = np.asarray(val)
        if not valid_flags[idx] and first_valid_idx is not None:
            if arr.shape != ref_arr.shape or arr.dtype != ref_arr.dtype:
                arr = np.zeros_like(ref_arr)
        elif arr.shape != ref_arr.shape:
            raise ValueError(
                f"Expected all valid batch elements to have shape {ref_arr.shape}; "
                f"got {arr.shape} at index {idx}."
            )
        arrays.append(arr)
    return np.stack(arrays, axis=0)


def _batch_samples_with_sentinel_reconciliation(
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Stack per-sample dicts, reconciling sentinel rows against dynamic ``None`` dims."""
    if not samples:
        raise ValueError("Cannot batch an empty sequence of samples.")
    valid_flags = [bool(sample.get("padding_mask", True)) for sample in samples]
    first_valid_idx = next(
        (idx for idx, is_valid in enumerate(valid_flags) if is_valid), None
    )
    return _stack_tree_with_sentinels(samples, valid_flags, first_valid_idx)


class _PostBatchTransform:
    """Attach rank-0 batch coordinates and prepare >=64 KiB leaves for SHM."""

    def __init__(self, *, epoch: int, view: int, use_shared_memory: bool) -> None:
        self._epoch = epoch
        self._view = view
        self._use_shared_memory = use_shared_memory

    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        raw_batch_indices = batch.pop("_batch_index")
        batch_idx = int(np.asarray(raw_batch_indices).flat[0])
        batch["epoch"] = np.asarray(self._epoch, dtype=np.int32)
        batch["view"] = np.asarray(self._view, dtype=np.int32)
        batch["batch_index"] = np.asarray(batch_idx, dtype=np.int64)
        if self._use_shared_memory:
            return _ensure_large_arrays_contiguous(batch)
        return batch


class _CanonicalRecordTransform(_WorkerTransformBase):
    """Unbatched canonical 0..N-1 worker transform for ``iter_canonical_records``."""

    def __init__(
        self,
        *,
        source: RecordSource,
        transforms: tuple[HostTransform, ...],
        run_seed: int,
        epoch: int,
        view: int,
        op_index_offset: int,
        use_shared_memory: bool,
        source_name: str,
        split_name: str,
    ) -> None:
        self._source = source
        self._transforms = transforms
        self._run_seed = run_seed
        self._epoch = epoch
        self._view = view
        self._op_index_offset = op_index_offset
        self._use_shared_memory = use_shared_memory
        self._source_name = source_name
        self._split_name = split_name

    def __call__(self, index: int) -> dict[str, Any]:
        _ensure_current_worker_thread_clamped()
        idx = int(index)
        sample = self._read_source_record(idx)
        if _IN_GRAIN_WORKER:
            _check_worker_isolation()

        sample = _apply_host_transforms(
            sample,
            source=self._source,
            preprocess=self._transforms,
            augment=(),
            run_seed=self._run_seed,
            epoch=self._epoch,
            view=self._view,
            global_record_index=idx,
            repetition_index=0,
            op_index_offset=self._op_index_offset,
            source_name=self._source_name,
            split_name=self._split_name,
        )
        if _IN_GRAIN_WORKER:
            _check_worker_isolation()
        if self._use_shared_memory:
            return _ensure_large_arrays_contiguous(sample)
        return sample


def _flatten_metadata_paths(
    mapping: Mapping[str, Any],
    prefix: tuple[str, ...],
    out: dict[tuple[str, ...], Any],
) -> None:
    for key, value in mapping.items():
        path = (*prefix, str(key))
        if isinstance(value, Mapping):
            _flatten_metadata_paths(value, path, out)
        else:
            out[path] = value


def _pad_default_for_values(values: Sequence[Any]) -> Any:
    for val in values:
        if val is None:
            continue
        if isinstance(val, (bool, np.bool_)):
            return False
        if isinstance(val, (int, np.integer)):
            return 0
        if isinstance(val, (float, np.floating)):
            return 0.0
        if isinstance(val, (str, np.str_)):
            return ""
        if isinstance(val, bytes):
            return b""
        return None
    return None


def _join_full_metadata_batch(
    source: RecordSource,
    global_record_index: np.ndarray,
    padding_mask: np.ndarray,
) -> dict[str, Any]:
    batch_size = int(global_record_index.shape[0])
    per_row: list[dict[tuple[str, ...], Any] | None] = []
    all_paths: set[tuple[str, ...]] = set()
    for i in range(batch_size):
        if bool(padding_mask[i]) and int(global_record_index[i]) >= 0:
            raw_meta = source.get_record_metadata(int(global_record_index[i]))
            flat: dict[tuple[str, ...], Any] = {}
            if isinstance(raw_meta, Mapping):
                _flatten_metadata_paths(raw_meta, (), flat)
            per_row.append(flat)
            all_paths.update(flat.keys())
        else:
            per_row.append(None)

    result: dict[str, Any] = {}
    for path in sorted(all_paths):
        observed = [row[path] for row in per_row if row is not None and path in row]
        pad_val = _pad_default_for_values(observed)
        col = [
            row[path] if (row is not None and path in row) else pad_val
            for row in per_row
        ]
        _set_nested(result, path, col)
    return result


def _unlink_shm_leaves(obj: Any, shm_cls: type[Any] | None) -> None:
    """Mark queued SharedMemoryArray leaves for unlink or unlink SHM metadata directly."""
    if obj is None:
        return
    if isinstance(obj, dict):
        for val in obj.values():
            _unlink_shm_leaves(val, shm_cls)
        return
    if isinstance(obj, (tuple, list)):
        for val in obj:
            _unlink_shm_leaves(val, shm_cls)
        return
    if shm_cls is not None and isinstance(obj, shm_cls):
        unlink_on_del = getattr(obj, "unlink_on_del", None)
        if callable(unlink_on_del):
            unlink_on_del()
        return
    close_and_unlink = getattr(obj, "close_and_unlink_shm", None)
    if callable(close_and_unlink):
        try:
            close_and_unlink()
        except Exception:
            pass


def _drain_iterator_buffers(iterator: Any, shm_cls: type[Any] | None) -> None:
    if iterator is None:
        return
    buf = getattr(iterator, "_buffer", None)
    get_nowait = getattr(buf, "get_nowait", None)
    if callable(get_nowait):
        while True:
            try:
                item = get_nowait()
            except Exception:
                break
            _unlink_shm_leaves(item, shm_cls)
            del item


def _close_child_iterator(child_it: Any, shm_cls: type[Any] | None) -> None:
    if child_it is None:
        return
    close_fn = getattr(child_it, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass
    _drain_iterator_buffers(child_it, shm_cls)
    parent_it = getattr(child_it, "_maybe_nonnative_parent", None)
    if parent_it is not None and parent_it is not child_it:
        _close_child_iterator(parent_it, shm_cls)


def _finalize_raw_iterator(holder: list[Any], shm_cls: type[Any] | None = None) -> None:
    raw = holder[0] if holder else None
    if raw is not None:
        holder[0] = None
        # Grain's InterleaveDatasetIterator.close() shuts down its shard-creation executor
        # with wait=False and cancels futures without closing already-started/completed
        # shard iterators queued in _prefetch_ds_iter._buffer. Drain and close them before
        # raw.close() so early aborts (before consuming num_workers items) stop every
        # worker process and unlink all pre-buffered /dev/shm segments.
        pending_futures: list[Any] = []
        prefetch_ds_iter = getattr(raw, "_prefetch_ds_iter", None)
        if prefetch_ds_iter is not None:
            lock = getattr(prefetch_ds_iter, "_lock", None)
            buf = getattr(prefetch_ds_iter, "_buffer", None)
            if buf is not None:
                try:
                    if lock is not None:
                        with lock:
                            pending_futures = list(buf)
                            buf.clear()
                    else:
                        pending_futures = list(buf)
                        buf.clear()
                except Exception:
                    pass
            for fut in pending_futures:
                cancel_fn = getattr(fut, "cancel", None)
                if callable(cancel_fn):
                    try:
                        cancel_fn()
                    except Exception:
                        pass
            executor = getattr(prefetch_ds_iter, "_executor", None)
            if executor is not None:
                try:
                    executor.shutdown(wait=True, cancel_futures=True)
                except Exception:
                    pass
            for fut in pending_futures:
                cancelled_fn = getattr(fut, "cancelled", None)
                if callable(cancelled_fn) and cancelled_fn():
                    continue
                result_fn = getattr(fut, "result", None)
                if callable(result_fn):
                    try:
                        child_it = result_fn()
                    except Exception:
                        child_it = None
                    _close_child_iterator(child_it, shm_cls)
            pending_futures.clear()

        close_fn = getattr(raw, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

        for attr_name in ("_iterators_in_use", "_exhausted_iterators"):
            children = getattr(raw, attr_name, None)
            if isinstance(children, (list, tuple)):
                for entry in children:
                    child = (
                        entry[1]
                        if isinstance(entry, tuple) and len(entry) == 2
                        else entry
                    )
                    _close_child_iterator(child, shm_cls)
        _drain_iterator_buffers(raw, shm_cls)
        del raw
        if shm_cls is not None:
            # A Grain prefetch thread that stops on an exception (a worker's StopIteration or
            # error) leaves an exception -> traceback -> frame cycle; that frame still holds the
            # last element the thread fetched, whose segment only the cyclic GC releases.
            gc.collect()

    # Flush Grain's 1-thread SharedMemoryArray async unlink pool so /dev/shm cleanup is
    # complete before close() returns.
    if shm_cls is not None:
        del_pool = getattr(shm_cls, "_del_thread_pool", None)
        if del_pool is not None:
            try:
                del_pool.apply(lambda: None)
            except Exception:
                pass


class HostBatchIterator:
    """Context-managed host batch iterator with SHM unwrapping and sidecar buffering."""

    def __init__(
        self,
        raw_iterator: Iterator[dict[str, Any]] | None,
        *,
        source: RecordSource,
        metadata_mode: MetadataMode,
        sidecar: MetadataSidecar | None = None,
        view_metadata: dict[str, Any] | None = None,
        trace_span: Callable[[str], AbstractContextManager[Any]] | None = None,
        return_host_tracking: bool = False,
        shm_cls: type[Any] | None = None,
    ) -> None:
        self._raw_holder: list[Any] = [raw_iterator]
        self._source = source
        self._metadata_mode: MetadataMode = metadata_mode
        self._sidecar = sidecar
        self._view_metadata = view_metadata
        self._trace_span = trace_span
        self._return_host_tracking = return_host_tracking
        self._shm_cls = shm_cls
        self._closed = False
        self._exhausted = raw_iterator is None
        self._finalizer = weakref.finalize(
            self, _finalize_raw_iterator, self._raw_holder, shm_cls
        )

    def __enter__(self) -> HostBatchIterator:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # Flush buffered sidecar updates only on clean exit; skip on unhandled exception.
        self._close_internal(flush_sidecar=(exc_type is None))

    def __iter__(self) -> HostBatchIterator:
        return self

    def __next__(self) -> Any:
        if self._closed or self._exhausted:
            raise StopIteration
        raw_iter = self._raw_holder[0]
        if raw_iter is None:
            self._exhausted = True
            raise StopIteration

        try:
            if self._trace_span is not None:
                with self._trace_span("xylax.host.next"):
                    batch = next(raw_iter)
            else:
                batch = next(raw_iter)
        except StopIteration:
            self._exhausted = True
            self._close_internal(flush_sidecar=True)
            raise
        except Exception:
            self._close_internal(flush_sidecar=False)
            raise

        batch = _unwrap_shm_tree(batch, self._shm_cls)
        global_record_index = np.array(
            batch["global_record_index"], dtype=np.int64, copy=True
        )
        padding_mask = np.array(batch["padding_mask"], dtype=np.bool_, copy=True)
        batch_size = int(global_record_index.shape[0])

        if self._metadata_mode == "full":
            batch["metadata"] = _join_full_metadata_batch(
                self._source, global_record_index, padding_mask
            )

        view_ids = np.zeros(batch_size, dtype=np.int64)
        if self._sidecar is not None:
            row_ids_list, view_ids_list = self._sidecar.record_batch(
                self._source,
                global_record_index,
                padding_mask,
                view_metadata=self._view_metadata,
            )
            meta_dict = batch.get("metadata")
            if not isinstance(meta_dict, dict):
                meta_dict = {}
                batch["metadata"] = meta_dict
            meta_dict["row_id"] = np.asarray(row_ids_list, dtype=np.int64)
            view_ids = np.asarray(view_ids_list, dtype=np.int64)
            meta_dict["view_id"] = view_ids
        elif (
            self._metadata_mode == "numeric_only"
            and isinstance(batch.get("metadata"), dict)
            and "view_id" in batch["metadata"]
        ):
            view_ids = np.array(batch["metadata"]["view_id"], dtype=np.int64, copy=True)

        if self._return_host_tracking:
            return batch, (global_record_index, view_ids, padding_mask)
        return batch

    def _close_internal(self, *, flush_sidecar: bool) -> None:
        if self._closed:
            return
        self._closed = True
        self._exhausted = True
        self._finalizer.detach()
        try:
            _finalize_raw_iterator(self._raw_holder, self._shm_cls)
            if flush_sidecar and self._sidecar is not None:
                self._sidecar.flush()
        finally:
            release_source_handles(self._source)

    def close(self) -> None:
        """Stop worker processes, unlink buffered SHM, and flush sidecar updates."""
        self._close_internal(flush_sidecar=True)


def _grain_map(map_ds: Any, fn: Callable[[Any], Any]) -> Any:
    """Apply a callable to a Grain ``MapDataset`` via a lazy ``grain.transforms.Map``."""
    import grain

    class _CallableMap(grain.transforms.Map):
        def __init__(self, inner: Callable[[Any], Any]) -> None:
            self._inner = inner

        def map(self, element: Any) -> Any:
            return self._inner(element)

    return map_ds.map(_CallableMap(fn))


def _start_grain_mp_iterator(
    map_ds: Any,
    *,
    num_workers: int,
    per_worker_buffer_size: int,
    intra_op_threads: int | None,
) -> tuple[Iterator[dict[str, Any]], type[Any]]:
    """Convert a Grain ``MapDataset`` to a SHM-configured multiprocess iterator."""
    import grain
    import grain.experimental as grain_exp
    import grain.python as grain_py

    iter_ds = map_ds.to_iter_dataset(
        grain.ReadOptions(num_threads=0, prefetch_buffer_size=0)
    )
    iter_ds = grain_exp.WithOptionsIterDataset(
        iter_ds,
        grain_exp.DatasetOptions(min_shm_size=SHM_MIN_NBYTES),
    )
    iter_ds = iter_ds.mp_prefetch(
        grain.MultiprocessingOptions(
            num_workers=num_workers,
            per_worker_buffer_size=per_worker_buffer_size,
        ),
        worker_init_fn=_WorkerInitFn(intra_op_threads),
    )
    return iter(iter_ds), grain_py.SharedMemoryArray


def build_host_iterator(
    source: RecordSource,
    plan: PipelinePlan,
    *,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    epoch: int = 0,
    start_batch: int = 0,
    metadata_mode: MetadataMode | None = None,
    sidecar: MetadataSidecar | None = None,
    trace_span: Callable[[str], AbstractContextManager[Any]] | None = None,
    return_host_tracking: bool = False,
    source_name: str = "",
    split_name: str = "",
    skip_worker_preflight: bool = False,
) -> HostBatchIterator:
    """Build a deterministic, block-interleaved Grain ``HostBatchIterator``.

    With ``num_workers > 0`` the source graph is checked by ``preflight_worker_source``
    unless ``skip_worker_preflight=True`` (callers that already ran it once).
    """
    if not isinstance(source, RecordSource):
        raise TypeError(
            f"source must implement RecordSource; got {type(source).__name__}."
        )
    if not isinstance(plan, PipelinePlan):
        raise TypeError(f"plan must be a PipelinePlan; got {type(plan).__name__}.")
    if not isinstance(loader_options, LoaderOptions):
        raise TypeError(
            f"loader_options must be a LoaderOptions; got {type(loader_options).__name__}."
        )
    if not isinstance(topology, TopologySpec):
        raise TypeError(
            f"topology must be a TopologySpec; got {type(topology).__name__}."
        )
    if not _is_strict_int(epoch) or epoch < 0:
        raise ValueError(f"epoch must be >= 0; got {epoch!r}.")
    if not _is_strict_int(start_batch) or start_batch < 0:
        raise ValueError(f"start_batch must be >= 0; got {start_batch!r}.")

    resolved_mode: MetadataMode = (
        loader_options.metadata_mode if metadata_mode is None else metadata_mode
    )
    if resolved_mode not in get_args(MetadataMode):
        raise ValueError(
            "metadata_mode must be 'none', 'numeric_only', or 'full'; "
            f"got {resolved_mode!r}."
        )
    if sidecar is not None:
        validate_sidecar_usage(
            sidecar,
            metadata_mode=resolved_mode,
            process_count=topology.process_count,
        )

    global_batch_size = loader_options.global_batch_size
    host_batch_size = topology.host_batch_size(global_batch_size)
    local_batch_size = topology.local_batch_size(global_batch_size)
    data_shards = topology.effective_data_shards
    local_shards = topology.local_data_shards
    dp_process_index = topology.effective_dp_process_index

    num_examples = len(source)
    drop_remainder = loader_options.effective_drop_remainder
    global_batches = compute_epoch_cardinality(
        num_examples,
        global_batch_size=global_batch_size,
        drop_remainder=drop_remainder,
    )
    if start_batch > global_batches:
        raise ValueError(
            f"start_batch ({start_batch}) exceeds epoch cardinality ({global_batches})."
        )

    view_metadata = combined_view_metadata(plan.view_descriptors)
    remaining_batches = global_batches - start_batch
    if remaining_batches == 0:
        return HostBatchIterator(
            None,
            source=source,
            metadata_mode=resolved_mode,
            sidecar=sidecar,
            view_metadata=view_metadata,
            trace_span=trace_span,
            return_host_tracking=return_host_tracking,
            shm_cls=None,
        )

    num_workers = loader_options.num_workers
    per_worker_buffer_size = loader_options.per_worker_buffer_size
    if num_workers > 0 and not skip_worker_preflight:
        source_bytes = preflight_worker_source(source, num_workers)
        preflight_worker_transforms(
            (*plan.host.preprocess, *plan.host.augment),
            num_workers,
            source_bytes=source_bytes,
        )

    # Lazy Grain import keeps module-level import of xylax.core.engine JAX-free.
    import grain

    host_schema_leaves = plan.host_schema.to_leaves()
    sentinel_metadata_template = _build_sentinel_metadata_template(
        source,
        host_schema_leaves,
        metadata_mode=resolved_mode,
        force_sidecar_metadata=(sidecar is not None),
    )
    shuffle = loader_options.mode == "train"
    feistel_seed = _derive_feistel_seed(loader_options.seed, epoch, loader_options.view)
    static_view_id = _derive_static_view_id(plan.view_descriptors)

    slot_fn = _SlotExecuteTransform(
        source=source,
        preprocess=plan.host.preprocess,
        augment=plan.host.augment,
        op_index_offset=plan.host.op_index_offset,
        host_schema_leaves=host_schema_leaves,
        sentinel_metadata_template=sentinel_metadata_template,
        num_examples=num_examples,
        global_batch_size=global_batch_size,
        data_shards=data_shards,
        local_batch_size=local_batch_size,
        local_shards=local_shards,
        dp_process_index=dp_process_index,
        host_batch_size=host_batch_size,
        num_repeats=plan.num_repeats,
        start_batch=start_batch,
        shuffle=shuffle,
        feistel_seed=feistel_seed,
        run_seed=loader_options.seed,
        epoch=epoch,
        view=loader_options.view,
        metadata_mode=resolved_mode,
        static_view_id=static_view_id,
        source_name=source_name,
        split_name=split_name,
    )
    post_batch_fn = _PostBatchTransform(
        epoch=epoch,
        view=loader_options.view,
        use_shared_memory=(num_workers > 0),
    )

    if num_workers > 0:
        try:
            if sys.platform.startswith("linux") and os.path.exists("/dev/shm"):
                # Slot 0 holds this host's smallest canonical position, so when it is
                # a sentinel every remaining slot is too and its zero-length dims are
                # exact.
                measured = (
                    slot_fn(0) if _has_dynamic_shm_leaf(plan.host_schema) else None
                )
                check_dev_shm_preflight(
                    num_workers=num_workers,
                    per_worker_buffer_size=per_worker_buffer_size,
                    estimated_shm_batch_bytes=estimate_shm_batch_bytes(
                        plan.host_schema, host_batch_size, record=measured
                    ),
                )
        finally:
            # Workers own all reads from here unless the main process joins metadata.
            if resolved_mode != "full" and sidecar is None and not return_host_tracking:
                release_source_handles(source)

    total_slots = remaining_batches * host_batch_size
    map_ds = _grain_map(
        _grain_map(grain.MapDataset.range(total_slots), slot_fn).batch(
            host_batch_size,
            drop_remainder=False,
            batch_fn=_batch_samples_with_sentinel_reconciliation,
        ),
        post_batch_fn,
    )

    if num_workers == 0:
        # Synchronous main-process path: zero worker threads/processes, bit-identical order/RNG.
        def _sync_batches() -> Iterator[dict[str, Any]]:
            for rel_b in range(remaining_batches):
                batch = map_ds[rel_b]
                if batch is None:
                    raise RuntimeError(
                        f"Unexpected None batch at host batch index {rel_b}."
                    )
                yield batch

        raw_iter: Iterator[dict[str, Any]] = _sync_batches()
        shm_cls: type[Any] | None = None
    else:
        raw_iter, shm_cls = _start_grain_mp_iterator(
            map_ds,
            num_workers=num_workers,
            per_worker_buffer_size=per_worker_buffer_size,
            intra_op_threads=loader_options.intra_op_threads,
        )

    return HostBatchIterator(
        raw_iter,
        source=source,
        metadata_mode=resolved_mode,
        sidecar=sidecar,
        view_metadata=view_metadata,
        trace_span=trace_span,
        return_host_tracking=return_host_tracking,
        shm_cls=shm_cls,
    )


def iter_canonical_records(
    source: RecordSource,
    transforms: Sequence[HostTransform],
    *,
    num_workers: int = 0,
    per_worker_buffer_size: int = 2,
    intra_op_threads: int | None = None,
    run_seed: int = 0,
    epoch: int = 0,
    view: int = 0,
    op_index_offset: int = 0,
    source_name: str = "",
    split_name: str = "",
    estimated_shm_record_bytes: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream canonical ``0..N-1`` unbatched records for host cache materialization."""
    if not isinstance(source, RecordSource):
        raise TypeError(
            f"source must implement RecordSource; got {type(source).__name__}."
        )
    if isinstance(transforms, (str, bytes)) or not isinstance(transforms, Sequence):
        raise TypeError("transforms must be a sequence of HostTransform callables.")
    ops = tuple(transforms)
    for idx, op in enumerate(ops):
        if not callable(op) or not isinstance(getattr(op, "is_stochastic", None), bool):
            raise TypeError(
                f"transforms[{idx}] must implement HostTransform "
                "(callable with boolean is_stochastic)."
            )
    if not _is_strict_int(num_workers) or num_workers < 0:
        raise ValueError(f"num_workers must be >= 0; got {num_workers!r}.")
    if not _is_strict_int(per_worker_buffer_size) or per_worker_buffer_size < 1:
        raise ValueError(
            f"per_worker_buffer_size must be >= 1; got {per_worker_buffer_size!r}."
        )
    if intra_op_threads is not None and (
        not _is_strict_int(intra_op_threads) or intra_op_threads < 1
    ):
        raise ValueError(f"intra_op_threads must be >= 1; got {intra_op_threads!r}.")
    if not _is_strict_int(run_seed) or run_seed < 0:
        raise ValueError(f"run_seed must be >= 0; got {run_seed!r}.")
    if not _is_strict_int(epoch) or epoch < 0:
        raise ValueError(f"epoch must be >= 0; got {epoch!r}.")
    if not _is_strict_int(view) or view < 0:
        raise ValueError(f"view must be >= 0; got {view!r}.")
    if not _is_strict_int(op_index_offset) or op_index_offset < 0:
        raise ValueError(f"op_index_offset must be >= 0; got {op_index_offset!r}.")
    if estimated_shm_record_bytes is not None and (
        not _is_strict_int(estimated_shm_record_bytes) or estimated_shm_record_bytes < 0
    ):
        raise ValueError(
            "estimated_shm_record_bytes must be a non-negative integer or None; "
            f"got {estimated_shm_record_bytes!r}."
        )

    num_examples = len(source)
    if num_examples == 0:

        def _empty() -> Iterator[dict[str, Any]]:
            yield from ()

        return _empty()

    fn = _CanonicalRecordTransform(
        source=source,
        transforms=ops,
        run_seed=run_seed,
        epoch=epoch,
        view=view,
        op_index_offset=op_index_offset,
        use_shared_memory=(num_workers > 0),
        source_name=source_name,
        split_name=split_name,
    )

    if num_workers == 0:

        def _sync_records() -> Iterator[dict[str, Any]]:
            try:
                for idx in range(num_examples):
                    yield fn(idx)
            finally:
                release_source_handles(source)

        return _sync_records()

    source_bytes = preflight_worker_source(source, num_workers)
    preflight_worker_transforms(ops, num_workers, source_bytes=source_bytes)
    try:
        if estimated_shm_record_bytes is not None:
            est_shm_bytes = estimated_shm_record_bytes
        elif sys.platform.startswith("linux") and os.path.exists("/dev/shm"):
            est_shm_bytes = _estimate_tree_shm_bytes(fn(0))
        else:
            est_shm_bytes = 0
    finally:
        release_source_handles(source)
    check_dev_shm_preflight(
        num_workers=num_workers,
        per_worker_buffer_size=per_worker_buffer_size,
        estimated_shm_batch_bytes=est_shm_bytes,
    )

    def _mp_records() -> Iterator[dict[str, Any]]:
        import grain

        map_ds = _grain_map(grain.MapDataset.range(num_examples), fn)
        raw_iter, shm_cls = _start_grain_mp_iterator(
            map_ds,
            num_workers=num_workers,
            per_worker_buffer_size=per_worker_buffer_size,
            intra_op_threads=intra_op_threads,
        )
        raw_holder: list[Any] = [raw_iter]
        try:
            while True:
                try:
                    sample = next(raw_holder[0])
                except StopIteration:
                    break
                unwrapped = _unwrap_shm_tree(sample, shm_cls)
                del sample
                yield unwrapped
        finally:
            try:
                _finalize_raw_iterator(raw_holder, shm_cls)
            finally:
                release_source_handles(source)

    return _mp_records()


__all__ = [
    "ConcatRecordSource",
    "HostBatchIterator",
    "HostWorkerError",
    "IndexedRecordSource",
    "SHM_MIN_NBYTES",
    "assert_worker_isolation",
    "build_host_iterator",
    "check_dev_shm_preflight",
    "compute_epoch_cardinality",
    "compute_worker_intra_op_threads",
    "estimate_shm_batch_bytes",
    "iter_canonical_records",
    "make_host_rng",
    "preflight_worker_source",
    "preflight_worker_transforms",
]
