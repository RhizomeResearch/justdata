"""Async double-buffered per-leaf JAX H2D prefetcher and device/ready iterators."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import queue
import threading
from typing import Any
import weakref

import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec, Sharding
import numpy as np

from justdata.core.protocols import ArraySpec, BatchSchema, DeviceTransform
from justdata.core.specs import TopologySpec
from justdata.jax.topology import (
    make_single_device_sharding,
    validate_sharding_for_topology,
)

_QUEUE_POLL_TIMEOUT_S = 0.05


def resolve_device_sharding(
    sharding: Sharding | None,
    topology: TopologySpec,
) -> Sharding:
    """Resolve default single-device/1D sharding or validate an explicit ``Sharding``."""
    if sharding is not None:
        if topology.process_count > 1 and not isinstance(sharding, NamedSharding):
            raise ValueError(
                "An explicit `NamedSharding` is required for `iter_device`/`iter_ready` "
                f"when `topology.process_count > 1`; got {type(sharding).__name__}."
            )
        validate_sharding_for_topology(sharding, topology)
        return sharding

    if topology.process_count > 1:
        raise ValueError(
            "An explicit `NamedSharding` is required for `iter_device`/`iter_ready` "
            "when `topology.process_count > 1`."
        )

    local_devices = jax.local_devices()
    if topology.effective_data_shards == 1:
        return make_single_device_sharding(local_devices[0])

    if len(local_devices) < topology.effective_data_shards:
        raise ValueError(
            f"Topology requires {topology.effective_data_shards} local data shards, "
            f"but only {len(local_devices)} local JAX device(s) are available."
        )
    mesh = Mesh(
        np.array(local_devices[: topology.effective_data_shards]),
        ("data",),
    )
    return NamedSharding(mesh, PartitionSpec("data"))


def _scalar_sharding_for(sharding: Sharding) -> Sharding:
    if isinstance(sharding, NamedSharding):
        return NamedSharding(sharding.mesh, PartitionSpec())
    return sharding


def build_leaf_shardings(
    batch: Mapping[str, Any],
    sharding: Sharding,
) -> Any:
    """Build per-leaf shardings: batch-axis sharding for rank >= 1, replicated for rank 0."""
    scalar_sharding = _scalar_sharding_for(sharding)

    def _for_leaf(leaf: Any) -> Sharding:
        arr = np.asarray(leaf)
        return scalar_sharding if arr.ndim == 0 else sharding

    return jax.tree_util.tree_map(_for_leaf, batch)


def _lookup_path(tree: Mapping[str, Any], path: tuple[str, ...]) -> tuple[bool, Any]:
    current: Any = tree
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return False, None
        current = current[key]
    return True, current


def _check_no_strings(value: Any, path: str = "batch") -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_no_strings(v, f"{path}.{k}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_no_strings(item, f"{path}[{idx}]")
        return
    if value is None:
        return
    if isinstance(value, (str, bytes)):
        raise ValueError(
            f"String/bytes leaf at {path!r} cannot be transferred to device; "
            "use metadata_mode='numeric_only' or 'none'."
        )
    arr = np.asarray(value)
    if arr.dtype.kind in {"U", "S", "O"}:
        raise ValueError(
            f"Non-numeric leaf at {path!r} (dtype={arr.dtype!r}) cannot be transferred "
            "to device; use metadata_mode='numeric_only' or 'none'."
        )


def validate_host_batch_for_device(
    batch: Mapping[str, Any],
    *,
    expected_schema: BatchSchema | None = None,
    metadata_mode: str = "numeric_only",
) -> None:
    """Validate that a host batch contains zero string/object leaves and matches ``expected_schema``."""
    if not isinstance(batch, Mapping):
        raise TypeError(f"Expected batch mapping, got {type(batch).__name__}.")
    _check_no_strings(batch)

    if expected_schema is None:
        return

    for path, spec in expected_schema.to_leaves():
        if metadata_mode == "none" and path[0] == "metadata":
            continue
        if spec.dtype == "string":
            # String metadata leaves are stripped in numeric_only/none modes.
            continue
        found, leaf = _lookup_path(batch, path)
        if not found:
            raise ValueError(
                f"Batch is missing required host_schema leaf {'.'.join(path)!r}."
            )
        _validate_leaf_against_spec(path, leaf, spec)


def _validate_leaf_against_spec(
    path: tuple[str, ...],
    leaf: Any,
    spec: ArraySpec,
) -> None:
    arr = np.asarray(leaf)
    joined = ".".join(path)
    if arr.ndim != len(spec.shape):
        raise ValueError(
            f"Host batch leaf {joined!r} has rank {arr.ndim} (shape {arr.shape}), "
            f"expected rank {len(spec.shape)} (schema shape {spec.shape})."
        )
    for axis, (actual_dim, expected_dim) in enumerate(zip(arr.shape, spec.shape)):
        if expected_dim is not None and actual_dim != expected_dim:
            raise ValueError(
                f"Host batch leaf {joined!r} axis {axis} has size {actual_dim}, "
                f"expected {expected_dim} (schema shape {spec.shape})."
            )
    if arr.dtype.name != spec.dtype:
        raise ValueError(
            f"Host batch leaf {joined!r} has dtype {arr.dtype.name!r}, "
            f"expected {spec.dtype!r}."
        )


def _put_batch_to_device(
    batch: dict[str, Any],
    *,
    sharding: Sharding,
    topology: TopologySpec,
    global_batch_size: int,
) -> dict[str, Any]:
    leaf_shardings = build_leaf_shardings(batch, sharding)
    with jax.profiler.TraceAnnotation("justdata.h2d"):
        if topology.process_count == 1:
            return jax.device_put(batch, leaf_shardings)

        def _assemble_multihost(local_leaf: Any, leaf_sharding: Sharding) -> jax.Array:
            arr = np.asarray(local_leaf)
            global_shape = (global_batch_size, *arr.shape[1:]) if arr.ndim >= 1 else ()
            return jax.make_array_from_process_local_data(
                leaf_sharding,
                arr,
                global_shape=global_shape,
            )

        return jax.tree_util.tree_map(_assemble_multihost, batch, leaf_shardings)


def _close_iterator(iterator: Any) -> None:
    close_fn = getattr(iterator, "close", None)
    if callable(close_fn):
        close_fn()


class _HostIteratorCloser:
    """Idempotent, thread-safe closer that does not reference its ``DevicePrefetcher``."""

    def __init__(self, host_iterator: Iterator[Any]) -> None:
        self._host_iterator = host_iterator
        self._lock = threading.Lock()
        self._closed = False

    def __call__(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        _close_iterator(self._host_iterator)


def _enqueue(
    stop_event: threading.Event,
    work_queue: queue.Queue[tuple[str, Any]],
    tag: str,
    payload: Any,
) -> bool:
    while not stop_event.is_set():
        try:
            work_queue.put((tag, payload), timeout=_QUEUE_POLL_TIMEOUT_S)
            return True
        except queue.Full:
            continue
    return False


def _acquire_slot(stop_event: threading.Event, slots: threading.Semaphore) -> bool:
    while not stop_event.is_set():
        if slots.acquire(timeout=_QUEUE_POLL_TIMEOUT_S):
            return True
    return False


def _prepare_if_alive(
    prefetcher_ref: weakref.ref[DevicePrefetcher], raw_item: Any
) -> tuple[dict[str, Any], Any] | None:
    prefetcher = prefetcher_ref()
    if prefetcher is None:
        return None
    return prefetcher._prepare_item(raw_item)


def _run_producer(
    prefetcher_ref: weakref.ref[DevicePrefetcher],
    host_iterator: Iterator[Any],
    stop_event: threading.Event,
    work_queue: queue.Queue[tuple[str, Any]],
    slots: threading.Semaphore,
    close_host: _HostIteratorCloser,
) -> None:
    # The thread holds only a weak reference between batches so an abandoned,
    # unclosed prefetcher can be collected and its finalizer can stop this thread.
    try:
        for raw_item in host_iterator:
            # A slot is taken before H2D because the transfer allocates HBM; a
            # bounded queue alone would leave one extra staged batch blocked on put.
            if not _acquire_slot(stop_event, slots):
                break
            prepared = _prepare_if_alive(prefetcher_ref, raw_item)
            if prepared is None or not _enqueue(
                stop_event, work_queue, "batch", prepared
            ):
                break
        else:
            _enqueue(stop_event, work_queue, "done", None)
    except BaseException as exc:
        _enqueue(stop_event, work_queue, "error", exc)
    finally:
        close_host()


def _finalize_prefetcher(
    stop_event: threading.Event,
    work_queue: queue.Queue[tuple[str, Any]],
    thread: threading.Thread | None,
    close_host: _HostIteratorCloser,
    on_close: Callable[[], None] | None = None,
) -> None:
    stop_event.set()
    while True:
        try:
            work_queue.get_nowait()
        except queue.Empty:
            break
    if (
        thread is not None
        and thread.is_alive()
        and thread is not threading.current_thread()
    ):
        thread.join(timeout=5.0)
    close_host()
    if on_close is not None:
        on_close()


class DevicePrefetcher:
    """Context-managed async double-buffered H2D prefetcher with per-leaf JAX sharding."""

    def __init__(
        self,
        host_iterator: Iterator[Any],
        *,
        topology: TopologySpec,
        global_batch_size: int,
        sharding: Sharding | None = None,
        prefetch: int = 2,
        expected_schema: BatchSchema | None = None,
        metadata_mode: str = "numeric_only",
        validate_every_batch: bool = False,
        cardinality: int | None = None,
        expect_tracking: bool = False,
        on_consume_tracking: Callable[[Any], None] | None = None,
        on_clean_close: Callable[[], None] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        """``on_close`` runs after every teardown (exhaustion, close, error, or GC);
        ``on_clean_close`` only after a clean, non-failed close."""
        if isinstance(prefetch, bool) or not isinstance(prefetch, int) or prefetch < 0:
            raise ValueError(f"`prefetch` must be an integer >= 0, got {prefetch!r}.")

        self._host_iter = host_iterator
        self._topology = topology
        self._global_batch_size = global_batch_size
        self._sharding = resolve_device_sharding(sharding, topology)
        self._prefetch = prefetch
        self._expected_schema = expected_schema
        self._metadata_mode = metadata_mode
        self._validate_every_batch = validate_every_batch
        self._expect_tracking = expect_tracking
        self._on_consume_tracking = on_consume_tracking
        self._on_clean_close = on_clean_close
        self._on_close = on_close

        if (
            cardinality is not None
            and topology.process_count > 1
            and jax.distributed.is_initialized()
        ):
            multihost_utils.assert_equal(
                jnp.asarray(cardinality, dtype=jnp.int32),
                fail_message="justdata hosts disagree on epoch batch cardinality.",
            )

        self._validated_first = False
        self._closed = False
        self._failed = False
        self._close_host_iter = _HostIteratorCloser(host_iterator)
        self._stop_event = threading.Event()
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue(
            maxsize=max(prefetch, 1)
        )
        self._slots = threading.Semaphore(max(prefetch, 1))
        self._thread: threading.Thread | None = None

        if self._prefetch > 0:
            self._thread = threading.Thread(
                target=_run_producer,
                args=(
                    weakref.ref(self),
                    host_iterator,
                    self._stop_event,
                    self._queue,
                    self._slots,
                    self._close_host_iter,
                ),
                name="justdata-device-prefetch",
                daemon=True,
            )
            self._thread.start()

        self._finalizer = weakref.finalize(
            self,
            _finalize_prefetcher,
            self._stop_event,
            self._queue,
            self._thread,
            self._close_host_iter,
            on_close,
        )

    @property
    def sharding(self) -> Sharding:
        return self._sharding

    def _prepare_item(self, raw_item: Any) -> tuple[dict[str, Any], Any]:
        if self._expect_tracking:
            host_batch, tracking = raw_item
        else:
            host_batch, tracking = raw_item, None

        if not self._validated_first or self._validate_every_batch:
            validate_host_batch_for_device(
                host_batch,
                expected_schema=self._expected_schema,
                metadata_mode=self._metadata_mode,
            )
            self._validated_first = True

        device_batch = _put_batch_to_device(
            host_batch,
            sharding=self._sharding,
            topology=self._topology,
            global_batch_size=self._global_batch_size,
        )
        return device_batch, tracking

    def __iter__(self) -> DevicePrefetcher:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._closed:
            raise StopIteration

        if self._prefetch == 0:
            try:
                raw_item = next(self._host_iter)
            except StopIteration:
                self.close()
                raise
            except BaseException:
                self._failed = True
                self.close(suppress_clean_callbacks=True)
                raise
            try:
                device_batch, tracking = self._prepare_item(raw_item)
            except BaseException:
                self._failed = True
                self.close(suppress_clean_callbacks=True)
                raise
            if self._on_consume_tracking is not None and tracking is not None:
                self._on_consume_tracking(tracking)
            return device_batch

        with jax.profiler.TraceAnnotation("justdata.prefetch_wait"):
            tag, payload = self._queue.get()

        if tag == "done":
            self.close()
            raise StopIteration
        if tag == "error":
            self._failed = True
            self.close(suppress_clean_callbacks=True)
            raise payload

        self._slots.release()
        device_batch, tracking = payload
        if self._on_consume_tracking is not None and tracking is not None:
            self._on_consume_tracking(tracking)
        return device_batch

    def close(self, *, suppress_clean_callbacks: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        _finalize_prefetcher(
            self._stop_event,
            self._queue,
            self._thread,
            self._close_host_iter,
            self._on_close,
        )
        self._finalizer.detach()
        if (
            not suppress_clean_callbacks
            and not self._failed
            and self._on_clean_close is not None
        ):
            self._on_clean_close()

    def __enter__(self) -> DevicePrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(suppress_clean_callbacks=exc_type is not None)


class DeviceBatchIterator:
    """Context-managed iterator yielding sharded device batches from ``DevicePrefetcher``."""

    def __init__(self, prefetcher: DevicePrefetcher) -> None:
        self._prefetcher = prefetcher

    @property
    def sharding(self) -> Sharding:
        return self._prefetcher.sharding

    def __iter__(self) -> DeviceBatchIterator:
        return self

    def __next__(self) -> dict[str, Any]:
        return next(self._prefetcher)

    def close(self, *, suppress_clean_callbacks: bool = False) -> None:
        self._prefetcher.close(suppress_clean_callbacks=suppress_clean_callbacks)

    def __enter__(self) -> DeviceBatchIterator:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(suppress_clean_callbacks=exc_type is not None)


def _build_device_runner(
    device_transform: DeviceTransform,
    *,
    key: jax.Array | None,
    jit_compile: bool,
) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], Any]:
    if not jit_compile:
        return (lambda batch: device_transform(batch, key)), None
    if key is None:
        try:
            hash(device_transform)
        except TypeError:
            # jax.jit keys its trace cache on the callable, so a stage holding an
            # unhashable custom op cannot share traces and is jitted per runner instead.
            compiled = jax.jit(lambda batch: device_transform(batch, None))
            return compiled, compiled
    # Jitting the stable transform object (not a fresh lambda) lets every runner of the
    # same stage reuse JAX's trace cache instead of recompiling per iterator.
    compiled = jax.jit(device_transform)
    return (lambda batch: compiled(batch, key)), compiled


def compile_device_runner(
    device_transform: DeviceTransform,
    *,
    key: jax.Array | None,
    jit_compile: bool,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Bind ``key`` and optionally JIT-compile ``device_transform`` into a single-arg runner."""
    runner, _ = _build_device_runner(
        device_transform,
        key=key,
        jit_compile=jit_compile,
    )
    return runner


class ReadyBatchIterator:
    """Context-managed iterator yielding post-``DeviceStage`` ready batches.

    Compiles ``device_transform`` with ``jax.jit`` when ``jit_compile=True``
    (``num_workers > 0``) and executes eagerly when ``jit_compile=False``
    (``num_workers == 0``).
    """

    def __init__(
        self,
        device_iterator: DeviceBatchIterator,
        device_transform: DeviceTransform,
        *,
        key: jax.Array | None = None,
        run_key: jax.Array | None = None,
        jit_compile: bool = True,
    ) -> None:
        self._device_iter = device_iterator
        self._device_transform = device_transform
        self._jit_compile = jit_compile

        effective_key = key
        if effective_key is None and device_transform.is_stochastic:
            effective_key = run_key
        self._key = effective_key
        self._runner, compiled = _build_device_runner(
            device_transform,
            key=self._key,
            jit_compile=jit_compile,
        )
        # Keep the underlying jitted handle for XLA single-compilation checks.
        self._compiled = compiled if self._key is None else None
        self._compiled_with_key = compiled if self._key is not None else None
        self._closed = False
        # Garbage collection is not a clean close: it must never flush a mutable sidecar.
        self._finalizer = weakref.finalize(
            self, device_iterator.close, suppress_clean_callbacks=True
        )

    @property
    def sharding(self) -> Sharding:
        return self._device_iter.sharding

    @property
    def is_jitted(self) -> bool:
        return self._jit_compile

    def __iter__(self) -> ReadyBatchIterator:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._closed:
            raise StopIteration
        try:
            batch = next(self._device_iter)
        except StopIteration:
            self.close()
            raise
        except BaseException:
            self.close(suppress_clean_callbacks=True)
            raise

        try:
            with jax.profiler.TraceAnnotation("justdata.device_transform"):
                return self._runner(batch)
        except BaseException:
            self.close(suppress_clean_callbacks=True)
            raise

    def close(self, *, suppress_clean_callbacks: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._device_iter.close(suppress_clean_callbacks=suppress_clean_callbacks)
        self._finalizer.detach()

    def __enter__(self) -> ReadyBatchIterator:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(suppress_clean_callbacks=exc_type is not None)


__all__ = [
    "DeviceBatchIterator",
    "DevicePrefetcher",
    "ReadyBatchIterator",
    "build_leaf_shardings",
    "compile_device_runner",
    "resolve_device_sharding",
    "validate_host_batch_for_device",
]
