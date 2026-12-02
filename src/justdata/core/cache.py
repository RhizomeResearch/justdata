"""Eager, auto-gated, stage-typed Arrow IPC v2 disk caches (JAX- and grain-free)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, fields, is_dataclass, replace
import os
from pathlib import Path
from typing import Any, Literal, get_args

from justdata.core._storage import (
    CACHE_SCHEMA_V2,
    MANIFEST_FILE,
    ArrowRecordStore,
    ArrowRecordWriter,
    StorageError,
    detect_v1_artifact,
    verify_store,
)
from justdata.core.executed_config import (
    canonical_config_json,
    canonical_config_sha256,
    normalize_backend_versions,
)
from justdata.core.protocols import (
    HOST_CUTPOINTS,
    DeviceOp,
    HostTransform,
    RecordSource,
    ResolvedCutpoint,
)
from justdata.core.specs import (
    LoaderOptions,
    PipelinePlan,
    TopologySpec,
)

CacheCutpoint = Literal["auto", "host_preprocessed", "host_ready", "device_frontend"]

_VALID_CUTPOINTS: frozenset[str] = frozenset(get_args(CacheCutpoint))
_HOST_CUTPOINTS: frozenset[str] = frozenset(HOST_CUTPOINTS)


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class CacheError(RuntimeError):
    """Structured error raised when a v2 cache cannot be built or safely reused."""

    def __init__(self, code: str, path: str | os.PathLike[str], message: str) -> None:
        self.code = code
        self.path = os.fspath(path)
        super().__init__(message)


@dataclass(frozen=True)
class CachePolicy:
    """Eager, quota-bounded, stage-typed local-SSD cache configuration."""

    path: Path | str
    _: KW_ONLY
    cutpoint: CacheCutpoint = "auto"
    max_bytes: int
    max_examples: int
    mmap: bool = True
    allow_stochastic_freeze: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.path, (str, os.PathLike)):
            raise TypeError("CachePolicy.path must be a string or PathLike.")
        raw_path = os.fspath(self.path)
        if not raw_path:
            raise ValueError("CachePolicy.path must be non-empty.")
        object.__setattr__(self, "path", Path(raw_path))

        if self.cutpoint not in _VALID_CUTPOINTS:
            raise ValueError(
                f"CachePolicy.cutpoint must be one of {sorted(_VALID_CUTPOINTS)}; "
                f"got {self.cutpoint!r}."
            )
        if not _is_positive_int(self.max_bytes):
            raise ValueError(
                f"CachePolicy.max_bytes must be a positive integer; got {self.max_bytes!r}."
            )
        if not _is_positive_int(self.max_examples):
            raise ValueError(
                f"CachePolicy.max_examples must be a positive integer; got {self.max_examples!r}."
            )
        if not isinstance(self.mmap, bool):
            raise TypeError("CachePolicy.mmap must be a boolean.")
        if not isinstance(self.allow_stochastic_freeze, bool):
            raise TypeError("CachePolicy.allow_stochastic_freeze must be a boolean.")


def _corruption_base_cache(cache: CachePolicy | None) -> CachePolicy | None:
    """Return the policy every per-corruption ``load()`` of one builder call shares.

    Corruption builders prepend the corruption to ``HostStage.augment``, so only the
    ``"host_preprocessed"`` fingerprint is independent of the corruption and severity;
    any later cutpoint would give each corruption a different fingerprint at one path.
    """
    if cache is None:
        return None
    if not isinstance(cache, CachePolicy):
        raise TypeError(
            f"`cache` must be a CachePolicy or None, got {type(cache).__name__}."
        )
    if cache.cutpoint == "auto":
        return replace(cache, cutpoint="host_preprocessed")
    if cache.cutpoint != "host_preprocessed":
        raise ValueError(
            "Corruption datasets share one corruption-independent base cache and "
            "accept only cutpoint='auto' or 'host_preprocessed'; "
            f"got {cache.cutpoint!r}."
        )
    return cache


def _detect_pre_frontend_stochastic_device_op(plan: PipelinePlan) -> bool:
    """Inspect ``plan.device.ops`` when present to detect stochastic ops at/before ``device_frontend``."""
    ops = getattr(plan.device, "ops", None)
    if ops is None:
        return False
    for op in ops:
        if bool(getattr(op, "is_stochastic", False)):
            return True
        if getattr(op, "cutpoint", None) == "device_frontend":
            return False
    return False


def resolve_cache_cutpoint(
    plan: PipelinePlan,
    policy: CachePolicy,
    *,
    has_pre_frontend_stochastic_device_op: bool = False,
) -> tuple[str, bool]:
    """Resolve ``policy.cutpoint`` against ``plan`` stochasticity boundaries.

    Returns ``(resolved_cutpoint, froze_stochastic)``. Raises
    ``CacheError(code="stochastic_upstream")`` when caching would freeze an upstream
    stochastic op without ``policy.allow_stochastic_freeze=True``.
    """
    if not isinstance(plan, PipelinePlan):
        raise TypeError("plan must be a PipelinePlan.")
    if not isinstance(policy, CachePolicy):
        raise TypeError("policy must be a CachePolicy.")

    supported = set(plan.supported_cutpoints)
    preprocess_stochastic = plan.host.is_preprocess_stochastic
    augment_stochastic = plan.host.is_augment_stochastic
    device_pre_frontend_stochastic = (
        has_pre_frontend_stochastic_device_op
        or _detect_pre_frontend_stochastic_device_op(plan)
    )

    if policy.cutpoint == "auto":
        if preprocess_stochastic:
            if not policy.allow_stochastic_freeze:
                raise CacheError(
                    "stochastic_upstream",
                    policy.path,
                    "host_preprocess contains a stochastic transform; set "
                    "allow_stochastic_freeze=True to freeze epoch 0.",
                )
            if "host_preprocessed" in supported:
                return "host_preprocessed", True
            if plan.supported_cutpoints:
                return plan.supported_cutpoints[0], True
            raise CacheError(
                "invalid_cutpoint",
                policy.path,
                "PipelinePlan declares no supported cache cutpoints.",
            )
        if augment_stochastic:
            if "host_preprocessed" not in supported:
                raise CacheError(
                    "invalid_cutpoint",
                    policy.path,
                    "host_augment is stochastic, but 'host_preprocessed' is not in "
                    f"supported_cutpoints={plan.supported_cutpoints!r}.",
                )
            return "host_preprocessed", False
        if "device_frontend" in supported and not device_pre_frontend_stochastic:
            return "device_frontend", False
        if "host_ready" in supported:
            return "host_ready", False
        if "host_preprocessed" in supported:
            return "host_preprocessed", False
        raise CacheError(
            "invalid_cutpoint",
            policy.path,
            f"PipelinePlan declares no usable cache cutpoint: {plan.supported_cutpoints!r}.",
        )

    requested = policy.cutpoint
    if requested not in supported:
        raise CacheError(
            "invalid_cutpoint",
            policy.path,
            f"Cutpoint {requested!r} is not supported by this pipeline plan "
            f"(supported: {plan.supported_cutpoints!r}).",
        )

    if requested == "host_preprocessed":
        upstream_stochastic = preprocess_stochastic
    elif requested == "host_ready":
        upstream_stochastic = preprocess_stochastic or augment_stochastic
    else:  # "device_frontend"
        upstream_stochastic = (
            preprocess_stochastic
            or augment_stochastic
            or device_pre_frontend_stochastic
        )

    if upstream_stochastic:
        if not policy.allow_stochastic_freeze:
            raise CacheError(
                "stochastic_upstream",
                policy.path,
                f"Cutpoint {requested!r} is downstream of a stochastic transform; "
                "set allow_stochastic_freeze=True to freeze epoch 0.",
            )
        return requested, True
    return requested, False


def _describe_transform(op: Any) -> dict[str, Any]:
    descriptor: dict[str, Any] = {
        "type": f"{type(op).__module__}.{type(op).__qualname__}",
        "is_stochastic": bool(getattr(op, "is_stochastic", False)),
    }
    scope = getattr(op, "scope", None)
    if scope is not None:
        descriptor["scope"] = scope
    cutpoint = getattr(op, "cutpoint", None)
    if cutpoint is not None:
        descriptor["cutpoint"] = cutpoint
    if hasattr(op, "to_dict") and callable(op.to_dict):
        descriptor["config"] = op.to_dict()
    elif is_dataclass(op) and not isinstance(op, type):
        descriptor["config"] = {f.name: getattr(op, f.name) for f in fields(op)}
    return descriptor


def describe_upstream_host_plan(
    plan: PipelinePlan,
    resolved_cutpoint: str,
    *,
    device_ops: Sequence[DeviceOp] = (),
) -> str:
    """Return canonical JSON describing the stages up to ``resolved_cutpoint``.

    This is the ``upstream_stage_plan_json`` that ``justdata.load`` fingerprints.
    ``"device_frontend"`` also requires ``device_ops``, the device ops through the
    frontend cutpoint (``DeviceStage.prefix_through("device_frontend").ops``),
    because JAX-free core cannot slice the device stage itself.
    """
    if resolved_cutpoint == "host_preprocessed":
        host_ops: tuple[HostTransform, ...] = plan.host.preprocess
    elif resolved_cutpoint in {
        "host_ready",
        "device_frontend",
        "spectrogram_eval_full",
    }:
        host_ops = (*plan.host.preprocess, *plan.host.augment)
    else:
        raise ValueError(f"Unknown cutpoint: {resolved_cutpoint!r}.")
    descriptor: dict[str, Any] = {
        "cutpoint": resolved_cutpoint,
        "host_ops": [_describe_transform(op) for op in host_ops],
    }
    if resolved_cutpoint == "device_frontend":
        if not device_ops:
            raise ValueError(
                "A 'device_frontend' plan description requires the device ops "
                "through the frontend cutpoint (`device_ops`)."
            )
        descriptor["device_ops"] = [_describe_transform(op) for op in device_ops]
    elif resolved_cutpoint == "spectrogram_eval_full":
        descriptor["device_ops"] = [_describe_transform(op) for op in device_ops]
    elif device_ops:
        raise ValueError(
            f"`device_ops` only applies to 'device_frontend', not {resolved_cutpoint!r}."
        )
    return canonical_config_json(descriptor)


def compute_cache_fingerprint(
    *,
    source_digest: str,
    pre_filter_digest: str | None,
    upstream_stage_plan_json: str | Mapping[str, Any],
    upstream_backend_versions: Mapping[str, str],
    cutpoint: str | None = None,
    froze_stochastic: bool = False,
    run_seed: int | None = None,
    view: int | None = None,
) -> str:
    """Compute a narrow SHA-256 fingerprint over upstream inputs and stage plan only.

    Changing training seed, view, worker count, batch size, device count, or downstream
    augmentations never invalidates a deterministic cache. When ``froze_stochastic=True``,
    ``(run_seed, 0, view)`` is bound into the fingerprint because eager materialization
    freezes epoch ``0``.
    """
    if not isinstance(source_digest, str) or not source_digest:
        raise ValueError("source_digest must be a non-empty string.")
    if pre_filter_digest is not None and (
        not isinstance(pre_filter_digest, str) or not pre_filter_digest
    ):
        raise ValueError("pre_filter_digest must be a non-empty string or None.")
    if isinstance(upstream_stage_plan_json, Mapping):
        plan_json = canonical_config_json(upstream_stage_plan_json)
    elif isinstance(upstream_stage_plan_json, str) and upstream_stage_plan_json:
        plan_json = upstream_stage_plan_json
    else:
        raise TypeError(
            "upstream_stage_plan_json must be a non-empty JSON string or mapping."
        )
    normalized_versions = normalize_backend_versions(
        upstream_backend_versions, label="upstream_backend_versions"
    )

    payload: dict[str, Any] = {
        "schema": CACHE_SCHEMA_V2,
        "source_digest": source_digest,
        "pre_filter_digest": pre_filter_digest,
        "upstream_stage_plan_json": plan_json,
        "upstream_backend_versions": normalized_versions,
    }
    if cutpoint is not None:
        payload["cutpoint"] = cutpoint

    if froze_stochastic:
        if not _is_nonnegative_int(run_seed) or not _is_nonnegative_int(view):
            raise ValueError(
                "froze_stochastic=True requires non-negative integer run_seed and view."
            )
        payload["stochastic_freeze"] = {
            "run_seed": run_seed,
            "epoch": 0,
            "view": view,
        }

    return canonical_config_sha256(payload)


def open_cached_store(
    policy: CachePolicy,
    *,
    expected_fingerprint: str,
) -> ArrowRecordStore | None:
    """Validate and open a completed v2 cache using fast O(1) main-process checks.

    Returns ``None`` on cache miss. Raises ``CacheError`` on v1 artifacts
    (``"unsupported_v1_format"``), fingerprint mismatch (``"incompatible"``), quota
    violation (``"quota_exceeded"``), or corrupt cache directories (``"corrupt"``).
    """
    if not isinstance(policy, CachePolicy):
        raise TypeError("policy must be a CachePolicy.")
    if not isinstance(expected_fingerprint, str) or not expected_fingerprint:
        raise ValueError("expected_fingerprint must be a non-empty string.")

    root = Path(policy.path).absolute()
    v1_reason = detect_v1_artifact(root)
    if v1_reason is not None:
        raise CacheError("unsupported_v1_format", root, v1_reason)

    if not root.exists():
        return None

    try:
        store = ArrowRecordStore.open(
            root,
            expected_schema=CACHE_SCHEMA_V2,
            mmap=policy.mmap,
            verify_sha256=False,
        )
    except StorageError as exc:
        if exc.code == "unsupported_v1_format":
            raise CacheError("unsupported_v1_format", root, exc.message) from exc
        if exc.code == "missing_artifact":
            return None
        raise CacheError("corrupt", root, exc.message) from exc

    if store.fingerprint != expected_fingerprint:
        store.close()
        raise CacheError(
            "incompatible",
            root,
            f"Cache at {root} has a different fingerprint (upstream inputs or stages changed).",
        )

    total_bytes = store.manifest.records_bytes + store.manifest.metadata_bytes
    if store.count > policy.max_examples or total_bytes > policy.max_bytes:
        store.close()
        raise CacheError(
            "quota_exceeded",
            root,
            f"Existing cache at {root} ({store.count} examples, {total_bytes} bytes) "
            f"exceeds quota (max_examples={policy.max_examples}, max_bytes={policy.max_bytes}).",
        )
    return store


def translate_cache_storage_error(
    exc: StorageError,
    *,
    path: Path,
    topology: TopologySpec,
) -> CacheError:
    """Map a ``StorageError`` raised during cache materialization into a ``CacheError``."""
    if exc.code == "unsupported_v1_format":
        return CacheError("unsupported_v1_format", path, exc.message)
    if exc.code == "concurrent_build":
        if topology.process_count > 1:
            return CacheError(
                "concurrent_multihost_build",
                path,
                f"Multiple hosts missed simultaneously on shared cache path {path}; "
                "pre-materialize once or use node-local SSD.",
            )
        return CacheError(
            "concurrent_multihost_build",
            path,
            f"Another writer currently holds the cache lock for {path}.",
        )
    if exc.code == "quota_exceeded":
        return CacheError("quota_exceeded", path, exc.message)
    if exc.code == "invalid_path":
        return CacheError("invalid_path", path, exc.message)
    return CacheError("corrupt", path, exc.message)


def _materialize_cache_store(
    policy: CachePolicy,
    *,
    fingerprint: str,
    topology: TopologySpec,
    populate_writer: Callable[[ArrowRecordWriter], None],
    open_store_fn: Callable[..., ArrowRecordStore | None] = open_cached_store,
) -> ArrowRecordStore:
    """Shared double-checked ``ArrowRecordWriter`` lifecycle for host and device caches."""
    root = Path(policy.path).absolute()
    existing = open_store_fn(policy, expected_fingerprint=fingerprint)
    if existing is not None:
        return existing

    if not root.parent.is_dir():
        raise CacheError(
            "invalid_path",
            root,
            f"Cache parent directory does not exist: {root.parent}",
        )

    try:
        with ArrowRecordWriter(
            root,
            schema=CACHE_SCHEMA_V2,
            fingerprint=fingerprint,
            max_examples=policy.max_examples,
            max_bytes=policy.max_bytes,
            reject_if_exists=False,
        ) as writer:
            # Re-check after acquiring the exclusive build lock in case another writer
            # published an identical cache while we were checking.
            existing = open_store_fn(policy, expected_fingerprint=fingerprint)
            if existing is not None:
                writer.abort()
                return existing
            populate_writer(writer)
            writer.commit()
    except CacheError:
        raise
    except StorageError as exc:
        raise translate_cache_storage_error(exc, path=root, topology=topology) from exc

    return ArrowRecordStore.open(
        root,
        expected_schema=CACHE_SCHEMA_V2,
        mmap=policy.mmap,
        verify_sha256=False,
    )


def _stream_canonical_host_records(
    source: RecordSource,
    transforms: Sequence[HostTransform],
    *,
    loader_options: LoaderOptions,
    estimated_shm_record_bytes: int | None = None,
) -> Iterator[dict[str, Any]]:
    # Imported lazily so importing justdata.core.cache stays free of the engine module.
    from justdata.core.engine import iter_canonical_records

    return iter(
        iter_canonical_records(
            source,
            transforms,
            num_workers=loader_options.num_workers,
            per_worker_buffer_size=loader_options.per_worker_buffer_size,
            intra_op_threads=loader_options.intra_op_threads,
            run_seed=loader_options.seed,
            epoch=0,
            view=loader_options.view,
            estimated_shm_record_bytes=estimated_shm_record_bytes,
        )
    )


def materialize_host_cache(
    source: RecordSource,
    plan: PipelinePlan,
    policy: CachePolicy,
    *,
    resolved_cutpoint: str,
    fingerprint: str,
    loader_options: LoaderOptions,
    topology: TopologySpec,
    froze_stochastic: bool = False,
) -> ArrowRecordStore:
    """Eagerly materialize a host-cutpoint Arrow IPC v2 cache in canonical ``0..N-1`` order."""
    if not isinstance(source, RecordSource):
        raise TypeError("source must implement RecordSource.")
    if not isinstance(plan, PipelinePlan):
        raise TypeError("plan must be a PipelinePlan.")
    if not isinstance(policy, CachePolicy):
        raise TypeError("policy must be a CachePolicy.")
    if resolved_cutpoint not in _HOST_CUTPOINTS:
        raise ValueError(
            f"materialize_host_cache only supports {sorted(_HOST_CUTPOINTS)}; "
            f"got {resolved_cutpoint!r}."
        )
    if not isinstance(loader_options, LoaderOptions):
        raise TypeError("loader_options must be a LoaderOptions.")
    if not isinstance(topology, TopologySpec):
        raise TypeError("topology must be a TopologySpec.")
    if not isinstance(froze_stochastic, bool):
        raise TypeError("froze_stochastic must be a boolean.")

    transforms: tuple[HostTransform, ...] = (
        plan.host.preprocess
        if resolved_cutpoint == "host_preprocessed"
        else (*plan.host.preprocess, *plan.host.augment)
    )
    root = Path(policy.path).absolute()
    if (
        froze_stochastic or any(op.is_stochastic for op in transforms)
    ) and not policy.allow_stochastic_freeze:
        raise CacheError(
            "stochastic_upstream",
            root,
            f"Cutpoint {resolved_cutpoint!r} freezes a stochastic host transform; "
            "set allow_stochastic_freeze=True to freeze epoch 0.",
        )

    est_shm_record_bytes: int | None = None
    if resolved_cutpoint == "host_ready":
        from justdata.core.engine import _has_dynamic_shm_leaf, estimate_shm_batch_bytes

        if not _has_dynamic_shm_leaf(plan.host_schema):
            est_shm_record_bytes = estimate_shm_batch_bytes(plan.host_schema, 1)

    def _populate(writer: ArrowRecordWriter) -> None:
        records = _stream_canonical_host_records(
            source,
            transforms,
            loader_options=loader_options,
            estimated_shm_record_bytes=est_shm_record_bytes,
        )
        try:
            for sample in records:
                writer.write(sample)
        finally:
            close_fn = getattr(records, "close", None)
            if callable(close_fn):
                close_fn()

    return _materialize_cache_store(
        policy,
        fingerprint=fingerprint,
        topology=topology,
        populate_writer=_populate,
        open_store_fn=open_cached_store,
    )


def inspect_cache(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Verify a v2 cache directory with full SHA-256 checks without opening sources."""
    root = Path(path)
    if not root.exists():
        return {"state": "missing", "path": os.fspath(root)}

    v1_reason = detect_v1_artifact(root)
    if v1_reason is not None:
        return {"state": "unsupported_v1_format", "path": os.fspath(root)}

    if root.is_dir() and not (root / MANIFEST_FILE).is_file():
        return {"state": "incomplete", "path": os.fspath(root)}

    try:
        manifest = verify_store(
            root,
            expected_schema=CACHE_SCHEMA_V2,
            verify_sha256=True,
        )
    except StorageError as exc:
        if exc.code == "unsupported_v1_format":
            return {"state": "unsupported_v1_format", "path": os.fspath(root)}
        if exc.code == "missing_artifact":
            return {"state": "missing", "path": os.fspath(root)}
        return {
            "state": "corrupt",
            "path": os.fspath(root),
            "reason": exc.message,
        }

    return {
        "state": "complete",
        "path": os.fspath(root),
        "schema": manifest.schema,
        "fingerprint": manifest.fingerprint,
        "count": manifest.count,
        "records_bytes": manifest.records_bytes,
        "metadata_bytes": manifest.metadata_bytes,
        "bytes": manifest.records_bytes + manifest.metadata_bytes,
    }


__all__ = [
    "CacheCutpoint",
    "CacheError",
    "CachePolicy",
    "ResolvedCutpoint",
    "compute_cache_fingerprint",
    "describe_upstream_host_plan",
    "inspect_cache",
    "materialize_host_cache",
    "open_cached_store",
    "resolve_cache_cutpoint",
]
