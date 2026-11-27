from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from typing import Any, Literal
from unittest.mock import patch

import numpy as np

from justdata.core.executed_config import canonical_config_json
from justdata.core.loader import load_ds
from justdata.core.protocols import ArraySpec, BatchSchema
from justdata.core.specs import HostStage, PipelinePlan, PipelineSpec


def identity(sample, *args, **kwargs):
    return sample


def load_mocked(source, *, dataset_type="validation", batch_size=2, seed=0, **options):
    """Run ``load_ds`` over an in-memory source dataset.

    Identity stage callbacks are supplied unless a ``pipeline`` or an explicit
    callback is given; ``options`` are forwarded to ``load_ds`` unchanged.
    """
    callbacks = (
        {}
        if "pipeline" in options
        else {
            "preprocess_fn": identity,
            "augment_fn": identity,
            "late_augment_fn": identity,
            "postprocess_fn": identity,
        }
    )
    with patch("justdata.core.loader.fetch_ds", return_value=source):
        return load_ds(
            dataset_names_arg="mock",
            splits_arg=dataset_type,
            dataset_type=dataset_type,
            batch_size=batch_size,
            seed=seed,
            **(callbacks | options),
        )


@dataclass(frozen=True)
class InMemoryRecordSource:
    """Picklable in-memory ``RecordSource`` for v2 unit and integration tests."""

    records: tuple[dict[str, Any], ...]
    name: str = "synthetic"

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        out: dict[str, Any] = {}
        for k, v in rec.items():
            if isinstance(v, np.ndarray):
                out[k] = np.array(v, copy=True)
            elif isinstance(v, Mapping):
                out[k] = dict(v)
            else:
                out[k] = v
        return out

    def source_digest(self) -> str:
        payload = {
            "name": self.name,
            "count": len(self.records),
            "ids": [
                str(r.get("metadata", {}).get("example_id", idx))
                for idx, r in enumerate(self.records)
            ],
        }
        return hashlib.sha256(
            canonical_config_json(payload).encode("utf-8")
        ).hexdigest()

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        meta = self.records[index].get("metadata", {})
        return dict(meta) if isinstance(meta, Mapping) else {}


def make_synthetic_record_source(
    num_examples: int = 12,
    *,
    feature_shape: tuple[int, ...] = (4, 4),
    num_classes: int = 5,
    groups: Sequence[str] = ("a", "b"),
    name: str = "synthetic",
) -> InMemoryRecordSource:
    """Create a deterministic picklable ``InMemoryRecordSource`` with string+numeric metadata."""
    records: list[dict[str, Any]] = []
    for idx in range(num_examples):
        base = float(idx + 1)
        feat = np.full(feature_shape, base, dtype=np.float32) + np.arange(
            int(np.prod(feature_shape)), dtype=np.float32
        ).reshape(feature_shape) * np.float32(0.01)
        records.append(
            {
                "features": feat,
                "label": np.int32(idx % num_classes),
                "metadata": {
                    "example_id": f"{name}-{idx:04d}",
                    "device": str(groups[idx % len(groups)]),
                    "sample_num": np.int64(idx),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name=name)


@dataclass(frozen=True)
class ScaleHostTransform:
    """Picklable deterministic host transform scaling ``features``."""

    scale: float = 1.0
    is_stochastic: bool = False

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None,
    ) -> dict[str, Any]:
        out = dict(sample)
        out["features"] = np.asarray(sample["features"], dtype=np.float32) * np.float32(
            self.scale
        )
        return out


@dataclass(frozen=True)
class JitterHostTransform:
    """Picklable stochastic host transform adding deterministic PCG64 jitter."""

    amplitude: float = 0.25
    is_stochastic: bool = True

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator | None,
    ) -> dict[str, Any]:
        if rng is None:
            raise ValueError("JitterHostTransform requires an rng.")
        out = dict(sample)
        feat = np.asarray(sample["features"], dtype=np.float32)
        noise = rng.uniform(-self.amplitude, self.amplitude, size=feat.shape).astype(
            np.float32
        )
        out["features"] = feat + noise
        return out


@dataclass(frozen=True)
class SyntheticV2Spec(PipelineSpec):
    """Minimal JAX-free ``PipelineSpec`` subclass for testing v2 runtime contracts."""

    feature_shape: tuple[int, ...] = (4, 4)
    num_classes: int = 5
    num_repeats: int = 1
    host_scale: float = 1.0
    stochastic_host: bool = False
    stochastic_device_sample: bool = False
    enable_mix: bool = False
    include_frontend_cutpoint: bool = False
    layout: str | None = None
    view_descriptors: tuple[tuple[tuple[str, Any], ...], ...] = ()

    def compile(
        self,
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        import jax
        import jax.numpy as jnp

        from justdata.jax.mixing import (
            apply_scoped_batch_mix,
            sample_beta,
            sample_valid_partner_indices,
            smooth_labels,
        )
        from justdata.jax.stages import DeviceStage

        feature_shape = self.feature_shape
        num_classes = self.num_classes

        @dataclass(frozen=True)
        class _FrontendOp:
            scale: float = 2.0
            scope: Literal["per_sample", "per_batch"] = "per_sample"
            is_stochastic: bool = False
            cutpoint: str | None = "device_frontend"

            def __call__(
                self, batch: dict[str, Any], key: Any = None
            ) -> dict[str, Any]:
                out = dict(batch)
                out["features"] = jnp.asarray(
                    batch["features"], dtype=jnp.float32
                ) * jnp.float32(self.scale)
                return out

        @dataclass(frozen=True)
        class _SampleNoiseOp:
            scope: Literal["per_sample", "per_batch"] = "per_sample"
            is_stochastic: bool = True
            cutpoint: str | None = None

            def __call__(
                self, batch: dict[str, Any], key: Any = None
            ) -> dict[str, Any]:
                feat = jnp.asarray(batch["features"], dtype=jnp.float32)
                noise = jax.vmap(
                    lambda k: jax.random.uniform(
                        k, shape=feat.shape[1:], dtype=jnp.float32
                    )
                )(key)
                out = dict(batch)
                out["features"] = feat + noise * jnp.float32(0.05)
                return out

        @dataclass(frozen=True)
        class _MixOp:
            scope: Literal["per_sample", "per_batch"] = "per_batch"
            is_stochastic: bool = True
            cutpoint: str | None = None

            def __call__(
                self, batch: dict[str, Any], key: Any = None
            ) -> dict[str, Any]:
                prepared = dict(batch)
                prepared["label"] = smooth_labels(
                    batch["label"],
                    num_classes=num_classes,
                    one_hot=True,
                )

                def _local_mix(
                    local_batch: dict[str, Any], shard_key: jax.Array
                ) -> dict[str, Any]:
                    k_p, k_l = jax.random.split(shard_key)
                    mask = local_batch["padding_mask"]
                    partners = sample_valid_partner_indices(mask, k_p)
                    lam = sample_beta(k_l, 0.8, shape=(mask.shape[0],))
                    feat = local_batch["features"]
                    lbl = local_batch["label"]
                    lam_feat = lam.reshape((mask.shape[0],) + (1,) * (feat.ndim - 1))
                    mixed_feat = (
                        lam_feat * feat + (jnp.float32(1.0) - lam_feat) * feat[partners]
                    )
                    mixed_lbl = (
                        lam[:, None] * lbl
                        + (jnp.float32(1.0) - lam[:, None]) * lbl[partners]
                    )
                    return dict(local_batch, features=mixed_feat, label=mixed_lbl)

                return apply_scoped_batch_mix(
                    prepared,
                    key,
                    op_index=0,
                    mixing_scope=mixing_scope,
                    data_shards=data_shards,
                    mix_local_fn=_local_mix,
                )

        preprocess = (ScaleHostTransform(scale=self.host_scale),)
        augment = (
            (JitterHostTransform(),)
            if (mode == "train" and self.stochastic_host)
            else ()
        )
        if start_cutpoint == "host_preprocessed":
            preprocess = ()
        elif start_cutpoint in ("host_ready", "device_frontend"):
            preprocess = ()
            augment = ()

        dev_ops: list[Any] = []
        if self.include_frontend_cutpoint and start_cutpoint != "device_frontend":
            dev_ops.append(_FrontendOp())
        if mode == "train" and self.stochastic_device_sample:
            dev_ops.append(_SampleNoiseOp())
        if mode == "train" and self.enable_mix:
            dev_ops.append(_MixOp())

        host_schema = BatchSchema(
            {
                "features": ArraySpec((None, *feature_shape), "float32"),
                "label": ArraySpec((None,), "int32"),
            }
        )
        label_spec = (
            ArraySpec((None, num_classes), "float32")
            if (mode == "train" and self.enable_mix)
            else ArraySpec((None,), "int32")
        )
        device_schema = BatchSchema(
            {
                "features": ArraySpec((None, *feature_shape), "float32"),
                "label": label_spec,
            }
        )
        supported = (
            ("host_preprocessed", "host_ready", "device_frontend")
            if self.include_frontend_cutpoint
            else ("host_preprocessed", "host_ready")
        )
        return PipelinePlan(
            host=HostStage(preprocess=preprocess, augment=augment),
            device=DeviceStage(tuple(dev_ops)),
            host_schema=host_schema,
            device_schema=device_schema,
            num_repeats=self.num_repeats if mode == "train" else 1,
            supported_cutpoints=supported,
            view_descriptors=tuple(dict(entries) for entries in self.view_descriptors),
            layout=self.layout,
        )
