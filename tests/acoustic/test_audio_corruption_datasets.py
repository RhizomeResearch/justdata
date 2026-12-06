from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

import jax.numpy as jnp
import numpy as np
import pytest

from justdata.acoustic.configs import AudioPreset
from justdata.acoustic.corruptions import (
    CorruptedAudioSpec,
    CorruptedSpectrogramSpec,
    create_audio_corruption_datasets,
    register_audio_corruption,
)
from justdata.acoustic.schema import FEATURES, METADATA, SAMPLE_RATE, WAVEFORM
from justdata.core.cache import CacheError, CachePolicy
from justdata.core.engine import HostWorkerError
from justdata.core.metadata import MetadataSidecar
from justdata.core.protocols import ArraySpec, BatchSchema, get_source_provenance
from justdata.core.registry import ACOUSTIC_CORRUPTION_REGISTRY
from justdata.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    TopologySpec,
)
from justdata.corruptions import create_corruption_datasets
from justdata.jax.stages import DeviceStage
from loader_harness import InMemoryRecordSource

_ECHO_SAMPLE_RATE = "test_echo_sample_rate"


def _unregister_audio_corruption(name: str) -> None:
    """Remove all versioned entries and aliases for a test-only audio corruption."""
    prefix = f"{name}@"
    with ACOUSTIC_CORRUPTION_REGISTRY._lock:
        for key in list(ACOUSTIC_CORRUPTION_REGISTRY._entries):
            if key == name or key.startswith(prefix):
                del ACOUSTIC_CORRUPTION_REGISTRY._entries[key]
        for alias, target in list(ACOUSTIC_CORRUPTION_REGISTRY._aliases.items()):
            if alias == name or target == name or target.startswith(prefix):
                del ACOUSTIC_CORRUPTION_REGISTRY._aliases[alias]


@pytest.fixture
def echo_sample_rate_corruption() -> Any:
    @register_audio_corruption(_ECHO_SAMPLE_RATE, uses_randomness=False)
    def _echo_sample_rate(audio_or_features, severity, seed, config=None):
        del severity, seed
        value = -1 if config is None else config.get("sample_rate", -1)
        return np.ones_like(audio_or_features, dtype=np.float32) * np.float32(value)

    try:
        yield _ECHO_SAMPLE_RATE
    finally:
        _unregister_audio_corruption(_ECHO_SAMPLE_RATE)


def _base_source(num_examples: int = 4) -> InMemoryRecordSource:
    records = tuple(
        {
            WAVEFORM: np.ones((32, 1), dtype=np.float32),
            SAMPLE_RATE: np.int32(16000),
            "label": np.int64(i),
            METADATA: {
                "example_id": np.int64(i),
                "clip_id": f"clip-{i}",
                "quality": np.float32(i),
            },
        }
        for i in range(num_examples)
    )
    return InMemoryRecordSource(
        records=records,
        name=f"base_{num_examples}",
        digest=f"in_memory_audio:base_{num_examples}:{num_examples}",
    )


def _waveform_source(
    waveforms: np.ndarray,
    sample_rates: list[int] | None = None,
    *,
    tag: str = "wf",
) -> InMemoryRecordSource:
    arr = np.asarray(waveforms, dtype=np.float32)
    records = []
    for idx in range(arr.shape[0]):
        rec: dict[str, Any] = {
            WAVEFORM: arr[idx],
            METADATA: {"example_id": np.int64(idx)},
        }
        if sample_rates is not None:
            rec[SAMPLE_RATE] = np.int32(sample_rates[idx])
        records.append(rec)
    return InMemoryRecordSource(
        records=tuple(records),
        name=tag,
        digest=f"in_memory_audio:{tag}:{len(records)}",
    )


def _coord_fields() -> dict[str, ArraySpec]:
    return {
        "padding_mask": ArraySpec((None,), "bool"),
        "global_record_index": ArraySpec((None,), "int64"),
        "epoch": ArraySpec((), "int32"),
        "view": ArraySpec((), "int32"),
        "batch_index": ArraySpec((), "int64"),
    }


@dataclass(frozen=True)
class _IdentityAudioSpec(PipelineSpec):
    time_dim: int | None = None

    def compile(
        self,
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        del mode, start_cutpoint, mixing_scope, data_shards
        schema = BatchSchema(
            {
                WAVEFORM: ArraySpec((None, self.time_dim, 1), "float32"),
                **_coord_fields(),
            }
        )
        return PipelinePlan(
            host=HostStage(),
            device=DeviceStage(()),
            host_schema=schema,
            device_schema=schema,
            supported_cutpoints=("host_preprocessed", "host_ready"),
        )


@dataclass(frozen=True)
class _CountingScaleFrontendOp:
    scale: float = 2.0
    calls: list[int] = field(
        default_factory=list, compare=False, hash=False, repr=False
    )
    scope: Literal["per_sample", "per_batch"] = "per_batch"
    is_stochastic: bool = False
    cutpoint: str | None = "device_frontend"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "scope": self.scope,
            "is_stochastic": self.is_stochastic,
            "cutpoint": self.cutpoint,
        }

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        del key
        self.calls.append(1)
        out = dict(batch)
        out[FEATURES] = jnp.asarray(batch[WAVEFORM], dtype=jnp.float32) * jnp.float32(
            self.scale
        )
        return out


@dataclass(frozen=True)
class _CountingFrontendSpec(PipelineSpec):
    scale: float = 2.0
    time_dim: int | None = None
    feature_shape: tuple[int | None, ...] | None = None
    calls: list[int] = field(
        default_factory=list, compare=False, hash=False, repr=False
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "time_dim": self.time_dim,
            "feature_shape": self.feature_shape,
        }

    def compile(
        self,
        mode: Literal["train", "eval"],
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Literal["per_device", "global"] = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        del mode, start_cutpoint, mixing_scope, data_shards
        host_schema = BatchSchema(
            {
                WAVEFORM: ArraySpec((None, self.time_dim, 1), "float32"),
                **_coord_fields(),
            }
        )
        feature_shape = (
            (None, self.time_dim, 1)
            if self.feature_shape is None
            else self.feature_shape
        )
        device_schema = BatchSchema(
            {
                FEATURES: ArraySpec(feature_shape, "float32"),
                **_coord_fields(),
            }
        )
        return PipelinePlan(
            host=HostStage(),
            device=DeviceStage(
                (_CountingScaleFrontendOp(scale=self.scale, calls=self.calls),)
            ),
            host_schema=host_schema,
            device_schema=device_schema,
            supported_cutpoints=("host_preprocessed", "host_ready", "device_frontend"),
        )


def _eval_opts(
    batch_size: int = 2,
    *,
    seed: int = 7,
    metadata_mode: Literal["none", "numeric_only", "full"] = "numeric_only",
) -> LoaderOptions:
    return LoaderOptions(
        global_batch_size=batch_size,
        mode="eval",
        seed=seed,
        num_workers=0,
        drop_remainder=False,
        metadata_mode=metadata_mode,
    )


def test_create_audio_corruption_datasets_adds_metadata(tmp_path):
    sidecar_path = tmp_path / "corruption_meta.jsonl"
    sidecar = MetadataSidecar(path=sidecar_path)
    bundles = create_audio_corruption_datasets(
        _base_source(),
        _IdentityAudioSpec(time_dim=32),
        corruption_types=["additive_white_noise"],
        severity=2,
        loader_options=_eval_opts(batch_size=2, metadata_mode="numeric_only"),
        sidecar=sidecar,
    )

    assert len(bundles) == 1
    assert bundles[0].cardinality == 2
    with bundles[0].iter_host(metadata_mode="numeric_only") as it:
        batch = next(it)
    np.testing.assert_array_equal(batch[METADATA]["severity"], [2, 2])
    view_id = int(batch[METADATA]["view_id"][0])
    loaded = MetadataSidecar.read_jsonl(str(sidecar_path))
    assert loaded.view_records[(0, view_id)] == {
        "corruption": "additive_white_noise",
        "version": "2.0.0",
        "severity": 2,
        "corruption_domain": "waveform",
    }


def test_create_audio_corruption_datasets_cardinality_matches_base():
    bundles = create_audio_corruption_datasets(
        _base_source(6),
        _IdentityAudioSpec(time_dim=32),
        corruption_types=["additive_white_noise", "clipping"],
        severity=1,
        loader_options=_eval_opts(batch_size=3),
    )

    assert len(bundles) == 2
    assert bundles[0].cardinality == 2
    assert bundles[1].cardinality == 2


def test_waveform_corruptions_share_one_base_cache(tmp_path):
    rng = np.random.default_rng(0)
    source = _waveform_source(
        rng.uniform(-1.0, 1.0, size=(4, 256, 1)),
        sample_rates=[16000] * 4,
        tag="shared_cache",
    )
    kwargs: dict[str, Any] = {
        "corruption_types": ["clipping", "low_pass"],
        "severity": 3,
        "loader_options": _eval_opts(batch_size=2),
    }
    spec = _IdentityAudioSpec(time_dim=256)

    uncached = create_audio_corruption_datasets(source, spec, **kwargs)
    cached = create_audio_corruption_datasets(
        source,
        spec,
        cache=CachePolicy(tmp_path / "c", max_bytes=10**7, max_examples=100),
        **kwargs,
    )

    descriptors = [bundle.config.to_dict()["cache"] for bundle in cached]
    assert [d["cutpoint"] for d in descriptors] == ["host_preprocessed"] * 2
    assert descriptors[0]["fingerprint"] == descriptors[1]["fingerprint"]
    for bundle_u, bundle_c in zip(uncached, cached, strict=True):
        with bundle_u.iter_host() as it_u, bundle_c.iter_host() as it_c:
            for bu, bc in zip(it_u, it_c, strict=True):
                np.testing.assert_array_equal(bu[WAVEFORM], bc[WAVEFORM])


@pytest.mark.parametrize("cutpoint", ["host_ready", "device_frontend"])
def test_waveform_corruptions_reject_corruption_dependent_cache_cutpoint(
    tmp_path, cutpoint
):
    with pytest.raises(ValueError, match="corruption-independent base cache"):
        create_audio_corruption_datasets(
            _base_source(2),
            _CountingFrontendSpec(scale=1.0, time_dim=32),
            corruption_types="clipping",
            severity=1,
            loader_options=_eval_opts(batch_size=2),
            cache=CachePolicy(
                tmp_path / "c", cutpoint=cutpoint, max_bytes=10**7, max_examples=100
            ),
        )


def test_audio_corruption_finalizer_applies_metadata_sidecar_and_padding(tmp_path):
    sidecar_path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=sidecar_path)
    bundle = create_audio_corruption_datasets(
        _base_source(3),
        _IdentityAudioSpec(time_dim=32),
        corruption_types="identity",
        severity=1,
        loader_options=_eval_opts(batch_size=2, metadata_mode="numeric_only"),
        sidecar=sidecar,
    )

    with bundle.iter_ready() as it:
        batches = list(it)
    final = batches[-1]
    assert "clip_id" not in final[METADATA]
    assert "corruption" not in final[METADATA]
    assert "quality" in final[METADATA]
    np.testing.assert_array_equal(np.asarray(final["padding_mask"]), [True, False])

    loaded_sidecar = MetadataSidecar.read_jsonl(str(sidecar_path))
    assert loaded_sidecar.records[0]["clip_id"] == "clip-0"
    assert "corruption" not in loaded_sidecar.records[0]
    views = [
        metadata
        for (source_id, _view_id), metadata in loaded_sidecar.view_records.items()
        if source_id == 0
    ]
    assert len(views) == 1
    assert views[0]["corruption"] == "identity"


def test_audio_corruption_sidecar_keeps_distinct_views_of_same_source(tmp_path):
    sidecar_path = tmp_path / "metadata.jsonl"
    sidecar = MetadataSidecar(path=sidecar_path)
    bundles = create_audio_corruption_datasets(
        _base_source(2),
        _IdentityAudioSpec(time_dim=32),
        corruption_types=["identity", "clipping"],
        severity=1,
        loader_options=_eval_opts(batch_size=2, metadata_mode="numeric_only"),
        sidecar=sidecar,
    )
    batches = []
    for bundle in bundles:
        with bundle.iter_host(metadata_mode="numeric_only") as it:
            batches.append(next(it))
    first_view = int(batches[0][METADATA]["view_id"][0])
    second_view = int(batches[1][METADATA]["view_id"][0])
    assert first_view != second_view

    loaded_sidecar = MetadataSidecar.read_jsonl(str(sidecar_path))
    assert loaded_sidecar.view_records[(0, first_view)]["corruption"] == "identity"
    assert loaded_sidecar.view_records[(0, second_view)]["corruption"] == "clipping"
    assert loaded_sidecar.records[0]["clip_id"] == "clip-0"


def test_spectrogram_corruption_runs_after_one_frontend_pass(tmp_path):
    spec = _CountingFrontendSpec(scale=2.0, time_dim=32)
    bundles = create_audio_corruption_datasets(
        _base_source(2),
        spec,
        corruption_types=["identity", "clipping"],
        severity=1,
        loader_options=_eval_opts(batch_size=2),
        corruption_domain="spectrogram",
        cache_dir=tmp_path,
    )

    assert len(bundles) == 2
    assert len(spec.calls) == 1
    store_provenance = get_source_provenance(bundles[0]._source)
    for bundle in bundles:
        recorded = bundle.config.to_dict()["source"]
        assert recorded["provenance"] == store_provenance.mode == "verified"
        assert recorded["source_digest"] == store_provenance.digest
        assert recorded["source_digest"] != _base_source(2).source_digest()
        assert recorded["descriptors"][0]["kind"] == "InMemoryRecordSource"
    assert len(bundles[0].device_transform.ops) == 0
    assert len(bundles[1].device_transform.ops) == 0

    with bundles[0].iter_ready() as it0:
        b0 = next(it0)
    with bundles[1].iter_ready() as it1:
        b1 = next(it1)
    np.testing.assert_allclose(np.asarray(b0[FEATURES]), 2.0)
    np.testing.assert_allclose(np.asarray(b1[FEATURES]), 0.95)
    assert len(spec.calls) == 1


def test_spectrogram_corruption_spec_rejects_unsupported_start_cutpoints(tmp_path):
    (bundle,) = create_audio_corruption_datasets(
        _base_source(2),
        _CountingFrontendSpec(scale=2.0, time_dim=32),
        corruption_types=["clipping"],
        severity=1,
        loader_options=_eval_opts(batch_size=2),
        corruption_domain="spectrogram",
        cache_dir=tmp_path,
    )

    assert bundle.spec.compile("eval", start_cutpoint="host_ready").host.augment == ()
    for cutpoint in ("host_preprocessed", "device_frontend", "unknown"):
        with pytest.raises(ValueError, match="start_cutpoint"):
            bundle.spec.compile("eval", start_cutpoint=cutpoint)


@pytest.mark.parametrize(
    "cutpoint", ["host_preprocessed", "host_ready", "device_frontend"]
)
def test_spectrogram_corruptions_reject_explicit_cache_cutpoint(tmp_path, cutpoint):
    cache_path = tmp_path / "c"
    with pytest.raises(ValueError, match="cutpoint='auto'"):
        create_audio_corruption_datasets(
            _base_source(2),
            _CountingFrontendSpec(scale=2.0, time_dim=32),
            corruption_types="clipping",
            severity=1,
            loader_options=_eval_opts(batch_size=2),
            corruption_domain="spectrogram",
            cache=CachePolicy(
                cache_path, cutpoint=cutpoint, max_bytes=10**7, max_examples=100
            ),
        )
    assert not cache_path.exists()


@pytest.mark.parametrize("cache_arg", ["cache", "cache_dir"])
def test_spectrogram_corruption_missing_cache_parent_raises_invalid_path(
    tmp_path, cache_arg
):
    missing_parent = tmp_path / "missing"
    cache_kwargs: dict[str, Any] = (
        {"cache": CachePolicy(missing_parent / "c", max_bytes=10**7, max_examples=100)}
        if cache_arg == "cache"
        else {"cache_dir": missing_parent}
    )
    spec = _CountingFrontendSpec(scale=2.0, time_dim=32)

    with pytest.raises(CacheError) as exc_info:
        create_audio_corruption_datasets(
            _base_source(2),
            spec,
            corruption_types="clipping",
            severity=1,
            loader_options=_eval_opts(batch_size=2),
            corruption_domain="spectrogram",
            **cache_kwargs,
        )
    assert exc_info.value.code == "invalid_path"
    assert len(spec.calls) == 0
    assert not missing_parent.exists()


@pytest.mark.parametrize("feature_shape", [(None, 1, 4, 32), (None, 32, 4, 1, 1)])
def test_spectrogram_corruption_rejects_rank_incompatible_operator_before_frontend(
    tmp_path, feature_shape
):
    spec = _CountingFrontendSpec(scale=2.0, feature_shape=feature_shape)
    example_rank = len(feature_shape) - 1

    with pytest.raises(
        ValueError, match=rf"low_pass.*rank <= 2.*'features'.*rank {example_rank}"
    ):
        create_audio_corruption_datasets(
            _base_source(2),
            spec,
            corruption_types=["clipping", "low_pass"],
            severity=1,
            loader_options=_eval_opts(batch_size=2),
            corruption_domain="spectrogram",
            cache_dir=tmp_path,
        )
    assert len(spec.calls) == 0
    assert not (tmp_path / "spectrogram_base").exists()

    wrapped = CorruptedSpectrogramSpec(
        base_spec=spec, corruption_name="low_pass", severity=1
    )
    with pytest.raises(ValueError, match=rf"low_pass.*rank {example_rank}"):
        wrapped.compile("eval")
    rank_agnostic = CorruptedSpectrogramSpec(
        base_spec=spec, corruption_name="clipping", severity=1
    )
    assert rank_agnostic.compile("eval").device_schema[FEATURES] == ArraySpec(
        feature_shape, "float32"
    )


def test_spectrogram_corruption_requires_output_key_in_device_schema(tmp_path):
    with pytest.raises(ValueError, match="'features'"):
        create_audio_corruption_datasets(
            _base_source(2),
            _IdentityAudioSpec(time_dim=32),
            corruption_types="clipping",
            severity=1,
            loader_options=_eval_opts(batch_size=2),
            corruption_domain="spectrogram",
            cache_dir=tmp_path,
        )
    assert not (tmp_path / "spectrogram_base").exists()


def test_spectrogram_corruption_validation_guards(tmp_path):
    src = _base_source(2)
    spec = _CountingFrontendSpec(scale=2.0, time_dim=32)

    with pytest.raises(ValueError, match="mode == 'eval'"):
        create_audio_corruption_datasets(
            src,
            spec,
            corruption_types="clipping",
            loader_options=LoaderOptions(global_batch_size=2, mode="train"),
            corruption_domain="spectrogram",
            cache_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="process_count == 1"):
        create_audio_corruption_datasets(
            src,
            spec,
            corruption_types="clipping",
            loader_options=_eval_opts(batch_size=2),
            topology=TopologySpec(
                process_index=0, process_count=2, local_device_count=1
            ),
            corruption_domain="spectrogram",
            cache_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="exactly one of"):
        create_audio_corruption_datasets(
            src,
            spec,
            corruption_types="clipping",
            loader_options=_eval_opts(batch_size=2),
            corruption_domain="spectrogram",
        )

    with pytest.raises(ValueError, match="exactly one of"):
        create_audio_corruption_datasets(
            src,
            spec,
            corruption_types="clipping",
            loader_options=_eval_opts(batch_size=2),
            corruption_domain="spectrogram",
            cache=CachePolicy(tmp_path / "c", max_bytes=10**7, max_examples=100),
            cache_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="raw_waveform"):
        create_audio_corruption_datasets(
            src,
            AudioPreset.from_preset("audio_default_16k_waveform"),
            corruption_types="clipping",
            loader_options=_eval_opts(batch_size=2),
            corruption_domain="spectrogram",
            cache_dir=tmp_path,
        )

    # Spectrogram corruptions run after the frontend, which a host-side wrapper cannot do.
    with pytest.raises(ValueError, match="create_audio_corruption_datasets"):
        CorruptedAudioSpec(
            base_spec=spec,
            corruption_name="clipping",
            severity=3,
            corruption_domain="spectrogram",
        )


def test_waveform_corruption_uses_each_samples_rate_without_mutating_config(
    echo_sample_rate_corruption,
):
    config = {"custom_option": "kept"}
    source = _waveform_source(
        np.ones((2, 8, 1)),
        sample_rates=[16000, 44100],
        tag="per_sample_sr",
    )

    corrupted = create_audio_corruption_datasets(
        source,
        _IdentityAudioSpec(time_dim=8),
        corruption_types=echo_sample_rate_corruption,
        severity=1,
        loader_options=_eval_opts(batch_size=2),
        corruption_configs={echo_sample_rate_corruption: config},
    )

    with corrupted.iter_ready() as it:
        batch = next(it)
    np.testing.assert_array_equal(np.asarray(batch[WAVEFORM])[:, 0, 0], [16000, 44100])
    assert config == {"custom_option": "kept"}


def test_waveform_corruption_preserves_explicit_sample_rate_override(
    echo_sample_rate_corruption,
):
    config = {"sample_rate": 8000}
    source = _waveform_source(
        np.ones((1, 8, 1)), sample_rates=[16000], tag="sr_override"
    )

    corrupted = create_audio_corruption_datasets(
        source,
        _IdentityAudioSpec(time_dim=8),
        corruption_types=echo_sample_rate_corruption,
        severity=1,
        loader_options=_eval_opts(batch_size=1),
        corruption_configs={echo_sample_rate_corruption: config},
    )

    with corrupted.iter_ready() as it:
        batch = next(it)
    np.testing.assert_array_equal(np.asarray(batch[WAVEFORM])[:, 0, 0], [8000])
    assert config == {"sample_rate": 8000}


def test_waveform_corruption_requires_sample_rate():
    source = _waveform_source(np.ones((1, 8, 1)), sample_rates=None, tag="missing_sr")
    bundle = create_audio_corruption_datasets(
        source,
        _IdentityAudioSpec(time_dim=8),
        corruption_types="identity",
        severity=1,
        loader_options=_eval_opts(batch_size=1),
    )

    with pytest.raises(
        (ValueError, HostWorkerError), match="waveform.*sample key 'sample_rate'"
    ):
        with bundle.iter_host() as it:
            next(it)


@pytest.mark.parametrize("sample_rate", [16000, 32000])
def test_dataset_low_pass_uses_physical_frequency_axis(sample_rate):
    sample_count = 4096
    time = np.arange(sample_count, dtype=np.float32) / sample_rate
    waveform = np.sin(2.0 * np.pi * 3000.0 * time)[None, :, None]
    source = _waveform_source(
        waveform, sample_rates=[sample_rate], tag=f"lp_{sample_rate}"
    )

    corrupted = create_audio_corruption_datasets(
        source,
        _IdentityAudioSpec(time_dim=sample_count),
        corruption_types="low_pass",
        severity=4,
        loader_options=_eval_opts(batch_size=1),
    )

    with corrupted.iter_ready() as it:
        output = np.asarray(next(it)[WAVEFORM])
    assert float(np.sqrt(np.mean(np.square(output)))) > 0.6


def test_dataset_packet_gap_uses_44100_hz_duration():
    source = _waveform_source(
        np.ones((1, 4410, 1)), sample_rates=[44100], tag="gap_44k"
    )

    corrupted = create_audio_corruption_datasets(
        source,
        _IdentityAudioSpec(time_dim=4410),
        corruption_types="packet_dropout_gaps",
        severity=1,
        loader_options=_eval_opts(batch_size=1, seed=7),
        corruption_configs={
            "packet_dropout_gaps": {"probability": 0.0, "gap_ms": 10.0}
        },
    )

    with corrupted.iter_ready() as it:
        output = np.asarray(next(it)[WAVEFORM])
    assert int(np.sum(output == 0.0)) == 441


def test_spectrogram_corruption_does_not_receive_waveform_sample_rate(
    tmp_path, echo_sample_rate_corruption
):
    source = _waveform_source(
        np.ones((1, 8, 1)), sample_rates=[16000], tag="spec_no_sr"
    )
    corrupted = create_audio_corruption_datasets(
        source,
        _CountingFrontendSpec(scale=1.0, time_dim=8),
        corruption_types=echo_sample_rate_corruption,
        severity=1,
        loader_options=_eval_opts(batch_size=1),
        corruption_domain="spectrogram",
        cache_dir=tmp_path,
    )

    with corrupted.iter_ready() as it:
        output = np.asarray(next(it)[FEATURES])
    np.testing.assert_array_equal(output[:, 0, 0], [-1])


def test_create_audio_corruption_datasets_versions_and_cross_modal_dispatch(tmp_path):
    name = f"unit_ds_versioned_{uuid4().hex}"

    @register_audio_corruption(name, version="1.0.0", uses_randomness=False)
    def _v1(audio_or_features, severity, seed, config=None):
        del severity, seed, config
        return np.full_like(audio_or_features, 1.0, dtype=np.float32)

    @register_audio_corruption(name, version="2.0.0", uses_randomness=False)
    def _v2(audio_or_features, severity, seed, config=None):
        del severity, seed, config
        return np.full_like(audio_or_features, 2.0, dtype=np.float32)

    try:
        source = _base_source(2)
        spec = _IdentityAudioSpec(time_dim=32)

        sidecar_path = tmp_path / "versioned_views.jsonl"
        sidecar = MetadataSidecar(path=sidecar_path)
        default_bundle = create_audio_corruption_datasets(
            source,
            spec,
            corruption_types=name,
            severity=1,
            loader_options=_eval_opts(batch_size=2),
            sidecar=sidecar,
        )
        v1_bundle = create_corruption_datasets(
            "acoustic",
            source,
            spec,
            corruption_types=name,
            severity=1,
            loader_options=_eval_opts(batch_size=2),
            corruption_versions={name: "1.0.0"},
            sidecar=sidecar,
        )

        assert default_bundle.spec.preset_hash() != v1_bundle.spec.preset_hash()

        with default_bundle.iter_host(metadata_mode="numeric_only") as it_default:
            batch_default = next(it_default)
        with v1_bundle.iter_host(metadata_mode="numeric_only") as it_v1:
            batch_v1 = next(it_v1)

        np.testing.assert_allclose(np.asarray(batch_default[WAVEFORM]), 2.0)
        np.testing.assert_allclose(np.asarray(batch_v1[WAVEFORM]), 1.0)

        view_default = int(batch_default[METADATA]["view_id"][0])
        view_v1 = int(batch_v1[METADATA]["view_id"][0])
        assert view_default != view_v1

        reloaded = MetadataSidecar.read_jsonl(str(sidecar_path))
        assert reloaded.view_records[(0, view_default)]["version"] == "2.0.0"
        assert reloaded.view_records[(0, view_v1)]["version"] == "1.0.0"

        # Spectrogram domain honors corruption_versions too.
        (tmp_path / "spec_cache").mkdir()
        spec_v1 = create_audio_corruption_datasets(
            source,
            _CountingFrontendSpec(scale=3.0, time_dim=32),
            corruption_types=name,
            severity=1,
            loader_options=_eval_opts(batch_size=2),
            corruption_domain="spectrogram",
            corruption_versions={name: "1.0.0"},
            cache_dir=tmp_path / "spec_cache",
        )
        with spec_v1.iter_ready() as it_spec:
            spec_batch = next(it_spec)
        np.testing.assert_allclose(np.asarray(spec_batch[FEATURES]), 1.0)

        with pytest.raises(ValueError, match=f"{name}@9.9.9"):
            create_audio_corruption_datasets(
                source,
                spec,
                corruption_types=name,
                severity=1,
                loader_options=_eval_opts(batch_size=2),
                corruption_versions={name: "9.9.9"},
            )

        with pytest.raises(TypeError, match="corruption_versions"):
            create_audio_corruption_datasets(
                source,
                spec,
                corruption_types=name,
                severity=1,
                loader_options=_eval_opts(batch_size=2),
                corruption_versions=["2.0.0"],  # type: ignore[arg-type]
            )
    finally:
        _unregister_audio_corruption(name)
