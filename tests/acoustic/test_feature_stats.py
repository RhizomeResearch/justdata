from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from justdata.acoustic.dcase2025 import SplitLeakageError
from justdata.acoustic.presets import dcase2025_task1_efficientat_32k_1s
from justdata.acoustic.stats import (
    compute_feature_stats as acoustic_compute_feature_stats,
)
from justdata.core import stats as core_stats
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import load
from justdata.jax.stats import compute_feature_stats as jax_compute_feature_stats
from loader_harness import InMemoryRecordSource, SyntheticV2Spec


@dataclass(frozen=True)
class _DcaseSplitSource(InMemoryRecordSource):
    """Synthetic source describing itself as one DCASE 2025 Task 1 split."""

    split: str = "dev_train_25"

    def describe_source(self) -> dict[str, Any]:
        return {"kind": "dcase2025_task1", "split": self.split}


def _stats_source() -> InMemoryRecordSource:
    return InMemoryRecordSource(
        records=(
            {
                "features": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                "label": np.int32(0),
                "metadata": {
                    "example_id": "rec-0",
                    "device": "A",
                    "site": "city",
                    "quality": np.float32(1.0),
                },
            },
            {
                "features": np.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
                "label": np.int32(1),
                "metadata": {
                    "example_id": "rec-1",
                    "device": "B",
                    "site": "city",
                    "quality": np.float32(2.0),
                },
            },
        ),
        name="synthetic_stats",
    )


def _eval_bundle(
    source: InMemoryRecordSource,
    *,
    feature_shape: tuple[int, ...] = (2, 2),
    global_batch_size: int = 2,
    mode: str = "eval",
    topology: TopologySpec | None = None,
):
    return load(
        source,
        SyntheticV2Spec(feature_shape=feature_shape),
        loader_options=LoaderOptions(
            mode=mode,  # type: ignore[arg-type]
            global_batch_size=global_batch_size,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="numeric_only",
        ),
        topology=topology,
    )


def test_compute_feature_stats_grouped_by_device_and_ignores_padding():
    # global_batch_size=3 creates one sentinel padded row that must be excluded.
    bundle = _eval_bundle(_stats_source(), global_batch_size=3)

    stats = jax_compute_feature_stats(
        bundle, feature_key="features", axes=("time",), groupby="device"
    )

    assert set(stats) == {"A", "B"}
    np.testing.assert_allclose(stats["A"]["mean"], [2.0, 3.0])
    np.testing.assert_allclose(stats["A"]["std"], [1.0, 1.0])
    assert stats["A"]["count"] == 2
    np.testing.assert_allclose(stats["B"]["mean"], [6.0, 7.0])
    np.testing.assert_allclose(stats["B"]["std"], [1.0, 1.0])
    assert stats["B"]["count"] == 2


def test_compute_feature_stats_preserves_multiple_string_grouping_keys():
    bundle = _eval_bundle(_stats_source(), global_batch_size=2)

    stats = jax_compute_feature_stats(
        bundle, feature_key="features", axes=("time",), groupby=["device", "site"]
    )

    assert set(stats) == {("A", "city"), ("B", "city")}


def test_compute_feature_stats_is_deterministic_and_enforces_eval_single_host():
    bundle = _eval_bundle(_stats_source(), global_batch_size=2)
    first = jax_compute_feature_stats(
        bundle, feature_key="features", axes=("time",), groupby="device"
    )
    second = jax_compute_feature_stats(
        bundle, feature_key="features", axes=("time",), groupby="device"
    )

    for key in ("A", "B"):
        np.testing.assert_array_equal(first[key]["mean"], second[key]["mean"])
        np.testing.assert_array_equal(first[key]["std"], second[key]["std"])

    train_bundle = _eval_bundle(_stats_source(), mode="train")
    with pytest.raises(ValueError, match="eval"):
        jax_compute_feature_stats(train_bundle, feature_key="features", axes=("time",))

    multi_host = _eval_bundle(
        _stats_source(),
        topology=TopologySpec(
            process_index=0,
            process_count=2,
            local_device_count=1,
        ),
    )
    with pytest.raises(ValueError, match="single-host"):
        jax_compute_feature_stats(multi_host, feature_key="features", axes=("time",))


@pytest.mark.parametrize(
    ("features", "axes"),
    [
        (np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5), (0, 2, 3)),
        (np.arange(2 * 6 * 4).reshape(2, 6, 4), ("time",)),
        (np.arange(2 * 3 * 4).reshape(2, 3, 4), ("time", "channel")),
        (np.arange(2 * 3 * 4).reshape(2, 3, 4), (-2, -1)),
        (np.arange(2 * 3).reshape(2, 3), ()),
    ],
)
def test_welford_accumulator_matches_population_moments(features, axes):
    features_f64 = features.astype(np.float64)
    reduce_axes = core_stats.resolve_batch_axes(axes, features_f64.ndim)
    expected_mean = np.mean(features_f64, axis=reduce_axes, dtype=np.float64)
    expected_std = np.std(features_f64, axis=reduce_axes, dtype=np.float64)

    stats = core_stats.accumulate_batch_stats(
        [features_f64], axes=axes, feature_key="inputs"
    )["all"]

    np.testing.assert_allclose(stats["mean"], expected_mean, rtol=1e-6)
    np.testing.assert_allclose(stats["std"], expected_std, rtol=1e-6)
    assert stats["count"] == int(
        np.prod([features_f64.shape[axis] for axis in reduce_axes])
    )
    assert stats["axes"] == axes
    assert stats["feature_key"] == "inputs"
    assert stats["mean"].dtype == np.float32
    assert stats["std"].dtype == np.float32


@pytest.mark.parametrize(
    "features",
    [
        np.full((8, 2), 7.0),
        np.array([[3.0, 4.0]]),
        1e6 + np.array([[-0.25, 0.5], [0.0, -0.5], [0.25, 0.0]]),
    ],
)
def test_welford_accumulator_is_chunk_invariant(features):
    combined = core_stats.accumulate_batch_stats([features], axes=(0,))["all"]
    chunked = core_stats.accumulate_batch_stats(
        [row[None, :] for row in features], axes=(0,)
    )["all"]

    np.testing.assert_allclose(chunked["mean"], combined["mean"])
    np.testing.assert_allclose(chunked["std"], combined["std"])
    np.testing.assert_allclose(
        combined["mean"], np.mean(features, axis=0, dtype=np.float64)
    )
    np.testing.assert_allclose(
        combined["std"], np.std(features, axis=0, dtype=np.float64)
    )
    assert chunked["count"] == combined["count"] == len(features)


def test_welford_accumulator_handles_empty_chunks_and_merge():
    stats = core_stats.accumulate_batch_stats(
        [np.empty((0, 2)), np.array([[1.0, 3.0]])], axes=(0,)
    )["all"]

    np.testing.assert_allclose(stats["mean"], [1.0, 3.0])
    np.testing.assert_allclose(stats["std"], [0.0, 0.0])
    assert stats["count"] == 1

    left = core_stats.WelfordAccumulator(axes=(0,))
    right = core_stats.WelfordAccumulator(axes=(0,))
    left.update(np.array([[1.0, 2.0], [3.0, 4.0]]))
    right.update(np.array([[5.0, 6.0], [7.0, 8.0]]))
    left.merge(right)
    merged = left.finalize()
    np.testing.assert_allclose(merged["mean"], [4.0, 5.0])
    np.testing.assert_allclose(merged["std"], np.sqrt([5.0, 5.0]))
    assert merged["count"] == 4


@pytest.mark.parametrize(
    "layout", ["contiguous", "strided", "fortran", "empty", "constant"]
)
def test_statistics_exact_parity_and_input_ownership(monkeypatch, layout):
    features = np.random.default_rng(12).normal(size=(60, 8)) + 1e6
    if layout == "strided":
        features = features[::3, ::2]
    elif layout == "fortran":
        features = np.asfortranarray(features)
    elif layout == "empty":
        features = features[:0]
    elif layout == "constant":
        features.fill(7.0)
    before = features.tobytes()
    features.flags.writeable = False

    def reference(observations):
        count = int(observations.shape[0])
        if count == 0:
            return 0, None, None
        mean = np.mean(observations, axis=0, dtype=np.float64)
        centered = observations - mean
        m2 = np.sum(centered * centered, axis=0, dtype=np.float64)
        return count, mean, m2

    chunks = [features[:30], features[30:]]
    result = core_stats.accumulate_batch_stats(chunks, axes=(0,))["all"]
    with monkeypatch.context() as patch:
        patch.setattr(core_stats, "_partial_state", reference)
        expected = core_stats.accumulate_batch_stats(chunks, axes=(0,))["all"]
    for key in ("mean", "std"):
        assert result[key].tobytes() == expected[key].tobytes()
    assert result["count"] == expected["count"]
    assert features.tobytes() == before


def test_acoustic_compute_feature_stats_device_frontend_cutpoint_and_split_guard():
    wf_a = np.linspace(-0.5, 0.5, 32000, dtype=np.float32)
    wf_b = np.linspace(0.5, -0.5, 32000, dtype=np.float32) * np.float32(0.5)
    source = _DcaseSplitSource(
        records=(
            {
                "waveform": wf_a,
                "sample_rate": np.int32(32000),
                "label": np.int64(0),
                "metadata": {"example_id": "a0", "device": "a"},
            },
            {
                "waveform": wf_b,
                "sample_rate": np.int32(32000),
                "label": np.int64(1),
                "metadata": {"example_id": "b0", "device": "b"},
            },
        ),
        name="dcase_stats",
    )
    spec = dcase2025_task1_efficientat_32k_1s()

    train_split_bundle = load(
        source,
        spec,
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=2,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="numeric_only",
        ),
    )
    stats = acoustic_compute_feature_stats(train_split_bundle)

    assert set(stats) == {"a", "b"}
    # At cutpoint='device_frontend', features have canonical [B, T, F, C] -> reducing time yields [F, C].
    assert stats["a"]["mean"].shape == (128, 1)
    assert stats["a"]["std"].shape == (128, 1)
    assert stats["a"]["mean"].dtype == np.float32
    assert np.all(np.isfinite(stats["a"]["mean"]))
    assert np.all(np.isfinite(stats["b"]["mean"]))

    test_split_bundle = load(
        replace(source, split="dev_test"),
        spec,
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=2,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="numeric_only",
        ),
    )
    with pytest.raises(SplitLeakageError):
        acoustic_compute_feature_stats(test_split_bundle)

    overridden = acoustic_compute_feature_stats(test_split_bundle, allow_override=True)
    assert set(overridden) == {"a", "b"}
