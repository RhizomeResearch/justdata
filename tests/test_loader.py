"""Vision loader, Mini-C / corruption dataset builders, caching, pre_filter, and multi-crop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import justdata
from justdata.core.cache import CachePolicy
from justdata.core.filters import filter_by_metadata
from justdata.core.specs import LoaderOptions, TopologySpec
from justdata.jax.loader import PipelineBundle
import justdata.vision  # noqa: F401
from justdata.vision.minic import _LEGACY_MINIC_VERSIONS, create_minic_datasets
from justdata.vision.specs import EvalViewConfig, VisionClassificationSpec
from loader_harness import InMemoryRecordSource


def _v2_vision_record_source(num_examples: int = 10) -> InMemoryRecordSource:
    records = []
    for idx in range(num_examples):
        img = (
            ((np.arange(32 * 32 * 3, dtype=np.int32) + idx * 29) % 256)
            .astype(np.uint8)
            .reshape(32, 32, 3)
        )
        records.append(
            {
                "image": img,
                "label": np.int64(idx % 5),
                "metadata": {
                    "example_id": f"loader-rec-{idx:03d}",
                    "group": "keep" if idx % 2 == 0 else "drop",
                    "score": np.int32(idx),
                },
            }
        )
    return InMemoryRecordSource(records=tuple(records), name="v2_vision_loader")


def test_v2_load_vision_classification_train_eval_and_worker_invariance() -> None:
    source = _v2_vision_record_source(10)
    spec = VisionClassificationSpec(
        image_size=24,
        val_resize_size=None,
        crop_type="random_resized",
        augment_type="none",
        num_classes=5,
        permute_image=True,
    )
    topo = TopologySpec()

    # Eval mode: partial batch padding_mask & exact worker invariance.
    eval_0 = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="eval", seed=7, num_workers=0
        ),
        topology=topo,
    )
    eval_2 = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="eval", seed=7, num_workers=2
        ),
        topology=topo,
    )
    assert eval_0.cardinality == 3
    with eval_0.iter_host() as h0, eval_2.iter_host() as h2:
        for hb0, hb2 in zip(h0, h2, strict=True):
            np.testing.assert_array_equal(hb0["image"], hb2["image"])
            np.testing.assert_array_equal(hb0["label"], hb2["label"])

    with eval_0.iter_ready(prefetch=1) as it0, eval_2.iter_ready(prefetch=1) as it2:
        batches_0 = list(it0)
        batches_2 = list(it2)
    assert len(batches_0) == 3
    assert batches_0[0]["image"].shape == (4, 3, 24, 24)
    np.testing.assert_array_equal(
        np.asarray(batches_0[-1]["padding_mask"]), [True, True, False, False]
    )
    for b0, b2 in zip(batches_0, batches_2, strict=True):
        np.testing.assert_allclose(
            np.asarray(b0["image"]), np.asarray(b2["image"]), atol=1e-6
        )
        np.testing.assert_array_equal(np.asarray(b0["label"]), np.asarray(b2["label"]))

    # Train mode: seeded reproducibility.
    train_a = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="train", seed=42, num_workers=0
        ),
        topology=topo,
    )
    train_b = justdata.load(
        source,
        None,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=4, mode="train", seed=42, num_workers=0
        ),
        topology=topo,
    )
    with train_a.iter_ready(prefetch=1) as ita, train_b.iter_ready(prefetch=1) as itb:
        for ba, bb in zip(ita, itb, strict=True):
            np.testing.assert_array_equal(
                np.asarray(ba["image"]), np.asarray(bb["image"])
            )


def test_v2_create_minic_datasets_single_sequence_versions_and_workers() -> None:
    assert _LEGACY_MINIC_VERSIONS == {
        "blur": "2.0.0",
        "digital": "2.0.0",
        "noise": "2.0.0",
        "weather": "2.0.0",
    }

    source = _v2_vision_record_source(6)
    spec = VisionClassificationSpec(
        image_size=24,
        val_resize_size=None,
        num_classes=5,
        normalize_image=False,
        permute_image=True,
    )
    topo = TopologySpec()
    opts_0 = LoaderOptions(global_batch_size=4, mode="eval", seed=19, num_workers=0)
    opts_2 = LoaderOptions(global_batch_size=4, mode="eval", seed=19, num_workers=2)
    opts_alt = LoaderOptions(global_batch_size=4, mode="eval", seed=20, num_workers=0)

    # String -> single PipelineBundle; Sequence -> list[PipelineBundle].
    single = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types="noise",
        severity=3,
        loader_options=opts_0,
        topology=topo,
    )
    assert isinstance(single, PipelineBundle)
    assert single.config.to_dict()["pipeline"]["spec"]["corruption_version"] == "2.0.0"

    bundles = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types=["noise", "gaussian_noise", "blur", "haze"],
        severity=2,
        corruption_versions={"gaussian_noise": "2.0.0"},
        loader_options=opts_0,
        topology=topo,
    )
    assert isinstance(bundles, list)
    assert len(bundles) == 4
    assert all(isinstance(b, PipelineBundle) for b in bundles)

    # Worker-count invariance for stochastic corruption.
    single_w2 = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types="noise",
        severity=3,
        loader_options=opts_2,
        topology=topo,
    )
    single_alt = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types="noise",
        severity=3,
        loader_options=opts_alt,
        topology=topo,
    )
    with (
        single.iter_host() as it0,
        single_w2.iter_host() as it2,
        single_alt.iter_host() as ita,
    ):
        b0 = list(it0)
        b2 = list(it2)
        ba = list(ita)
    for x, y in zip(b0, b2, strict=True):
        np.testing.assert_array_equal(x["image"], y["image"])
    assert not np.array_equal(b0[0]["image"], ba[0]["image"])

    # Invalid severity and unknown version rejected upfront.
    with pytest.raises(ValueError, match="severity"):
        create_minic_datasets(
            source,
            None,
            spec,
            corruption_types="noise",
            severity=6,
            loader_options=opts_0,
            topology=topo,
        )
    with pytest.raises(ValueError, match="gaussian_noise@1.0.0"):
        create_minic_datasets(
            source,
            None,
            spec,
            corruption_types="gaussian_noise",
            severity=2,
            corruption_versions={"gaussian_noise": "1.0.0"},
            loader_options=opts_0,
            topology=topo,
        )


def test_v2_create_minic_datasets_cache_prefilter_and_multicrop(tmp_path: Path) -> None:
    source = _v2_vision_record_source(6)
    spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=None,
        num_classes=5,
        normalize_image=False,
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=3, num_workers=0)
    topo = TopologySpec()

    # Auto cutpoint picks host_preprocessed for stochastic noise and host_ready for blur.
    noise_cache = CachePolicy(
        tmp_path / "noise_auto",
        cutpoint="auto",
        max_bytes=64 * 1024 * 1024,
        max_examples=100,
    )
    noise_uncached = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types="noise",
        severity=2,
        loader_options=opts,
        topology=topo,
    )
    noise_cached = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types="noise",
        severity=2,
        loader_options=opts,
        topology=topo,
        cache=noise_cache,
    )
    assert noise_cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"
    with noise_uncached.iter_host() as it_u, noise_cached.iter_host() as it_c:
        for bu, bc in zip(it_u, it_c, strict=True):
            np.testing.assert_array_equal(bu["image"], bc["image"])

    blur_cache = CachePolicy(
        tmp_path / "blur_auto",
        cutpoint="auto",
        max_bytes=64 * 1024 * 1024,
        max_examples=100,
    )
    blur_cached = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types="blur",
        severity=2,
        loader_options=opts,
        topology=topo,
        cache=blur_cache,
    )
    assert blur_cached.config.to_dict()["cache"]["cutpoint"] == "host_preprocessed"

    # pre_filter selects only the 3 "keep" records.
    filtered = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types="digital",
        severity=2,
        loader_options=opts,
        topology=topo,
        pre_filter=filter_by_metadata(group="keep"),
    )
    assert filtered.cardinality == 2
    with filtered.iter_host() as it_f:
        valid_count = sum(int(np.sum(b["padding_mask"])) for b in it_f)
    assert valid_count == 3

    # Multi-crop EvalViewConfig works cleanly with corruptions.
    mc_spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=24,
        num_classes=5,
        normalize_image=False,
        eval_view_config=EvalViewConfig(mode="multi_crop", num_crops=5),
    )
    mc_bundle = create_minic_datasets(
        source,
        None,
        mc_spec,
        corruption_types="gaussian_noise",
        severity=2,
        loader_options=opts,
        topology=topo,
    )
    assert len(mc_bundle._plan.view_descriptors) == 5
    assert all(
        vd["corruption"] == "gaussian_noise" and vd["corruption_version"] == "2.0.0"
        for vd in mc_bundle._plan.view_descriptors
    )
    with mc_bundle.iter_ready(prefetch=1) as it_mc:
        batch = next(iter(it_mc))
    assert batch["image"].shape == (2, 5, 3, 16, 16)


def test_v2_create_minic_datasets_share_one_base_cache_across_corruptions(
    tmp_path: Path,
) -> None:
    source = _v2_vision_record_source(6)
    spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=None,
        num_classes=5,
        normalize_image=False,
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=3, num_workers=0)
    topo = TopologySpec()
    corruptions = ["blur", "haze"]

    uncached = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types=corruptions,
        severity=2,
        loader_options=opts,
        topology=topo,
    )
    cached = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types=corruptions,
        severity=2,
        loader_options=opts,
        topology=topo,
        cache=CachePolicy(
            tmp_path / "shared",
            max_bytes=64 * 1024 * 1024,
            max_examples=100,
        ),
    )

    assert len(cached) == 2
    descriptors = [bundle.config.to_dict()["cache"] for bundle in cached]
    assert [d["cutpoint"] for d in descriptors] == ["host_preprocessed"] * 2
    assert descriptors[0]["fingerprint"] == descriptors[1]["fingerprint"]
    for bundle_u, bundle_c in zip(uncached, cached, strict=True):
        with bundle_u.iter_host() as it_u, bundle_c.iter_host() as it_c:
            for bu, bc in zip(it_u, it_c, strict=True):
                np.testing.assert_array_equal(bu["image"], bc["image"])


@pytest.mark.parametrize("cutpoint", ["host_ready", "device_frontend"])
def test_v2_create_minic_datasets_rejects_corruption_dependent_cache_cutpoint(
    tmp_path: Path, cutpoint: str
) -> None:
    spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=None,
        num_classes=5,
        normalize_image=False,
    )
    with pytest.raises(ValueError, match="corruption-independent base cache"):
        create_minic_datasets(
            _v2_vision_record_source(2),
            None,
            spec,
            corruption_types="blur",
            severity=2,
            loader_options=LoaderOptions(
                global_batch_size=2, mode="eval", seed=3, num_workers=0
            ),
            topology=TopologySpec(),
            cache=CachePolicy(
                tmp_path / "c",
                cutpoint=cutpoint,
                max_bytes=64 * 1024 * 1024,
                max_examples=100,
            ),
        )


def test_v2_create_corruption_datasets_vision_dispatch() -> None:
    from justdata import create_corruption_datasets

    source = _v2_vision_record_source(4)
    spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=None,
        num_classes=5,
        normalize_image=False,
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=13, num_workers=0)
    topo = TopologySpec()

    via_root = create_corruption_datasets(
        "vision",
        source,
        None,
        spec,
        corruption_types="blur",
        severity=3,
        loader_options=opts,
        topology=topo,
    )
    via_minic = create_minic_datasets(
        source,
        None,
        spec,
        corruption_types="blur",
        severity=3,
        loader_options=opts,
        topology=topo,
    )
    assert isinstance(via_root, PipelineBundle)
    with via_root.iter_ready(prefetch=1) as ir, via_minic.iter_ready(prefetch=1) as im:
        for br, bm in zip(ir, im, strict=True):
            np.testing.assert_array_equal(
                np.asarray(br["image"]), np.asarray(bm["image"])
            )

    bundle_list = create_corruption_datasets(
        "vision",
        source,
        None,
        spec,
        corruption_types=["blur", "haze"],
        severity=2,
        loader_options=opts,
        topology=topo,
    )
    assert isinstance(bundle_list, list) and len(bundle_list) == 2

    with pytest.raises(ValueError, match="modality"):
        create_corruption_datasets(
            "invalid",  # type: ignore[arg-type]
            source,
            None,
            spec,
            corruption_types="blur",
            severity=2,
            loader_options=opts,
        )


def test_v2_vision_host_cache_survives_jax_version_bump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vision host-only caches (host_ready / host_preprocessed) are invariant to JAX version changes."""
    import justdata.jax.loader as loader_mod

    real_collect = loader_mod.collect_backend_versions
    jax_ver = {"value": "0.12.1"}

    def _patched_versions(extra=None) -> dict[str, str]:
        versions = real_collect(extra)
        versions["jax"] = jax_ver["value"]
        return dict(sorted(versions.items()))

    monkeypatch.setattr(loader_mod, "collect_backend_versions", _patched_versions)

    source = _v2_vision_record_source(4)
    spec = VisionClassificationSpec(
        image_size=16,
        val_resize_size=None,
        num_classes=5,
        normalize_image=False,
    )
    opts = LoaderOptions(global_batch_size=2, mode="eval", seed=3, num_workers=0)
    topo = TopologySpec()
    policy = CachePolicy(
        tmp_path / "vision_host_ready",
        cutpoint="auto",
        max_bytes=32 * 1024 * 1024,
        max_examples=100,
    )

    b1 = justdata.load(
        source, None, spec, loader_options=opts, topology=topo, cache=policy
    )
    assert b1.config.to_dict()["cache"]["cutpoint"] == "host_ready"

    jax_ver["value"] = "99.0.0"
    b2 = justdata.load(
        source, None, spec, loader_options=opts, topology=topo, cache=policy
    )
    assert (
        b1.config.to_dict()["cache"]["fingerprint"]
        == b2.config.to_dict()["cache"]["fingerprint"]
    )
