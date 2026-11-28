from unittest.mock import patch

import numpy as np
import pytest
import tensorflow as tf

from justdata.core.loader import fetch_ds, load_ds
from justdata.core.registry import get_pipeline
from justdata.vision.minic import create_minic_datasets
from loader_harness import identity, load_mocked


def _stage_functions(dataset, task, *, is_training, **kwargs):
    return get_pipeline(
        dataset=dataset,
        task=task,
        apply_presets=False,
        aug_kwargs={"image_size": 32},
        **kwargs,
    ).build(is_training=is_training)


def test_load_ds_classification(synthetic_classification_ds):
    preproc, aug, laug, postproc = _stage_functions(
        "cifar10",
        "classification",
        is_training=True,
        postproc_kwargs={"image_size": 32, "num_classes": 10},
    )

    ds, N = load_mocked(
        synthetic_classification_ds,
        dataset_type="train",
        batch_size=4,
        seed=42,
        preprocess_fn=preproc,
        augment_fn=aug,
        late_augment_fn=laug,
        postprocess_fn=postproc,
        num_classes=10,
        shuffle_buffer=10,
        cache_dataset=False,
        drop_remainder=False,
    )

    assert N == 5
    batch = next(iter(ds))
    assert "image" in batch
    assert "label" in batch
    assert batch["image"].shape == (4, 3, 32, 32)
    assert batch["image"].dtype == tf.float32


def test_load_ds_segmentation(synthetic_segmentation_ds):
    preproc, aug, laug, postproc = _stage_functions(
        "kitti_road",
        "segmentation",
        is_training=True,
        postproc_kwargs={"image_size": 32},
    )

    ds, N = load_mocked(
        synthetic_segmentation_ds,
        dataset_type="train",
        batch_size=4,
        seed=42,
        preprocess_fn=preproc,
        augment_fn=aug,
        late_augment_fn=laug,
        postprocess_fn=postproc,
        num_classes=None,
        shuffle_buffer=10,
        cache_dataset=False,
        drop_remainder=False,
    )

    assert N > 0
    batch = next(iter(ds))
    assert "image" in batch
    assert "mask" in batch
    assert batch["image"].dtype == tf.float32


def test_create_minic_datasets(synthetic_classification_ds):
    preproc, aug, laug, postproc = _stage_functions(
        "cifar10",
        "classification",
        is_training=False,
        postproc_kwargs={"image_size": 32, "num_classes": 10},
    )

    with patch(
        "justdata.core.loader.fetch_ds", return_value=synthetic_classification_ds
    ):
        ds_list, N = create_minic_datasets(
            corruption_types=["noise", "gaussian_noise"],
            severity=1,
            corruption_versions={"gaussian_noise": "1.0.0"},
            dataset_names_arg="mock",
            splits_arg="val",
            dataset_type="validation",
            batch_size=4,
            seed=42,
            preprocess_fn=preproc,
            augment_fn=aug,
            late_augment_fn=laug,
            postprocess_fn=postproc,
            num_classes=10,
            cache_dataset=False,
        )

        assert isinstance(ds_list, list)
        assert len(ds_list) == 2
        assert N == 5

        for name, ds in zip(
            ("noise", "gaussian_noise"),
            ds_list,
            strict=True,
        ):
            batch = next(iter(ds))
            assert "image" in batch
            assert "metadata" in batch
            assert "corruption" in batch["metadata"]
            assert "corruption_version" in batch["metadata"]
            assert "corruption_identity" in batch["metadata"]
            assert "corruption_identity_hash" in batch["metadata"]
            assert "severity" in batch["metadata"]
            assert "corruption_domain" in batch["metadata"]
            assert batch["metadata"]["corruption"].numpy()[0].decode() == name
            assert batch["metadata"]["corruption_version"].numpy()[0] == b"1.0.0"
            assert (
                batch["metadata"]["corruption_identity"]
                .numpy()[0]
                .decode()
                .startswith(f"{name}@1.0.0:sha256:")
            )
            assert batch["metadata"]["corruption_identity_hash"].dtype == tf.int64
            assert batch["metadata"]["corruption_domain"].numpy()[0] == b"image"
            assert batch["image"].shape == (4, 3, 32, 32)
            assert batch["image"].dtype == tf.float32


def test_source_filter_runs_before_adapter_and_regular_filter(monkeypatch):
    counters = {"adapter": 0, "preprocess": 0}
    raw_ds = tf.data.Dataset.from_tensor_slices(
        {
            "x": np.arange(4, dtype=np.int64),
            "keep": [False, True, True, False],
        }
    )

    def source_loader(dataset_name, splits, data_dir):
        del dataset_name, splits, data_dir
        return [raw_ds]

    def adapter(sample):
        def bump(value):
            counters["adapter"] += 1
            return value

        value = tf.py_function(bump, [sample["x"]], Tout=tf.int64)
        value.set_shape([])
        return {"x": value + 10}

    def preprocess(sample):
        def bump(value):
            counters["preprocess"] += 1
            return value

        value = tf.py_function(bump, [sample["x"]], Tout=tf.int64)
        value.set_shape([])
        return {"x": value * 2}

    monkeypatch.setattr(
        "justdata.core.loader.get_source_loader", lambda _name: source_loader
    )
    monkeypatch.setattr("justdata.core.loader.get_adapter", lambda _name: adapter)

    ds, _tools = load_ds(
        dataset_names_arg="mock",
        splits_arg="validation",
        dataset_type="validation",
        batch_size=2,
        seed=0,
        preprocess_fn=preprocess,
        augment_fn=identity,
        late_augment_fn=identity,
        postprocess_fn=identity,
        cache_dataset=True,
        return_raw_ds=True,
        source_filter_fn=lambda sample: sample["keep"],
        filter_fn=lambda sample: tf.equal(sample["x"], 22),
    )

    assert _iterate_x_twice(ds) == [[22], [22]]
    assert counters == {"adapter": 2, "preprocess": 2}


def test_fetch_ds_source_filter_is_optional(monkeypatch):
    raw_ds = tf.data.Dataset.from_tensor_slices({"x": [1, 2]})

    monkeypatch.setattr(
        "justdata.core.loader.get_source_loader",
        lambda _name: lambda _dataset, _splits, _data_dir: [raw_ds],
    )
    monkeypatch.setattr("justdata.core.loader.get_adapter", lambda _name: identity)

    ds = fetch_ds(["mock"], ["validation"])

    assert [int(sample["x"].numpy()) for sample in ds] == [1, 2]


def test_load_ds_applies_execution_controls():
    ds, n_batches = load_mocked(
        _range_dataset(4),
        map_parallel_calls=2,
        private_threadpool_size=3,
        max_intra_op_parallelism=1,
    )

    options = ds.options()

    assert n_batches == 2
    assert options.threading.private_threadpool_size == 3
    assert options.threading.max_intra_op_parallelism == 1
    np.testing.assert_array_equal(
        next(iter(ds))["x"].numpy(),
        [0, 1],
    )


@pytest.mark.parametrize(
    "keyword",
    [
        "map_parallel_calls",
        "private_threadpool_size",
        "max_intra_op_parallelism",
    ],
)
def test_load_ds_rejects_nonpositive_execution_controls(keyword):
    with pytest.raises(ValueError, match=keyword):
        load_mocked(_range_dataset(2), dataset_type="train", **{keyword: 0})


def _counting_postprocess(counter):
    def postprocess(sample, num_classes=None):
        del num_classes

        def bump(value):
            counter["calls"] += 1
            return value

        value = tf.py_function(bump, [sample["x"]], Tout=sample["x"].dtype)
        value.set_shape(sample["x"].shape)
        return sample | {"x": value * 2}

    return postprocess


def _range_dataset(size):
    return tf.data.Dataset.from_tensor_slices(
        {"x": np.arange(size, dtype=np.int64)}
    ).apply(tf.data.experimental.assert_cardinality(size))


def _counted_dataset(size, counter):
    def generate():
        for value in range(size):
            counter["source"] += 1
            yield {"x": np.int64(value)}

    return tf.data.Dataset.from_generator(
        generate,
        output_signature={"x": tf.TensorSpec([], tf.int64)},
    )


def _counting_preprocess(counter):
    def preprocess(sample):
        def bump(value):
            counter["preprocess"] += 1
            return value

        value = tf.py_function(bump, [sample["x"]], Tout=sample["x"].dtype)
        value.set_shape(sample["x"].shape)
        return sample | {"x": value * 2}

    return preprocess


def _load_counted_raw_dataset(counter, **kwargs):
    with patch(
        "justdata.core.loader.fetch_ds",
        return_value=_counted_dataset(3, counter),
    ) as fetch:
        ds, _tools = load_ds(
            dataset_names_arg="mock",
            splits_arg="validation",
            dataset_type="validation",
            batch_size=2,
            seed=0,
            preprocess_fn=_counting_preprocess(counter),
            augment_fn=identity,
            late_augment_fn=identity,
            postprocess_fn=identity,
            return_raw_ds=True,
            **kwargs,
        )
    return ds, fetch


def _iterate_x_twice(ds):
    return [[sample["x"].numpy().item() for sample in ds] for _ in range(2)]


def _snapshot_epoch(ds):
    batches = list(ds)
    return {
        key: np.concatenate([np.asarray(batch[key]) for batch in batches])
        for key in ("x", "augmentation", "late_augmentation")
    }


def test_finalize_epoch_reuses_preparation_and_rereads_uncached_source():
    counter = {"source": 0, "preprocess": 0, "build": 0}

    class CountingPipeline:
        kwargs = {}

        @staticmethod
        def build(is_training):
            assert is_training
            counter["build"] += 1
            return _counting_preprocess(counter), identity, identity, identity

    with patch(
        "justdata.core.loader.fetch_ds",
        return_value=_counted_dataset(3, counter),
    ) as fetch:
        raw_ds, tools = load_ds(
            dataset_names_arg="mock",
            splits_arg="train",
            dataset_type="train",
            batch_size=2,
            seed=0,
            pipeline=CountingPipeline(),
            shuffle_buffer=3,
            cache_dataset=False,
            deterministic=True,
            return_raw_ds=True,
        )

    for epoch_seed in (11, 12):
        epoch_ds, _n = tools["finalize_epoch"](raw_ds, seed=epoch_seed)
        list(epoch_ds)

    fetch.assert_called_once_with(
        ["mock"],
        ["train"],
        None,
        source_filter_fn=None,
        map_parallel_calls=None,
    )
    assert counter == {"source": 6, "preprocess": 6, "build": 1}


def test_finalize_epoch_is_addressable_reiterable_and_supports_numpy():
    def augment(sample, seed=None):
        return sample | {
            "augmentation": tf.random.stateless_uniform([], seed=seed),
        }

    def late_augment(batch, num_classes=None, seed=None):
        del num_classes
        value = tf.random.stateless_uniform([], seed=seed)
        return batch | {
            "late_augmentation": tf.fill(tf.shape(batch["x"]), value),
        }

    raw_ds, tools = load_mocked(
        _range_dataset(24),
        dataset_type="train",
        batch_size=4,
        augment_fn=augment,
        late_augment_fn=late_augment,
        shuffle_buffer=24,
        cache_dataset=False,
        deterministic=True,
        return_raw_ds=True,
    )

    partial_epoch, _n = tools["finalize_epoch"](raw_ds, seed=99)
    next(iter(partial_epoch))

    first_ds, n_batches = tools["finalize_epoch"](raw_ds, seed=23)
    first = _snapshot_epoch(first_ds)
    repeated_iteration = _snapshot_epoch(first_ds)
    different_ds, _n = tools["finalize_epoch"](raw_ds, seed=24)
    different = _snapshot_epoch(different_ds)
    repeated_ds, _n = tools["finalize_epoch"](raw_ds, seed=23)
    repeated_materialization = _snapshot_epoch(repeated_ds)

    assert n_batches == 6
    for key in first:
        np.testing.assert_array_equal(first[key], repeated_iteration[key])
        np.testing.assert_array_equal(first[key], repeated_materialization[key])
    assert sorted(first["x"].tolist()) == list(range(24))
    assert sorted(different["x"].tolist()) == list(range(24))
    assert not np.array_equal(first["x"], different["x"])
    assert not np.array_equal(first["augmentation"], different["augmentation"])
    assert not np.array_equal(
        first["late_augmentation"],
        different["late_augmentation"],
    )

    numpy_iterator, _n = tools["finalize_epoch"](
        raw_ds,
        seed=23,
        as_numpy=True,
    )
    numpy_snapshot = _snapshot_epoch(numpy_iterator)
    for key in first:
        np.testing.assert_array_equal(first[key], numpy_snapshot[key])
    assert list(numpy_iterator) == []


def test_seeded_training_load_is_reproducible_with_both_augmentation_stages():
    def augment(sample, seed=None):
        return sample | {"augmentation": tf.random.stateless_uniform([], seed=seed)}

    def late_augment(batch, num_classes=None, seed=None):
        del num_classes
        return batch | {
            "late_augmentation": tf.random.stateless_uniform(
                tf.shape(batch["x"]), seed=seed
            )
        }

    def epoch():
        ds, _n = load_mocked(
            _range_dataset(400),
            dataset_type="train",
            batch_size=2,
            seed=23,
            augment_fn=augment,
            late_augment_fn=late_augment,
            shuffle_buffer=1,
            cache_dataset=False,
            deterministic=True,
        )
        return _snapshot_epoch(ds)

    # Both stages run concurrently; many batches give their draws room to interleave.
    first, second = epoch(), epoch()
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


@pytest.mark.parametrize("parallel_calls", [None, 1, 4])
def test_finalize_epoch_parallel_stateless_augmentation_preserves_exact_epochs(
    parallel_calls,
):
    def augment(sample, seed=None):
        return sample | {"augmentation": tf.random.stateless_uniform([3], seed=seed)}

    def late_augment(batch, num_classes=None, seed=None):
        return batch | {
            "late_augmentation": tf.random.stateless_uniform(
                tf.shape(batch["x"]), seed=seed
            )
        }

    raw_ds, tools = load_mocked(
        _range_dataset(23),
        dataset_type="train",
        batch_size=4,
        augment_fn=augment,
        late_augment_fn=late_augment,
        shuffle_buffer=23,
        deterministic=True,
        return_raw_ds=True,
        map_parallel_calls=parallel_calls,
        private_threadpool_size=4,
    )

    serial, _ = tools["finalize_epoch"](raw_ds, seed=19)
    parallel, n_batches = tools["finalize_epoch"](
        raw_ds, seed=19, augment_is_stateless=True
    )
    assert n_batches == 6
    assert serial.element_spec == parallel.element_spec
    expected = list(serial.as_numpy_iterator())
    next(iter(parallel))
    for actual in [
        list(parallel.as_numpy_iterator()),
        list(parallel.as_numpy_iterator()),
    ]:
        for a, b in zip(tf.nest.flatten(actual), tf.nest.flatten(expected)):
            np.testing.assert_array_equal(a, b)
    numpy_iterator, _ = tools["finalize_epoch"](
        raw_ds, seed=19, augment_is_stateless=True, as_numpy=True
    )
    for a, b in zip(tf.nest.flatten(list(numpy_iterator)), tf.nest.flatten(expected)):
        np.testing.assert_array_equal(a, b)

    def augmentation_parallelism(dataset):
        graph = tf.compat.v1.GraphDef()
        graph.ParseFromString(dataset._as_serialized_graph().numpy())
        nodes = {node.name: node for node in graph.node}
        # Standard augmentation is the first map immediately after enumeration.
        node = next(
            node
            for node in graph.node
            if node.op == "ParallelMapDatasetV2"
            and nodes[node.input[0]].op == "ZipDataset"
        )
        return int(tf.make_ndarray(nodes[node.input[-1]].attr["value"].tensor))

    assert augmentation_parallelism(serial) == 1
    assert augmentation_parallelism(parallel) == (
        tf.data.AUTOTUNE if parallel_calls is None else parallel_calls
    )


def test_finalize_epoch_keeps_stateful_callbacks_serial_by_default():
    counter = tf.Variable(0, dtype=tf.int64)

    def augment(sample, seed=None):
        return sample | {"counter": counter.assign_add(1)}

    raw_ds, tools = load_mocked(
        _range_dataset(7),
        dataset_type="train",
        batch_size=3,
        augment_fn=augment,
        shuffle_buffer=None,
        deterministic=True,
        return_raw_ds=True,
        map_parallel_calls=4,
    )
    epoch, _ = tools["finalize_epoch"](raw_ds, seed=3)
    batches = list(epoch)
    np.testing.assert_array_equal(
        np.concatenate([batch["counter"] for batch in batches]),
        [1, 2, 3, 4, 5, 6, 7, 0, 0],
    )


def test_finalize_epoch_validation_order_does_not_depend_on_seed():
    raw_ds, tools = load_mocked(_range_dataset(6), return_raw_ds=True)

    orders = []
    for epoch_seed in (1, 2):
        epoch_ds, _n = tools["finalize_epoch"](raw_ds, seed=epoch_seed)
        orders.append(
            [int(value) for batch in epoch_ds for value in batch["x"].numpy().tolist()]
        )

    assert orders == [list(range(6)), list(range(6))]


def test_loader_cache_is_disabled_by_default():
    counter = {"source": 0, "preprocess": 0}
    ds, _fetch = _load_counted_raw_dataset(counter)

    assert _iterate_x_twice(ds) == [[0, 2, 4], [0, 2, 4]]
    assert counter == {"source": 6, "preprocess": 6}


def test_loader_memory_cache_requires_explicit_opt_in():
    counter = {"source": 0, "preprocess": 0}
    ds, _fetch = _load_counted_raw_dataset(
        counter,
        cache_dataset=True,
        cache_path="",
    )

    assert _iterate_x_twice(ds) == [[0, 2, 4], [0, 2, 4]]
    assert counter == {"source": 3, "preprocess": 3}


def test_loader_disk_cache_is_separate_from_source_cache(tmp_path):
    counter = {"source": 0, "preprocess": 0}
    source_cache_root = tmp_path / "sources"
    decoded_cache_path = tmp_path / "decoded" / "validation"
    decoded_cache_path.parent.mkdir()
    ds, fetch = _load_counted_raw_dataset(
        counter,
        data_dir=source_cache_root,
        cache_dataset=True,
        cache_path=str(decoded_cache_path),
    )

    assert _iterate_x_twice(ds) == [[0, 2, 4], [0, 2, 4]]
    assert counter == {"source": 3, "preprocess": 3}
    fetch.assert_called_once_with(
        ["mock"],
        ["validation"],
        source_cache_root,
        source_filter_fn=None,
        map_parallel_calls=None,
    )
    assert list(decoded_cache_path.parent.glob("validation*"))
    assert not source_cache_root.exists()


def test_late_augmentation_sees_unpadded_final_batch():
    batch_size = 4

    def record_batch_size(batch, num_classes=None, seed=None):
        del num_classes, seed
        observed_size = tf.shape(batch["x"])[0]
        return batch | {
            "late_batch_size": tf.fill([observed_size], observed_size),
        }

    ds, _n = load_mocked(
        _range_dataset(batch_size + 1),
        dataset_type="train",
        batch_size=batch_size,
        late_augment_fn=record_batch_size,
        shuffle_buffer=1,
        cache_dataset=False,
        drop_remainder=False,
    )

    final_batch = list(ds)[-1]

    np.testing.assert_array_equal(
        final_batch["late_batch_size"].numpy(),
        [1, 0, 0, 0],
    )
    np.testing.assert_array_equal(
        final_batch["padding_mask"].numpy(),
        [True, False, False, False],
    )


def test_pipeline_augment_eval_runs_sample_and_batch_augmentation():
    class EvalAugmentPipeline:
        kwargs = {"augment_eval": True}

        @staticmethod
        def build(is_training):
            assert is_training is False

            def augment(sample, seed=None):
                del seed
                return sample | {"x": sample["x"] + 1}

            def late_augment(batch, num_classes=None, seed=None):
                del num_classes, seed
                return batch | {"x": batch["x"] * 10}

            return identity, augment, late_augment, identity

    ds, n_batches = load_mocked(
        _range_dataset(3), pipeline=EvalAugmentPipeline(), deterministic=True
    )

    batches = list(ds)
    assert n_batches == 2
    np.testing.assert_array_equal(batches[0]["x"].numpy(), [10, 20])
    np.testing.assert_array_equal(batches[1]["x"].numpy(), [30, 0])


def test_validation_skips_augmentation_without_opt_in():
    def augment(sample, seed=None):
        del seed
        return sample | {"x": sample["x"] + 1}

    def late_augment(batch, num_classes=None, seed=None):
        del num_classes, seed
        return batch | {"x": batch["x"] * 10}

    ds, _n = load_mocked(
        _range_dataset(2),
        augment_fn=augment,
        late_augment_fn=late_augment,
        deterministic=True,
    )

    np.testing.assert_array_equal(next(iter(ds))["x"].numpy(), [0, 1])


def test_validation_model_input_cache_reuses_postprocessed_samples(tmp_path):
    counter = {"calls": 0}
    ds, _n = load_mocked(
        _range_dataset(4),
        postprocess_fn=_counting_postprocess(counter),
        cache_dataset=False,
        cache_model_inputs=True,
        model_input_cache_path=str(tmp_path / "model-inputs"),
    )

    first = [batch["x"].numpy().tolist() for batch in ds]
    second = [batch["x"].numpy().tolist() for batch in ds]

    assert first == second == [[0, 2], [4, 6]]
    assert counter["calls"] == 4


def test_train_model_input_cache_reuses_postprocess_and_reshuffles(tmp_path):
    counter = {"calls": 0}
    ds, _n = load_mocked(
        _range_dataset(20),
        dataset_type="train",
        batch_size=20,
        seed=7,
        postprocess_fn=_counting_postprocess(counter),
        shuffle_buffer=20,
        cache_dataset=False,
        cache_model_inputs=True,
        model_input_cache_path=str(tmp_path / "train-model-inputs"),
        allow_train_model_input_cache=True,
    )

    first = next(iter(ds))["x"].numpy()
    second = next(iter(ds))["x"].numpy()

    assert counter["calls"] == 20
    assert sorted(first.tolist()) == list(range(0, 40, 2))
    assert sorted(second.tolist()) == list(range(0, 40, 2))
    assert not np.array_equal(first, second)


def test_train_model_input_cache_requires_explicit_opt_in(tmp_path):
    with pytest.raises(ValueError, match="allow_train_model_input_cache"):
        load_mocked(
            _range_dataset(2),
            dataset_type="train",
            cache_dataset=False,
            cache_model_inputs=True,
            model_input_cache_path=str(tmp_path / "train-model-inputs"),
        )


def test_raw_dataset_finalizer_supports_model_input_cache():
    raw_ds, tools = load_mocked(
        _range_dataset(3), cache_model_inputs=True, return_raw_ds=True
    )

    ds, n_batches = tools["finalize_fn"](raw_ds)

    assert n_batches == 2
    np.testing.assert_array_equal(
        list(ds)[-1]["padding_mask"].numpy(),
        [True, False],
    )


def test_finalize_epoch_rejects_augmented_model_input_cache():
    raw_ds, tools = load_mocked(
        _range_dataset(3),
        dataset_type="train",
        cache_model_inputs=True,
        allow_train_model_input_cache=True,
        return_raw_ds=True,
    )

    with pytest.raises(ValueError, match="cache_model_inputs"):
        tools["finalize_epoch"](raw_ds, seed=1)


def test_model_input_cache_rejects_preprocess_cache_path_collision(tmp_path):
    cache_path = str(tmp_path / "same-cache")
    with pytest.raises(ValueError, match="must be different"):
        load_mocked(
            _range_dataset(2),
            cache_dataset=True,
            cache_path=cache_path,
            cache_model_inputs=True,
            model_input_cache_path=cache_path,
        )


def _v2_vision_record_source(num_examples: int = 10):
    from loader_harness import InMemoryRecordSource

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


def test_v2_load_vision_classification_train_eval_and_worker_invariance():
    import justdata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import VisionClassificationSpec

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


def test_v2_create_minic_datasets_single_sequence_versions_and_workers():
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.jax.loader import PipelineBundle
    from justdata.vision.minic import _LEGACY_MINIC_VERSIONS
    from justdata.vision.specs import VisionClassificationSpec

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


def test_v2_create_minic_datasets_cache_prefilter_and_multicrop(tmp_path):
    from justdata.core._cache_v2 import CachePolicy
    from justdata.core.filters import filter_by_metadata
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.vision.specs import EvalViewConfig, VisionClassificationSpec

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
    assert blur_cached.config.to_dict()["cache"]["cutpoint"] == "host_ready"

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


def test_v2_create_corruption_datasets_vision_branch_and_v1_coexistence(
    synthetic_classification_ds,
):
    from justdata import create_corruption_datasets
    from justdata.core.specs import LoaderOptions, TopologySpec
    from justdata.jax.loader import PipelineBundle
    from justdata.vision.specs import VisionClassificationSpec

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

    # Transitional v1 TF dispatch still works when spec is not a PipelineSpec.
    with patch(
        "justdata.core.loader.fetch_ds", return_value=synthetic_classification_ds
    ):
        v1_ds_list, n_batches = create_corruption_datasets(
            "vision",
            ["noise"],
            1,
            "cifar10",
            None,
            split="validation",
            batch_size=4,
            num_classes=10,
            cache_dataset=False,
        )
    assert isinstance(v1_ds_list, list) and len(v1_ds_list) == 1
    assert n_batches == 5
