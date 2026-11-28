import numpy as np
import pytest

from justdata.core.metadata import apply_metadata_mode
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load
from loader_harness import InMemoryRecordSource, SyntheticV2Spec


def _nested_metadata_source() -> InMemoryRecordSource:
    return InMemoryRecordSource(
        records=(
            {
                "features": np.full((4, 4), 1.0, dtype=np.float32),
                "label": np.int32(0),
                "metadata": {
                    "example_id": "clip-0",
                    "quality": np.float32(1.0),
                    "nested": {"device_id": np.int32(3), "device_name": "mic-a"},
                    "flags": np.bool_(True),
                },
            },
            {
                "features": np.full((4, 4), 2.0, dtype=np.float32),
                "label": np.int32(1),
                "metadata": {
                    "example_id": "clip-1",
                    "quality": np.float32(2.0),
                    "nested": {"device_id": np.int32(4), "device_name": "mic-b"},
                    "flags": np.bool_(False),
                },
            },
        ),
        name="nested_meta",
    )


def test_recursive_sentinel_padding_nested_numeric_metadata():
    bundle = load(
        _nested_metadata_source(),
        None,
        SyntheticV2Spec(feature_shape=(4, 4)),
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=3,
            drop_remainder=False,
            num_workers=0,
            metadata_mode="numeric_only",
        ),
    )

    with bundle.iter_ready() as it:
        batch = next(it)

    np.testing.assert_array_equal(
        np.asarray(batch["padding_mask"]), [True, True, False]
    )
    np.testing.assert_array_equal(
        np.asarray(batch["metadata"]["quality"]), [1.0, 2.0, 0.0]
    )
    np.testing.assert_array_equal(
        np.asarray(batch["metadata"]["nested"]["device_id"]), [3, 4, 0]
    )
    np.testing.assert_array_equal(
        np.asarray(batch["metadata"]["flags"]), [True, False, False]
    )
    assert "example_id" not in batch["metadata"]
    assert "device_name" not in batch["metadata"]["nested"]


@pytest.mark.parametrize("mode", ["full", "numeric_only", "none"])
def test_host_padding_respects_metadata_mode_and_filters_strings(mode):
    bundle = load(
        _nested_metadata_source(),
        None,
        SyntheticV2Spec(feature_shape=(4, 4)),
        loader_options=LoaderOptions(
            mode="eval",
            global_batch_size=3,
            drop_remainder=False,
            num_workers=0,
            metadata_mode=mode,
        ),
    )

    with bundle.iter_host() as it:
        batch = next(it)

    np.testing.assert_array_equal(batch["padding_mask"], [True, True, False])
    if mode == "none":
        assert "metadata" not in batch
    elif mode == "numeric_only":
        np.testing.assert_array_equal(batch["metadata"]["quality"], [1.0, 2.0, 0.0])
        np.testing.assert_array_equal(
            batch["metadata"]["nested"]["device_id"], [3, 4, 0]
        )
        assert "example_id" not in batch["metadata"]
        assert "device_name" not in batch["metadata"]["nested"]
    else:
        assert batch["metadata"]["example_id"] == ["clip-0", "clip-1", ""]
        assert batch["metadata"]["nested"]["device_name"] == ["mic-a", "mic-b", ""]
        assert batch["metadata"]["nested"]["device_id"] == [3, 4, 0]
        assert batch["metadata"]["flags"] == [True, False, False]
        with pytest.raises(ValueError, match="metadata_mode='full'"):
            bundle.iter_device()


def test_apply_metadata_mode_preserves_original_dict():
    original = {
        "features": np.zeros((2, 2), dtype=np.float32),
        "metadata": {
            "empty": {},
            "text": {"id": "a"},
            "numeric": np.int64(7),
            "flag": np.bool_(True),
        },
    }

    numeric = apply_metadata_mode(original, "numeric_only")
    dropped = apply_metadata_mode(original, "none")

    assert numeric["metadata"] == {"numeric": np.int64(7), "flag": np.bool_(True)}
    assert "metadata" not in dropped
    assert original["metadata"]["text"]["id"] == "a"
