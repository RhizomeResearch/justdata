import functools

import numpy as np
import pytest

from justdata.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    FrontendConfig,
    LabelTransformConfig,
    MelConfig,
    SegmentStrategyConfig,
    STFTConfig,
)
from justdata.acoustic.host.eval_views import (
    AudioEvalViewsTransform,
    generate_eval_views,
    make_eval_views,
)
from justdata.core.specs import LoaderOptions
from justdata.jax.loader import load


def _config(**overrides):
    data = {
        "clip_duration": 1.0,
        "train_mode": "random_crop",
        "eval_mode": "multi_crop",
        "pad_mode": "zero",
        "pad_position": "right",
        "num_views": 3,
    }
    data.update(overrides)
    return SegmentStrategyConfig(**data)


class _SingleSampleSource:
    def __init__(self, sample: dict) -> None:
        self._sample = sample

    def __len__(self) -> int:
        return 1

    def get_record_metadata(self, index: int) -> dict:
        del index
        return dict(self._sample.get("metadata", {}))

    def __getitem__(self, index: int) -> dict:
        del index
        return dict(self._sample)

    def source_digest(self) -> str:
        return "single-eval-views-sample"


def test_generate_eval_views_is_deterministic():
    audio = np.arange(20, dtype=np.float32).reshape(20, 1)
    config = _config(clip_duration=0.5, eval_mode="multi_crop", num_views=3)

    first = generate_eval_views(audio, 10, config)
    second = generate_eval_views(audio, 10, config)

    np.testing.assert_allclose(first["audio"], second["audio"])
    np.testing.assert_allclose(
        first["metadata"]["view_start_time"],
        second["metadata"]["view_start_time"],
    )


def test_generate_eval_views_supports_sliding_while_static_pipeline_rejects_it():
    audio = np.arange(30, dtype=np.float32).reshape(30, 1)
    sliding_cfg = _config(
        clip_duration=1.0, eval_mode="sliding", sliding_hop_duration=0.5
    )

    result = generate_eval_views(audio, 10, sliding_cfg)
    assert result["audio"].shape == (5, 10, 1)

    with pytest.raises(ValueError, match="sliding"):
        AudioEvalViewsTransform.from_config(sliding_cfg)


@pytest.mark.parametrize(
    "build",
    [
        AudioEvalViewsTransform.from_config,
        make_eval_views,
        functools.partial(make_eval_views, allow_sliding=True),
    ],
)
@pytest.mark.parametrize(
    "overrides,field",
    [({"drop_short": True}, "drop_short"), ({"min_duration": 0.5}, "min_duration")],
)
def test_eval_view_builders_reject_short_clip_controls_in_mappings(
    build, overrides, field
):
    with pytest.raises(ValueError, match=field):
        build({"clip_duration": 1.0, "eval_mode": "center_crop", **overrides})


def test_make_eval_views_preserves_metadata_and_view_metadata():
    sample = {
        "waveform": np.zeros((20, 1), dtype=np.float32),
        "sample_rate": np.int32(10),
        "metadata": {"clip_id": "a"},
    }
    config = _config(clip_duration=0.5, eval_mode="multi_crop", num_views=3)

    result = make_eval_views(config)(sample)

    assert result["metadata"]["clip_id"] == "a"
    np.testing.assert_array_equal(result["view_metadata"]["view_index"], [0, 1, 2])
    assert result["waveform"].shape == (3, 5, 1)


@pytest.mark.parametrize(
    ("frontend", "layout", "output_key", "expected_shape"),
    [
        (FrontendConfig(name="raw_waveform"), "btc", "waveform", (3, 16, 1)),
        (
            FrontendConfig(
                name="stft_magnitude",
                stft=STFTConfig(
                    sample_rate=16,
                    n_fft=4,
                    win_length=4,
                    hop_length=2,
                ),
            ),
            "btfc",
            "features",
            (3, 9, 3, 1),
        ),
        (
            FrontendConfig(
                name="logmel",
                stft=STFTConfig(
                    sample_rate=16,
                    n_fft=4,
                    win_length=4,
                    hop_length=2,
                ),
                mel=MelConfig(n_mels=2),
            ),
            "btf",
            "features",
            (3, 9, 2),
        ),
    ],
)
def test_fixed_eval_views_compose_with_frontends(
    frontend, layout, output_key, expected_shape
):
    config = _config(clip_duration=1.0, num_views=3)
    preset = AudioPreset(
        name="unit_eval_views",
        input_duration=1.0,
        target_sample_rate=16,
        preprocess=AudioPreprocessConfig(target_sample_rate=16, resampler="identity"),
        segment=config,
        frontend=frontend,
        label_transform=LabelTransformConfig(mode="index", num_classes=2),
        layout=layout,
    )
    source = _SingleSampleSource(
        {
            "waveform": np.arange(32, dtype=np.float32).reshape(32, 1),
            "sample_rate": np.int32(16),
            "label": np.int64(0),
            "metadata": {"clip_id": "a"},
        }
    )
    bundle = load(
        source,
        preset,
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
    )

    with bundle.iter_ready() as it:
        batch = next(it)

    assert batch[output_key].shape == (1, *expected_shape)
    np.testing.assert_array_equal(
        np.asarray(batch["view_metadata"]["view_index"])[0], [0, 1, 2]
    )
