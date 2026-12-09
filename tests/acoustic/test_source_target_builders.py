from pathlib import Path

import numpy as np
import pytest

from xylax.acoustic import dcase2025
from xylax.acoustic.configs import (
    AudioPreprocessConfig,
    AudioPreset,
    FrontendConfig,
    LabelTransformConfig,
    SegmentStrategyConfig,
)
from xylax.acoustic.host.decoding import AudioDecoder
from xylax.acoustic.stats import compute_feature_stats
from xylax.core.cache import CachePolicy
from xylax.core.engine import ConcatRecordSource
from xylax.core.filters import filter_by_metadata
from xylax.core.specs import LoaderOptions
from xylax.sources import from_records

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "dcase2025"


def _tiny_preset() -> AudioPreset:
    return AudioPreset(
        name="unit_dcase_wave",
        input_duration=0.001,
        target_sample_rate=8000,
        preprocess=AudioPreprocessConfig(target_sample_rate=8000, resampler="identity"),
        segment=SegmentStrategyConfig(
            clip_duration=0.001,
            train_mode="pad_or_crop",
            eval_mode="center_crop",
            pad_mode="zero",
            pad_position="right",
        ),
        frontend=FrontendConfig(name="raw_waveform"),
        label_transform=LabelTransformConfig(mode="index", num_classes=10),
        layout="bt",
    )


def test_make_source_dataset_uses_dev_train_25(monkeypatch):
    calls = {}

    def fake_load(source, spec, *, split=None, loader_options, **kwargs):
        calls.update(
            {
                "source": source,
                "split": split,
                "spec": spec,
                "loader_options": loader_options,
                "kwargs": kwargs,
            }
        )
        return "bundle"

    monkeypatch.setattr("xylax.jax.loader.load", fake_load)

    result = dcase2025.make_source_dataset(FIXTURE_DIR, global_batch_size=8)

    assert result == "bundle"
    assert isinstance(calls["source"], dcase2025.DCASE2025RecordSource)
    assert (calls["source"].split, len(calls["source"])) == ("dev_train_25", 4)
    assert calls["split"] is None
    assert calls["loader_options"].mode == "train"
    assert calls["loader_options"].global_batch_size == 8
    assert calls["spec"].name == "dcase2025_task1_efficientat_32k_1s"


def test_make_target_dataset_default_disallows_stats_and_uses_eval(monkeypatch):
    calls = {}

    def fake_load(source, spec, *, split=None, loader_options, **kwargs):
        del split, spec, kwargs
        calls["split"] = source.split
        calls["mode"] = loader_options.mode
        return "bundle"

    monkeypatch.setattr("xylax.jax.loader.load", fake_load)

    dcase2025.make_target_dataset(FIXTURE_DIR)

    assert calls == {"split": "dev_test", "mode": "eval"}

    with pytest.raises(dcase2025.SplitLeakageError):
        dcase2025.make_target_dataset(FIXTURE_DIR, allow_stats=True)


def test_explicit_loader_options_mode_honored_verbatim(monkeypatch):
    calls = {}

    def fake_load(source, spec, *, split=None, loader_options, **kwargs):
        del source, split, spec, kwargs
        calls["mode"] = loader_options.mode
        return "bundle"

    monkeypatch.setattr("xylax.jax.loader.load", fake_load)

    dcase2025.make_source_dataset(
        FIXTURE_DIR, loader_options=LoaderOptions(global_batch_size=4, mode="eval")
    )
    assert calls["mode"] == "eval"


@pytest.mark.parametrize(
    ("builder", "domain_arg", "domain"),
    [
        (dcase2025.make_source_dataset, "source_domain", {"device": "A"}),
        (dcase2025.make_target_dataset, "target_domain", {"device": "B"}),
    ],
)
def test_domain_and_caller_pre_filter_compose_with_and(
    monkeypatch, builder, domain_arg, domain
):
    calls = {}
    extra_filter = filter_by_metadata(split="selected")

    def fake_load(source, spec, *, split=None, loader_options, **kwargs):
        del source, split, spec, loader_options
        calls.update(kwargs)
        return "bundle"

    monkeypatch.setattr("xylax.jax.loader.load", fake_load)

    builder(FIXTURE_DIR, **{domain_arg: domain, "pre_filter": extra_filter})

    combined = calls["pre_filter"]
    expected_device = domain["device"]
    assert combined.matches({"split": "selected", "device": expected_device}) is True
    assert combined.matches({"split": "other", "device": expected_device}) is False
    assert combined.matches({"split": "selected", "device": "other"}) is False


@pytest.mark.parametrize(
    ("builder", "split"),
    [
        (dcase2025.make_source_dataset, "dev_train_25"),
        (dcase2025.make_target_dataset, "dev_test"),
    ],
)
def test_domain_filter_skips_rejected_wav_decoding(
    tmp_path, write_wav_file, monkeypatch, builder, split
):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    retained_paths = [audio_dir / "airport-A.wav", audio_dir / "bus-A.wav"]
    rejected_path = audio_dir / "park-B.wav"
    for path in [*retained_paths, rejected_path]:
        write_wav_file(path, np.arange(8, dtype=np.int16), sample_rate=8000)

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,split,scene_label,device,example_id\n"
        f"audio/airport-A.wav,{split},airport,A,first\n"
        f"audio/park-B.wav,{split},park,B,rejected\n"
        f"audio/bus-A.wav,{split},bus,A,last\n",
        encoding="utf-8",
    )

    decoded_paths: list[Path] = []
    original_decode = AudioDecoder.decode_file

    def counted_decode(self, path, **kwargs):
        decoded_paths.append(Path(path))
        return original_decode(self, path, **kwargs)

    monkeypatch.setattr(AudioDecoder, "decode_file", counted_decode)

    domain_kwargs = (
        {"source_domain": {"device": "A"}}
        if builder is dcase2025.make_source_dataset
        else {"target_domain": {"device": "A"}}
    )
    bundle = builder(
        tmp_path,
        split=split,
        spec=_tiny_preset(),
        loader_options=LoaderOptions(
            global_batch_size=2,
            mode="eval",
            num_workers=0,
            metadata_mode="full",
        ),
        **domain_kwargs,
    )

    with bundle.iter_host(metadata_mode="full") as it:
        batch = next(it)

    assert list(batch["metadata"]["example_id"]) == ["first", "last"]
    assert list(batch["label"]) == [0, 7]
    assert set(decoded_paths) == set(retained_paths)
    assert rejected_path not in decoded_paths


def test_stats_guard_recognises_a_builder_made_test_split_cold_and_cached(
    tmp_path, write_wav_file
):
    root = tmp_path / "dataset"
    (root / "audio").mkdir(parents=True)
    write_wav_file(
        root / "audio" / "tram-A.wav", np.arange(8, dtype=np.int16), sample_rate=8000
    )
    (root / "manifest.csv").write_text(
        "path,split,scene_label,device\naudio/tram-A.wav,dev_test,tram,A\n",
        encoding="utf-8",
    )

    for _ in ("cold", "cache hit"):
        bundle = dcase2025.make_target_dataset(
            root,
            spec=_tiny_preset(),
            loader_options=LoaderOptions(
                global_batch_size=1, mode="eval", num_workers=0, drop_remainder=False
            ),
            cache=CachePolicy(
                tmp_path / "cache", max_bytes=16 * 1024 * 1024, max_examples=16
            ),
        )
        assert bundle.config.to_dict()["source"]["splits"] == []
        with pytest.raises(dcase2025.SplitLeakageError):
            compute_feature_stats(bundle)


@pytest.mark.parametrize(
    ("builder", "split", "mode"),
    [
        (dcase2025.make_source_dataset, "dev_train_25", "train"),
        (dcase2025.make_target_dataset, "dev_test", "eval"),
    ],
)
def test_a_record_source_reporting_the_split_is_loaded_as_given(
    monkeypatch, builder, split, mode
):
    calls = {}

    def fake_load(source, spec, *, split=None, loader_options, **kwargs):
        del spec, kwargs
        calls.update(source=source, split=split, mode=loader_options.mode)
        return "bundle"

    monkeypatch.setattr("xylax.jax.loader.load", fake_load)
    source = from_records([{"path": "clip.wav", "label": 0}], split=split)

    assert builder(source, split=split, allow_stats=False) == "bundle"
    assert calls == {"source": source, "split": None, "mode": mode}


@pytest.mark.parametrize(
    ("source", "kwargs", "error", "match"),
    [
        (
            from_records([{"label": 0}], split="train"),
            {},
            ValueError,
            "reports 'train'",
        ),
        (from_records([{"label": 0}]), {}, ValueError, "reports no split"),
        (
            ConcatRecordSource(
                [
                    from_records([{"label": 0}], split="dev_test"),
                    from_records([{"label": 1}], split="eval"),
                ]
            ),
            {},
            ValueError,
            "reports 'dev_test', 'eval'",
        ),
        (
            from_records([{"label": 0}], split="dev_test"),
            {"manifest": "manifest.csv"},
            ValueError,
            "cannot be combined with a RecordSource",
        ),
        ([{"label": 0}], {}, TypeError, "dataset directory or a RecordSource"),
    ],
)
def test_a_given_source_must_report_exactly_the_requested_split(
    source, kwargs, error, match
):
    with pytest.raises(error, match=match):
        dcase2025.make_target_dataset(source, split="dev_test", **kwargs)


def test_a_custom_dcase_source_keeps_the_stats_guard(tmp_path, write_wav_file):
    root = tmp_path / "dataset"
    (root / "audio").mkdir(parents=True)
    write_wav_file(
        root / "audio" / "tram-A.wav", np.arange(8, dtype=np.int16), sample_rate=8000
    )
    (root / "manifest.csv").write_text(
        "path,split,scene_label,device\naudio/tram-A.wav,dev_test,tram,A\n",
        encoding="utf-8",
    )
    source = dcase2025.from_dcase2025(root, split="dev_test", max_samples=4000)

    bundle = dcase2025.make_target_dataset(
        source,
        spec=_tiny_preset(),
        loader_options=LoaderOptions(
            global_batch_size=1, mode="eval", num_workers=0, drop_remainder=False
        ),
    )
    with bundle.iter_host() as it:
        assert next(it)["label"].tolist() == [dcase2025.DCASE_CLASSES.index("tram")]
    with pytest.raises(dcase2025.SplitLeakageError):
        compute_feature_stats(bundle)
