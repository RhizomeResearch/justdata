"""End-to-end handoff from undecoded source records to host decoding ops."""

from __future__ import annotations

import io
from pathlib import Path
import pickle
import sys
from typing import Any
import wave

import numpy as np
import pytest

from loader_harness import encode_rgb_png_bytes, semantic_target_config as _semantic
import xylax
import xylax.acoustic  # noqa: F401
from xylax.acoustic.host.adapters import adapt_acoustic_sample
from xylax.acoustic.host.decoding import AudioDecoder, DecodeAudioTransform
from xylax.acoustic.host.preprocessing import _normalize_acoustic_label
from xylax.acoustic.presets import dcase2025_task1_efficientat_32k_1s
from xylax.core.cache import CachePolicy
from xylax.core.engine import HostWorkerError
from xylax.core.specs import LoaderOptions, TopologySpec
from xylax.sources import from_columns, from_hf, from_manifest, from_records
import xylax.vision  # noqa: F401
from xylax.vision.host.decode import DecodeVisionImage
from xylax.vision.host.geometry import (
    DecodeAndDenseGeometryTransform,
    DenseGeometryConfig,
    dense_views_from_files,
)
from xylax.vision.host.semantic_targets import semantic_class_map
from xylax.vision.pipelines import load_dense_from_files
from xylax.vision.specs import VisionDenseSpec


def _rgb(height: int = 6, width: int = 8, value: int = 42) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def _png_mask(array: np.ndarray) -> bytes:
    return encode_rgb_png_bytes(array)


def _wav_bytes(pcm: np.ndarray, sample_rate: int, *, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())
    return buf.getvalue()


def _eval_options(**overrides: Any) -> LoaderOptions:
    values: dict[str, Any] = {
        "global_batch_size": 2,
        "mode": "eval",
        "seed": 0,
        "num_workers": 0,
        "drop_remainder": False,
        "metadata_mode": "numeric_only",
    }
    values.update(overrides)
    return LoaderOptions(**values)


# Vision -------------------------------------------------------------------------


def test_decode_vision_image_falls_back_to_path_and_always_pops_it(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(encode_rgb_png_bytes(_rgb(value=7)))
    decode = DecodeVisionImage()

    from_path = decode({"path": str(image_path), "label": 1})
    assert "path" not in from_path
    assert from_path["image"].shape == (6, 8, 3)
    assert int(from_path["image"][0, 0, 0]) == 7
    assert from_path["metadata"] == {"path": str(image_path), "filename": "frame.png"}

    both = decode(
        {
            "image": encode_rgb_png_bytes(_rgb(value=99)),
            "path": str(image_path),
            "metadata": {"filename": "kept.png"},
        }
    )
    assert "path" not in both
    assert int(both["image"][0, 0, 0]) == 99
    assert both["metadata"] == {"filename": "kept.png", "path": str(image_path)}


@pytest.mark.parametrize(
    ("mode", "stored", "expected_dtype"),
    [
        ("auto", np.array([[0, 1, 255]], dtype=np.uint8), np.uint8),
        ("auto", np.array([[0, 300, 65535]], dtype=np.uint16), np.uint16),
        ("uint8", np.array([[0, 3, 200]], dtype=np.uint8), np.uint8),
        ("uint16", np.array([[0, 3, 4000]], dtype=np.uint16), np.uint16),
    ],
)
def test_decode_vision_image_emits_2d_masks_for_every_png_mode(
    mode: str, stored: np.ndarray, expected_dtype: type
) -> None:
    decode = DecodeVisionImage(mask_key="mask", mask_dtype=mode)  # type: ignore[arg-type]
    out = decode({"image": encode_rgb_png_bytes(_rgb(1, 3)), "mask": _png_mask(stored)})
    assert out["mask"].shape == stored.shape
    assert out["mask"].dtype == expected_dtype
    np.testing.assert_array_equal(out["mask"], stored)


def test_decode_vision_image_accepts_numpy_mask_dtypes_as_mode_names() -> None:
    assert DecodeVisionImage(mask_key="mask", mask_dtype=np.uint8).mask_dtype == "uint8"
    assert (
        DecodeVisionImage(mask_key="mask", mask_dtype=np.dtype(np.uint16)).mask_dtype
        == "uint16"
    )
    assert DecodeVisionImage(mask_key="mask", mask_dtype=np.uint16) == (
        DecodeVisionImage(mask_key="mask", mask_dtype="uint16")
    )
    for bad in (np.int32, "int8", 8):
        with pytest.raises(ValueError, match="mask dtype must be one of"):
            DecodeVisionImage(mask_key="mask", mask_dtype=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "cap"),
    [("max_bytes", 256 * 1024**2), ("max_dim", 32_768), ("max_pixels", 64_000_000)],
)
def test_decode_vision_image_limits_can_only_tighten_the_caps(
    field: str, cap: int
) -> None:
    DecodeVisionImage(**{field: cap})
    for bad in (cap + 1, 0):
        with pytest.raises(ValueError, match=field):
            DecodeVisionImage(**{field: bad})


def test_decode_vision_image_enforces_tightened_limits() -> None:
    with pytest.raises(ValueError):
        DecodeVisionImage(max_dim=2)({"image": encode_rgb_png_bytes(_rgb(1, 3))})


def test_decode_vision_image_decodes_panoptic_rgb_and_skips_missing_masks() -> None:
    pan_rgb = np.array([[[11, 0, 0], [1, 0, 1]]], dtype=np.uint8)
    decode = DecodeVisionImage(mask_key="panoptic_mask", mask_dtype="panoptic")
    out = decode(
        {
            "image": encode_rgb_png_bytes(_rgb(1, 2)),
            "panoptic_mask": encode_rgb_png_bytes(pan_rgb),
        }
    )
    assert out["panoptic_mask"].ndim == 2
    np.testing.assert_array_equal(out["panoptic_mask"], [[11, 65537]])

    no_mask = DecodeVisionImage(mask_key="mask")(
        {"image": encode_rgb_png_bytes(_rgb())}
    )
    assert "mask" not in no_mask
    unlabeled = DecodeVisionImage(mask_key="mask")(
        {"image": encode_rgb_png_bytes(_rgb()), "mask": None}
    )
    assert unlabeled["mask"] is None


def test_hf_records_stay_undecoded_until_the_host_decode_op() -> None:
    datasets = pytest.importorskip("datasets")
    png_rgb = encode_rgb_png_bytes(_rgb())
    ds = (
        datasets.Dataset.from_dict(
            {
                "image": [{"bytes": png_rgb, "path": "img0.png"}] * 2,
                "mask": [
                    {
                        "bytes": _png_mask(np.full((6, 8), 3, np.uint8)),
                        "path": "m0.png",
                    },
                    {"bytes": png_rgb, "path": "rgb_mask.png"},
                ],
                "label": [1, 2],
            }
        )
        .cast_column("image", datasets.Image(decode=True))
        .cast_column("mask", datasets.Image(decode=True))
    )
    source = from_hf(ds, dataset_name="unit/seg", split="train")
    assert source.dataset.features["image"].decode is False
    assert source.dataset.features["mask"].decode is False

    raw = source[0]
    assert raw["image"]["bytes"] == png_rgb
    decode = DecodeVisionImage(mask_key="mask")
    decoded = decode(raw)
    assert decoded["image"].shape == (6, 8, 3)
    assert decoded["mask"].shape == (6, 8)
    assert int(decoded["mask"][0, 0]) == 3
    with pytest.raises(ValueError, match="8-bit or 16-bit grayscale PNG"):
        decode(source[1])


# Class IDs above 255 survive only through the 16-bit mask decoder.
_FILE_CLASS_IDS = (300, 301)


def _write_pairs(tmp_path: Path, count: int = 2) -> tuple[list[Path], list[Path]]:
    """Image/mask files; mask ``i`` holds ``_FILE_CLASS_IDS[i]`` everywhere."""
    images, masks = [], []
    for i in range(count):
        image_path = tmp_path / f"img{i}.png"
        image_path.write_bytes(encode_rgb_png_bytes(_rgb(12, 16, value=10 * i)))
        mask_path = tmp_path / f"mask{i}.png"
        mask_path.write_bytes(
            _png_mask(np.full((12, 16), _FILE_CLASS_IDS[i], dtype=np.uint16))
        )
        images.append(image_path)
        masks.append(mask_path)
    return images, masks


def _geometry() -> DenseGeometryConfig:
    return DenseGeometryConfig()


def test_dense_file_views_decode_lazily_and_pickle(tmp_path: Path) -> None:
    images, masks = _write_pairs(tmp_path)
    source, transform = dense_views_from_files(
        images,
        _geometry(),
        mask_paths=masks,
        targets=(_semantic(class_values=_FILE_CLASS_IDS),),
        seeds=[[1, 2], [3, 4]],
    )
    assert isinstance(transform, DecodeAndDenseGeometryTransform)
    raw = source[0]
    assert raw["path"] == str(images[0])
    assert raw["mask"] == str(masks[0])

    restored = pickle.loads(pickle.dumps(transform))
    assert restored == transform
    assert restored.record_seeds == transform.geometry_op.record_seeds
    view = restored(source[0], None)
    assert view["image"].dtype == np.uint8
    index_map = view["semantic"]["target_index_map"]
    visible = view["source_valid_mask"]
    assert index_map.shape == visible.shape and visible.any()
    np.testing.assert_array_equal(index_map[visible], 0)
    assert np.all(index_map[~visible] == -1)


def test_load_dense_from_files_hashes_explicit_mask_dtype_into_cache_identity(
    tmp_path: Path,
) -> None:
    images, masks = _write_pairs(tmp_path)

    def _load(mask_dtype: str, cache_dir: str) -> Any:
        return load_dense_from_files(
            images,
            VisionDenseSpec(
                geometry=_geometry(),
                semantic=_semantic(class_values=_FILE_CLASS_IDS, mask_dtype=mask_dtype),
            ),
            mask_paths=masks,
            loader_options=_eval_options(),
            topology=TopologySpec(),
            cache=CachePolicy(
                tmp_path / cache_dir,
                cutpoint="auto",
                max_bytes=16 * 1024**2,
                max_examples=8,
            ),
        )

    explicit = _load("uint16", "explicit")
    default = _load("auto", "auto")
    explicit_cache = explicit.config.to_dict()["cache"]
    default_cache = default.config.to_dict()["cache"]
    assert explicit_cache["cutpoint"] == default_cache["cutpoint"]
    assert explicit_cache["fingerprint"] != default_cache["fingerprint"]
    with explicit.iter_host() as host_it:
        batch = next(host_it)
    class_map = semantic_class_map(
        batch["semantic"]["target_index_map"],
        class_values=_FILE_CLASS_IDS,
        ignore_value=255,
    )
    visible = np.asarray(batch["source_valid_mask"])
    for row, class_id in enumerate(_FILE_CLASS_IDS):
        assert visible[row].any()
        np.testing.assert_array_equal(class_map[row][visible[row]], class_id)
    assert "path" not in batch

    with pytest.raises(HostWorkerError, match="masks must be 8-bit grayscale PNG"):
        with _load("uint8", "strict").iter_host() as host_it:
            next(host_it)


def test_load_dense_from_files_routes_seeded_views_through_the_loader(
    tmp_path: Path,
) -> None:
    images, masks = _write_pairs(tmp_path)
    bundle = load_dense_from_files(
        images,
        VisionDenseSpec(
            geometry=_geometry(), semantic=_semantic(class_values=_FILE_CLASS_IDS)
        ),
        mask_paths=masks,
        seeds=[[1, 2], [3, 4]],
        loader_options=_eval_options(),
        topology=TopologySpec(),
    )
    section = bundle.config.to_dict()["source"]
    assert section["record_seeds_sha256"]
    assert section["provenance"] == "verified"
    with bundle.iter_ready() as ready_it:
        batch = next(ready_it)
    assert "path" not in batch
    assert np.asarray(batch["semantic"]["target_index_map"]).shape[0] == 2


# Acoustic -----------------------------------------------------------------------


def test_manifest_start_only_window_reads_to_the_end_of_the_clip(
    tmp_path: Path,
) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "clip.wav").write_bytes(_wav_bytes(np.arange(8), 4))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,label,start_time,end_time\naudio/clip.wav,1,0.5,\n", encoding="utf-8"
    )
    source = from_manifest(manifest, split_column=None)
    record = source[0]
    assert record["end_time"] is None

    sample = adapt_acoustic_sample(record)
    # 0.5 s at 4 Hz starts at frame 2 of the 8-frame clip.
    expected = np.arange(2, 8, dtype=np.float32)[:, None] / 32768.0
    np.testing.assert_allclose(sample["waveform"], expected)
    # An open end bound is recorded as the unbounded 0.0 so batched metadata keys match.
    assert sample["metadata"]["end_time"] == 0.0


@pytest.mark.parametrize(
    ("start", "end", "frames"),
    [
        (None, None, (0, 8)),
        (0.0, 0.0, (0, 8)),
        (None, 1.0, (0, 4)),
        (0.25, 1.5, (1, 6)),
    ],
)
def test_decode_window_matches_slicing_the_full_clip(
    start: float | None, end: float | None, frames: tuple[int, int]
) -> None:
    payload = {"bytes": _wav_bytes(np.arange(8) * 100, 4), "path": "clip.wav"}
    decoder = AudioDecoder()
    window, sample_rate = decoder.decode_window(payload, start_time=start, end_time=end)
    full, _ = decoder.decode_payload(payload)
    assert int(sample_rate) == 4
    np.testing.assert_array_equal(window, full[frames[0] : frames[1]])

    in_memory = adapt_acoustic_sample(
        {
            "waveform": full,
            "sample_rate": np.int32(4),
            "start_time": start,
            "end_time": end,
        }
    )
    np.testing.assert_array_equal(in_memory["waveform"], window)


def test_hf_audio_decodes_with_the_record_sampling_rate() -> None:
    datasets = pytest.importorskip("datasets")
    stereo = np.stack([np.arange(16), -np.arange(16)], axis=1)
    ds = datasets.Dataset.from_dict(
        {
            "audio": [
                {"bytes": _wav_bytes(stereo, 16000, channels=2), "path": "a.wav"}
            ],
            "label": [[1, 3]],
        }
    ).cast_column("audio", datasets.Audio(decode=True))
    source = from_hf(ds, dataset_name="kws", split="train")
    sample = DecodeAudioTransform()(source[0])
    assert sample["waveform"].shape == (16, 2)
    assert sample["waveform"].dtype == np.float32
    assert int(sample["sample_rate"]) == 16000
    np.testing.assert_array_equal(_normalize_acoustic_label(sample["label"]), [1, 3])
    assert "torchcodec" not in sys.modules


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        (3, np.int64(3)),
        (np.int32(2), np.int64(2)),
        (0.5, np.float32(0.5)),
        ([1, 4], np.array([1, 4], dtype=np.int64)),
        ([1, 0.5], np.array([1.0, 0.5], dtype=np.float32)),
        ([], np.empty((0,), dtype=np.int64)),
        (np.array([0, 1], dtype=np.uint8), np.array([0, 1], dtype=np.int64)),
        (np.array([0.25], dtype=np.float64), np.array([0.25], dtype=np.float32)),
    ],
)
def test_acoustic_label_normalization_table(label: Any, expected: Any) -> None:
    normalized = _normalize_acoustic_label(label)
    assert np.asarray(normalized).dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(normalized, expected)


@pytest.mark.parametrize(
    ("label", "error"),
    [
        (True, TypeError),
        ("dog", TypeError),
        (b"dog", TypeError),
        ([[1], [2]], TypeError),
        (np.array(["a"]), TypeError),
        (float("nan"), ValueError),
        ([1.0, float("inf")], ValueError),
    ],
)
def test_acoustic_label_normalization_rejects_ambiguous_labels(
    label: Any, error: type[Exception]
) -> None:
    with pytest.raises(error):
        _normalize_acoustic_label(label)


def test_raw_audio_transport_keys_never_reach_device_batches(tmp_path: Path) -> None:
    clips = []
    for i in range(2):
        path = tmp_path / f"clip{i}.wav"
        path.write_bytes(_wav_bytes(np.full(32000, 100 * (i + 1)), 32000))
        clips.append({"path": str(path), "label": i, "start_time": 0.0})
    from_paths = from_records(clips, path_columns=("path",), dataset_name="clips")
    from_bytes = from_columns(
        {
            "audio": [_wav_bytes(np.full(32000, 5), 32000)] * 2,
            "label": [0, 1],
        }
    )
    spec = dcase2025_task1_efficientat_32k_1s()
    transport = {"path", "audio", "start_time", "end_time", "sampling_rate"}
    for source in (from_paths, from_bytes):
        bundle = xylax.load(source, spec, loader_options=_eval_options())
        with bundle.iter_device() as device_it:
            batch = next(device_it)
        assert not transport & set(batch)
        policy = CachePolicy(
            tmp_path / f"cache-{len(source)}-{id(source)}",
            cutpoint="auto",
            max_bytes=64 * 1024**2,
            max_examples=8,
        )
        cached = xylax.load(source, spec, loader_options=_eval_options(), cache=policy)
        with cached.iter_host() as host_it:
            assert not transport & set(next(host_it))
