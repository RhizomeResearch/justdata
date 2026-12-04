import numpy as np
import pytest

from justdata.acoustic.host.sources.local import load_local_audio_manifest_splits


def test_local_manifest_loader_cardinality(
    tmp_path, write_wav_file, write_local_manifest
):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    write_wav_file(audio_dir / "train.wav", np.arange(8, dtype=np.int16))
    write_wav_file(audio_dir / "val.wav", np.arange(8, dtype=np.int16))
    manifest = tmp_path / "manifest.csv"
    write_local_manifest(
        manifest,
        [
            {
                "path": "audio/train.wav",
                "label": "1",
                "split": "train",
                "clip_id": "clip-train",
                "source_id": "source-a",
                "start_time": "0.0",
                "end_time": "0.0",
            },
            {
                "path": "audio/val.wav",
                "label": "2",
                "split": "validation",
                "clip_id": "clip-val",
                "source_id": "source-b",
                "start_time": "0.0",
                "end_time": "0.0",
            },
        ],
    )

    src = load_local_audio_manifest_splits(f"local_audio:{manifest}", ["train"])[0]

    assert len(src) == 1


def test_local_manifest_preserves_filename_and_clip_id(
    tmp_path, write_wav_file, write_local_manifest
):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    write_wav_file(audio_dir / "train.wav", np.arange(8, dtype=np.int16))
    manifest = tmp_path / "manifest.csv"
    write_local_manifest(
        manifest,
        [
            {
                "path": "audio/train.wav",
                "label": "1",
                "split": "train",
                "clip_id": "clip-train",
                "source_id": "source-a",
                "start_time": "0.0",
                "end_time": "0.0",
            },
        ],
    )

    src = load_local_audio_manifest_splits(f"local_audio:{manifest}", ["train"])[0]
    meta = src.get_record_metadata(0)
    sample = src[0]

    assert meta["filename"] == "train.wav"
    assert meta["clip_id"] == "clip-train"
    assert sample["metadata"]["filename"] == "train.wav"
    assert sample["metadata"]["clip_id"] == "clip-train"
    assert sample["waveform"].shape == (8, 1)
    assert int(sample["label"]) == 1


def test_local_manifest_start_time_without_end_time_reads_to_end_of_clip(
    tmp_path, write_wav_file, write_local_manifest
):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    write_wav_file(audio_dir / "train.wav", np.arange(8, dtype=np.int16), 4)
    manifest = tmp_path / "manifest.csv"
    row = _local_row("train", "train")
    row["start_time"] = "0.5"
    row["end_time"] = ""
    write_local_manifest(manifest, [row])

    src = load_local_audio_manifest_splits(f"local_audio:{manifest}", ["train"])[0]
    sample = src[0]

    # 0.5 s at 4 Hz starts at frame 2 of the 8-frame clip.
    expected = np.arange(2, 8, dtype=np.float32)[:, None] / 32768.0
    np.testing.assert_allclose(sample["waveform"], expected)


def _local_row(name, split):
    return {
        "path": f"audio/{name}.wav",
        "label": "1",
        "split": split,
        "clip_id": f"clip-{name}",
        "source_id": "source-a",
        "start_time": "0.0",
        "end_time": "0.0",
    }


def test_local_manifest_mixing_labelled_and_unlabelled_splits_is_rejected(
    tmp_path, write_local_manifest
):
    manifest = tmp_path / "manifest.csv"
    write_local_manifest(
        manifest, [_local_row("train", "train"), _local_row("other", "")]
    )

    with pytest.raises(ValueError, match=r"split value.*data row 2 "):
        load_local_audio_manifest_splits(
            f"local_audio:{manifest}", ["train"], decode_audio=False
        )


def test_local_manifest_without_split_values_serves_every_requested_split(
    tmp_path, write_local_manifest
):
    manifest = tmp_path / "manifest.csv"
    write_local_manifest(manifest, [_local_row("first", ""), _local_row("second", "")])

    sources = load_local_audio_manifest_splits(
        f"local_audio:{manifest}", ["train", "eval"], decode_audio=False
    )

    assert [len(src) for src in sources] == [2, 2]
