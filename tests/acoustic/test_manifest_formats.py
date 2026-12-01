import pytest

from justdata.acoustic.dcase2025 import load_dcase2025_task1_splits
from justdata.acoustic.host.sources.local import load_local_audio_manifest_splits


def _manifest_row(*, clip_id="clip-a", label=1):
    return {
        "path": "airport-london-0001-0001-a.wav",
        "label": label,
        "split": "eval",
        "clip_id": clip_id,
        "source_id": None,
        "start_time": None,
        "end_time": 1,
    }


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".tab", ".jsonl"])
@pytest.mark.parametrize(
    "prefix,loader",
    [
        ("local_audio:", load_local_audio_manifest_splits),
        ("dcase2025:", load_dcase2025_task1_splits),
    ],
)
def test_manifest_formats_preserve_records_and_empty_splits(
    tmp_path, suffix, prefix, loader, write_local_manifest
):
    manifest = tmp_path / f"manifest{suffix}"
    write_local_manifest(manifest, [_manifest_row()])

    dataset, empty = loader(f"{prefix}{manifest}", ["eval", "absent"])
    meta = dataset.get_record_metadata(0)

    assert len(dataset) == 1
    assert len(empty) == 0
    assert meta["clip_id"] == "clip-a"
    assert meta["path"] == str(tmp_path / "airport-london-0001-0001-a.wav")
    assert float(meta["start_time"]) == 0.0
    assert float(meta["end_time"]) == 1.0


def test_manifest_discovery_keeps_source_specific_precedence(
    tmp_path, write_local_manifest
):
    write_local_manifest(tmp_path / "manifest.jsonl", [_manifest_row(clip_id="jsonl")])
    write_local_manifest(tmp_path / "metadata.csv", [_manifest_row(clip_id="csv")])

    local = load_local_audio_manifest_splits("local_audio:", ["eval"], tmp_path)[0]
    dcase = load_dcase2025_task1_splits("dcase2025:", ["eval"], tmp_path)[0]

    assert local.get_record_metadata(0)["clip_id"] == "jsonl"
    assert dcase.get_record_metadata(0)["clip_id"] == "csv"


def test_local_manifest_requires_columns_and_row_labels(tmp_path, write_local_manifest):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"path": "missing.wav"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_local_audio_manifest_splits(f"local_audio:{manifest}", ["eval"])

    write_local_manifest(manifest, [_manifest_row(label=None)])
    with pytest.raises(ValueError, match="rows must contain a label"):
        load_local_audio_manifest_splits(f"local_audio:{manifest}", ["eval"])
    # Rows outside the requested split are validated too.
    with pytest.raises(ValueError, match="rows must contain a label"):
        load_local_audio_manifest_splits(f"local_audio:{manifest}", ["train"])
