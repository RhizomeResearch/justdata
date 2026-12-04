import pytest

from justdata.acoustic.dcase2025 import load_dcase2025_task1_splits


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
def test_manifest_formats_preserve_records_and_empty_splits(
    tmp_path, suffix, write_local_manifest
):
    manifest = tmp_path / f"manifest{suffix}"
    write_local_manifest(manifest, [_manifest_row()])

    dataset, empty = load_dcase2025_task1_splits(
        f"dcase2025:{manifest}", ["eval", "absent"]
    )
    meta = dataset.get_record_metadata(0)

    assert len(dataset) == 1
    assert len(empty) == 0
    assert meta["clip_id"] == "clip-a"
    assert meta["path"] == str(tmp_path / "airport-london-0001-0001-a.wav")
    assert float(meta["start_time"]) == 0.0
    assert float(meta["end_time"]) == 1.0


def test_manifest_discovery_prefers_csv_over_jsonl(tmp_path, write_local_manifest):
    write_local_manifest(tmp_path / "manifest.jsonl", [_manifest_row(clip_id="jsonl")])
    write_local_manifest(tmp_path / "metadata.csv", [_manifest_row(clip_id="csv")])

    dcase = load_dcase2025_task1_splits("dcase2025:", ["eval"], tmp_path)[0]

    assert dcase.get_record_metadata(0)["clip_id"] == "csv"


def test_manifest_ids_keep_leading_zeros(tmp_path, write_local_manifest):
    write_local_manifest(tmp_path / "manifest.csv", [_manifest_row(clip_id="0007")])

    dcase = load_dcase2025_task1_splits("dcase2025:", ["eval"], tmp_path)[0]

    assert dcase.get_record_metadata(0)["clip_id"] == "0007"
