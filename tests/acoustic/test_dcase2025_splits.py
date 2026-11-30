from pathlib import Path

import pytest

from justdata.acoustic.dcase2025 import (
    SplitLeakageError,
    assert_stats_allowed,
    load_dcase2025_task1_splits,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "dcase2025"


def test_dev_train_allows_stats():
    assert_stats_allowed("dev_train_25")


def test_dev_test_rejects_stats():
    with pytest.raises(SplitLeakageError):
        assert_stats_allowed("dev_test")


def test_eval_rejects_stats():
    with pytest.raises(SplitLeakageError):
        assert_stats_allowed("eval")


def test_override_stats_emits_warning():
    with pytest.warns(RuntimeWarning):
        assert_stats_allowed("dev_test", allow_override=True)


def test_dcase_split_cardinality_fixture():
    train, dev_test, eval_ds = load_dcase2025_task1_splits(
        "dcase2025_task1",
        ["dev_train_25", "dev_test", "eval"],
        FIXTURE_DIR,
    )

    assert len(train) == 4
    assert len(dev_test) == 2
    assert len(eval_ds) == 2


def test_dcase_task1_name_with_trailing_path_is_rejected():
    with pytest.raises(ValueError, match="dcase2025:<path>"):
        load_dcase2025_task1_splits(
            "dcase2025_task1:/elsewhere.csv", ["dev_test"], FIXTURE_DIR
        )


def test_empty_dcase_manifest_path_requires_data_dir(tmp_path, monkeypatch):
    (tmp_path / "manifest.csv").write_bytes((FIXTURE_DIR / "manifest.csv").read_bytes())
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="requires a manifest path or data_dir"):
        load_dcase2025_task1_splits("dcase2025:", ["eval"])


def _write_dcase_manifest(path: Path, splits: list[str]) -> None:
    lines = ["path,split,scene_label,device,city"]
    lines += [
        f"audio/airport-paris-loc1-000{i}-a.wav,{split},airport,A,Paris"
        for i, split in enumerate(splits)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_dcase_manifest_mixing_labelled_and_unlabelled_splits_is_rejected(tmp_path):
    _write_dcase_manifest(tmp_path / "manifest.csv", ["dev_train_25", ""])

    with pytest.raises(ValueError, match=r"split value.*data row 2 "):
        load_dcase2025_task1_splits(
            "dcase2025:manifest.csv", ["dev_train_25"], tmp_path, decode_audio=False
        )


def test_dcase_manifest_without_split_column_serves_every_requested_split(tmp_path):
    (tmp_path / "manifest.csv").write_text(
        "path,scene_label,device,city\n"
        "audio/airport-paris-loc1-0000-a.wav,airport,A,Paris\n"
        "audio/bus-london-loc2-0001-b.wav,bus,B,London\n",
        encoding="utf-8",
    )

    sources = load_dcase2025_task1_splits(
        "dcase2025:manifest.csv", ["dev_train_25", "eval"], tmp_path, decode_audio=False
    )

    assert [len(src) for src in sources] == [2, 2]
