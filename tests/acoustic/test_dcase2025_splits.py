from pathlib import Path

import pytest

from xylax.acoustic.dcase2025 import (
    SplitLeakageError,
    assert_stats_allowed,
    from_dcase2025,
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
    train, dev_test, eval_ds = (
        from_dcase2025(FIXTURE_DIR, split=split)
        for split in ("dev_train_25", "dev_test", "eval")
    )

    assert len(train) == 4
    assert len(dev_test) == 2
    assert len(eval_ds) == 2


def test_root_must_be_the_dataset_directory(tmp_path):
    with pytest.raises(ValueError, match=r"not a directory.*manifest="):
        from_dcase2025(FIXTURE_DIR / "manifest.csv", split="eval")
    with pytest.raises(ValueError, match=r"No DCASE manifest found.*manifest="):
        from_dcase2025(tmp_path, split="eval")


def test_split_names_exactly_one_split():
    with pytest.raises(ValueError, match="one non-empty split name"):
        from_dcase2025(FIXTURE_DIR, split=["dev_train_25", "eval"])


def test_manifest_kept_elsewhere_resolves_audio_beside_it_then_under_root(tmp_path):
    root = tmp_path / "dataset"
    splits = tmp_path / "splits"
    for directory in (root / "audio", splits / "audio"):
        directory.mkdir(parents=True)
    (splits / "audio" / "airport-paris-loc1-0000-a.wav").touch()
    _write_dcase_manifest(splits / "fold1.csv", ["eval", "eval"])

    source = from_dcase2025(
        root, split="eval", manifest=splits / "fold1.csv", decode_audio=False
    )

    assert [source.get_record_metadata(i)["path"] for i in range(2)] == [
        str(splits / "audio" / "airport-paris-loc1-0000-a.wav"),
        str(root / "audio" / "airport-paris-loc1-0001-a.wav"),
    ]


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
        from_dcase2025(tmp_path, split="dev_train_25", decode_audio=False)


def test_dcase_manifest_without_split_column_serves_every_requested_split(tmp_path):
    (tmp_path / "manifest.csv").write_text(
        "path,scene_label,device,city\n"
        "audio/airport-paris-loc1-0000-a.wav,airport,A,Paris\n"
        "audio/bus-london-loc2-0001-b.wav,bus,B,London\n",
        encoding="utf-8",
    )

    sources = [
        from_dcase2025(tmp_path, split=split, decode_audio=False)
        for split in ("dev_train_25", "eval")
    ]

    assert [len(src) for src in sources] == [2, 2]
