from justdata.acoustic import filter_by_metadata, groupby_metadata


class _DCASEFilterSource:
    def __init__(self) -> None:
        self._records = [
            {
                "x": 1,
                "metadata": {
                    "device": "A",
                    "device_type": "real",
                    "is_known_device": True,
                    "scene_label": "airport",
                    "city": "Paris",
                },
            },
            {
                "x": 2,
                "metadata": {
                    "device": "B",
                    "device_type": "real",
                    "is_known_device": True,
                    "scene_label": "airport",
                    "city": "London",
                },
            },
            {
                "x": 3,
                "metadata": {
                    "device": "S1",
                    "device_type": "simulated",
                    "is_known_device": True,
                    "scene_label": "bus",
                    "city": "Paris",
                },
            },
            {
                "x": 4,
                "metadata": {
                    "device": "A",
                    "device_type": "real",
                    "is_known_device": True,
                    "scene_label": "bus",
                    "city": "Rome",
                },
            },
        ]

    def __len__(self) -> int:
        return len(self._records)

    def get_record_metadata(self, index: int) -> dict:
        return dict(self._records[index]["metadata"])

    def __getitem__(self, index: int) -> dict:
        return dict(self._records[index])

    def source_digest(self) -> str:
        return "dcase-filter-source-4"


def _selected_values(source: _DCASEFilterSource, mf) -> list[int]:
    return [source[int(i)]["x"] for i in mf.select_indices(source)]


def test_filter_device():
    source = _DCASEFilterSource()
    assert _selected_values(source, filter_by_metadata(device="A")) == [1, 4]


def test_filter_device_in():
    source = _DCASEFilterSource()
    assert _selected_values(source, filter_by_metadata(device_in=["B", "S1"])) == [2, 3]


def test_filter_device_type():
    source = _DCASEFilterSource()
    assert _selected_values(source, filter_by_metadata(device_type="simulated")) == [3]


def test_filter_known_device():
    source = _DCASEFilterSource()
    assert _selected_values(source, filter_by_metadata(is_known_device=True)) == [
        1,
        2,
        3,
        4,
    ]


def test_metadata_filter_missing_raw_field_is_false():
    mf = filter_by_metadata(device="A")

    assert mf.matches({"filename": "clip.wav"}) is False


def test_groupby_device_counts():
    source = _DCASEFilterSource()
    groups = groupby_metadata(source, "device")

    assert {key: len(mf.select_indices(source)) for key, mf in groups.items()} == {
        "A": 2,
        "B": 1,
        "S1": 1,
    }


def test_groupby_device_scene_counts():
    source = _DCASEFilterSource()
    groups = groupby_metadata(source, ["device", "scene_label"])

    assert {key: len(mf.select_indices(source)) for key, mf in groups.items()} == {
        ("A", "airport"): 1,
        ("B", "airport"): 1,
        ("S1", "bus"): 1,
        ("A", "bus"): 1,
    }
