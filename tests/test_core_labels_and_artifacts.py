"""Tests for xylax.core.labels, ResolvedArtifacts, PipelinePlan artifacts, and CorruptionModality."""

from __future__ import annotations

from dataclasses import dataclass, replace
import pickle
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from xylax.core.executed_config import ExecutedConfig
from xylax.core.labels import (
    NormalizeLabelTransform,
    compile_label_contract,
    validate_label_spec_fields,
)
from xylax.core.protocols import ArraySpec, BatchSchema
from xylax.core.registry import (
    CorruptionModality,
    DatasetInfo,
    Modality,
    get_corruption_registry,
)
from xylax.core.specs import (
    HostStage,
    LoaderOptions,
    PipelinePlan,
    PipelineSpec,
    ResolvedArtifacts,
    TopologySpec,
)
from xylax.corruptions import create_corruption_datasets


class _DummyDevice:
    is_stochastic: bool = False

    def __call__(self, batch: dict[str, Any], key: Any = None) -> dict[str, Any]:
        del key
        return batch


@dataclass(frozen=True)
class _DummySpec(PipelineSpec):
    def compile(
        self,
        mode: Any,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: Any = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        del mode, start_cutpoint, mixing_scope, data_shards
        schema = BatchSchema({"x": ArraySpec((None,), "int32")})
        return PipelinePlan(
            host=HostStage(),
            device=_DummyDevice(),
            host_schema=schema,
            device_schema=schema,
        )


def test_normalize_label_transform_single_label_and_errors() -> None:
    op = NormalizeLabelTransform(label_mode="single_label", num_classes=5)
    assert op.is_stochastic is False
    assert isinstance(NormalizeLabelTransform.is_stochastic, property)
    assert op.to_dict() == {
        "label_mode": "single_label",
        "num_classes": 5,
        "multi_label_encoding": "indices",
        "label_key": "label",
    }

    # Non-mutating contract + scalar / 0-D ndarray acceptance.
    sample = {"text": "hi", "label": 3}
    out = op(sample)
    assert out is not sample
    assert sample["label"] == 3
    assert isinstance(out["label"], np.int64) and int(out["label"]) == 3
    assert int(op({"label": np.array(4, dtype=np.int32)})["label"]) == 4

    # Missing key raises KeyError naming labeled=False and columns={'label': ...}.
    with pytest.raises(KeyError, match=r"labeled=False.*columns=\{'label'"):
        op({"text": "hi"})

    # Rejects None, bool, np.bool_, float, bytes/bytearray/memoryview, str (with class_to_index hint).
    for bad in (
        None,
        True,
        np.bool_(False),
        1.5,
        np.array(True),
        b"\x01",
        bytearray(b"\x01\x02"),
        memoryview(b"\x01\x02"),
    ):
        with pytest.raises(TypeError):
            op({"label": bad})
    with pytest.raises(TypeError, match="class_to_index"):
        op({"label": "cat"})

    # Rejects negative, overflow, out-of-range.
    for bad_val in (-1, 5, 1 << 63):
        with pytest.raises(ValueError):
            op({"label": bad_val})

    # 1-D sequences/arrays point callers to multi_label.
    for seq in ([3], [1, 2], np.array([1, 2], dtype=np.int64)):
        with pytest.raises(ValueError, match=r"label_mode='multi_label'"):
            op({"label": seq})


def test_normalize_label_transform_multi_label_indices_and_multi_hot() -> None:
    # Constructor validation.
    with pytest.raises(ValueError, match="event_frames"):
        NormalizeLabelTransform(label_mode="event_frames", num_classes=4)
    with pytest.raises(ValueError, match="multi_label_encoding"):
        NormalizeLabelTransform(
            label_mode="single_label", multi_label_encoding="multi_hot"
        )
    with pytest.raises(TypeError):
        NormalizeLabelTransform(label_mode="multi_label", num_classes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NormalizeLabelTransform(label_mode="multi_label", num_classes=0)
    with pytest.raises(ValueError):
        NormalizeLabelTransform(label_mode="multi_label", num_classes=None)

    op_idx = NormalizeLabelTransform(
        label_mode="multi_label", num_classes=4, multi_label_encoding="indices"
    )
    # Empty sequence returns all-zero float32[C] without NumPy float64 coercion error.
    empty_out = op_idx({"label": []})["label"]
    assert empty_out.dtype == np.float32 and empty_out.shape == (4,)
    np.testing.assert_array_equal(empty_out, [0.0, 0.0, 0.0, 0.0])

    # Empty string "" MUST be rejected before len == 0!
    with pytest.raises(TypeError, match="class_to_index"):
        op_idx({"label": ""})
    for bad in (
        None,
        b"",
        bytearray(b"\x01\x02"),
        memoryview(b"\x01\x02"),
        {},
        True,
        np.array([0.0, 1.0]),
        [0, True],
        [np.bool_(True)],
    ):
        with pytest.raises(TypeError):
            op_idx({"label": bad})
    with pytest.raises(TypeError, match="class_to_index"):
        op_idx({"label": ["drama"]})

    np.testing.assert_array_equal(
        op_idx({"label": [1, 3]})["label"], [0.0, 1.0, 0.0, 1.0]
    )
    np.testing.assert_array_equal(
        op_idx({"label": np.array([0, 2], dtype=np.int64)})["label"],
        [1.0, 0.0, 1.0, 0.0],
    )
    # Duplicate indices hint at multi_label_encoding='multi_hot'.
    with pytest.raises(ValueError, match=r"multi_label_encoding='multi_hot'"):
        op_idx({"label": [1, 1]})
    with pytest.raises(ValueError, match=r"multi_label_encoding='multi_hot'"):
        op_idx({"label": np.array([0, 1, 0], dtype=np.int64)})
    with pytest.raises(ValueError):
        op_idx({"label": [-1]})
    with pytest.raises(ValueError):
        op_idx({"label": [4]})

    # multi_hot handles 2-class [1, 0], bools, and soft floats in [0, 1].
    op_hot = NormalizeLabelTransform(
        label_mode="multi_label", num_classes=2, multi_label_encoding="multi_hot"
    )
    for raw, expected in (
        ([1, 0], [1.0, 0.0]),
        ([True, False], [1.0, 0.0]),
        ([0.25, 0.75], [0.25, 0.75]),
        (np.array([0, 1], dtype=np.int64), [0.0, 1.0]),
    ):
        res = op_hot({"label": raw})["label"]
        assert res.dtype == np.float32
        np.testing.assert_allclose(res, expected)

    for bad_hot in ([1, 0, 1], [2, 0], [-0.1, 0.5], [0.5, float("nan")], [0.0, 1.1]):
        with pytest.raises(ValueError):
            op_hot({"label": bad_hot})
    for bad_hot_type in (
        ["a", "b"],
        bytearray(b"\x01\x00"),
        memoryview(b"\x01\x00"),
    ):
        with pytest.raises(TypeError):
            op_hot({"label": bad_hot_type})


def test_label_spec_helpers_validate_and_compile() -> None:
    assert (
        validate_label_spec_fields(
            labeled=True,
            label_mode="single_label",
            multi_label_encoding="indices",
            num_classes=10,
            one_hot_labels=False,
            label_smoothing=0,
            keep_hard_label_in_metadata=True,
        )
        == 0.0
    )
    with pytest.raises(ValueError, match="label_smoothing"):
        validate_label_spec_fields(
            labeled=True,
            label_mode="multi_label",
            multi_label_encoding="indices",
            num_classes=10,
            one_hot_labels=False,
            label_smoothing=0.1,
            keep_hard_label_in_metadata=True,
        )

    # Multi-label without num_classes fails at compile time naming .replace(num_classes=...).
    with pytest.raises(ValueError, match=r"\.replace\(num_classes="):
        compile_label_contract(
            mode="train",
            labeled=True,
            label_mode="multi_label",
            multi_label_encoding="indices",
            num_classes=None,
            one_hot_labels=False,
            label_smoothing=0.0,
            keep_hard_label_in_metadata=True,
        )

    # Eval disables label_smoothing so PrepareLabelsOp is not needed unless one_hot_labels=True.
    eval_c = compile_label_contract(
        mode="eval",
        labeled=True,
        label_mode="single_label",
        multi_label_encoding="indices",
        num_classes=None,
        one_hot_labels=False,
        label_smoothing=0.1,
        keep_hard_label_in_metadata=True,
    )
    assert eval_c.needs_prepare_labels is False
    assert eval_c.effective_smoothing == 0.0
    assert eval_c.device_label_spec == ArraySpec((None,), "int64")

    train_c = compile_label_contract(
        mode="train",
        labeled=True,
        label_mode="single_label",
        multi_label_encoding="indices",
        num_classes=5,
        one_hot_labels=False,
        label_smoothing=0.1,
        keep_hard_label_in_metadata=True,
    )
    assert train_c.needs_prepare_labels is True
    assert train_c.effective_smoothing == 0.1
    assert train_c.device_label_spec == ArraySpec((None, 5), "float32")


def test_resolved_artifacts_pipeline_plan_and_executed_config() -> None:
    empty = ResolvedArtifacts()
    assert empty.provenance == MappingProxyType({})
    assert empty.runtime == MappingProxyType({})

    opaque_handle = object()
    art = ResolvedArtifacts(
        provenance={"tokenizer": {"sha256": "abc", "tags": ["a", {"b": 1}]}},
        runtime={"tokenizer": opaque_handle},
    )
    assert isinstance(art.provenance, MappingProxyType)
    assert isinstance(art.provenance["tokenizer"], MappingProxyType)
    assert isinstance(art.provenance["tokenizer"]["tags"], tuple)
    assert isinstance(art.provenance["tokenizer"]["tags"][1], MappingProxyType)
    assert art.runtime["tokenizer"] is opaque_handle

    with pytest.raises(TypeError):
        ResolvedArtifacts(provenance="not-a-mapping")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ResolvedArtifacts(provenance={1: "non-str-key"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        ResolvedArtifacts(provenance={"x": float("nan")})
    with pytest.raises(TypeError):
        ResolvedArtifacts(runtime="not-a-mapping")  # type: ignore[arg-type]

    schema = BatchSchema({"x": ArraySpec((None,), "int32")})
    plan = PipelinePlan(
        host=HostStage(),
        device=_DummyDevice(),
        host_schema=schema,
        device_schema=schema,
        resolved_artifacts=art.provenance,
    )
    assert isinstance(plan.resolved_artifacts["tokenizer"], MappingProxyType)
    # replace() works when resolved_artifacts is already a MappingProxyType.
    replaced = replace(plan, layout="bl")
    assert replaced.resolved_artifacts == plan.resolved_artifacts

    # Pickle round-trip + v2.0 state backward-compatibility (no resolved_artifacts key).
    restored = pickle.loads(pickle.dumps(plan))
    assert restored.resolved_artifacts == plan.resolved_artifacts
    assert isinstance(restored.resolved_artifacts["tokenizer"], MappingProxyType)

    v20_state = plan.__getstate__()
    v20_state.pop("resolved_artifacts")
    v20_plan = PipelinePlan.__new__(PipelinePlan)
    v20_plan.__setstate__(v20_state)
    assert v20_plan.resolved_artifacts == MappingProxyType({})

    # ExecutedConfig omits resolved_artifacts when empty and includes when non-empty.
    spec = _DummySpec()
    opts = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
    topo = TopologySpec()
    cfg_none = ExecutedConfig.from_v2(
        spec=spec,
        source={"sources": ["x"]},
        loader_options=opts,
        topology=topo,
        backend_versions={},
    )
    cfg_empty = ExecutedConfig.from_v2(
        spec=spec,
        source={"sources": ["x"]},
        loader_options=opts,
        topology=topo,
        backend_versions={},
        resolved_artifacts={},
    )
    assert "resolved_artifacts" not in cfg_none.to_dict()["pipeline"]
    assert cfg_none.sha256() == cfg_empty.sha256()

    cfg_with = ExecutedConfig.from_v2(
        spec=spec,
        source={"sources": ["x"]},
        loader_options=opts,
        topology=topo,
        backend_versions={},
        resolved_artifacts=art.provenance,
    )
    assert (
        cfg_with.to_dict()["pipeline"]["resolved_artifacts"]["tokenizer"]["sha256"]
        == "abc"
    )
    assert cfg_with.sha256() != cfg_none.sha256()

    with pytest.raises(TypeError, match="resolved_artifacts"):
        ExecutedConfig.from_v2(
            spec=spec,
            source={"sources": ["x"]},
            loader_options=opts,
            topology=topo,
            backend_versions={},
            resolved_artifacts="bad",  # type: ignore[arg-type]
        )


def test_modality_and_corruption_modality_split() -> None:
    assert DatasetInfo("t", "text", "classification", "modernbert").modality == "text"
    assert (
        DatasetInfo("m", "multimodal", "retrieval", "clip_224").modality == "multimodal"
    )
    assert Modality != CorruptionModality

    for unsupported in ("text", "multimodal", "unknown"):
        with pytest.raises(ValueError, match="modality"):
            get_corruption_registry(unsupported)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="modality"):
            create_corruption_datasets(
                unsupported,  # type: ignore[arg-type]
                "dummy",
                _DummySpec(),
                corruption_types="blur",
                loader_options=LoaderOptions(global_batch_size=2, num_workers=0),
            )
