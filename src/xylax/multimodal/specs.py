"""JAX-free declarative ``VisionTextSpec`` composing vision and text specs and branch plan merger."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from typing import Any, Self

from xylax.core.labels import (
    CompiledLabelContract,
    compile_label_contract,
    validate_label_spec_fields,
)
from xylax.core.protocols import (
    ArraySpec,
    BatchSchema,
    DeviceOp,
    HostTransform,
    LabelMixMode,
    MixingScope,
    MultiLabelEncoding,
    PipelineMode,
)
from xylax.core.registry import PRESET_REGISTRY
from xylax.core.specs import (
    HostStage,
    PipelinePlan,
    PipelineSpec,
    ResolvedArtifacts,
    SelectInputKeys,
    _coerce_nested_config,
    _validate_compile_args,
    coordinate_schema_fields,
)
from xylax.multimodal.schema import IMAGE, LABEL
from xylax.text.specs import TextSpec, TokenizerConfig
from xylax.vision.specs import VisionClassificationSpec

_COORDINATE_KEYS: frozenset[str] = frozenset(
    coordinate_schema_fields(include_repetition_index=True).keys()
)


def _strip_select_input_keys(
    ops: tuple[HostTransform, ...], *, branch_name: str
) -> tuple[tuple[str, ...], tuple[HostTransform, ...]]:
    if not ops or not isinstance(ops[0], SelectInputKeys):
        raise ValueError(
            f"{branch_name} branch full preprocess plan must begin with SelectInputKeys."
        )
    return ops[0].accepted_keys, ops[1:]


def _merge_batch_schemas(
    vision_schema: BatchSchema,
    text_schema: BatchSchema,
    *,
    label_spec: ArraySpec | None,
) -> BatchSchema:
    leaves: dict[tuple[str, ...], ArraySpec] = {}
    for path, spec in vision_schema.to_leaves():
        leaves[path] = spec
    for path, spec in text_schema.to_leaves():
        if path in leaves:
            if len(path) == 1 and path[0] in _COORDINATE_KEYS:
                if leaves[path] != spec:
                    raise ValueError(
                        f"Branch schema mismatch on coordinate leaf {path[0]!r}: "
                        f"{leaves[path]} vs {spec}."
                    )
                continue
            raise ValueError(
                f"Branch schema collision on non-coordinate leaf key {'.'.join(path)!r}."
            )
        leaves[path] = spec
    if label_spec is not None:
        if (LABEL,) in leaves:
            raise ValueError("Branch schema collision on leaf key 'label'.")
        leaves[(LABEL,)] = label_spec
    return BatchSchema.from_leaves(leaves.items())


def _merge_branch_plans(
    vision_plan: PipelinePlan,
    text_plan: PipelinePlan,
    *,
    start_cutpoint: str | None,
    labeled: bool,
    label_contract: CompiledLabelContract,
) -> PipelinePlan:
    if start_cutpoint is None:
        v_keys, v_body = _strip_select_input_keys(
            vision_plan.host.preprocess, branch_name="vision"
        )
        t_keys, t_body = _strip_select_input_keys(
            text_plan.host.preprocess, branch_name="text"
        )
        accepted = set(v_keys) | set(t_keys)
        if labeled:
            accepted.add(LABEL)
        preprocess: list[HostTransform] = [
            SelectInputKeys(tuple(sorted(accepted))),
            *v_body,
            *t_body,
        ]
        if label_contract.host_transform is not None:
            preprocess.append(label_contract.host_transform)
        augment = (*vision_plan.host.augment, *text_plan.host.augment)
        required_input_keys = (
            *vision_plan.host.required_input_keys,
            *text_plan.host.required_input_keys,
            *(((LABEL,),) if labeled else ()),
        )
        host_stage = HostStage(
            preprocess=tuple(preprocess),
            augment=augment,
            required_input_keys=required_input_keys,
        )
    elif start_cutpoint == "host_preprocessed":
        augment = (*vision_plan.host.augment, *text_plan.host.augment)
        required_input_keys = (
            (IMAGE,),
            *text_plan.host.required_input_keys,
            *(((LABEL,),) if labeled else ()),
        )
        host_stage = HostStage(
            preprocess=(),
            augment=augment,
            required_input_keys=required_input_keys,
        )
    else:
        host_stage = HostStage(preprocess=(), augment=(), required_input_keys=())

    from xylax.jax.stages import DeviceStage

    if not isinstance(vision_plan.device, DeviceStage):
        raise TypeError(
            f"Expected vision branch DeviceStage; got {type(vision_plan.device).__name__}."
        )
    if not isinstance(text_plan.device, DeviceStage):
        raise TypeError(
            f"Expected text branch DeviceStage; got {type(text_plan.device).__name__}."
        )

    device_ops: list[DeviceOp] = [*vision_plan.device.ops, *text_plan.device.ops]
    if label_contract.needs_prepare_labels:
        from xylax.jax.mixing import PrepareLabelsOp

        prep_op = PrepareLabelsOp.from_contract(label_contract)
        assert prep_op is not None
        device_ops.append(prep_op)
    device_stage = DeviceStage(ops=tuple(device_ops))

    host_schema = _merge_batch_schemas(
        vision_plan.host_schema,
        text_plan.host_schema,
        label_spec=label_contract.host_label_spec,
    )
    device_schema = _merge_batch_schemas(
        vision_plan.device_schema,
        text_plan.device_schema,
        label_spec=label_contract.device_label_spec,
    )
    supported_cutpoints = tuple(
        cp
        for cp in vision_plan.supported_cutpoints
        if cp in text_plan.supported_cutpoints
    )
    return PipelinePlan(
        host=host_stage,
        device=device_stage,
        host_schema=host_schema,
        device_schema=device_schema,
        supported_cutpoints=supported_cutpoints,
        num_repeats=1,
        layout=None,
        view_descriptors=vision_plan.view_descriptors,
        resolved_artifacts=text_plan.resolved_artifacts,
    )


@dataclass(frozen=True)
class VisionTextSpec(PipelineSpec):
    """Composite vision+text pipeline spec merging ``VisionClassificationSpec`` and ``TextSpec``."""

    vision: VisionClassificationSpec
    text: TextSpec
    labeled: bool = True
    label_mode: LabelMixMode = "single_label"
    multi_label_encoding: MultiLabelEncoding = "indices"
    num_classes: int | None = None
    one_hot_labels: bool = False
    label_smoothing: float = 0.0
    keep_hard_label_in_metadata: bool = True

    def validate(self) -> Self:
        vision = _coerce_nested_config(
            "vision", VisionClassificationSpec, self.vision, allow_none=False
        )
        assert vision is not None
        text = _coerce_nested_config("text", TextSpec, self.text, allow_none=False)
        assert text is not None
        object.__setattr__(self, "vision", vision)
        object.__setattr__(self, "text", text)

        if vision.labeled:
            raise ValueError(
                "VisionTextSpec.vision must have labeled=False (configure labels on VisionTextSpec)."
            )
        if vision.label_mode != "single_label":
            raise ValueError(
                "VisionTextSpec.vision must have label_mode='single_label'."
            )
        if vision.num_classes is not None:
            raise ValueError(
                "VisionTextSpec.vision must have num_classes=None (configure num_classes on VisionTextSpec)."
            )
        if vision.one_hot_labels:
            raise ValueError("VisionTextSpec.vision must have one_hot_labels=False.")
        if vision.bce_target:
            raise ValueError("VisionTextSpec.vision must have bce_target=False.")
        if vision.mixup_alpha != 0.0 or vision.cutmix_alpha != 0.0:
            raise ValueError(
                "VisionTextSpec.vision must have mixup_alpha=0.0 and cutmix_alpha=0.0."
            )
        if vision.label_smoothing != 0.0:
            raise ValueError("VisionTextSpec.vision must have label_smoothing=0.0.")
        if vision.augment_eval:
            raise ValueError("VisionTextSpec.vision must have augment_eval=False.")
        if vision.num_repeats != 1:
            raise ValueError("VisionTextSpec.vision must have num_repeats=1.")
        if (
            vision.eval_view_config is not None
            and vision.eval_view_config.is_multi_view
        ):
            raise ValueError(
                "VisionTextSpec.vision does not support multi-view eval_view_config "
                "(num_views must be 1)."
            )

        if text.labeled:
            raise ValueError(
                "VisionTextSpec.text must have labeled=False (configure labels on VisionTextSpec)."
            )
        if text.label_mode != "single_label":
            raise ValueError("VisionTextSpec.text must have label_mode='single_label'.")
        if text.num_classes is not None:
            raise ValueError(
                "VisionTextSpec.text must have num_classes=None (configure num_classes on VisionTextSpec)."
            )
        if text.multi_label_encoding != "indices":
            raise ValueError(
                "VisionTextSpec.text must have multi_label_encoding='indices'."
            )
        if text.one_hot_labels:
            raise ValueError("VisionTextSpec.text must have one_hot_labels=False.")
        if text.label_smoothing != 0.0:
            raise ValueError("VisionTextSpec.text must have label_smoothing=0.0.")

        smoothing = validate_label_spec_fields(
            labeled=self.labeled,
            label_mode=self.label_mode,
            multi_label_encoding=self.multi_label_encoding,
            num_classes=self.num_classes,
            one_hot_labels=self.one_hot_labels,
            label_smoothing=self.label_smoothing,
            keep_hard_label_in_metadata=self.keep_hard_label_in_metadata,
        )
        object.__setattr__(self, "label_smoothing", smoothing)
        return self

    @classmethod
    def from_branches(
        cls,
        vision: VisionClassificationSpec | str,
        text: TextSpec | str,
        *,
        labeled: bool = True,
        label_mode: LabelMixMode = "single_label",
        multi_label_encoding: MultiLabelEncoding = "indices",
        num_classes: int | None = None,
        one_hot_labels: bool = False,
        label_smoothing: float = 0.0,
        keep_hard_label_in_metadata: bool = True,
    ) -> Self:
        """Compose unimodal vision and text specs (or preset names), resetting unimodal target settings."""
        if isinstance(vision, str):
            resolved_vision = PRESET_REGISTRY.get(vision)
            if not isinstance(resolved_vision, VisionClassificationSpec):
                raise TypeError(
                    f"Preset {vision!r} is {type(resolved_vision).__name__}, "
                    "expected VisionClassificationSpec."
                )
            vision = resolved_vision
        elif not isinstance(vision, VisionClassificationSpec):
            raise TypeError(
                f"vision must be a VisionClassificationSpec or preset name; got {type(vision).__name__}."
            )

        if isinstance(text, str):
            resolved_text = PRESET_REGISTRY.get(text)
            if not isinstance(resolved_text, TextSpec):
                raise TypeError(
                    f"Preset {text!r} is {type(resolved_text).__name__}, expected TextSpec."
                )
            text = resolved_text
        elif not isinstance(text, TextSpec):
            raise TypeError(
                f"text must be a TextSpec or preset name; got {type(text).__name__}."
            )

        clean_vision = vision.replace(
            labeled=False,
            label_mode="single_label",
            num_classes=None,
            mixup_alpha=0.0,
            cutmix_alpha=0.0,
            label_smoothing=0.0,
            one_hot_labels=False,
            bce_target=False,
            augment_eval=False,
            num_repeats=1,
        )
        clean_text = text.replace(
            labeled=False,
            label_mode="single_label",
            multi_label_encoding="indices",
            num_classes=None,
            one_hot_labels=False,
            label_smoothing=0.0,
        )
        return cls(
            vision=clean_vision,
            text=clean_text,
            labeled=labeled,
            label_mode=label_mode,
            multi_label_encoding=multi_label_encoding,
            num_classes=num_classes,
            one_hot_labels=one_hot_labels,
            label_smoothing=label_smoothing,
            keep_hard_label_in_metadata=keep_hard_label_in_metadata,
        )

    def with_tokenizer(
        self, tokenizer: TokenizerConfig | Mapping[str, Any] | None
    ) -> Self:
        """Return a copy with ``self.text.tokenizer`` replaced."""
        return self.replace(text=self.text.replace(tokenizer=tokenizer))

    def backend_versions(self) -> dict[str, str]:
        merged = {
            **self.vision.backend_versions(),
            **self.text.backend_versions(),
        }
        return dict(sorted(merged.items()))

    def resolve_artifacts(
        self,
        *,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> ResolvedArtifacts:
        if self.text.tokenizer is None:
            raise ValueError(
                "VisionTextSpec.text.tokenizer is None; configure a tokenizer via "
                "spec.with_tokenizer(...) before resolving or compiling."
            )
        return self.text.resolve_artifacts(data_dir=data_dir)

    def compile(
        self,
        mode: PipelineMode,
        *,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        return self.compile_with_artifacts(
            mode,
            artifacts=self.resolve_artifacts(data_dir=None),
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )

    def compile_with_artifacts(
        self,
        mode: PipelineMode,
        *,
        artifacts: ResolvedArtifacts,
        start_cutpoint: str | None = None,
        mixing_scope: MixingScope = "per_device",
        data_shards: int = 1,
    ) -> PipelinePlan:
        _validate_compile_args(mode, start_cutpoint, mixing_scope, data_shards)
        if self.text.tokenizer is None:
            raise ValueError(
                "VisionTextSpec.text.tokenizer is None; configure a tokenizer via "
                "spec.with_tokenizer(...) before compiling."
            )
        label_contract = compile_label_contract(
            mode=mode,
            labeled=self.labeled,
            label_mode=self.label_mode,
            multi_label_encoding=self.multi_label_encoding,
            num_classes=self.num_classes,
            one_hot_labels=self.one_hot_labels,
            label_smoothing=self.label_smoothing,
            keep_hard_label_in_metadata=self.keep_hard_label_in_metadata,
            label_key=LABEL,
        )
        vision_plan = self.vision.compile(
            mode,
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )
        text_plan = self.text.compile_with_artifacts(
            mode,
            artifacts=artifacts,
            start_cutpoint=start_cutpoint,
            mixing_scope=mixing_scope,
            data_shards=data_shards,
        )
        return _merge_branch_plans(
            vision_plan,
            text_plan,
            start_cutpoint=start_cutpoint,
            labeled=self.labeled,
            label_contract=label_contract,
        )


__all__ = ["VisionTextSpec"]
