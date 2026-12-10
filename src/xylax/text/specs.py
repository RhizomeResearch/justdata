"""JAX-free declarative text tokenizer configuration and ``TextSpec`` pipeline compiler."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
import os
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self, cast, get_args

from xylax.core.labels import compile_label_contract, validate_label_spec_fields
from xylax.core.protocols import (
    HOST_CUTPOINTS,
    ArraySpec,
    BatchSchema,
    DeviceOp,
    HostTransform,
    LabelMixMode,
    MixingScope,
    MultiLabelEncoding,
    PipelineMode,
)
from xylax.core.specs import (
    HostStage,
    PipelinePlan,
    PipelineSpec,
    ResolvedArtifacts,
    SelectInputKeys,
    _coerce_nested_config,
    _require_bool,
    _require_float,
    _require_int,
    _require_literal,
    _SerializableConfig,
    _validate_compile_args,
    coordinate_schema_fields,
)
from xylax.text.schema import (
    ATTENTION_MASK,
    INPUT_IDS,
    LABEL,
    METADATA,
    TEXT,
    TEXT_PAIR,
    TOKEN_TYPE_IDS,
)

TokenizerSourceKind = Literal["file", "hf", "pretokenized"]
TextTruncationMode = Literal["head", "head_tail", "random_window"]
TextEvalTruncationMode = Literal["head", "head_tail"]
MultiTextPolicy = Literal["first", "join", "random_train_first_eval"]

_MAX_INT32 = (1 << 31) - 1
_VALID_TOKENIZER_KINDS: frozenset[str] = frozenset(get_args(TokenizerSourceKind))
_VALID_TRAIN_TRUNCATIONS: frozenset[str] = frozenset(get_args(TextTruncationMode))
_VALID_EVAL_TRUNCATIONS: frozenset[str] = frozenset(get_args(TextEvalTruncationMode))
_VALID_MULTI_TEXT_POLICIES: frozenset[str] = frozenset(get_args(MultiTextPolicy))
_SUPPORTED_CUTPOINTS: tuple[str, ...] = HOST_CUTPOINTS

_FLAT_TOKEN_IDS = "_flat_token_ids"
_TOKEN_OFFSETS = "_token_offsets"
_TOKEN_IDS = "_token_ids"
_TOKEN_TYPE_IDS = "_token_type_ids"


def _validate_relative_hf_filename(filename: Any) -> str:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(
            f"TokenizerConfig.filename must be a non-empty relative path; got {filename!r}."
        )
    if "\x00" in filename:
        raise ValueError("TokenizerConfig.filename must not contain null bytes.")
    if "\\" in filename:
        raise ValueError(
            f"TokenizerConfig.filename must use forward slashes ('/'), not backslashes: {filename!r}."
        )
    posix_path = PurePosixPath(filename)
    if (
        filename.startswith("/")
        or posix_path.is_absolute()
        or Path(filename).is_absolute()
    ):
        raise ValueError(
            f"TokenizerConfig.filename must be a relative path; got {filename!r}."
        )
    if ".." in posix_path.parts:
        raise ValueError(
            f"TokenizerConfig.filename must not contain '..' traversal segments: {filename!r}."
        )
    return filename


@dataclass(frozen=True)
class TokenizerConfig(_SerializableConfig):
    """Frozen, JSON-serializable tokenizer source specification with tagged constructors."""

    kind: TokenizerSourceKind
    path: str | None = None
    repo_id: str | None = None
    revision: str | None = None
    filename: str | None = None
    pad_token_id: int | None = None
    lowercase: bool = False
    add_special_tokens: bool = True

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        *,
        pad_token_id: int | None = None,
        lowercase: bool = False,
        add_special_tokens: bool = True,
    ) -> Self:
        return cls(
            kind="file",
            path=os.fspath(path),
            pad_token_id=pad_token_id,
            lowercase=lowercase,
            add_special_tokens=add_special_tokens,
        )

    @classmethod
    def from_hf(
        cls,
        repo_id: str,
        *,
        revision: str | None = None,
        filename: str = "tokenizer.json",
        pad_token_id: int | None = None,
        lowercase: bool = False,
        add_special_tokens: bool = True,
    ) -> Self:
        return cls(
            kind="hf",
            repo_id=repo_id,
            revision=revision,
            filename=filename,
            pad_token_id=pad_token_id,
            lowercase=lowercase,
            add_special_tokens=add_special_tokens,
        )

    @classmethod
    def pretokenized(cls, *, pad_token_id: int = 0) -> Self:
        return cls(
            kind="pretokenized",
            path=None,
            repo_id=None,
            revision=None,
            filename=None,
            pad_token_id=pad_token_id,
            lowercase=False,
            add_special_tokens=False,
        )

    def validate(self) -> Self:
        _require_literal("kind", self.kind, _VALID_TOKENIZER_KINDS)
        _require_bool("lowercase", self.lowercase)
        _require_bool("add_special_tokens", self.add_special_tokens)

        if self.pad_token_id is not None:
            _require_int(
                "pad_token_id", self.pad_token_id, minimum=0, maximum=_MAX_INT32
            )

        if self.kind == "file":
            if isinstance(self.path, os.PathLike):
                object.__setattr__(self, "path", os.fspath(self.path))
            if not isinstance(self.path, str) or not self.path.strip():
                raise ValueError(
                    "TokenizerConfig(kind='file') requires a non-empty path."
                )
            if self.repo_id is not None:
                raise ValueError(
                    "TokenizerConfig(kind='file') forbids repo_id; use TokenizerConfig.from_hf(...)."
                )
            if self.revision is not None:
                raise ValueError(
                    "TokenizerConfig(kind='file') forbids revision; use TokenizerConfig.from_hf(...)."
                )
            if self.filename is not None:
                raise ValueError(
                    "TokenizerConfig(kind='file') forbids filename; pass the full file path."
                )
        elif self.kind == "hf":
            if not isinstance(self.repo_id, str) or not self.repo_id.strip():
                raise ValueError(
                    "TokenizerConfig(kind='hf') requires a non-empty repo_id."
                )
            if self.path is not None:
                raise ValueError(
                    "TokenizerConfig(kind='hf') forbids path; use TokenizerConfig.from_file(...)."
                )
            if self.revision is not None and (
                not isinstance(self.revision, str) or not self.revision.strip()
            ):
                raise ValueError(
                    f"TokenizerConfig.revision must be a non-empty string or None; got {self.revision!r}."
                )
            _validate_relative_hf_filename(self.filename)
        else:
            if self.path is not None:
                raise ValueError("TokenizerConfig(kind='pretokenized') forbids path.")
            if self.repo_id is not None:
                raise ValueError(
                    "TokenizerConfig(kind='pretokenized') forbids repo_id."
                )
            if self.revision is not None:
                raise ValueError(
                    "TokenizerConfig(kind='pretokenized') forbids revision."
                )
            if self.filename is not None:
                raise ValueError(
                    "TokenizerConfig(kind='pretokenized') forbids filename."
                )
            if self.pad_token_id is None:
                raise ValueError(
                    "TokenizerConfig(kind='pretokenized') requires pad_token_id >= 0."
                )
            if self.lowercase:
                raise ValueError(
                    "TokenizerConfig(kind='pretokenized') requires lowercase=False."
                )
            if self.add_special_tokens:
                raise ValueError(
                    "TokenizerConfig(kind='pretokenized') requires add_special_tokens=False."
                )
        return self


def _collect_text_backend_versions(kind: TokenizerSourceKind | None) -> dict[str, str]:
    if kind is None or kind == "pretokenized":
        return {}
    versions: dict[str, str] = {}
    try:
        versions["tokenizers"] = package_version("tokenizers")
    except PackageNotFoundError:
        pass
    if kind == "hf":
        try:
            versions["huggingface_hub"] = package_version("huggingface-hub")
        except PackageNotFoundError:
            pass
    return dict(sorted(versions.items()))


@dataclass(frozen=True)
class TextSpec(PipelineSpec):
    """Declarative text tokenization, windowing, and label preparation pipeline spec."""

    tokenizer: TokenizerConfig | None = None
    max_length: int = 512
    train_truncation: TextTruncationMode = "head"
    eval_truncation: TextEvalTruncationMode = "head"
    head_ratio: float = 0.5
    text_pair: bool = False
    multi_text_policy: MultiTextPolicy = "first"
    multi_text_separator: str = "\n\n"
    emit_token_type_ids: bool = False
    labeled: bool = True
    label_mode: LabelMixMode = "single_label"
    multi_label_encoding: MultiLabelEncoding = "indices"
    num_classes: int | None = None
    one_hot_labels: bool = False
    label_smoothing: float = 0.0
    keep_hard_label_in_metadata: bool = True

    def validate(self) -> Self:
        tok = _coerce_nested_config(
            "tokenizer", TokenizerConfig, self.tokenizer, allow_none=True
        )
        object.__setattr__(self, "tokenizer", tok)
        _require_int("max_length", self.max_length, minimum=4)
        _require_literal(
            "train_truncation", self.train_truncation, _VALID_TRAIN_TRUNCATIONS
        )
        _require_literal(
            "eval_truncation", self.eval_truncation, _VALID_EVAL_TRUNCATIONS
        )
        object.__setattr__(
            self,
            "head_ratio",
            _require_float(
                "head_ratio",
                self.head_ratio,
                minimum=0.0,
                maximum=1.0,
                strict_min=True,
                strict_max=True,
            ),
        )
        _require_bool("text_pair", self.text_pair)
        _require_literal(
            "multi_text_policy", self.multi_text_policy, _VALID_MULTI_TEXT_POLICIES
        )
        if not isinstance(self.multi_text_separator, str):
            raise TypeError(
                "multi_text_separator must be a str; "
                f"got {type(self.multi_text_separator).__name__}."
            )
        _require_bool("emit_token_type_ids", self.emit_token_type_ids)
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

        if self.text_pair:
            if self.train_truncation != "head":
                raise ValueError(
                    "train_truncation must be 'head' when text_pair=True; "
                    f"got {self.train_truncation!r}."
                )
            if self.eval_truncation != "head":
                raise ValueError(
                    "eval_truncation must be 'head' when text_pair=True; "
                    f"got {self.eval_truncation!r}."
                )
            if self.multi_text_policy != "first":
                raise ValueError(
                    "multi_text_policy must be 'first' when text_pair=True; "
                    f"got {self.multi_text_policy!r}."
                )
            if tok is not None and tok.kind == "pretokenized":
                raise ValueError(
                    "text_pair=True is forbidden with TokenizerConfig.pretokenized(...)."
                )
        if tok is not None and tok.kind == "pretokenized":
            if self.multi_text_policy != "first":
                raise ValueError(
                    "multi_text_policy must be 'first' with TokenizerConfig.pretokenized(...); "
                    f"got {self.multi_text_policy!r}."
                )
        return self

    def backend_versions(self) -> dict[str, str]:
        kind = None if self.tokenizer is None else self.tokenizer.kind
        return _collect_text_backend_versions(kind)

    def resolve_artifacts(
        self,
        *,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> ResolvedArtifacts:
        if self.tokenizer is None:
            raise ValueError(
                "TextSpec.tokenizer is None; configure a tokenizer via "
                "spec.replace(tokenizer=...) before resolving or compiling."
            )
        if self.tokenizer.kind == "pretokenized":
            return ResolvedArtifacts()
        from xylax.text.host.tokenizer import resolve_tokenizer

        return resolve_tokenizer(
            self.tokenizer,
            max_length=self.max_length,
            text_pair=self.text_pair,
            data_dir=data_dir,
        )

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
        _validate_compile_args(
            mode,
            start_cutpoint,
            mixing_scope,
            data_shards,
            supported_cutpoints=_SUPPORTED_CUTPOINTS,
        )
        if self.tokenizer is None:
            raise ValueError(
                "TextSpec.tokenizer is None; configure a tokenizer via "
                "spec.replace(tokenizer=...) before compiling."
            )
        if not isinstance(artifacts, ResolvedArtifacts):
            raise TypeError(
                "artifacts must be a ResolvedArtifacts instance; "
                f"got {type(artifacts).__name__}."
            )

        is_pretokenized = self.tokenizer.kind == "pretokenized"
        runtime: Any = None
        if not is_pretokenized:
            if "tokenizer" not in artifacts.runtime:
                raise ValueError(
                    "compile_with_artifacts requires resolved tokenizer artifacts; "
                    "call spec.resolve_artifacts(data_dir=...) first."
                )
            from xylax.text.host.tokenizer import _ResolvedTokenizerRuntime

            runtime = artifacts.runtime["tokenizer"]
            if not isinstance(runtime, _ResolvedTokenizerRuntime):
                raise TypeError(
                    "artifacts.runtime['tokenizer'] must be a _ResolvedTokenizerRuntime."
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

        is_multi_candidate = (
            mode == "train" and self.multi_text_policy == "random_train_first_eval"
        )
        is_random_window = mode == "train" and self.train_truncation == "random_window"
        is_path_b = is_multi_candidate or is_random_window
        effective_truncation: TextTruncationMode = (
            self.train_truncation if mode == "train" else self.eval_truncation
        )

        host_stage = self._build_host_stage(
            start_cutpoint=start_cutpoint,
            is_pretokenized=is_pretokenized,
            is_path_b=is_path_b,
            is_multi_candidate=is_multi_candidate,
            effective_truncation=effective_truncation,
            runtime=runtime,
            label_transform=label_contract.host_transform,
        )

        from xylax.jax.stages import DeviceStage

        device_ops: tuple[DeviceOp, ...] = ()
        if label_contract.needs_prepare_labels:
            from xylax.jax.mixing import PrepareLabelsOp

            prep_op = PrepareLabelsOp.from_contract(label_contract)
            assert prep_op is not None
            device_ops = (prep_op,)
        device_stage = DeviceStage(ops=device_ops)

        host_fields: dict[str, Any] = {
            **coordinate_schema_fields(),
            INPUT_IDS: ArraySpec((None, self.max_length), "int32"),
            ATTENTION_MASK: ArraySpec((None, self.max_length), "bool"),
        }
        if self.emit_token_type_ids:
            host_fields[TOKEN_TYPE_IDS] = ArraySpec((None, self.max_length), "int32")

        device_fields = dict(host_fields)
        if label_contract.host_label_spec is not None:
            host_fields[LABEL] = label_contract.host_label_spec
        if label_contract.device_label_spec is not None:
            device_fields[LABEL] = label_contract.device_label_spec

        return PipelinePlan(
            host=host_stage,
            device=device_stage,
            host_schema=BatchSchema(host_fields),
            device_schema=BatchSchema(device_fields),
            supported_cutpoints=_SUPPORTED_CUTPOINTS,
            num_repeats=1,
            layout=None,
            resolved_artifacts=artifacts.provenance,
        )

    def _build_host_stage(
        self,
        *,
        start_cutpoint: str | None,
        is_pretokenized: bool,
        is_path_b: bool,
        is_multi_candidate: bool,
        effective_truncation: TextTruncationMode,
        runtime: Any,
        label_transform: HostTransform | None,
    ) -> HostStage:
        if start_cutpoint == "host_ready":
            return HostStage(preprocess=(), augment=(), required_input_keys=())

        from xylax.text.host.transforms import (
            PackPretokenizedTextOp,
            SampleWindowAndFrameOp,
            TokenizeAndPackTextOp,
            TokenizeUnwindowedTextOp,
        )

        augment: tuple[HostTransform, ...] = ()
        if is_path_b:
            if is_pretokenized:
                assert (
                    self.tokenizer is not None
                    and self.tokenizer.pad_token_id is not None
                )
                augment = (
                    SampleWindowAndFrameOp(
                        max_length=self.max_length,
                        truncation=effective_truncation,
                        head_ratio=self.head_ratio,
                        pad_token_id=self.tokenizer.pad_token_id,
                        emit_token_type_ids=self.emit_token_type_ids,
                        multi_candidate=False,
                    ),
                )
            else:
                augment = (
                    SampleWindowAndFrameOp(
                        max_length=self.max_length,
                        truncation=effective_truncation,
                        head_ratio=self.head_ratio,
                        pad_token_id=runtime.pad_token_id,
                        prefix_ids=runtime.prefix_ids,
                        suffix_ids=runtime.suffix_ids,
                        prefix_type_ids=runtime.prefix_type_ids,
                        suffix_type_ids=runtime.suffix_type_ids,
                        emit_token_type_ids=self.emit_token_type_ids,
                        multi_candidate=is_multi_candidate,
                    ),
                )

        if start_cutpoint == "host_preprocessed":
            req: list[tuple[str, ...]] = []
            if is_path_b:
                if is_multi_candidate:
                    req.extend([(_FLAT_TOKEN_IDS,), (_TOKEN_OFFSETS,)])
                else:
                    req.append((_TOKEN_IDS,))
                    if is_pretokenized and self.emit_token_type_ids:
                        req.append((_TOKEN_TYPE_IDS,))
            else:
                req.extend([(INPUT_IDS,), (ATTENTION_MASK,)])
                if self.emit_token_type_ids:
                    req.append((TOKEN_TYPE_IDS,))
            if self.labeled:
                req.append((LABEL,))
            return HostStage(
                preprocess=(),
                augment=augment,
                required_input_keys=tuple(req),
            )

        accepted: set[str]
        required: list[tuple[str, ...]]
        if is_pretokenized:
            accepted = {ATTENTION_MASK, INPUT_IDS, METADATA, TOKEN_TYPE_IDS}
            required = [(INPUT_IDS,)]
            assert (
                self.tokenizer is not None and self.tokenizer.pad_token_id is not None
            )
            text_op: HostTransform = PackPretokenizedTextOp(
                max_length=self.max_length,
                truncation=effective_truncation,
                head_ratio=self.head_ratio,
                pad_token_id=self.tokenizer.pad_token_id,
                emit_token_type_ids=self.emit_token_type_ids,
                unwindowed=is_path_b,
            )
        else:
            accepted = {METADATA, TEXT}
            required = [(TEXT,)]
            if self.text_pair:
                accepted.add(TEXT_PAIR)
                required.append((TEXT_PAIR,))
            if is_path_b:
                text_op = TokenizeUnwindowedTextOp(
                    runtime=runtime,
                    multi_text_policy=self.multi_text_policy,
                    multi_text_separator=self.multi_text_separator,
                )
            else:
                text_op = TokenizeAndPackTextOp(
                    runtime=runtime,
                    max_length=self.max_length,
                    truncation=cast(TextEvalTruncationMode, effective_truncation),
                    head_ratio=self.head_ratio,
                    text_pair=self.text_pair,
                    multi_text_policy=self.multi_text_policy,
                    multi_text_separator=self.multi_text_separator,
                    emit_token_type_ids=self.emit_token_type_ids,
                )

        if self.labeled:
            accepted.add(LABEL)
            required.append((LABEL,))

        preprocess: list[HostTransform] = [
            SelectInputKeys(tuple(sorted(accepted))),
            text_op,
        ]
        if label_transform is not None:
            preprocess.append(label_transform)

        return HostStage(
            preprocess=tuple(preprocess),
            augment=augment,
            required_input_keys=tuple(required),
        )


__all__ = [
    "MultiTextPolicy",
    "TextEvalTruncationMode",
    "TextSpec",
    "TextTruncationMode",
    "TokenizerConfig",
    "TokenizerSourceKind",
]
