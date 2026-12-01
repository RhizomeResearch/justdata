"""Acoustic modality package with eager JAX-free registration and lazy PEP 562 exports."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Eagerly import JAX-free registration, spec, schema, and NumPy metric modules.
from justdata.acoustic import configs, datasets, evals, presets, schema
from justdata.acoustic.configs import (
    AdditiveNoiseConfig,
    AudioBatchMixStyleConfig,
    AudioCutMixSpecConfig,
    AudioMixupConfig,
    AudioPreprocessConfig,
    AudioPreset,
    AudioWavMixConfig,
    CodecSimulationConfig,
    DynamicRangeCompressionConfig,
    FeatureNormConfig,
    FrontendConfig,
    LabelTransformConfig,
    LogCompressionConfig,
    MelConfig,
    RandomClippingConfig,
    RandomGainConfig,
    RandomTimeShiftConfig,
    RIRConvolutionConfig,
    SegmentStrategyConfig,
    SpeedPerturbConfig,
    STFTConfig,
    compute_num_frames,
    default_output_key,
    expected_audio_static_shape,
    frontend_output_kind,
    unbatched_shape_for_layout,
)
from justdata.acoustic.datasets import (
    AUDIO_CLASSIFICATION_MULTI_LABEL,
    AUDIO_CLASSIFICATION_SINGLE_LABEL,
    AUDIO_EVENT_DETECTION,
    AUDIO_RETRIEVAL,
    AUDIO_SELF_SUPERVISED,
    AUDIO_TEXT_PAIR,
)
from justdata.acoustic.evals import (
    confusion_matrix,
    macro_classwise_accuracy,
    per_device_accuracy,
    per_scene_accuracy,
)
from justdata.acoustic.presets import (
    AST_MIX_LABEL,
    AST_MIX_LAMBDA,
    AST_MIX_WAVEFORM,
    AST_RECIPE_CONFIGS,
    AST_REFERENCE_COMMIT,
    DCASE_CLASSES,
    PATCH_GRID,
    PATCHOUT,
    ast_audioset_16k_10s_fbank128,
    ast_esc50_16k_5s_fbank128,
    ast_frontend,
    ast_speechcommands_16k_1s_fbank128,
    ced_base_16k_logmel64,
    ced_frontend,
    ced_mini_16k_logmel64,
    ced_small_16k_logmel64,
    ced_tiny_16k_logmel64,
    dcase2025_task1_ced_16k_1s,
    dcase2025_task1_dymn_32k_1s,
    dcase2025_task1_efficientat_32k_1s,
    dcase2025_task1_efficientat_32k_1s_repeat_to_10s,
    dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s,
    dcase2025_task1_passt_32k_1s,
    dcase2025_task1_passt_32k_1s_repeat_to_10s,
    dcase2025_task1_passt_32k_1s_zero_pad_to_10s,
    dymn_32k_10s_logmel128,
    efficientat_32k_10s_logmel128,
    efficientat_frontend,
    panns_cnn14_16k_10s_logmel64,
    panns_cnn14_32k_10s_logmel64,
    panns_frontend,
    passt_32k_10s_logmel128,
    passt_frontend,
)
from justdata.acoustic.schema import (
    AUDIO,
    CLIP_ID,
    DATASET,
    DURATION,
    END_TIME,
    EXAMPLE_ID,
    FEATURES,
    FILENAME,
    LABEL,
    METADATA,
    ORIGINAL_SAMPLE_RATE,
    PATH,
    SAMPLE_RATE,
    SOURCE_ID,
    SPLIT,
    START_TIME,
    WAVEFORM,
    WAVEFORM_LENGTH,
    AudioSample,
)
from justdata.core.filters import (
    MetadataFilter,
    filter_by_metadata,
    groupby_metadata,
)

if TYPE_CHECKING:
    from justdata.acoustic import corruptions, dcase2025, device, host, stats
    from justdata.acoustic.corruptions import (
        CorruptedAudioSpec,
        CorruptedSpectrogramSpec,
        apply_audio_corruption,
        create_audio_corruption_datasets,
        get_audio_corruption,
        has_audio_corruption,
        list_audio_corruption_versions,
        list_audio_corruptions,
        register_audio_corruption,
    )
    from justdata.acoustic.dcase2025 import (
        DCASE2025RecordSource,
        DCASE2025Task1Adapter,
        SplitLeakageError,
        allow_stats_on_split,
        assert_stats_allowed,
        dcase2025_task1_adapter,
        known_train_devices,
        load_dcase2025_task1_splits,
        make_source_dataset,
        make_target_dataset,
        parse_city_from_row,
        parse_device_from_row,
        parse_scene_from_row,
        parse_source_recording_id,
        real_devices,
        simulated_devices,
    )
    from justdata.acoustic.stats import compute_feature_stats

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "corruptions",
        "dcase2025",
        "device",
        "host",
        "stats",
    }
)

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "CorruptedAudioSpec": (
        "justdata.acoustic.corruptions",
        "CorruptedAudioSpec",
    ),
    "CorruptedSpectrogramSpec": (
        "justdata.acoustic.corruptions",
        "CorruptedSpectrogramSpec",
    ),
    "DCASE2025RecordSource": (
        "justdata.acoustic.host.sources.dcase2025",
        "DCASE2025RecordSource",
    ),
    "DCASE2025Task1Adapter": (
        "justdata.acoustic.host.sources.dcase2025",
        "DCASE2025Task1Adapter",
    ),
    "SplitLeakageError": (
        "justdata.acoustic.host.sources.dcase2025",
        "SplitLeakageError",
    ),
    "allow_stats_on_split": (
        "justdata.acoustic.host.sources.dcase2025",
        "allow_stats_on_split",
    ),
    "apply_audio_corruption": (
        "justdata.acoustic.corruptions",
        "apply_audio_corruption",
    ),
    "assert_stats_allowed": (
        "justdata.acoustic.host.sources.dcase2025",
        "assert_stats_allowed",
    ),
    "compute_feature_stats": (
        "justdata.acoustic.stats",
        "compute_feature_stats",
    ),
    "create_audio_corruption_datasets": (
        "justdata.acoustic.corruptions",
        "create_audio_corruption_datasets",
    ),
    "dcase2025_task1_adapter": (
        "justdata.acoustic.host.sources.dcase2025",
        "dcase2025_task1_adapter",
    ),
    "get_audio_corruption": (
        "justdata.acoustic.corruptions",
        "get_audio_corruption",
    ),
    "has_audio_corruption": (
        "justdata.acoustic.corruptions",
        "has_audio_corruption",
    ),
    "known_train_devices": (
        "justdata.acoustic.host.sources.dcase2025",
        "known_train_devices",
    ),
    "list_audio_corruption_versions": (
        "justdata.acoustic.corruptions",
        "list_audio_corruption_versions",
    ),
    "list_audio_corruptions": (
        "justdata.acoustic.corruptions",
        "list_audio_corruptions",
    ),
    "load_dcase2025_task1_splits": (
        "justdata.acoustic.host.sources.dcase2025",
        "load_dcase2025_task1_splits",
    ),
    "make_source_dataset": (
        "justdata.acoustic.dcase2025",
        "make_source_dataset",
    ),
    "make_target_dataset": (
        "justdata.acoustic.dcase2025",
        "make_target_dataset",
    ),
    "parse_city_from_row": (
        "justdata.acoustic.host.sources.dcase2025",
        "parse_city_from_row",
    ),
    "parse_device_from_row": (
        "justdata.acoustic.host.sources.dcase2025",
        "parse_device_from_row",
    ),
    "parse_scene_from_row": (
        "justdata.acoustic.host.sources.dcase2025",
        "parse_scene_from_row",
    ),
    "parse_source_recording_id": (
        "justdata.acoustic.host.sources.dcase2025",
        "parse_source_recording_id",
    ),
    "real_devices": (
        "justdata.acoustic.host.sources.dcase2025",
        "real_devices",
    ),
    "register_audio_corruption": (
        "justdata.acoustic.corruptions",
        "register_audio_corruption",
    ),
    "simulated_devices": (
        "justdata.acoustic.host.sources.dcase2025",
        "simulated_devices",
    ),
}

__all__ = [
    "AST_MIX_LABEL",
    "AST_MIX_LAMBDA",
    "AST_MIX_WAVEFORM",
    "AST_RECIPE_CONFIGS",
    "AST_REFERENCE_COMMIT",
    "AUDIO",
    "AUDIO_CLASSIFICATION_MULTI_LABEL",
    "AUDIO_CLASSIFICATION_SINGLE_LABEL",
    "AUDIO_EVENT_DETECTION",
    "AUDIO_RETRIEVAL",
    "AUDIO_SELF_SUPERVISED",
    "AUDIO_TEXT_PAIR",
    "CLIP_ID",
    "DATASET",
    "DCASE_CLASSES",
    "DURATION",
    "END_TIME",
    "EXAMPLE_ID",
    "FEATURES",
    "FILENAME",
    "LABEL",
    "METADATA",
    "ORIGINAL_SAMPLE_RATE",
    "PATCHOUT",
    "PATCH_GRID",
    "PATH",
    "SAMPLE_RATE",
    "SOURCE_ID",
    "SPLIT",
    "START_TIME",
    "WAVEFORM",
    "WAVEFORM_LENGTH",
    "AdditiveNoiseConfig",
    "AudioBatchMixStyleConfig",
    "AudioCutMixSpecConfig",
    "AudioMixupConfig",
    "AudioPreprocessConfig",
    "AudioPreset",
    "AudioSample",
    "AudioWavMixConfig",
    "CodecSimulationConfig",
    "CorruptedAudioSpec",
    "CorruptedSpectrogramSpec",
    "DCASE2025RecordSource",
    "DCASE2025Task1Adapter",
    "DynamicRangeCompressionConfig",
    "FeatureNormConfig",
    "FrontendConfig",
    "LabelTransformConfig",
    "LogCompressionConfig",
    "MelConfig",
    "MetadataFilter",
    "RIRConvolutionConfig",
    "RandomClippingConfig",
    "RandomGainConfig",
    "RandomTimeShiftConfig",
    "STFTConfig",
    "SegmentStrategyConfig",
    "SpeedPerturbConfig",
    "SplitLeakageError",
    "allow_stats_on_split",
    "apply_audio_corruption",
    "assert_stats_allowed",
    "ast_audioset_16k_10s_fbank128",
    "ast_esc50_16k_5s_fbank128",
    "ast_frontend",
    "ast_speechcommands_16k_1s_fbank128",
    "ced_base_16k_logmel64",
    "ced_frontend",
    "ced_mini_16k_logmel64",
    "ced_small_16k_logmel64",
    "ced_tiny_16k_logmel64",
    "compute_feature_stats",
    "compute_num_frames",
    "configs",
    "confusion_matrix",
    "corruptions",
    "create_audio_corruption_datasets",
    "datasets",
    "dcase2025",
    "dcase2025_task1_adapter",
    "dcase2025_task1_ced_16k_1s",
    "dcase2025_task1_dymn_32k_1s",
    "dcase2025_task1_efficientat_32k_1s",
    "dcase2025_task1_efficientat_32k_1s_repeat_to_10s",
    "dcase2025_task1_efficientat_32k_1s_zero_pad_to_10s",
    "dcase2025_task1_passt_32k_1s",
    "dcase2025_task1_passt_32k_1s_repeat_to_10s",
    "dcase2025_task1_passt_32k_1s_zero_pad_to_10s",
    "default_output_key",
    "device",
    "dymn_32k_10s_logmel128",
    "efficientat_32k_10s_logmel128",
    "efficientat_frontend",
    "evals",
    "expected_audio_static_shape",
    "filter_by_metadata",
    "frontend_output_kind",
    "get_audio_corruption",
    "groupby_metadata",
    "has_audio_corruption",
    "host",
    "known_train_devices",
    "list_audio_corruption_versions",
    "list_audio_corruptions",
    "load_dcase2025_task1_splits",
    "macro_classwise_accuracy",
    "make_source_dataset",
    "make_target_dataset",
    "panns_cnn14_16k_10s_logmel64",
    "panns_cnn14_32k_10s_logmel64",
    "panns_frontend",
    "parse_city_from_row",
    "parse_device_from_row",
    "parse_scene_from_row",
    "parse_source_recording_id",
    "passt_32k_10s_logmel128",
    "passt_frontend",
    "per_device_accuracy",
    "per_scene_accuracy",
    "presets",
    "real_devices",
    "register_audio_corruption",
    "schema",
    "simulated_devices",
    "stats",
    "unbatched_shape_for_layout",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f"justdata.acoustic.{name}")
        globals()[name] = module
        return module
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
