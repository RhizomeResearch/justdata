"""Pure-JAX model-family acoustic device compatibility ops (AST and EfficientAT/DyMN/PaSST)."""

from __future__ import annotations

from justdata.acoustic.device.compat.ast import (
    AST_MIX_LABEL,
    AST_MIX_LAMBDA,
    AST_MIX_WAVEFORM,
    ASTAddNoiseAndRollOp,
    ASTKaldiFbankOp,
    ASTMixWaveformsOp,
    ASTNormalizeFbankOp,
    ASTPadOrCropFbankOp,
    ASTSpecAugmentOp,
    ast_add_noise_and_roll,
    ast_frequency_mask,
    ast_kaldi_fbank,
    ast_mix_waveforms,
    ast_normalize_fbank,
    ast_pad_or_crop_fbank,
    ast_specaugment,
    ast_time_mask,
    ast_waveform_buffer_length,
)
from justdata.acoustic.device.compat.efficientat import (
    EfficientATLogMelOp,
    efficientat_logmel,
)

__all__ = [
    "AST_MIX_LABEL",
    "AST_MIX_LAMBDA",
    "AST_MIX_WAVEFORM",
    "ASTAddNoiseAndRollOp",
    "ASTKaldiFbankOp",
    "ASTMixWaveformsOp",
    "ASTNormalizeFbankOp",
    "ASTPadOrCropFbankOp",
    "ASTSpecAugmentOp",
    "EfficientATLogMelOp",
    "ast_add_noise_and_roll",
    "ast_frequency_mask",
    "ast_kaldi_fbank",
    "ast_mix_waveforms",
    "ast_normalize_fbank",
    "ast_pad_or_crop_fbank",
    "ast_specaugment",
    "ast_time_mask",
    "ast_waveform_buffer_length",
    "efficientat_logmel",
]
