"""Built-in text pipeline presets registered into ``PRESET_REGISTRY`` (JAX-free)."""

from __future__ import annotations

from xylax.core.registry import PRESET_REGISTRY
from xylax.text.specs import TextSpec, TokenizerConfig

_TEXT_PRESETS: dict[str, TextSpec] = {
    "text_classification_512": TextSpec(),
    "text_multilabel_512": TextSpec(
        train_truncation="head_tail",
        eval_truncation="head_tail",
        head_ratio=0.5,
        label_mode="multi_label",
    ),
    "text_pair_512": TextSpec(
        text_pair=True,
        emit_token_type_ids=True,
    ),
    "modernbert": TextSpec(
        tokenizer=TokenizerConfig.from_hf(
            "answerdotai/ModernBERT-base",
            revision="8949b909ec900327062f0ebf497f51aef5e6f0c8",
        ),
        max_length=512,
        train_truncation="head_tail",
        eval_truncation="head_tail",
    ),
}

for _name, _spec in _TEXT_PRESETS.items():
    PRESET_REGISTRY.register(_name, _spec)

__all__: list[str] = []
