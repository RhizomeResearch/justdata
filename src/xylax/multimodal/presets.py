"""Built-in multimodal vision+text pipeline presets registered in ``PRESET_REGISTRY`` (JAX-free)."""

from __future__ import annotations

from xylax.core.registry import PRESET_REGISTRY
from xylax.multimodal.specs import VisionTextSpec
from xylax.text.specs import TextSpec, TokenizerConfig
from xylax.vision.specs import CLIP_NORM, VisionClassificationSpec

SIGLIP_NORM: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (0.5, 0.5, 0.5),
    (0.5, 0.5, 0.5),
)

_MULTIMODAL_PRESETS: dict[str, VisionTextSpec] = {
    "multimodal_fusion_224": VisionTextSpec(
        vision=VisionClassificationSpec(augment_type="none", labeled=False),
        text=TextSpec(
            tokenizer=None,
            max_length=512,
            train_truncation="head_tail",
            eval_truncation="head_tail",
            labeled=False,
        ),
        labeled=True,
        label_mode="single_label",
    ),
    "clip_224": VisionTextSpec(
        vision=VisionClassificationSpec(
            augment_type="none",
            labeled=False,
            val_resize_size=224,
            normalization_params=CLIP_NORM,
        ),
        text=TextSpec(
            tokenizer=TokenizerConfig.from_hf(
                "openai/clip-vit-base-patch32",
                revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
                pad_token_id=49407,
            ),
            max_length=77,
            train_truncation="head",
            eval_truncation="head",
            multi_text_policy="random_train_first_eval",
            labeled=False,
        ),
        labeled=False,
    ),
    "siglip2_224": VisionTextSpec(
        vision=VisionClassificationSpec(
            augment_type="none",
            labeled=False,
            val_resize_size=None,
            crop_type="none",
            interpolation="bilinear",
            normalization_params=SIGLIP_NORM,
        ),
        text=TextSpec(
            tokenizer=TokenizerConfig.from_hf(
                "google/siglip2-base-patch16-224",
                revision="75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
                pad_token_id=0,
                lowercase=True,
            ),
            max_length=64,
            train_truncation="head",
            eval_truncation="head",
            labeled=False,
        ),
        labeled=False,
    ),
    "biomedclip_224": VisionTextSpec(
        vision=VisionClassificationSpec(
            augment_type="none",
            labeled=False,
            val_resize_size=224,
            normalization_params=CLIP_NORM,
        ),
        text=TextSpec(
            tokenizer=TokenizerConfig.from_hf(
                "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                revision="9f341de24bfb00180f1b847274256e9b65a3a32e",
            ),
            max_length=256,
            train_truncation="head",
            eval_truncation="head",
            labeled=False,
        ),
        labeled=False,
    ),
}

for _name, _spec in _MULTIMODAL_PRESETS.items():
    PRESET_REGISTRY.register(_name, _spec)

__all__ = ["SIGLIP_NORM"]
