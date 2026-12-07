"""Built-in vision PipelineSpec preset registrations (JAX-free)."""

from __future__ import annotations

from justdata.core.registry import PRESET_REGISTRY
from justdata.vision.specs import (
    IMAGENET_NORM,
    ColorJitterConfig,
    DenseGeometryConfig,
    IBOTMaskingConfig,
    PhotometricDistortionConfig,
    RandAugmentConfig,
    TrivialAugmentConfig,
    VisionClassificationSpec,
    VisionDINOv2Spec,
    VisionSegmentationSpec,
)

_CIFAR10_NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
_CIFAR100_NORM = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))


def _register_vision_presets() -> None:
    PRESET_REGISTRY.register(
        "_default",
        VisionClassificationSpec(
            image_size=224,
            val_resize_size="auto",
            crop_type="random_resized",
            interpolation="bicubic",
            augment_type="rand_augment",
            ra_config=RandAugmentConfig(
                num_layers=2,
                magnitude=9.0,
                cutout_const=40.0,
                translate_const=101.0,
            ),
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            mix_prob=1.0,
            switch_prob=0.5,
            label_smoothing=0.1,
            bce_target=False,
            random_erasing_prob=0.25,
            normalize_image=True,
            normalization_mode="mean_std",
            normalization_params=IMAGENET_NORM,
            permute_image=True,
        ),
        aliases=("imagenet", "imagenette", "stanford_dogs", "zenodo"),
    )

    cifar10_spec = VisionClassificationSpec(
        image_size=32,
        val_resize_size=None,
        crop_type="random_pad",
        padding=4,
        pad_mode="CONSTANT",
        interpolation="bilinear",
        augment_type="trivial_augment_wide",
        ta_config=TrivialAugmentConfig(wide=True),
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        mix_prob=1.0,
        switch_prob=0.5,
        label_smoothing=0.1,
        bce_target=False,
        random_erasing_prob=0.25,
        normalize_image=True,
        normalization_mode="mean_std",
        normalization_params=_CIFAR10_NORM,
        permute_image=True,
    )
    PRESET_REGISTRY.register("cifar", cifar10_spec, aliases=("cifar10",))
    PRESET_REGISTRY.register(
        "cifar100",
        cifar10_spec.replace(normalization_params=_CIFAR100_NORM),
    )

    PRESET_REGISTRY.register(
        "imagenet_resnet",
        VisionClassificationSpec(
            image_size=224,
            val_resize_size="auto",
            crop_type="random_resized",
            interpolation="bicubic",
            augment_type="color_jitter",
            color_jitter=ColorJitterConfig(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1,
                probability=1.0,
            ),
            mixup_alpha=0.2,
            cutmix_alpha=1.0,
            mix_prob=1.0,
            switch_prob=0.5,
            label_smoothing=0.1,
            bce_target=False,
            random_erasing_prob=0.25,
            normalize_image=True,
            normalization_mode="mean_std",
            normalization_params=IMAGENET_NORM,
            permute_image=True,
        ),
    )

    imagenet_rsb_ra = RandAugmentConfig(
        num_layers=2,
        magnitude=7.0,
        cutout_const=40.0,
        translate_const=101.0,
    )
    imagenet_a1 = VisionClassificationSpec(
        image_size=224,
        val_resize_size=None,
        crop_type="random_resized",
        interpolation="bicubic",
        augment_type="rand_augment",
        ra_config=imagenet_rsb_ra,
        mixup_alpha=0.2,
        cutmix_alpha=1.0,
        mix_prob=1.0,
        switch_prob=0.5,
        label_smoothing=0.1,
        bce_target=False,
        random_erasing_prob=0.35,
        normalize_image=True,
        normalization_mode="mean_std",
        normalization_params=IMAGENET_NORM,
        permute_image=True,
    )
    PRESET_REGISTRY.register("imagenet_a1", imagenet_a1)
    PRESET_REGISTRY.register(
        "imagenet_a2",
        imagenet_a1.replace(
            ra_config=imagenet_rsb_ra.replace(magnitude=6.0),
            random_erasing_prob=0.25,
        ),
    )
    PRESET_REGISTRY.register(
        "imagenet_a3",
        imagenet_a1.replace(
            train_image_size=160,
            val_resize_size=236,
            ra_config=imagenet_rsb_ra.replace(magnitude=6.0, translate_const=72.0),
            mixup_alpha=0.1,
            random_erasing_prob=0.0,
        ),
    )

    PRESET_REGISTRY.register(
        "dinov2",
        VisionDINOv2Spec(
            global_crop_size=224,
            local_crop_size=98,
            n_global_crops=2,
            n_local_crops=8,
            global_crop_scale=(0.32, 1.0),
            local_crop_scale=(0.05, 0.32),
            interpolation="bicubic",
            color_jitter=ColorJitterConfig(
                brightness=0.4,
                contrast=0.4,
                saturation=0.2,
                hue=0.1,
                probability=0.8,
            ),
            grayscale_prob=0.2,
            global_blur_probs=(1.0, 0.1),
            local_blur_prob=0.5,
            global_solarize_probs=(0.0, 0.2),
            local_solarize_prob=0.0,
            blur_sigma_range=(0.1, 2.0),
            ibot_masking=IBOTMaskingConfig(
                patch_size=14,
                mask_probability=0.5,
                mask_ratio_min_max=(0.1, 0.5),
                min_num_patches=4,
                max_num_patches=None,
                min_aspect=0.3,
                max_aspect=None,
            ),
            normalize_image=True,
            normalization_params=IMAGENET_NORM,
            permute_image=True,
        ),
    )

    wilds_base = VisionClassificationSpec(
        image_size=96,
        val_resize_size=None,
        crop_type="none",
        interpolation="bilinear",
        augment_type="none",
        mixup_alpha=0.0,
        cutmix_alpha=0.0,
        label_smoothing=0.0,
        random_erasing_prob=0.0,
        normalize_image=True,
        normalization_mode="mean_std",
        normalization_params=IMAGENET_NORM,
        permute_image=True,
    )
    for wilds_name, size in (
        ("wilds:camelyon17", 96),
        ("wilds:fmow", 224),
        ("wilds:iwildcam", 448),
    ):
        PRESET_REGISTRY.register(wilds_name, wilds_base.replace(image_size=size))

    wilds_rxrx1 = wilds_base.replace(
        image_size=256,
        crop_type="random_rot90_hflip",
        normalization_mode="per_image",
        normalization_params=None,
    )
    PRESET_REGISTRY.register("wilds:rxrx1", wilds_rxrx1)
    PRESET_REGISTRY.register(
        "wilds:camelyon17_strong",
        wilds_base.replace(
            image_size=96,
            crop_type="random_rot90_hflip",
            augment_type="color_jitter",
            color_jitter=ColorJitterConfig(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
                probability=1.0,
            ),
        ),
    )
    for wilds_name, size, cutout, translate in (
        ("wilds:fmow_strong", 224, 40.0, 101.0),
        ("wilds:iwildcam_strong", 448, 80.0, 203.0),
    ):
        PRESET_REGISTRY.register(
            wilds_name,
            wilds_base.replace(
                image_size=size,
                crop_type="resize_random_hflip",
                augment_type="rand_augment",
                ra_config=RandAugmentConfig(
                    num_layers=2,
                    magnitude=9.0,
                    cutout_const=cutout,
                    translate_const=translate,
                ),
            ),
        )
    PRESET_REGISTRY.register(
        "wilds:rxrx1_strong",
        wilds_rxrx1.replace(random_erasing_prob=0.25),
    )

    PRESET_REGISTRY.register(
        "kitti_road",
        VisionSegmentationSpec(
            recorded_geometry=False,
            geometry=None,
            eval_canvas=None,
            photometric=None,
            color_jitter=None,
            emit_semantic_targets=False,
            keep_original_mask=False,
            image_size=224,
            crop_type="random_resized",
            augment_type="rand_augment",
            ra_config=RandAugmentConfig(),
            ta_config=None,
            mask_fill_value=255,
            patch_align=False,
            patch_size=16,
            normalize_image=True,
            normalization_params=IMAGENET_NORM,
            permute_image=True,
        ),
    )

    for seg_name, scale_range, use_photometric in (
        ("segmentation_a3", (0.8, 1.25), False),
        ("segmentation_a2", (0.5, 2.0), True),
        ("segmentation_a1", (0.1, 2.0), True),
    ):
        PRESET_REGISTRY.register(
            seg_name,
            VisionSegmentationSpec(
                recorded_geometry=True,
                geometry=DenseGeometryConfig(
                    class_values=(),
                    ignore_value=255,
                    train_crop_size=512,
                    train_resize_range=None,
                    train_scale_range=scale_range,
                    horizontal_flip_probability=0.5,
                    eval_long_side=1024,
                    eval_upscale=False,
                    eval_canvas=None,
                    patch_size=16,
                    image_pad_mode="CONSTANT",
                    image_pad_value=(0.0, 0.0, 0.0),
                    image_antialias=True,
                ),
                eval_canvas=None,
                photometric=(
                    PhotometricDistortionConfig(
                        brightness=32.0 / 255.0,
                        contrast=0.5,
                        saturation=0.5,
                        hue=0.05,
                        probability=0.5,
                    )
                    if use_photometric
                    else None
                ),
                color_jitter=None,
                emit_semantic_targets=True,
                keep_original_mask=False,
                normalize_image=True,
                normalization_params=IMAGENET_NORM,
                permute_image=True,
            ),
        )


_register_vision_presets()
