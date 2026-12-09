"""Built-in vision data recipes. References and model-side contracts: docs/presets.md."""

from __future__ import annotations

from xylax.core.registry import PRESET_REGISTRY
from xylax.vision.annotations import CITYSCAPES_LABEL_IDS
from xylax.vision.host.sources._catalog import (
    SHIFT_INSTANCE_CLASS_VALUES,
    SHIFT_SEMANTIC_CLASS_VALUES,
)
from xylax.vision.specs import (
    CameraTargetConfig,
    ColorJitterConfig,
    DenseGeometryConfig,
    DepthTargetConfig,
    FlowTargetConfig,
    IBOTMaskingConfig,
    InstanceTargetConfig,
    PanopticTargetConfig,
    PhotometricDistortionConfig,
    RandAugmentConfig,
    SemanticTargetConfig,
    TrivialAugmentConfig,
    UncertaintyTargetConfig,
    VisionClassificationSpec,
    VisionDenseSpec,
    VisionDINOv2Spec,
    VisionPairedSegmentationSpec,
)

_CIFAR10_NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
_CIFAR100_NORM = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
_CLIP_NORM = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

# Native category IDs in cocodataset/panopticapi's panoptic_coco_categories.json.
_COCO_THINGS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86,
    87, 88, 89, 90,
)  # fmt: skip
_COCO_STUFF = (
    92, 93, 95, 100, 107, 109, 112, 118, 119, 122, 125, 128, 130, 133, 138, 141,
    144, 145, 147, 148, 149, 151, 154, 155, 156, 159, 161, 166, 168, 171, 175,
    176, 177, 178, 180, 181, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193,
    194, 195, 196, 197, 198, 199, 200,
)  # fmt: skip


def _register_classification() -> None:
    register = PRESET_REGISTRY.register
    transfer = VisionClassificationSpec(augment_type="none")
    register("transfer_224", transfer)
    register(
        "grayscale_28",
        transfer.replace(
            image_size=28,
            val_resize_size=None,
            crop_type="none",
            normalize_image=False,
            num_classes=10,
        ),
    )
    register(
        "clip_image_224",
        transfer.replace(
            labeled=False, val_resize_size=224, normalization_params=_CLIP_NORM
        ),
    )

    cifar = transfer.replace(
        image_size=32,
        val_resize_size=None,
        crop_type="random_pad",
        padding=4,
        interpolation="bilinear",
        normalization_params=_CIFAR10_NORM,
        num_classes=10,
    )
    strong = cifar.replace(
        augment_type="trivial_augment_wide",
        ta_config=TrivialAugmentConfig(),
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        label_smoothing=0.1,
        random_erasing_prob=0.25,
    )
    register("cifar10_standard", cifar)
    register(
        "cifar100_standard",
        cifar.replace(num_classes=100, normalization_params=_CIFAR100_NORM),
    )
    register("cifar", strong, aliases=("cifar10",))
    register(
        "cifar100", strong.replace(num_classes=100, normalization_params=_CIFAR100_NORM)
    )

    imagenet = VisionClassificationSpec(
        num_classes=1000,
        ra_config=RandAugmentConfig(translate_const=101.0),
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        label_smoothing=0.1,
        random_erasing_prob=0.25,
    )
    register("_default", imagenet, aliases=("imagenet",))
    register(
        "imagenet_resnet",
        imagenet.replace(
            augment_type="color_jitter",
            ra_config=None,
            color_jitter=ColorJitterConfig(0.4, 0.4, 0.4, 0.1, 1.0),
            mixup_alpha=0.2,
        ),
    )
    # RSB §3 treats both classes selected by a mix as present in its BCE targets.
    ra = RandAugmentConfig(
        magnitude=7, magnitude_std=0.5, prob_to_apply=0.5, timm_increasing=True
    )
    a1 = imagenet.replace(
        val_resize_size=235,
        ra_config=ra,
        num_repeats=3,
        mixup_alpha=0.2,
        bce_target=True,
        random_erasing_prob=0.0,
    )
    a2 = a1.replace(mixup_alpha=0.1, label_smoothing=0.0)
    register("imagenet_a1", a1)
    register("imagenet_a2", a2)
    register(
        "imagenet_a3",
        a2.replace(
            train_image_size=160, num_repeats=1, ra_config=ra.replace(magnitude=6)
        ),
    )


def _register_ssl() -> None:
    register = PRESET_REGISTRY.register
    register(
        "mae",
        VisionClassificationSpec(
            labeled=False, crop_scale=(0.2, 1.0), augment_type="none"
        ),
    )
    dino = VisionDINOv2Spec()
    register("dinov2", dino)
    register(
        "dino",
        dino.replace(
            local_crop_size=96,
            global_crop_scale=(0.4, 1.0),
            local_crop_scale=(0.05, 0.4),
            ibot_masking=None,
        ),
    )
    register(
        "simsiam",
        dino.replace(
            n_local_crops=0,
            interpolation="bilinear",
            global_crop_scale=(0.2, 1.0),
            color_jitter=ColorJitterConfig(0.4, 0.4, 0.4, 0.1, 0.8),
            global_blur_probs=(0.5, 0.5),
            global_solarize_probs=(0.0, 0.0),
            ibot_masking=None,
        ),
    )
    register(
        "ibot_vitb16",
        dino.replace(
            local_crop_size=96,
            n_local_crops=10,
            global_crop_scale=(0.25, 1.0),
            local_crop_scale=(0.05, 0.25),
            ibot_masking=IBOTMaskingConfig(
                patch_size=16, min_num_patches=16, independent_crops=True
            ),
        ),
    )


def _register_wilds() -> None:
    register = PRESET_REGISTRY.register
    base = VisionClassificationSpec(
        val_resize_size=None,
        crop_type="none",
        interpolation="bilinear",
        augment_type="none",
    )
    camelyon = base.replace(image_size=96, num_classes=2)
    register("wilds:camelyon17", camelyon)
    register(
        "wilds:camelyon17_strong",
        camelyon.replace(
            crop_type="random_rot90_hflip",
            augment_type="color_jitter",
            color_jitter=ColorJitterConfig(0.2, 0.2, 0.2, 0.05, 1.0),
        ),
    )
    for name, classes, size, cutout, translate in (
        ("fmow", 62, 224, 40.0, 101.0),
        ("iwildcam", 182, 448, 80.0, 203.0),
    ):
        spec = base.replace(image_size=size, num_classes=classes)
        register(f"wilds:{name}", spec)
        register(
            f"wilds:{name}_strong",
            spec.replace(
                crop_type="resize_random_hflip",
                augment_type="rand_augment",
                ra_config=RandAugmentConfig(
                    cutout_const=cutout, translate_const=translate
                ),
            ),
        )
    rxrx = base.replace(
        image_size=256,
        num_classes=1139,
        crop_type="random_rot90_hflip",
        normalization_mode="sample_std",
        normalization_params=None,
    )
    register("wilds:rxrx1", rxrx)
    register("wilds:rxrx1_strong", rxrx.replace(random_erasing_prob=0.25))


def _register_dense() -> None:
    register = PRESET_REGISTRY.register
    register(
        "kitti_road",
        VisionPairedSegmentationSpec(
            augment_type="rand_augment", ra_config=RandAugmentConfig()
        ),
    )
    geometry = DenseGeometryConfig(
        train_resize_range=None, train_scale_range=(0.5, 2.0)
    )
    a2 = VisionDenseSpec(geometry=geometry, photometric=PhotometricDistortionConfig())
    register("segmentation_a2", a2)
    shift_instances = InstanceTargetConfig(
        class_values=SHIFT_INSTANCE_CLASS_VALUES, track_ids=True
    )
    detection = a2.replace(
        instances=shift_instances,
        camera=CameraTargetConfig(extrinsics=True),
    )
    register("shift_detection", detection)
    register(
        "shift_multitask",
        detection.replace(
            semantic=SemanticTargetConfig(
                class_values=SHIFT_SEMANTIC_CLASS_VALUES[1:],
                ignore_value=0,
                expand_masks=False,
            ),
            instances=shift_instances.replace(masks=True, boxes_3d=True),
            depth=DepthTargetConfig(),
            flow=FlowTargetConfig(),
        ),
    )
    register(
        "segmentation_a1",
        a2.replace(geometry=geometry.replace(train_scale_range=(0.1, 2.0))),
    )
    register(
        "segmentation_a3",
        a2.replace(
            geometry=geometry.replace(train_scale_range=(0.8, 1.25)), photometric=None
        ),
    )

    city = DenseGeometryConfig(
        train_crop_size=1024,
        train_resize_range=(512, 2048),
        eval_long_side=2048,
        eval_canvas=(1024, 2048),
    )
    for name, size, threshold in (
        ("real_iad_anomaly", 1024, 1),
        ("polypgen_semantic", 512, 128),
    ):
        register(
            name,
            VisionDenseSpec(
                geometry=DenseGeometryConfig(
                    train_crop_size=size,
                    train_resize_range=None,
                    train_scale_range=(1.0, 1.0),
                    eval_long_side=size,
                    eval_upscale=True,
                ),
                semantic=SemanticTargetConfig(
                    class_values=(0, 1),
                    foreground_threshold=threshold,
                    expand_masks=False,
                ),
            ),
        )
    driving = VisionDenseSpec(
        geometry=city.replace(
            train_crop_size=768, eval_long_side=1920, eval_canvas=(1088, 1920)
        ),
        semantic=SemanticTargetConfig(
            class_values=tuple(range(19)), expand_masks=False
        ),
        uncertainty=UncertaintyTargetConfig(levels=(0, 1)),
    )
    register("acdc_semantic", driving)
    muses = driving.replace(uncertainty=UncertaintyTargetConfig(levels=(0, 127, 255)))
    register("muses_semantic", muses)
    register(
        "muses_panoptic",
        muses.replace(
            semantic=None,
            panoptic=PanopticTargetConfig(
                class_values=CITYSCAPES_LABEL_IDS,
                thing_class_values=CITYSCAPES_LABEL_IDS[11:],
                max_segments=64,
                emit_targets=False,
            ),
        ),
    )
    register(
        "cityscapes_semantic",
        a2.replace(
            geometry=city,
            semantic=SemanticTargetConfig(
                class_values=tuple(range(19)),
                encoding="cityscapes_label_ids",
                expand_masks=False,
            ),
        ),
    )
    register(
        "kitti_road_semantic",
        a2.replace(
            geometry=DenseGeometryConfig(
                train_resize_range=(256, 512),
                eval_long_side=1280,
                eval_canvas=(384, 1280),
            ),
            semantic=SemanticTargetConfig(
                class_values=(0, 1), encoding="kitti_road_rgb", expand_masks=False
            ),
        ),
    )
    register(
        "ade20k_semantic",
        a2.replace(
            geometry=DenseGeometryConfig(train_resize_range=(256, 1024)),
            semantic=SemanticTargetConfig(
                class_values=tuple(range(1, 151)), ignore_value=0, expand_masks=False
            ),
        ),
    )
    register(
        "coco_panoptic_lsj",
        VisionDenseSpec(
            geometry=geometry.replace(
                train_crop_size=1024, train_scale_range=(0.1, 2.0)
            ),
            panoptic=PanopticTargetConfig(
                class_values=_COCO_THINGS + _COCO_STUFF, thing_class_values=_COCO_THINGS
            ),
        ),
    )


_register_classification()
_register_ssl()
_register_wilds()
_register_dense()
