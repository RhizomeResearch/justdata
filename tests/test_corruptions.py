"""Tests for v2.0.0 vision corruption registry, standard/Mini-C operators, and HostTransforms."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import json
import math
import pickle

import numpy as np
import pytest

from justdata.core.cache import _describe_transform
from justdata.core.registry import VISION_CORRUPTION_REGISTRY, get_corruption_registry
from justdata.vision.host.corruptions import (
    atmosphere as v2_atmosphere,
    blur as v2_blur,
    digital as v2_digital,
    exposure as v2_exposure,
    noise as v2_noise,
    standard as v2_standard,
    weather as v2_weather,
)
from justdata.vision.host.corruptions.continuous import (
    VisionCorruptionStackTransform,
    apply_corruption_at,
    apply_corruption_stack,
    corruption_stack_identity,
    resolve_parameters,
)
from justdata.vision.host.corruptions.registry import (
    CorruptionDescriptor,
    VisionCorruptionTransform,
    _unregister_corruption,
    apply_corruption,
    apply_minic_corruption,
    get_corruption_descriptor,
    list_corruption_descriptors,
    list_corruption_versions,
    list_corruptions,
    register_corruption,
    rng_from_seed,
    severity_table,
    stable_int64_hash,
)
from justdata.vision.host.horizon import Horizon

STANDARD_CORRUPTIONS = (
    "brightness_reduction",
    "contrast_reduction",
    "gaussian_blur",
    "gaussian_noise",
    "jpeg_compression",
)
LEGACY_MINIC_CORRUPTIONS = ("blur", "digital", "noise", "weather")
CONDITION_CORRUPTIONS = (
    "haze",
    "lens_droplets",
    "low_light",
    "motion_blur",
    "overexposure",
    "rain",
    "shot_noise",
    "sun_glitter",
    "white_balance_cool",
    "white_balance_warm",
)
SEED = np.array([17, 29], dtype=np.int32)
GAUSSIAN_NOISE_IDENTITY = (
    "gaussian_noise@2.0.0:sha256:"
    "7134d8e59d2e77cb731eb65963ae33f659ecc7e4da132465779b8825ed775bc3"
)


def _image(height: int = 17, width: int = 19) -> np.ndarray:
    return (
        (np.arange(height * width * 3, dtype=np.int32) % 256)
        .astype(np.uint8)
        .reshape(height, width, 3)
    )


def _severity_parameter(descriptor: CorruptionDescriptor, name: str) -> tuple:
    return tuple(
        dict(parameters)[name] for _level, parameters in descriptor.severity_parameters
    )


def _test_descriptor(name: str, version: str = "2.0.0") -> CorruptionDescriptor:
    return CorruptionDescriptor(
        name=name,
        version=version,
        input_domain="test_uint8_hwc",
        input_dtypes=("uint8",),
        output_domain="test_uint8_hwc",
        output_shape="same_as_input_hwc",
        output_dtype="uint8",
        severity_values=(1,),
        severity_parameters=((1, (("value", 1),)),),
        uses_randomness=False,
        seed_contract="caller_supplied_stateless_seed; ignored",
        clipping_policy="clip_float32_to_closed_interval_0_255",
        rounding_policy="clip_then_round_half_to_even",
        implementation="test_only",
    )


def test_all_three_vision_corruption_families_registered_at_2_0_0() -> None:
    assert get_corruption_registry("vision") is VISION_CORRUPTION_REGISTRY
    expected = set(
        LEGACY_MINIC_CORRUPTIONS + STANDARD_CORRUPTIONS + CONDITION_CORRUPTIONS
    )
    assert expected.issubset(set(list_corruptions()))
    descriptors = list_corruption_descriptors()
    assert expected == {descriptor.name for descriptor in descriptors}
    for descriptor in descriptors:
        assert descriptor.version == "2.0.0"
        assert descriptor.identity.startswith(f"{descriptor.name}@2.0.0:sha256:")
        assert f"{descriptor.name}@2.0.0" in VISION_CORRUPTION_REGISTRY


def test_required_descriptors_are_plain_immutable_and_uniquely_identified() -> None:
    descriptors = [
        get_corruption_descriptor(name, "2.0.0") for name in STANDARD_CORRUPTIONS
    ]
    assert len({descriptor.identity for descriptor in descriptors}) == len(descriptors)

    for descriptor in descriptors:
        assert json.loads(descriptor.to_json()) == descriptor.to_dict()
        assert descriptor.input_domain
        assert descriptor.output_domain
        assert descriptor.output_shape == "same_as_input_hwc"
        assert descriptor.output_dtype == "uint8"
        assert descriptor.severity_values == (1, 2, 3, 4, 5)
        assert descriptor.clipping_policy
        assert descriptor.rounding_policy
        assert descriptor.implementation
        with pytest.raises(FrozenInstanceError):
            descriptor.version = "3.0.0"  # type: ignore[misc]


def test_required_descriptor_severity_tables_are_exact() -> None:
    blur = get_corruption_descriptor("gaussian_blur", "2.0.0")
    noise = get_corruption_descriptor("gaussian_noise", "2.0.0")
    jpeg = get_corruption_descriptor("jpeg_compression", "2.0.0")
    contrast = get_corruption_descriptor("contrast_reduction", "2.0.0")
    brightness = get_corruption_descriptor("brightness_reduction", "2.0.0")

    assert _severity_parameter(blur, "sigma_pixels") == (0.5, 1.0, 2.0, 3.0, 4.0)
    assert _severity_parameter(noise, "standard_deviation_unit_range") == (
        0.01,
        0.02,
        0.04,
        0.08,
        0.16,
    )
    assert _severity_parameter(jpeg, "quality") == (90, 75, 55, 35, 15)
    assert _severity_parameter(contrast, "factor") == (0.9, 0.75, 0.6, 0.45, 0.3)
    assert _severity_parameter(contrast, "center_0_255") == (
        127.5,
        127.5,
        127.5,
        127.5,
        127.5,
    )
    assert _severity_parameter(brightness, "factor") == (0.9, 0.8, 0.7, 0.6, 0.5)

    for descriptor in (blur, noise, contrast, brightness):
        assert descriptor.clipping_policy == "clip_float32_to_closed_interval_0_255"
        assert descriptor.rounding_policy == "clip_then_round_half_to_even"
    assert (
        dict(blur.implementation_parameters)["border_mode"]
        == "reflect_101_without_repeating_edge"
    )
    assert (
        dict(blur.implementation_parameters)["kernel_radius_formula"]
        == "ceil_3_times_sigma"
    )
    assert dict(noise.implementation_parameters)["random_algorithm"] == "pcg64"


def test_jpeg_descriptor_declares_codec_settings() -> None:
    descriptor = get_corruption_descriptor("jpeg_compression", "2.0.0")
    settings = dict(descriptor.implementation_parameters)
    assert settings["encode_color_mode"] == "rgb"
    assert settings["chroma_downsampling"] is True
    assert settings["subsampling"] == "4:2:0"
    assert settings["optimize_size"] is False
    assert settings["progressive"] is False
    assert settings["decode_channels"] == 3
    assert "not_cross_version" in settings["byte_guarantee"]


def test_descriptor_lookup_and_version_enumeration_require_exact_version() -> None:
    assert list_corruption_versions("gaussian_noise") == ("2.0.0",)
    with pytest.raises(ValueError, match="gaussian_noise@1.0.0"):
        get_corruption_descriptor("gaussian_noise", "1.0.0")
    with pytest.raises(ValueError, match="gaussian_noise@1.0.0"):
        apply_corruption(
            _image(),
            name="gaussian_noise",
            version="1.0.0",
            severity=1,
            seed=SEED,
        )


def test_duplicate_name_version_registration_is_thread_safe() -> None:
    name = "_test_threadsafe_versioned_corruption"
    descriptor = _test_descriptor(name)

    def implementation(image, severity, seed):
        del severity, seed
        return image

    def attempt_registration() -> str:
        try:
            register_corruption(name, descriptor=descriptor)(implementation)
            return "registered"
        except ValueError:
            return "duplicate"

    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(
                executor.map(lambda _index: attempt_registration(), range(8))
            )
        assert results.count("registered") == 1
        assert results.count("duplicate") == 7
    finally:
        _unregister_corruption(name, descriptor.version)


@pytest.mark.parametrize("name", STANDARD_CORRUPTIONS)
@pytest.mark.parametrize("severity", [1, 5])
def test_apply_required_corruption_preserves_shape_and_uint8(
    name: str, severity: int
) -> None:
    result = apply_corruption(
        _image(),
        name=name,
        version="2.0.0",
        severity=severity,
        seed=SEED,
    )
    assert result.shape == (17, 19, 3)
    assert result.dtype == np.uint8


@pytest.mark.parametrize("name", STANDARD_CORRUPTIONS)
def test_required_corruption_same_seed_same_output(name: str) -> None:
    first = apply_corruption(
        _image(),
        name=name,
        version="2.0.0",
        severity=3,
        seed=SEED,
    )
    second = apply_corruption(
        _image(),
        name=name,
        version="2.0.0",
        severity=3,
        seed=(17, 29),
    )
    np.testing.assert_array_equal(first, second)


def test_gaussian_noise_different_seed_changes_exact_output() -> None:
    first = apply_corruption(
        _image(),
        name="gaussian_noise",
        version="2.0.0",
        severity=3,
        seed=(1, 2),
    )
    second = apply_corruption(
        _image(),
        name="gaussian_noise",
        version="2.0.0",
        severity=3,
        seed=(1, 3),
    )
    assert not np.array_equal(first, second)


def test_nonrandom_corruption_accepts_and_ignores_valid_seed() -> None:
    first = apply_corruption(
        _image(),
        name="brightness_reduction",
        version="2.0.0",
        severity=3,
        seed=(1, 2),
    )
    second = apply_corruption(
        _image(),
        name="brightness_reduction",
        version="2.0.0",
        severity=3,
        seed=(8, 9),
    )
    np.testing.assert_array_equal(first, second)


def test_rounding_is_half_to_even_and_output_is_clipped() -> None:
    image = np.array([[[1, 3, 5], [253, 254, 255]]], dtype=np.uint8)
    result = apply_corruption(
        image,
        name="brightness_reduction",
        version="2.0.0",
        severity=5,
        seed=SEED,
    )
    np.testing.assert_array_equal(result, [[[0, 2, 2], [126, 127, 128]]])

    noisy = apply_corruption(
        np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8),
        name="gaussian_noise",
        version="2.0.0",
        severity=5,
        seed=SEED,
    )
    assert noisy.dtype == np.uint8
    assert int(noisy.min()) >= 0
    assert int(noisy.max()) <= 255


@pytest.mark.parametrize("severity", [0, 6])
def test_generic_corruption_rejects_invalid_severity_before_execution(
    severity: int,
) -> None:
    with pytest.raises(ValueError, match="severity"):
        apply_corruption(
            _image(),
            name="gaussian_noise",
            version="2.0.0",
            severity=severity,
            seed=SEED,
        )


@pytest.mark.parametrize("name", STANDARD_CORRUPTIONS)
@pytest.mark.parametrize("severity", [0, -1, 6])
def test_standard_corruption_direct_call_rejects_out_of_range_severity(
    name: str, severity: int
) -> None:
    with pytest.raises(ValueError, match=rf"'{name}@2\.0\.0' severity"):
        getattr(v2_standard, name)(_image(), severity, (17, 29))


@pytest.mark.parametrize("name", STANDARD_CORRUPTIONS)
@pytest.mark.parametrize("severity", [1, 2, 3, 4, np.int64(5)])
def test_standard_corruption_direct_call_accepts_valid_severity(
    name: str, severity: int
) -> None:
    image = _image()
    out = getattr(v2_standard, name)(image, severity, (17, 29))
    assert np.asarray(out).shape == image.shape


@pytest.mark.parametrize(
    ("image", "error_type", "match"),
    [
        (np.zeros((4, 4, 3), dtype=np.float32), TypeError, "dtype"),
        (np.zeros((4, 4), dtype=np.uint8), ValueError, "rank-3"),
        (np.zeros((4, 4, 1), dtype=np.uint8), ValueError, "three RGB"),
    ],
)
def test_generic_corruption_validates_input_domain(
    image: np.ndarray, error_type: type[Exception], match: str
) -> None:
    with pytest.raises(error_type, match=match):
        apply_corruption(
            image,
            name="brightness_reduction",
            version="2.0.0",
            severity=1,
            seed=SEED,
        )


@pytest.mark.parametrize(
    "seed",
    [
        np.array([1], dtype=np.int32),
        np.array([1, 2, 3], dtype=np.int32),
        np.array([1.0, 2.0], dtype=np.float32),
        True,
        -1,
        (-1, 2),
        "bad-seed",
    ],
)
def test_generic_corruption_rejects_invalid_seeds(seed) -> None:
    with pytest.raises((TypeError, ValueError), match="seed|non-negative|shape"):
        apply_corruption(
            _image(),
            name="gaussian_noise",
            version="2.0.0",
            severity=1,
            seed=seed,
        )


@pytest.mark.parametrize(
    ("name", "implementation"),
    [
        ("noise", v2_noise.gaussian_noise),
        ("blur", v2_blur.defocus_blur),
        ("weather", v2_weather.snow),
        ("digital", v2_digital.pixelate),
    ],
)
def test_minic_wrapper_preserves_float_input_and_finalization(
    name: str, implementation
) -> None:
    image = _image(64, 64).astype(np.float32)
    raw = implementation(image, severity=3, seed=(17, 29))
    expected = np.clip(raw, 0.0, 255.0).astype(np.uint8)
    actual = apply_minic_corruption(image, name, severity=3, seed=SEED)
    np.testing.assert_array_equal(expected, actual)


def test_standard_and_minic_severity_curves_are_monotonic() -> None:
    image = _image(64, 64)
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    # Textured checkerboard/step edge image for clean spatial blur/pixelate curves.
    yy, xx = np.indices((64, 64))
    textured = (
        np.where(((yy // 8) + (xx // 8)) % 2 == 0, 220, 40)
        .astype(np.uint8)[..., None]
        .repeat(3, axis=-1)
    )

    for name in (
        "brightness_reduction",
        "contrast_reduction",
        "gaussian_blur",
        "jpeg_compression",
        "digital",
    ):
        maes = [
            float(
                np.mean(
                    np.abs(
                        apply_corruption(
                            image, name=name, version="2.0.0", severity=s, seed=SEED
                        ).astype(np.float64)
                        - image.astype(np.float64)
                    )
                )
            )
            for s in (1, 2, 3, 4, 5)
        ]
        assert np.all(np.diff(maes) >= 0), (name, maes)
        assert maes[-1] > maes[0], (name, maes)

    for name in ("blur", "gaussian_blur"):
        gradients = [
            float(
                np.mean(
                    np.abs(
                        np.diff(
                            apply_corruption(
                                textured,
                                name=name,
                                version="2.0.0",
                                severity=s,
                                seed=SEED,
                            ).astype(np.float64),
                            axis=1,
                        )
                    )
                )
            )
            for s in (1, 2, 3, 4, 5)
        ]
        assert np.all(np.diff(gradients) <= 0), (name, gradients)
        assert gradients[-1] < gradients[0], (name, gradients)

    for name in ("gaussian_noise", "noise"):
        stds = [
            float(
                np.std(
                    apply_corruption(
                        flat, name=name, version="2.0.0", severity=s, seed=SEED
                    ).astype(np.float64)
                )
            )
            for s in (1, 2, 3, 4, 5)
        ]
        assert np.all(np.diff(stds) > 0), (name, stds)

    weather_means = [
        float(
            np.mean(
                apply_corruption(
                    flat, name="weather", version="2.0.0", severity=s, seed=SEED
                ).astype(np.float64)
            )
        )
        for s in (1, 2, 3, 4, 5)
    ]
    assert np.all(np.diff(weather_means) >= 0), weather_means
    assert weather_means[-1] > weather_means[0]


def test_unversioned_custom_registration_remains_minic_compatible() -> None:
    name = "_test_unversioned_custom_corruption"

    def add_one(image, severity, seed):
        del severity, seed
        return image + 1.0

    try:
        register_corruption(name)(add_one)
        result = apply_minic_corruption(
            np.zeros((2, 2, 3), dtype=np.float32),
            name,
            severity=1,
            seed=SEED,
        )
        np.testing.assert_array_equal(result, np.ones((2, 2, 3), dtype=np.uint8))
    finally:
        _unregister_corruption(name, None)


def test_unknown_minic_corruption() -> None:
    with pytest.raises(ValueError, match="Unknown corruption"):
        apply_minic_corruption(_image(), "unknown_xyz", severity=1, seed=SEED)


def test_minic_rejects_invalid_severity() -> None:
    with pytest.raises(ValueError, match="severity"):
        apply_minic_corruption(_image(), "noise", severity=0, seed=SEED)


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        ("blur", "e75690413ca5d35e628df265bb806c3aaa48cfca1141603ecfe65fd0054d2248"),
        (
            "brightness_reduction",
            "02fabd14c692f3a398551bf010c952a6590a892943f21623047214d4526a5f97",
        ),
        (
            "contrast_reduction",
            "7423f083c8dce31aa49908183ec5abe9d4ebfae7e6470bc9aa30d88e73717b46",
        ),
        ("digital", "3e8528dfe279bac3c4295670438097f3d5b0f1a39a4507d3ccab27d912255598"),
        (
            "gaussian_blur",
            "1d34db9d0d1cab9bba3f972ea07735ed4646fc4db398560f130d2e291c38ac81",
        ),
        (
            "gaussian_noise",
            "7134d8e59d2e77cb731eb65963ae33f659ecc7e4da132465779b8825ed775bc3",
        ),
        (
            "jpeg_compression",
            "58f5ac2045c6f893ecd98222061aee528b34d33268c930fd08f1b82e97875c07",
        ),
        ("noise", "e2d25dd3655271baad53b831094592d82070e3d2e52eb024b46335fb472eca1f"),
        ("weather", "bef78bda2b7556119061b5532c18c941e5d327ac0132d8aa0caf7289d2a698b3"),
    ],
)
def test_severity_only_descriptor_identities_are_pinned_at_2_0_0(
    name: str, digest: str
) -> None:
    descriptor = get_corruption_descriptor(name, "2.0.0")
    assert descriptor.identity == f"{name}@2.0.0:sha256:{digest}"
    assert not descriptor.supports_strength
    assert "identity_parameters" not in descriptor.to_dict()


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        ("haze", "8279586032df2eab65c8a0d295c35f0e3d769b003443ed3301a1ff181d03c3b7"),
        (
            "lens_droplets",
            "d64e921dd9ba6f754bd911a43b2907d713beff1a7dfee2b02a39c1e1a380b6b3",
        ),
        (
            "low_light",
            "6bfb13594eb6ce1a7cd21d2b288d3704db5a096c67888e02e6db0ac1e41f7991",
        ),
        (
            "motion_blur",
            "c3de11746a36550602bc52203fdce87f329c482499ce09bb8176ee0a7883e94a",
        ),
        (
            "overexposure",
            "6e6dce20de24b6e7a8c842a050f5ad7d38a8506df77a2dd8854cbe5efe184686",
        ),
        ("rain", "aebe0af4f1e06713edc622067dff8e7131548021d51c9677b8d242567542c0f3"),
        (
            "shot_noise",
            "1c462af6f3de5c3fb2c6e9d1adae983810ae684ec9deeefd70fb3b920d34d8c6",
        ),
        (
            "sun_glitter",
            "4ccb6d734804e3b34771ed84ceeff3c9a59704ffc1876b9eea0f034b8b8085be",
        ),
        (
            "white_balance_cool",
            "3a975f5e570b306dc1c7e62437dfe670df81c0e4b4408c5178770b81f8ff2e87",
        ),
        (
            "white_balance_warm",
            "6d8f38f25273c2897f3016710d42b8096b2448fb894eca8fe2bcc4702acbeed0",
        ),
    ],
)
def test_strength_descriptor_identities_are_pinned_at_2_0_0(
    name: str, digest: str
) -> None:
    descriptor = get_corruption_descriptor(name, "2.0.0")
    assert descriptor.identity == f"{name}@2.0.0:sha256:{digest}"
    assert descriptor.supports_strength


def test_descriptor_identity_rejects_non_finite_parameters() -> None:
    descriptor = replace(
        _test_descriptor("_non_finite"),
        implementation_parameters=(("gain", math.nan),),
    )
    with pytest.raises(ValueError, match="non-finite"):
        descriptor.identity


def test_descriptor_parameters_share_operator_constants() -> None:
    weather = dict(v2_weather.WEATHER_DESCRIPTOR.implementation_parameters)
    assert weather["snow_layer_scale"] == v2_weather.SNOW_LAYER_SCALE == 0.25
    assert (v2_weather.SNOW_THRESHOLD_BASE, v2_weather.SNOW_THRESHOLD_SLOPE) == (
        2.5,
        0.5,
    )
    assert weather["snow_threshold_formula"] == "2.5_minus_0.5_times_snow_intensity"
    assert weather["motion_kernel_vertical"] == v2_weather.SNOW_MOTION_KERNEL_VERTICAL
    assert (
        weather["motion_kernel_horizontal"] == v2_weather.SNOW_MOTION_KERNEL_HORIZONTAL
    )
    assert weather["motion_sigma_vertical"] == v2_weather.SNOW_MOTION_SIGMA_VERTICAL
    assert weather["motion_sigma_horizontal"] == v2_weather.SNOW_MOTION_SIGMA_HORIZONTAL
    assert weather["rotation_degrees"] == v2_weather.SNOW_ROTATION_DEGREES

    blur = dict(v2_blur.BLUR_DESCRIPTOR.implementation_parameters)
    assert blur["alias_kernel_size"] == v2_blur.DEFOCUS_ALIAS_KERNEL_SIZE == 5

    for _, parameters in v2_standard.CONTRAST_REDUCTION_DESCRIPTOR.severity_parameters:
        assert dict(parameters)["center_0_255"] == v2_standard.CONTRAST_CENTER == 127.5

    haze = dict(v2_atmosphere.HAZE_DESCRIPTOR.implementation_parameters)
    assert v2_atmosphere.PLASMA_INITIAL_WIBBLE == 100.0
    assert haze["plasma"] == "imagenet_c_diamond_square_wibble_100"

    low_light = dict(v2_exposure.LOW_LIGHT_DESCRIPTOR.implementation_parameters)
    slope = v2_exposure.LOW_LIGHT_READ_NOISE_SLOPE
    intercept = v2_exposure.LOW_LIGHT_READ_NOISE_INTERCEPT
    assert (slope, intercept) == (2.18, 1.20)
    assert low_light["read_noise_line"] == "ln_read_equals_2.18_ln_shot_plus_1.20"
    assert v2_exposure.LOW_LIGHT_READ_NOISE_VARIANCE == tuple(
        math.exp(slope * math.log(shot) + intercept)
        for shot in v2_exposure.LOW_LIGHT_SHOT_NOISE
    )


def _strength_descriptor(**overrides) -> CorruptionDescriptor:
    fields = dict(
        name="_test_strength",
        version="2.0.0",
        input_domain="test",
        input_dtypes=("uint8",),
        output_domain="test",
        output_shape="same_as_input_hwc",
        output_dtype="uint8",
        severity_values=(1, 2),
        severity_parameters=severity_table({"gain": (2.0, 8.0), "level": (1, 3)}),
        uses_randomness=False,
        seed_contract="ignored",
        clipping_policy="clip",
        rounding_policy="clip_then_round_half_to_even",
        implementation="test_only",
        identity_parameters=(("gain", 1.0), ("level", 0)),
        interpolation=(("gain", "log"), ("level", "nearest")),
        label_effect="none",
    )
    return CorruptionDescriptor(**(fields | overrides))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"identity_parameters": (), "interpolation": ()}, "label_effect"),
        ({"identity_parameters": (("gain", 0.0), ("level", 0))}, "log"),
        ({"interpolation": (("gain", "cubic"), ("level", "nearest"))}, "interpolation"),
        ({"interpolation": (("level", "nearest"), ("gain", "log"))}, "same order"),
        (
            {
                "severity_values": (2, 3),
                "severity_parameters": (
                    (2, (("gain", 2.0), ("level", 1))),
                    (3, (("gain", 8.0), ("level", 3))),
                ),
            },
            "1..N",
        ),
        ({"rounding_policy": "clip_then_truncate_toward_zero"}, "rounding"),
        ({"spatial_parameters": ("gain",)}, "absolute_pixels"),
        (
            {"spatial_scale_policy": "relative_to_width", "reference_width": 0},
            "reference_width",
        ),
        ({"auxiliary_inputs": ("depth_m",)}, "modes"),
        (
            {"auxiliary_inputs": ("depth_m",), "modes": (("depth", ("depth_m",)),)},
            "fallback",
        ),
        ({"auxiliary_inputs": ("normals",), "modes": (("x", ()),)}, "auxiliary"),
    ],
)
def test_strength_contract_validation(overrides: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _strength_descriptor(**overrides)


def test_strength_contract_is_serialized_into_the_identity() -> None:
    descriptor = _strength_descriptor()
    data = descriptor.to_dict()
    assert data["identity_parameters"] == {"gain": 1.0, "level": 0}
    assert data["interpolation"] == {"gain": "log", "level": "nearest"}
    assert data["label_effect"] == "none"
    other = _strength_descriptor(identity_parameters=(("gain", 1.5), ("level", 0)))
    assert other.identity != descriptor.identity


def test_resolve_parameters_follows_declared_rules() -> None:
    descriptor = _strength_descriptor()
    register_corruption(descriptor.name, descriptor=descriptor)(lambda *a, **k: a[0])
    try:
        assert resolve_parameters(descriptor.name, "2.0.0", 0) == {
            "gain": 1.0,
            "level": 0.0,
        }
        assert resolve_parameters(descriptor.name, "2.0.0", 2) == {
            "gain": 8.0,
            "level": 3.0,
        }
        half = resolve_parameters(descriptor.name, "2.0.0", 1.5)
        assert half["gain"] == pytest.approx(4.0, rel=1e-6)
        assert half["level"] == 3.0
        below_half = resolve_parameters(descriptor.name, "2.0.0", 0.25)
        assert below_half["gain"] == pytest.approx(2.0**0.25, rel=1e-6)
        assert below_half["level"] == 0.0
    finally:
        _unregister_corruption(descriptor.name, "2.0.0")


def test_resolved_parameters_are_float32_table_values() -> None:
    resolved = resolve_parameters("low_light", "2.0.0", 3)
    row = dict(
        get_corruption_descriptor("low_light", "2.0.0").severity_parameters[2][1]
    )
    for name, value in resolved.items():
        assert value == float(np.float32(row[name]))


@pytest.mark.parametrize(
    ("strength", "error_type"),
    [
        (-0.1, ValueError),
        (5.01, ValueError),
        (float("nan"), ValueError),
        (True, TypeError),
        (np.array(1.0), TypeError),
    ],
)
def test_apply_corruption_at_rejects_invalid_strengths(
    strength, error_type: type[Exception]
) -> None:
    with pytest.raises(error_type, match="strength"):
        apply_corruption_at(
            _image(), name="haze", version="2.0.0", strength=strength, seed=SEED
        )


def test_continuous_entry_points_reject_severity_only_descriptors() -> None:
    with pytest.raises(ValueError, match="integer severities"):
        apply_corruption_at(
            _image(), name="gaussian_noise", version="2.0.0", strength=1, seed=SEED
        )
    with pytest.raises(ValueError, match="integer severities"):
        apply_corruption_stack(
            _image(), steps=[("jpeg_compression", "2.0.0", 1)], seed=SEED
        )


def test_apply_corruption_at_validates_auxiliary_inputs() -> None:
    region = np.ones((17, 19), dtype=bool)
    with pytest.raises(ValueError, match="not used"):
        apply_corruption_at(
            _image(),
            name="low_light",
            version="2.0.0",
            strength=1,
            seed=SEED,
            region=region,
        )
    with pytest.raises(TypeError, match="bool"):
        apply_corruption_at(
            _image(),
            name="sun_glitter",
            version="2.0.0",
            strength=1,
            seed=SEED,
            region=np.ones((17, 19), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="height and width"):
        apply_corruption_at(
            _image(),
            name="sun_glitter",
            version="2.0.0",
            strength=1,
            seed=SEED,
            region=np.ones((17, 18), dtype=bool),
        )
    with pytest.raises(ValueError, match="non-negative"):
        apply_corruption_at(
            _image(),
            name="haze",
            version="2.0.0",
            strength=1,
            seed=SEED,
            depth_m=np.full((17, 19), float("nan"), dtype=np.float32),
        )
    with pytest.raises(TypeError, match="Horizon"):
        apply_corruption_at(
            _image(),
            name="haze",
            version="2.0.0",
            strength=1,
            seed=SEED,
            horizon=(3.0, 4.0),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_zero_strength_returns_the_rounded_input(dtype) -> None:
    image = np.array(
        [[[0.4, 1.5, 2.5], [254.6, 255.0, 300.0]]]
        if dtype is np.float32
        else [[[0, 1, 2], [253, 254, 255]]],
        dtype=dtype,
    )
    expected = np.rint(np.clip(image.astype(np.float32), 0.0, 255.0)).astype(np.uint8)
    result = apply_corruption_at(
        image, name="low_light", version="2.0.0", strength=0, seed=SEED
    )
    np.testing.assert_array_equal(result.image, expected)
    assert result.record.parameters == (
        ("exposure_gain", 1.0),
        ("shot_noise", 0.0),
        ("read_noise_variance", 0.0),
        ("compensation_cap", 1.0),
    )


def test_corruption_record_describes_the_call() -> None:
    record = apply_corruption_at(
        _image(),
        name="sun_glitter",
        version="2.0.0",
        strength=2.5,
        seed=SEED,
        episode_seed=(5, 6),
        horizon=Horizon(4.0, 6.0),
    ).record
    data = record.to_dict()
    assert json.loads(json.dumps(data)) == data
    assert record.identity == get_corruption_descriptor("sun_glitter", "2.0.0").identity
    assert record.version == "2.0.0"
    assert record.strength == 2.5
    assert record.mode == "horizon"
    assert record.auxiliary_inputs == ("horizon",)
    assert record.episode_seed == "provided"
    assert record.image_width == 19
    assert record.reference_width == 1024
    assert dict(record.parameters) == resolve_parameters("sun_glitter", "2.0.0", 2.5)


def test_stack_rounds_once_and_matches_float_composition() -> None:
    image = _image(32, 40)
    steps = [("overexposure", "2.0.0", 1.5), ("white_balance_warm", "2.0.0", 2.0)]
    stacked = apply_corruption_stack(image, steps=steps, seed=SEED)
    sequential = image
    for name, version, strength in steps:
        sequential = apply_corruption_at(
            sequential, name=name, version=version, strength=strength, seed=SEED
        ).image
    difference = np.abs(stacked.image.astype(int) - sequential.astype(int))
    assert difference.max() <= 1
    assert [step.name for step in stacked.record.steps] == [
        "overexposure",
        "white_balance_warm",
    ]


def test_stack_identity_depends_on_order_and_strength() -> None:
    image = _image()
    steps = [("haze", "2.0.0", 1.0), ("low_light", "2.0.0", 2.0)]
    forward = apply_corruption_stack(image, steps=steps, seed=SEED).record
    reverse = apply_corruption_stack(image, steps=steps[::-1], seed=SEED).record
    stronger = apply_corruption_stack(
        image, steps=[steps[0], ("low_light", "2.0.0", 2.5)], seed=SEED
    ).record
    assert len({forward.identity, reverse.identity, stronger.identity}) == 3
    assert stronger.identity == (
        "stack:sha256:ca278e972cdb7f233fbc89ca267e06bdfc7780ff1b55c0b11c5f80819fec03e9"
    )
    assert forward.identity == corruption_stack_identity(
        [
            (get_corruption_descriptor(name, version).identity, strength)
            for name, version, strength in steps
        ]
    )


def test_stack_routes_auxiliary_inputs_to_declaring_steps() -> None:
    image = _image()
    region = np.ones((17, 19), dtype=bool)
    result = apply_corruption_stack(
        image,
        steps=[("low_light", "2.0.0", 1.0), ("sun_glitter", "2.0.0", 1.0)],
        seed=SEED,
        region=region,
    )
    assert result.record.steps[0].auxiliary_inputs == ()
    assert result.record.steps[1].mode == "region"
    with pytest.raises(ValueError, match="not used"):
        apply_corruption_stack(
            image, steps=[("low_light", "2.0.0", 1.0)], seed=SEED, region=region
        )


def test_vision_corruption_host_transform_pickling_rng_and_multiview() -> None:
    det_op = VisionCorruptionTransform(
        name="gaussian_blur", version="2.0.0", severity=2
    )
    rand_op = VisionCorruptionTransform(
        name="gaussian_noise", version="2.0.0", severity=3
    )
    assert det_op.is_stochastic is False
    assert rand_op.is_stochastic is True
    assert det_op.to_dict()["version"] == "2.0.0"
    assert rand_op.view_descriptor() == {
        "corruption": "gaussian_noise",
        "corruption_version": "2.0.0",
        "corruption_identity": get_corruption_descriptor(
            "gaussian_noise", "2.0.0"
        ).identity,
        "corruption_identity_hash": stable_int64_hash(
            get_corruption_descriptor("gaussian_noise", "2.0.0").identity
        ),
        "severity": 3,
        "corruption_domain": "image",
    }

    unpickled = pickle.loads(pickle.dumps(rand_op))
    image = _image(24, 24)
    with pytest.raises(ValueError, match="PCG64"):
        unpickled({"image": image}, None)

    rng_1 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9, 0, 0, 1])))
    rng_2 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9, 0, 0, 1])))
    out_1 = unpickled({"image": image}, rng_1)["image"]
    out_2 = rand_op({"image": image}, rng_2)["image"]
    np.testing.assert_array_equal(out_1, out_2)

    # Multi-view [V, H, W, 3] support
    multi = np.stack([image, image], axis=0)
    rng_3 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9, 0, 0, 2])))
    out_multi = rand_op({"image": multi}, rng_3)["image"]
    assert out_multi.shape == (2, 24, 24, 3)
    assert out_multi.dtype == np.uint8
    assert not np.array_equal(out_multi[0], out_multi[1])


def _seeded_gain(
    image01: np.ndarray,
    parameters: dict[str, float],
    *,
    frame_seed: tuple[int, ...],
    episode_seed: tuple[int, ...],
    mode: str | None,
) -> np.ndarray:
    del episode_seed, mode
    noise = rng_from_seed(frame_seed).uniform(0.0, 0.1, size=image01.shape)
    return image01 * np.float32(parameters["gain"] / 8.0) + noise.astype(np.float32)


def _pcg64() -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([5, 0, 0, 3])))


@pytest.mark.parametrize(
    "make_op",
    [
        lambda name: VisionCorruptionTransform(name=name, version="2.0.0", severity=2),
        lambda name: VisionCorruptionStackTransform(steps=((name, "2.0.0", 1.5),)),
    ],
    ids=["single", "stack"],
)
def test_vision_corruption_transforms_run_where_the_registry_lacks_the_entry(
    make_op,
) -> None:
    # A spawned worker only sees registrations made by modules it imports.
    descriptor = _strength_descriptor(name="_test_seeded_gain", uses_randomness=True)
    register_corruption(descriptor.name, descriptor=descriptor)(_seeded_gain)
    image = _image(24, 24)
    try:
        op = make_op(descriptor.name)
        payload = pickle.dumps(op)
        expected_config = op.to_dict()
        expected = op({"image": image}, _pcg64())["image"]
    finally:
        _unregister_corruption(descriptor.name, "2.0.0")

    worker_op = pickle.loads(payload)
    assert worker_op.is_stochastic is True
    assert worker_op.to_dict() == expected_config
    corrupted = worker_op({"image": image}, _pcg64())["image"]
    np.testing.assert_array_equal(corrupted, expected)
    assert not np.array_equal(corrupted, image)


def test_vision_corruption_transform_cache_description_is_pinned() -> None:
    op = VisionCorruptionTransform(name="gaussian_noise", version="2.0.0", severity=3)
    config = {
        "name": "gaussian_noise",
        "version": "2.0.0",
        "identity": GAUSSIAN_NOISE_IDENTITY,
        "severity": 3,
        "image_key": "image",
        "domain": "image",
    }
    assert op.to_dict() == config
    assert _describe_transform(op) == {
        "type": "justdata.vision.host.corruptions.registry.VisionCorruptionTransform",
        "is_stochastic": True,
        "config": config,
    }


def test_vision_host_helpers_reuse_core_implementations() -> None:
    from justdata.core import metadata as core_metadata
    from justdata.vision.host import sources as vision_sources

    assert stable_int64_hash is core_metadata.stable_int64_hash
    assert not hasattr(vision_sources, "source_cache_dir")
