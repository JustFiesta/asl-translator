from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.vision.preprocess import (
    PERTURBATIONS,
    PREPROCESSORS,
    apply_clahe,
    apply_to_vectors,
    auto_gamma,
    build_pipeline,
    denoise,
    gamma_correct,
    load_steps,
    parse_steps,
    perturb,
    save_steps,
)


@pytest.mark.parametrize("name", sorted(PREPROCESSORS))
def test_every_step_keeps_shape_and_dtype(name, low_contrast_image) -> None:
    out = PREPROCESSORS[name](low_contrast_image)

    assert out.shape == low_contrast_image.shape
    assert out.dtype == np.uint8


def test_clahe_increases_contrast(low_contrast_image) -> None:
    out = apply_clahe(low_contrast_image)

    assert out.std() > low_contrast_image.std()


def test_clahe_rejects_colour_image() -> None:
    with pytest.raises(ValueError, match="2-D"):
        apply_clahe(np.zeros((8, 8, 3), dtype=np.uint8))


def test_gamma_below_one_brightens(low_contrast_image) -> None:
    assert gamma_correct(low_contrast_image, 0.5).mean() > low_contrast_image.mean()


def test_gamma_rejects_non_positive(low_contrast_image) -> None:
    with pytest.raises(ValueError, match="positive"):
        gamma_correct(low_contrast_image, 0.0)


def test_auto_gamma_moves_dark_image_towards_mid_grey() -> None:
    dark = np.full((28, 28), 30, dtype=np.uint8)

    out = auto_gamma(dark)

    assert abs(int(out.mean()) - 128) < abs(int(dark.mean()) - 128)


def test_median_removes_single_outlier() -> None:
    img = np.full((9, 9), 100, dtype=np.uint8)
    img[4, 4] = 255

    assert denoise(img, "median")[4, 4] == 100


@pytest.mark.parametrize("kwargs", [{"method": "box"}, {"ksize": 4}])
def test_denoise_rejects_bad_arguments(kwargs, low_contrast_image) -> None:
    with pytest.raises(ValueError):
        denoise(low_contrast_image, **kwargs)


def test_parse_steps_handles_spacing_and_empty() -> None:
    assert parse_steps(" clahe, median ,") == ["clahe", "median"]
    assert parse_steps("") == []
    assert parse_steps(None) == []


def test_empty_pipeline_is_identity(low_contrast_image) -> None:
    out = build_pipeline([])(low_contrast_image)

    np.testing.assert_array_equal(out, low_contrast_image)


def test_pipeline_applies_steps_in_order(low_contrast_image) -> None:
    expected = denoise(apply_clahe(low_contrast_image), "median")

    out = build_pipeline(["clahe", "median"])(low_contrast_image)

    np.testing.assert_array_equal(out, expected)


def test_pipeline_rejects_unknown_step() -> None:
    with pytest.raises(ValueError, match="sharpen"):
        build_pipeline(["clahe", "sharpen"])


def test_apply_to_vectors_keeps_range_and_shape(low_contrast_image) -> None:
    X = np.stack([low_contrast_image.ravel() / 255.0] * 3).astype(np.float32)

    out = apply_to_vectors(X, build_pipeline(["clahe"]))

    assert out.shape == X.shape
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_apply_to_vectors_rejects_wrong_width() -> None:
    with pytest.raises(ValueError, match="784"):
        apply_to_vectors(np.zeros((2, 10)), build_pipeline([]))


def test_steps_round_trip(tmp_path: Path) -> None:
    model = tmp_path / "svc.pkl"

    save_steps(model, ["clahe", "median"])

    assert load_steps(model) == ["clahe", "median"]


def test_load_steps_missing_sidecar_means_none(tmp_path: Path) -> None:
    assert load_steps(tmp_path / "legacy.pkl") == []


def test_load_steps_rejects_malformed_sidecar(tmp_path: Path) -> None:
    (tmp_path / "m.preprocess.json").write_text('{"a": 1}')

    with pytest.raises(ValueError, match="Malformed"):
        load_steps(tmp_path / "m.pkl")


@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_perturb_level_zero_is_identity(kind, low_contrast_image) -> None:
    np.testing.assert_array_equal(
        perturb(low_contrast_image, kind, 0.0), low_contrast_image
    )


def test_perturb_brightness_darkens(low_contrast_image) -> None:
    assert perturb(low_contrast_image, "brightness", 0.5).mean() < (
        low_contrast_image.mean()
    )


def test_perturb_noise_is_deterministic_with_rng(low_contrast_image) -> None:
    a = perturb(low_contrast_image, "noise", 0.5, np.random.default_rng(1))
    b = perturb(low_contrast_image, "noise", 0.5, np.random.default_rng(1))

    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(("kind", "level"), [("rain", 0.5), ("noise", 1.5)])
def test_perturb_rejects_bad_arguments(kind, level, low_contrast_image) -> None:
    with pytest.raises(ValueError):
        perturb(low_contrast_image, kind, level)
