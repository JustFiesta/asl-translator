from __future__ import annotations

import numpy as np
import pytest

from src.vision.augment import PhotometricConfig, augment_photometric


def test_augment_keeps_shape_range_and_changes_pixels() -> None:
    X = np.random.default_rng(0).random((8, 784)).astype(np.float32)

    out = augment_photometric(X, np.random.default_rng(1))

    assert out.shape == X.shape and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert not np.allclose(out, X)


def test_augment_is_reproducible_with_seed() -> None:
    X = np.random.default_rng(0).random((4, 784)).astype(np.float32)

    a = augment_photometric(X, np.random.default_rng(7))
    b = augment_photometric(X, np.random.default_rng(7))

    np.testing.assert_array_equal(a, b)


def test_augment_identity_config_is_noop() -> None:
    X = np.random.default_rng(0).random((3, 784)).astype(np.float32)
    identity = PhotometricConfig(
        brightness=0.0,
        contrast=(1.0, 1.0),
        gamma=(1.0, 1.0),
        noise_std=0.0,
        blur_sigma=0.0,
        gradient=0.0,
    )

    out = augment_photometric(X, np.random.default_rng(0), identity)

    np.testing.assert_allclose(out, X, atol=1e-6)


def test_augment_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="784"):
        augment_photometric(np.zeros((2, 100), dtype=np.float32))
