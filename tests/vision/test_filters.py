from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.vision.filters import denoise, feather_mask, unsharp_mask


def _error(img: np.ndarray) -> float:
    return float(np.abs(img.astype(int) - 128).mean())


def test_median_removes_salt_and_pepper_noise() -> None:
    rng = np.random.default_rng(0)
    noisy = np.full((50, 50, 3), 128, dtype=np.uint8)
    noisy[rng.random((50, 50)) < 0.05] = 255

    out = denoise(noisy, "median")

    assert out.shape == noisy.shape
    assert _error(out) < 0.1 * _error(noisy)


@pytest.mark.parametrize("method", ["median", "bilateral"])
def test_denoise_reduces_gaussian_noise(method: str) -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 10, (50, 50, 3))
    noisy = np.clip(128 + noise, 0, 255).astype(np.uint8)

    out = denoise(noisy, method)

    assert _error(out) < _error(noisy)


def test_denoise_none_returns_copy_and_rejects_bad_args() -> None:
    img = np.zeros((5, 5), dtype=np.uint8)

    out = denoise(img, "none")

    assert out is not img
    with pytest.raises(ValueError, match="Unknown"):
        denoise(img, "fft")
    with pytest.raises(ValueError, match="kernel"):
        denoise(img, "median", ksize=4)


def test_feather_mask_softens_edges_and_validates() -> None:
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[:, 20:] = 255

    alpha = feather_mask(mask, sigma=2.0)
    hard = feather_mask(mask, sigma=0)

    assert 0.2 < alpha[20, 20] < 0.8
    assert alpha[20, 0] < 0.01 and alpha[20, 39] > 0.99
    assert set(np.unique(hard)) == {0.0, 1.0}
    with pytest.raises(ValueError, match="sigma"):
        feather_mask(mask, sigma=-1)


def test_unsharp_mask_increases_edge_contrast() -> None:
    step = np.zeros((28, 28), dtype=np.uint8)
    step[:, 14:] = 200
    soft = cv2.GaussianBlur(step, (0, 0), 1.0)

    sharp = unsharp_mask(soft, sigma=1.0, amount=1.0)

    assert np.abs(np.diff(sharp.astype(int), axis=1)).max() > np.abs(
        np.diff(soft.astype(int), axis=1)
    ).max()
    np.testing.assert_array_equal(sharp[:, :8], soft[:, :8])  # flat area untouched


def test_unsharp_mask_zero_amount_and_invalid_args() -> None:
    img = np.random.default_rng(0).integers(0, 256, (28, 28)).astype(np.uint8)

    np.testing.assert_array_equal(unsharp_mask(img, amount=0.0), img)
    with pytest.raises(ValueError, match="sigma"):
        unsharp_mask(img, sigma=0)
    with pytest.raises(ValueError, match="amount"):
        unsharp_mask(img, amount=-1)
