from __future__ import annotations

import numpy as np
import pytest

from src.vision.normalize import normalize_hand_intensity


def test_normalize_matches_target_moments_only_under_mask() -> None:
    rng = np.random.default_rng(0)
    gray = rng.integers(20, 80, (60, 60)).astype(np.uint8)  # dark, low contrast
    mask = np.zeros_like(gray)
    mask[10:50, 10:50] = 255

    out = normalize_hand_intensity(gray, mask, target_mean=140, target_std=40)

    hand = out[mask > 0].astype(np.float32)
    assert abs(hand.mean() - 140) < 2
    assert abs(hand.std() - 40) < 3
    np.testing.assert_array_equal(out[mask == 0], gray[mask == 0])


def test_normalize_handles_empty_mask_and_flat_hand() -> None:
    gray = np.full((10, 10), 77, dtype=np.uint8)
    mask = np.zeros_like(gray)

    np.testing.assert_array_equal(normalize_hand_intensity(gray, mask), gray)
    mask[:] = 255
    np.testing.assert_array_equal(normalize_hand_intensity(gray, mask), gray)


def test_normalize_validates_inputs() -> None:
    gray = np.zeros((5, 5), dtype=np.uint8)
    with pytest.raises(ValueError, match="Shape"):
        normalize_hand_intensity(gray, np.zeros((5, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="target_std"):
        normalize_hand_intensity(gray, gray, target_std=-1)
