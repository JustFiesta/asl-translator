from __future__ import annotations

import numpy as np
import pytest

from src.vision.compose import (
    DATASET_BACKGROUND_LEVEL,
    center_and_pad,
    replace_background,
)


def test_replace_background_sets_uniform_level_outside_hand() -> None:
    gray = np.random.default_rng(0).integers(0, 256, (50, 50)).astype(np.uint8)
    alpha = np.zeros((50, 50), dtype=np.float32)
    alpha[10:40, 10:40] = 1.0

    out = replace_background(gray, alpha)

    assert np.all(out[:10] == DATASET_BACKGROUND_LEVEL)
    np.testing.assert_array_equal(out[10:40, 10:40], gray[10:40, 10:40])


def test_replace_background_validates_inputs() -> None:
    gray = np.zeros((5, 5), dtype=np.uint8)
    with pytest.raises(ValueError, match="Shape"):
        replace_background(gray, np.zeros((4, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="level"):
        replace_background(gray, np.zeros((5, 5), dtype=np.float32), level=300)


def test_center_and_pad_produces_centred_square() -> None:
    image = np.full((100, 200), 50, dtype=np.uint8)
    mask = np.zeros_like(image)
    mask[10:50, 120:140] = 255  # tall, off-centre hand

    out = center_and_pad(image, mask, level=169, margin=0.1)

    assert out.shape == (48, 48)
    assert out[0, 0] == 169
    assert out[24, 24] == 50


def test_center_and_pad_empty_mask_and_bad_margin() -> None:
    image = np.zeros((10, 20), dtype=np.uint8)
    mask = np.zeros_like(image)

    assert center_and_pad(image, mask).shape == (10, 20)
    with pytest.raises(ValueError, match="margin"):
        center_and_pad(image, mask, margin=-0.1)
