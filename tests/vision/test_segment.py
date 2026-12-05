from __future__ import annotations

import numpy as np
import pytest

from src.vision.segment import (
    METHODS,
    apply_mask,
    landmark_hull_mask,
    otsu_mask,
    refine_mask,
    segment,
    skin_mask_hsv,
    skin_mask_ycrcb,
)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return float((a & b).sum() / max((a | b).sum(), 1))


def _disc_points(n: int = 12) -> list[tuple[float, float]]:
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(32 + 16 * np.cos(t), 32 + 16 * np.sin(t)) for t in angles]


@pytest.mark.parametrize("fn", [skin_mask_ycrcb, skin_mask_hsv])
def test_skin_masks_find_skin_disc(fn, skin_scene) -> None:
    img, truth = skin_scene

    assert _iou(refine_mask(fn(img)), truth) > 0.8


def test_skin_mask_rejects_grayscale() -> None:
    with pytest.raises(ValueError, match="BGR"):
        skin_mask_ycrcb(np.zeros((8, 8), dtype=np.uint8))


def test_otsu_foreground_is_centre_object() -> None:
    img = np.full((40, 40), 200, dtype=np.uint8)
    img[12:28, 12:28] = 40  # dark hand on bright background

    mask = otsu_mask(img)

    assert mask[20, 20] == 255
    assert mask[2, 2] == 0


def test_otsu_rejects_colour_image() -> None:
    with pytest.raises(ValueError):
        otsu_mask(np.zeros((8, 8, 3), dtype=np.uint8))


def test_hull_mask_covers_points_with_margin(skin_scene) -> None:
    _, truth = skin_scene

    mask = landmark_hull_mask(_disc_points(), (64, 64))

    assert _iou(mask, truth) > 0.8


def test_hull_mask_needs_three_points() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        landmark_hull_mask([(1.0, 1.0), (2.0, 2.0)], (10, 10))


def test_refine_mask_keeps_largest_blob_only() -> None:
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:25, 5:25] = 255
    mask[30:36, 30:36] = 255

    out = refine_mask(mask, ksize=3)

    assert out[15, 15] == 255
    assert out[33, 33] == 0


def test_refine_mask_empty_stays_empty() -> None:
    out = refine_mask(np.zeros((10, 10), dtype=np.uint8))

    assert out.sum() == 0


def test_apply_mask_flattens_background() -> None:
    gray = np.arange(100, dtype=np.uint8).reshape(10, 10)
    mask = np.zeros_like(gray)
    mask[3:7, 3:7] = 255

    out = apply_mask(gray, mask, fill="black")

    assert out[0, 0] == 0
    assert out[5, 5] == gray[5, 5]


def test_apply_mask_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="mismatch"):
        apply_mask(np.zeros((4, 4), np.uint8), np.zeros((5, 5), np.uint8))


@pytest.mark.parametrize("method", METHODS)
def test_segment_every_method_returns_gray_and_mask(method, skin_scene) -> None:
    img, _ = skin_scene

    gray, mask = segment(img, method, _disc_points())

    assert gray.shape == mask.shape == img.shape[:2]
    assert gray.dtype == mask.dtype == np.uint8


def test_segment_none_keeps_everything(skin_scene) -> None:
    img, _ = skin_scene

    _, mask = segment(img, "none")

    assert (mask == 255).all()


def test_segment_hull_requires_landmarks(skin_scene) -> None:
    img, _ = skin_scene

    with pytest.raises(ValueError, match="landmarks"):
        segment(img, "hull", None)


def test_segment_rejects_unknown_method(skin_scene) -> None:
    img, _ = skin_scene

    with pytest.raises(ValueError, match="grabcut"):
        segment(img, "grabcut")
