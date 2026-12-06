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


def _hand_image(hand_value: int) -> tuple[np.ndarray, np.ndarray]:
    gray = np.full((40, 40), hand_value, dtype=np.uint8)
    mask = np.zeros_like(gray)
    mask[10:30, 10:30] = 255
    gray[mask == 0] = 128  # clutter the contrast fill must replace
    return gray, mask


@pytest.mark.parametrize("hand_value", [60, 200])
def test_contrast_fill_separates_hand_from_background(hand_value) -> None:
    gray, mask = _hand_image(hand_value)

    out = apply_mask(gray, mask)

    gap = abs(float(out[mask > 0].mean()) - float(out[mask == 0].mean()))
    assert gap > 60


def test_mean_fill_hides_the_silhouette() -> None:
    gray, mask = _hand_image(200)

    out = apply_mask(gray, mask, fill="mean")

    assert out.std() == 0


def test_apply_mask_rejects_unknown_fill() -> None:
    gray, mask = _hand_image(200)

    with pytest.raises(ValueError, match="fill"):
        apply_mask(gray, mask, fill="blue")


def test_feather_softens_the_edge() -> None:
    gray, mask = _hand_image(200)

    hard = apply_mask(gray, mask)
    soft = apply_mask(gray, mask, feather=5)

    assert len(np.unique(soft)) > len(np.unique(hard))
    assert soft[20, 20] == 200
    assert soft[0, 0] == hard[0, 0]


def test_apply_mask_rejects_even_feather() -> None:
    gray, mask = _hand_image(200)

    with pytest.raises(ValueError, match="feather"):
        apply_mask(gray, mask, feather=4)


def test_segmented_skin_disc_contrasts_with_background(skin_scene) -> None:
    img, truth = skin_scene

    gray, _ = segment(img, "ycrcb")

    gap = abs(float(gray[truth > 0].mean()) - float(gray[truth == 0].mean()))
    assert gap > 60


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
