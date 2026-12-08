from __future__ import annotations

import numpy as np
import pytest

from src.vision.segment import fill_holes, hull_mask, refine_mask, skin_mask_ycrcb
from tests.vision.conftest import iou


def test_skin_mask_separates_hand_from_textured_background(hand_scene) -> None:
    roi, true_mask, landmarks = hand_scene

    mask = skin_mask_ycrcb(roi, landmarks)

    assert iou(mask, true_mask) > 0.9


def test_skin_mask_fixed_range_without_landmarks(hand_scene) -> None:
    roi, true_mask, _ = hand_scene

    mask = skin_mask_ycrcb(roi, None, adaptive=False)

    assert iou(mask, true_mask) > 0.9


def test_skin_mask_rejects_grayscale_input() -> None:
    with pytest.raises(ValueError, match="BGR"):
        skin_mask_ycrcb(np.zeros((10, 10), dtype=np.uint8))


def test_refine_mask_removes_speckles_and_fills_holes(hand_scene) -> None:
    _, true_mask, landmarks = hand_scene
    noisy = true_mask.copy()
    noisy[5:8, 5:8] = 255  # isolated false positive
    noisy[95:105, 95:105] = 0  # hole in the palm

    refined = refine_mask(noisy, 5, landmarks)

    assert refined[6, 6] == 0
    assert refined[100, 100] == 255
    assert iou(refined, true_mask) > 0.95


def test_refine_mask_empty_and_invalid_kernel() -> None:
    empty = np.zeros((20, 20), dtype=np.uint8)

    assert not refine_mask(empty).any()
    with pytest.raises(ValueError, match="kernel_size"):
        refine_mask(empty, kernel_size=0)


def test_refine_mask_prefers_component_with_landmarks() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:30, 10:30] = 255  # small component — the hand
    mask[50:95, 50:95] = 255  # larger component — e.g. a face
    landmarks = np.array([[15, 15], [20, 20], [25, 25]], dtype=np.float32)

    refined = refine_mask(mask, 3, landmarks)

    assert refined[20, 20] == 255
    assert refined[70, 70] == 0


def test_fill_holes_keeps_open_regions() -> None:
    ring = np.zeros((30, 30), dtype=np.uint8)
    ring[5:25, 5:25] = 255
    ring[10:20, 10:20] = 0

    filled = fill_holes(ring)

    assert filled[15, 15] == 255
    assert filled[0, 0] == 0


def test_hull_mask_covers_landmarks_and_validates() -> None:
    pts = np.array([[20, 20], [80, 20], [50, 80]], dtype=np.float32)

    mask = hull_mask((100, 100), pts, dilate_px=5)

    assert mask[40, 50] == 255
    assert mask[95, 5] == 0
    with pytest.raises(ValueError, match="3 landmarks"):
        hull_mask((100, 100), pts[:2])
