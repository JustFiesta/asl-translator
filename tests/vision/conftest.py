from __future__ import annotations

import cv2
import numpy as np
import pytest

ROI_SIZE = 200
# BGR skin tone: YCrCb ≈ (173, 161, 98), inside the standard skin cluster.
SKIN_BGR = (120, 160, 220)


def _checkerboard(size: int, cell: int = 20) -> np.ndarray:
    """Blue/grey checkerboard — strong texture, clearly non-skin chroma."""
    yy, xx = np.mgrid[0:size, 0:size]
    board = ((yy // cell + xx // cell) % 2).astype(bool)
    img = np.empty((size, size, 3), dtype=np.uint8)
    img[board] = (200, 120, 60)
    img[~board] = (90, 90, 90)
    return img


@pytest.fixture
def hand_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic 'hand' (skin ellipse) on a textured background.

    Returns:
        ``(roi_bgr, true_mask, landmarks_px)`` where landmarks lie on the ellipse.
    """
    img = _checkerboard(ROI_SIZE)
    true_mask = np.zeros((ROI_SIZE, ROI_SIZE), dtype=np.uint8)
    centre, axes = (100, 100), (50, 70)
    cv2.ellipse(true_mask, centre, axes, 0, 0, 360, 255, -1)
    img[true_mask > 0] = SKIN_BGR

    angles = np.linspace(0, 2 * np.pi, 21, endpoint=False)
    landmarks = np.stack(
        [100 + 0.8 * 50 * np.cos(angles), 100 + 0.8 * 70 * np.sin(angles)], axis=1
    ).astype(np.float32)
    return img, true_mask, landmarks


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two 0/255 masks."""
    inter = np.logical_and(a > 0, b > 0).sum()
    union = np.logical_or(a > 0, b > 0).sum()
    return float(inter / union) if union else 1.0
