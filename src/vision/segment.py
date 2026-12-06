"""Hand-from-background segmentation for the webcam crop.

Sign Language MNIST images show the hand on a plain backdrop, while a webcam
crop contains arbitrary clutter.  Masking the background before the crop is
shrunk to 28×28 brings live inputs closer to the training distribution.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

METHODS = ("none", "ycrcb", "hsv", "otsu", "hull", "hull+ycrcb")

# Skin chrominance bounds; Cr/Cb are largely independent of brightness,
# which makes them more stable under changing light than RGB thresholds.
_YCRCB_LO = np.array([0, 133, 77], dtype=np.uint8)
_YCRCB_HI = np.array([255, 173, 127], dtype=np.uint8)
_HSV_LO = np.array([0, 30, 60], dtype=np.uint8)
_HSV_HI = np.array([25, 180, 255], dtype=np.uint8)


def _check_bgr(bgr: np.ndarray) -> None:
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError(
            f"Expected a uint8 BGR image (H, W, 3), got {bgr.dtype} {bgr.shape}."
        )


def skin_mask_ycrcb(bgr: np.ndarray) -> np.ndarray:
    """Threshold skin colour in the YCrCb space.

    Args:
        bgr: ``uint8`` BGR image.

    Returns:
        Binary ``uint8`` mask (0 / 255) of the same height and width.

    Raises:
        ValueError: If ``bgr`` is not a ``uint8`` 3-channel image.
    """
    _check_bgr(bgr)
    return cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb), _YCRCB_LO, _YCRCB_HI)


def skin_mask_hsv(bgr: np.ndarray) -> np.ndarray:
    """Threshold skin colour in the HSV space.

    Args:
        bgr: ``uint8`` BGR image.

    Returns:
        Binary ``uint8`` mask (0 / 255).

    Raises:
        ValueError: If ``bgr`` is not a ``uint8`` 3-channel image.
    """
    _check_bgr(bgr)
    return cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), _HSV_LO, _HSV_HI)


def otsu_mask(gray: np.ndarray) -> np.ndarray:
    """Binarise with Otsu's automatically chosen threshold.

    The foreground is taken to be the class covering the crop centre, since
    the crop is centred on the hand regardless of whether it is lighter or
    darker than the background.

    Args:
        gray: Grayscale ``uint8`` image.

    Returns:
        Binary ``uint8`` mask (0 / 255).

    Raises:
        ValueError: If ``gray`` is not a 2-D ``uint8`` array.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"Expected a 2-D uint8 image, got {gray.dtype} {gray.shape}.")
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = mask.shape
    dy, dx = max(1, h // 8), max(1, w // 8)
    centre = mask[h // 2 - dy : h // 2 + dy, w // 2 - dx : w // 2 + dx]
    if centre.mean() < 127:
        mask = cv2.bitwise_not(mask)
    return mask


def landmark_hull_mask(
    points: Sequence[tuple[float, float]],
    shape: tuple[int, int],
    dilate_frac: float = 0.08,
) -> np.ndarray:
    """Fill the convex hull of hand landmarks.

    MediaPipe landmarks sit on joints, so the raw hull clips fingertips and
    the palm edge; dilation proportional to the crop size restores them.

    Args:
        points: Landmark ``(x, y)`` coordinates in crop pixel space.
        shape: ``(height, width)`` of the crop.
        dilate_frac: Dilation kernel size as a fraction of the crop side.

    Returns:
        Binary ``uint8`` mask (0 / 255).

    Raises:
        ValueError: If fewer than 3 points are given.
    """
    if len(points) < 3:
        raise ValueError(f"Need at least 3 landmarks for a hull, got {len(points)}.")
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.round(np.asarray(points, dtype=np.float32)).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    k = max(3, int(min(shape) * dilate_frac) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel)


def refine_mask(mask: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Clean a binary mask with morphology and keep the largest blob.

    Opening removes speckle from skin-coloured background pixels, closing
    fills holes between fingers caused by shadows, and keeping only the
    largest connected component drops other skin regions such as a face.

    Args:
        mask: Binary ``uint8`` mask (0 / 255).
        ksize: Structuring element size.

    Returns:
        Cleaned binary ``uint8`` mask; all zeros if the input was empty.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    out = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    if n <= 1:
        return out
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


FILLS = ("contrast", "mean", "black", "white")

# Brightness gap between hand and flat background for ``fill="contrast"``.
_CONTRAST_GAP = 90
# Hands at least this bright get a darker background, darker hands a lighter one.
_BRIGHT_HAND = 110


def _fill_value(gray: np.ndarray, hand: np.ndarray, fill: str) -> int:
    hand_mean = float(gray[hand].mean()) if hand.any() else float(gray.mean())
    if fill == "contrast":
        if hand_mean >= _BRIGHT_HAND:
            return int(max(0.0, hand_mean - _CONTRAST_GAP))
        return int(min(255.0, hand_mean + _CONTRAST_GAP))
    if fill == "mean":
        return int(hand_mean)
    if fill == "black":
        return 0
    if fill == "white":
        return 255
    raise ValueError(f"Unknown fill '{fill}'. Choose from {FILLS}.")


def apply_mask(
    gray: np.ndarray,
    mask: np.ndarray,
    fill: str = "contrast",
    feather: int = 0,
) -> np.ndarray:
    """Replace background pixels with a flat value.

    The default ``"contrast"`` fill keeps a clear brightness step between the
    hand and the background: the silhouette is the strongest cue left after
    shrinking to 28×28, and Sign Language MNIST backgrounds always differ in
    tone from the hand.  A background matching the hand's own brightness
    would erase that outline.

    Args:
        gray: Grayscale ``uint8`` image.
        mask: Binary mask of the same shape; non-zero marks the hand.
        fill: ``"contrast"`` (hand mean shifted by a fixed gap, darker for
            bright hands and lighter for dark ones), ``"mean"`` (hand mean),
            ``"black"`` or ``"white"``.
        feather: Odd Gaussian kernel size used to soften the mask edge;
            ``0`` keeps a hard edge.

    Returns:
        Masked ``uint8`` image.

    Raises:
        ValueError: On shape mismatch, unknown ``fill`` or an even ``feather``.
    """
    if gray.shape != mask.shape:
        raise ValueError(f"Shape mismatch: image {gray.shape} vs mask {mask.shape}.")
    if feather < 0 or (feather and feather % 2 == 0):
        raise ValueError(f"feather must be 0 or a positive odd number, got {feather}.")
    hand = mask > 0
    value = _fill_value(gray, hand, fill)

    if not feather:
        out = np.full_like(gray, value)
        out[hand] = gray[hand]
        return out

    # A soft alpha edge avoids a synthetic hard contour that the CNN would
    # latch onto instead of the hand shape (seen as Grad-CAM hot spots).
    alpha = cv2.GaussianBlur(hand.astype(np.float32), (feather, feather), 0)
    blended = alpha * gray.astype(np.float32) + (1.0 - alpha) * value
    return np.clip(blended, 0, 255).round().astype(np.uint8)


def segment(
    bgr: np.ndarray,
    method: str = "none",
    points: Sequence[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment the hand in a BGR crop and return a masked grayscale image.

    Args:
        bgr: ``uint8`` BGR crop centred on the hand.
        method: One of ``METHODS``.
        points: Landmark coordinates in crop pixels; required by hull methods.

    Returns:
        A tuple ``(masked_gray, mask)``; with ``"none"`` the mask is all 255.

    Raises:
        ValueError: On unknown method, invalid image, or missing landmarks for
            a hull-based method.
    """
    if method not in METHODS:
        raise ValueError(
            f"Unknown segmentation method '{method}'. Choose from {METHODS}."
        )
    _check_bgr(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    shape = gray.shape

    if method == "none":
        return gray, np.full(shape, 255, dtype=np.uint8)
    if method.startswith("hull") and not points:
        raise ValueError(f"Method '{method}' requires hand landmarks.")

    if method == "ycrcb":
        mask = refine_mask(skin_mask_ycrcb(bgr))
    elif method == "hsv":
        mask = refine_mask(skin_mask_hsv(bgr))
    elif method == "otsu":
        mask = refine_mask(otsu_mask(gray))
    elif method == "hull":
        mask = landmark_hull_mask(points, shape)
    else:
        # The hull bounds where the hand can be; skin colour refines the
        # outline inside it, falling back to the hull if skin detection fails.
        hull = landmark_hull_mask(points, shape)
        skin = refine_mask(cv2.bitwise_and(skin_mask_ycrcb(bgr), hull))
        mask = skin if skin.sum() > 0.2 * hull.sum() else hull

    feather = max(3, int(min(shape) * 0.03) | 1)
    return apply_mask(gray, mask, feather=feather), mask
