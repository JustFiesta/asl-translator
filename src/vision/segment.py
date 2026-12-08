from __future__ import annotations

import cv2
import numpy as np

# Widely used skin cluster bounds in YCrCb (Chai & Ngan, 1999).
SKIN_CR_RANGE = (133, 173)
SKIN_CB_RANGE = (77, 127)

# Minimum half-width of the landmark-derived chroma range; prevents a too
# narrow range when sampled skin happens to be very uniform.
_MIN_ADAPTIVE_HALF_WIDTH = 8.0
_ADAPTIVE_K_STD = 2.5
_SAMPLE_RADIUS = 2


def _adaptive_ranges(
    cr: np.ndarray,
    cb: np.ndarray,
    landmarks_px: np.ndarray,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Estimate the user's skin chroma range from pixels under the landmarks."""
    h, w = cr.shape
    cr_samples: list[np.ndarray] = []
    cb_samples: list[np.ndarray] = []
    r = _SAMPLE_RADIUS
    for x, y in np.round(landmarks_px).astype(int):
        if 0 <= x < w and 0 <= y < h:
            ys = slice(max(0, y - r), y + r + 1)
            xs = slice(max(0, x - r), x + r + 1)
            cr_samples.append(cr[ys, xs].ravel())
            cb_samples.append(cb[ys, xs].ravel())
    if not cr_samples:
        return SKIN_CR_RANGE, SKIN_CB_RANGE

    def _band(values: np.ndarray) -> tuple[float, float]:
        # Median centre is robust to the few landmarks whose sample window
        # spills onto the background between fingers.
        centre = float(np.median(values))
        half = max(_ADAPTIVE_K_STD * float(np.std(values)), _MIN_ADAPTIVE_HALF_WIDTH)
        return centre - half, centre + half

    return _band(np.concatenate(cr_samples)), _band(np.concatenate(cb_samples))


def skin_mask_ycrcb(
    bgr: np.ndarray,
    landmarks_px: np.ndarray | None = None,
    adaptive: bool = True,
) -> np.ndarray:
    """Segment skin pixels using YCrCb chroma and an Otsu threshold on Cr.

    Chroma (Cr, Cb) is largely independent of luminance, so the mask tolerates
    lighting changes.  Otsu adapts the Cr threshold to each ROI; the result is
    intersected with a chroma range (fixed or estimated from the landmarks) so a
    reddish background cannot pull the threshold into the skin cluster.

    Args:
        bgr: BGR uint8 image.
        landmarks_px: Optional ``(N, 2)`` ``(x, y)`` pixel coordinates known to
            lie on the hand; used for the adaptive range.
        adaptive: Whether to derive the chroma range from ``landmarks_px``.

    Returns:
        uint8 mask with values 0/255 and the image height/width.

    Raises:
        ValueError: If ``bgr`` is not a 3-channel image.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected a BGR image of shape (H, W, 3), got {bgr.shape}.")

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    if adaptive and landmarks_px is not None and len(landmarks_px) > 0:
        cr_range, cb_range = _adaptive_ranges(cr, cb, landmarks_px)
    else:
        cr_range, cb_range = SKIN_CR_RANGE, SKIN_CB_RANGE

    otsu_thr, _ = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # When the ROI is mostly skin Otsu may split the skin cluster itself; capping
    # the threshold at the middle of the chroma range keeps the whole hand.
    cr_thr = float(np.clip(otsu_thr, cr_range[0], (cr_range[0] + cr_range[1]) / 2))

    mask = (
        (cr >= cr_thr)
        & (cr <= cr_range[1])
        & (cb >= cb_range[0])
        & (cb <= cb_range[1])
    )
    return mask.astype(np.uint8) * 255


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes in a binary mask (e.g. glare spots on the palm).

    Args:
        mask: uint8 mask with values 0/255.

    Returns:
        uint8 mask with interior holes set to 255.
    """
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def refine_mask(
    mask: np.ndarray,
    kernel_size: int = 5,
    landmarks_px: np.ndarray | None = None,
) -> np.ndarray:
    """Clean a raw skin mask with morphology and connected-component analysis.

    Opening removes isolated false positives, closing bridges small gaps, then
    a single component is kept: the one covering most landmarks (if given) or
    the largest one.  Finally interior holes are filled.

    Args:
        mask: uint8 mask with values 0/255.
        kernel_size: Size of the elliptical structuring element.
        landmarks_px: Optional ``(N, 2)`` landmark pixel coordinates.

    Returns:
        uint8 mask with values 0/255; all zeros if ``mask`` is empty.

    Raises:
        ValueError: If ``kernel_size`` is not positive.
    """
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be positive, got {kernel_size}.")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, 8)
    if n_labels <= 1:
        return np.zeros_like(mask)

    keep = _pick_component(labels, stats, landmarks_px)
    single = np.where(labels == keep, 255, 0).astype(np.uint8)
    return fill_holes(single)


def _pick_component(
    labels: np.ndarray,
    stats: np.ndarray,
    landmarks_px: np.ndarray | None,
) -> int:
    """Return the label of the hand component (label 0 is background)."""
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if landmarks_px is None or len(landmarks_px) == 0:
        return largest
    h, w = labels.shape
    pts = np.round(landmarks_px).astype(int)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    hits = labels[pts[inside, 1], pts[inside, 0]]
    hits = hits[hits > 0]
    if hits.size == 0:
        return largest
    return int(np.bincount(hits).argmax())


def hull_mask(
    shape: tuple[int, int],
    landmarks_px: np.ndarray,
    dilate_px: int = 15,
) -> np.ndarray:
    """Build a mask from the dilated convex hull of the hand landmarks.

    Landmarks lie on joints, not on the skin outline, so the hull is dilated to
    include finger thickness.  Intersecting the skin mask with it removes skin
    that is not the hand (face, forearm) and skin-coloured background.

    Args:
        shape: ``(height, width)`` of the output mask.
        landmarks_px: ``(N, 2)`` landmark pixel coordinates, ``N >= 3``.
        dilate_px: Dilation radius in pixels.

    Returns:
        uint8 mask with values 0/255.

    Raises:
        ValueError: If fewer than 3 landmarks are provided.
    """
    if landmarks_px is None or len(landmarks_px) < 3:
        raise ValueError("At least 3 landmarks are required to build a hull mask.")
    mask = np.zeros(shape, dtype=np.uint8)
    hull = cv2.convexHull(np.round(landmarks_px).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255)
    if dilate_px > 0:
        size = 2 * dilate_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.dilate(mask, kernel)
    return mask
