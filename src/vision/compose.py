from __future__ import annotations

import numpy as np

# Median intensity of the 28×28 border pixels in sign_mnist_train.csv; the
# dataset background is mid-grey, not white (5th–95th percentile: 114–213).
DATASET_BACKGROUND_LEVEL = 169


def replace_background(
    gray: np.ndarray,
    alpha: np.ndarray,
    level: int = DATASET_BACKGROUND_LEVEL,
) -> np.ndarray:
    """Composite the hand over a uniform background of the dataset's tone.

    Args:
        gray: uint8 grayscale image.
        alpha: float matte in ``[0, 1]`` with the same shape (1 = hand).
        level: Background intensity in ``[0, 255]``.

    Returns:
        uint8 composited image.

    Raises:
        ValueError: If shapes differ or ``level`` is out of range.
    """
    if gray.shape != alpha.shape:
        raise ValueError(f"Shape mismatch: gray {gray.shape} vs alpha {alpha.shape}.")
    if not 0 <= level <= 255:
        raise ValueError(f"level must be in [0, 255], got {level}.")
    out = alpha * gray.astype(np.float32) + (1.0 - alpha) * float(level)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def center_and_pad(
    image: np.ndarray,
    mask: np.ndarray,
    level: int = DATASET_BACKGROUND_LEVEL,
    margin: float = 0.1,
) -> np.ndarray:
    """Crop to the hand mask and pad to a square centred on the hand.

    Cropping to the mask instead of the landmark box makes the hand fill the
    frame the way it does in the dataset; padding uses the background tone so
    no black bars appear (the old pipeline padded with zeros).

    Args:
        image: uint8 grayscale image.
        mask: uint8 mask (0/255) with the same shape.
        level: Padding intensity.
        margin: Extra border as a fraction of the hand's longer side.

    Returns:
        Square uint8 image; ``image`` unchanged if ``mask`` is empty.

    Raises:
        ValueError: If shapes differ or ``margin`` is negative.
    """
    if image.shape != mask.shape:
        raise ValueError(f"Shape mismatch: image {image.shape} vs mask {mask.shape}.")
    if margin < 0:
        raise ValueError(f"margin must be non-negative, got {margin}.")
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return image

    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    crop = image[y1:y2, x1:x2]
    ch, cw = crop.shape
    side = int(round(max(ch, cw) * (1 + 2 * margin)))

    canvas = np.full((side, side), level, dtype=np.uint8)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    canvas[oy : oy + ch, ox : ox + cw] = crop
    return canvas
