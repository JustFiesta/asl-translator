from __future__ import annotations

import numpy as np

# Intensity moments of the central 12×12 region of sign_mnist_train.csv images,
# which is dominated by the hand.
DATASET_HAND_MEAN = 145.0
DATASET_HAND_STD = 41.0


def normalize_hand_intensity(
    gray: np.ndarray,
    mask: np.ndarray,
    target_mean: float = DATASET_HAND_MEAN,
    target_std: float = DATASET_HAND_STD,
) -> np.ndarray:
    """Match the hand's brightness and contrast to the dataset (moment matching).

    Statistics are computed only under ``mask``, so background texture is never
    amplified; that is why global CLAHE/gamma on the whole crop did not help.
    Pixels outside the mask are returned unchanged.

    Args:
        gray: uint8 grayscale image.
        mask: uint8 mask (0/255) with the same shape.
        target_mean: Desired mean intensity of hand pixels.
        target_std: Desired standard deviation of hand pixels.

    Returns:
        uint8 image; ``gray`` unchanged if the mask is empty or the hand is flat.

    Raises:
        ValueError: If shapes differ or ``target_std`` is negative.
    """
    if gray.shape != mask.shape:
        raise ValueError(f"Shape mismatch: gray {gray.shape} vs mask {mask.shape}.")
    if target_std < 0:
        raise ValueError(f"target_std must be non-negative, got {target_std}.")
    hand = mask > 0
    if not hand.any():
        return gray.copy()

    values = gray[hand].astype(np.float32)
    std = float(values.std())
    if std < 1e-6:
        return gray.copy()

    out = gray.astype(np.float32)
    out[hand] = (values - float(values.mean())) / std * target_std + target_mean
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
