from __future__ import annotations

import cv2
import numpy as np

DENOISE_METHODS = ("median", "bilateral", "none")


def denoise(image: np.ndarray, method: str = "median", ksize: int = 5) -> np.ndarray:
    """Suppress sensor noise while keeping hand edges sharp.

    Webcam frames are much noisier than the dataset images; without this the
    per-pixel skin classification produces a speckled mask.

    Args:
        image: uint8 image (grayscale or BGR).
        method: ``"median"``, ``"bilateral"`` or ``"none"``.
        ksize: Kernel size (median, must be odd) or neighbourhood diameter
            (bilateral).

    Returns:
        Filtered uint8 image of the same shape.

    Raises:
        ValueError: If ``method`` is unknown or ``ksize`` is invalid.
    """
    if method not in DENOISE_METHODS:
        raise ValueError(f"Unknown denoise method '{method}'. Use {DENOISE_METHODS}.")
    if ksize < 1 or (method == "median" and ksize % 2 == 0):
        raise ValueError(f"Invalid kernel size {ksize} for method '{method}'.")
    if method == "median":
        return cv2.medianBlur(image, ksize)
    if method == "bilateral":
        return cv2.bilateralFilter(image, ksize, 50, 50)
    return image.copy()


def unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.0,
    amount: float = 1.0,
) -> np.ndarray:
    """Sharpen edges: ``image + amount * (image - GaussianBlur(image, sigma))``.

    Downscaling to 28×28 averages away the hand contour and finger gaps;
    boosting the high-frequency component restores the contrast of edges.

    Args:
        image: uint8 grayscale image.
        sigma: Gaussian sigma (pixels) defining which detail scale is boosted.
        amount: Strength of the boost; ``0`` returns the image unchanged.

    Returns:
        Sharpened uint8 image of the same shape.

    Raises:
        ValueError: If ``sigma`` is not positive or ``amount`` is negative.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")
    if amount < 0:
        raise ValueError(f"amount must be non-negative, got {amount}.")
    img = image.astype(np.float32)
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    out = img + amount * (img - blurred)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def feather_mask(mask: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Convert a binary mask into a soft alpha matte with blurred edges.

    A hard mask leaves staircase edges after downscaling to 28×28, which never
    occur in the dataset; a soft edge blends the hand into the background.

    Args:
        mask: uint8 mask with values 0/255.
        sigma: Gaussian sigma in pixels; ``0`` disables feathering.

    Returns:
        float32 alpha matte in ``[0, 1]`` with the same shape as ``mask``.

    Raises:
        ValueError: If ``sigma`` is negative.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}.")
    alpha = mask.astype(np.float32) / 255.0
    if sigma == 0:
        return alpha
    return cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma)
