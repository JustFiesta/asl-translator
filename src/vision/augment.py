from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_IMG_SIZE = 28


@dataclass(frozen=True)
class PhotometricConfig:
    """Ranges of the random photometric distortions applied during training.

    Attributes:
        brightness: Max additive shift, as a fraction of full scale.
        contrast: ``(low, high)`` multiplicative contrast factor around the mean.
        gamma: ``(low, high)`` gamma exponent range.
        noise_std: Max std of additive Gaussian noise (in ``[0, 1]`` units).
        blur_sigma: Max Gaussian blur sigma in pixels.
        gradient: Max amplitude of a linear lighting gradient across the image.
    """

    brightness: float = 0.2
    contrast: tuple[float, float] = (0.8, 1.2)
    gamma: tuple[float, float] = (0.7, 1.4)
    noise_std: float = 0.03
    blur_sigma: float = 1.0
    gradient: float = 0.15


def _augment_one(
    img: np.ndarray,
    rng: np.random.Generator,
    cfg: PhotometricConfig,
) -> np.ndarray:
    """Apply one random draw of every distortion to a single 28×28 image."""
    mean = float(img.mean())
    img = (img - mean) * rng.uniform(*cfg.contrast) + mean
    img = img + rng.uniform(-cfg.brightness, cfg.brightness)

    angle = rng.uniform(0, 2 * np.pi)
    ramp = np.linspace(-1.0, 1.0, _IMG_SIZE, dtype=np.float32)
    xx, yy = np.meshgrid(ramp, ramp)
    img = img + rng.uniform(0, cfg.gradient) * (
        np.cos(angle) * xx + np.sin(angle) * yy
    )

    img = np.clip(img, 0.0, 1.0) ** rng.uniform(*cfg.gamma)

    sigma = rng.uniform(0, cfg.blur_sigma)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigmaX=sigma)

    img = img + rng.normal(0.0, rng.uniform(0, cfg.noise_std), img.shape)
    return np.clip(img, 0.0, 1.0)


def augment_photometric(
    X: np.ndarray,
    rng: np.random.Generator | None = None,
    config: PhotometricConfig | None = None,
) -> np.ndarray:
    """Randomly distort brightness, contrast, gamma, blur, noise and lighting.

    Simulates webcam conditions on clean dataset images without touching the
    hand shape, so labels stay valid.  Intended for training only.

    Args:
        X: float array of shape ``(n_samples, 784)`` with values in ``[0, 1]``.
        rng: Random generator; a fresh unseeded one is used when ``None``.
        config: Distortion ranges; defaults to ``PhotometricConfig()``.

    Returns:
        float32 array of the same shape with values in ``[0, 1]``.

    Raises:
        ValueError: If ``X`` does not have shape ``(n, 784)``.
    """
    if X.ndim != 2 or X.shape[1] != _IMG_SIZE * _IMG_SIZE:
        raise ValueError(f"Expected X of shape (n, 784), got {X.shape}.")
    rng = rng if rng is not None else np.random.default_rng()
    cfg = config if config is not None else PhotometricConfig()
    imgs = X.reshape(-1, _IMG_SIZE, _IMG_SIZE).astype(np.float32)
    out = np.stack([_augment_one(img, rng, cfg) for img in imgs]) if len(imgs) else imgs
    return out.reshape(X.shape).astype(np.float32)
