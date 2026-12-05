"""Classic image preprocessing applied to the grayscale hand crop.

Every step is a pure function ``uint8 (H, W) -> uint8 (H, W)`` so steps can be
chained freely and reused both on live webcam crops and on dataset images.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

Step = Callable[[np.ndarray], np.ndarray]

PERTURBATIONS = ("brightness", "contrast", "noise", "blur")


def _check_gray(gray: np.ndarray) -> None:
    if gray.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {gray.shape}.")
    if gray.dtype != np.uint8:
        raise ValueError(f"Expected dtype uint8, got {gray.dtype}.")


def apply_clahe(
    gray: np.ndarray,
    clip: float = 2.0,
    tile: tuple[int, int] = (4, 4),
) -> np.ndarray:
    """Equalise local contrast with CLAHE.

    Local (tile-based) equalisation copes with uneven lighting across the
    hand far better than a single global histogram, while the clip limit
    stops noise in flat regions from being amplified.

    Args:
        gray: Grayscale ``uint8`` image.
        clip: Contrast limit per tile.
        tile: Number of tiles along ``(x, y)``.

    Returns:
        Contrast-equalised ``uint8`` image of the same shape.

    Raises:
        ValueError: If ``gray`` is not a 2-D ``uint8`` array.
    """
    _check_gray(gray)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tile).apply(gray)


def equalize_hist(gray: np.ndarray) -> np.ndarray:
    """Equalise the global histogram.

    Args:
        gray: Grayscale ``uint8`` image.

    Returns:
        Equalised ``uint8`` image of the same shape.

    Raises:
        ValueError: If ``gray`` is not a 2-D ``uint8`` array.
    """
    _check_gray(gray)
    return cv2.equalizeHist(gray)


def gamma_correct(gray: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Apply gamma correction through a lookup table.

    Args:
        gray: Grayscale ``uint8`` image.
        gamma: Exponent; ``< 1`` brightens, ``> 1`` darkens.

    Returns:
        Gamma-corrected ``uint8`` image.

    Raises:
        ValueError: If ``gamma`` is not positive or ``gray`` is invalid.
    """
    _check_gray(gray)
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}.")
    lut = (np.linspace(0.0, 1.0, 256) ** gamma * 255.0).round().astype(np.uint8)
    return cv2.LUT(gray, lut)


def auto_gamma(gray: np.ndarray) -> np.ndarray:
    """Choose gamma so the mean brightness maps to mid-grey.

    A fixed gamma only helps for one lighting condition; deriving it from the
    image mean normalises both under- and over-exposed crops.

    Args:
        gray: Grayscale ``uint8`` image.

    Returns:
        Gamma-corrected ``uint8`` image.

    Raises:
        ValueError: If ``gray`` is not a 2-D ``uint8`` array.
    """
    _check_gray(gray)
    mean = float(np.clip(gray.mean() / 255.0, 1e-3, 1 - 1e-3))
    return gamma_correct(gray, float(np.log(0.5) / np.log(mean)))


def denoise(gray: np.ndarray, method: str = "gaussian", ksize: int = 3) -> np.ndarray:
    """Suppress sensor noise with a smoothing filter.

    Args:
        gray: Grayscale ``uint8`` image.
        method: ``"gaussian"`` or ``"median"`` (better for salt-and-pepper).
        ksize: Odd kernel size.

    Returns:
        Smoothed ``uint8`` image.

    Raises:
        ValueError: On an unknown method, even/non-positive ``ksize`` or
            invalid ``gray``.
    """
    _check_gray(gray)
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError(f"ksize must be a positive odd number, got {ksize}.")
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0)
    if method == "median":
        return cv2.medianBlur(gray, ksize)
    raise ValueError(f"Unknown denoise method '{method}'.")


PREPROCESSORS: dict[str, Step] = {
    "clahe": apply_clahe,
    "equalize": equalize_hist,
    "gamma": auto_gamma,
    "gaussian": lambda g: denoise(g, "gaussian"),
    "median": lambda g: denoise(g, "median"),
}


def parse_steps(spec: str | None) -> list[str]:
    """Split a comma-separated CLI value into step names.

    Args:
        spec: e.g. ``"clahe,median"``; ``None`` or empty means no steps.

    Returns:
        List of stripped, non-empty step names.
    """
    if not spec:
        return []
    return [part.strip() for part in spec.split(",") if part.strip()]


def build_pipeline(names: Sequence[str]) -> Step:
    """Compose named preprocessing steps into a single callable.

    Args:
        names: Step names from ``PREPROCESSORS``, applied in order.

    Returns:
        Function applying all steps; identity when ``names`` is empty.

    Raises:
        ValueError: If any name is not in ``PREPROCESSORS``.
    """
    unknown = [n for n in names if n not in PREPROCESSORS]
    if unknown:
        raise ValueError(
            f"Unknown preprocessing step(s) {unknown}. "
            f"Choose from: {sorted(PREPROCESSORS)}"
        )
    steps = [PREPROCESSORS[n] for n in names]

    def pipeline(gray: np.ndarray) -> np.ndarray:
        for step in steps:
            gray = step(gray)
        return gray

    return pipeline


def steps_path(model_path: Path) -> Path:
    """Return the sidecar file that records a model's preprocessing steps.

    Args:
        model_path: Path of the model artifact.

    Returns:
        ``<model>.preprocess.json`` next to the model.
    """
    return model_path.with_suffix(".preprocess.json")


def save_steps(model_path: Path, names: Sequence[str]) -> None:
    """Store the preprocessing steps a model was trained with.

    Inference must replay the exact training preprocessing; storing it next
    to the model avoids silently mismatched feature spaces.

    Args:
        model_path: Path of the model artifact.
        names: Step names applied during training.
    """
    path = steps_path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(names)), encoding="utf-8")


def load_steps(model_path: Path) -> list[str]:
    """Read the preprocessing steps stored for a model.

    Args:
        model_path: Path of the model artifact.

    Returns:
        Stored step names; empty when no sidecar exists (legacy models).

    Raises:
        ValueError: If the sidecar is not a JSON list of strings.
    """
    path = steps_path(model_path)
    if not path.exists():
        return []
    names = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"Malformed preprocessing sidecar: {path}")
    return names


def apply_to_vectors(X: np.ndarray, pipeline: Step, size: int = 28) -> np.ndarray:
    """Run a pipeline over flattened ``[0, 1]`` image vectors.

    Lets training data pass through exactly the same preprocessing as live
    crops so train and inference feature spaces keep matching.

    Args:
        X: Float array of shape ``(n, size * size)`` with values in ``[0, 1]``.
        pipeline: Callable produced by ``build_pipeline``.
        size: Image side length.

    Returns:
        float32 array of the same shape with values in ``[0, 1]``.

    Raises:
        ValueError: If ``X`` does not have ``size * size`` columns.
    """
    if X.ndim != 2 or X.shape[1] != size * size:
        raise ValueError(f"Expected shape (n, {size * size}), got {X.shape}.")
    imgs = (np.clip(X, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    out = np.empty_like(X, dtype=np.float32)
    for i, flat in enumerate(imgs):
        out[i] = pipeline(flat.reshape(size, size)).ravel() / 255.0
    return out


def perturb(
    gray: np.ndarray,
    kind: str,
    level: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Degrade an image synthetically to test robustness.

    Args:
        gray: Grayscale ``uint8`` image.
        kind: One of ``PERTURBATIONS``.
        level: Strength in ``[0, 1]``; ``0`` returns the image unchanged.
        rng: Random generator used for noise (deterministic when given).

    Returns:
        Degraded ``uint8`` image.

    Raises:
        ValueError: On unknown ``kind`` or ``level`` outside ``[0, 1]``.
    """
    _check_gray(gray)
    if kind not in PERTURBATIONS:
        raise ValueError(f"Unknown perturbation '{kind}'. Choose from {PERTURBATIONS}.")
    if not 0.0 <= level <= 1.0:
        raise ValueError(f"level must be in [0, 1], got {level}.")
    if level == 0.0:
        return gray.copy()

    img = gray.astype(np.float32)
    if kind == "brightness":
        # Darkening is the realistic failure mode for webcams indoors.
        img = img * (1.0 - 0.8 * level)
    elif kind == "contrast":
        img = (img - img.mean()) * (1.0 - 0.8 * level) + img.mean()
    elif kind == "noise":
        rng = rng or np.random.default_rng(0)
        img = img + rng.normal(0.0, 60.0 * level, img.shape)
    else:
        k = 2 * round(level * 3) + 1
        img = cv2.GaussianBlur(gray, (k, k), 0).astype(np.float32)
    return np.clip(img, 0, 255).round().astype(np.uint8)
