"""Save what the live pipeline saw, so recognition problems can be reproduced."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# 28×28 images are unreadable as-is; nearest-neighbour keeps the pixel grid.
_UPSCALE = 280


def save_snapshot(
    directory: Path,
    images: Mapping[str, np.ndarray | None],
    stamp: str | None = None,
) -> list[Path]:
    """Write each available debug image to ``directory`` as PNG.

    Args:
        directory: Output folder; created if missing.
        images: Name → image (grayscale or BGR). ``None`` entries are skipped,
            e.g. the Grad-CAM panel for a non-CNN model.
        stamp: Filename prefix; defaults to the current time, so consecutive
            snapshots never overwrite each other.

    Returns:
        Paths of the files written, in ``images`` order.

    Raises:
        ValueError: If a name is empty or contains a path separator.
    """
    stamp = stamp or datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, image in images.items():
        if not name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid snapshot name {name!r}.")
        if image is None:
            continue
        if max(image.shape[:2]) < _UPSCALE:
            image = cv2.resize(
                image, (_UPSCALE, _UPSCALE), interpolation=cv2.INTER_NEAREST
            )
        path = directory / f"{stamp}_{name}.png"
        cv2.imwrite(str(path), image)
        written.append(path)
    return written


def format_top(top: list[tuple[str, float]]) -> str:
    """Render top-k predictions as ``"W 34% | V 21% | K 9%"``.

    Args:
        top: ``(label, probability)`` pairs, most likely first.

    Returns:
        Single-line summary; empty string for no predictions.
    """
    return " | ".join(f"{label} {prob:.0%}" for label, prob in top)
