"""OpenCV drawing helpers for the live camera window."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

THUMB = 140
MARGIN = 10


def draw_hand_overlay(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
) -> None:
    """Draw the hand bounding box and crop indicator on *frame* in-place.

    Args:
        frame: BGR image array from OpenCV.
        bbox: ``(x1, y1, x2, y2)`` pixel bounding box of the detected hand,
            or ``None`` when no hand was detected.
    """
    if bbox is None:
        return

    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
    corner = 14
    for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        dx = corner if cx == x1 else -corner
        dy = corner if cy == y1 else -corner
        cv2.line(frame, (cx, cy), (cx + dx, cy), (0, 255, 120), 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy), (0, 255, 120), 3)
    cv2.putText(
        frame,
        "28x28",
        (x1, max(y1 - 8, 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 220, 0),
        1,
    )


def _to_thumb(image: np.ndarray | None) -> np.ndarray:
    if image is None:
        return np.full((THUMB, THUMB, 3), 50, dtype=np.uint8)
    if image.ndim == 2:
        # Nearest-neighbour keeps the individual 28×28 pixels visible.
        thumb = cv2.resize(image, (THUMB, THUMB), interpolation=cv2.INTER_NEAREST)
        return cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
    return cv2.resize(image, (THUMB, THUMB), interpolation=cv2.INTER_NEAREST)


def draw_panels(
    frame: np.ndarray,
    panels: Sequence[tuple[str, np.ndarray | None]],
    footer: str = "",
) -> None:
    """Draw magnified thumbnails in a row along the bottom-right of the frame.

    Panels are laid out right-to-left so the first one (the model input)
    always stays in the same corner whether debug panels are shown or not.

    Args:
        frame: BGR image — modified in-place.
        panels: ``(title, image)`` pairs; image may be grayscale, BGR or
            ``None`` (drawn as a grey placeholder).
        footer: Text drawn under the first panel, e.g. the predicted letter.
    """
    h, w = frame.shape[:2]
    by = h - THUMB - MARGIN - 20
    for i, (title, image) in enumerate(panels):
        bx = w - (i + 1) * (THUMB + MARGIN)
        if bx < 0 or by < 0:
            break
        frame[by : by + THUMB, bx : bx + THUMB] = _to_thumb(image)
        cv2.rectangle(
            frame, (bx - 1, by - 1), (bx + THUMB, by + THUMB), (180, 180, 180), 1
        )
        cv2.putText(
            frame,
            title,
            (bx, by - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 180, 180),
            1,
        )
        if i == 0:
            text = footer if image is not None else "no hand"
            colour = (0, 220, 255) if image is not None else (120, 120, 120)
            cv2.putText(
                frame,
                text,
                (bx + 4, by + THUMB + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                colour,
                1,
            )
