from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np


class HandPreprocessor(Protocol):
    """Turns a full-resolution hand ROI into a 28×28 dataset-like image.

    Implementations are injected into ``CameraSource`` so the capture code stays
    independent of the concrete image-processing strategy.
    """

    def __call__(
        self,
        roi_bgr: np.ndarray,
        landmarks_px: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Preprocess one hand region.

        Args:
            roi_bgr: BGR uint8 crop around the detected hand.
            landmarks_px: ``(21, 2)`` landmark ``(x, y)`` pixel coordinates
                relative to ``roi_bgr``, or ``None`` when unavailable.

        Returns:
            A tuple of:
                - uint8 array of shape ``(28, 28)`` ready for flattening
                - uint8 hand mask (0/255) with the same height/width as ``roi_bgr``
        """
        ...
