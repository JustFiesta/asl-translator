from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.vision.compose import (
    DATASET_BACKGROUND_LEVEL,
    center_and_pad,
    replace_background,
)
from src.vision.filters import denoise, feather_mask, unsharp_mask
from src.vision.normalize import normalize_hand_intensity
from src.vision.segment import hull_mask, refine_mask, skin_mask_ycrcb

IMG_SIZE = 28

# Step numbers follow docs/vision-preprocessing.md; step 10 (resize) always runs.
STEP_ROI = 1
STEP_SHARPEN = 2
STEP_SKIN = 3
STEP_MORPHOLOGY = 4
STEP_HULL = 5
STEP_FEATHER = 6
STEP_BACKGROUND = 7
STEP_CENTER = 8
STEP_NORMALIZE = 9
ALL_STEPS: frozenset[int] = frozenset(range(STEP_ROI, STEP_NORMALIZE + 1))

STEP_NAMES = {
    STEP_ROI: "ROI",
    STEP_SHARPEN: "sharpen 28x28",
    STEP_SKIN: "skin YCrCb+Otsu",
    STEP_MORPHOLOGY: "morphology",
    STEP_HULL: "landmark hull",
    STEP_FEATHER: "feather",
    STEP_BACKGROUND: "background",
    STEP_CENTER: "center+pad",
    STEP_NORMALIZE: "normalize",
}

# Below this fraction of the ROI the skin mask is assumed to have failed
# (e.g. gloves, extreme lighting) and the landmark hull is used instead.
_MIN_MASK_FRACTION = 0.05


def parse_steps(spec: str) -> frozenset[int]:
    """Parse a step selection such as ``"all"``, ``"1-4"`` or ``"1,3,5-7"``.

    Args:
        spec: Comma-separated step numbers and inclusive ranges, or ``"all"``.

    Returns:
        Set of selected step numbers.

    Raises:
        ValueError: If the spec is empty, malformed or names an unknown step.
    """
    spec = spec.strip().lower()
    if spec == "all":
        return ALL_STEPS
    steps: set[int] = set()
    try:
        for part in filter(None, (p.strip() for p in spec.split(","))):
            if "-" in part:
                lo, hi = (int(v) for v in part.split("-", 1))
                if lo > hi:
                    raise ValueError
                steps.update(range(lo, hi + 1))
            else:
                steps.add(int(part))
    except ValueError:
        raise ValueError(f"Malformed step selection '{spec}'.") from None
    if not steps:
        raise ValueError("Step selection is empty.")
    unknown = steps - ALL_STEPS
    if unknown:
        raise ValueError(f"Unknown steps {sorted(unknown)}; valid steps are 1-9.")
    return frozenset(steps)


def describe_steps(steps: frozenset[int]) -> str:
    """Return a short human-readable label such as ``"1,2,3"`` for overlays."""
    if steps == ALL_STEPS:
        return "all"
    return ",".join(str(s) for s in sorted(steps))


@dataclass
class VisionPipeline:
    """Background-robust preprocessing: full-resolution ROI → 28×28 image.

    Every step can be toggled through ``steps`` so its effect can be measured
    in isolation (ablation).  Disabled steps are skipped; steps that need a
    hand mask are no-ops while no mask exists (neither step 3 nor 5 enabled).
    Step 9 is executed before compositing because it only touches hand pixels
    and must not see the replaced background.  Step 2 (sharpening) runs last,
    on the 28×28 output, because that is where downscaling has softened the
    edges.  Implements ``HandPreprocessor``.

    Attributes:
        steps: Enabled step numbers (see ``STEP_*`` constants).
        sharpen_sigma: Unsharp-mask sigma in 28×28 output pixels.
        sharpen_amount: Unsharp-mask strength.
        mask_denoise: Pre-filter used only for skin segmentation (step 3);
            ``"median"``, ``"bilateral"`` or ``"none"``.  Never alters the
            model input.
        adaptive_skin: Estimate skin chroma from the landmarks.
        morph_kernel: Structuring element size, scaled for a ~200 px ROI.
        hull_dilate_px: Hull dilation radius, scaled for a ~200 px ROI.
        feather_sigma: Mask edge softening, scaled for a ~200 px ROI.
        background_level: Replacement background intensity.
        margin: Border around the hand as a fraction of its longer side.
    """

    steps: frozenset[int] = field(default_factory=lambda: ALL_STEPS)
    sharpen_sigma: float = 1.0
    sharpen_amount: float = 1.0
    mask_denoise: str = "median"
    adaptive_skin: bool = True
    morph_kernel: int = 5
    hull_dilate_px: int = 15
    feather_sigma: float = 2.0
    background_level: int = DATASET_BACKGROUND_LEVEL
    margin: float = 0.1

    def __post_init__(self) -> None:
        unknown = set(self.steps) - ALL_STEPS
        if unknown:
            raise ValueError(f"Unknown steps {sorted(unknown)}; valid steps are 1-9.")
        self.steps = frozenset(self.steps)

    def hand_mask(
        self,
        roi_bgr: np.ndarray,
        landmarks_px: np.ndarray | None,
    ) -> np.ndarray | None:
        """Compute the hand mask using only the enabled steps 3–5.

        Args:
            roi_bgr: BGR uint8 hand crop.
            landmarks_px: ``(21, 2)`` landmark coordinates relative to the ROI,
                or ``None``.

        Returns:
            uint8 mask (0/255) with the ROI's height/width, or ``None`` when
            neither skin segmentation nor the landmark hull is enabled/possible.
        """
        scale = max(roi_bgr.shape[:2]) / 200.0
        has_landmarks = landmarks_px is not None and len(landmarks_px) >= 3
        mask: np.ndarray | None = None

        if STEP_SKIN in self.steps:
            # Smoothing only for the chroma test: sensor noise speckles the mask.
            smooth = denoise(roi_bgr, self.mask_denoise)
            mask = skin_mask_ycrcb(smooth, landmarks_px, adaptive=self.adaptive_skin)

        if STEP_MORPHOLOGY in self.steps and mask is not None:
            kernel = max(3, int(round(self.morph_kernel * scale)) | 1)
            mask = refine_mask(mask, kernel, landmarks_px)

        if STEP_HULL in self.steps and has_landmarks:
            dilate = int(round(self.hull_dilate_px * scale))
            hull = hull_mask(roi_bgr.shape[:2], landmarks_px, dilate)
            if mask is None:
                mask = hull
            else:
                mask = cv2.bitwise_and(mask, hull)
                if np.count_nonzero(mask) < _MIN_MASK_FRACTION * mask.size:
                    mask = hull
        return mask

    def __call__(
        self,
        roi_bgr: np.ndarray,
        landmarks_px: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Preprocess one hand ROI into a dataset-like 28×28 image.

        Args:
            roi_bgr: BGR uint8 hand crop.
            landmarks_px: ``(21, 2)`` landmark coordinates relative to the ROI,
                or ``None``.

        Returns:
            A tuple ``(image_28x28_uint8, mask)``; ``mask`` matches the ROI size
            and is all zeros when no mask step is enabled.

        Raises:
            ValueError: If ``roi_bgr`` is empty or not a BGR image.
        """
        if roi_bgr.size == 0 or roi_bgr.ndim != 3:
            raise ValueError(f"Expected a non-empty BGR ROI, got {roi_bgr.shape}.")

        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        mask = self.hand_mask(roi_bgr, landmarks_px)
        if mask is None or not mask.any():
            empty = np.zeros(gray.shape, dtype=np.uint8)
            return self._finish(gray), empty

        if STEP_NORMALIZE in self.steps:
            gray = normalize_hand_intensity(gray, mask)

        if STEP_BACKGROUND in self.steps:
            sigma = self.feather_sigma * max(roi_bgr.shape[:2]) / 200.0
            alpha = (
                feather_mask(mask, sigma)
                if STEP_FEATHER in self.steps
                else feather_mask(mask, 0)
            )
            gray = replace_background(gray, alpha, self.background_level)

        if STEP_CENTER in self.steps:
            gray = center_and_pad(gray, mask, self.background_level, self.margin)
        return self._finish(gray), mask

    def _finish(self, gray: np.ndarray) -> np.ndarray:
        """Square, downscale to 28×28 (step 10) and optionally sharpen (step 2)."""
        small = self._resize(self._square(gray))
        if STEP_SHARPEN in self.steps:
            small = unsharp_mask(small, self.sharpen_sigma, self.sharpen_amount)
        return small

    @staticmethod
    def _square(gray: np.ndarray) -> np.ndarray:
        """Zero-pad to a square like the legacy crop, so aspect ratio is kept."""
        h, w = gray.shape
        if h == w:
            return gray
        side = max(h, w)
        square = np.zeros((side, side), dtype=np.uint8)
        square[:h, :w] = gray
        return square

    @staticmethod
    def _resize(image: np.ndarray) -> np.ndarray:
        """Downscale with area interpolation to avoid aliasing."""
        return cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
