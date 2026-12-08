from __future__ import annotations

import numpy as np
import pytest

from src.inference.camera import _crop_to_feature
from src.vision.compose import DATASET_BACKGROUND_LEVEL
from src.vision.pipeline import VisionPipeline, parse_steps
from tests.vision.conftest import iou


def test_pipeline_removes_textured_background(hand_scene) -> None:
    roi, true_mask, landmarks = hand_scene

    img, mask = VisionPipeline()(roi, landmarks)

    assert img.shape == (28, 28) and img.dtype == np.uint8
    assert iou(mask, true_mask) > 0.9
    corners = [img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]]
    assert all(abs(int(c) - DATASET_BACKGROUND_LEVEL) <= 2 for c in corners)


def test_pipeline_works_without_landmarks(hand_scene) -> None:
    roi, true_mask, _ = hand_scene

    img, mask = VisionPipeline()(roi, None)

    assert img.shape == (28, 28)
    assert iou(mask, true_mask) > 0.9


def test_pipeline_falls_back_to_hull_when_no_skin(hand_scene) -> None:
    roi, _, landmarks = hand_scene
    gloved = roi.copy()
    gloved[:] = (90, 90, 90)  # no skin anywhere

    _, mask = VisionPipeline()(gloved, landmarks)

    assert mask[100, 100] == 255


def test_pipeline_without_skin_or_landmarks_returns_plain_resize() -> None:
    roi = np.full((60, 80, 3), 90, dtype=np.uint8)

    img, mask = VisionPipeline()(roi, None)

    assert img.shape == (28, 28) and not mask.any()


def test_pipeline_rejects_empty_roi() -> None:
    with pytest.raises(ValueError, match="ROI"):
        VisionPipeline()(np.zeros((0, 0, 3), dtype=np.uint8), None)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("all", set(range(1, 10))),
        ("1", {1}),
        ("1-3", {1, 2, 3}),
        ("1, 3,5-6", {1, 3, 5, 6}),
    ],
)
def test_parse_steps_accepts_valid_specs(spec: str, expected: set[int]) -> None:
    assert parse_steps(spec) == frozenset(expected)


@pytest.mark.parametrize("spec", ["", "0", "10", "3-1", "a", "1-x"])
def test_parse_steps_rejects_invalid_specs(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_steps(spec)


def test_pipeline_rejects_unknown_steps() -> None:
    with pytest.raises(ValueError, match="Unknown steps"):
        VisionPipeline(steps=frozenset({1, 11}))


def test_step_1_only_matches_legacy_crop(hand_scene) -> None:
    roi, _, landmarks = hand_scene
    _, legacy_img = _crop_to_feature(roi, (0, 0, roi.shape[1], roi.shape[0]))

    img, mask = VisionPipeline(steps=frozenset({1}))(roi, landmarks)

    np.testing.assert_array_equal(img, legacy_img)
    assert not mask.any()


def test_skin_step_alone_produces_mask_but_keeps_background(hand_scene) -> None:
    roi, true_mask, landmarks = hand_scene

    img, mask = VisionPipeline(steps=frozenset({1, 3}))(roi, landmarks)
    _, legacy_img = _crop_to_feature(roi, (0, 0, roi.shape[1], roi.shape[0]))

    assert iou(mask, true_mask) > 0.9
    np.testing.assert_array_equal(img, legacy_img)


def test_hull_step_alone_provides_mask(hand_scene) -> None:
    roi, _, landmarks = hand_scene

    _, mask = VisionPipeline(steps=frozenset({1, 5}))(roi, landmarks)

    assert mask[100, 100] == 255


def test_background_step_without_feather_replaces_background(hand_scene) -> None:
    roi, _, landmarks = hand_scene
    pipe = VisionPipeline(steps=frozenset({1, 3, 7}))

    img, _ = pipe(roi, landmarks)

    assert img[0, 0] == DATASET_BACKGROUND_LEVEL


@pytest.mark.parametrize("n", range(1, 10))
def test_every_prefix_of_steps_runs(hand_scene, n: int) -> None:
    roi, _, landmarks = hand_scene

    img, mask = VisionPipeline(steps=frozenset(range(1, n + 1)))(roi, landmarks)

    assert img.shape == (28, 28) and mask.shape == roi.shape[:2]


def test_sharpen_step_alone_boosts_edges_of_legacy_input(hand_scene) -> None:
    roi, _, landmarks = hand_scene
    _, legacy_img = _crop_to_feature(roi, (0, 0, roi.shape[1], roi.shape[0]))

    img, mask = VisionPipeline(steps=frozenset({1, 2}))(roi, landmarks)

    def edge_energy(a: np.ndarray) -> float:
        return float(np.abs(np.diff(a.astype(int), axis=1)).sum())

    assert edge_energy(img) > edge_energy(legacy_img)
    assert not mask.any()


def test_sharpen_step_with_zero_amount_equals_step_1(hand_scene) -> None:
    roi, _, landmarks = hand_scene

    base, _ = VisionPipeline(steps=frozenset({1}))(roi, landmarks)
    img, _ = VisionPipeline(steps=frozenset({1, 2}), sharpen_amount=0.0)(
        roi, landmarks
    )

    np.testing.assert_array_equal(img, base)
