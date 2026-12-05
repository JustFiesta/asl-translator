from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.model.classifiers.cnn import CnnPredictor
from src.vision.gradcam import (
    explain,
    gradcam,
    overlay_heatmap,
    supports_gradcam,
)


@pytest.fixture(scope="module")
def tiny_cnn() -> object:
    tf.random.set_seed(0)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(4, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(3, activation="softmax"),
        ]
    )
    return model


@pytest.fixture
def image() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random((28, 28)).astype(np.float32)


def test_gradcam_returns_normalised_heatmap(tiny_cnn, image) -> None:
    heatmap, probs = gradcam(tiny_cnn, image)

    assert heatmap.shape == (28, 28)
    assert 0.0 <= heatmap.min() and heatmap.max() <= 1.0
    assert probs.shape == (3,)
    assert probs.sum() == pytest.approx(1.0, abs=1e-5)


def test_gradcam_accepts_flat_vector(tiny_cnn, image) -> None:
    heatmap, _ = gradcam(tiny_cnn, image.ravel(), class_idx=1)

    assert heatmap.shape == (28, 28)


def test_gradcam_rejects_wrong_size(tiny_cnn) -> None:
    with pytest.raises(ValueError, match="28x28"):
        gradcam(tiny_cnn, np.zeros(10))


def test_gradcam_rejects_model_without_conv() -> None:
    dense = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(2, activation="softmax"),
        ]
    )

    with pytest.raises(ValueError, match="Conv2D"):
        gradcam(dense, np.zeros((28, 28)))


def test_explain_returns_sorted_top_k(tiny_cnn, image) -> None:
    predictor = CnnPredictor(tiny_cnn, ["A", "B", "C"])

    heatmap, top = explain(predictor, image.ravel(), k=2)

    assert heatmap.shape == (28, 28)
    assert len(top) == 2
    assert top[0][1] >= top[1][1]
    assert {lbl for lbl, _ in top} <= {"A", "B", "C"}


def test_explain_rejects_sklearn_model(trained_clf, image) -> None:
    assert not supports_gradcam(trained_clf)
    with pytest.raises(TypeError, match="CNN"):
        explain(trained_clf, image.ravel())


def test_overlay_heatmap_shape() -> None:
    out = overlay_heatmap(np.zeros((28, 28), np.uint8), np.ones((28, 28)), size=56)

    assert out.shape == (56, 56, 3)
    assert out.dtype == np.uint8
