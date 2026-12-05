"""Grad-CAM: show which pixels of the 28×28 input drive the CNN's decision."""

from __future__ import annotations

import cv2
import numpy as np

try:  # pragma: no cover - optional dependency path
    import tensorflow as tf
except ImportError:  # pragma: no cover
    tf = None


def _last_conv_layer(model: object) -> object:
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    raise ValueError("Model has no Conv2D layer; Grad-CAM needs one.")


def gradcam(
    model: object,
    image: np.ndarray,
    class_idx: int | None = None,
    layer_name: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a Grad-CAM heatmap for one image.

    Gradients of the class score w.r.t. the last convolutional feature maps
    weigh each map by how much it supports that class; the ReLU keeps only
    positive evidence.

    Args:
        model: Trained Keras model taking ``(1, 28, 28, 1)`` input.
        image: Image of shape ``(28, 28)`` or ``(784,)`` with values in ``[0, 1]``.
        class_idx: Class to explain; defaults to the predicted class.
        layer_name: Conv layer to use; defaults to the last ``Conv2D``.

    Returns:
        A tuple ``(heatmap, probs)``: float32 ``(28, 28)`` heatmap in ``[0, 1]``
        and the model's class probabilities of shape ``(n_classes,)``.

    Raises:
        RuntimeError: If TensorFlow is unavailable.
        ValueError: If the model has no Conv2D layer or the image has a wrong size.
    """
    if tf is None:  # pragma: no cover
        raise RuntimeError("TensorFlow is required for Grad-CAM.")
    img = np.asarray(image, dtype=np.float32)
    if img.size != 28 * 28:
        raise ValueError(f"Expected a 28x28 image, got {img.shape}.")
    x = tf.convert_to_tensor(img.reshape(1, 28, 28, 1))

    conv = model.get_layer(layer_name) if layer_name else _last_conv_layer(model)

    # Replay the layers by hand: a Sequential model loaded from disk does not
    # always expose ``model.inputs`` for building a sub-model in Keras 3.
    with tf.GradientTape() as tape:
        out = x
        feature_maps = None
        for layer in model.layers:
            out = layer(out, training=False)
            if layer is conv:
                feature_maps = out
                tape.watch(feature_maps)
        probs = out
        idx = int(tf.argmax(probs[0])) if class_idx is None else class_idx
        score = probs[:, idx]

    grads = tape.gradient(score, feature_maps)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(feature_maps[0] * weights, axis=-1)).numpy()
    cam = cv2.resize(cam.astype(np.float32), (28, 28), interpolation=cv2.INTER_LINEAR)
    peak = float(cam.max())
    cam = cam / peak if peak > 0 else np.zeros_like(cam)
    return cam.astype(np.float32), probs.numpy()[0]


def supports_gradcam(predictor: object) -> bool:
    """Tell whether a loaded predictor wraps a Keras CNN.

    Args:
        predictor: Any object returned by ``load_model``.

    Returns:
        ``True`` when it exposes ``keras_model`` and ``labels``.
    """
    return hasattr(predictor, "keras_model") and hasattr(predictor, "labels")


def explain(
    predictor: object,
    vector: np.ndarray,
    k: int = 3,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Grad-CAM heatmap and top-k classes for one input of a CNN predictor.

    Args:
        predictor: Predictor for which ``supports_gradcam`` is ``True``.
        vector: Input of shape ``(784,)`` with values in ``[0, 1]``.
        k: Number of top classes to return.

    Returns:
        A tuple ``(heatmap, top)``: ``(28, 28)`` heatmap for the predicted
        class and a list of ``(label, probability)`` sorted descending.

    Raises:
        TypeError: If ``predictor`` is not a CNN predictor.
    """
    if not supports_gradcam(predictor):
        raise TypeError("Grad-CAM is only available for CNN (.keras) models.")
    heatmap, probs = gradcam(predictor.keras_model, vector)
    labels = predictor.labels
    order = np.argsort(probs)[::-1][:k]
    return heatmap, [(labels[i], float(probs[i])) for i in order]


def overlay_heatmap(
    gray: np.ndarray,
    heatmap: np.ndarray,
    size: int = 140,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a heatmap over a grayscale image as a magnified BGR thumbnail.

    Args:
        gray: ``uint8`` grayscale image (any size).
        heatmap: Float heatmap in ``[0, 1]`` (any size).
        size: Output side length in pixels.
        alpha: Heatmap opacity.

    Returns:
        ``uint8`` BGR image of shape ``(size, size, 3)``.
    """
    base = cv2.resize(gray, (size, size), interpolation=cv2.INTER_NEAREST)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    heat = cv2.resize(
        heatmap.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR
    )
    heat = cv2.applyColorMap(
        (np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)
