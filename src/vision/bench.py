"""Robustness benchmark: accuracy under synthetic degradations.

Answers the question the preprocessing module exists for: does CLAHE, gamma
or denoising keep the classifier accurate when lighting and noise get worse?
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from src.vision.preprocess import PERTURBATIONS, Step, perturb

DEFAULT_LEVELS = (0.0, 0.25, 0.5, 0.75)


class Predictor(Protocol):
    """Minimal prediction interface required by the benchmark."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted labels for an input feature matrix."""


def _degrade(
    X: np.ndarray,
    kind: str,
    level: float,
    pipeline: Step | None,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty_like(X, dtype=np.float32)
    for i, flat in enumerate(X):
        img = (np.clip(flat, 0, 1) * 255).round().astype(np.uint8).reshape(28, 28)
        img = perturb(img, kind, level, rng)
        if pipeline is not None:
            img = pipeline(img)
        out[i] = img.ravel() / 255.0
    return out


def run_benchmark(
    clf: Predictor,
    X: np.ndarray,
    y: np.ndarray,
    pipeline: Step | None = None,
    kinds: Sequence[str] = PERTURBATIONS,
    levels: Sequence[float] = DEFAULT_LEVELS,
    seed: int = 0,
) -> list[dict[str, object]]:
    """Measure accuracy for every (perturbation, level) pair.

    The perturbation is applied to the raw image first and the preprocessing
    pipeline afterwards, mirroring a degraded webcam frame passing through
    the live pipeline.

    Args:
        clf: Fitted predictor; it should have been trained with ``pipeline``.
        X: Clean feature matrix ``(n, 784)`` with values in ``[0, 1]``.
        y: True labels ``(n,)``.
        pipeline: Preprocessing applied after the perturbation, or ``None``.
        kinds: Perturbation names.
        levels: Strengths in ``[0, 1]``.
        seed: Seed for noise, so runs are comparable.

    Returns:
        One dict per pair with keys ``perturbation``, ``level``, ``accuracy``.

    Raises:
        ValueError: If ``X`` and ``y`` lengths differ or ``X`` is empty.
    """
    if len(X) != len(y):
        raise ValueError(f"X and y lengths differ: {len(X)} vs {len(y)}.")
    if len(X) == 0:
        raise ValueError("Benchmark needs at least one sample.")

    rows: list[dict[str, object]] = []
    for kind in kinds:
        for level in levels:
            X_deg = _degrade(X, kind, level, pipeline, seed)
            acc = float(np.mean(clf.predict(X_deg) == y))
            rows.append({"perturbation": kind, "level": level, "accuracy": acc})
    return rows


def format_table(rows: Sequence[dict[str, object]]) -> str:
    """Render benchmark rows as a perturbation × level text table.

    Args:
        rows: Output of ``run_benchmark``.

    Returns:
        Multi-line string ready to print.
    """
    levels = sorted({float(r["level"]) for r in rows})
    kinds = list(dict.fromkeys(str(r["perturbation"]) for r in rows))
    acc = {(str(r["perturbation"]), float(r["level"])): r["accuracy"] for r in rows}
    header = f"{'perturbation':<12}" + "".join(f"{lv:>8.2f}" for lv in levels)
    lines = [header, "-" * len(header)]
    for kind in kinds:
        cells = "".join(f"{acc.get((kind, lv), float('nan')):>8.3f}" for lv in levels)
        lines.append(f"{kind:<12}{cells}")
    return "\n".join(lines)


def write_csv(rows: Sequence[dict[str, object]], path: Path) -> None:
    """Save benchmark rows as CSV for plotting in the report.

    Args:
        rows: Output of ``run_benchmark``.
        path: Destination CSV path; parent directories are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["perturbation", "level", "accuracy"])
        writer.writeheader()
        writer.writerows(rows)
