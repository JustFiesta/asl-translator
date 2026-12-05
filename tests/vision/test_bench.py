from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.vision.bench import format_table, run_benchmark, write_csv


class _MeanThreshold:
    """Predicts 'bright' / 'dark' from mean intensity — easy to reason about."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(X.mean(axis=1) > 0.5, "bright", "dark")


@pytest.fixture
def bright_dark() -> tuple[np.ndarray, np.ndarray]:
    X = np.vstack([np.full((5, 784), 0.8), np.full((5, 784), 0.2)]).astype(np.float32)
    y = np.array(["bright"] * 5 + ["dark"] * 5)
    return X, y


def test_benchmark_covers_full_grid(bright_dark) -> None:
    X, y = bright_dark

    rows = run_benchmark(_MeanThreshold(), X, y, kinds=["noise", "blur"], levels=[0, 1])

    assert len(rows) == 4
    assert {r["perturbation"] for r in rows} == {"noise", "blur"}


def test_benchmark_clean_accuracy_is_perfect_and_darkening_hurts(bright_dark) -> None:
    X, y = bright_dark

    rows = run_benchmark(_MeanThreshold(), X, y, kinds=["brightness"], levels=[0, 1])

    acc = {r["level"]: r["accuracy"] for r in rows}
    assert acc[0] == 1.0
    assert acc[1] < 1.0


def test_benchmark_applies_pipeline_after_perturbation(bright_dark) -> None:
    X, y = bright_dark
    # A pipeline that whitens everything erases the cue, so only half is right.
    rows = run_benchmark(
        _MeanThreshold(), X, y, lambda g: np.full_like(g, 255), ["blur"], [0]
    )

    assert rows[0]["accuracy"] == pytest.approx(0.5)


def test_benchmark_rejects_mismatched_lengths(bright_dark) -> None:
    X, y = bright_dark

    with pytest.raises(ValueError, match="lengths"):
        run_benchmark(_MeanThreshold(), X, y[:3])


def test_benchmark_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        run_benchmark(_MeanThreshold(), np.zeros((0, 784)), np.array([]))


def test_format_table_and_csv(tmp_path: Path) -> None:
    rows = [
        {"perturbation": "noise", "level": 0.0, "accuracy": 1.0},
        {"perturbation": "noise", "level": 0.5, "accuracy": 0.75},
    ]
    out = tmp_path / "sub" / "bench.csv"

    table = format_table(rows)
    write_csv(rows, out)

    assert "noise" in table and "0.750" in table
    with out.open() as fh:
        assert len(list(csv.DictReader(fh))) == 2
