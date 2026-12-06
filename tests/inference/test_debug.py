from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.inference.debug import format_top, save_snapshot


def test_save_snapshot_writes_available_images(tmp_path: Path) -> None:
    images = {
        "frame": np.zeros((480, 640, 3), dtype=np.uint8),
        "model_input": np.zeros((28, 28), dtype=np.uint8),
        "gradcam": None,
    }

    written = save_snapshot(tmp_path / "debug", images, stamp="t")

    assert [p.name for p in written] == ["t_frame.png", "t_model_input.png"]
    assert all(p.exists() for p in written)


def test_save_snapshot_rejects_path_in_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        save_snapshot(tmp_path, {"../x": np.zeros((2, 2), np.uint8)})


def test_format_top() -> None:
    assert format_top([("W", 0.34), ("V", 0.21)]) == "W 34% | V 21%"
    assert format_top([]) == ""
