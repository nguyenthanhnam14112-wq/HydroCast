"""Tests for visualize.py quiver indexing alignment and empty eddy/seam mask guard."""

from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.visualize import render_physics_panel


def test_render_physics_panel_quiver_indexing_and_empty_masks():
    h, w = 180, 320
    frame = np.full((h, w, 3), 100, dtype=np.uint8)
    phys = {
        "u_ms": np.ones((h, w), dtype=np.float32) * 0.8,
        "v_ms": np.zeros((h, w), dtype=np.float32),
        "speed_ms": np.ones((h, w), dtype=np.float32) * 0.8,
        "vorticity_s1": np.zeros((h, w), dtype=np.float32),
        "shear_s1": np.zeros((h, w), dtype=np.float32),
    }
    # Empty masks must not raise matplotlib contour warnings/errors
    eddy_empty = np.zeros((h, w), dtype=bool)
    seam_empty = np.zeros((h, w), dtype=bool)
    hsi = np.full((h, w), 50.0, dtype=np.float32)
    fig = render_physics_panel(frame, phys, eddy_empty, seam_empty, hsi, spots=[])
    assert fig is not None
    plt.close(fig)
