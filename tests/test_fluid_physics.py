"""Unit tests for 2D fluid dynamics feature extraction."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))

from hydrocast.fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks


def test_solid_body_rotation_vorticity():
    # u = -omega * y, v = +omega * x => vorticity dv/dx - du/dy = 2 * omega
    h, w = 80, 80
    dx = 0.01
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) * dx
    omega = 3.0
    u = -omega * yy
    v = omega * xx

    phys = compute_physics_fields(u, v, meters_per_pixel=dx, smooth_sigma=0.0)
    interior_vort = phys["vorticity_s1"][10:-10, 10:-10]
    assert np.allclose(interior_vort, 2.0 * omega, atol=0.1)


def test_shear_and_eddy_detection():
    h, w = 100, 120
    u = np.ones((h, w), dtype=np.float32) * 1.2
    v = np.zeros((h, w), dtype=np.float32)
    # Create a calm wake pocket behind a boulder
    u[40:70, 50:90] = 0.15
    v[45:65, 55:75] = 0.25

    phys = compute_physics_fields(u, v, meters_per_pixel=0.01, smooth_sigma=1.0)
    eddy, seam = detect_eddy_and_seam_masks(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"])
    assert np.any(eddy)
    assert np.any(seam)
