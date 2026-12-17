"""Unit tests for optical flow estimators and synthetic benchmark."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))

from hydrocast.optical_flow import compute_mean_velocity_field, estimate_flow
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def test_synthetic_shift_recovery():
    rng = np.random.default_rng(7)
    base = rng.integers(40, 220, size=(128, 128), dtype=np.uint8)
    import cv2
    base = cv2.GaussianBlur(base, (5, 5), 1.2)
    # Shift right by 3 px
    M = np.float32([[1, 0, 3], [0, 1, 0]])
    shifted = cv2.warpAffine(base, M, (128, 128), borderMode=cv2.BORDER_WRAP)

    for method in ("dis_fast", "dis_medium", "farneback", "fft_lspiv"):
        u, v = estimate_flow(base, shifted, method=method)
        med_u = float(np.median(u[24:-24, 24:-24]))
        med_v = float(np.median(v[24:-24, 24:-24]))
        assert abs(med_u - 3.0) < 0.8, f"{method} failed u={med_u}"
        assert abs(med_v) < 0.6, f"{method} failed v={med_v}"


def test_synthetic_boulder_pipeline():
    bench = generate_synthetic_river_boulder(width=240, height=160, num_frames=10, seed=1)
    vel = compute_mean_velocity_field(
        bench["frames"], method="dis_fast", fps=float(bench["fps"]),
        meters_per_pixel=float(bench["meters_per_pixel"]), use_glare_filter=False,
    )
    assert vel["u_ms"].shape == (160, 240)
    assert vel["cpu_fps"] > 1.0
