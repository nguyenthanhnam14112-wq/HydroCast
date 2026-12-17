"""Unit tests for 3D-FFT wind separation, flow confidence guard, Stumpf bathymetry & stillwater HSI."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))

from hydrocast.stillwater_bathymetry import (
    analyze_stillwater_habitat,
    compute_flow_confidence,
    estimate_relative_depth_stumpf,
)
from hydrocast.wave_dispersion import estimate_current_3dfft, generate_wind_corrupted_stream


def test_3dfft_recovers_current_under_opposing_wind_waves():
    sim = generate_wind_corrupted_stream(
        width=128, height=128, num_frames=36, fps=20.0, meters_per_pixel=0.04,
        true_u_ms=1.0, wind_wave_amp=50.0, wind_dir=-1, depth_m=1.0, seed=11,
    )
    res = estimate_current_3dfft(
        sim["frames"], fps=float(sim["fps"]), meters_per_pixel=float(sim["meters_per_pixel"]), depth_m=1.0
    )
    assert abs(float(res["u_ms"]) - 1.0) < 0.20
    assert abs(float(res["v_ms"])) < 0.25


def test_confidence_guard_flags_mirror_stillwater():
    flat = np.full((120, 160), 120, dtype=np.uint8)
    conf = compute_flow_confidence(flat, flat)
    assert conf["is_stillwater"] is True
    assert conf["mean_confidence"] < 0.30


def test_stumpf_bathymetry_and_stillwater_hsi():
    rng = np.random.default_rng(5)
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:, :80] = (140, 120, 40)   # shallower blue-green
    img[:, 80:] = (70, 95, 30)     # deeper / vegetated shift
    img = np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)

    bathy = estimate_relative_depth_stumpf(img)
    assert bathy["relative_depth"].shape == (120, 160)
    assert float(np.min(bathy["relative_depth"])) >= 0.0
    assert float(np.max(bathy["relative_depth"])) <= 1.0

    sw = analyze_stillwater_habitat(img)
    assert sw["stillwater_hsi"].shape == (120, 160)
    assert float(np.max(sw["stillwater_hsi"])) > 0.0
