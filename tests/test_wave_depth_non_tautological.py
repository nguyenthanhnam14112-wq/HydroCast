"""Non-tautological tests for 3D-FFT wave-dispersion depth inversion (positive recovery & negative observability gate)."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.wave_dispersion import estimate_depth_wave_dispersion, generate_wind_corrupted_stream


def test_wave_depth_positive_recovery_intermediate_water():
    """With T=96 frames (4.8s) and intermediate-water waves (1.4-4.2m), cBathy must recover h=0.55m within +/-0.25m."""
    sim = generate_wind_corrupted_stream(
        width=160,
        height=160,
        num_frames=96,
        fps=20.0,
        meters_per_pixel=0.08,
        true_u_ms=0.6,
        wind_wave_amp=65.0,
        wind_dir=-1,
        depth_m=0.55,
        seed=12,
        wavelength_range_m=(1.4, 4.2),
    )
    res = estimate_depth_wave_dispersion(
        sim["frames"],
        u_ms=0.6,
        v_ms=0.0,
        fps=20.0,
        meters_per_pixel=0.08,
        max_frames=128,
    )
    assert res["reliable"] is True, f"Expected reliable=True, got {res}"
    assert abs(float(res["est_depth_m"]) - 0.55) <= 0.25, f"Depth recovery off: {res}"


def test_wave_depth_negative_observability_gate_short_clip():
    """Short clip (T=16 frames = 0.8s < 2.0s gate) MUST return reliable=False with explicit reason."""
    sim = generate_wind_corrupted_stream(
        width=128,
        height=128,
        num_frames=16,
        fps=20.0,
        meters_per_pixel=0.08,
        true_u_ms=0.6,
        wind_wave_amp=65.0,
        depth_m=0.55,
        seed=12,
        wavelength_range_m=(1.4, 4.2),
    )
    res = estimate_depth_wave_dispersion(
        sim["frames"],
        u_ms=0.6,
        v_ms=0.0,
        fps=20.0,
        meters_per_pixel=0.08,
    )
    assert res["reliable"] is False
    assert res["reason"] == "insufficient_duration"
