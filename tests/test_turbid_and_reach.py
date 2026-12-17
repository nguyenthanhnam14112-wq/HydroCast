"""Unit tests for turbid depth inversion, multi-scale obstacle fallback, and long-reach stitching."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))

from hydrocast.fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from hydrocast.habitat_score import compute_habitat_suitability, extract_cast_recommendations
from hydrocast.preprocess import detect_obstacles_multiscale_hybrid
from hydrocast.reach_stitcher import (
    generate_synthetic_long_reach,
    rank_global_reach_spots,
    stitch_reach_overlays,
)
from hydrocast.stillwater_bathymetry import estimate_turbid_depth_map
from hydrocast.synthetic_bench import generate_synthetic_river_boulder
from hydrocast.wave_dispersion import estimate_current_3dfft, estimate_depth_wave_dispersion, generate_wind_corrupted_stream


def test_wave_dispersion_depth_inversion():
    sim = generate_wind_corrupted_stream(
        width=120, height=120, num_frames=20, fps=20.0, meters_per_pixel=0.04, true_u_ms=0.8, depth_m=1.15
    )
    res = estimate_depth_wave_dispersion(
        sim["frames"], u_ms=0.8, v_ms=0.0, fps=20.0, meters_per_pixel=0.04
    )
    assert 0.15 <= float(res["est_depth_m"]) <= 2.80
    assert 0.0 <= float(res["depth_confidence"]) <= 1.0


def test_turbid_depth_map_clear_and_turbid_modes():
    h, w = 120, 160
    muddy = np.full((h, w, 3), (45, 78, 102), dtype=np.uint8)  # Muddy brown BGR
    obs = np.zeros((h, w), dtype=bool)
    obs[45:75, 50:80] = True
    speed = np.full((h, w), 0.9, dtype=np.float32)
    speed[45:75, 80:115] = 0.25
    eddy = np.zeros((h, w), dtype=bool)
    eddy[45:75, 80:115] = True

    res_turbid = estimate_turbid_depth_map(
        muddy, speed, eddy, obstacle_mask=obs, mean_depth_m=1.0, wave_depth_m=1.2, wave_confidence=0.25, water_clarity="auto"
    )
    assert res_turbid["is_turbid_or_shadowed"] is True
    assert res_turbid["method_used"] == "wave_3dfft_plus_manning"
    dmap = res_turbid["depth_map_m"]
    assert np.all(dmap[obs] == 0.0)
    assert float(np.mean(dmap[eddy])) > 0.4

    res_clear = estimate_turbid_depth_map(
        muddy, speed, eddy, obstacle_mask=obs, mean_depth_m=1.0, water_clarity="clear"
    )
    assert res_clear["method_used"] == "stumpf_rgb_clear"


def test_multiscale_obstacle_fallback_catches_missed_ai_rock():
    h, w = 120, 160
    rng = np.random.default_rng(7)
    frames = []
    # Moving water background + 1 large static rock + 1 small static rock
    for t in range(8):
        fr = rng.integers(70, 160, (h, w, 3), dtype=np.uint8)
        fr[30:70, 30:70] = (65, 68, 72)   # large rock (1600 px)
        fr[85:93, 110:118] = (65, 68, 72) # small rock (64 px)
        frames.append(fr)

    speed = np.full((h, w), 0.9, dtype=np.float32)
    speed[30:70, 30:70] = 0.01
    speed[85:93, 110:118] = 0.02

    # Simulate AI segmentation missing both rocks completely
    empty_ai = np.zeros((h, w), dtype=bool)
    res = detect_obstacles_multiscale_hybrid(frames, speed_ms=speed, ai_obs_mask=empty_ai, std_thresh=6.0)
    assert res["large_rock_count"] >= 1
    assert res["small_rock_count"] >= 1
    assert res["missed_ai_warning"] is True
    assert res["obstacle_mask"][50, 50] and res["obstacle_mask"][89, 114]


def test_long_reach_stitcher_and_global_ranking():
    segs = generate_synthetic_long_reach(num_segments=3, width=200, height=120, num_frames=6)
    assert len(segs) == 3
    overlays = []
    results = []
    for seg in segs:
        phys = compute_physics_fields(seg["gt_u_ms"], seg["gt_v_ms"], meters_per_pixel=0.01)
        eddy, seam = detect_eddy_and_seam_masks(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], seg["obstacle_mask"])
        hsi = compute_habitat_suitability(
            phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], seg["obstacle_mask"], depth_map_m=seg["gt_depth_m"], depth_weight=0.22
        )
        spots = extract_cast_recommendations(hsi, phys["u_ms"], phys["v_ms"], seg["obstacle_mask"], top_k=2, depth_map_m=seg["gt_depth_m"])
        overlays.append(seg["frames"][0])
        results.append({"label": seg["label"], "spots": spots})

    pano = stitch_reach_overlays(overlays, [s["label"] for s in segs], try_auto_stitch=False)
    assert pano.shape[1] > overlays[0].shape[1]
    ranked = rank_global_reach_spots(results, top_k=4)
    assert len(ranked) >= 3
    assert ranked[0]["Global Rank"] == "#1"


def test_3dfft_static_returns_zero():
    fr = np.full((64, 64, 3), 120, dtype=np.uint8)
    res = estimate_current_3dfft([fr] * 10, fps=20.0, meters_per_pixel=0.04)
    assert res["u_ms"] == 0.0 and res["v_ms"] == 0.0 and res["quality_score"] == 0.0


def test_obstacle_overmasking_guard_on_low_contrast_river():
    h, w = 100, 140
    # Smooth low-contrast flowing water (temporal std ~ 1.5 across water, 0 on one corner rock)
    rng = np.random.default_rng(12)
    frames = []
    for _ in range(8):
        fr = np.full((h, w, 3), (85, 80, 60), dtype=np.uint8)
        ripple = rng.normal(0, 1.8, (h, w, 1)).astype(np.int16)
        fr = np.clip(fr.astype(np.int16) + ripple, 0, 255).astype(np.uint8)
        fr[10:35, 10:35] = (60, 62, 66)
        frames.append(fr)
    speed = np.full((h, w), 0.4, dtype=np.float32)
    speed[10:35, 10:35] = 0.0
    res = detect_obstacles_multiscale_hybrid(frames, speed_ms=speed, std_thresh=6.0)
    assert float(res["coverage_pct"]) < 55.0


def test_sandbox_custom_boulders():
    b_custom = generate_synthetic_river_boulder(
        width=640, height=400, num_frames=4, custom_boulders=[(200.0, 150.0, 30.0), (420.0, 240.0, 12.0)]
    )
    assert b_custom["obstacle_mask"].shape == (400, 640)
    assert b_custom["obstacle_mask"][150, 200] and b_custom["obstacle_mask"][240, 420]

    b_empty = generate_synthetic_river_boulder(width=320, height=200, num_frames=4, custom_boulders=[])
    assert int(np.sum(b_empty["obstacle_mask"])) == 0

    b_large = generate_synthetic_river_boulder(
        width=720, height=440, num_frames=4, meters_per_pixel=0.03, u_inf_ms=1.45, scenario="large_river"
    )
    assert b_large["obstacle_mask"].shape == (440, 720)
    assert float(np.mean(b_large["obstacle_mask"])) > 0.02
