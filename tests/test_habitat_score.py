"""Unit tests for Hydraulic Habitat Suitability Index (HSI) and cast recommendations."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))

from hydrocast.fluid_physics import compute_physics_fields
from hydrocast.habitat_score import (
    HSI_BIOLOGICAL_VALIDATION_STATUS,
    SPECIES_PROFILES,
    compute_habitat_suitability,
    compute_padoan2025_brown_trout_si,
    compute_phabsim_depth_si,
    compute_phabsim_velocity_si,
    extract_cast_recommendations,
)
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def test_hsi_masks_obstacles_and_finds_spots():
    bench = generate_synthetic_river_boulder(width=240, height=160, num_frames=6, seed=10)
    obs = bench["obstacle_mask"]
    phys = compute_physics_fields(bench["gt_u_ms"], bench["gt_v_ms"], meters_per_pixel=0.01)
    hsi = compute_habitat_suitability(
        phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs, species="stream_trout"
    )
    assert np.all(hsi[obs] == 0.0)
    assert float(np.max(hsi)) > 50.0

    spots = extract_cast_recommendations(hsi, phys["u_ms"], phys["v_ms"], obs, top_k=3)
    assert len(spots) >= 1
    assert all(not obs[int(s["target_y"]), int(s["target_x"])] for s in spots)


def test_phabsim_curves_and_validation_status():
    assert HSI_BIOLOGICAL_VALIDATION_STATUS["status"] == "literature_calibrated_proxy_unverified_field_cpue"
    trout = SPECIES_PROFILES["stream_trout"]
    rainbow = SPECIES_PROFILES["rainbow_trout"]
    carp = SPECIES_PROFILES["river_carp"]
    # Raleigh (1986) Brown Trout peaks at 0.5 ft/s = 0.1524 m/s (SI=1.0) and reaches 0.0 at 6 ft/s = 1.8288 m/s
    si_trout = compute_phabsim_velocity_si(np.array([0.1524, 2.0], dtype=np.float32), trout)
    assert abs(float(si_trout[0]) - 1.0) < 1e-4 and float(si_trout[1]) == 0.0
    # WDFW (2022) Rainbow Trout peaks at 1.0 ft/s = 0.3048 m/s (SI=1.0)
    si_rb = compute_phabsim_velocity_si(np.array([0.3048, 2.0], dtype=np.float32), rainbow)
    assert abs(float(si_rb[0]) - 1.0) < 1e-4 and float(si_rb[1]) == 0.0
    # Yu et al. (2023) Common Carp plateau at 0.2-0.6 m/s (SI=1.0), 0.0 at <=0.1 and >=1.1
    si_carp = compute_phabsim_velocity_si(np.array([0.05, 0.40, 1.20], dtype=np.float32), carp)
    assert float(si_carp[0]) == 0.0 and float(si_carp[1]) == 1.0 and float(si_carp[2]) == 0.0

    # Every profile's ideal_speed_ms must hit peak SI = 1.0
    for prof in SPECIES_PROFILES.values():
        si_peak = float(compute_phabsim_velocity_si(np.array([prof.ideal_speed_ms], dtype=np.float32), prof)[0])
        assert abs(si_peak - 1.0) < 1e-4

    # Padoan et al. (2025) continuous Brown Trout equation peaks near U = 24.45 cm/s (0.2445 m/s) at SI = 1.0
    si_padoan = compute_padoan2025_brown_trout_si(np.array([0.0, 0.2445, 2.0], dtype=np.float32))
    assert 0.5 < float(si_padoan[0]) < 0.8
    assert abs(float(si_padoan[1]) - 1.0) < 1e-3
    assert 0.1 <= float(si_padoan[2]) < 0.2


def test_phabsim_depth_and_multi_scale_boulders():
    trout = SPECIES_PROFILES["stream_trout"]
    d_si = compute_phabsim_depth_si(np.array([0.05, 0.85], dtype=np.float32), trout)
    assert float(d_si[0]) < 0.15 and abs(float(d_si[1]) - 1.0) < 1e-4

    bench = generate_synthetic_river_boulder(
        width=240, height=160, num_frames=4, seed=77, scenario="multi_scale_boulders"
    )
    obs = bench["obstacle_mask"]
    depth = bench["gt_depth_m"]
    assert depth.shape == obs.shape
    assert np.all(depth[obs] == 0.0)
    assert float(np.max(depth[~obs])) > 0.8

    phys = compute_physics_fields(bench["gt_u_ms"], bench["gt_v_ms"], meters_per_pixel=0.01)
    hsi = compute_habitat_suitability(
        phys["speed_ms"],
        phys["vorticity_s1"],
        phys["shear_s1"],
        obs,
        species="stream_trout",
        depth_map_m=depth,
        depth_weight=0.22,
    )
    spots = extract_cast_recommendations(
        hsi, phys["u_ms"], phys["v_ms"], obs, top_k=3, depth_map_m=depth
    )
    assert len(spots) >= 2
    assert all("est_depth_m" in s for s in spots)


def test_hsi_multiplicative_zero_gating_and_cross_reach_absolute_scale():
    """Zero velocity SI or zero depth SI must strictly zero out HSI, and poor reaches must not self-inflate to 100."""
    from hydrocast.habitat_score import trace_upstream_cast_path

    h, w = 80, 80
    obs = np.zeros((h, w), dtype=bool)
    vort = np.zeros((h, w), dtype=np.float32)
    shear = np.zeros((h, w), dtype=np.float32)

    # 1. Limiting-factor zero gating: optimal velocity (0.18 m/s) + dry depth (0.0 m) => strictly 0.0
    spd_opt = np.full((h, w), 0.18, dtype=np.float32)
    dep_zero = np.zeros((h, w), dtype=np.float32)
    hsi_dry = compute_habitat_suitability(
        spd_opt, vort, shear, obs, species="stream_trout", depth_map_m=dep_zero, depth_weight=0.25
    )
    assert float(np.max(hsi_dry)) == 0.0

    # 2. Cross-reach absolute scale: unfishable 3.0 m/s torrent must score 0.0 (not self-inflated to 100!)
    spd_torrent = np.full((h, w), 3.0, dtype=np.float32)
    dep_good = np.full((h, w), 0.9, dtype=np.float32)
    hsi_torrent = compute_habitat_suitability(
        spd_torrent, vort, shear, obs, species="stream_trout", depth_map_m=dep_good, depth_weight=0.25
    )
    assert float(np.max(hsi_torrent)) == 0.0

    # 3. Canonical RK2 upstream trace stops before entering obstacle
    u = np.full((h, w), 1.0, dtype=np.float32)
    v = np.zeros((h, w), dtype=np.float32)
    obs_wall = np.zeros((h, w), dtype=bool)
    obs_wall[:, :30] = True
    path = trace_upstream_cast_path(50.0, 40.0, u, v, obstacle_mask=obs_wall, drift_time_s=1.5, meters_per_pixel=0.05)
    assert len(path) >= 2
    assert path[-1][0] >= 30.0  # stopped before hitting obstacle wall at x < 30

