"""Non-tautological tests for Bodart exact-K analytical homography and Hartley 3D DLT fallback."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bodart_gt import (
    build_bodart_exact_homography,
    parse_bodart_grp,
    parse_bodart_ref_blender,
    solve_3d_dlt_water_homography,
)


def _synthetic_blender_K() -> np.ndarray:
    """Realistic 4x4 Blender projection matrix (matches Bodart bridge camera geometry)."""
    return np.array(
        [
            [-4.37114e-08, 1.0, 0.0, -0.0557242],
            [-0.439109, -1.91941e-08, 1.72269, 9.91937],
            [-0.969209, -4.23655e-08, -0.247048, 31.8177],
            [-0.969016, -4.2357e-08, -0.246999, 32.0113],
        ],
        dtype=np.float64,
    )


def test_exact_k_homography_algebraic_inverse_and_projection():
    K = _synthetic_blender_K()
    res_w, res_h, z_w = 480, 270, 0.30
    H_i2w, H_w2i = build_bodart_exact_homography(K, res_w, res_h, z_water_m=z_w)

    inv_err = float(np.max(np.abs(H_i2w @ H_w2i - np.eye(3))))
    assert inv_err < 1e-11

    # Verify exact agreement with 4x4 Blender NDC formula on arbitrary water-plane points (X, Y, z_w)
    pts_xy = np.array([[20.0, -2.5], [24.0, 1.5], [27.0, 0.0], [18.5, 3.0]], dtype=np.float64)
    for X, Y in pts_xy:
        clip = K @ np.array([X, Y, z_w, 1.0])
        c, l = clip[0] / clip[3], clip[1] / clip[3]
        ix_ref = 0.5 * res_w * (1.0 + c)
        iy_ref = 0.5 * res_h * (1.0 - l)

        p = H_w2i @ np.array([X, Y, 1.0])
        ix, iy = p[0] / p[2], p[1] / p[2]
        assert abs(ix - ix_ref) < 1e-9
        assert abs(iy - iy_ref) < 1e-9

        w_back = H_i2w @ np.array([ix, iy, 1.0])
        assert abs(w_back[0] / w_back[2] - X) < 1e-9
        assert abs(w_back[1] / w_back[2] - Y) < 1e-9


def test_3d_dlt_recovers_water_plane_from_noncoplanar_bank_gcps():
    """Hartley 3D DLT + LM on elevated bank GCPs (Z in 0.4..1.2 m) must accurately recover Z=0.30 m water plane."""
    K = _synthetic_blender_K()
    res_w, res_h, z_w = 480, 270, 0.30
    H_i2w_true, H_w2i_true = build_bodart_exact_homography(K, res_w, res_h, z_water_m=z_w)

    rng = np.random.default_rng(7)
    # 16 non-coplanar bank control points with varying elevations Z
    xs = rng.uniform(18.0, 28.0, 16)
    ys = np.concatenate([rng.uniform(-4.5, -3.0, 8), rng.uniform(3.0, 4.5, 8)])
    zs = rng.uniform(0.4, 1.2, 16)
    world_xyz = np.column_stack([xs, ys, zs])

    img_ij = []
    for X, Y, Z in world_xyz:
        clip = K @ np.array([X, Y, Z, 1.0])
        c, l = clip[0] / clip[3], clip[1] / clip[3]
        img_ij.append([0.5 * res_w * (1.0 + c), 0.5 * res_h * (1.0 - l)])
    img_ij = np.asarray(img_ij, dtype=np.float64)

    H_i2w_dlt, H_w2i_dlt = solve_3d_dlt_water_homography(world_xyz, img_ij, z_water_m=z_w)
    assert float(np.max(np.abs(H_i2w_dlt @ H_w2i_dlt - np.eye(3)))) < 1e-11

    # Compare reprojection on unseen water-plane points
    test_xy = np.array([[22.0, 0.0, 1.0], [25.0, -1.5, 1.0], [20.0, 2.0, 1.0]])
    p_true = (H_w2i_true @ test_xy.T).T
    p_dlt = (H_w2i_dlt @ test_xy.T).T
    uv_true = p_true[:, :2] / p_true[:, 2:3]
    uv_dlt = p_dlt[:, :2] / p_dlt[:, 2:3]
    assert float(np.max(np.abs(uv_true - uv_dlt))) < 0.05


def test_real_bodart_ref_blender_if_present():
    rb = ROOT / "data" / "bodart_6956608" / "02_dataset" / "07_oblique00" / "ref_blender_oblique00.dat"
    grp = ROOT / "data" / "bodart_6956608" / "02_dataset" / "07_oblique00" / "GRP_oblique00.dat"
    if not (rb.exists() and grp.exists()):
        return
    parsed_rb = parse_bodart_ref_blender(rb)
    parsed_grp = parse_bodart_grp(grp)
    assert parsed_rb["K"].shape == (4, 4)
    assert parsed_grp["world_xyz"].shape[1] == 3
    Hi, Hw = build_bodart_exact_homography(parsed_rb["K"], 480, 270, z_water_m=0.30)
    assert float(np.max(np.abs(Hi @ Hw - np.eye(3)))) < 1e-11
