"""Unit tests for oblique perspective calibration, orthorectification, and Bodart GT rasterization."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bodart_gt import rasterize_bodart_gt_flow
from hydrocast.perspective import (
    compute_4pt_homography,
    compute_tilt_homography,
    load_bodart_grp_homography,
    orthorectify_frames,
    project_flow_to_metric,
)


def test_4pt_homography_recovers_oblique_uniform_velocity():
    """Uniform 1.5 m/s world flow projected through an oblique trapezoid must recover 1.5 m/s everywhere."""
    w, h = 320, 240
    # Oblique trapezoid: narrow top (far bank), wide bottom (near bank)
    pts4 = [(90.0, 40.0), (230.0, 40.0), (300.0, 220.0), (20.0, 220.0)]
    H_i2w, H_w2i = compute_4pt_homography(pts4, real_width_m=10.0, real_length_m=12.0)

    fps = 30.0
    vx_true, vy_true = 1.5, 0.2

    # Synthesize exact pixel displacements for every pixel inside the water trapezoid
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    p0 = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3)
    w0 = (H_i2w @ p0.T).T
    Xw = (w0[:, 0] / w0[:, 2]).reshape(h, w)
    Yw = (w0[:, 1] / w0[:, 2]).reshape(h, w)

    w1 = np.stack([Xw + vx_true / fps, Yw + vy_true / fps, np.ones_like(Xw)], axis=-1).reshape(-1, 3)
    p1 = (H_w2i @ w1.T).T
    u_px = (p1[:, 0] / p1[:, 2]).reshape(h, w) - xx
    v_px = (p1[:, 1] / p1[:, 2]).reshape(h, w) - yy

    # Confirm near bank has much larger pixel displacement than far bank (perspective distortion ~1.7x)
    assert abs(float(u_px[200, 160])) > 1.5 * abs(float(u_px[60, 160]))

    vx_rec, vy_rec = project_flow_to_metric(u_px.astype(np.float32), v_px.astype(np.float32), H_i2w, fps=fps)
    # Check both far bank (y=60) and near bank (y=200) recover exact 1.5 m/s & 0.2 m/s
    for y_chk in (60, 130, 200):
        assert abs(float(vx_rec[y_chk, 160]) - vx_true) < 1e-3
        assert abs(float(vy_rec[y_chk, 160]) - vy_true) < 1e-3


def test_tilt_homography_and_orthorectification():
    H_i2w, _ = compute_tilt_homography(img_w=480, img_h=270, camera_height_m=5.0, tilt_deg=30.0, vfov_deg=45.0)
    # Center pixel (240, 135) must hit water at Y = H / tan(30 deg) = 8.660 m, X = 0 m
    w_c = H_i2w @ np.array([240.0, 135.0, 1.0])
    xc, yc = w_c[0] / w_c[2], w_c[1] / w_c[2]
    assert abs(xc) < 1e-6
    assert abs(yc - 5.0 / np.tan(np.deg2rad(30.0))) < 1e-4

    dummy_frames = [np.zeros((270, 480, 3), dtype=np.uint8) for _ in range(2)]
    ortho = orthorectify_frames(dummy_frames, H_i2w, out_width=320, max_out_height=320)
    assert len(ortho["frames"]) == 2
    assert ortho["meters_per_pixel"] > 0.0
    assert ortho["frames"][0].shape[1] <= 320


def test_bodart_grp_homography_and_gt_rasterizer():
    grp_p = ROOT / "data" / "bodart_6956608" / "02_dataset" / "01_bridge00" / "GRP_bridge.dat"
    ref_p = ROOT / "data" / "bodart_6956608" / "02_dataset" / "00_reference_velocities" / "ref_vel0000.dat"
    if not (grp_p.exists() and ref_p.exists()):
        return
    H_i2w, H_w2i, bounds = load_bodart_grp_homography(grp_p, res_w=480, res_h=270)
    assert H_i2w.shape == (3, 3) and H_w2i.shape == (3, 3)
    assert bounds[1] > bounds[0] and bounds[3] > bounds[2]

    u_gt, v_gt, valid = rasterize_bodart_gt_flow(480, 270, 30.0, grp_p, ref_p)
    assert u_gt.shape == (270, 480) and v_gt.shape == (270, 480)
    assert int(valid.sum()) > 10000
    assert np.all(np.isfinite(u_gt)) and np.all(np.isfinite(v_gt))


def test_4pt_homography_rejects_degenerate_and_api_perspective_modes():
    import pytest
    sys.path.insert(0, str(ROOT))
    from api.server import apply_perspective_config

    with pytest.raises(ValueError):
        compute_4pt_homography([(0, 0), (10, 0), (20, 0), (30, 0)], 5.0, 5.0)
    with pytest.raises(ValueError):
        compute_4pt_homography([(0, 0), (10, 0), (10, 10), (0, 10)], -2.0, 5.0)

    frames = [np.full((240, 320, 3), 120, dtype=np.uint8) for _ in range(2)]
    f_u, mpp_u, applied_u = apply_perspective_config(frames, 0.015, {"mode": "uniform"})
    assert not applied_u and mpp_u == 0.015 and len(f_u) == 2

    f_t, mpp_t, applied_t = apply_perspective_config(
        frames, 0.015, {"mode": "tilt", "camera_height_m": 4.0, "tilt_deg": 30.0, "vfov_deg": 45.0}
    )
    assert applied_t and mpp_t > 0.0 and len(f_t) == 2

    f_4, mpp_4, applied_4 = apply_perspective_config(
        frames,
        0.015,
        {
            "mode": "4pt",
            "img_pts_4": [[80, 40], [240, 40], [300, 220], [20, 220]],
            "real_width_m": 8.0,
            "real_length_m": 10.0,
        },
    )
    assert applied_4 and mpp_4 > 0.0 and len(f_4) == 2


def test_orthorectify_negative_sign_and_vorticity_orientation_guard():
    """Passing -H_img2world must not fail, and det(J) < 0 must flip Y to preserve vorticity orientation."""
    H_i2w, _ = compute_tilt_homography(img_w=320, img_h=240, camera_height_m=4.0, tilt_deg=35.0, vfov_deg=45.0)
    frames = [np.full((240, 320, 3), 100, dtype=np.uint8) for _ in range(2)]

    # Negative homogeneous scale (-H_i2w) must produce identical orthorectification
    ortho_pos = orthorectify_frames(frames, H_i2w, out_width=240, max_out_height=240)
    ortho_neg = orthorectify_frames(frames, -H_i2w, out_width=240, max_out_height=240)
    assert abs(ortho_pos["meters_per_pixel"] - ortho_neg["meters_per_pixel"]) < 1e-6
    assert ortho_pos["y_flipped"] is True  # tilt homography has Y increasing away from camera (det(J) < 0)
    assert ortho_neg["y_flipped"] is True
    # Composite H_img2ortho must have positive Jacobian determinant (vorticity sign preserved!)
    H_comp = ortho_pos["H_img2ortho"]
    p = np.array([160.0, 170.0, 1.0])
    q = H_comp @ p
    w = q[2]
    X, Y = q[0] / w, q[1] / w
    J = np.array([
        [(H_comp[0, 0] - X * H_comp[2, 0]) / w, (H_comp[0, 1] - X * H_comp[2, 1]) / w],
        [(H_comp[1, 0] - Y * H_comp[2, 0]) / w, (H_comp[1, 1] - Y * H_comp[2, 1]) / w],
    ])
    assert float(np.linalg.det(J)) > 0.0
