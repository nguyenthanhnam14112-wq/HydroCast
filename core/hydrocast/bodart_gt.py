"""True Ground-Truth evaluator for Bodart et al. (Zenodo 6956608) using .dat grids and GRP homography."""

from __future__ import annotations

import pathlib
from typing import Callable

import cv2
import numpy as np


def parse_bodart_ref_vel(dat_path: str | pathlib.Path) -> dict[str, np.ndarray]:
    """Parse Bodart ref_time-averaged_vel.dat (X, Y, vx, vy in meters & m/s)."""
    xs, ys, vxs, vys = [], [], [], []
    for line in pathlib.Path(dat_path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        try:
            x, y, vx, vy = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            continue
        xs.append(x)
        ys.append(y)
        vxs.append(vx)
        vys.append(vy)
    return {
        "X": np.asarray(xs, dtype=np.float64),
        "Y": np.asarray(ys, dtype=np.float64),
        "vx": np.asarray(vxs, dtype=np.float64),
        "vy": np.asarray(vys, dtype=np.float64),
    }


def parse_bodart_grp(grp_path: str | pathlib.Path) -> dict[str, object]:
    """Parse GRP_*.dat (header: GRP V2.0 W H, then X Y Z i j)."""
    lines = pathlib.Path(grp_path).read_text(encoding="utf-8", errors="replace").splitlines()
    orig_w, orig_h = 1920, 1080
    world_xy, img_ij = [], []
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0].upper() == "GRP" and len(parts) >= 4:
            orig_w, orig_h = int(parts[2]), int(parts[3])
            continue
        if len(parts) == 5:
            try:
                x, y, _z, i_col, j_row = map(float, parts)
            except ValueError:
                continue
            world_xy.append([x, y])
            img_ij.append([i_col, j_row])
    return {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "world_xy": np.asarray(world_xy, dtype=np.float64),
        "img_ij": np.asarray(img_ij, dtype=np.float64),
    }


def evaluate_on_bodart_scenario(
    video_path: str | pathlib.Path,
    grp_path: str | pathlib.Path,
    ref_vel_path: str | pathlib.Path,
    flow_fn: Callable[[list[np.ndarray], float], tuple[np.ndarray, np.ndarray]],
    target_width: int = 480,
    max_frames: int = 24,
) -> dict[str, float]:
    """Evaluate a pixel/frame flow predictor directly against Bodart's metric (m/s) .dat ground truth.

    ``flow_fn(frames, fps)`` must return mean displacement ``(u_px_per_frame, v_px_per_frame)``
    at the resized frame resolution.
    """
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    frames = []
    orig_w_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    orig_h_vid = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        if w != target_width:
            fr = cv2.resize(fr, (target_width, int(round(h * target_width / float(w)))))
        frames.append(fr)
    cap.release()
    if len(frames) < 4:
        raise ValueError(f"Video too short: {video_path}")

    res_h, res_w = frames[0].shape[:2]
    grp = parse_bodart_grp(grp_path)
    sx = res_w / float(grp["orig_w"] or orig_w_vid)
    sy = res_h / float(grp["orig_h"] or orig_h_vid)

    img_pts = grp["img_ij"].copy()
    img_pts[:, 0] *= sx
    img_pts[:, 1] *= sy
    world_pts = grp["world_xy"]

    H_img2world, _ = cv2.findHomography(img_pts, world_pts, cv2.RANSAC, 0.5)
    H_world2img, _ = cv2.findHomography(world_pts, img_pts, cv2.RANSAC, 3.0)
    if H_img2world is None or H_world2img is None:
        raise RuntimeError(f"Homography failed for {grp_path}")

    u_px, v_px = flow_fn(frames, fps)

    ref = parse_bodart_ref_vel(ref_vel_path)
    X_gt, Y_gt, vx_gt, vy_gt = ref["X"], ref["Y"], ref["vx"], ref["vy"]

    # Project world (X, Y) reference grid points into resized image coordinates (ix, iy)
    w_hom = np.column_stack([X_gt, Y_gt, np.ones_like(X_gt)])
    proj = (H_world2img @ w_hom.T).T
    ix = proj[:, 0] / proj[:, 2]
    iy = proj[:, 1] / proj[:, 2]

    # Keep points well inside image bounds and moving water (|v_gt| > 0.15 m/s)
    gt_spd = np.hypot(vx_gt, vy_gt)
    in_bounds = (ix >= 4.0) & (ix < res_w - 5.0) & (iy >= 4.0) & (iy < res_h - 5.0) & (gt_spd > 0.15)
    if int(np.sum(in_bounds)) < 20:
        raise RuntimeError(f"Too few in-bounds reference points ({int(np.sum(in_bounds))})")

    ix_v = ix[in_bounds]
    iy_v = iy[in_bounds]
    vx_g = vx_gt[in_bounds]
    vy_g = vy_gt[in_bounds]
    spd_g = gt_spd[in_bounds]

    # Bilinearly sample predicted pixel displacement (u_px, v_px) at (ix_v, iy_v)
    du = cv2.remap(u_px.astype(np.float32), ix_v.astype(np.float32), iy_v.astype(np.float32), cv2.INTER_LINEAR).ravel()
    dv = cv2.remap(v_px.astype(np.float32), ix_v.astype(np.float32), iy_v.astype(np.float32), cv2.INTER_LINEAR).ravel()

    # Map endpoints (ix, iy) and (ix + du, iy + dv) to world meters and divide by dt = 1/fps
    p0_h = np.column_stack([ix_v, iy_v, np.ones_like(ix_v)])
    p1_h = np.column_stack([ix_v + du, iy_v + dv, np.ones_like(ix_v)])
    w0 = (H_img2world @ p0_h.T).T
    w1 = (H_img2world @ p1_h.T).T
    x0, y0 = w0[:, 0] / w0[:, 2], w0[:, 1] / w0[:, 2]
    x1, y1 = w1[:, 0] / w1[:, 2], w1[:, 1] / w1[:, 2]

    vx_p = (x1 - x0) * fps
    vy_p = (y1 - y0) * fps
    spd_p = np.hypot(vx_p, vy_p)

    epe = np.hypot(vx_p - vx_g, vy_p - vy_g)
    spd_err = np.abs(spd_p - spd_g)
    bias = spd_p - spd_g
    mape = 100.0 * np.mean(spd_err / np.maximum(spd_g, 0.15))

    return {
        "n_points": int(np.sum(in_bounds)),
        "epe_mae_ms": round(float(np.mean(epe)), 4),
        "epe_rmse_ms": round(float(np.sqrt(np.mean(epe ** 2))), 4),
        "speed_mae_ms": round(float(np.mean(spd_err)), 4),
        "signed_bias_ms": round(float(np.mean(bias)), 4),
        "mape_pct": round(float(mape), 2),
    }


def rasterize_bodart_gt_flow(
    res_w: int,
    res_h: int,
    fps: float,
    grp_path: str | pathlib.Path,
    ref_vel_path: str | pathlib.Path,
    min_speed_ms: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project Bodart regular-grid .dat velocities into dense pixel/frame flow (u_px, v_px, valid_mask).

    Uses exact inverse homography (image -> world -> .dat grid remap -> forward world step -> image)
    so every pixel inside the reference grid receives sub-pixel accurate ground-truth displacement.
    """
    grp = parse_bodart_grp(grp_path)
    sx = res_w / float(grp["orig_w"])
    sy = res_h / float(grp["orig_h"])

    img_pts = grp["img_ij"].copy()
    img_pts[:, 0] *= sx
    img_pts[:, 1] *= sy
    world_pts = grp["world_xy"]

    H_img2world, _ = cv2.findHomography(img_pts, world_pts, 0)
    if H_img2world is None:
        raise RuntimeError(f"Homography failed for {grp_path}")
    # Ensure consistent positive homogeneous scale across the GRP image points
    grp_hom = np.column_stack([img_pts, np.ones(len(img_pts), dtype=np.float64)])
    grp_w = (H_img2world @ grp_hom.T).T
    if float(np.median(grp_w[:, 2])) < 0.0:
        H_img2world = -H_img2world
    H_world2img = np.linalg.inv(H_img2world)

    ref = parse_bodart_ref_vel(ref_vel_path)
    X_arr, Y_arr = ref["X"], ref["Y"]
    ux = np.unique(np.round(X_arr, 4))
    uy = np.unique(np.round(Y_arr, 4))
    nx, ny = len(ux), len(uy)
    x_min, y_min = float(ux[0]), float(uy[0])
    dx = float(ux[1] - ux[0]) if nx > 1 else 0.1
    dy = float(uy[1] - uy[0]) if ny > 1 else 0.1

    vx_grid = np.zeros((ny, nx), dtype=np.float32)
    vy_grid = np.zeros((ny, nx), dtype=np.float32)
    xi = np.clip(np.round((X_arr - x_min) / dx).astype(np.int32), 0, nx - 1)
    yi = np.clip(np.round((Y_arr - y_min) / dy).astype(np.int32), 0, ny - 1)
    vx_grid[yi, xi] = ref["vx"].astype(np.float32)
    vy_grid[yi, xi] = ref["vy"].astype(np.float32)

    yy, xx = np.mgrid[0:res_h, 0:res_w].astype(np.float64)
    p_hom = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3)
    w_hom = (H_img2world @ p_hom.T).T
    denom = np.where(np.abs(w_hom[:, 2]) > 1e-9, w_hom[:, 2], 1e-9)
    Xw = (w_hom[:, 0] / denom).reshape(res_h, res_w)
    Yw = (w_hom[:, 1] / denom).reshape(res_h, res_w)

    gx = ((Xw - x_min) / dx).astype(np.float32)
    gy = ((Yw - y_min) / dy).astype(np.float32)
    in_grid = (gx >= 0.0) & (gx <= float(nx - 1)) & (gy >= 0.0) & (gy <= float(ny - 1)) & (w_hom[:, 2].reshape(res_h, res_w) > 0)

    vx_px = cv2.remap(vx_grid, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    vy_px = cv2.remap(vy_grid, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    dt = 1.0 / max(float(fps), 1e-3)
    Xw1 = Xw + vx_px.astype(np.float64) * dt
    Yw1 = Yw + vy_px.astype(np.float64) * dt
    w1_hom = np.stack([Xw1, Yw1, np.ones_like(Xw1)], axis=-1).reshape(-1, 3)
    p1_hom = (H_world2img @ w1_hom.T).T
    p1_den = np.where(np.abs(p1_hom[:, 2]) > 1e-9, p1_hom[:, 2], 1e-9)
    px1 = (p1_hom[:, 0] / p1_den).reshape(res_h, res_w)
    py1 = (p1_hom[:, 1] / p1_den).reshape(res_h, res_w)

    u_gt = (px1 - xx).astype(np.float32)
    v_gt = (py1 - yy).astype(np.float32)
    spd = np.hypot(vx_px, vy_px)
    valid = in_grid & (spd >= min_speed_ms) & np.isfinite(u_gt) & np.isfinite(v_gt) & (np.hypot(u_gt, v_gt) < 40.0)

    u_gt = np.where(valid, u_gt, 0.0).astype(np.float32)
    v_gt = np.where(valid, v_gt, 0.0).astype(np.float32)
    return u_gt, v_gt, valid

