"""True Ground-Truth evaluator for Bodart et al. (Zenodo 6956608) using exact K / 3D DLT."""

from __future__ import annotations

import pathlib
import re
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import least_squares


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
    world_xy, world_xyz, img_ij = [], [], []
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0].upper() == "GRP" and len(parts) >= 4:
            orig_w, orig_h = int(parts[2]), int(parts[3])
            continue
        if len(parts) == 5:
            try:
                x, y, z, i_col, j_row = map(float, parts)
            except ValueError:
                continue
            world_xy.append([x, y])
            world_xyz.append([x, y, z])
            img_ij.append([i_col, j_row])
    return {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "world_xy": np.asarray(world_xy, dtype=np.float64),
        "world_xyz": np.asarray(world_xyz, dtype=np.float64),
        "img_ij": np.asarray(img_ij, dtype=np.float64),
    }


def find_sibling_ref_blender(grp_path: str | pathlib.Path) -> pathlib.Path | None:
    """Auto-discover sibling ref_blender_*.dat next to a Bodart GRP_*.dat file."""
    parent = pathlib.Path(grp_path).parent
    if not parent.exists():
        return None
    matches = sorted(parent.glob("ref_blender*.dat"))
    return matches[0] if matches else None


def parse_bodart_ref_blender(dat_path: str | pathlib.Path) -> dict[str, object]:
    """Parse Bodart ref_blender_*.dat for exact 4x4 Blender projection matrix K, size, and fps."""
    text = pathlib.Path(dat_path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    orig_w, orig_h = 1920, 1080
    fps = 30.0
    for line in lines:
        low = line.lower()
        if "image size" in low and ":" in line:
            nums = re.findall(r"\d+", line.split(":", 1)[1])
            if len(nums) >= 2:
                orig_w, orig_h = int(nums[0]), int(nums[1])
        elif "framerate" in low and ":" in line:
            nums = re.findall(r"[\d.]+", line.split(":", 1)[1])
            if nums:
                fps = float(nums[0])

    k_rows: list[list[float]] = []
    in_k = False
    for line in lines:
        stripped = line.strip()
        if stripped == "K":
            in_k = True
            continue
        if in_k:
            if not stripped or set(stripped) <= {"-"}:
                if len(k_rows) >= 4:
                    break
                continue
            parts = stripped.split()
            if len(parts) == 4:
                try:
                    k_rows.append([float(v) for v in parts])
                except ValueError:
                    pass
            if len(k_rows) == 4:
                break

    if len(k_rows) != 4:
        raise ValueError(f"Could not parse 4x4 projection matrix K from {dat_path}")

    return {
        "K": np.asarray(k_rows, dtype=np.float64),
        "orig_w": orig_w,
        "orig_h": orig_h,
        "fps": fps,
    }


def build_bodart_exact_homography(
    K: np.ndarray,
    res_w: int,
    res_h: int,
    z_water_m: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact analytical water-plane homographies (H_img2world, H_world2img) from Blender 4x4 K.

    Blender projection convention in Bodart (2022):
      (x, y, z, w) = K @ (X, Y, Z, 1)
      (c, l) = (x / w, y / w)
      (col_px, row_px) = (0.5 * res_w * (1 + c), 0.5 * res_h * (1 - l))
    Collapsing onto the water plane Z = z_water_m yields an exact 3x3 H_world2img and
    exact algebraic inverse H_img2world = inv(H_world2img).
    """
    K = np.asarray(K, dtype=np.float64).reshape(4, 4)
    z_w = float(z_water_m)

    def _collapse(row_idx: int) -> np.ndarray:
        r = K[row_idx]
        return np.array([r[0], r[1], r[2] * z_w + r[3]], dtype=np.float64)

    k0 = _collapse(0)
    k1 = _collapse(1)
    k3 = _collapse(3)

    row0 = (0.5 * float(res_w)) * (k0 + k3)
    row1 = (0.5 * float(res_h)) * (k3 - k1)
    row2 = k3
    H_world2img = np.vstack([row0, row1, row2]).astype(np.float64)

    det = float(np.linalg.det(H_world2img))
    if abs(det) < 1e-14:
        raise ValueError("Singular water-plane homography from K.")

    H_img2world = np.linalg.inv(H_world2img)
    return H_img2world, H_world2img


def _hartley_normalize_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(pts, axis=0)
    centered = pts - mean
    rms = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    scale = np.sqrt(2.0) / max(rms, 1e-9)
    T = np.array(
        [[scale, 0.0, -scale * mean[0]], [0.0, scale, -scale * mean[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    pts_h = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    return (T @ pts_h.T).T[:, :2], T


def _hartley_normalize_3d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(pts, axis=0)
    centered = pts - mean
    rms = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    scale = np.sqrt(3.0) / max(rms, 1e-9)
    U = np.array(
        [
            [scale, 0.0, 0.0, -scale * mean[0]],
            [0.0, scale, 0.0, -scale * mean[1]],
            [0.0, 0.0, scale, -scale * mean[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    return (U @ pts_h.T).T[:, :3], U


def solve_3d_dlt_water_homography(
    world_xyz: np.ndarray,
    img_ij: np.ndarray,
    z_water_m: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 3D camera projection P via Hartley-normalized 3D DLT + LM refinement, collapsed to Z=z_water_m.

    Falls back to a single deterministic 2D DLT (method=0) + algebraic inverse if points are coplanar
    or fewer than 6 points are available. Never uses double RANSAC.
    """
    w_xyz = np.asarray(world_xyz, dtype=np.float64)
    img = np.asarray(img_ij, dtype=np.float64)

    def _fallback_2d() -> tuple[np.ndarray, np.ndarray]:
        H_i2w, _ = cv2.findHomography(img, w_xyz[:, :2], method=0)
        if H_i2w is None:
            raise RuntimeError("Deterministic 2D DLT homography failed.")
        img_h = np.column_stack([img, np.ones(len(img), dtype=np.float64)])
        w_chk = (H_i2w @ img_h.T).T
        if float(np.median(w_chk[:, 2])) < 0.0:
            H_i2w = -H_i2w
        return H_i2w.astype(np.float64), np.linalg.inv(H_i2w).astype(np.float64)

    if len(w_xyz) < 6 or w_xyz.shape[1] < 3 or float(np.std(w_xyz[:, 2])) < 1e-3:
        return _fallback_2d()

    w_norm, U = _hartley_normalize_3d(w_xyz)
    i_norm, T = _hartley_normalize_2d(img)

    n = len(w_xyz)
    A = np.zeros((2 * n, 12), dtype=np.float64)
    for k in range(n):
        X, Y, Z = w_norm[k]
        u, v = i_norm[k]
        A[2 * k] = [X, Y, Z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * X, -u * Y, -u * Z, -u]
        A[2 * k + 1] = [0.0, 0.0, 0.0, 0.0, X, Y, Z, 1.0, -v * X, -v * Y, -v * Z, -v]

    _, _, Vt = np.linalg.svd(A)
    P_norm = Vt[-1].reshape(3, 4)
    P_init = np.linalg.inv(T) @ P_norm @ U
    norm_scale = float(np.linalg.norm(P_init))
    if norm_scale < 1e-12:
        return _fallback_2d()
    P_init = P_init / norm_scale

    # Levenberg-Marquardt nonlinear refinement minimizing 2D pixel reprojection error
    w_hom = np.column_stack([w_xyz, np.ones(n, dtype=np.float64)])

    def _residuals(p_flat: np.ndarray) -> np.ndarray:
        P = p_flat.reshape(3, 4)
        proj = (P @ w_hom.T).T
        denom = np.where(np.abs(proj[:, 2]) > 1e-9, proj[:, 2], 1e-9)
        u_p = proj[:, 0] / denom
        v_p = proj[:, 1] / denom
        return np.concatenate([u_p - img[:, 0], v_p - img[:, 1]])

    try:
        res = least_squares(_residuals, P_init.ravel(), method="lm", max_nfev=200)
        P_opt = res.x.reshape(3, 4)
    except Exception:
        P_opt = P_init

    z_w = float(z_water_m)
    H_world2img = np.column_stack([P_opt[:, 0], P_opt[:, 1], P_opt[:, 2] * z_w + P_opt[:, 3]]).astype(np.float64)
    if abs(float(np.linalg.det(H_world2img))) < 1e-12:
        return _fallback_2d()

    # Enforce positive homogeneous depth for control points
    w2d_hom = np.column_stack([w_xyz[:, :2], np.ones(n, dtype=np.float64)])
    chk = (H_world2img @ w2d_hom.T).T
    if float(np.median(chk[:, 2])) < 0.0:
        H_world2img = -H_world2img

    H_img2world = np.linalg.inv(H_world2img)
    return H_img2world, H_world2img


def _resolve_bodart_homography(
    grp_path: str | pathlib.Path,
    res_w: int,
    res_h: int,
    ref_blender_path: str | pathlib.Path | None = None,
    z_water_m: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Resolve (H_img2world, H_world2img, mode) preferring exact K over 3D DLT fallback."""
    rb_path = pathlib.Path(ref_blender_path) if ref_blender_path is not None else find_sibling_ref_blender(grp_path)
    if rb_path is not None and rb_path.exists():
        rb = parse_bodart_ref_blender(rb_path)
        H_i2w, H_w2i = build_bodart_exact_homography(rb["K"], res_w, res_h, z_water_m=z_water_m)
        return H_i2w, H_w2i, "exact_K"

    grp = parse_bodart_grp(grp_path)
    sx = res_w / float(grp["orig_w"])
    sy = res_h / float(grp["orig_h"])
    img_pts = grp["img_ij"].copy()
    img_pts[:, 0] *= sx
    img_pts[:, 1] *= sy
    H_i2w, H_w2i = solve_3d_dlt_water_homography(grp["world_xyz"], img_pts, z_water_m=z_water_m)
    return H_i2w, H_w2i, "3d_dlt"


def _compute_in_grid_mask(
    res_w: int,
    res_h: int,
    H_img2world: np.ndarray,
    ref: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float, int, int]:
    X_arr, Y_arr = ref["X"], ref["Y"]
    ux = np.unique(np.round(X_arr, 4))
    uy = np.unique(np.round(Y_arr, 4))
    nx, ny = len(ux), len(uy)
    x_min, y_min = float(ux[0]), float(uy[0])
    dx = float(ux[1] - ux[0]) if nx > 1 else 0.1
    dy = float(uy[1] - uy[0]) if ny > 1 else 0.1

    yy, xx = np.mgrid[0:res_h, 0:res_w].astype(np.float64)
    p_hom = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3)
    w_hom = (H_img2world @ p_hom.T).T
    w_z = w_hom[:, 2].reshape(res_h, res_w)
    denom = np.where(np.abs(w_hom[:, 2]) > 1e-9, w_hom[:, 2], 1e-9)
    Xw = (w_hom[:, 0] / denom).reshape(res_h, res_w)
    Yw = (w_hom[:, 1] / denom).reshape(res_h, res_w)

    gx = ((Xw - x_min) / dx).astype(np.float32)
    gy = ((Yw - y_min) / dy).astype(np.float32)
    in_grid = (gx >= 0.0) & (gx <= float(nx - 1)) & (gy >= 0.0) & (gy <= float(ny - 1)) & (w_z > 0.0)
    return in_grid, Xw, Yw, gx, gy, x_min, y_min, dx, dy, nx, ny


def evaluate_on_bodart_scenario(
    video_path: str | pathlib.Path,
    grp_path: str | pathlib.Path,
    ref_vel_path: str | pathlib.Path,
    flow_fn: Callable[[list[np.ndarray], float], tuple[np.ndarray, np.ndarray]],
    target_width: int = 480,
    max_frames: int = 24,
    ref_blender_path: str | pathlib.Path | None = None,
    z_water_m: float = 0.30,
    return_pointwise: bool = False,
) -> dict[str, object]:
    """Evaluate a pixel/frame flow predictor directly against Bodart's metric (m/s) .dat ground truth.

    Auto-discovers sibling ``ref_blender_*.dat`` for exact analytical camera matrix ``K``
    (falling back to Hartley-normalized 3D DLT + LM refinement if absent). Also measures
    ``bank_mae_px`` on verified static bank pixels.
    """
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    frames = []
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
    H_img2world, H_world2img, homography_mode = _resolve_bodart_homography(
        grp_path, res_w, res_h, ref_blender_path=ref_blender_path, z_water_m=z_water_m
    )

    u_px, v_px = flow_fn(frames, fps)

    ref = parse_bodart_ref_vel(ref_vel_path)
    X_gt, Y_gt, vx_gt, vy_gt = ref["X"], ref["Y"], ref["vx"], ref["vy"]

    # Project world (X, Y) reference grid points into resized image coordinates (ix, iy)
    w_hom = np.column_stack([X_gt, Y_gt, np.ones_like(X_gt)])
    proj = (H_world2img @ w_hom.T).T
    ix = proj[:, 0] / proj[:, 2]
    iy = proj[:, 1] / proj[:, 2]

    gt_spd = np.hypot(vx_gt, vy_gt)
    in_bounds = (
        (proj[:, 2] > 0.0)
        & (ix >= 4.0)
        & (ix < res_w - 5.0)
        & (iy >= 4.0)
        & (iy < res_h - 5.0)
        & (gt_spd > 0.15)
    )
    if int(np.sum(in_bounds)) < 20:
        raise RuntimeError(f"Too few in-bounds reference points ({int(np.sum(in_bounds))})")

    ix_v = ix[in_bounds]
    iy_v = iy[in_bounds]
    vx_g = vx_gt[in_bounds]
    vy_g = vy_gt[in_bounds]
    spd_g = gt_spd[in_bounds]

    du = cv2.remap(u_px.astype(np.float32), ix_v.astype(np.float32), iy_v.astype(np.float32), cv2.INTER_LINEAR).ravel()
    dv = cv2.remap(v_px.astype(np.float32), ix_v.astype(np.float32), iy_v.astype(np.float32), cv2.INTER_LINEAR).ravel()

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
    pw_mape = 100.0 * spd_err / np.maximum(spd_g, 0.15)
    mape = float(np.mean(pw_mape))

    # Static bank leakage MAE (px/frame) on verified static bank pixels (~in_grid & temporal_std < 2.5, eroded 5x5)
    in_grid, *_ = _compute_in_grid_mask(res_w, res_h, H_img2world, ref)
    grays = [
        (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f).astype(np.float32)
        for f in frames[: min(24, len(frames))]
    ]
    t_std = np.std(np.stack(grays, axis=0), axis=0)
    raw_bank = ((~in_grid) & (t_std < 2.5)).astype(np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    bank_mask = cv2.erode(raw_bank, k5, iterations=1) > 0
    if np.any(bank_mask):
        bank_mae_px = float(np.mean(np.hypot(u_px[bank_mask], v_px[bank_mask])))
    else:
        bank_mae_px = 0.0

    out: dict[str, object] = {
        "n_points": int(np.sum(in_bounds)),
        "epe_mae_ms": round(float(np.mean(epe)), 4),
        "epe_rmse_ms": round(float(np.sqrt(np.mean(epe ** 2))), 4),
        "speed_mae_ms": round(float(np.mean(spd_err)), 4),
        "signed_bias_ms": round(float(np.mean(bias)), 4),
        "mape_pct": round(mape, 2),
        "bank_mae_px": round(bank_mae_px, 4),
        "n_bank_pixels": int(np.sum(bank_mask)),
        "homography_mode": homography_mode,
    }
    if return_pointwise:
        out["X"] = X_gt[in_bounds]
        out["Y"] = Y_gt[in_bounds]
        out["pointwise_epe_ms"] = epe
        out["pointwise_mape_pct"] = pw_mape
    return out


def rasterize_bodart_gt_flow(
    res_w: int,
    res_h: int,
    fps: float,
    grp_path: str | pathlib.Path,
    ref_vel_path: str | pathlib.Path,
    min_speed_ms: float = 0.05,
    ref_blender_path: str | pathlib.Path | None = None,
    z_water_m: float = 0.30,
    clip_frames: list[np.ndarray] | None = None,
    return_static_mask: bool = False,
) -> tuple[np.ndarray, ...]:
    """Project Bodart regular-grid .dat velocities into dense pixel/frame flow.

    Returns ``(u_gt, v_gt, valid_water)`` by default, or ``(u_gt, v_gt, valid_water, static_mask)``
    when ``return_static_mask=True``.
    """
    H_img2world, H_world2img, _ = _resolve_bodart_homography(
        grp_path, res_w, res_h, ref_blender_path=ref_blender_path, z_water_m=z_water_m
    )

    ref = parse_bodart_ref_vel(ref_vel_path)
    in_grid, Xw, Yw, gx, gy, x_min, y_min, dx, dy, nx, ny = _compute_in_grid_mask(
        res_w, res_h, H_img2world, ref
    )

    vx_grid = np.zeros((ny, nx), dtype=np.float32)
    vy_grid = np.zeros((ny, nx), dtype=np.float32)
    xi = np.clip(np.round((ref["X"] - x_min) / dx).astype(np.int32), 0, nx - 1)
    yi = np.clip(np.round((ref["Y"] - y_min) / dy).astype(np.int32), 0, ny - 1)
    vx_grid[yi, xi] = ref["vx"].astype(np.float32)
    vy_grid[yi, xi] = ref["vy"].astype(np.float32)

    vx_px = cv2.remap(vx_grid, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    vy_px = cv2.remap(vy_grid, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    yy, xx = np.mgrid[0:res_h, 0:res_w].astype(np.float64)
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
    valid = (
        in_grid
        & (spd >= min_speed_ms)
        & np.isfinite(u_gt)
        & np.isfinite(v_gt)
        & (np.hypot(u_gt, v_gt) < 40.0)
    )

    u_gt = np.where(valid, u_gt, 0.0).astype(np.float32)
    v_gt = np.where(valid, v_gt, 0.0).astype(np.float32)

    if not return_static_mask:
        return u_gt, v_gt, valid

    k5 = np.ones((5, 5), dtype=np.uint8)
    if clip_frames is not None and len(clip_frames) >= 3:
        grays = []
        for f in clip_frames[: min(24, len(clip_frames))]:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
            if g.shape[:2] != (res_h, res_w):
                g = cv2.resize(g, (res_w, res_h), interpolation=cv2.INTER_LINEAR)
            grays.append(g.astype(np.float32))
        t_std = np.std(np.stack(grays, axis=0), axis=0)
        raw_static = ((~in_grid) & (t_std < 2.5)).astype(np.uint8)
    else:
        raw_static = (~in_grid).astype(np.uint8)
    static_mask = cv2.erode(raw_static, k5, iterations=1) > 0
    return u_gt, v_gt, valid, static_mask
