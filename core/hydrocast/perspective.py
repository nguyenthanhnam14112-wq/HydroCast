"""Oblique Perspective Calibration & Metric Orthorectification for Monocular River Video.

Eliminates near-bank vs. far-bank foreshortening bias when cameras view a river at an oblique
angle (e.g., 20-60 deg) rather than nadir (90 deg). Supports:
  1. 4-Point Ground Control Point (GCP) homography from a known water-surface rectangle.
  2. Zero-GCP single-camera tilt-angle model (camera height H, pitch angle theta, vertical FOV).
  3. Bodart GRP_*.dat / ref_blender_*.dat exact K & 3D DLT geodetic control point import.
"""

from __future__ import annotations

import math
import pathlib

import cv2
import numpy as np

from .bodart_gt import (
    build_bodart_exact_homography,
    find_sibling_ref_blender,
    parse_bodart_grp,
    parse_bodart_ref_blender,
    solve_3d_dlt_water_homography,
)


def compute_4pt_homography(
    img_pts_4: np.ndarray | list[tuple[float, float]],
    real_width_m: float,
    real_length_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (H_img2world, H_world2img) mapping 4 image corners (TL, TR, BR, BL) to metric meters.

    World plane coordinates:
      TL -> (0, 0), TR -> (real_width_m, 0),
      BR -> (real_width_m, real_length_m), BL -> (0, real_length_m).
    """
    if real_width_m <= 0.0 or real_length_m <= 0.0:
        raise ValueError("real_width_m and real_length_m must be strictly positive.")
    src = np.asarray(img_pts_4, dtype=np.float64).reshape(4, 2)
    if not cv2.isContourConvex(src.astype(np.float32)):
        raise ValueError("4-point GCP polygon must be strictly convex and ordered (TL, TR, BR, BL).")
    dst = np.array(
        [
            [0.0, 0.0],
            [float(real_width_m), 0.0],
            [float(real_width_m), float(real_length_m)],
            [0.0, float(real_length_m)],
        ],
        dtype=np.float64,
    )
    H_img2world = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    if abs(float(np.linalg.det(H_img2world))) < 1e-12:
        raise ValueError("Degenerate 4-point GCP geometry (collinear points).")
    H_world2img = np.linalg.inv(H_img2world)
    return H_img2world, H_world2img


def compute_tilt_homography(
    img_w: int,
    img_h: int,
    camera_height_m: float,
    tilt_deg: float,
    vfov_deg: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ground-plane homography from single-camera height, downward tilt, and vertical FOV."""
    H = max(float(camera_height_m), 0.1)
    theta = math.radians(float(np.clip(tilt_deg, 5.0, 90.0)))
    vfov = math.radians(float(np.clip(vfov_deg, 15.0, 110.0)))

    f = (img_h / 2.0) / math.tan(vfov / 2.0)
    cx, cy = img_w / 2.0, img_h / 2.0

    K = np.array(
        [
            [f, 0.0, cx],
            [0.0, f, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    R_plane = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -math.sin(theta), H * math.cos(theta)],
            [0.0, math.cos(theta), H * math.sin(theta)],
        ],
        dtype=np.float64,
    )
    H_world2img = K @ R_plane
    H_img2world = np.linalg.inv(H_world2img)
    return H_img2world, H_world2img


def load_bodart_grp_homography(
    grp_path_or_text: str | pathlib.Path,
    res_w: int,
    res_h: int,
    is_text: bool = False,
    ref_blender_path: str | pathlib.Path | None = None,
    z_water_m: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Build (H_img2world, H_world2img, world_bounds) from a Bodart GRP_*.dat file or raw text.

    Uses exact Blender K matrix when sibling ref_blender_*.dat is available, otherwise
    Hartley-normalized 3D DLT + LM refinement (falling back to single deterministic 2D DLT
    if coplanar) with exact algebraic inverse. Never uses double RANSAC.
    """
    if is_text:
        lines = str(grp_path_or_text).splitlines()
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
        grp = {
            "orig_w": orig_w,
            "orig_h": orig_h,
            "world_xy": np.asarray(world_xy, dtype=np.float64),
            "world_xyz": np.asarray(world_xyz, dtype=np.float64),
            "img_ij": np.asarray(img_ij, dtype=np.float64),
        }
    else:
        grp = parse_bodart_grp(grp_path_or_text)

    if len(grp["world_xy"]) < 4:
        raise ValueError("GRP file must contain at least 4 valid ground control points.")

    world_pts = grp["world_xy"]
    bounds = (
        float(world_pts[:, 0].min()),
        float(world_pts[:, 0].max()),
        float(world_pts[:, 1].min()),
        float(world_pts[:, 1].max()),
    )

    rb_path = None
    if ref_blender_path is not None:
        rb_path = pathlib.Path(ref_blender_path)
    elif not is_text:
        rb_path = find_sibling_ref_blender(grp_path_or_text)

    if rb_path is not None and rb_path.exists():
        rb = parse_bodart_ref_blender(rb_path)
        H_img2world, H_world2img = build_bodart_exact_homography(
            rb["K"], res_w, res_h, z_water_m=z_water_m
        )
        return H_img2world, H_world2img, bounds

    sx = res_w / float(grp["orig_w"])
    sy = res_h / float(grp["orig_h"])
    img_pts = grp["img_ij"].copy()
    img_pts[:, 0] *= sx
    img_pts[:, 1] *= sy
    H_img2world, H_world2img = solve_3d_dlt_water_homography(
        grp["world_xyz"], img_pts, z_water_m=z_water_m
    )
    return H_img2world, H_world2img, bounds


def project_flow_to_metric(
    u_px: np.ndarray,
    v_px: np.ndarray,
    H_img2world: np.ndarray,
    fps: float,
    max_speed_ms: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pixel/frame displacements (u_px, v_px) directly into spatially varying metric (vx_ms, vy_ms)."""
    h, w = u_px.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    p0 = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3)
    p1 = np.stack([xx + u_px.astype(np.float64), yy + v_px.astype(np.float64), np.ones_like(xx)], axis=-1).reshape(-1, 3)

    w0 = (H_img2world @ p0.T).T
    w1 = (H_img2world @ p1.T).T

    d0 = np.where(np.abs(w0[:, 2]) > 1e-8, w0[:, 2], 1e-8)
    d1 = np.where(np.abs(w1[:, 2]) > 1e-8, w1[:, 2], 1e-8)

    vx = ((w1[:, 0] / d1) - (w0[:, 0] / d0)).reshape(h, w) * float(fps)
    vy = ((w1[:, 1] / d1) - (w0[:, 1] / d0)).reshape(h, w) * float(fps)

    valid = (w0[:, 2].reshape(h, w) * w1[:, 2].reshape(h, w) > 0) & np.isfinite(vx) & np.isfinite(vy)
    spd = np.hypot(vx, vy)
    valid &= spd <= max_speed_ms
    vx = np.where(valid, vx, 0.0).astype(np.float32)
    vy = np.where(valid, vy, 0.0).astype(np.float32)
    return vx, vy


def _homography_jacobian_det(H: np.ndarray, x: float, y: float) -> float:
    """Exact determinant of the 2x2 Jacobian of projective map H at image point (x, y)."""
    p = np.array([x, y, 1.0], dtype=np.float64)
    q = H @ p
    w = float(q[2])
    if abs(w) < 1e-12:
        return 1.0
    X = float(q[0]) / w
    Y = float(q[1]) / w
    J = np.array(
        [
            [(H[0, 0] - X * H[2, 0]) / w, (H[0, 1] - X * H[2, 1]) / w],
            [(H[1, 0] - Y * H[2, 0]) / w, (H[1, 1] - Y * H[2, 1]) / w],
        ],
        dtype=np.float64,
    )
    return float(np.linalg.det(J))


def orthorectify_frames(
    frames: list[np.ndarray],
    H_img2world: np.ndarray,
    world_bounds: tuple[float, float, float, float] | None = None,
    out_width: int = 480,
    max_out_height: int = 480,
    max_ground_span_m: float = 60.0,
    preserve_orientation: bool = True,
) -> dict[str, object]:
    """Warp oblique video frames into a bird's-eye metric orthorectified plane with exact m/px.

    Includes:
      - Negative homogeneous sign guard before depth filtering.
      - Orientation / 2D vorticity-sign guard (``preserve_orientation=True``): flips row 1 of
        ``M_world2ortho`` when ``det(J_H) < 0`` so near-bank stays at bottom and vorticity sign
        is never inverted.

    Returns dict with keys: ``frames``, ``meters_per_pixel``, ``world_bounds``, ``H_img2ortho``,
    ``y_flipped``.
    """
    h, w = frames[0].shape[:2]
    H_eff = np.asarray(H_img2world, dtype=np.float64).copy()

    # Sample lower 75% of image to check homogeneous sign and (if needed) auto-bound water plane
    ys = np.linspace(h * 0.25, h - 1.0, 12)
    xs = np.linspace(0.0, w - 1.0, 12)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], axis=-1)
    wh = (H_eff @ pts.T).T

    # Negative homogeneous sign guard: projective H and -H represent the same map
    if float(np.median(wh[:, 2])) < 0.0:
        H_eff = -H_eff
        wh = -wh

    if world_bounds is None:
        pos = wh[:, 2] > 1e-4
        if not np.any(pos):
            raise ValueError("Camera tilt / homography projects no valid ground points in front of camera.")
        xw = wh[pos, 0] / wh[pos, 2]
        yw = wh[pos, 1] / wh[pos, 2]
        x_lo, x_hi = float(np.percentile(xw, 5)), float(np.percentile(xw, 95))
        y_lo, y_hi = float(np.percentile(yw, 5)), float(np.percentile(yw, 95))
        if (x_hi - x_lo) > max_ground_span_m:
            mid = 0.5 * (x_lo + x_hi)
            x_lo, x_hi = mid - max_ground_span_m / 2.0, mid + max_ground_span_m / 2.0
        if (y_hi - y_lo) > max_ground_span_m:
            y_hi = y_lo + max_ground_span_m
        world_bounds = (x_lo, x_hi, y_lo, y_hi)

    x_min, x_max, y_min, y_max = world_bounds
    span_x = max(x_max - x_min, 0.5)
    span_y = max(y_max - y_min, 0.5)

    mpp = span_x / float(out_width)
    out_h = int(round(span_y / mpp))
    if out_h > max_out_height:
        out_h = max_out_height
        mpp = span_y / float(out_h)
        out_width = max(64, int(round(span_x / mpp)))
    out_h = max(64, out_h)

    y_flipped = False
    if preserve_orientation:
        det_j = _homography_jacobian_det(H_eff, w * 0.5, h * 0.70)
        if det_j < 0.0:
            y_flipped = True

    if y_flipped:
        M_world2ortho = np.array(
            [
                [1.0 / mpp, 0.0, -x_min / mpp],
                [0.0, -1.0 / mpp, y_max / mpp],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        M_world2ortho = np.array(
            [
                [1.0 / mpp, 0.0, -x_min / mpp],
                [0.0, 1.0 / mpp, -y_min / mpp],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    H_img2ortho = M_world2ortho @ H_eff

    ortho_frames = [
        cv2.warpPerspective(fr, H_img2ortho, (out_width, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        for fr in frames
    ]
    return {
        "frames": ortho_frames,
        "meters_per_pixel": float(mpp),
        "world_bounds": (x_min, x_max, y_min, y_max),
        "H_img2ortho": H_img2ortho,
        "y_flipped": bool(y_flipped),
    }
