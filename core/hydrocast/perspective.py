"""Oblique Perspective Calibration & Metric Orthorectification for Monocular River Video.

Eliminates near-bank vs. far-bank foreshortening bias when cameras view a river at an oblique
angle (e.g., 20-60 deg) rather than nadir (90 deg). Supports:
  1. 4-Point Ground Control Point (GCP) homography from a known water-surface rectangle.
  2. Zero-GCP single-camera tilt-angle model (camera height H, pitch angle theta, vertical FOV).
  3. Bodart GRP_*.dat geodetic control point import.
"""

from __future__ import annotations

import math
import pathlib

import cv2
import numpy as np

from .bodart_gt import parse_bodart_grp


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
    """Compute ground-plane homography from single-camera height, downward tilt, and vertical FOV.

    Parameters
    ----------
    camera_height_m : float
        Camera elevation above the water surface in meters (> 0).
    tilt_deg : float
        Downward pitch angle below horizontal in degrees (5..90; 90 = nadir top-down).
    vfov_deg : float
        Camera vertical field-of-view in degrees (typical smartphone landscape: 40-55 deg).
    """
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
    # World water plane Z=0: X right, Y forward along water away from camera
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
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Build (H_img2world, H_world2img, world_bounds) from a Bodart GRP_*.dat file or raw text."""
    if is_text:
        lines = str(grp_path_or_text).splitlines()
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
        grp = {
            "orig_w": orig_w,
            "orig_h": orig_h,
            "world_xy": np.asarray(world_xy, dtype=np.float64),
            "img_ij": np.asarray(img_ij, dtype=np.float64),
        }
    else:
        grp = parse_bodart_grp(grp_path_or_text)

    if len(grp["world_xy"]) < 4:
        raise ValueError("GRP file must contain at least 4 valid ground control points.")

    sx = res_w / float(grp["orig_w"])
    sy = res_h / float(grp["orig_h"])
    img_pts = grp["img_ij"].copy()
    img_pts[:, 0] *= sx
    img_pts[:, 1] *= sy
    world_pts = grp["world_xy"]

    H_img2world, _ = cv2.findHomography(img_pts, world_pts, cv2.RANSAC, 0.5)
    H_world2img, _ = cv2.findHomography(world_pts, img_pts, cv2.RANSAC, 3.0)
    if H_img2world is None or H_world2img is None:
        raise RuntimeError("Failed to estimate homography from GRP control points.")

    bounds = (
        float(world_pts[:, 0].min()),
        float(world_pts[:, 0].max()),
        float(world_pts[:, 1].min()),
        float(world_pts[:, 1].max()),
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

    # Guard pixels near horizon where projective denominator approaches zero
    valid = (w0[:, 2].reshape(h, w) * w1[:, 2].reshape(h, w) > 0) & np.isfinite(vx) & np.isfinite(vy)
    spd = np.hypot(vx, vy)
    valid &= spd <= max_speed_ms
    vx = np.where(valid, vx, 0.0).astype(np.float32)
    vy = np.where(valid, vy, 0.0).astype(np.float32)
    return vx, vy


def orthorectify_frames(
    frames: list[np.ndarray],
    H_img2world: np.ndarray,
    world_bounds: tuple[float, float, float, float] | None = None,
    out_width: int = 480,
    max_out_height: int = 480,
    max_ground_span_m: float = 60.0,
) -> dict[str, object]:
    """Warp oblique video frames into a bird's-eye metric orthorectified plane with exact m/px.

    Returns dict with keys: ``frames``, ``meters_per_pixel``, ``world_bounds``, ``H_img2ortho``.
    """
    h, w = frames[0].shape[:2]

    if world_bounds is None:
        # Sample lower 75% of image (avoiding sky/horizon above principal line) to bound water plane
        ys = np.linspace(h * 0.25, h - 1.0, 12)
        xs = np.linspace(0.0, w - 1.0, 12)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], axis=-1)
        wh = (H_img2world @ pts.T).T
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

    # Map world (X, Y) -> ortho pixel (ox, oy)
    M_world2ortho = np.array(
        [
            [1.0 / mpp, 0.0, -x_min / mpp],
            [0.0, 1.0 / mpp, -y_min / mpp],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_img2ortho = M_world2ortho @ H_img2world

    ortho_frames = [
        cv2.warpPerspective(fr, H_img2ortho, (out_width, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        for fr in frames
    ]
    return {
        "frames": ortho_frames,
        "meters_per_pixel": float(mpp),
        "world_bounds": (x_min, x_max, y_min, y_max),
        "H_img2ortho": H_img2ortho,
    }
