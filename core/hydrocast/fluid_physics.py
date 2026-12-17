"""2D fluid dynamics feature extraction from surface velocity fields."""

from __future__ import annotations

import cv2
import numpy as np


def compute_physics_fields(
    u_ms: np.ndarray,
    v_ms: np.ndarray,
    meters_per_pixel: float = 0.01,
    smooth_sigma: float = 1.5,
) -> dict[str, np.ndarray]:
    """Compute speed, vorticity (eddies), shear rate (current seams), and divergence."""
    u = u_ms.astype(np.float32)
    v = v_ms.astype(np.float32)
    if smooth_sigma > 0:
        u = cv2.GaussianBlur(u, (0, 0), smooth_sigma)
        v = cv2.GaussianBlur(v, (0, 0), smooth_sigma)

    dx = max(float(meters_per_pixel), 1e-6)
    speed = np.hypot(u, v)

    du_dy, du_dx = np.gradient(u, dx)
    dv_dy, dv_dx = np.gradient(v, dx)
    dS_dy, dS_dx = np.gradient(speed, dx)

    vorticity = dv_dx - du_dy
    divergence = du_dx + dv_dy
    shear = np.hypot(dS_dx, dS_dy)

    return {
        "u_ms": u,
        "v_ms": v,
        "speed_ms": speed,
        "vorticity_s1": vorticity,
        "shear_s1": shear,
        "divergence_s1": divergence,
    }


def detect_eddy_and_seam_masks(
    speed_ms: np.ndarray,
    vorticity_s1: np.ndarray,
    shear_s1: np.ndarray,
    obstacle_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify recirculating eddy pockets and high-shear current seams."""
    valid = ~obstacle_mask if obstacle_mask is not None else np.ones_like(speed_ms, dtype=bool)
    valid_speeds = speed_ms[valid]
    if valid_speeds.size == 0:
        empty = np.zeros_like(speed_ms, dtype=bool)
        return empty, empty

    med_speed = float(np.median(valid_speeds))
    p75_speed = float(np.percentile(valid_speeds, 75))
    p80_vort = float(np.percentile(np.abs(vorticity_s1[valid]), 80))
    p82_shear = float(np.percentile(shear_s1[valid], 82))

    # Eddies: calm/recirculating pockets (speed below main flow) with noticeable rotational vorticity
    eddy_mask = (
        valid
        & (speed_ms <= max(0.35, 0.72 * med_speed))
        & (np.abs(vorticity_s1) >= max(0.3, 0.65 * p80_vort))
    )

    # Current seams: sharp velocity-gradient boundaries adjacent to faster conveyor currents
    fast_dilated = cv2.dilate((speed_ms >= max(0.45, 0.9 * p75_speed)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    seam_mask = valid & fast_dilated & (shear_s1 >= max(0.5, p82_shear))

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eddy_mask = cv2.morphologyEx(eddy_mask.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    seam_mask = cv2.morphologyEx(seam_mask.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    return eddy_mask, seam_mask
