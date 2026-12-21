"""Synthetic 2D river-boulder fluid benchmark with exact divergence-free ground truth."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.special import erf

from .fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from .habitat_score import compute_habitat_suitability


def generate_synthetic_river_boulder(
    width: int = 480,
    height: int = 320,
    num_frames: int = 36,
    fps: float = 30.0,
    meters_per_pixel: float = 0.01,
    u_inf_ms: float = 1.25,
    add_glare: bool = False,
    seed: int = 42,
    scenario: str = "two_boulders",
    custom_boulders: list[tuple[float, float, float]] | None = None,
    include_banks: bool | None = None,
    flow_angle_deg: float | None = None,
) -> dict[str, object]:
    """Generate a synthetic river flow video past boulders with exact divergence-free ground truth.

    Constructs velocity from an analytical streamfunction psi(x, y) (u = dpsi/dy, v = -dpsi/dx)
    plus divergence-free Lamb-Oseen vortices, and renders isotropic circular foam blobs advected
    purely by RK2 (zero velocity-encoded streak shortcuts).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)

    if flow_angle_deg is not None:
        theta = math.radians(float(flow_angle_deg))
    elif scenario == "randomized":
        theta = math.radians(float(rng.uniform(-180.0, 180.0)))
    else:
        theta = 0.0

    use_banks = (scenario == "randomized") if include_banks is None else bool(include_banks)

    if custom_boulders is not None:
        boulders = [(float(cx), float(cy), float(R)) for cx, cy, R in custom_boulders]
    elif scenario == "randomized":
        n_b = int(rng.integers(0, 8))
        boulders = []
        for _ in range(n_b * 12):
            if len(boulders) >= n_b:
                break
            R = float(rng.uniform(10.0, min(width, height) * 0.11))
            margin = R + 24.0
            if width <= 2 * margin or height <= 2 * margin:
                continue
            cx = float(rng.uniform(margin, width - margin))
            cy = float(rng.uniform(margin, height - margin))
            if all(math.hypot(cx - bx, cy - by) > (R + bR + 18.0) for bx, by, bR in boulders):
                boulders.append((cx, cy, R))
    elif scenario == "large_river":
        boulders = [
            (width * 0.28, height * 0.34, 42.0),
            (width * 0.54, height * 0.65, 46.0),
            (width * 0.76, height * 0.30, 36.0),
            (width * 0.42, height * 0.22, 20.0),
            (width * 0.36, height * 0.78, 18.0),
            (width * 0.67, height * 0.52, 16.0),
        ]
    elif scenario == "multi_scale_boulders":
        boulders = [
            (width * 0.24, height * 0.36, 28.0),
            (width * 0.56, height * 0.62, 31.0),
            (width * 0.39, height * 0.72, 18.0),
            (width * 0.72, height * 0.34, 17.0),
            (width * 0.16, height * 0.76, 15.0),
            (width * 0.44, height * 0.24, 10.0),
            (width * 0.63, height * 0.20, 9.0),
            (width * 0.80, height * 0.68, 11.0),
            (width * 0.30, height * 0.53, 8.0),
        ]
    else:
        boulders = [
            (width * 0.34, height * 0.38, 28.0),
            (width * 0.60, height * 0.64, 34.0),
        ]

    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # Analytical divergence-free streamfunction psi(x, y): u = dpsi/dy, v = -dpsi/dx
    psi = float(u_inf_ms) * (yy * cos_t - xx * sin_t)
    obstacle_mask = np.zeros((height, width), dtype=bool)
    u_eddy = np.zeros((height, width), dtype=np.float64)
    v_eddy = np.zeros((height, width), dtype=np.float64)

    for cx, cy, R in boulders:
        dx = xx - cx
        dy = yy - cy
        r2 = np.maximum(dx * dx + dy * dy, 1.0)
        r = np.sqrt(r2)
        obstacle_mask |= r <= R

        # Flow-aligned coordinates (xp along flow, yp transverse)
        xp = dx * cos_t + dy * sin_t
        yp = -dx * sin_t + dy * cos_t

        # 1. Potential cylinder dipole streamfunction
        psi += -float(u_inf_ms) * (R * R) * yp / r2

        # 2. Smooth divergence-free downstream wake deficit streamfunction
        # u_wake ~ d(psi_wake)/d(yp) = -amp * exp(-0.5*(yp/sigma_y)^2) * gate(xp)
        sigma_y = R * (0.75 + 0.004 * np.maximum(xp, 0.0))
        x_gate = 0.5 * (1.0 + np.tanh((xp - 0.8 * R) / max(0.45 * R, 2.0))) * np.exp(
            -np.maximum(xp, 0.0) / (4.5 * R)
        )
        psi_wake = (
            -0.78
            * float(u_inf_ms)
            * math.sqrt(math.pi / 2.0)
            * sigma_y
            * erf(yp / (math.sqrt(2.0) * sigma_y))
            * x_gate
        )
        psi += psi_wake

        # 3. Counter-rotating divergence-free Lamb-Oseen vortices behind each boulder
        core_r = 0.75 * R
        gamma = 2.2 * float(u_inf_ms) * R
        for s_lat, sign in ((-0.45, +1.0), (+0.45, -1.0)):
            ex = cx + 1.65 * R * cos_t - (s_lat * R) * sin_t
            ey = cy + 1.65 * R * sin_t + (s_lat * R) * cos_t
            edx = xx - ex
            edy = yy - ey
            er2 = edx * edx + edy * edy + 1e-3
            tf = sign * gamma * (1.0 - np.exp(-er2 / (core_r * core_r))) / (2.0 * math.pi * er2)
            u_eddy += -edy * tf
            v_eddy += edx * tf

    # Curl of streamfunction: u = dpsi/dy, v = -dpsi/dx (exact interior div == 0)
    dpsi_dy, dpsi_dx = np.gradient(psi)
    u = (dpsi_dy + u_eddy).astype(np.float32)
    v = (-dpsi_dx + v_eddy).astype(np.float32)

    # Optional static textured riverbanks (for randomized training/evaluation)
    bank_mask = np.zeros((height, width), dtype=bool)
    if use_banks:
        top_h = int(rng.integers(max(12, int(height * 0.08)), max(16, int(height * 0.18))))
        bot_h = int(rng.integers(max(12, int(height * 0.08)), max(16, int(height * 0.18))))
        x_norm = np.linspace(0.0, 2.0 * math.pi, width)
        top_edge = top_h + 6.0 * np.sin(x_norm * rng.uniform(1.0, 2.5) + rng.uniform(0, 6.28))
        bot_edge = height - bot_h + 6.0 * np.cos(x_norm * rng.uniform(1.0, 2.5) + rng.uniform(0, 6.28))
        bank_mask |= (yy < top_edge[None, :]) | (yy > bot_edge[None, :])
        obstacle_mask |= bank_mask

    # Zero velocity inside solid obstacles / static banks
    u = np.where(obstacle_mask, 0.0, u).astype(np.float32)
    v = np.where(obstacle_mask, 0.0, v).astype(np.float32)

    phys = compute_physics_fields(u, v, meters_per_pixel=meters_per_pixel, smooth_sigma=1.0)
    gt_eddy, gt_seam = detect_eddy_and_seam_masks(
        phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obstacle_mask
    )
    gt_hsi = compute_habitat_suitability(
        phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obstacle_mask, species="stream_trout"
    )

    # Synthetic bathymetry (meters): deeper channel center, shallower banks, scour pools behind boulders
    y_norm = (yy.astype(np.float32) - 0.5 * height) / max(0.5 * height, 1.0)
    gt_depth_m = 1.15 - 0.70 * (y_norm ** 2)
    for cx, cy, R in boulders:
        ex_d = cx + 1.35 * R * cos_t
        ey_d = cy + 1.35 * R * sin_t
        dx_d = xx.astype(np.float32) - ex_d
        dy_d = yy.astype(np.float32) - ey_d
        scour = (0.35 * min(1.3, R / 28.0)) * np.exp(
            -0.5 * ((dx_d / (1.3 * R)) ** 2 + (dy_d / (0.85 * R)) ** 2)
        )
        gt_depth_m = gt_depth_m + scour
    gt_depth_m = np.where(obstacle_mask, 0.0, np.clip(gt_depth_m, 0.20, 2.20)).astype(np.float32)

    # Advect isotropic circular/Gaussian foam blobs with RK2 (zero velocity-encoded streaks)
    n_particles = 4200
    px = rng.uniform(0, width, n_particles).astype(np.float32)
    py = rng.uniform(0, height, n_particles).astype(np.float32)
    p_radius = rng.uniform(0.8, 2.0, n_particles).astype(np.float32)
    p_bright = rng.integers(145, 230, size=n_particles)

    depth_norm = np.clip((gt_depth_m - 0.25) / 1.25, 0.0, 1.0)
    water_bg = np.zeros((height, width, 3), dtype=np.float32)
    water_bg[:, :, 0] = 68.0 + 44.0 * depth_norm
    water_bg[:, :, 1] = 88.0 - 12.0 * depth_norm
    water_bg[:, :, 2] = 36.0 - 14.0 * depth_norm
    noise_tex = cv2.GaussianBlur(rng.normal(0, 6.0, (height, width)).astype(np.float32), (0, 0), 1.4)
    water_bg = np.clip(water_bg + noise_tex[:, :, None], 0, 255).astype(np.uint8)

    boulder_tex = np.zeros((height, width, 3), dtype=np.float32)
    boulder_tex[:, :] = (66.0, 70.0, 76.0)
    boulder_grain = rng.normal(0, 11.0, (height, width, 1)).astype(np.float32)
    boulder_tex = boulder_tex + boulder_grain

    if use_banks and np.any(bank_mask):
        bank_tex = np.zeros((height, width, 3), dtype=np.float32)
        bank_tex[:, :] = (52.0, 86.0, 62.0)
        bank_tex += rng.normal(0, 14.0, (height, width, 1)).astype(np.float32)
        boulder_tex = np.where(bank_mask[:, :, None], bank_tex, boulder_tex)

    shadow_layer = np.zeros((height, width), dtype=np.float32)
    foam_cushion = np.zeros((height, width), dtype=np.float32)
    for cx, cy, R in boulders:
        dx_b = xx.astype(np.float32) - cx
        dy_b = yy.astype(np.float32) - cy
        r_b = np.sqrt(dx_b * dx_b + dy_b * dy_b)
        in_b = r_b <= R
        light = np.clip(0.95 - 0.55 * (dx_b + dy_b) / max(1.4 * R, 1.0), 0.45, 1.35)
        edge_bevel = np.clip(1.0 - 0.35 * ((r_b / max(R, 1.0)) ** 3), 0.55, 1.0)
        shade = (light * edge_bevel)[:, :, None]
        boulder_tex = np.where(in_b[:, :, None], boulder_tex * shade, boulder_tex)
        sh_r = np.sqrt((dx_b - 0.18 * R) ** 2 + (dy_b - 0.20 * R) ** 2)
        shadow_layer = np.maximum(
            shadow_layer,
            np.exp(-0.5 * (np.maximum(sh_r - R, 0.0) / max(3.5, 0.22 * R)) ** 2) * (sh_r <= R * 1.35),
        )
        xp_b = dx_b * cos_t + dy_b * sin_t
        yp_b = -dx_b * sin_t + dy_b * cos_t
        up_mask = (xp_b < -0.55 * R) & (r_b >= R * 0.98) & (r_b <= R * 1.24) & (np.abs(yp_b) <= 0.85 * R)
        foam_cushion = np.maximum(foam_cushion, up_mask.astype(np.float32) * 0.55)

    shadow_layer = cv2.GaussianBlur(shadow_layer, (0, 0), 2.5)
    foam_cushion = cv2.GaussianBlur(foam_cushion, (0, 0), 2.2)
    water_bg = np.clip(
        water_bg.astype(np.float32) * (1.0 - 0.28 * shadow_layer[:, :, None])
        + foam_cushion[:, :, None] * np.array([215.0, 225.0, 225.0], dtype=np.float32),
        0,
        255,
    ).astype(np.uint8)
    boulder_tex = np.clip(boulder_tex, 18, 185).astype(np.uint8)
    boulder_cnts, _ = cv2.findContours(obstacle_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    dt = 1.0 / fps
    px_per_m = 1.0 / meters_per_pixel
    frames: list[np.ndarray] = []

    def sample_vel(x_arr: np.ndarray, y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xi = np.clip(np.round(x_arr).astype(np.int32), 0, width - 1)
        yi = np.clip(np.round(y_arr).astype(np.int32), 0, height - 1)
        return u[yi, xi] * px_per_m, v[yi, xi] * px_per_m

    for f_idx in range(num_frames):
        frame = water_bg.copy()
        xi = np.clip(np.round(px).astype(np.int32), 0, width - 1)
        yi = np.clip(np.round(py).astype(np.int32), 0, height - 1)
        for i in range(n_particles):
            x0, y0 = int(xi[i]), int(yi[i])
            if not obstacle_mask[y0, x0]:
                b = int(p_bright[i])
                col = (b, min(255, b + 12), min(255, b + 10))
                rad = p_radius[i]
                if rad < 1.25:
                    frame[y0, x0] = col
                else:
                    cv2.circle(frame, (x0, y0), int(round(rad)), col, -1, cv2.LINE_AA)

        frame[obstacle_mask] = boulder_tex[obstacle_mask]
        if boulder_cnts:
            cv2.drawContours(frame, boulder_cnts, -1, (28, 30, 34), 1, cv2.LINE_AA)

        if add_glare:
            gx = int(width * 0.50 + 18 * np.sin(0.35 * f_idx))
            gy = int(height * 0.45 + 10 * np.cos(0.28 * f_idx))
            glare_layer = np.zeros((height, width), dtype=np.float32)
            for _ in range(18):
                ox = int(gx + rng.integers(-110, 110))
                oy = int(gy + rng.integers(-65, 65))
                rx = int(rng.integers(6, 18))
                ry = int(rng.integers(2, 6))
                cv2.ellipse(glare_layer, (ox, oy), (rx, ry), 0, 0, 360, 1.0, -1)
            glare_layer = cv2.GaussianBlur(glare_layer, (9, 9), 2.5)
            glare_layer[obstacle_mask] = 0.0
            frame = np.clip(frame.astype(np.float32) + glare_layer[:, :, None] * 185.0, 0, 255).astype(np.uint8)

        frames.append(frame)

        # RK2 particle advection
        vx1, vy1 = sample_vel(px, py)
        px_mid = np.clip(px + 0.5 * dt * vx1, 0, width - 1)
        py_mid = np.clip(py + 0.5 * dt * vy1, 0, height - 1)
        vx2, vy2 = sample_vel(px_mid, py_mid)
        px = px + dt * vx2
        py = py + dt * vy2

        # Respawn particles that exit or enter obstacles (wrap-around or uniform respawn)
        xi_n = np.clip(np.round(px).astype(np.int32), 0, width - 1)
        yi_n = np.clip(np.round(py).astype(np.int32), 0, height - 1)
        out_x = (px >= width - 1) | (px < 0)
        out_y = (py >= height - 1) | (py < 0)
        in_obs = obstacle_mask[yi_n, xi_n]
        respawn = out_x | out_y | in_obs
        n_re = int(np.sum(respawn))
        if n_re > 0:
            if abs(theta) < 1e-3 and not use_banks:
                px[respawn] = rng.uniform(0, 12, n_re).astype(np.float32)
                py[respawn] = rng.uniform(0, height - 1, n_re).astype(np.float32)
            else:
                px[respawn] = rng.uniform(0, width - 1, n_re).astype(np.float32)
                py[respawn] = rng.uniform(0, height - 1, n_re).astype(np.float32)

    return {
        "frames": frames,
        "gt_u_ms": u,
        "gt_v_ms": v,
        "gt_speed_ms": phys["speed_ms"],
        "gt_vorticity_s1": phys["vorticity_s1"],
        "gt_shear_s1": phys["shear_s1"],
        "obstacle_mask": obstacle_mask,
        "gt_eddy_mask": gt_eddy,
        "gt_seam_mask": gt_seam,
        "gt_hsi": gt_hsi,
        "gt_depth_m": gt_depth_m,
        "fps": fps,
        "meters_per_pixel": meters_per_pixel,
        "flow_angle_deg": round(math.degrees(theta), 2),
    }
