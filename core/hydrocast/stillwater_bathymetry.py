"""Signal confidence guard, Stumpf RGB relative bathymetry, and stillwater structure HSI."""

from __future__ import annotations

import cv2
import numpy as np

from .optical_flow import estimate_flow


def compute_flow_confidence(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    method: str = "dis_fast",
) -> dict[str, object]:
    """Compute pixel-wise Forward-Backward optical-flow consistency & texture confidence."""
    h, w = prev_gray.shape[:2]
    u_fw, v_fw = estimate_flow(prev_gray, curr_gray, method=method)
    u_bw, v_bw = estimate_flow(curr_gray, prev_gray, method=method)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = np.clip(xx + u_fw, 0, w - 1)
    map_y = np.clip(yy + v_fw, 0, h - 1)
    u_bw_w = cv2.remap(u_bw, map_x, map_y, cv2.INTER_LINEAR)
    v_bw_w = cv2.remap(v_bw, map_x, map_y, cv2.INTER_LINEAR)

    fb_err = np.hypot(u_fw + u_bw_w, v_fw + v_bw_w)
    consistency = np.exp(-0.5 * (fb_err / 0.85) ** 2)

    # Local texture gradient energy: flat mirror surfaces have near-zero gradient
    gx = cv2.Sobel(prev_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(prev_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 3.0)
    texture_conf = np.clip(grad_mag / 18.0, 0.0, 1.0)

    # Specular glare saturation fraction
    glare_pct = 100.0 * float(np.mean(prev_gray >= 235))
    mean_flow = float(np.mean(np.hypot(u_fw, v_fw)))
    mean_tex = float(np.mean(texture_conf))

    conf_map = np.clip(consistency * (0.25 + 0.75 * texture_conf), 0.0, 1.0).astype(np.float32)
    mean_conf = float(np.mean(conf_map))

    # Flag stillwater / mirror surface if motion and texture are both negligible
    is_stillwater = (mean_flow < 0.12 and mean_tex < 0.20) or (mean_tex < 0.08)

    return {
        "confidence_map": conf_map,
        "mean_confidence": round(mean_conf, 3),
        "glare_pct": round(glare_pct, 2),
        "mean_flow_px": round(mean_flow, 3),
        "is_stillwater": bool(is_stillwater),
    }


def estimate_relative_depth_stumpf(
    frame_bgr: np.ndarray,
    water_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Stumpf (2003) RGB log-ratio relative bathymetry + drop-off gradient + shadow warning."""
    h, w = frame_bgr.shape[:2]
    valid = water_mask.astype(bool) if water_mask is not None else np.ones((h, w), dtype=bool)

    bgr = frame_bgr.astype(np.float32) / 255.0
    b = np.clip(bgr[:, :, 0], 1e-4, 1.0)
    g = np.clip(bgr[:, :, 1], 1e-4, 1.0)

    # Stumpf log-band ratio: ln(n * R_blue) / ln(n * R_green)
    n_const = 1000.0
    ratio = np.log(n_const * b + 1.0) / np.maximum(np.log(n_const * g + 1.0), 1e-3)
    ratio = cv2.GaussianBlur(ratio, (0, 0), 2.5)

    # Normalize within water mask to relative depth index [0, 1]
    if np.any(valid):
        lo = float(np.percentile(ratio[valid], 5))
        hi = float(np.percentile(ratio[valid], 95))
        rel_depth = np.clip((ratio - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    else:
        rel_depth = np.zeros((h, w), dtype=np.float32)

    rel_depth = np.where(valid, rel_depth, 0.0).astype(np.float32)

    # Depth drop-off gradient (steep transitions attract cruising fish)
    dz_dy, dz_dx = np.gradient(rel_depth)
    dropoff = np.where(valid, np.hypot(dz_dx, dz_dy), 0.0).astype(np.float32)
    if float(np.max(dropoff)) > 1e-6:
        dropoff = dropoff / float(np.max(dropoff))

    # Shadow warning: dark low-saturation pixels can mimic deep water in RGB ratios
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    shadow_mask = valid & (hsv[:, :, 2] < 45) & (hsv[:, :, 1] < 80)
    shadow_pct = 100.0 * float(np.mean(shadow_mask[valid])) if np.any(valid) else 0.0

    return {
        "relative_depth": rel_depth,
        "dropoff_map": dropoff,
        "shadow_pct": round(shadow_pct, 2),
    }


def analyze_stillwater_habitat(
    frame_bgr: np.ndarray,
    obstacle_mask: np.ndarray | None = None,
    top_k: int = 3,
) -> dict[str, object]:
    """Stillwater fallback: score cover/shade/vegetation edges + Stumpf depth drop-offs."""
    h, w = frame_bgr.shape[:2]
    obs = obstacle_mask.astype(bool) if obstacle_mask is not None else np.zeros((h, w), dtype=bool)
    valid = ~obs

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # 1. Cover / bank / wood edge proximity
    if np.any(obs):
        dist = cv2.distanceTransform((~obs).astype(np.uint8), cv2.DIST_L2, 5)
        cover_prox = np.exp(-0.5 * ((dist - 16.0) / 14.0) ** 2)
    else:
        cover_prox = np.zeros((h, w), dtype=np.float32)

    # 2. Submerged/emergent vegetation edge (weed-line)
    veg_mask = valid & (hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 45)
    if np.any(veg_mask):
        vdist = cv2.distanceTransform((~veg_mask).astype(np.uint8), cv2.DIST_L2, 5)
        veg_edge = np.exp(-0.5 * ((vdist - 10.0) / 10.0) ** 2)
    else:
        veg_edge = np.zeros((h, w), dtype=np.float32)

    # 3. Shade / thermal refuge pockets (cool darker water)
    v_chan = hsv[:, :, 2].astype(np.float32) / 255.0
    shade_score = np.clip(1.0 - v_chan, 0.0, 1.0)
    shade_score = cv2.GaussianBlur(shade_score, (0, 0), 5.0)

    # 4. Relative depth drop-off
    bathy = estimate_relative_depth_stumpf(frame_bgr, water_mask=valid)
    dropoff = bathy["dropoff_map"]

    raw = 0.35 * cover_prox + 0.25 * veg_edge + 0.20 * shade_score + 0.20 * dropoff
    raw = np.where(valid, raw, 0.0)
    if h > 16 and w > 16:
        raw[:6, :] = 0.0
        raw[-6:, :] = 0.0
        raw[:, :6] = 0.0
        raw[:, -6:] = 0.0

    max_v = float(np.max(raw))
    hsi = np.clip(100.0 * (raw / max(max_v, 1e-6)), 0.0, 100.0).astype(np.float32)

    # Extract Top-K stillwater spots via NMS
    work = hsi.copy()
    spots = []
    for rank in range(1, top_k + 1):
        idx = int(np.argmax(work))
        y, x = divmod(idx, w)
        sc = float(work[y, x])
        if sc < 20.0:
            break
        spots.append(
            {
                "rank": rank,
                "target_x": int(x),
                "target_y": int(y),
                "hsi_score": round(sc, 1),
                "rel_depth": round(float(bathy["relative_depth"][y, x]), 2),
            }
        )
        yy, xx = np.ogrid[:h, :w]
        work[(xx - x) ** 2 + (yy - y) ** 2 <= 36 ** 2] = 0.0

    return {
        "stillwater_hsi": hsi,
        "relative_depth": bathy["relative_depth"],
        "dropoff_map": dropoff,
        "shadow_pct": bathy["shadow_pct"],
        "spots": spots,
    }


def compute_riffle_guarded_manning_depth_1d(
    vel_ms: np.ndarray,
    anchor_depth_m: float,
    vel_cv_thresh: float = 0.45,
) -> tuple[np.ndarray, str, float]:
    """Riffle-guarded damped Manning relative depth profile for 1D cross-sections."""
    v = np.asarray(vel_ms, dtype=np.float64)
    mean_spd = float(np.mean(v)) if v.size > 0 else 0.3
    std_spd = float(np.std(v)) if v.size > 0 else 0.0
    vel_cv = std_spd / max(mean_spd, 1e-3)
    med_spd = max(float(np.median(v)) if v.size > 0 else 0.3, 0.08)

    if vel_cv > float(vel_cv_thresh):
        pred = np.full(v.shape, float(anchor_depth_m), dtype=np.float32)
        return pred, "riffle_guard_const", round(vel_cv, 3)

    rel_vel = np.clip(v / med_spd, 0.35, 1.50)
    manning_factor = 1.0 + 0.35 * ((rel_vel ** 0.65) - 1.0)
    pred = (float(anchor_depth_m) * manning_factor).astype(np.float32)
    return pred, "damped_manning", round(vel_cv, 3)


def estimate_turbid_depth_map(
    frame_bgr: np.ndarray,
    speed_ms: np.ndarray,
    eddy_mask: np.ndarray,
    obstacle_mask: np.ndarray | None = None,
    mean_depth_m: float = 1.0,
    wave_depth_m: float | None = None,
    wave_confidence: float = 0.0,
    water_clarity: str = "auto",
) -> dict[str, object]:
    """Estimate spatial depth map for clear OR turbid/shadowed water.

    - Clear water: Stumpf RGB log-ratio relative bathymetry anchored to ``mean_depth_m``.
    - Turbid / shadowed water: anchors to 3D-FFT wave dispersion depth (when reliable) or
      ``mean_depth_m``, then applies Manning velocity-to-depth inversion plus scour-pool
      deepening in boulder wake eddies so calm scour pockets are not penalized as shallow.
    """
    h, w = frame_bgr.shape[:2]
    obs = obstacle_mask.astype(bool) if obstacle_mask is not None else np.zeros((h, w), dtype=bool)
    valid = ~obs

    bathy = estimate_relative_depth_stumpf(frame_bgr, water_mask=valid)
    shadow_pct = float(bathy["shadow_pct"])

    # Detect muddy/turbid water (red+green dominates blue) or heavy shadow
    bgr_f = frame_bgr.astype(np.float32) / 255.0
    if np.any(valid):
        mean_b = float(np.mean(bgr_f[:, :, 0][valid]))
        mean_g = float(np.mean(bgr_f[:, :, 1][valid]))
        mean_r = float(np.mean(bgr_f[:, :, 2][valid]))
    else:
        mean_b = mean_g = mean_r = 0.3
    is_muddy = (mean_r + 0.5 * mean_g) > (1.55 * max(mean_b, 1e-3))
    auto_turbid = (shadow_pct > 15.0) or is_muddy

    if water_clarity == "clear":
        use_turbid = False
    elif water_clarity == "turbid":
        use_turbid = True
    else:
        use_turbid = auto_turbid

    if not use_turbid:
        rel = bathy["relative_depth"]
        depth_map = np.where(valid, mean_depth_m * (0.25 + 1.50 * rel), 0.0).astype(np.float32)
        return {
            "depth_map_m": depth_map,
            "method_used": "stumpf_rgb_clear",
            "is_turbid_or_shadowed": False,
            "shadow_pct": shadow_pct,
            "anchor_depth_m": round(float(mean_depth_m), 2),
            "depth_reliability": "medium_stumpf_clear",
            "note": "Clear water detected: using Stumpf RGB (blue/green ratio) for relative depth.",
        }

    use_wave_anchor = wave_depth_m is not None and wave_confidence >= 0.12
    anchor_depth = float(wave_depth_m) if use_wave_anchor else float(mean_depth_m)

    valid_speeds = speed_ms[valid & (~eddy_mask)]
    med_spd = float(np.median(valid_speeds)) if valid_speeds.size > 0 else 0.3
    mean_spd = float(np.mean(valid_speeds)) if valid_speeds.size > 0 else 0.3
    std_spd = float(np.std(valid_speeds)) if valid_speeds.size > 0 else 0.0
    vel_cv = std_spd / max(mean_spd, 1e-3)
    med_spd = max(med_spd, 0.08)

    eddy_smooth = cv2.GaussianBlur(eddy_mask.astype(np.float32), (0, 0), 4.0)

    # Riffle-regime guard: in riffle-pool reaches (high spatial velocity CV > 0.45),
    # fast riffles are shallower than slow pools so Manning h ~ V^(3/2) has the WRONG SIGN.
    if vel_cv > 0.45:
        depth_map = np.full((h, w), anchor_depth, dtype=np.float32) + (0.20 * anchor_depth) * eddy_smooth
        depth_map = np.where(valid, np.clip(depth_map, 0.15, 4.50), 0.0).astype(np.float32)
        return {
            "depth_map_m": depth_map,
            "method_used": "constant_anchor_riffle_guard",
            "is_turbid_or_shadowed": True,
            "shadow_pct": shadow_pct,
            "anchor_depth_m": round(anchor_depth, 2),
            "depth_reliability": "low_riffle_guard",
            "note": (
                f"Riffle-pool regime detected (velocity CV={vel_cv:.2f} > 0.45): disabled Manning "
                f"velocity-to-depth inversion to prevent sign inversion; anchored at {anchor_depth:.2f}m."
            ),
        }

    # Smooth-channel damped relative Manning cue (exponent 0.65, shrinkage 0.35 toward anchor)
    rel_vel = np.clip(speed_ms / med_spd, 0.35, 1.50)
    manning_factor = 1.0 + 0.35 * ((rel_vel ** 0.65) - 1.0)
    manning_factor = cv2.GaussianBlur(manning_factor.astype(np.float32), (0, 0), 5.0)
    depth_map = anchor_depth * manning_factor

    # Scour-pool bonus inside boulder wake eddies
    depth_map = depth_map + (0.25 * anchor_depth) * eddy_smooth
    depth_map = np.where(valid, np.clip(depth_map, 0.15, 4.50), 0.0).astype(np.float32)

    method_tag = "wave_3dfft_plus_manning" if use_wave_anchor else "manning_scour_turbid"
    reliability = "medium_wave_manning" if use_wave_anchor else "low_manning_heuristic"
    note = (
        f"Turbid/shadowed water (shadow={shadow_pct:.1f}%): anchored via 3D-FFT waves ({anchor_depth:.2f}m) + damped Manning & boulder scour pools."
        if use_wave_anchor
        else f"Turbid/shadowed water (shadow={shadow_pct:.1f}%): damped Manning relative cue + boulder scour pools around {anchor_depth:.2f}m."
    )
    return {
        "depth_map_m": depth_map,
        "method_used": method_tag,
        "is_turbid_or_shadowed": True,
        "shadow_pct": shadow_pct,
        "anchor_depth_m": round(anchor_depth, 2),
        "depth_reliability": reliability,
        "note": note,
    }
