"""Frame preprocessing: stabilization, SSIMS-Flow glare suppression, and obstacle detection."""

from __future__ import annotations

import cv2
import numpy as np


def stabilize_frame_pair(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    static_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Align ``curr_frame`` to ``prev_frame`` (2D gray or 3-ch BGR) via sparse LK + partial affine.

    When ``static_mask`` is provided, feature tracking is restricted to static bank/boulder regions
    so moving water surface ripples cannot bias camera stabilization.
    """
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if curr_frame.ndim == 3 else curr_frame

    mask_u8 = None
    if static_mask is not None and static_mask.shape[:2] == prev_gray.shape[:2]:
        if int(np.sum(static_mask)) >= 50:
            mask_u8 = (static_mask.astype(np.uint8) > 0).astype(np.uint8) * 255

    pts0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=16, blockSize=7, mask=mask_u8
    )
    if pts0 is None or len(pts0) < 8:
        return curr_frame

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None)
    if pts1 is None or status is None:
        return curr_frame

    valid = status.ravel() == 1
    if int(np.sum(valid)) < 6:
        return curr_frame

    M, _ = cv2.estimateAffinePartial2D(
        pts1[valid], pts0[valid], method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if M is None:
        return curr_frame

    h, w = prev_frame.shape[:2]
    return cv2.warpAffine(curr_frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def stabilize_sequence(
    frames: list[np.ndarray],
    static_mask: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Stabilize a frame sequence via single-hop anchor warping to frames[0] (zero chained blur)."""
    if len(frames) < 2:
        return list(frames)
    anchor = frames[0]
    out = [anchor]
    for fr in frames[1:]:
        out.append(stabilize_frame_pair(anchor, fr, static_mask=static_mask))
    return out


def suppress_glare(
    gray: np.ndarray,
    percentile: float = 97.5,
    mode: str = "ssims",
) -> np.ndarray:
    """Suppress specular sun glare and enhance surface ripple texture.

    - ``mode="ssims"`` (default, SSIMS-Flow 2026): flat-water guard -> high-pass illumination
      removal -> intensity capping (mu + 1.5*sigma) -> CLAHE. Preserves moving foam/tracers
      without Telea hallucination or flat-water noise amplification.
    - ``mode="telea"``: legacy Telea inpainting + CLAHE for backward compatibility.
    """
    if float(np.std(gray)) < 1.0:
        return gray.copy()

    if mode == "telea":
        thresh = max(215.0, float(np.percentile(gray, percentile)))
        glare_mask = (gray >= thresh).astype(np.uint8) * 255
        if int(np.count_nonzero(glare_mask)) > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            glare_mask = cv2.dilate(glare_mask, kernel, iterations=1)
            cleaned = cv2.inpaint(gray, glare_mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
        else:
            cleaned = gray.copy()
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(cleaned)

    # SSIMS-Flow 2026: high-pass -> intensity capping (mu + 1.5*sigma) -> CLAHE
    f = gray.astype(np.float32)
    bg = cv2.GaussianBlur(f, (0, 0), 15.0)
    hp = f - bg + 128.0
    mu = float(np.mean(hp))
    sigma = float(np.std(hp))
    if sigma < 1e-3:
        return gray.copy()
    lo = max(0.0, mu - 2.5 * sigma)
    hi = min(255.0, mu + 1.5 * sigma)
    capped = np.clip(hp, lo, hi)
    span = max(hi - lo, 1e-3)
    norm_u8 = np.clip((capped - lo) * (255.0 / span), 0.0, 255.0).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm_u8)


def suppress_glare_bgr(
    frame_bgr: np.ndarray,
    percentile: float = 97.5,
    mode: str = "ssims",
) -> np.ndarray:
    """Suppress specular glare on a 3-channel BGR frame via CIE-Lab L-channel only (preserves RGB)."""
    if frame_bgr.ndim == 2:
        return suppress_glare(frame_bgr, percentile=percentile, mode=mode)
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_clean = suppress_glare(l_ch, percentile=percentile, mode=mode)
    return cv2.cvtColor(cv2.merge([l_clean, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def detect_static_obstacles(frames: list[np.ndarray], std_thresh: float = 6.0) -> np.ndarray:
    """Detect static boulders/banks where temporal pixel variation is minimal."""
    if len(frames) < 3:
        h, w = frames[0].shape[:2]
        return np.zeros((h, w), dtype=bool)

    grays = []
    for f in frames[: min(24, len(frames))]:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        grays.append(g.astype(np.float32))
    stack = np.stack(grays, axis=0)
    temporal_std = np.std(stack, axis=0)
    static_mask = (temporal_std < std_thresh).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    static_mask = cv2.morphologyEx(static_mask, cv2.MORPH_OPEN, kernel)
    static_mask = cv2.morphologyEx(static_mask, cv2.MORPH_CLOSE, kernel)
    return static_mask > 0


def detect_obstacles_multiscale_hybrid(
    frames: list[np.ndarray],
    speed_ms: np.ndarray | None = None,
    ai_obs_mask: np.ndarray | None = None,
    std_thresh: float = 6.0,
    min_rock_area: int = 10,
) -> dict[str, object]:
    """Fail-safe multi-scale obstacle detector combining temporal-std, flow-stagnation, and AI mask."""
    h, w = frames[0].shape[:2]
    if len(frames) < 3:
        base = ai_obs_mask.astype(bool) if ai_obs_mask is not None else np.zeros((h, w), dtype=bool)
        return {
            "obstacle_mask": base,
            "small_rock_count": 0,
            "large_rock_count": 0,
            "coverage_pct": round(100.0 * float(np.mean(base)), 2),
            "missed_ai_warning": False,
        }

    grays = [
        (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f).astype(np.float32)
        for f in frames[: min(24, len(frames))]
    ]
    stack = np.stack(grays, axis=0)
    temporal_std = np.std(stack, axis=0)

    p75 = float(np.percentile(temporal_std, 75))
    eff_thresh = min(float(std_thresh), max(1.5, 0.35 * p75))

    raw_static = (temporal_std < eff_thresh).astype(np.uint8)
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    small_pass = cv2.morphologyEx(raw_static, cv2.MORPH_OPEN, k_small)
    small_pass = cv2.morphologyEx(small_pass, cv2.MORPH_CLOSE, k_small)
    large_pass = cv2.morphologyEx(raw_static, cv2.MORPH_OPEN, k_large)
    large_pass = cv2.morphologyEx(large_pass, cv2.MORPH_CLOSE, k_large)
    multi_static = (small_pass > 0) | (large_pass > 0)

    stagnation_mask = np.zeros((h, w), dtype=bool)
    if speed_ms is not None and speed_ms.shape[:2] == (h, w):
        med_spd = float(np.median(speed_ms))
        stag_thresh = max(0.04, 0.10 * med_spd)
        stag_raw = ((speed_ms < stag_thresh) & (temporal_std < eff_thresh * 1.25)).astype(np.uint8)
        stag_clean = cv2.morphologyEx(stag_raw, cv2.MORPH_OPEN, k_small)
        stagnation_mask = stag_clean > 0

    raw_union = multi_static | stagnation_mask
    if float(np.mean(raw_union)) > 0.55:
        if ai_obs_mask is not None and float(np.mean(ai_obs_mask)) < 0.65:
            low_t = max(1.0, float(np.percentile(temporal_std, 15)))
            if speed_ms is not None and speed_ms.shape[:2] == (h, w):
                core_stag = (temporal_std < low_t) & (speed_ms < 0.05)
            else:
                core_stag = np.zeros((h, w), dtype=bool)
            raw_union = core_stag
        else:
            low_t = min(eff_thresh, float(np.percentile(temporal_std, 20)))
            tight_static = temporal_std < low_t
            if speed_ms is not None and speed_ms.shape[:2] == (h, w):
                med_spd = float(np.median(speed_ms))
                tight_static = tight_static & (speed_ms < max(0.05, 0.15 * med_spd))
            raw_union = cv2.morphologyEx(tight_static.astype(np.uint8), cv2.MORPH_OPEN, k_small) > 0

    ai_mask = ai_obs_mask.astype(bool) if ai_obs_mask is not None else np.zeros((h, w), dtype=bool)
    combined = (raw_union | ai_mask).astype(np.uint8)

    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    final_mask = np.zeros((h, w), dtype=bool)
    small_count = 0
    large_count = 0
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_rock_area:
            continue
        final_mask |= labels == lbl
        if area >= 400:
            large_count += 1
        else:
            small_count += 1

    ai_area = int(np.sum(ai_mask))
    final_area = int(np.sum(final_mask))
    missed_ai_warning = False
    if ai_obs_mask is not None:
        if (ai_area == 0 and final_area > 50) or (ai_area > 0 and final_area > int(1.35 * ai_area) + 80):
            missed_ai_warning = True

    return {
        "obstacle_mask": final_mask,
        "small_rock_count": small_count,
        "large_rock_count": large_count,
        "coverage_pct": round(100.0 * float(np.mean(final_mask)), 2),
        "missed_ai_warning": missed_ai_warning,
    }
