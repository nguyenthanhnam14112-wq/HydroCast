"""CPU-friendly surface velocimetry estimators, adaptive FB-gated striding, and WRAFT temporal QC."""

from __future__ import annotations

import time
import cv2
import numpy as np

from .preprocess import stabilize_sequence, suppress_glare, suppress_glare_bgr


def _create_dis(preset: int):
    if hasattr(cv2, "DISOpticalFlow_create"):
        return cv2.DISOpticalFlow_create(preset)
    return cv2.DISOpticalFlow.create(preset)


def _fft_lspiv_pair(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    win_size: int = 32,
    step: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Large-Scale PIV via 2D FFT normalized cross-correlation with parabolic sub-pixel fit."""
    h, w = prev_gray.shape[:2]
    f0 = prev_gray.astype(np.float32)
    f1 = curr_gray.astype(np.float32)

    ys = list(range(0, max(1, h - win_size + 1), step))
    xs = list(range(0, max(1, w - win_size + 1), step))
    if not ys or not xs:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)

    grid_u = np.zeros((len(ys), len(xs)), dtype=np.float32)
    grid_v = np.zeros((len(ys), len(xs)), dtype=np.float32)
    half = win_size // 2
    max_shift = win_size // 2 - 2

    hann1d = np.hanning(win_size).astype(np.float32)
    hann2d = np.outer(hann1d, hann1d)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            p0 = f0[y : y + win_size, x : x + win_size]
            p1 = f1[y : y + win_size, x : x + win_size]
            p0 = (p0 - np.mean(p0)) * hann2d
            p1 = (p1 - np.mean(p1)) * hann2d
            denom = float(np.linalg.norm(p0) * np.linalg.norm(p1))
            if denom < 1e-3:
                continue

            F0 = np.fft.rfft2(p0)
            F1 = np.fft.rfft2(p1)
            corr = np.fft.irfft2(F1 * np.conj(F0), s=(win_size, win_size))
            corr = np.fft.fftshift(corr)

            py_max, px_max = divmod(int(np.argmax(corr)), win_size)
            dx_sub = 0.0
            dy_sub = 0.0
            if 0 < px_max < win_size - 1:
                c_l, c_c, c_r = corr[py_max, px_max - 1], corr[py_max, px_max], corr[py_max, px_max + 1]
                d = 2.0 * (c_l - 2.0 * c_c + c_r)
                if abs(d) > 1e-6:
                    dx_sub = np.clip((c_l - c_r) / d, -0.5, 0.5)
            if 0 < py_max < win_size - 1:
                c_u, c_c, c_d = corr[py_max - 1, px_max], corr[py_max, px_max], corr[py_max + 1, px_max]
                d = 2.0 * (c_u - 2.0 * c_c + c_d)
                if abs(d) > 1e-6:
                    dy_sub = np.clip((c_u - c_d) / d, -0.5, 0.5)

            du = float(px_max - half + dx_sub)
            dv = float(py_max - half + dy_sub)
            if abs(du) <= max_shift and abs(dv) <= max_shift:
                grid_u[iy, ix] = du
                grid_v[iy, ix] = dv

    u_full = cv2.resize(grid_u, (w, h), interpolation=cv2.INTER_CUBIC)
    v_full = cv2.resize(grid_v, (w, h), interpolation=cv2.INTER_CUBIC)
    return u_full.astype(np.float32), v_full.astype(np.float32)


def estimate_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    method: str = "dis_medium",
    dis_instance=None,
    neuflow_instance=None,
    raft_instance=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate dense optical flow (dx, dy in pixels/frame) between two frames."""
    if method == "farneback":
        p0 = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY) if prev_gray.ndim == 3 else prev_gray
        p1 = cv2.cvtColor(curr_gray, cv2.COLOR_BGR2GRAY) if curr_gray.ndim == 3 else curr_gray
        flow = cv2.calcOpticalFlowFarneback(
            p0,
            p1,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        return flow[:, :, 0], flow[:, :, 1]

    if method in ("dis_fast", "dis_medium"):
        p0 = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY) if prev_gray.ndim == 3 else prev_gray
        p1 = cv2.cvtColor(curr_gray, cv2.COLOR_BGR2GRAY) if curr_gray.ndim == 3 else curr_gray
        if dis_instance is None:
            preset = cv2.DISOPTICAL_FLOW_PRESET_FAST if method == "dis_fast" else cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
            dis_instance = _create_dis(preset)
        flow = dis_instance.calc(p0, p1, None)
        return flow[:, :, 0], flow[:, :, 1]

    if method == "fft_lspiv":
        p0 = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY) if prev_gray.ndim == 3 else prev_gray
        p1 = cv2.cvtColor(curr_gray, cv2.COLOR_BGR2GRAY) if curr_gray.ndim == 3 else curr_gray
        return _fft_lspiv_pair(p0, p1)

    if method == "neuflow_v2":
        if neuflow_instance is None:
            from .dl_models import get_model_pool
            neuflow_instance = get_model_pool().get_neuflow()
        return neuflow_instance.estimate(prev_gray, curr_gray)

    if method == "raft":
        if raft_instance is None:
            from .dl_models import get_model_pool
            raft_instance = get_model_pool().get_raft()
        return raft_instance.estimate(prev_gray, curr_gray)

    raise ValueError(f"Unknown optical flow method: {method}")


def select_adaptive_stride(
    frames: list[np.ndarray],
    water_mask: np.ndarray | None = None,
    candidates: tuple[int, ...] = (1, 2, 4, 8),
    target_disp_px: tuple[float, float] = (0.75, 5.0),
    max_fb_ratio: float = 0.35,
) -> int:
    """FB-consistency-gated adaptive frame stride selector (TRiVIA 2.1 principle).

    Picks the smallest stride ``s`` in ``candidates`` whose median water displacement lands
    in ``target_disp_px`` while maintaining forward-backward consistency ``fb_ratio <= max_fb_ratio``.
    """
    n_frames = len(frames)
    if n_frames < 3:
        return 1

    dis = _create_dis(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    h, w = frames[0].shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if water_mask is not None and water_mask.shape[:2] == (h, w) and np.any(water_mask):
        mask = water_mask.astype(bool)
    else:
        mask = np.ones((h, w), dtype=bool)

    g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY) if frames[0].ndim == 3 else frames[0]

    best_stride = 1
    best_score = -1e9
    lo_px, hi_px = float(target_disp_px[0]), float(target_disp_px[1])
    mid_px = 0.5 * (lo_px + hi_px)

    for s in candidates:
        if s < 1 or s >= n_frames:
            continue
        gs = cv2.cvtColor(frames[s], cv2.COLOR_BGR2GRAY) if frames[s].ndim == 3 else frames[s]
        fw = dis.calc(g0, gs, None)
        bw = dis.calc(gs, g0, None)
        u_fw, v_fw = fw[:, :, 0], fw[:, :, 1]
        u_bw, v_bw = bw[:, :, 0], bw[:, :, 1]

        mx = np.clip(xx + u_fw, 0.0, float(w - 1))
        my = np.clip(yy + v_fw, 0.0, float(h - 1))
        u_bw_w = cv2.remap(u_bw, mx, my, cv2.INTER_LINEAR)
        v_bw_w = cv2.remap(v_bw, mx, my, cv2.INTER_LINEAR)

        disp = np.hypot(u_fw, v_fw)
        fb_err = np.hypot(u_fw + u_bw_w, v_fw + v_bw_w)

        med_disp = float(np.median(disp[mask]))
        med_fb = float(np.median(fb_err[mask]))
        fb_ratio = med_fb / max(med_disp, 0.25)

        if lo_px <= med_disp <= hi_px and fb_ratio <= max_fb_ratio:
            return int(s)

        # Fallback scoring if no stride hits the exact sweet spot
        if fb_ratio <= max_fb_ratio * 1.25:
            score = -abs(med_disp - mid_px) - 2.5 * fb_ratio
            if score > best_score:
                best_score = score
                best_stride = int(s)

    return int(best_stride)


def compute_temporal_qc_weights(
    u_stack: np.ndarray,
    v_stack: np.ndarray,
    max_ang_std_rad: float = 0.30,
    max_mag_cv: float = 0.25,
) -> dict[str, np.ndarray]:
    """WRAFT 2026 temporal quality control: circular directional std (<0.30 rad) & magnitude CV (<0.25)."""
    u_s = np.asarray(u_stack, dtype=np.float32)
    v_s = np.asarray(v_stack, dtype=np.float32)
    mag = np.hypot(u_s, v_s)
    safe_mag = np.maximum(mag, 1e-6)

    cos_m = np.mean(u_s / safe_mag, axis=0)
    sin_m = np.mean(v_s / safe_mag, axis=0)
    R = np.clip(np.hypot(cos_m, sin_m), 1e-6, 1.0)
    ang_std = np.sqrt(np.maximum(0.0, -2.0 * np.log(R))).astype(np.float32)

    mean_mag = np.mean(mag, axis=0)
    std_mag = np.std(mag, axis=0)
    mag_cv = (std_mag / np.maximum(mean_mag, 1e-3)).astype(np.float32)

    w_ang = np.exp(-0.5 * (ang_std / max(max_ang_std_rad, 1e-3)) ** 2)
    w_cv = np.exp(-0.5 * (mag_cv / max(max_mag_cv, 1e-3)) ** 2)
    weights = np.clip(w_ang * w_cv, 0.0, 1.0).astype(np.float32)
    qc_mask = (ang_std < float(max_ang_std_rad)) & (mag_cv < float(max_mag_cv))

    return {
        "weights": weights,
        "qc_mask": qc_mask,
        "ang_std_rad": ang_std,
        "mag_cv": mag_cv,
    }


def compute_mean_velocity_field(
    frames: list[np.ndarray],
    method: str = "dis_medium",
    fps: float = 30.0,
    meters_per_pixel: float = 0.01,
    use_glare_filter: bool = True,
    use_stabilization: bool = False,
    max_pairs: int = 28,
    stride: int | str = 1,
    static_mask: np.ndarray | None = None,
    estimator_instance=None,
    model_pool=None,
    return_temporal_qc: bool = False,
) -> dict[str, object]:
    """Compute temporally averaged 2D surface velocity (m/s) and CPU throughput (FPS)."""
    if len(frames) < 2:
        raise ValueError("Need at least 2 frames to estimate surface velocity.")

    t0 = time.perf_counter()

    # Single-hop anchor stabilization BEFORE preprocessing (works on 3-ch BGR and 2D gray)
    work_frames = stabilize_sequence(frames, static_mask=static_mask) if use_stabilization else frames

    if stride == "auto":
        water_mask = (~static_mask) if static_mask is not None else None
        stride_used = select_adaptive_stride(work_frames, water_mask=water_mask)
    else:
        stride_used = max(1, int(stride))
        if stride_used >= len(work_frames):
            stride_used = 1

    dis_inst = None
    neuflow_inst = None
    raft_inst = None
    if method == "dis_fast":
        dis_inst = estimator_instance or _create_dis(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    elif method == "dis_medium":
        dis_inst = estimator_instance or _create_dis(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    elif method == "neuflow_v2":
        if estimator_instance is not None:
            neuflow_inst = estimator_instance
        else:
            from .dl_models import get_model_pool
            pool = model_pool if model_pool is not None else get_model_pool()
            neuflow_inst = pool.get_neuflow()
    elif method == "raft":
        if estimator_instance is not None:
            raft_inst = estimator_instance
        else:
            from .dl_models import get_model_pool
            pool = model_pool if model_pool is not None else get_model_pool()
            raft_inst = pool.get_raft()

    non_overlap = [(i, i + stride_used) for i in range(0, len(work_frames) - stride_used, stride_used)]
    if len(non_overlap) >= min(max_pairs, 4):
        pair_indices = non_overlap
    else:
        pair_indices = [(i, i + stride_used) for i in range(0, len(work_frames) - stride_used)]
    if len(pair_indices) > max_pairs:
        # Uniformly sample pairs across the clip if more than max_pairs exist
        sel = np.linspace(0, len(pair_indices) - 1, max_pairs).round().astype(int)
        pair_indices = [pair_indices[k] for k in sel]
    n_pairs = len(pair_indices)

    h, w = work_frames[0].shape[:2]
    acc_u = np.zeros((h, w), dtype=np.float64)
    acc_v = np.zeros((h, w), dtype=np.float64)
    collect_qc = bool(return_temporal_qc and n_pairs >= 2)
    u_hist: list[np.ndarray] = []
    v_hist: list[np.ndarray] = []

    is_dl_rgb = method in ("neuflow_v2", "raft")

    def prep(frame: np.ndarray) -> np.ndarray:
        if is_dl_rgb:
            if use_glare_filter:
                return suppress_glare_bgr(frame) if frame.ndim == 3 else suppress_glare(frame)
            return frame
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return suppress_glare(g) if use_glare_filter else g

    prep_cache: dict[int, np.ndarray] = {}
    for idx0, idx1 in pair_indices:
        if idx0 not in prep_cache:
            prep_cache[idx0] = prep(work_frames[idx0])
        if idx1 not in prep_cache:
            prep_cache[idx1] = prep(work_frames[idx1])
        u_px, v_px = estimate_flow(
            prep_cache[idx0],
            prep_cache[idx1],
            method=method,
            dis_instance=dis_inst,
            neuflow_instance=neuflow_inst,
            raft_instance=raft_inst,
        )
        u_step = u_px / float(stride_used)
        v_step = v_px / float(stride_used)
        acc_u += u_step
        acc_v += v_step
        if collect_qc:
            u_hist.append(u_step.astype(np.float32))
            v_hist.append(v_step.astype(np.float32))

    elapsed = max(time.perf_counter() - t0, 1e-6)
    scale_ms = float(fps) * float(meters_per_pixel)
    u_ms = (acc_u / n_pairs) * scale_ms
    v_ms = (acc_v / n_pairs) * scale_ms

    out: dict[str, object] = {
        "u_ms": u_ms.astype(np.float32),
        "v_ms": v_ms.astype(np.float32),
        "pairs_processed": n_pairs,
        "stride_used": int(stride_used),
        "elapsed_s": round(elapsed, 4),
        "cpu_fps": round(n_pairs / elapsed, 2),
    }
    if collect_qc:
        qc_res = compute_temporal_qc_weights(np.stack(u_hist, axis=0), np.stack(v_hist, axis=0))
        if static_mask is not None and static_mask.shape[:2] == (h, w) and np.any(~static_mask):
            qc_eval_mask = ~static_mask
        else:
            qc_eval_mask = np.ones((h, w), dtype=bool)
        out["temporal_qc"] = qc_res
        out["qc_pass_pct"] = round(100.0 * float(np.mean(qc_res["qc_mask"][qc_eval_mask])), 1)
    return out
