"""CPU-friendly surface velocimetry estimators: Farneback, DIS, and FFT-LSPIV."""

from __future__ import annotations

import time
import cv2
import numpy as np

from .preprocess import stabilize_frame_pair, suppress_glare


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

    # Hann window reduces spectral leakage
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
            # Sub-pixel parabolic refinement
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
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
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
        if dis_instance is None:
            preset = cv2.DISOPTICAL_FLOW_PRESET_FAST if method == "dis_fast" else cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
            dis_instance = _create_dis(preset)
        flow = dis_instance.calc(prev_gray, curr_gray, None)
        return flow[:, :, 0], flow[:, :, 1]

    if method == "fft_lspiv":
        return _fft_lspiv_pair(prev_gray, curr_gray)

    if method == "neuflow_v2":
        if neuflow_instance is None:
            from .dl_models import NeuFlowV2Estimator
            neuflow_instance = NeuFlowV2Estimator()
        return neuflow_instance.estimate(prev_gray, curr_gray)

    if method == "raft":
        if raft_instance is None:
            from .dl_models import RaftONNXEstimator
            raft_instance = RaftONNXEstimator()
        return raft_instance.estimate(prev_gray, curr_gray)

    raise ValueError(f"Unknown optical flow method: {method}")


def compute_mean_velocity_field(
    frames: list[np.ndarray],
    method: str = "dis_medium",
    fps: float = 30.0,
    meters_per_pixel: float = 0.01,
    use_glare_filter: bool = True,
    use_stabilization: bool = False,
    max_pairs: int = 28,
) -> dict[str, object]:
    """Compute temporally averaged 2D surface velocity (m/s) and CPU throughput (FPS)."""
    if len(frames) < 2:
        raise ValueError("Need at least 2 frames to estimate surface velocity.")

    t0 = time.perf_counter()
    dis_inst = None
    neuflow_inst = None
    raft_inst = None
    if method == "dis_fast":
        dis_inst = _create_dis(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    elif method == "dis_medium":
        dis_inst = _create_dis(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    elif method == "neuflow_v2":
        from .dl_models import NeuFlowV2Estimator
        neuflow_inst = NeuFlowV2Estimator()
    elif method == "raft":
        from .dl_models import RaftONNXEstimator
        raft_inst = RaftONNXEstimator()

    n_pairs = min(len(frames) - 1, max_pairs)
    h, w = frames[0].shape[:2]
    acc_u = np.zeros((h, w), dtype=np.float64)
    acc_v = np.zeros((h, w), dtype=np.float64)

    def prep(frame: np.ndarray) -> np.ndarray:
        if method in ("neuflow_v2", "raft") and not use_glare_filter:
            return frame
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return suppress_glare(g) if use_glare_filter else g

    prev_g = prep(frames[0])
    for i in range(n_pairs):
        curr_g = prep(frames[i + 1])
        if use_stabilization and prev_g.ndim == 2 and curr_g.ndim == 2:
            curr_g = stabilize_frame_pair(prev_g, curr_g)
        u_px, v_px = estimate_flow(
            prev_g, curr_g, method=method, dis_instance=dis_inst,
            neuflow_instance=neuflow_inst, raft_instance=raft_inst,
        )
        acc_u += u_px
        acc_v += v_px
        prev_g = curr_g

    elapsed = max(time.perf_counter() - t0, 1e-6)
    scale_ms = float(fps) * float(meters_per_pixel)
    u_ms = (acc_u / n_pairs) * scale_ms
    v_ms = (acc_v / n_pairs) * scale_ms

    return {
        "u_ms": u_ms.astype(np.float32),
        "v_ms": v_ms.astype(np.float32),
        "pairs_processed": n_pairs,
        "elapsed_s": round(elapsed, 4),
        "cpu_fps": round(n_pairs / elapsed, 2),
    }
