"""Pure NumPy/OpenCV feature builders for HydroNet v6 and v7 (zero PyTorch dependency)."""

from __future__ import annotations

import cv2
import numpy as np


def compute_v6_features(
    u_fast_px: np.ndarray,
    v_fast_px: np.ndarray,
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
) -> np.ndarray:
    """Build the 8-channel physics-informed input tensor (8, H, W) shared by training & ONNX inference."""
    h, w = u_fast_px.shape[:2]
    g0_u8 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame
    g1_u8 = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if curr_frame.ndim == 3 else curr_frame
    if g0_u8.shape[:2] != (h, w):
        g0_u8 = cv2.resize(g0_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    if g1_u8.shape[:2] != (h, w):
        g1_u8 = cv2.resize(g1_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    g0 = g0_u8.astype(np.float32) / 255.0
    g1 = g1_u8.astype(np.float32) / 255.0
    dg = g1 - g0

    u_f = u_fast_px.astype(np.float32)
    v_f = v_fast_px.astype(np.float32)

    # Photometric warping residual: g1(x + u_fast, y + v_fast) - g0(x, y)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = np.clip(xx + u_f, 0.0, float(w - 1))
    my = np.clip(yy + v_f, 0.0, float(h - 1))
    g1_warp = cv2.remap(g1, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warp_err = g1_warp - g0

    # Normalized spatial brightness gradients (Lucas-Kanade linearized constancy terms)
    gx = cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3) * 0.25

    return np.stack([u_f, v_f, g0, g1, dg, warp_err, gx, gy], axis=0).astype(np.float32)


def compute_v7_input(
    u_init_px: np.ndarray,
    v_init_px: np.ndarray,
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
) -> np.ndarray:
    """Build the compact 4-channel FP32 input tensor (4, H, W) = [u_px, v_px, g0_norm, g1_norm]."""
    h, w = u_init_px.shape[:2]
    g0_u8 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame
    g1_u8 = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if curr_frame.ndim == 3 else curr_frame
    if g0_u8.shape[:2] != (h, w):
        g0_u8 = cv2.resize(g0_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    if g1_u8.shape[:2] != (h, w):
        g1_u8 = cv2.resize(g1_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    g0 = g0_u8.astype(np.float32) / 255.0
    g1 = g1_u8.astype(np.float32) / 255.0
    return np.stack(
        [u_init_px.astype(np.float32), v_init_px.astype(np.float32), g0, g1],
        axis=0,
    ).astype(np.float32)
