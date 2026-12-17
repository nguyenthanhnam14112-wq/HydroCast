"""Pure ONNXRuntime CPU inference wrappers for HydroNet v2, v3, v4, v5, and v6."""

from __future__ import annotations

import pathlib
import cv2
import numpy as np
import onnxruntime as ort

from .hydronet_v6 import compute_v6_features


class HydroNetONNXRefiner:
    """Refines noisy optical flow (u, v) and predicts HSI via exported edge_model/hydronet.onnx."""

    def __init__(self, onnx_path: str | pathlib.Path) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def refine(
        self,
        u_ms: np.ndarray,
        v_ms: np.ndarray,
        frame_bgr_or_gray: np.ndarray,
        obstacle_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = u_ms.shape[:2]
        pad_h = (4 - (h % 4)) % 4
        pad_w = (4 - (w % 4)) % 4

        gray = cv2.cvtColor(frame_bgr_or_gray, cv2.COLOR_BGR2GRAY) if frame_bgr_or_gray.ndim == 3 else frame_bgr_or_gray
        gray_norm = gray.astype(np.float32) / 255.0
        obs = obstacle_mask.astype(np.float32) if obstacle_mask is not None else np.zeros((h, w), dtype=np.float32)

        x = np.stack([u_ms.astype(np.float32), v_ms.astype(np.float32), gray_norm, obs], axis=0)
        if pad_h > 0 or pad_w > 0:
            x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        x_batch = x[None, :, :, :]

        out = self.session.run(None, {self.input_name: x_batch})[0][0]
        u_ref = out[0, :h, :w].astype(np.float32)
        v_ref = out[1, :h, :w].astype(np.float32)
        hsi_pred = (out[2, :h, :w] * 100.0).astype(np.float32)
        return u_ref, v_ref, hsi_pred


class HydroNetV3ONNXRefiner:
    """Domain-invariant pixel-space ONNX refiner (GroupNorm HydroNet v3) returning (u_ms, v_ms, conf)."""

    def __init__(self, onnx_path: str | pathlib.Path) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def refine(
        self,
        u_ms: np.ndarray,
        v_ms: np.ndarray,
        frame_bgr_or_gray: np.ndarray,
        obstacle_mask: np.ndarray | None = None,
        fps: float = 30.0,
        meters_per_pixel: float = 0.015,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = u_ms.shape[:2]
        pad_h = (4 - (h % 4)) % 4
        pad_w = (4 - (w % 4)) % 4

        scale_ms = max(float(fps) * float(meters_per_pixel), 1e-6)
        u_px = u_ms.astype(np.float32) / scale_ms
        v_px = v_ms.astype(np.float32) / scale_ms

        gray = cv2.cvtColor(frame_bgr_or_gray, cv2.COLOR_BGR2GRAY) if frame_bgr_or_gray.ndim == 3 else frame_bgr_or_gray
        gray_norm = gray.astype(np.float32) / 255.0
        obs = obstacle_mask.astype(np.float32) if obstacle_mask is not None else np.zeros((h, w), dtype=np.float32)

        x = np.stack([u_px, v_px, gray_norm, obs], axis=0)
        if pad_h > 0 or pad_w > 0:
            x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        x_batch = x[None, :, :, :]

        out = self.session.run(None, {self.input_name: x_batch})[0][0]
        u_ref_ms = (out[0, :h, :w] * scale_ms).astype(np.float32)
        v_ref_ms = (out[1, :h, :w] * scale_ms).astype(np.float32)
        conf_map = np.clip(out[2, :h, :w], 0.0, 1.0).astype(np.float32)
        return u_ref_ms, v_ref_ms, conf_map


class HydroNetV4ONNXRefiner:
    """6-channel two-frame Depthwise-Separable ONNX refiner (FP32 or INT8)."""

    def __init__(self, onnx_path: str | pathlib.Path) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def refine(
        self,
        u_ms: np.ndarray,
        v_ms: np.ndarray,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        obstacle_mask: np.ndarray | None = None,
        fps: float = 30.0,
        meters_per_pixel: float = 0.015,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = u_ms.shape[:2]
        pad_h = (4 - (h % 4)) % 4
        pad_w = (4 - (w % 4)) % 4

        scale_ms = max(float(fps) * float(meters_per_pixel), 1e-6)
        u_px = u_ms.astype(np.float32) / scale_ms
        v_px = v_ms.astype(np.float32) / scale_ms

        g0 = (cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame).astype(np.float32) / 255.0
        g1 = (cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if curr_frame.ndim == 3 else curr_frame).astype(np.float32) / 255.0
        dg = g1 - g0
        obs = obstacle_mask.astype(np.float32) if obstacle_mask is not None else np.zeros((h, w), dtype=np.float32)

        x = np.stack([u_px, v_px, g0, g1, dg, obs], axis=0)
        if pad_h > 0 or pad_w > 0:
            x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        x_batch = np.ascontiguousarray(x[None, :, :, :])

        out = self.session.run(None, {self.input_name: x_batch})[0][0]
        u_ref_ms = (out[0, :h, :w] * scale_ms).astype(np.float32)
        v_ref_ms = (out[1, :h, :w] * scale_ms).astype(np.float32)
        conf_map = np.clip(out[2, :h, :w], 0.0, 1.0).astype(np.float32)
        return u_ref_ms, v_ref_ms, conf_map


class HydroNetV5ONNXRefiner:
    """Scale-invariant 6-channel ONNX refiner running on canonical 256x160 grid."""

    CANON_W = 256
    CANON_H = 160

    def __init__(self, onnx_path: str | pathlib.Path) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def refine(
        self,
        u_ms: np.ndarray,
        v_ms: np.ndarray,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        fps: float = 30.0,
        meters_per_pixel: float = 0.015,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = u_ms.shape[:2]
        scale_ms = max(float(fps) * float(meters_per_pixel), 1e-6)
        u_px = u_ms.astype(np.float32) / scale_ms
        v_px = v_ms.astype(np.float32) / scale_ms

        cw, ch = self.CANON_W, self.CANON_H
        u_c = cv2.resize(u_px, (cw, ch), interpolation=cv2.INTER_LINEAR) * (float(cw) / w)
        v_c = cv2.resize(v_px, (cw, ch), interpolation=cv2.INTER_LINEAR) * (float(ch) / h)

        g0_full = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame
        g1_full = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if curr_frame.ndim == 3 else curr_frame
        g0 = cv2.resize(g0_full, (cw, ch), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        g1 = cv2.resize(g1_full, (cw, ch), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        dg = g1 - g0
        act = cv2.GaussianBlur(np.abs(dg), (0, 0), 2.5)
        if float(np.max(act)) > 1e-6:
            act = act / float(np.max(act))

        x_batch = np.ascontiguousarray(np.stack([u_c, v_c, g0, g1, dg, act], axis=0)[None, :, :, :].astype(np.float32))
        out = self.session.run(None, {self.input_name: x_batch})[0][0]

        u_ref_px = cv2.resize(out[0], (w, h), interpolation=cv2.INTER_LINEAR) * (float(w) / cw)
        v_ref_px = cv2.resize(out[1], (w, h), interpolation=cv2.INTER_LINEAR) * (float(h) / ch)
        conf_map = np.clip(cv2.resize(out[2], (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)
        return (u_ref_px * scale_ms).astype(np.float32), (v_ref_px * scale_ms).astype(np.float32), conf_map


class HydroNetV6ONNXRefiner:
    """Native-resolution 8-channel physics-informed ONNX refiner (padded to multiple of 8)."""

    def __init__(self, onnx_path: str | pathlib.Path) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def refine(
        self,
        u_ms: np.ndarray,
        v_ms: np.ndarray,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        fps: float = 30.0,
        meters_per_pixel: float = 0.015,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = u_ms.shape[:2]
        pad_h = (8 - (h % 8)) % 8
        pad_w = (8 - (w % 8)) % 8

        scale_ms = max(float(fps) * float(meters_per_pixel), 1e-6)
        u_px = u_ms.astype(np.float32) / scale_ms
        v_px = v_ms.astype(np.float32) / scale_ms

        x = compute_v6_features(u_px, v_px, prev_frame, curr_frame)
        if pad_h > 0 or pad_w > 0:
            x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        x_batch = np.ascontiguousarray(x[None, :, :, :].astype(np.float32))

        out = self.session.run(None, {self.input_name: x_batch})[0][0]
        u_ref_ms = (out[0, :h, :w] * scale_ms).astype(np.float32)
        v_ref_ms = (out[1, :h, :w] * scale_ms).astype(np.float32)
        conf_map = np.clip(out[2, :h, :w], 0.0, 1.0).astype(np.float32)
        return u_ref_ms, v_ref_ms, conf_map

    def refine_sequence(
        self,
        frames: list[np.ndarray],
        base_method: str = "dis_medium",
        fps: float = 30.0,
        meters_per_pixel: float = 0.015,
        use_glare_filter: bool = False,
        use_stabilization: bool = False,
        max_pairs: int = 12,
    ) -> dict[str, object]:
        """Run per-pair optical flow + HydroNet v6 refinement so warp_err matches each frame pair."""
        import time
        from .optical_flow import estimate_flow
        from .preprocess import stabilize_frame_pair, suppress_glare

        if len(frames) < 2:
            raise ValueError("Need at least 2 frames for refine_sequence.")

        n_pairs = min(len(frames) - 1, max_pairs)
        h, w = frames[0].shape[:2]
        acc_u = np.zeros((h, w), dtype=np.float64)
        acc_v = np.zeros((h, w), dtype=np.float64)
        acc_c = np.zeros((h, w), dtype=np.float64)
        scale_ms = max(float(fps) * float(meters_per_pixel), 1e-6)

        def _prep(fr: np.ndarray) -> np.ndarray:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
            return suppress_glare(g) if use_glare_filter else g

        t0 = time.perf_counter()
        prev_g = _prep(frames[0])
        for i in range(n_pairs):
            curr_g = _prep(frames[i + 1])
            if use_stabilization:
                curr_g = stabilize_frame_pair(prev_g, curr_g)
            u_px, v_px = estimate_flow(prev_g, curr_g, method=base_method)
            ur_ms, vr_ms, cm = self.refine(
                u_px * scale_ms,
                v_px * scale_ms,
                prev_g,
                curr_g,
                fps=fps,
                meters_per_pixel=meters_per_pixel,
            )
            acc_u += ur_ms
            acc_v += vr_ms
            acc_c += cm
            prev_g = curr_g

        dt = max(time.perf_counter() - t0, 1e-6)
        return {
            "u_ms": (acc_u / n_pairs).astype(np.float32),
            "v_ms": (acc_v / n_pairs).astype(np.float32),
            "conf_map": (acc_c / n_pairs).astype(np.float32),
            "pairs_processed": n_pairs,
            "cpu_fps": round(n_pairs / dt, 2),
        }

