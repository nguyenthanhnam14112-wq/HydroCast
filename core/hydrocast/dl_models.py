"""Pretrained Deep Learning ONNX wrappers, nadir water segmentation, and thread-safe session pool."""

from __future__ import annotations

import pathlib
import threading
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_NEUFLOW_PATH = ROOT / "data" / "models" / "neuflow_mixed.onnx"
DEFAULT_RAFT_PATH = ROOT / "data" / "models" / "raft.onnx"
DEFAULT_EWASR_PATH = ROOT / "data" / "models" / "ewasr_lite_mastr1325_384x512.onnx"
DEFAULT_HYDRONET_V7_PATH = ROOT / "edge_model" / "hydronet_v7.onnx"
DEFAULT_HYDRONET_V6_PATH = ROOT / "edge_model" / "hydronet_v6.onnx"


def segment_nadir_water(
    frames: list[np.ndarray],
    veg_exg_thresh: float = 0.08,
) -> dict[str, np.ndarray]:
    """Nadir UAV water segmentation combining Excess Green vegetation exclusion + temporal motion variance.

    Preserves dry mid-channel islands (no aggressive hole-filling) while rejecting terrestrial banks
    and riparian vegetation where maritime horizon-trained eWaSR collapses.
    """
    if not frames:
        raise ValueError("segment_nadir_water requires at least 1 frame.")

    ref = frames[0]
    h, w = ref.shape[:2]
    if ref.ndim == 3:
        bgr = ref.astype(np.float32) / 255.0
        b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
        exg = 2.0 * g - r - b
        veg_mask = exg > float(veg_exg_thresh)
    else:
        veg_mask = np.zeros((h, w), dtype=bool)

    if len(frames) >= 3:
        grays = [
            (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f).astype(np.float32)
            for f in frames[: min(24, len(frames))]
        ]
        t_std = np.std(np.stack(grays, axis=0), axis=0)
        p75 = float(np.percentile(t_std, 75))
        motion_thresh = max(1.2, 0.25 * p75)
        moving_mask = t_std >= motion_thresh
    else:
        moving_mask = np.ones((h, w), dtype=bool)

    raw_water = (moving_mask & (~veg_mask)).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(raw_water, cv2.MORPH_OPEN, k_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)

    # Keep significant moving water seed components (>= 1% of frame area)
    min_area = max(64, int(0.01 * h * w))
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    seed_mask = np.zeros((h, w), dtype=bool)
    for lbl in range(1, num_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            seed_mask |= labels == lbl

    # Fallback if scene is ultra-low-contrast and motion threshold rejected everything
    if not np.any(seed_mask):
        seed_mask = ~veg_mask

    # Expand moving turbulent core to full wetted non-vegetation channel via CIE-LAB color similarity
    if ref.ndim == 3 and np.any(seed_mask):
        lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
        seed_lab = lab[seed_mask]
        med_lab = np.median(seed_lab, axis=0)
        mad_lab = float(np.median(np.linalg.norm(seed_lab - med_lab, axis=1)))
        lab_dist = np.linalg.norm(lab - med_lab, axis=2)
        color_ok = lab_dist <= max(32.0, 2.8 * mad_lab)

        water_cand = (((~veg_mask) & color_ok) | seed_mask).astype(np.uint8)
        k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        water_cand = cv2.morphologyEx(water_cand, cv2.MORPH_OPEN, k_small)
        num_c, lbl_c, _, _ = cv2.connectedComponentsWithStats(water_cand, connectivity=8)
        water_mask = np.zeros((h, w), dtype=bool)
        for lbl in range(1, num_c):
            comp = lbl_c == lbl
            if np.any(comp & seed_mask):
                water_mask |= comp
        if not np.any(water_mask):
            water_mask = seed_mask
    else:
        water_mask = seed_mask

    return {
        "water_mask": water_mask,
        "core_moving_mask": seed_mask,
        "obstacle_mask": ~water_mask,
        "sky_mask": np.zeros((h, w), dtype=bool),
        "veg_mask": veg_mask,
        "class_map": water_mask.astype(np.uint8),
    }


class NeuFlowV2Estimator:
    """Deep Optical Flow estimator using NeuFlow v2 ONNX (432x768 RGB in [0, 1])."""

    def __init__(self, onnx_path: str | pathlib.Path = DEFAULT_NEUFLOW_PATH) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"NeuFlow v2 ONNX not found at {self.onnx_path}. Run core/experiments/00b_download_dl_models.py."
            )
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        inps = self.session.get_inputs()
        self.in1_name = inps[0].name
        self.in2_name = inps[1].name
        shape = inps[0].shape
        self.model_h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 432
        self.model_w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 768

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.model_w, self.model_h), interpolation=cv2.INTER_LINEAR)
        arr = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[None, :, :, :]
        return np.ascontiguousarray(arr)

    def estimate(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = prev_frame.shape[:2]
        x1 = self._prep(prev_frame)
        x2 = self._prep(curr_frame)
        flow = self.session.run(None, {self.in1_name: x1, self.in2_name: x2})[0][0]
        u_m = cv2.resize(flow[0], (w, h), interpolation=cv2.INTER_LINEAR) * (float(w) / self.model_w)
        v_m = cv2.resize(flow[1], (w, h), interpolation=cv2.INTER_LINEAR) * (float(h) / self.model_h)
        return u_m.astype(np.float32), v_m.astype(np.float32)


class EWaSRWaterSegmenter:
    """Deep water/obstacle/sky semantic segmentation using eWaSR-Lite ONNX (MaSTr1325) + nadir guard."""

    def __init__(self, onnx_path: str | pathlib.Path = DEFAULT_EWASR_PATH) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"eWaSR-Lite ONNX not found at {self.onnx_path}. Run core/experiments/00b_download_dl_models.py."
            )
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.in_name = inp.name
        shape = inp.shape
        self.model_h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 384
        self.model_w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 512

    def segment(
        self,
        frame_bgr: np.ndarray,
        camera_view: str = "auto",
        frames_for_nadir: list[np.ndarray] | None = None,
    ) -> dict[str, object]:
        """Return boolean masks: water_mask, obstacle_mask, sky_mask, and nadir_guard_triggered."""
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        h, w = frame_bgr.shape[:2]

        if camera_view == "nadir" and frames_for_nadir is not None and len(frames_for_nadir) >= 1:
            nadir_res = segment_nadir_water(frames_for_nadir)
            nadir_res["nadir_guard_triggered"] = True
            return nadir_res

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.model_w, self.model_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normed = (resized - mean) / std
        x = np.ascontiguousarray(np.transpose(normed, (2, 0, 1))[None, :, :, :])

        logits = self.session.run(None, {self.in_name: x})[0][0]
        cls_small = np.argmax(logits, axis=0).astype(np.uint8)
        cls_full = cv2.resize(cls_small, (w, h), interpolation=cv2.INTER_NEAREST)

        obstacle_mask = cls_full == 0
        water_mask = cls_full == 1
        sky_mask = cls_full == 2
        nadir_guard_triggered = False

        # Maritime horizon collapse detector: top 35% has <5% water while bottom 50% has >30% water
        # AND top 35% shows active temporal water motion -> nadir UAV view where eWaSR hallucinates horizon.
        if camera_view == "auto" and frames_for_nadir is not None and len(frames_for_nadir) >= 3:
            top_h = max(1, int(0.35 * h))
            bot_y = int(0.50 * h)
            top_water_frac = float(np.mean(water_mask[:top_h, :]))
            bot_water_frac = float(np.mean(water_mask[bot_y:, :]))
            if top_water_frac < 0.05 and bot_water_frac > 0.30:
                grays = [
                    (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f)[:top_h, :].astype(np.float32)
                    for f in frames_for_nadir[: min(16, len(frames_for_nadir))]
                ]
                top_std = float(np.percentile(np.std(np.stack(grays, axis=0), axis=0), 75))
                if top_std > 2.0:
                    nadir_res = segment_nadir_water(frames_for_nadir)
                    nadir_res["nadir_guard_triggered"] = True
                    return nadir_res

        return {
            "obstacle_mask": obstacle_mask,
            "water_mask": water_mask,
            "sky_mask": sky_mask,
            "class_map": cls_full,
            "nadir_guard_triggered": nadir_guard_triggered,
        }


class RaftONNXEstimator:
    """Deep Optical Flow estimator using OpenCV Zoo RAFT FP32 ONNX (dynamic input shape)."""

    def __init__(self, onnx_path: str | pathlib.Path = DEFAULT_RAFT_PATH) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"RAFT ONNX not found at {self.onnx_path}.")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        inps = self.session.get_inputs()
        self.in1_name = inps[0].name
        self.in2_name = inps[1].name
        shape = inps[0].shape
        self.model_h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 360
        self.model_w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 480

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB) if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.model_w, self.model_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return np.ascontiguousarray(np.transpose(resized, (2, 0, 1))[None, :, :, :])

    def estimate(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = prev_frame.shape[:2]
        outs = self.session.run(None, {self.in1_name: self._prep(prev_frame), self.in2_name: self._prep(curr_frame)})
        flow = outs[-1][0]
        u_m = cv2.resize(flow[0], (w, h), interpolation=cv2.INTER_LINEAR) * (float(w) / self.model_w)
        v_m = cv2.resize(flow[1], (w, h), interpolation=cv2.INTER_LINEAR) * (float(h) / self.model_h)
        return u_m.astype(np.float32), v_m.astype(np.float32)


class ModelSessionPool:
    """Thread-safe singleton cache for ONNX model wrappers across requests and Streamlit reruns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], Any] = {}

    def get_neuflow(self, onnx_path: str | pathlib.Path = DEFAULT_NEUFLOW_PATH) -> NeuFlowV2Estimator:
        key = ("neuflow", str(pathlib.Path(onnx_path).resolve()))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = NeuFlowV2Estimator(onnx_path)
            return self._cache[key]

    def get_raft(self, onnx_path: str | pathlib.Path = DEFAULT_RAFT_PATH) -> RaftONNXEstimator:
        key = ("raft", str(pathlib.Path(onnx_path).resolve()))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = RaftONNXEstimator(onnx_path)
            return self._cache[key]

    def get_ewasr(self, onnx_path: str | pathlib.Path = DEFAULT_EWASR_PATH) -> EWaSRWaterSegmenter:
        key = ("ewasr", str(pathlib.Path(onnx_path).resolve()))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = EWaSRWaterSegmenter(onnx_path)
            return self._cache[key]

    def get_hydronet_v7(self, onnx_path: str | pathlib.Path = DEFAULT_HYDRONET_V7_PATH):
        from .hydronet_infer import HydroNetV7ONNXRefiner

        key = ("hydronet_v7", str(pathlib.Path(onnx_path).resolve()))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = HydroNetV7ONNXRefiner(onnx_path)
            return self._cache[key]

    def get_hydronet_v6(self, onnx_path: str | pathlib.Path = DEFAULT_HYDRONET_V6_PATH):
        from .hydronet_infer import HydroNetV6ONNXRefiner

        key = ("hydronet_v6", str(pathlib.Path(onnx_path).resolve()))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = HydroNetV6ONNXRefiner(onnx_path)
            return self._cache[key]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


_GLOBAL_POOL: ModelSessionPool | None = None
_GLOBAL_POOL_LOCK = threading.Lock()


def get_model_pool() -> ModelSessionPool:
    """Return the process-wide thread-safe ModelSessionPool singleton."""
    global _GLOBAL_POOL
    if _GLOBAL_POOL is None:
        with _GLOBAL_POOL_LOCK:
            if _GLOBAL_POOL is None:
                _GLOBAL_POOL = ModelSessionPool()
    return _GLOBAL_POOL
