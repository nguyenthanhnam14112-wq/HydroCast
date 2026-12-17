"""Pretrained Deep Learning ONNX wrappers: NeuFlow v2 (Optical Flow) & eWaSR-Lite (Water Segmentation)."""

from __future__ import annotations

import pathlib
import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_NEUFLOW_PATH = ROOT / "data" / "models" / "neuflow_mixed.onnx"
DEFAULT_RAFT_PATH = ROOT / "data" / "models" / "raft.onnx"
DEFAULT_EWASR_PATH = ROOT / "data" / "models" / "ewasr_lite_mastr1325_384x512.onnx"


class NeuFlowV2Estimator:
    """Deep Optical Flow estimator using NeuFlow v2 ONNX (432x768 RGB in [0, 1])."""

    def __init__(self, onnx_path: str | pathlib.Path = DEFAULT_NEUFLOW_PATH) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"NeuFlow v2 ONNX not found at {self.onnx_path}. Run core/experiments/00b_download_dl_models.py."
            )
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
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
    """Deep water/obstacle/sky semantic segmentation using eWaSR-Lite ONNX (MaSTr1325)."""

    def __init__(self, onnx_path: str | pathlib.Path = DEFAULT_EWASR_PATH) -> None:
        self.onnx_path = pathlib.Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"eWaSR-Lite ONNX not found at {self.onnx_path}. Run core/experiments/00b_download_dl_models.py."
            )
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.in_name = inp.name
        shape = inp.shape
        self.model_h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 384
        self.model_w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 512

    def segment(self, frame_bgr: np.ndarray) -> dict[str, np.ndarray]:
        """Return boolean masks: water_mask, obstacle_mask, sky_mask at input resolution."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.model_w, self.model_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normed = (resized - mean) / std
        x = np.ascontiguousarray(np.transpose(normed, (2, 0, 1))[None, :, :, :])

        logits = self.session.run(None, {self.in_name: x})[0][0]  # (3, 96, 128)
        cls_small = np.argmax(logits, axis=0).astype(np.uint8)
        cls_full = cv2.resize(cls_small, (w, h), interpolation=cv2.INTER_NEAREST)

        # MaSTr1325 class indices: 0 = obstacle/environment, 1 = water, 2 = sky
        return {
            "obstacle_mask": cls_full == 0,
            "water_mask": cls_full == 1,
            "sky_mask": cls_full == 2,
            "class_map": cls_full,
        }


class RaftONNXEstimator:
    """Deep Optical Flow estimator using OpenCV Zoo RAFT FP32 ONNX (360x480 RGB in [0, 255])."""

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
        self.model_h = 360
        self.model_w = 480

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
