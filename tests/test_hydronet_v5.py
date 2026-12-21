"""Unit tests for HydroNet v5 (scale-invariant 6-channel DS-PINN & ONNX refiner)."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))


def test_hydronet_v5_forward_and_res_scale():
    import torch
    from hydrocast.hydronet_v5 import HydroNetV5

    model = HydroNetV5(base_ch=24)
    x = torch.randn(2, 6, 160, 256)
    pred = model(x)
    assert pred.shape == (2, 3, 160, 256)
    assert float(pred[:, 2].detach().min()) >= 0.0 and float(pred[:, 2].detach().max()) <= 1.0


def test_hydronet_v5_onnx_scale_invariant():
    onnx_path = pathlib.Path(__file__).resolve().parents[1] / "edge_model" / "hydronet_v5.onnx"
    if not onnx_path.exists():
        return
    from hydrocast.hydronet_infer import HydroNetV5ONNXRefiner

    ref = HydroNetV5ONNXRefiner(onnx_path)
    # Test on arbitrary resolution (e.g., 480x270) — must resize cleanly to 256x160 and back
    u = np.ones((270, 480), dtype=np.float32) * 1.1
    v = np.zeros((270, 480), dtype=np.float32)
    f0 = np.full((270, 480, 3), 120, dtype=np.uint8)
    f1 = np.full((270, 480, 3), 124, dtype=np.uint8)
    ur, vr, conf = ref.refine(u, v, f0, f1, fps=30.0, meters_per_pixel=0.015)
    assert ur.shape == (270, 480)
    assert vr.shape == (270, 480)
    assert float(np.min(conf)) >= 0.0 and float(np.max(conf)) <= 1.0
