"""Unit tests for HydroNet physics-informed neural network and ONNX inference."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))


def test_hydronet_forward_and_physics_loss():
    import torch
    from hydrocast.hydronet import HydroNet, physics_informed_loss

    model = HydroNet(base_ch=16)
    x = torch.randn(2, 4, 64, 64)
    x[:, 3] = 0.0
    x[:, 3, 20:30, 20:30] = 1.0
    obs = x[:, 3] > 0.5
    target = torch.rand(2, 3, 64, 64)

    pred = model(x)
    assert pred.shape == (2, 3, 64, 64)
    # Obstacles must remain zeroed out
    assert torch.allclose(pred[:, :, 20:30, 20:30], torch.zeros_like(pred[:, :, 20:30, 20:30]))

    loss, stats = physics_informed_loss(pred, target, obs)
    assert float(loss.item()) > 0.0
    assert "div_res" in stats


def test_hydronet_onnx_refiner_if_exported():
    onnx_path = pathlib.Path(__file__).resolve().parents[1] / "edge_model" / "hydronet.onnx"
    if not onnx_path.exists():
        return
    from hydrocast.hydronet_infer import HydroNetONNXRefiner

    refiner = HydroNetONNXRefiner(onnx_path)
    u = np.ones((120, 180), dtype=np.float32) * 0.8
    v = np.zeros((120, 180), dtype=np.float32)
    gray = np.full((120, 180), 128, dtype=np.uint8)
    obs = np.zeros((120, 180), dtype=bool)
    u_r, v_r, hsi = refiner.refine(u, v, gray, obs)
    assert u_r.shape == (120, 180)
    assert v_r.shape == (120, 180)
    assert float(np.min(hsi)) >= 0.0 and float(np.max(hsi)) <= 100.0
