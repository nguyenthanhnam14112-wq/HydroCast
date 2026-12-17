"""Unit tests for HydroNet v3 (GroupNorm, 360-deg rotation consistency, and ONNX inference)."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))


def test_hydronet_v3_forward_and_loss():
    import torch
    from hydrocast.hydronet_v3 import HydroNetV3, hydronet_v3_loss

    model = HydroNetV3(base_ch=16)
    x = torch.randn(2, 4, 64, 64)
    x[:, 3] = 0.0
    x[:, 3, 10:20, 10:20] = 1.0
    water = x[:, 3] < 0.5
    valid_lbl = water.clone()
    target_uv = torch.randn(2, 2, 64, 64)

    pred = model(x)
    assert pred.shape == (2, 3, 64, 64)
    assert torch.allclose(pred[:, :, 10:20, 10:20], torch.zeros_like(pred[:, :, 10:20, 10:20]))

    loss, stats = hydronet_v3_loss(pred, target_uv, valid_lbl, water)
    assert float(loss.item()) > 0.0
    assert "div_res" in stats


def test_rotate_flow_field_consistency():
    from hydrocast.multidomain_data import rotate_flow_field

    img = np.zeros((40, 60, 3), dtype=np.uint8)
    u = np.ones((40, 60), dtype=np.float32) * 2.0
    v = np.zeros((40, 60), dtype=np.float32)
    obs = np.zeros((40, 60), dtype=bool)

    img90, u90, v90, _ = rotate_flow_field(img, u, v, obs, k=1)
    assert img90.shape == (60, 40, 3)
    assert np.allclose(u90, 0.0)
    assert np.allclose(v90, -2.0)

    img180, u180, v180, _ = rotate_flow_field(img, u, v, obs, k=2)
    assert img180.shape == (40, 60, 3)
    assert np.allclose(u180, -2.0)
    assert np.allclose(v180, 0.0)


def test_hydronet_v3_onnx_if_exported():
    onnx_path = pathlib.Path(__file__).resolve().parents[1] / "edge_model" / "hydronet_v3.onnx"
    if not onnx_path.exists():
        return
    from hydrocast.hydronet_infer import HydroNetV3ONNXRefiner

    ref = HydroNetV3ONNXRefiner(onnx_path)
    u = np.ones((120, 180), dtype=np.float32) * 0.8
    v = np.zeros((120, 180), dtype=np.float32)
    gray = np.full((120, 180), 128, dtype=np.uint8)
    obs = np.zeros((120, 180), dtype=bool)
    u_r, v_r, conf = ref.refine(u, v, gray, obs)
    assert u_r.shape == (120, 180)
    assert float(np.min(conf)) >= 0.0 and float(np.max(conf)) <= 1.0
