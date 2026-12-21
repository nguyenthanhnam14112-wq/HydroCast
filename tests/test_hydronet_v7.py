"""Non-tautological tests for HydroNet v7: dynamic-shape ONNX parity, 0 BN nodes, loss gradients, and D4 transform."""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "core" / "experiments"))

from hydrocast.hydronet_v7 import HydroNetV7, apply_d4_transform_4ch, hydronet_v7_loss
from verify_onnx_parity import export_hydronet_v7_onnx, verify_onnx_model


def test_hydronet_v7_forward_loss_and_d4_transform():
    torch.manual_seed(42)
    model = HydroNetV7(base_ch=32, norm="bn")
    x = torch.randn(2, 4, 64, 96)
    x[:, 2:4] = torch.rand(2, 2, 64, 96)
    pred = model(x)
    assert pred.shape == (2, 3, 64, 96)
    assert float(pred[:, 2].detach().min()) >= 0.0 and float(pred[:, 2].detach().max()) <= 1.0

    # Zero-init residual head must start exactly at input (u_init, v_init)
    assert float((pred[:, :2] - x[:, :2]).detach().abs().max()) < 1e-6

    y = torch.randn(2, 2, 64, 96)
    water = torch.ones(2, 64, 96, dtype=torch.bool)
    static = torch.zeros(2, 64, 96, dtype=torch.bool)
    static[:, :8, :] = True
    water[:, :8, :] = False
    loss, parts = hydronet_v7_loss(pred, y, water, static_mask=static, g0=x[:, 2:3], g1=x[:, 3:4])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.all(torch.isfinite(p.grad)) for p in model.parameters())
    assert parts["epe_px"] > 0.0

    # D4 4x90 deg rotation must return exact identity
    x_rot = x.clone()
    for _ in range(4):
        x_rot = apply_d4_transform_4ch(x_rot, k_rot=1, flip_h=False)
    assert float((x_rot - x).abs().max()) < 1e-6


def test_hydronet_v7_onnx_parity_zero_bn_and_dynamic_shapes():
    torch.manual_seed(7)
    model = HydroNetV7(base_ch=32, norm="bn").eval()
    with tempfile.TemporaryDirectory() as tmp:
        onnx_p = pathlib.Path(tmp) / "test_v7.onnx"
        export_hydronet_v7_onnx(model, onnx_p, metadata={"version": "7.0-test"})
        rep = verify_onnx_model(model, onnx_p, max_diff_tol=1e-4, latency_budget_ms=500.0, n_warmup=1, n_bench=3)
    assert rep["bn_node_count"] == 0
    assert rep["max_abs_diff_overall"] < 1e-4
    assert rep["metadata_props"]["version"] == "7.0-test"
    assert rep["cpu_fps_272x480"] > 2.0
