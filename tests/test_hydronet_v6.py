"""Unit tests for HydroNet v6 (8-channel native-res dilated PINN), ONNX refiner, and adverse augmentations."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.adverse_aug import augment_adverse_pair
from hydrocast.hydronet_infer import HydroNetV6ONNXRefiner
from hydrocast.hydronet_v6 import HydroNetV6, compute_v6_features, hydronet_v6_loss


def test_hydronet_v6_zero_init_identity_and_loss():
    model = HydroNetV6(base_ch=32)
    model.eval()
    x = torch.randn(2, 8, 128, 160)
    with torch.no_grad():
        pred = model(x)
    assert pred.shape == (2, 3, 128, 160)
    # Zero-initialized residual head must start identically at input (u_fast, v_fast)
    assert torch.allclose(pred[:, :2], x[:, :2], atol=1e-5)
    assert float(pred[:, 2].min().item()) >= 0.0 and float(pred[:, 2].max().item()) <= 1.0

    y = torch.randn(2, 2, 128, 160)
    valid = torch.ones(2, 128, 160, dtype=torch.bool)
    loss, stats = hydronet_v6_loss(pred, y, valid, valid)
    assert np.isfinite(float(loss.item()))
    assert "epe_px" in stats and "grad_l1" in stats


def test_v6_features_and_adverse_aug():
    rng = np.random.default_rng(123)
    f0 = rng.integers(0, 255, size=(120, 180, 3), dtype=np.uint8)
    f1 = rng.integers(0, 255, size=(120, 180, 3), dtype=np.uint8)
    u = np.full((120, 180), 1.5, dtype=np.float32)
    v = np.full((120, 180), -0.5, dtype=np.float32)
    feats = compute_v6_features(u, v, f0, f1)
    assert feats.shape == (8, 120, 180)
    assert np.all(np.isfinite(feats))

    for mode in ("rain", "turbid", "low_light", "clean"):
        a0, a1, m = augment_adverse_pair(f0, f1, rng, mode=mode)
        assert a0.shape == f0.shape and a1.shape == f1.shape and m == mode


def test_hydronet_v6_onnx_arbitrary_resolution_if_exported():
    onnx_p = ROOT / "edge_model" / "hydronet_v6.onnx"
    if not onnx_p.exists():
        return
    ref = HydroNetV6ONNXRefiner(onnx_p)
    # Test non-multiple-of-8 height (270x480) to verify dynamic padding & cropping
    f0 = np.full((270, 480, 3), 120, dtype=np.uint8)
    f1 = np.full((270, 480, 3), 122, dtype=np.uint8)
    u = np.full((270, 480), 0.8, dtype=np.float32)
    v = np.full((270, 480), -0.2, dtype=np.float32)
    ur, vr, conf = ref.refine(u, v, f0, f1, fps=30.0, meters_per_pixel=0.015)
    assert ur.shape == (270, 480) and vr.shape == (270, 480) and conf.shape == (270, 480)
    assert np.all(np.isfinite(ur)) and np.all(np.isfinite(vr))

    # Verify per-pair refine_sequence (used by web_app and api) with glare + stabilization
    rng = np.random.default_rng(7)
    seq = [rng.integers(40, 200, size=(120, 160, 3), dtype=np.uint8) for _ in range(3)]
    seq_res = ref.refine_sequence(
        seq, base_method="dis_medium", fps=30.0, meters_per_pixel=0.015,
        use_glare_filter=True, use_stabilization=True, max_pairs=2,
    )
    assert seq_res["u_ms"].shape == (120, 160)
    assert seq_res["v_ms"].shape == (120, 160)
    assert seq_res["pairs_processed"] == 2
    assert seq_res["cpu_fps"] > 0.0
