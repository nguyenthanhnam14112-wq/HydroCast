"""Unit tests for HydroNet v4 (6-channel DS-PINN) and Bodart .dat ground-truth parser."""

import pathlib
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))


def test_hydronet_v4_forward():
    import torch
    from hydrocast.hydronet_v4 import HydroNetV4

    model = HydroNetV4(base_ch=16)
    x = torch.randn(2, 6, 64, 64)
    x[:, 5] = 0.0
    x[:, 5, 12:22, 12:22] = 1.0
    pred = model(x)
    assert pred.shape == (2, 3, 64, 64)
    assert torch.allclose(pred[:, :, 12:22, 12:22], torch.zeros_like(pred[:, :, 12:22, 12:22]))


def test_bodart_dat_and_grp_parsers():
    from hydrocast.bodart_gt import parse_bodart_grp, parse_bodart_ref_vel

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        dat = p / "ref.dat"
        dat.write_text("X Y vx vy\n20.5 -3.0 1.50 -0.07\n20.6 -3.0 1.54 -0.09\n", encoding="utf-8")
        grp = p / "grp.dat"
        grp.write_text("GRP V2.0 1920 1080\n2\nX Y Z i j\n27.3 3.2 0.4 1525 673\n22.3 -4.0 1.0 567 436\n", encoding="utf-8")

        r = parse_bodart_ref_vel(dat)
        assert len(r["X"]) == 2
        assert abs(r["vx"][0] - 1.50) < 1e-6

        g = parse_bodart_grp(grp)
        assert g["orig_w"] == 1920 and g["orig_h"] == 1080
        assert g["world_xy"].shape == (2, 2)


def test_hydronet_v4_onnx_if_exported():
    onnx_path = pathlib.Path(__file__).resolve().parents[1] / "edge_model" / "hydronet_v4.onnx"
    if not onnx_path.exists():
        return
    from hydrocast.hydronet_infer import HydroNetV4ONNXRefiner

    ref = HydroNetV4ONNXRefiner(onnx_path)
    u = np.ones((120, 180), dtype=np.float32) * 0.9
    v = np.zeros((120, 180), dtype=np.float32)
    f0 = np.full((120, 180, 3), 120, dtype=np.uint8)
    f1 = np.full((120, 180, 3), 125, dtype=np.uint8)
    obs = np.zeros((120, 180), dtype=bool)
    ur, vr, conf = ref.refine(u, v, f0, f1, obs)
    assert ur.shape == (120, 180)
    assert float(np.min(conf)) >= 0.0 and float(np.max(conf)) <= 1.0
