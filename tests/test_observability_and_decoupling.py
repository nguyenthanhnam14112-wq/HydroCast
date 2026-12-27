"""Unit & integration tests for PyTorch-free runtime inference, WRAFT temporal QC, masked adaptive stride, and Bandini GT rules."""

from __future__ import annotations

import base64
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))

from hydrocast.bandini_eval import load_bandini_sites
from hydrocast.dl_models import segment_nadir_water
from hydrocast.hydronet_infer import HydroNetV7ONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field, select_adaptive_stride
from hydrocast.stillwater_bathymetry import compute_riffle_guarded_manning_depth_1d
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def test_inference_imports_without_torch():
    """Runtime inference (hydrocast + HydroNetV7ONNXRefiner + api.server) must not import torch."""
    code = f"""
import importlib.abc
import pathlib
import sys
import numpy as np

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch is blocked in inference-only mode")
        return None

sys.meta_path.insert(0, _BlockTorch())
sys.path.insert(0, {str(ROOT / "core")!r})
sys.path.insert(0, {str(ROOT)!r})

import hydrocast
from hydrocast.hydronet_infer import HydroNetV7ONNXRefiner
import api.server

ref = HydroNetV7ONNXRefiner({str(ROOT / "edge_model" / "hydronet_v7.onnx")!r})
u = np.zeros((32, 32), dtype=np.float32)
v = np.zeros((32, 32), dtype=np.float32)
g0 = np.full((32, 32), 128, dtype=np.uint8)
g1 = np.full((32, 32), 128, dtype=np.uint8)
ur, vr, cm = ref.refine(u, v, g0, g1)
assert ur.shape == (32, 32) and vr.shape == (32, 32) and cm.shape == (32, 32)
assert "torch" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Inference imported torch or failed:\n{proc.stderr}\n{proc.stdout}"


def test_temporal_qc_wired_in_flow_and_v7():
    """Both compute_mean_velocity_field and HydroNetV7ONNXRefiner.refine_sequence expose WRAFT temporal QC."""
    bench = generate_synthetic_river_boulder(width=160, height=112, num_frames=6, add_glare=False, seed=7)
    frames = bench["frames"]
    obs = bench["obstacle_mask"]

    vel = compute_mean_velocity_field(
        frames,
        method="dis_medium",
        fps=bench["fps"],
        meters_per_pixel=bench["meters_per_pixel"],
        max_pairs=5,
        static_mask=obs,
        return_temporal_qc=True,
    )
    assert "temporal_qc" in vel and "qc_pass_pct" in vel
    assert 0.0 <= float(vel["qc_pass_pct"]) <= 100.0
    w_cl = vel["temporal_qc"]["weights"]
    assert np.all((w_cl >= 0.0) & (w_cl <= 1.0))

    v7 = HydroNetV7ONNXRefiner(ROOT / "edge_model" / "hydronet_v7.onnx")
    res_v7 = v7.refine_sequence(
        frames,
        base_method="dis_medium",
        fps=bench["fps"],
        meters_per_pixel=bench["meters_per_pixel"],
        max_pairs=5,
        static_mask=obs,
        return_temporal_qc=True,
    )
    assert "temporal_qc" in res_v7 and "qc_pass_pct" in res_v7
    assert 0.0 <= float(res_v7["qc_pass_pct"]) <= 100.0
    w_v7 = res_v7["temporal_qc"]["weights"]
    assert np.all((w_v7 >= 0.0) & (w_v7 <= 1.0))


def test_adaptive_stride_respects_water_mask():
    """Masked adaptive stride ignores static textured land (75%) and tracks slow 0.4 px/frame water."""
    rng = np.random.default_rng(123)
    h, w = 96, 128
    base_tex = rng.integers(40, 210, size=(h, w), dtype=np.uint8)
    base_tex = cv2.GaussianBlur(base_tex, (3, 3), 0.8)

    water_mask = np.zeros((h, w), dtype=bool)
    water_mask[36:60, :] = True  # ~25% of frame is slow water

    frames = []
    for t in range(18):
        fr = base_tex.copy()
        shift_px = int(round(0.4 * t))
        water_strip = np.roll(base_tex[36:60, :], shift_px, axis=1)
        fr[36:60, :] = water_strip
        frames.append(cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR))

    s_masked = select_adaptive_stride(frames, water_mask=water_mask)
    assert s_masked in (1, 2, 4, 8)
    assert s_masked >= 2  # 0.4 px/frame needs stride >= 2 to reach [0.75, 5.0] px


def test_bandini_krok_and_kilan_gt_rules():
    """Bandini loader patches Krokån zeros with vel_0_2, excludes Kilan island zeros, and flags Ätran."""
    base = ROOT / "data" / "bandini_5149856" / "Zenodo"
    if not base.exists():
        pytest.skip("Bandini Zenodo 5149856 data directory not present on this host")

    sites = {s["site"]: s for s in load_bandini_sites(base)}
    assert "Krokån" in sites and sites["Krokån"]["gt_field"] == "vel_surf_patched_0_2"
    assert "Kilan" in sites and sites["Kilan"]["gt_field"] == "vel_surf_wetted_excl_island"
    assert int(sites["Kilan"]["dry_island_excluded_pts"]) == 13
    assert "Ätran" in sites and bool(sites["Ätran"]["is_duplicate_gt"]) is True


def test_api_returns_temporal_qc_pass_pct():
    """Hardened /analyze endpoint returns finite temporal_qc_pass_pct and hydronet_conf."""
    from api.server import HydroCastAPIHandler

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        p = pathlib.Path(tmp.name)
    try:
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (128, 96))
        for i in range(6):
            fr = np.full((96, 128, 3), 80, dtype=np.uint8)
            cv2.circle(fr, (20 + i * 6, 48), 8, (220, 220, 220), -1)
            vw.write(fr)
        vw.release()
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    finally:
        p.unlink(missing_ok=True)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), HydroCastAPIHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/analyze",
            data=json.dumps(
                {"video_b64": b64, "method": "dis_medium", "use_hydronet_v7": True}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert 0.0 <= float(body["temporal_qc_pass_pct"]) <= 100.0
            assert body["hydronet_conf"] is not None
            assert 0.0 <= float(body["hydronet_conf"]) <= 1.0
            assert int(body["stride_used"]) >= 1
            assert body["qc_gating_applied"] is False

        req_gated = urllib.request.Request(
            f"http://127.0.0.1:{port}/analyze",
            data=json.dumps(
                {
                    "video_b64": b64,
                    "method": "dis_medium",
                    "use_hydronet_v7": True,
                    "stride": "auto",
                    "apply_qc_gating": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_gated, timeout=15) as resp2:
            assert resp2.status == 200
            body2 = json.loads(resp2.read().decode("utf-8"))
            assert body2["qc_gating_applied"] is True
            assert int(body2["stride_used"]) in (1, 2, 4, 8)
    finally:
        srv.shutdown()
        srv.server_close()


def test_segment_nadir_water_preserves_slow_connected_channel():
    """LAB-guided channel expansion retains calm water connected to the moving core while excluding veg."""
    h, w = 96, 128
    frames = []
    rng = np.random.default_rng(77)
    water_tex = rng.integers(50, 120, size=(h, w), dtype=np.uint8)
    for t in range(8):
        fr = np.zeros((h, w, 3), dtype=np.uint8)
        # Green vegetation on top/bottom banks
        fr[:16, :] = (30, 160, 30)
        fr[80:, :] = (30, 160, 30)
        # Calm water margins (rows 16..36 and 60..80) + fast moving core (rows 36..60) with matching water color
        for c in range(3):
            fr[16:80, :, c] = (water_tex[16:80, :] * (0.9 if c == 0 else 0.7)).astype(np.uint8)
        fr[36:60, :, 0] = np.roll(fr[36:60, :, 0], t * 3, axis=1)
        fr[36:60, :, 1] = np.roll(fr[36:60, :, 1], t * 3, axis=1)
        fr[36:60, :, 2] = np.roll(fr[36:60, :, 2], t * 3, axis=1)
        frames.append(fr)

    seg = segment_nadir_water(frames)
    wm = seg["water_mask"]
    core = seg["core_moving_mask"]
    # Core is only ~25% of frame, but expanded water_mask covers margins (~50%) while excluding veg banks
    assert float(np.mean(core)) < 0.35
    assert float(np.mean(wm)) > 0.45
    assert not np.any(wm[:14, :]) and not np.any(wm[82:, :])


def test_riffle_guarded_manning_depth_1d():
    """Riffle guard activates for vel_cv > 0.45 and damped Manning activates for smooth channels."""
    riffle_v = np.array([0.05, 0.10, 0.80, 1.20, 0.15, 0.95], dtype=np.float32)
    d_r, mode_r, cv_r = compute_riffle_guarded_manning_depth_1d(riffle_v, anchor_depth_m=0.70)
    assert mode_r == "riffle_guard_const"
    assert cv_r > 0.45
    assert np.allclose(d_r, 0.70)

    smooth_v = np.array([0.35, 0.40, 0.45, 0.50, 0.42], dtype=np.float32)
    d_s, mode_s, cv_s = compute_riffle_guarded_manning_depth_1d(smooth_v, anchor_depth_m=2.00)
    assert mode_s == "damped_manning"
    assert cv_s <= 0.45
    assert d_s[3] > d_s[0]
