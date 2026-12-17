"""Experiment 12: Train Scale-Invariant HydroNet v5 on NVIDIA RTX 4060 GPU (80 epochs) -> ONNX."""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.dl_models import DEFAULT_NEUFLOW_PATH, NeuFlowV2Estimator
from hydrocast.hydronet_v3 import hydronet_v3_loss
from hydrocast.hydronet_v5 import HydroNetV5
from hydrocast.multidomain_data import _fb_consistent_neuflow_target, rotate_flow_field
from hydrocast.optical_flow import estimate_flow
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def _make_v5_sample(f0: np.ndarray, f1: np.ndarray, u_gt: np.ndarray, v_gt: np.ndarray, valid_lbl: np.ndarray, water: np.ndarray) -> dict:
    g0_u8 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    g1_u8 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    u_fast, v_fast = estimate_flow(g0_u8, g1_u8, method="dis_fast")
    g0 = g0_u8.astype(np.float32) / 255.0
    g1 = g1_u8.astype(np.float32) / 255.0
    dg = g1 - g0
    act = cv2.GaussianBlur(np.abs(dg), (0, 0), 2.5)
    if float(np.max(act)) > 1e-6:
        act = act / float(np.max(act))
    x_in = np.stack([u_fast, v_fast, g0, g1, dg, act], axis=0).astype(np.float32)
    y_uv = np.stack([u_gt, v_gt], axis=0).astype(np.float32)
    return {"x": x_in, "y": y_uv, "valid_lbl": valid_lbl, "water": water}


def build_v5_dataset(width: int = 256, height: int = 160) -> tuple[dict, dict]:
    tr_x, tr_y, tr_lbl, tr_wat = [], [], [], []
    va_x, va_y, va_lbl, va_wat = [], [], [], []

    def _add_syn(seeds: range, target_lists: tuple[list, list, list, list]) -> None:
        lx, ly, ll, lw = target_lists
        for s in seeds:
            rng = np.random.default_rng(s)
            u_inf = float(rng.uniform(0.55, 2.0))
            add_glare = bool(rng.random() < 0.70)
            k_rot = int(rng.integers(0, 4))
            gen_w, gen_h = (height, width) if (k_rot % 2 == 1) else (width, height)
            bench = generate_synthetic_river_boulder(
                width=gen_w, height=gen_h, num_frames=4, fps=30.0, meters_per_pixel=0.015,
                u_inf_ms=u_inf, add_glare=add_glare, seed=s,
            )
            f0, f1 = bench["frames"][0], bench["frames"][1]
            scale_px = 1.0 / (float(bench["fps"]) * float(bench["meters_per_pixel"]))
            f0_r, u_gt_r, v_gt_r, obs_r = rotate_flow_field(
                f0, bench["gt_u_ms"] * scale_px, bench["gt_v_ms"] * scale_px, bench["obstacle_mask"], k_rot
            )
            f1_r = np.rot90(f1, k_rot).copy() if k_rot != 0 else f1
            sm = _make_v5_sample(f0_r, f1_r, u_gt_r, v_gt_r, ~obs_r, ~obs_r)
            lx.append(sm["x"])
            ly.append(sm["y"])
            ll.append(sm["valid_lbl"])
            lw.append(sm["water"])

    _add_syn(range(8000, 8080), (tr_x, tr_y, tr_lbl, tr_wat))
    _add_syn(range(9000, 9020), (va_x, va_y, va_lbl, va_wat))

    if DEFAULT_NEUFLOW_PATH.exists():
        neuflow = NeuFlowV2Estimator(DEFAULT_NEUFLOW_PATH)
        train_vids = [
            (ROOT / "data" / "public" / "geul_hommerich_ortho.mp4", 16),
            (ROOT / "data" / "public" / "ngwerere_20191103.mp4", 16),
        ]
        art_dir = ROOT / "data" / "bodart_article_cases"
        if art_dir.exists():
            for vp in sorted(art_dir.rglob("*.mp4")):
                train_vids.append((vp, 12))
        ds_dir = ROOT / "data" / "bodart_6956608"
        val_vids = []
        if ds_dir.exists():
            for vp in sorted(ds_dir.rglob("*.mp4")):
                low = vp.as_posix().lower()
                if any(t in low for t in ("01_", "02_", "03_", "04_", "05_")):
                    train_vids.append((vp, 12))
                elif "06_" in low:
                    val_vids.append((vp, 12))

        for vid_list, out_lists in [(train_vids, (tr_x, tr_y, tr_lbl, tr_wat)), (val_vids, (va_x, va_y, va_lbl, va_wat))]:
            lx, ly, ll, lw = out_lists
            for vp, n_s in vid_list:
                if not vp.exists():
                    continue
                cap = cv2.VideoCapture(str(vp))
                raw_frames = []
                while len(raw_frames) < n_s * 3 + 4:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    raw_frames.append(cv2.resize(fr, (width, height)))
                cap.release()
                for idx in range(0, min(len(raw_frames) - 1, n_s * 3), 3):
                    f0, f1 = raw_frames[idx], raw_frames[idx + 1]
                    u_gt, v_gt, v_lbl = _fb_consistent_neuflow_target(neuflow, f0, f1)
                    water = np.ones((height, width), dtype=bool)
                    sm = _make_v5_sample(f0, f1, u_gt, v_gt, v_lbl, water)
                    lx.append(sm["x"])
                    ly.append(sm["y"])
                    ll.append(sm["valid_lbl"])
                    lw.append(sm["water"])

    return (
        {"x": np.stack(tr_x), "y": np.stack(tr_y), "valid_lbl": np.stack(tr_lbl), "water": np.stack(tr_wat)},
        {"x": np.stack(va_x), "y": np.stack(va_y), "valid_lbl": np.stack(va_lbl), "water": np.stack(va_wat)},
    )


def main() -> int:
    t0 = time.perf_counter()
    print("[DATA ] Building 6-channel scale-invariant v5 dataset...")
    tr, va = build_v5_dataset()
    print(f"[DATA ] Train={len(tr['x'])}, Val={len(va['x'])} samples built in {time.perf_counter() - t0:.1f}s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    torch.manual_seed(42)
    model = HydroNetV5(base_ch=48).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] HydroNetV5 (params={n_params:,}) on {device} ({gpu_name})")

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(tr["x"]),
            torch.from_numpy(tr["y"]),
            torch.from_numpy(tr["valid_lbl"]),
            torch.from_numpy(tr["water"]),
        ),
        batch_size=24,
        shuffle=True,
    )
    vx = torch.from_numpy(va["x"]).to(device)
    vy = torch.from_numpy(va["y"]).to(device)
    vlbl = torch.from_numpy(va["valid_lbl"]).to(device)
    vwat = torch.from_numpy(va["water"]).to(device)

    epochs = 80
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = None
    log_rows = []
    t_tr = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_tot = 0.0
        steps = 0
        for bx, by, blbl, bwat in loader:
            bx, by, blbl, bwat = bx.to(device), by.to(device), blbl.to(device), bwat.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(bx)
            loss, _ = hydronet_v3_loss(pred, by, blbl, bwat)
            loss.backward()
            opt.step()
            tr_tot += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(vx)
            _, vstats = hydronet_v3_loss(vp, vy, vlbl, vwat)
        if vstats["total"] < best_val:
            best_val = vstats["total"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        log_rows.append({"epoch": ep, "train_loss": round(tr_tot / steps, 5), **vstats})
        if ep in (1, 20, 40, 60, epochs):
            print(f"  Ep {ep:02d}/{epochs} | tr={tr_tot/steps:.4f} | val_tot={vstats['total']:.4f} | val_L1_px={vstats['vel_l1']:.4f} | div={vstats['div_res']:.4f}")

    train_s = time.perf_counter() - t_tr
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with (res_dir / "hydronet_v5_gpu_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    model.cpu()
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    edge_dir = ROOT / "edge_model"
    edge_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = edge_dir / "hydronet_v5.onnx"
    dummy = torch.randn(1, 6, 160, 256)
    torch.onnx.export(
        model, dummy, str(fp32_path),
        input_names=["input"], output_names=["output"], opset_version=17, dynamo=False,
    )
    fp32_kb = fp32_path.stat().st_size / 1024.0

    int8_path = edge_dir / "hydronet_v5_int8.onnx"
    int8_kb = 0.0
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
        int8_kb = int8_path.stat().st_size / 1024.0
    except Exception as exc:
        print(f"[WARN ] INT8 skipped: {exc}")
        int8_path.unlink(missing_ok=True)

    meta = {
        "device": str(device),
        "gpu_name": gpu_name,
        "params": n_params,
        "train_samples": int(len(tr["x"])),
        "val_samples": int(len(va["x"])),
        "epochs": epochs,
        "train_time_s": round(train_s, 2),
        "fp32_kb": round(fp32_kb, 1),
        "int8_kb": round(int8_kb, 1),
        "best_val_total": round(best_val, 5),
    }
    (res_dir / "hydronet_v5_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[META ]", json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
