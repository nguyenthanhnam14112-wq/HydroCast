"""Experiment 10: Train 6-Channel Depthwise-Separable HydroNet v4 + Export FP32 & INT8 ONNX."""

from __future__ import annotations

import csv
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
from hydrocast.hydronet_v4 import HydroNetV4
from hydrocast.multidomain_data import _fb_consistent_neuflow_target, rotate_flow_field
from hydrocast.optical_flow import estimate_flow
from hydrocast.preprocess import detect_static_obstacles
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def _extract_6ch_video_samples(
    video_path: pathlib.Path,
    neuflow: NeuFlowV2Estimator,
    width: int = 256,
    height: int = 160,
    max_samples: int = 10,
    frame_stride: int = 4,
) -> list[dict[str, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    raw_frames = []
    while len(raw_frames) < max_samples * frame_stride + 4:
        ok, fr = cap.read()
        if not ok:
            break
        raw_frames.append(cv2.resize(fr, (width, height)))
    cap.release()
    if len(raw_frames) < 4:
        return []

    obs_mask = detect_static_obstacles(raw_frames[: min(20, len(raw_frames))])
    samples = []
    for idx in range(0, min(len(raw_frames) - 1, max_samples * frame_stride), frame_stride):
        f0, f1 = raw_frames[idx], raw_frames[idx + 1]
        g0_u8 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        g1_u8 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        u_fast, v_fast = estimate_flow(g0_u8, g1_u8, method="dis_fast")
        u_gt, v_gt, valid_lbl = _fb_consistent_neuflow_target(neuflow, f0, f1)

        g0 = g0_u8.astype(np.float32) / 255.0
        g1 = g1_u8.astype(np.float32) / 255.0
        dg = g1 - g0
        x_in = np.stack([u_fast, v_fast, g0, g1, dg, obs_mask.astype(np.float32)], axis=0)
        y_uv = np.stack([u_gt, v_gt], axis=0)
        samples.append({"x": x_in.astype(np.float32), "y": y_uv.astype(np.float32), "valid_lbl": valid_lbl, "water": ~obs_mask})
    return samples


def build_v4_dataset(width: int = 256, height: int = 160) -> tuple[dict, dict]:
    tr_x, tr_y, tr_lbl, tr_wat = [], [], [], []
    va_x, va_y, va_lbl, va_wat = [], [], [], []

    def _add_syn(seeds: range, target_lists: tuple[list, list, list, list]) -> None:
        lx, ly, ll, lw = target_lists
        for s in seeds:
            rng = np.random.default_rng(s)
            u_inf = float(rng.uniform(0.55, 1.95))
            add_glare = bool(rng.random() < 0.75)
            k_rot = int(rng.integers(0, 4))
            gen_w, gen_h = (height, width) if (k_rot % 2 == 1) else (width, height)
            bench = generate_synthetic_river_boulder(
                width=gen_w, height=gen_h, num_frames=4, fps=30.0, meters_per_pixel=0.015,
                u_inf_ms=u_inf, add_glare=add_glare, seed=s,
            )
            f0, f1 = bench["frames"][0], bench["frames"][1]
            scale_px = 1.0 / (float(bench["fps"]) * float(bench["meters_per_pixel"]))
            u_gt_px = bench["gt_u_ms"] * scale_px
            v_gt_px = bench["gt_v_ms"] * scale_px
            obs = bench["obstacle_mask"]

            f0_r, u_gt_r, v_gt_r, obs_r = rotate_flow_field(f0, u_gt_px, v_gt_px, obs, k_rot)
            f1_r = np.rot90(f1, k_rot).copy() if k_rot != 0 else f1
            g0_u8 = cv2.cvtColor(f0_r, cv2.COLOR_BGR2GRAY)
            g1_u8 = cv2.cvtColor(f1_r, cv2.COLOR_BGR2GRAY)
            u_fast, v_fast = estimate_flow(g0_u8, g1_u8, method="dis_fast")

            g0 = g0_u8.astype(np.float32) / 255.0
            g1 = g1_u8.astype(np.float32) / 255.0
            dg = g1 - g0
            x_in = np.stack([u_fast, v_fast, g0, g1, dg, obs_r.astype(np.float32)], axis=0)
            y_uv = np.stack([u_gt_r, v_gt_r], axis=0)
            lx.append(x_in.astype(np.float32))
            ly.append(y_uv.astype(np.float32))
            ll.append(~obs_r)
            lw.append(~obs_r)

    _add_syn(range(6000, 6060), (tr_x, tr_y, tr_lbl, tr_wat))
    _add_syn(range(7000, 7016), (va_x, va_y, va_lbl, va_wat))

    if DEFAULT_NEUFLOW_PATH.exists():
        neuflow = NeuFlowV2Estimator(DEFAULT_NEUFLOW_PATH)
        train_vids = [
            (ROOT / "data" / "public" / "geul_hommerich_ortho.mp4", 12),
            (ROOT / "data" / "public" / "ngwerere_20191103.mp4", 12),
        ]
        # Bodart 00_article_cases (all 6 scenarios -> Train)
        art_dir = ROOT / "data" / "bodart_article_cases"
        if art_dir.exists():
            for vp in sorted(art_dir.rglob("*.mp4")):
                train_vids.append((vp, 10))
        # Bodart 02_dataset 01..05 -> Train; 06_drone01 -> Val; 07 & 08 -> Locked OOD Test
        ds_dir = ROOT / "data" / "bodart_6956608"
        val_vids = []
        if ds_dir.exists():
            for vp in sorted(ds_dir.rglob("*.mp4")):
                low = vp.as_posix().lower()
                if any(t in low for t in ("01_", "02_", "03_", "04_", "05_")):
                    train_vids.append((vp, 10))
                elif "06_" in low:
                    val_vids.append((vp, 10))

        for vp, n_s in train_vids:
            if not vp.exists():
                continue
            for sm in _extract_6ch_video_samples(vp, neuflow, width=width, height=height, max_samples=n_s):
                tr_x.append(sm["x"])
                tr_y.append(sm["y"])
                tr_lbl.append(sm["valid_lbl"])
                tr_wat.append(sm["water"])

        for vp, n_s in val_vids:
            if not vp.exists():
                continue
            for sm in _extract_6ch_video_samples(vp, neuflow, width=width, height=height, max_samples=n_s):
                va_x.append(sm["x"])
                va_y.append(sm["y"])
                va_lbl.append(sm["valid_lbl"])
                va_wat.append(sm["water"])

    return (
        {"x": np.stack(tr_x), "y": np.stack(tr_y), "valid_lbl": np.stack(tr_lbl), "water": np.stack(tr_wat)},
        {"x": np.stack(va_x), "y": np.stack(va_y), "valid_lbl": np.stack(va_lbl), "water": np.stack(va_wat)},
    )


def main() -> int:
    t0 = time.perf_counter()
    print("[DATA ] Building 6-channel multi-domain v4 dataset...")
    tr, va = build_v4_dataset()
    print(f"[DATA ] Train={len(tr['x'])}, Val={len(va['x'])} samples built in {time.perf_counter() - t0:.1f}s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = HydroNetV4(base_ch=32).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] HydroNetV4 (params={n_params:,}) on {device}")

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(tr["x"]),
            torch.from_numpy(tr["y"]),
            torch.from_numpy(tr["valid_lbl"]),
            torch.from_numpy(tr["water"]),
        ),
        batch_size=16,
        shuffle=True,
    )
    vx = torch.from_numpy(va["x"]).to(device)
    vy = torch.from_numpy(va["y"]).to(device)
    vlbl = torch.from_numpy(va["valid_lbl"]).to(device)
    vwat = torch.from_numpy(va["water"]).to(device)

    epochs = 36
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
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
        if ep in (1, 10, 20, 30, epochs):
            print(f"  Ep {ep:02d}/{epochs} | tr={tr_tot/steps:.4f} | val_tot={vstats['total']:.4f} | val_L1_px={vstats['vel_l1']:.4f} | div={vstats['div_res']:.4f}")

    train_s = time.perf_counter() - t_tr
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    log_csv = res_dir / "hydronet_v4_training_log.csv"
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    model.cpu()
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    edge_dir = ROOT / "edge_model"
    edge_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = edge_dir / "hydronet_v4.onnx"
    dummy = torch.randn(1, 6, 160, 256)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "output": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"[ONNX ] Exported {fp32_path.name} ({fp32_path.stat().st_size / 1024:.1f} KB) in {train_s:.1f}s")

    # Dynamic INT8 quantization for Edge / Web WASM
    int8_path = edge_dir / "hydronet_v4_int8.onnx"
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
        print(f"[INT8 ] Exported {int8_path.name} ({int8_path.stat().st_size / 1024:.1f} KB)")
    except Exception as exc:
        print(f"[WARN ] INT8 quantization skipped: {exc}")
        int8_path.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
