"""Experiment 05: Train Classical ML (HistGBT) & Physics-Informed HydroNet (RTX 4060 -> ONNX)."""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.dataset_gen import build_split_dataset
from hydrocast.fluid_physics import compute_physics_fields
from hydrocast.hydronet import HydroNet, physics_informed_loss
from hydrocast.hydronet_infer import HydroNetONNXRefiner


def extract_ml_features(x_batch: np.ndarray, y_batch: np.ndarray, obs_batch: np.ndarray, max_samples_per_scene: int = 1200, seed: int = 42):
    rng = np.random.default_rng(seed)
    feats, targets = [], []
    for i in range(len(x_batch)):
        u, v = x_batch[i, 0], x_batch[i, 1]
        obs = obs_batch[i]
        phys = compute_physics_fields(u, v, meters_per_pixel=0.015)
        dist = cv2.distanceTransform((~obs).astype(np.uint8), cv2.DIST_L2, 5)
        valid_idx = np.flatnonzero(~obs)
        if valid_idx.size > max_samples_per_scene:
            valid_idx = rng.choice(valid_idx, size=max_samples_per_scene, replace=False)

        stack = np.stack(
            [
                u.ravel()[valid_idx],
                v.ravel()[valid_idx],
                phys["speed_ms"].ravel()[valid_idx],
                np.abs(phys["vorticity_s1"]).ravel()[valid_idx],
                phys["shear_s1"].ravel()[valid_idx],
                dist.ravel()[valid_idx],
            ],
            axis=1,
        )
        feats.append(stack)
        targets.append((y_batch[i, 2] * 100.0).ravel()[valid_idx])

    return np.concatenate(feats, axis=0), np.concatenate(targets, axis=0)


def main() -> int:
    results_dir = ROOT / "results"
    edge_dir = ROOT / "edge_model"
    results_dir.mkdir(parents=True, exist_ok=True)
    edge_dir.mkdir(parents=True, exist_ok=True)

    print("[DATA] Generating 60 train / 15 val / 20 test boulder-flow scenes (256x160)...")
    t0 = time.perf_counter()
    ds = build_split_dataset(n_train=60, n_val=15, n_test=20, width=256, height=160)
    x_tr, y_tr, obs_tr = ds["train"]
    x_va, y_va, obs_va = ds["val"]
    x_te, y_te, obs_te = ds["test"]
    print(f"[DATA] Generated 95 scenes in {time.perf_counter() - t0:.1f}s")

    # 1. Classical ML Baseline: HistGradientBoostingRegressor for HSI prediction
    print("[ML  ] Training HistGradientBoostingRegressor on engineered hydraulic features...")
    X_ml_tr, y_ml_tr = extract_ml_features(x_tr, y_tr, obs_tr, max_samples_per_scene=1200, seed=1)
    X_ml_te, y_ml_te = extract_ml_features(x_te, y_te, obs_te, max_samples_per_scene=2000, seed=2)
    t_ml = time.perf_counter()
    gbt = HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.08, random_state=42)
    gbt.fit(X_ml_tr, y_ml_tr)
    pred_ml_te = np.clip(gbt.predict(X_ml_te), 0.0, 100.0)
    ml_mae = float(mean_absolute_error(y_ml_te, pred_ml_te))
    ml_r2 = float(r2_score(y_ml_te, pred_ml_te))
    ml_time = time.perf_counter() - t_ml
    print(f"[ML  ] HistGBT Test HSI MAE = {ml_mae:.2f} / 100 | R2 = {ml_r2:.4f} (fit+eval {ml_time:.2f}s)")

    # 2. Physics-Informed Deep Learning: HydroNet on RTX 4060 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DL  ] Training HydroNet on device: {device}")
    torch.manual_seed(42)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(obs_tr)),
        batch_size=12,
        shuffle=True,
    )
    val_x = torch.from_numpy(x_va).to(device)
    val_y = torch.from_numpy(y_va).to(device)
    val_obs = torch.from_numpy(obs_va).to(device)

    model = HydroNet(base_ch=24).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[DL  ] HydroNet parameters: {n_params:,}")

    epochs = 40
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_loss = float("inf")
    best_state = None
    log_rows = []
    t_dl = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_acc = {"total": 0.0, "vel_l1": 0.0, "div_res": 0.0}
        steps = 0
        for bx, by, bobs in train_loader:
            bx, by, bobs = bx.to(device), by.to(device), bobs.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(bx)
            loss, stats = physics_informed_loss(pred, by, bobs)
            loss.backward()
            opt.step()
            for k in tr_acc:
                tr_acc[k] += stats[k]
            steps += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(val_x)
            _, vstats = physics_informed_loss(vp, val_y, val_obs)
            # Raw noisy DIS-Fast baseline val velocity MAE
            raw_vel_mae = float(
                ((val_x[:, 0:2] - val_y[:, 0:2]).abs() * (1.0 - val_obs.float()).unsqueeze(1)).sum()
                / (2.0 * (1.0 - val_obs.float()).sum().clamp(min=1.0))
            )

        row = {
            "epoch": ep,
            "train_total": round(tr_acc["total"] / steps, 5),
            "train_vel_l1": round(tr_acc["vel_l1"] / steps, 5),
            "train_div_res": round(tr_acc["div_res"] / steps, 4),
            "val_total": round(vstats["total"], 5),
            "val_vel_l1": round(vstats["vel_l1"], 5),
            "val_div_res": round(vstats["div_res"], 4),
            "val_hsi_rmse": round(float(np.sqrt(vstats["hsi_mse"]) * 100.0), 2),
            "raw_dis_fast_vel_l1": round(raw_vel_mae, 5),
        }
        log_rows.append(row)
        if vstats["total"] < best_val_loss:
            best_val_loss = vstats["total"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 10, 20, 30, epochs):
            print(
                f"  Epoch {ep:02d}/{epochs} | tr_loss={row['train_total']:.4f} | "
                f"val_loss={row['val_total']:.4f} | val_vel_L1={row['val_vel_l1']:.4f} "
                f"(raw={row['raw_dis_fast_vel_l1']:.4f}) | val_HSI_RMSE={row['val_hsi_rmse']:.2f}"
            )

    train_elapsed = time.perf_counter() - t_dl
    log_path = results_dir / "hydronet_training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)
    print(f"[DL  ] Training finished in {train_elapsed:.2f}s -> {log_path}")

    # Export best model to ONNX
    model.cpu()
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    onnx_path = edge_dir / "hydronet.onnx"
    dummy = torch.randn(1, 4, 160, 256)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "output": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_kb = onnx_path.stat().st_size / 1024.0
    print(f"[ONNX] Exported {onnx_path} ({onnx_kb:.1f} KB)")

    # Verify ONNXRuntime CPU inference on held-out Test split
    refiner = HydroNetONNXRefiner(onnx_path)
    raw_errs, ref_errs, hsi_errs = [], [], []
    t_inf = time.perf_counter()
    for i in range(len(x_te)):
        u_in, v_in, gray, obs = x_te[i, 0], x_te[i, 1], (x_te[i, 2] * 255.0).astype(np.uint8), obs_te[i]
        u_ref, v_ref, hsi_pred = refiner.refine(u_in, v_in, gray, obs)
        valid = ~obs
        raw_errs.append(float(np.mean(np.hypot(u_in[valid] - y_te[i, 0][valid], v_in[valid] - y_te[i, 1][valid]))))
        ref_errs.append(float(np.mean(np.hypot(u_ref[valid] - y_te[i, 0][valid], v_ref[valid] - y_te[i, 1][valid]))))
        hsi_errs.append(float(np.mean(np.abs(hsi_pred[valid] - y_te[i, 2][valid] * 100.0))))
    inf_fps = len(x_te) / max(time.perf_counter() - t_inf, 1e-6)

    summary = {
        "device_used": str(device),
        "hydronet_params": n_params,
        "hydronet_onnx_kb": round(onnx_kb, 1),
        "train_time_s": round(train_elapsed, 2),
        "onnx_cpu_fps": round(inf_fps, 2),
        "test_raw_dis_fast_epe_ms": round(float(np.mean(raw_errs)), 4),
        "test_hydronet_epe_ms": round(float(np.mean(ref_errs)), 4),
        "test_hydronet_hsi_mae": round(float(np.mean(hsi_errs)), 2),
        "test_histgbt_hsi_mae": round(ml_mae, 2),
        "test_histgbt_r2": round(ml_r2, 4),
    }
    (results_dir / "ml_hydronet_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[TEST]", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
