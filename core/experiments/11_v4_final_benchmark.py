"""Experiment 11: Unbiased v4 Final Benchmark (True Bodart .dat GT + Held-Out Real + Rotated OOD)."""

from __future__ import annotations

import csv
import pathlib
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bodart_gt import evaluate_on_bodart_scenario
from hydrocast.dl_models import DEFAULT_NEUFLOW_PATH, DEFAULT_RAFT_PATH, NeuFlowV2Estimator, RaftONNXEstimator
from hydrocast.hydronet_infer import HydroNetV3ONNXRefiner, HydroNetV4ONNXRefiner
from hydrocast.multidomain_data import rotate_flow_field
from hydrocast.optical_flow import compute_mean_velocity_field, estimate_flow
from hydrocast.preprocess import detect_static_obstacles
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def main() -> int:
    v3_p = ROOT / "edge_model" / "hydronet_v3.onnx"
    v4_fp32_p = ROOT / "edge_model" / "hydronet_v4.onnx"
    v4_int8_p = ROOT / "edge_model" / "hydronet_v4_int8.onnx"

    ref_v3 = HydroNetV3ONNXRefiner(v3_p) if v3_p.exists() else None
    ref_v4 = HydroNetV4ONNXRefiner(v4_fp32_p) if v4_fp32_p.exists() else None
    ref_v4_i8 = HydroNetV4ONNXRefiner(v4_int8_p) if v4_int8_p.exists() else None

    rows = []

    # 1. TRUE BODART .DAT GROUND TRUTH (m/s) on Held-Out Scenarios 07_oblique00 & 08_oblique01
    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_dat = bodart_root / "00_reference_velocities" / "ref_time-averaged_vel.dat"
    heldout_bodart = [
        ("Bodart_07_oblique00_GT", bodart_root / "07_oblique00" / "oblique00.mp4", bodart_root / "07_oblique00" / "GRP_oblique00.dat"),
        ("Bodart_08_oblique01_GT", bodart_root / "08_oblique01" / "oblique01.mp4", bodart_root / "08_oblique01" / "GRP_oblique01.dat"),
    ]

    for bname, vpath, gpath in heldout_bodart:
        if not (vpath.exists() and gpath.exists() and ref_dat.exists()):
            continue

        def _make_flow_fn(model_key: str):
            def _fn(frames, fps):
                n_p = min(12, len(frames) - 1)
                if model_key in ("dis_fast", "dis_medium", "farneback", "neuflow_v2", "raft"):
                    vel = compute_mean_velocity_field(
                        frames, method=model_key, fps=1.0, meters_per_pixel=1.0, use_glare_filter=False, max_pairs=n_p
                    )
                    return vel["u_ms"], vel["v_ms"]
                obs = detect_static_obstacles(frames)
                h, w = frames[0].shape[:2]
                acc_u = np.zeros((h, w), dtype=np.float64)
                acc_v = np.zeros((h, w), dtype=np.float64)
                for i in range(n_p):
                    g0 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
                    g1 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
                    uf, vf = estimate_flow(g0, g1, method="dis_fast")
                    if model_key == "v3" and ref_v3 is not None:
                        ur, vr, _ = ref_v3.refine(uf, vf, frames[i], obs, fps=1.0, meters_per_pixel=1.0)
                    elif model_key == "v4_fp32" and ref_v4 is not None:
                        ur, vr, _ = ref_v4.refine(uf, vf, frames[i], frames[i + 1], obs, fps=1.0, meters_per_pixel=1.0)
                    elif model_key == "v4_int8" and ref_v4_i8 is not None:
                        ur, vr, _ = ref_v4_i8.refine(uf, vf, frames[i], frames[i + 1], obs, fps=1.0, meters_per_pixel=1.0)
                    else:
                        ur, vr = uf, vf
                    acc_u += ur
                    acc_v += vr
                return (acc_u / n_p).astype(np.float32), (acc_v / n_p).astype(np.float32)
            return _fn

        models = [("dis_fast", "dis_fast"), ("dis_medium", "dis_medium"), ("neuflow_v2", "neuflow_v2"), ("raft", "raft")]
        if ref_v3:
            models.append(("HydroNet_v3", "v3"))
        if ref_v4:
            models.append(("HydroNet_v4_FP32", "v4_fp32"))
        if ref_v4_i8:
            models.append(("HydroNet_v4_INT8", "v4_int8"))

        for mlabel, mkey in models:
            t0 = time.perf_counter()
            res = evaluate_on_bodart_scenario(vpath, gpath, ref_dat, _make_flow_fn(mkey), target_width=480, max_frames=14)
            dt = time.perf_counter() - t0
            fps_proc = round(12.0 / max(dt, 1e-6), 1)
            rows.append(
                {
                    "benchmark": bname,
                    "unit": "m/s (Mantaflow GT)",
                    "model": mlabel,
                    "epe_mae": res["epe_mae_ms"],
                    "rmse": res["epe_rmse_ms"],
                    "mape_pct": res["mape_pct"],
                    "cpu_fps": fps_proc,
                }
            )
            print(f"[{bname:22s} | {mlabel:18s}] MAE={res['epe_mae_ms']:.4f} m/s | MAPE={res['mape_pct']:.1f}% | FPS={fps_proc:.1f}")

    # 2. Rotated 90-deg & 180-deg Glare-Corrupted OOD
    for ang_name, k_rot in [("Rotated_90deg_Glare", 1), ("Rotated_180deg_Glare", 2)]:
        gen_w, gen_h = (320, 480) if (k_rot % 2 == 1) else (480, 320)
        bench = generate_synthetic_river_boulder(
            width=gen_w, height=gen_h, num_frames=10, fps=30.0, meters_per_pixel=0.01,
            u_inf_ms=1.25, add_glare=True, seed=909 + k_rot,
        )
        frames_r = [np.rot90(f, k_rot).copy() for f in bench["frames"]]
        _, gt_u_r, gt_v_r, obs_r = rotate_flow_field(
            bench["frames"][0], bench["gt_u_ms"], bench["gt_v_ms"], bench["obstacle_mask"], k_rot
        )
        valid = ~obs_r
        for mlabel, mkey in [("dis_fast", "dis_fast"), ("dis_medium", "dis_medium"), ("neuflow_v2", "neuflow_v2")]:
            vel = compute_mean_velocity_field(frames_r, method=mkey, fps=30.0, meters_per_pixel=0.01, use_glare_filter=False, max_pairs=8)
            epe = float(np.mean(np.hypot(vel["u_ms"][valid] - gt_u_r[valid], vel["v_ms"][valid] - gt_v_r[valid])))
            rows.append({"benchmark": ang_name, "unit": "m/s (RK2 GT)", "model": mlabel, "epe_mae": round(epe, 4), "rmse": 0.0, "mape_pct": 0.0, "cpu_fps": vel["cpu_fps"]})
            print(f"[{ang_name:22s} | {mlabel:18s}] MAE={epe:.4f} m/s | FPS={vel['cpu_fps']:.1f}")

        t_f = time.perf_counter()
        vel_f = compute_mean_velocity_field(frames_r, method="dis_fast", fps=30.0, meters_per_pixel=0.01, use_glare_filter=False, max_pairs=8)
        dt_f = time.perf_counter() - t_f
        for mlabel, ref, is_v4 in [("HydroNet_v3", ref_v3, False), ("HydroNet_v4_FP32", ref_v4, True), ("HydroNet_v4_INT8", ref_v4_i8, True)]:
            if ref is None:
                continue
            t1 = time.perf_counter()
            if is_v4:
                ur, vr, _ = ref.refine(vel_f["u_ms"], vel_f["v_ms"], frames_r[0], frames_r[1], obs_r, fps=30.0, meters_per_pixel=0.01)
            else:
                ur, vr, _ = ref.refine(vel_f["u_ms"], vel_f["v_ms"], frames_r[0], obs_r, fps=30.0, meters_per_pixel=0.01)
            fps_p = round(8.0 / max(dt_f + (time.perf_counter() - t1), 1e-6), 1)
            epe = float(np.mean(np.hypot(ur[valid] - gt_u_r[valid], vr[valid] - gt_v_r[valid])))
            rows.append({"benchmark": ang_name, "unit": "m/s (RK2 GT)", "model": mlabel, "epe_mae": round(epe, 4), "rmse": 0.0, "mape_pct": 0.0, "cpu_fps": fps_p})
            print(f"[{ang_name:22s} | {mlabel:18s}] MAE={epe:.4f} m/s | FPS={fps_p:.1f}")

    csv_path = ROOT / "results" / "v4_final_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "unit", "model", "epe_mae", "rmse", "mape_pct", "cpu_fps"])
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {csv_path}")

    # Plot v4 comparison
    benches = list(dict.fromkeys(r["benchmark"] for r in rows))
    plot_models = ["dis_fast", "dis_medium", "neuflow_v2", "HydroNet_v3", "HydroNet_v4_FP32"]
    colors = ["#94a3b8", "#38bdf8", "#c084fc", "#f59e0b", "#22c55e"]
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")
    x = np.arange(len(benches))
    w = 0.16
    for idx, (m, col) in enumerate(zip(plot_models, colors)):
        vals = [next((r["epe_mae"] for r in rows if r["benchmark"] == b and r["model"] == m), 0.0) for b in benches]
        ax.bar(x + (idx - 2) * w, vals, w, label=m, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace("_GT", "").replace("_Glare", "") for b in benches], color="white", fontsize=9)
    ax.set_ylabel("True Metric Velocity MAE (m/s, lower is better)", color="white")
    ax.set_title("HydroCast v4.0 Unbiased Benchmark (True Bodart .dat Mantaflow GT + Rotated Glare OOD)", color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white", fontsize=8.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.25, color="#8b949e")
    plt.tight_layout()
    fig.savefig(ROOT / "docs" / "assets" / "v4_final_comparison.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("[SAVED] docs/assets/v4_final_comparison.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
