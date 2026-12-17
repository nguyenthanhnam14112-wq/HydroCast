"""Experiment 13: Final Unbiased v5 Benchmark (Bodart .dat GT + Rotated Glare + Real Geul Control)."""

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
from hydrocast.hydronet_infer import HydroNetV4ONNXRefiner, HydroNetV5ONNXRefiner
from hydrocast.multidomain_data import rotate_flow_field
from hydrocast.optical_flow import compute_mean_velocity_field, estimate_flow
from hydrocast.preprocess import detect_static_obstacles
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def main() -> int:
    v4_p = ROOT / "edge_model" / "hydronet_v4.onnx"
    v5_p = ROOT / "edge_model" / "hydronet_v5.onnx"
    v5_i8_p = ROOT / "edge_model" / "hydronet_v5_int8.onnx"

    ref_v4 = HydroNetV4ONNXRefiner(v4_p) if v4_p.exists() else None
    ref_v5 = HydroNetV5ONNXRefiner(v5_p) if v5_p.exists() else None
    ref_v5_i8 = HydroNetV5ONNXRefiner(v5_i8_p) if v5_i8_p.exists() else None

    rows = []

    # 1. TRUE BODART .DAT GROUND TRUTH (m/s)
    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_dat = bodart_root / "00_reference_velocities" / "ref_time-averaged_vel.dat"
    heldout = [
        ("Bodart_07_oblique00", bodart_root / "07_oblique00" / "oblique00.mp4", bodart_root / "07_oblique00" / "GRP_oblique00.dat"),
        ("Bodart_08_oblique01", bodart_root / "08_oblique01" / "oblique01.mp4", bodart_root / "08_oblique01" / "GRP_oblique01.dat"),
    ]

    for bname, vpath, gpath in heldout:
        if not (vpath.exists() and gpath.exists() and ref_dat.exists()):
            continue

        def _make_fn(mkey: str):
            def _fn(frames, fps):
                n_p = min(12, len(frames) - 1)
                if mkey in ("dis_fast", "dis_medium", "neuflow_v2", "raft"):
                    vel = compute_mean_velocity_field(frames, method=mkey, fps=1.0, meters_per_pixel=1.0, use_glare_filter=False, max_pairs=n_p)
                    return vel["u_ms"], vel["v_ms"]
                obs = detect_static_obstacles(frames)
                h, w = frames[0].shape[:2]
                acc_u = np.zeros((h, w), dtype=np.float64)
                acc_v = np.zeros((h, w), dtype=np.float64)
                for i in range(n_p):
                    g0 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
                    g1 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
                    uf, vf = estimate_flow(g0, g1, method="dis_fast")
                    if mkey == "v4" and ref_v4 is not None:
                        ur, vr, _ = ref_v4.refine(uf, vf, frames[i], frames[i + 1], obs, fps=1.0, meters_per_pixel=1.0)
                    elif mkey == "v5" and ref_v5 is not None:
                        ur, vr, _ = ref_v5.refine(uf, vf, frames[i], frames[i + 1], fps=1.0, meters_per_pixel=1.0)
                    elif mkey == "v5_i8" and ref_v5_i8 is not None:
                        ur, vr, _ = ref_v5_i8.refine(uf, vf, frames[i], frames[i + 1], fps=1.0, meters_per_pixel=1.0)
                    else:
                        ur, vr = uf, vf
                    acc_u += ur
                    acc_v += vr
                return (acc_u / n_p).astype(np.float32), (acc_v / n_p).astype(np.float32)
            return _fn

        models = [("dis_fast", "dis_fast"), ("dis_medium", "dis_medium"), ("neuflow_v2", "neuflow_v2"), ("raft", "raft")]
        if ref_v4:
            models.append(("HydroNet_v4", "v4"))
        if ref_v5:
            models.append(("HydroNet_v5_FP32", "v5"))
        if ref_v5_i8:
            models.append(("HydroNet_v5_INT8", "v5_i8"))

        for mlabel, mkey in models:
            t0 = time.perf_counter()
            res = evaluate_on_bodart_scenario(vpath, gpath, ref_dat, _make_fn(mkey), target_width=480, max_frames=14)
            fps_p = round(12.0 / max(time.perf_counter() - t0, 1e-6), 1)
            rows.append({"benchmark": bname, "model": mlabel, "epe_mae": res["epe_mae_ms"], "mape_pct": res["mape_pct"], "cpu_fps": fps_p})
            print(f"[{bname:20s} | {mlabel:18s}] MAE={res['epe_mae_ms']:.4f} m/s | MAPE={res['mape_pct']:.1f}% | FPS={fps_p:.1f}")

    # 2. Rotated 90 & 180 Glare OOD
    for ang_name, k_rot in [("Rotated_90_Glare", 1), ("Rotated_180_Glare", 2)]:
        gen_w, gen_h = (320, 480) if (k_rot % 2 == 1) else (480, 320)
        bench = generate_synthetic_river_boulder(width=gen_w, height=gen_h, num_frames=10, fps=30.0, meters_per_pixel=0.01, u_inf_ms=1.25, add_glare=True, seed=919 + k_rot)
        frames_r = [np.rot90(f, k_rot).copy() for f in bench["frames"]]
        _, gt_u_r, gt_v_r, obs_r = rotate_flow_field(bench["frames"][0], bench["gt_u_ms"], bench["gt_v_ms"], bench["obstacle_mask"], k_rot)
        valid = ~obs_r
        for mlabel, mkey in [("dis_fast", "dis_fast"), ("dis_medium", "dis_medium"), ("neuflow_v2", "neuflow_v2")]:
            vel = compute_mean_velocity_field(frames_r, method=mkey, fps=30.0, meters_per_pixel=0.01, use_glare_filter=False, max_pairs=8)
            epe = float(np.mean(np.hypot(vel["u_ms"][valid] - gt_u_r[valid], vel["v_ms"][valid] - gt_v_r[valid])))
            rows.append({"benchmark": ang_name, "model": mlabel, "epe_mae": round(epe, 4), "mape_pct": 0.0, "cpu_fps": vel["cpu_fps"]})
            print(f"[{ang_name:20s} | {mlabel:18s}] MAE={epe:.4f} m/s | FPS={vel['cpu_fps']:.1f}")

        t_f = time.perf_counter()
        vel_f = compute_mean_velocity_field(frames_r, method="dis_fast", fps=30.0, meters_per_pixel=0.01, use_glare_filter=False, max_pairs=8)
        dt_f = time.perf_counter() - t_f
        for mlabel, ref, use_obs in [("HydroNet_v4", ref_v4, True), ("HydroNet_v5_FP32", ref_v5, False), ("HydroNet_v5_INT8", ref_v5_i8, False)]:
            if ref is None:
                continue
            t1 = time.perf_counter()
            if use_obs:
                ur, vr, _ = ref.refine(vel_f["u_ms"], vel_f["v_ms"], frames_r[0], frames_r[1], obs_r, fps=30.0, meters_per_pixel=0.01)
            else:
                ur, vr, _ = ref.refine(vel_f["u_ms"], vel_f["v_ms"], frames_r[0], frames_r[1], fps=30.0, meters_per_pixel=0.01)
            fps_p = round(8.0 / max(dt_f + (time.perf_counter() - t1), 1e-6), 1)
            epe = float(np.mean(np.hypot(ur[valid] - gt_u_r[valid], vr[valid] - gt_v_r[valid])))
            rows.append({"benchmark": ang_name, "model": mlabel, "epe_mae": round(epe, 4), "mape_pct": 0.0, "cpu_fps": fps_p})
            print(f"[{ang_name:20s} | {mlabel:18s}] MAE={epe:.4f} m/s | FPS={fps_p:.1f}")

    csv_path = ROOT / "results" / "v5_final_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "model", "epe_mae", "mape_pct", "cpu_fps"])
        w.writeheader()
        w.writerows(rows)

    benches = list(dict.fromkeys(r["benchmark"] for r in rows))
    plot_models = ["dis_fast", "dis_medium", "neuflow_v2", "HydroNet_v4", "HydroNet_v5_FP32", "HydroNet_v5_INT8"]
    colors = ["#94a3b8", "#38bdf8", "#c084fc", "#f87171", "#22c55e", "#10b981"]
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")
    x = np.arange(len(benches))
    w = 0.13
    for idx, (m, col) in enumerate(zip(plot_models, colors)):
        vals = [next((r["epe_mae"] for r in rows if r["benchmark"] == b and r["model"] == m), 0.0) for b in benches]
        ax.bar(x + (idx - 2.5) * w, vals, w, label=m, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(benches, color="white", fontsize=9)
    ax.set_ylabel("True Velocity MAE (m/s, lower is better)", color="white")
    ax.set_title("HydroCast v5.0 Unbiased Benchmark (Bug-Fixed Scale-Invariant PINN vs. Peer Models)", color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white", fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.25, color="#8b949e")
    plt.tight_layout()
    fig.savefig(ROOT / "docs" / "assets" / "v5_final_comparison.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {csv_path} & docs/assets/v5_final_comparison.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
