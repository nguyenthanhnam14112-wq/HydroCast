"""Experiment 09: Unbiased OOD Validation (Rotated Flows, Bodart Held-Out 06..08 & Held-Out Real River)."""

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

from hydrocast.dl_models import DEFAULT_NEUFLOW_PATH, DEFAULT_RAFT_PATH, NeuFlowV2Estimator, RaftONNXEstimator
from hydrocast.fluid_physics import compute_physics_fields
from hydrocast.hydronet_infer import HydroNetONNXRefiner, HydroNetV3ONNXRefiner
from hydrocast.multidomain_data import rotate_flow_field
from hydrocast.optical_flow import compute_mean_velocity_field, estimate_flow
from hydrocast.preprocess import detect_static_obstacles
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def _eval_rotated_ood(ref_v2, ref_v3_tiny, ref_v3_base) -> list[dict]:
    """OOD Benchmark A: 90-deg downward & 180-deg right-to-left glare-corrupted river flows."""
    rows = []
    for angle_name, k_rot in [("90deg_Downward", 1), ("180deg_RightToLeft", 2)]:
        gen_w, gen_h = (320, 480) if (k_rot % 2 == 1) else (480, 320)
        bench = generate_synthetic_river_boulder(
            width=gen_w, height=gen_h, num_frames=12, fps=30.0, meters_per_pixel=0.01,
            u_inf_ms=1.25, add_glare=True, seed=888 + k_rot,
        )
        frames_r = [np.rot90(f, k_rot).copy() for f in bench["frames"]]
        _, gt_u_r, gt_v_r, obs_r = rotate_flow_field(
            bench["frames"][0], bench["gt_u_ms"], bench["gt_v_ms"], bench["obstacle_mask"], k_rot
        )
        valid = ~obs_r

        # Baselines
        for label, method in [("dis_fast (Classical)", "dis_fast"), ("dis_medium (Classical)", "dis_medium"), ("neuflow_v2 (DL ONNX)", "neuflow_v2")]:
            vel = compute_mean_velocity_field(
                frames_r, method=method, fps=30.0, meters_per_pixel=0.01, use_glare_filter=False, max_pairs=8
            )
            epe = float(np.mean(np.hypot(vel["u_ms"][valid] - gt_u_r[valid], vel["v_ms"][valid] - gt_v_r[valid])))
            rows.append({"benchmark": f"Rotated_{angle_name}", "model": label, "epe_mae_ms": round(epe, 4), "cpu_fps": vel["cpu_fps"]})

        # Refine DIS-Fast with v2 vs v3-Tiny vs v3-Base
        t_fast = time.perf_counter()
        vel_fast = compute_mean_velocity_field(
            frames_r, method="dis_fast", fps=30.0, meters_per_pixel=0.01, use_glare_filter=False, max_pairs=8
        )
        fast_elapsed = time.perf_counter() - t_fast

        for label, ref, is_v3 in [
            ("HydroNet_v2 (Old)", ref_v2, False),
            ("HydroNet_v3_Tiny (PINN-ONNX)", ref_v3_tiny, True),
            ("HydroNet_v3_Base (PINN-ONNX)", ref_v3_base, True),
        ]:
            if ref is None:
                continue
            t1 = time.perf_counter()
            if is_v3:
                u_r, v_r, _ = ref.refine(vel_fast["u_ms"], vel_fast["v_ms"], frames_r[0], obs_r, fps=30.0, meters_per_pixel=0.01)
            else:
                u_r, v_r, _ = ref.refine(vel_fast["u_ms"], vel_fast["v_ms"], frames_r[0], obs_r)
            tot_fps = round(8.0 / max(fast_elapsed + (time.perf_counter() - t1), 1e-6), 2)
            epe = float(np.mean(np.hypot(u_r[valid] - gt_u_r[valid], v_r[valid] - gt_v_r[valid])))
            rows.append({"benchmark": f"Rotated_{angle_name}", "model": label, "epe_mae_ms": round(epe, 4), "cpu_fps": tot_fps})
    return rows


def _eval_external_ood(ref_v2, ref_v3_tiny, ref_v3_base) -> list[dict]:
    """OOD Benchmark B: Held-out Bodart 06..08 & held-out real river geul_control.mp4 vs NeuFlow+RAFT consensus."""
    neuflow = NeuFlowV2Estimator(DEFAULT_NEUFLOW_PATH) if DEFAULT_NEUFLOW_PATH.exists() else None
    raft = RaftONNXEstimator(DEFAULT_RAFT_PATH) if DEFAULT_RAFT_PATH.exists() else None
    if neuflow is None:
        return []

    ood_videos = []
    geul_ctrl = ROOT / "data" / "public" / "geul_control.mp4"
    if geul_ctrl.exists():
        ood_videos.append(("HeldOut_Real_GeulControl", geul_ctrl))

    bodart_dir = ROOT / "data" / "bodart_6956608"
    if bodart_dir.exists():
        for vp in sorted(bodart_dir.rglob("*.mp4")):
            if any(tag in vp.as_posix().lower() for tag in ("06_", "07_", "08_")):
                ood_videos.append((f"HeldOut_Bodart_{vp.stem}", vp))

    rows = []
    for bname, vpath in ood_videos:
        cap = cv2.VideoCapture(str(vpath))
        frames = []
        while len(frames) < 12:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(fr, (320, 180)))
        cap.release()
        if len(frames) < 4:
            continue

        obs = detect_static_obstacles(frames)
        # Pseudo-GT on OOD video: NeuFlow v2 (or average of NeuFlow v2 + RAFT where both agree < 0.75 px)
        f0, f1 = frames[0], frames[1]
        u_nf, v_nf = neuflow.estimate(f0, f1)
        if raft is not None:
            u_rf, v_rf = raft.estimate(f0, f1)
            agree = np.hypot(u_nf - u_rf, v_nf - v_rf) < 0.75
            u_ref_gt = 0.5 * (u_nf + u_rf)
            v_ref_gt = 0.5 * (v_nf + v_rf)
            valid = (~obs) & agree
        else:
            u_ref_gt, v_ref_gt = u_nf, v_nf
            valid = ~obs

        if int(np.sum(valid)) < 100:
            valid = ~obs

        g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)

        t0 = time.perf_counter()
        u_fast, v_fast = estimate_flow(g0, g1, method="dis_fast")
        fast_dt = time.perf_counter() - t0
        epe_fast = float(np.mean(np.hypot(u_fast[valid] - u_ref_gt[valid], v_fast[valid] - v_ref_gt[valid])))
        rows.append({"benchmark": bname, "model": "dis_fast (Classical)", "epe_mae_ms": round(epe_fast, 4), "cpu_fps": round(1.0 / max(fast_dt, 1e-6), 1)})

        t_m = time.perf_counter()
        u_med, v_med = estimate_flow(g0, g1, method="dis_medium")
        med_dt = time.perf_counter() - t_m
        epe_med = float(np.mean(np.hypot(u_med[valid] - u_ref_gt[valid], v_med[valid] - v_ref_gt[valid])))
        rows.append({"benchmark": bname, "model": "dis_medium (Classical)", "epe_mae_ms": round(epe_med, 4), "cpu_fps": round(1.0 / max(med_dt, 1e-6), 1)})

        for label, ref, is_v3 in [
            ("HydroNet_v2 (Old)", ref_v2, False),
            ("HydroNet_v3_Tiny (PINN-ONNX)", ref_v3_tiny, True),
            ("HydroNet_v3_Base (PINN-ONNX)", ref_v3_base, True),
        ]:
            if ref is None:
                continue
            t1 = time.perf_counter()
            if is_v3:
                # Pass scale=1.0 so output stays in pixel/frame space directly
                u_r, v_r, _ = ref.refine(u_fast, v_fast, f0, obs, fps=1.0, meters_per_pixel=1.0)
            else:
                u_r, v_r, _ = ref.refine(u_fast, v_fast, f0, obs)
            dt = fast_dt + (time.perf_counter() - t1)
            epe = float(np.mean(np.hypot(u_r[valid] - u_ref_gt[valid], v_r[valid] - v_ref_gt[valid])))
            rows.append({"benchmark": bname, "model": label, "epe_mae_ms": round(epe, 4), "cpu_fps": round(1.0 / max(dt, 1e-6), 1)})
    return rows


def main() -> int:
    v2_p = ROOT / "edge_model" / "hydronet.onnx"
    v3_t_p = ROOT / "edge_model" / "hydronet_v3_tiny.onnx"
    v3_b_p = ROOT / "edge_model" / "hydronet_v3.onnx"

    ref_v2 = HydroNetONNXRefiner(v2_p) if v2_p.exists() else None
    ref_v3_tiny = HydroNetV3ONNXRefiner(v3_t_p) if v3_t_p.exists() else None
    ref_v3_base = HydroNetV3ONNXRefiner(v3_b_p) if v3_b_p.exists() else None

    rows = _eval_rotated_ood(ref_v2, ref_v3_tiny, ref_v3_base)
    rows.extend(_eval_external_ood(ref_v2, ref_v3_tiny, ref_v3_base))

    for r in rows:
        print(f"[{r['benchmark']:26s} | {r['model']:28s}] err={r['epe_mae_ms']:.4f} | FPS={r['cpu_fps']:.1f}")

    out_csv = ROOT / "results" / "ood_benchmark_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "model", "epe_mae_ms", "cpu_fps"])
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {out_csv}")

    # Plot OOD v2 vs v3 comparison
    benches = list(dict.fromkeys(r["benchmark"] for r in rows))
    models_plot = ["dis_fast (Classical)", "HydroNet_v2 (Old)", "HydroNet_v3_Tiny (PINN-ONNX)", "HydroNet_v3_Base (PINN-ONNX)"]
    colors = ["#94a3b8", "#f87171", "#38bdf8", "#22c55e"]

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")
    x = np.arange(len(benches))
    w = 0.20

    for idx, (m, col) in enumerate(zip(models_plot, colors)):
        vals = [next((r["epe_mae_ms"] for r in rows if r["benchmark"] == b and r["model"] == m), 0.0) for b in benches]
        ax.bar(x + (idx - 1.5) * w, vals, w, label=m, color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([b.replace("HeldOut_", "").replace("Rotated_", "Rot ") for b in benches], color="white", fontsize=8.5, rotation=15)
    ax.set_ylabel("OOD Endpoint Error (lower is better)", color="white")
    ax.set_title("Unbiased Zero-Shot OOD Benchmark: HydroNet v2 vs. Multi-Domain 360° HydroNet v3", color="white", fontsize=11.5, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white", fontsize=8.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.25, color="#8b949e")
    plt.tight_layout()
    fig.savefig(ROOT / "docs" / "assets" / "ood_v2_vs_v3_comparison.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("[SAVED] docs/assets/ood_v2_vs_v3_comparison.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
