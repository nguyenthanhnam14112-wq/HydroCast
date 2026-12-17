"""Experiment 06: Unified benchmark comparing Classical CV, Pretrained DL (NeuFlow v2), and HydroNet (ONNX)."""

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

from hydrocast.dl_models import EWaSRWaterSegmenter
from hydrocast.evaluate import benchmark_against_ground_truth
from hydrocast.fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from hydrocast.habitat_score import compute_habitat_suitability, extract_cast_recommendations
from hydrocast.hydronet_infer import HydroNetONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.synthetic_bench import generate_synthetic_river_boulder
from hydrocast.visualize import render_cast_overlay


def main() -> int:
    results_dir = ROOT / "results"
    assets_dir = ROOT / "docs" / "assets"
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Glare-corrupted realistic synthetic test bench (unseen seed=777)
    bench = generate_synthetic_river_boulder(add_glare=True, seed=777)
    frames = bench["frames"]
    fps = float(bench["fps"])
    mpp = float(bench["meters_per_pixel"])

    candidates = [
        ("dis_fast (Classical)", "dis_fast", False, False),
        ("dis_fast + GlareFilter", "dis_fast", True, False),
        ("dis_medium + GlareFilter", "dis_medium", True, False),
        ("farneback + GlareFilter", "farneback", True, False),
        ("neuflow_v2 (DL ONNX)", "neuflow_v2", False, False),
        ("dis_fast + HydroNet (PINN-ONNX)", "dis_fast", False, True),
    ]

    hydronet_path = ROOT / "edge_model" / "hydronet.onnx"
    refiner = HydroNetONNXRefiner(hydronet_path) if hydronet_path.exists() else None

    rows = []
    for label, method, use_glare, use_hydronet in candidates:
        if use_hydronet and refiner is None:
            continue
        t0 = time.perf_counter()
        vel = compute_mean_velocity_field(
            frames, method=method, fps=fps, meters_per_pixel=mpp,
            use_glare_filter=use_glare, max_pairs=16,
        )
        u_ms, v_ms = vel["u_ms"], vel["v_ms"]
        if use_hydronet and refiner is not None:
            u_ms, v_ms, _ = refiner.refine(u_ms, v_ms, frames[0], bench["obstacle_mask"])
        elapsed = max(time.perf_counter() - t0, 1e-6)
        total_fps = round(float(vel["pairs_processed"]) / elapsed, 2)

        metrics = benchmark_against_ground_truth(
            u_ms, v_ms, bench["gt_u_ms"], bench["gt_v_ms"],
            bench["obstacle_mask"], bench["gt_eddy_mask"], bench["gt_seam_mask"],
            bench["gt_hsi"], meters_per_pixel=mpp,
        )
        row = {"pipeline": label, "cpu_fps": total_fps, **metrics}
        rows.append(row)
        print(
            f"[{label:32s}] MAE={row['epe_mae_ms']:.4f} m/s | "
            f"EddyF1={row['eddy_f1']:.3f} | SeamF1={row['seam_f1']:.3f} | FPS={total_fps:.1f}"
        )

    csv_path = results_dir / "dl_benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {csv_path}")

    # Plot 1: HydroNet Training Curve
    log_csv = results_dir / "hydronet_training_log.csv"
    if log_csv.exists():
        log_rows = list(csv.DictReader(log_csv.open("r", encoding="utf-8")))
        eps = [int(r["epoch"]) for r in log_rows]
        val_l1 = [float(r["val_vel_l1"]) for r in log_rows]
        raw_l1 = [float(r["raw_dis_fast_vel_l1"]) for r in log_rows]
        val_div = [float(r["val_div_res"]) for r in log_rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
        fig.patch.set_facecolor("#0e1117")
        for ax in (ax1, ax2):
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="white")
            ax.grid(True, linestyle="--", alpha=0.25, color="#8b949e")

        ax1.plot(eps, val_l1, color="#34d399", linewidth=2.2, label="HydroNet (PINN U-Net) Val L1")
        ax1.plot(eps, raw_l1, color="#f87171", linestyle="--", linewidth=1.8, label="Raw DIS-Fast Baseline")
        ax1.set_title("HydroNet Velocity Denoising Convergence", color="white", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Epoch", color="white")
        ax1.set_ylabel("Velocity L1 Error (m/s)", color="white")
        ax1.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white")

        ax2.plot(eps, val_div, color="#38bdf8", linewidth=2.2, label="Incompressibility Residual |div(v)|")
        ax2.set_title("Continuity Equation Residual (Physics Loss)", color="white", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Epoch", color="white")
        ax2.set_ylabel("Mean |du/dx + dv/dy| (s^-1)", color="white")
        ax2.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white")

        plt.tight_layout()
        fig.savefig(assets_dir / "hydronet_training_curve.png", dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)

    # Plot 2: DL vs Classical Pareto Frontier
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")
    palette = ["#94a3b8", "#38bdf8", "#22c55e", "#f59e0b", "#c084fc", "#f43f5e"]
    for idx, r in enumerate(rows):
        fps_v, mae_v = float(r["cpu_fps"]), float(r["epe_mae_ms"])
        ax.scatter(fps_v, mae_v, s=110, color=palette[idx % len(palette)], zorder=3)
        ax.annotate(
            f"{r['pipeline']}\n({fps_v:.1f} FPS, {mae_v:.3f} m/s)",
            (fps_v, mae_v), textcoords="offset points", xytext=(7, 5), color="white", fontsize=8,
        )
    ax.set_xlabel("CPU Throughput (FPS, higher is faster)", color="white")
    ax.set_ylabel("Glare-Bench Velocity MAE (m/s, lower is better)", color="white")
    ax.set_title("HydroCast v2: Classical CV vs. NeuFlow v2 vs. HydroNet (PINN-ONNX)", color="white", fontsize=11.5, fontweight="bold")
    ax.tick_params(colors="white")
    ax.grid(True, linestyle="--", alpha=0.25, color="#8b949e")
    plt.tight_layout()
    fig.savefig(assets_dir / "dl_vs_classical_pareto.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Plot 3: eWaSR-Lite Deep Water Segmentation + NeuFlow v2 on Real River
    real_vid = ROOT / "data" / "public" / "ngwerere_20191103.mp4"
    ewasr_path = ROOT / "data" / "models" / "ewasr_lite_mastr1325_384x512.onnx"
    if real_vid.exists() and ewasr_path.exists():
        cap = cv2.VideoCapture(str(real_vid))
        rframes = []
        while len(rframes) < 12:
            ok, fr = cap.read()
            if not ok:
                break
            rframes.append(cv2.resize(fr, (480, 270)))
        cap.release()
        if len(rframes) >= 4:
            seg = EWaSRWaterSegmenter(ewasr_path).segment(rframes[0])
            vel_nf = compute_mean_velocity_field(
                rframes, method="neuflow_v2", fps=30.0, meters_per_pixel=0.02, use_glare_filter=False, max_pairs=8
            )
            phys_nf = compute_physics_fields(vel_nf["u_ms"], vel_nf["v_ms"], meters_per_pixel=0.02)
            obs_dl = ~seg["water_mask"]
            eddy_nf, seam_nf = detect_eddy_and_seam_masks(phys_nf["speed_ms"], phys_nf["vorticity_s1"], phys_nf["shear_s1"], obs_dl)
            hsi_nf = compute_habitat_suitability(phys_nf["speed_ms"], phys_nf["vorticity_s1"], phys_nf["shear_s1"], obs_dl)
            spots_nf = extract_cast_recommendations(hsi_nf, phys_nf["u_ms"], phys_nf["v_ms"], obs_dl, top_k=3, meters_per_pixel=0.02)
            ov = render_cast_overlay(rframes[0], phys_nf["u_ms"], phys_nf["v_ms"], phys_nf["speed_ms"], eddy_nf, seam_nf, hsi_nf, spots_nf, obs_dl)

            seg_vis = rframes[0].copy()
            seg_vis[seg["water_mask"]] = (seg_vis[seg["water_mask"]] * 0.65 + np.array([180, 120, 20]) * 0.35).astype(np.uint8)
            seg_vis[seg["obstacle_mask"]] = (seg_vis[seg["obstacle_mask"]] * 0.65 + np.array([40, 60, 220]) * 0.35).astype(np.uint8)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
            fig.patch.set_facecolor("#0e1117")
            for ax in (ax1, ax2):
                ax.set_facecolor("#0e1117")
                ax.axis("off")
            ax1.imshow(cv2.cvtColor(seg_vis, cv2.COLOR_BGR2RGB))
            ax1.set_title("1. eWaSR-Lite ONNX Segmentation (Blue=Water, Red=Bank/Obstacle)", color="white", fontsize=10)
            ax2.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
            ax2.set_title("2. NeuFlow v2 ONNX Flow + Masked Cast Targets", color="white", fontsize=10)
            fig.suptitle("Deep Learning Pipeline on Ngwerere River (eWaSR-Lite + NeuFlow v2)", color="white", fontsize=12, fontweight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(assets_dir / "dl_segmentation_and_flow.png", dpi=150, facecolor=fig.get_facecolor())
            plt.close(fig)

    print("[DONE] DL benchmark & charts complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
