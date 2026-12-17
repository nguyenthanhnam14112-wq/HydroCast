"""Experiment 04: Generate publication-grade charts in docs/assets/."""

from __future__ import annotations

import csv
import pathlib
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from hydrocast.habitat_score import compute_habitat_suitability, extract_cast_recommendations
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.preprocess import detect_static_obstacles
from hydrocast.synthetic_bench import generate_synthetic_river_boulder
from hydrocast.visualize import render_cast_overlay, render_physics_panel


def plot_pareto(csv_path: pathlib.Path, out_path: pathlib.Path) -> None:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")

    colors = {"dis_fast": "#38bdf8", "dis_medium": "#22c55e", "farneback": "#f59e0b", "fft_lspiv": "#f43f5e"}
    for r in rows:
        m = r["method"]
        fps = float(r["cpu_fps"])
        mae = float(r["epe_mae_ms"])
        lo = float(r["epe_ci95_low"])
        hi = float(r["epe_ci95_high"])
        ax.errorbar(
            fps, mae, yerr=[[mae - lo], [hi - mae]],
            fmt="o", markersize=9, capsize=4, color=colors.get(m, "#ffffff"), label=m,
        )
        ax.annotate(
            f"{m}\n({fps:.1f} FPS, {mae:.3f} m/s)",
            (fps, mae),
            textcoords="offset points",
            xytext=(8, 6),
            color="white",
            fontsize=8.5,
        )

    ax.set_xlabel("CPU Throughput (FPS, higher is faster)", color="white", fontsize=10.5)
    ax.set_ylabel("Velocity Endpoint Error MAE (m/s, lower is better)", color="white", fontsize=10.5)
    ax.set_title("HydroCast Pareto Frontier: Speed vs. Velocity Accuracy (95% CI)", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.grid(True, linestyle="--", alpha=0.25, color="#8b949e")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_glare_ablation(csv_path: pathlib.Path, out_path: pathlib.Path) -> None:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    methods = sorted(set(r["method"] for r in rows), key=lambda x: ["dis_fast", "dis_medium", "farneback", "fft_lspiv"].index(x))
    raw_vals = [next(float(r["epe_mae_ms"]) for r in rows if r["method"] == m and r["use_glare_filter"] == "False") for m in methods]
    clean_vals = [next(float(r["epe_mae_ms"]) for r in rows if r["method"] == m and r["use_glare_filter"] == "True") for m in methods]

    x = np.arange(len(methods))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")

    b1 = ax.bar(x - w / 2, raw_vals, w, label="Raw (With Sun Glare)", color="#f87171")
    b2 = ax.bar(x + w / 2, clean_vals, w, label="Glare-Suppressed (Telea + CLAHE)", color="#34d399")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", color="white", fontsize=8.5, xytext=(0, 3), textcoords="offset points")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, color="white", fontsize=10)
    ax.set_ylabel("Velocity MAE (m/s, lower is better)", color="white", fontsize=10.5)
    ax.set_title("Ablation Study: Specular Sun-Glare Suppression Impact", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white")
    ax.grid(True, axis="y", linestyle="--", alpha=0.25, color="#8b949e")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_real_river_showcase(assets_dir: pathlib.Path) -> None:
    public_dir = ROOT / "data" / "public"
    pairs = [
        ("geul_control.mp4", "Geul River (pyorc Control)", 0.015),
        ("ngwerere_20191103.mp4", "Ngwerere River (pyorc Field Survey)", 0.020),
    ]
    if (public_dir / "geul_hommerich_ortho.mp4").exists():
        pairs[0] = ("geul_hommerich_ortho.mp4", "Geul River (Zenodo 15002591 Ortho)", 0.015)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")

    for ax, (fname, title, mpp) in zip(axes, pairs):
        ax.set_facecolor("#0e1117")
        ax.axis("off")
        vpath = public_dir / fname
        if not vpath.exists():
            continue
        cap = cv2.VideoCapture(str(vpath))
        frames = []
        while len(frames) < 25:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            if w > 480:
                fr = cv2.resize(fr, (480, int(round(h * 480.0 / w))))
            frames.append(fr)
        cap.release()
        if len(frames) < 4:
            continue

        obs = detect_static_obstacles(frames)
        vel = compute_mean_velocity_field(frames, method="dis_medium", fps=25.0, meters_per_pixel=mpp, use_glare_filter=True)
        phys = compute_physics_fields(vel["u_ms"], vel["v_ms"], meters_per_pixel=mpp)
        eddy, seam = detect_eddy_and_seam_masks(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs)
        hsi = compute_habitat_suitability(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs)
        spots = extract_cast_recommendations(hsi, phys["u_ms"], phys["v_ms"], obs, top_k=3, meters_per_pixel=mpp)
        ov = render_cast_overlay(frames[0], phys["u_ms"], phys["v_ms"], phys["speed_ms"], eddy, seam, hsi, spots, obs)
        ax.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color="white", fontsize=11, pad=6)

    fig.suptitle("HydroCast Real-River Microhabitat Mapping (Public Datasets)", color="white", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(assets_dir / "real_river_analysis.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    results_dir = ROOT / "results"
    assets_dir = ROOT / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    plot_pareto(results_dir / "benchmark_summary.csv", assets_dir / "pareto_fps_mae.png")
    plot_glare_ablation(results_dir / "glare_ablation.csv", assets_dir / "glare_ablation.png")

    bench = generate_synthetic_river_boulder(add_glare=False, seed=42)
    vel = compute_mean_velocity_field(
        bench["frames"], method="dis_medium", fps=float(bench["fps"]),
        meters_per_pixel=float(bench["meters_per_pixel"]), use_glare_filter=False,
    )
    phys = compute_physics_fields(vel["u_ms"], vel["v_ms"], meters_per_pixel=float(bench["meters_per_pixel"]))
    eddy, seam = detect_eddy_and_seam_masks(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], bench["obstacle_mask"])
    hsi = compute_habitat_suitability(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], bench["obstacle_mask"])
    spots = extract_cast_recommendations(hsi, phys["u_ms"], phys["v_ms"], bench["obstacle_mask"], top_k=3, meters_per_pixel=float(bench["meters_per_pixel"]))
    fig = render_physics_panel(
        bench["frames"][0], phys, eddy, seam, hsi, spots, bench["obstacle_mask"],
        title="HydroCast 4-Layer Physics Decomposition (DIS-Medium)",
        out_path=assets_dir / "physics_layers.png",
    )
    plt.close(fig)

    plot_real_river_showcase(assets_dir)
    print("[CHARTS] Generated all PNG charts in docs/assets/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
