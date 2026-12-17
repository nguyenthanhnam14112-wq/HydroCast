"""Experiment 07: Quantitative validation of 3D-FFT wind-wave separation, Stumpf bathymetry & stillwater fallback."""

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

from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.stillwater_bathymetry import (
    analyze_stillwater_habitat,
    compute_flow_confidence,
    estimate_relative_depth_stumpf,
)
from hydrocast.wave_dispersion import estimate_current_3dfft, generate_wind_corrupted_stream


def main() -> int:
    results_dir = ROOT / "results"
    assets_dir = ROOT / "docs" / "assets"
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Wind-opposition stress test: true_u = +1.0 m/s, opposing wind waves (wind_dir=-1)
    wind_amps = [0.0, 25.0, 50.0, 80.0]
    methods = ["dis_fast", "dis_medium", "farneback", "fft_lspiv", "3dfft_dispersion"]
    rows = []
    spectrum_sample = None

    for amp in wind_amps:
        sim = generate_wind_corrupted_stream(
            width=160, height=160, num_frames=48, fps=20.0, meters_per_pixel=0.04,
            true_u_ms=1.0, wind_wave_amp=amp, wind_dir=-1, depth_m=1.0, seed=42,
        )
        frames = sim["frames"]
        true_u = float(sim["true_u_ms"])

        for m in methods:
            if m == "3dfft_dispersion":
                res = estimate_current_3dfft(
                    frames, fps=float(sim["fps"]), meters_per_pixel=float(sim["meters_per_pixel"]), depth_m=1.0
                )
                pred_u = float(res["u_ms"])
                pred_v = float(res["v_ms"])
                if amp == 50.0:
                    spectrum_sample = res
            else:
                vel = compute_mean_velocity_field(
                    frames, method=m, fps=float(sim["fps"]), meters_per_pixel=float(sim["meters_per_pixel"]),
                    use_glare_filter=False, max_pairs=20,
                )
                pred_u = float(np.median(vel["u_ms"][24:-24, 24:-24]))
                pred_v = float(np.median(vel["v_ms"][24:-24, 24:-24]))

            abs_err = abs(pred_u - true_u)
            rows.append(
                {
                    "wind_wave_amp": amp,
                    "method": m,
                    "true_u_ms": true_u,
                    "pred_u_ms": round(pred_u, 4),
                    "pred_v_ms": round(pred_v, 4),
                    "abs_err_ms": round(abs_err, 4),
                }
            )
            print(f"[WIND amp={amp:4.0f} | {m:16s}] pred_u={pred_u:+.3f} m/s (true={true_u:+.2f}) | err={abs_err:.3f} m/s")

    csv_path = results_dir / "wind_separation_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {csv_path}")

    # Plot 1: 3D-FFT (omega, kx) dispersion separation + Error vs Wind Amplitude
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="white")

    if spectrum_sample is not None:
        om = spectrum_sample["omega_axis"]
        kx = spectrum_sample["kx_axis"]
        sp = spectrum_sample["spectrum_2d"]
        ax1.imshow(
            sp,
            extent=[float(kx[0]), float(kx[-1]), float(om[0]), float(om[-1])],
            aspect="auto",
            origin="lower",
            cmap="inferno",
        )
        kx_line = np.linspace(-20, 20, 200)
        u_est = float(spectrum_sample["u_ms"])
        # Non-dispersive advective line: omega = -kx * U
        ax1.plot(kx_line, -kx_line * u_est, color="#22c55e", linestyle="--", linewidth=1.8, label=f"Advective Plane (U={u_est:.2f} m/s)")
        ax1.set_xlim(-20, 20)
        ax1.set_ylim(-35, 35)
        ax1.set_xlabel("Wavenumber kx (rad/m)", color="white")
        ax1.set_ylabel("Angular Frequency omega (rad/s)", color="white")
        ax1.set_title("3D-FFT Slice: Bulk Current vs. Wind Wave Branches", color="white", fontsize=11, fontweight="bold")
        ax1.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white", loc="upper right")

    palette = {"dis_fast": "#94a3b8", "dis_medium": "#38bdf8", "farneback": "#f59e0b", "fft_lspiv": "#c084fc", "3dfft_dispersion": "#22c55e"}
    for m in methods:
        xs = [r["wind_wave_amp"] for r in rows if r["method"] == m]
        ys = [r["abs_err_ms"] for r in rows if r["method"] == m]
        lw = 2.6 if m == "3dfft_dispersion" else 1.6
        ax2.plot(xs, ys, marker="o", linewidth=lw, color=palette[m], label=m)
    ax2.set_xlabel("Opposing Wind-Wave Amplitude (pixel intensity)", color="white")
    ax2.set_ylabel("Bulk Current Error |U_pred - U_true| (m/s)", color="white")
    ax2.set_title("Wind-Wave Bias: Standard Flow vs. 3D-FFT Dispersion", color="white", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.25, color="#8b949e")
    ax2.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white")

    plt.tight_layout()
    fig.savefig(assets_dir / "wind_dispersion_separation.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Stillwater & Stumpf Relative Bathymetry demo on geul_control.mp4 + synthetic mirror pond
    real_vid = ROOT / "data" / "public" / "geul_control.mp4"
    if real_vid.exists():
        cap = cv2.VideoCapture(str(real_vid))
        ok1, f1 = cap.read()
        ok2, f2 = cap.read()
        cap.release()
        if ok1 and ok2:
            f1 = cv2.resize(f1, (480, 270))
            f2 = cv2.resize(f2, (480, 270))
            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
            conf = compute_flow_confidence(g1, g2)
            sw = analyze_stillwater_habitat(f1)

            fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), dpi=150)
            fig.patch.set_facecolor("#0e1117")
            for ax in axes:
                ax.set_facecolor("#0e1117")
                ax.axis("off")

            axes[0].imshow(conf["confidence_map"], cmap="viridis", vmin=0, vmax=1)
            axes[0].set_title(f"1. FB-Consistency Confidence (mean={conf['mean_confidence']:.2f})", color="white", fontsize=10)

            axes[1].imshow(sw["relative_depth"], cmap="ocean")
            axes[1].set_title(f"2. Stumpf RGB Relative Depth (shadow={sw['shadow_pct']:.1f}%)", color="white", fontsize=10)

            axes[2].imshow(cv2.cvtColor(f1, cv2.COLOR_BGR2RGB))
            axes[2].imshow(sw["stillwater_hsi"], cmap="magma", alpha=0.45)
            for s in sw["spots"]:
                axes[2].scatter([s["target_x"]], [s["target_y"]], s=90, c="cyan", edgecolors="black")
            axes[2].set_title("3. Stillwater Structure HSI (Cover + Shade + Drop-off)", color="white", fontsize=10)

            fig.suptitle("HydroCast v2.1: Signal Confidence Guard, Relative Bathymetry & Stillwater Fallback", color="white", fontsize=12, fontweight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.92])
            fig.savefig(assets_dir / "stillwater_and_confidence.png", dpi=150, facecolor=fig.get_facecolor())
            plt.close(fig)

    print("[DONE] Hard-limits validation & charts saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
