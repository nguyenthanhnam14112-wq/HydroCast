"""Experiment 02: Ablation study on specular sun-glare suppression."""

from __future__ import annotations

import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.evaluate import benchmark_against_ground_truth
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.synthetic_bench import generate_synthetic_river_boulder

METHODS = ["dis_fast", "dis_medium", "farneback", "fft_lspiv"]


def main() -> int:
    bench_glare = generate_synthetic_river_boulder(add_glare=True, seed=99)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for method in METHODS:
        for use_glare in (False, True):
            vel = compute_mean_velocity_field(
                bench_glare["frames"],
                method=method,
                fps=float(bench_glare["fps"]),
                meters_per_pixel=float(bench_glare["meters_per_pixel"]),
                use_glare_filter=use_glare,
                use_stabilization=False,
            )
            metrics = benchmark_against_ground_truth(
                vel["u_ms"],
                vel["v_ms"],
                bench_glare["gt_u_ms"],
                bench_glare["gt_v_ms"],
                bench_glare["obstacle_mask"],
                bench_glare["gt_eddy_mask"],
                bench_glare["gt_seam_mask"],
                bench_glare["gt_hsi"],
                meters_per_pixel=float(bench_glare["meters_per_pixel"]),
            )
            label = "Glare-Suppressed" if use_glare else "Raw (No Filter)"
            row = {
                "method": method,
                "pipeline": label,
                "use_glare_filter": use_glare,
                "cpu_fps": vel["cpu_fps"],
                "epe_mae_ms": metrics["epe_mae_ms"],
                "epe_rmse_ms": metrics["epe_rmse_ms"],
                "eddy_f1": metrics["eddy_f1"],
                "seam_f1": metrics["seam_f1"],
            }
            rows.append(row)
            print(f"[{method:10s} | {label:16s}] MAE={row['epe_mae_ms']:.4f} m/s | EddyF1={row['eddy_f1']:.3f}")

    csv_path = results_dir / "glare_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[SAVED] {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
