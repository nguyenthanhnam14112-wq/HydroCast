"""Experiment 01: Evaluate velocimetry methods on the synthetic river-boulder benchmark."""

from __future__ import annotations

import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.evaluate import benchmark_against_ground_truth
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.synthetic_bench import generate_synthetic_river_boulder

METHODS = ["dis_fast", "dis_medium", "farneback", "fft_lspiv"]


def main() -> int:
    bench = generate_synthetic_river_boulder(add_glare=False, seed=42)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for method in METHODS:
        vel = compute_mean_velocity_field(
            bench["frames"],
            method=method,
            fps=float(bench["fps"]),
            meters_per_pixel=float(bench["meters_per_pixel"]),
            use_glare_filter=False,
            use_stabilization=False,
        )
        metrics = benchmark_against_ground_truth(
            vel["u_ms"],
            vel["v_ms"],
            bench["gt_u_ms"],
            bench["gt_v_ms"],
            bench["obstacle_mask"],
            bench["gt_eddy_mask"],
            bench["gt_seam_mask"],
            bench["gt_hsi"],
            meters_per_pixel=float(bench["meters_per_pixel"]),
        )
        row = {
            "method": method,
            "cpu_fps": vel["cpu_fps"],
            "elapsed_s": vel["elapsed_s"],
            **metrics,
        }
        rows.append(row)
        print(
            f"[{method:10s}] MAE={row['epe_mae_ms']:.4f} m/s "
            f"(95% CI {row['epe_ci95_low']:.4f}-{row['epe_ci95_high']:.4f}) | "
            f"EddyF1={row['eddy_f1']:.3f} | SeamF1={row['seam_f1']:.3f} | "
            f"HSI@Top10={row['hsi_top10_precision']:.3f} | FPS={row['cpu_fps']:.1f}"
        )

    csv_path = results_dir / "benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = results_dir / "synthetic_metrics.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[SAVED] {csv_path} & {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
