"""Quantitative validation of Manning velocity-to-depth inversion on Bandini et al. (2021) bathymetry.

Evaluates our turbid-water Manning depth proxy against real measured cross-section depths
(`depth_AT_Vsurf` in `PIV.mat`) across all 5 Nordic rivers in Zenodo 5149856.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import scipy.io
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main() -> None:
    base = ROOT / "data" / "bandini_5149856" / "Zenodo"
    rows = []
    for sdir in sorted([d for d in base.iterdir() if d.is_dir()]):
        piv_p = sdir / "PIV.mat"
        if not piv_p.exists():
            continue
        mat = scipy.io.loadmat(str(piv_p))
        if "depth_AT_Vsurf" not in mat or "v_surface_UAV" not in mat:
            continue
        depth = np.asarray(mat["depth_AT_Vsurf"], dtype=np.float64).ravel()
        vel = np.asarray(mat["v_surface_UAV"], dtype=np.float64).ravel()
        n = min(len(depth), len(vel))
        depth, vel = depth[:n], vel[:n]
        valid = np.isfinite(depth) & np.isfinite(vel) & (depth > 0.05) & (depth < 15.0) & (vel >= 0.0)
        depth, vel = depth[valid], vel[valid]
        if len(depth) < 5:
            continue

        anchor_m = float(np.mean(depth))
        med_v = max(float(np.median(vel)), 0.08)
        pred_depth = anchor_m * np.clip((vel / med_v) ** 1.5, 0.45, 1.65)

        mae_m = float(np.mean(np.abs(pred_depth - depth)))
        baseline_mae_m = float(np.mean(np.abs(anchor_m - depth)))
        rho, p_val = spearmanr(pred_depth, depth)

        rows.append(
            {
                "site": sdir.name.encode("ascii", "replace").decode("ascii"),
                "n_points": int(len(depth)),
                "mean_true_depth_m": round(anchor_m, 3),
                "manning_mae_m": round(mae_m, 3),
                "constant_mean_mae_m": round(baseline_mae_m, 3),
                "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else 0.0,
                "p_value": round(float(p_val), 4) if np.isfinite(p_val) else 1.0,
            }
        )

    out = {
        "dataset": "Bandini et al. (2021) — Zenodo 5149856 (PIV.mat measured depth_AT_Vsurf)",
        "sites": rows,
        "overall_manning_mae_m": round(float(np.mean([r["manning_mae_m"] for r in rows])), 3),
        "overall_constant_mean_mae_m": round(float(np.mean([r["constant_mean_mae_m"] for r in rows])), 3),
    }
    (ROOT / "results" / "bandini_depth_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
