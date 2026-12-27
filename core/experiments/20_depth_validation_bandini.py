"""Quantitative validation of riffle-guarded damped Manning inversion on Bandini et al. (2021) bathymetry.

Evaluates `compute_riffle_guarded_manning_depth_1d` against measured cross-section depths
(`depth_AT_Vsurf` in `PIV.mat`) across all 5 Nordic rivers in Zenodo 5149856.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import scipy.io
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bandini_eval import normalize_bandini_site_name
from hydrocast.stillwater_bathymetry import compute_riffle_guarded_manning_depth_1d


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
        pred_depth, mode, vel_cv = compute_riffle_guarded_manning_depth_1d(vel, anchor_m)

        mae_m = float(np.mean(np.abs(pred_depth - depth)))
        baseline_mae_m = float(np.mean(np.abs(anchor_m - depth)))
        if float(np.std(pred_depth)) < 1e-6:
            rho, p_val = 0.0, 1.0
        else:
            r_raw, p_raw = spearmanr(pred_depth, depth)
            rho = float(r_raw) if np.isfinite(r_raw) else 0.0
            p_val = float(p_raw) if np.isfinite(p_raw) else 1.0

        rows.append(
            {
                "site": normalize_bandini_site_name(sdir.name),
                "n_points": int(len(depth)),
                "mode": mode,
                "vel_cv": vel_cv,
                "mean_true_depth_m": round(anchor_m, 3),
                "manning_mae_m": round(mae_m, 3),
                "constant_mean_mae_m": round(baseline_mae_m, 3),
                "spearman_rho": round(rho, 4),
                "p_value": round(p_val, 4),
            }
        )

    out = {
        "dataset": "Bandini et al. (2021) — Zenodo 5149856 (PIV.mat measured depth_AT_Vsurf)",
        "oracle_anchor_caveat": "Evaluates relative cross-sectional bathymetry profile given known reach-mean depth anchor_m (not blind absolute depth).",
        "sites": rows,
        "overall_manning_mae_m": round(float(np.mean([r["manning_mae_m"] for r in rows])), 3),
        "overall_constant_mean_mae_m": round(float(np.mean([r["constant_mean_mae_m"] for r in rows])), 3),
    }
    (ROOT / "results" / "bandini_depth_validation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
