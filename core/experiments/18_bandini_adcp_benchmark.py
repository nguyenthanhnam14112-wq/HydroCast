"""Zero-shot validation on Bandini et al. (2021) — Zenodo 5149856 (5 real Nordic rivers).

Compares HydroCast (DIS-Medium & DIS-Med + HydroNet v6 INT8, 216 KB) zero-shot
against real in-situ ADCP / OTT MFpro current-meter / PIVlab surface velocity benchmarks.
"""

from __future__ import annotations

import json
import pathlib
import sys

import cv2
import numpy as np
import scipy.io

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.hydronet_infer import HydroNetV6ONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field


def main() -> None:
    base = ROOT / "data" / "bandini_5149856" / "Zenodo"
    v6_int8 = HydroNetV6ONNXRefiner(ROOT / "edge_model" / "hydronet_v6_int8.onnx")

    site_dirs = sorted([d for d in base.iterdir() if d.is_dir()])
    results = []

    for sdir in site_dirs:
        mp4s = list((sdir / "Video_PIV").glob("*.mp4"))
        if not mp4s:
            continue
        vid_path = mp4s[0]

        # Load ground-truth ADCP or MFpro + PIVlab reference
        gt_file = sdir / "ADCP.mat" if (sdir / "ADCP.mat").exists() else sdir / "MFpro.mat"
        gt_type = "ADCP" if gt_file.name == "ADCP.mat" else "OTT MFpro"
        gt_mat = scipy.io.loadmat(str(gt_file))
        gt_vel = np.asarray(gt_mat["vel_surf"], dtype=np.float64).ravel()
        gt_vel = gt_vel[np.isfinite(gt_vel) & (gt_vel >= 0.0)]
        dist_arr = np.asarray(gt_mat["distance"], dtype=np.float64).ravel()
        xs_width_m = float(np.nanmax(dist_arr) - np.nanmin(dist_arr))

        piv_mean = None
        if (sdir / "PIV.mat").exists():
            piv_mat = scipy.io.loadmat(str(sdir / "PIV.mat"))
            pv = np.asarray(piv_mat["v_surface_UAV"], dtype=np.float64).ravel()
            pv = pv[np.isfinite(pv) & (pv >= 0.0)]
            if pv.size > 0:
                piv_mean = round(float(np.mean(pv)), 4)

        cap = cv2.VideoCapture(str(vid_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        frames = []
        while len(frames) < 20:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            tw = 480
            if w != tw:
                fr = cv2.resize(fr, (tw, int(round(h * tw / float(w)))))
            frames.append(fr)
        cap.release()
        if len(frames) < 4:
            continue

        # Approximate nadir UAV scale across the river cross-section
        mpp = xs_width_m / float(frames[0].shape[1])

        vel_dis = compute_mean_velocity_field(
            frames, method="dis_medium", fps=fps, meters_per_pixel=mpp, use_glare_filter=True
        )
        res_v6 = v6_int8.refine_sequence(
            frames, base_method="dis_medium", fps=fps, meters_per_pixel=mpp, use_glare_filter=True, max_pairs=12
        )

        spd_dis = np.hypot(vel_dis["u_ms"], vel_dis["v_ms"])
        spd_v6 = np.hypot(res_v6["u_ms"], res_v6["v_ms"])
        # Active channel core (middle 70% of image to avoid static banks)
        hh, ww = spd_v6.shape
        roi = slice(int(hh * 0.15), int(hh * 0.85)), slice(int(ww * 0.15), int(ww * 0.85))
        dis_mean = float(np.mean(spd_dis[roi]))
        v6_mean = float(np.mean(spd_v6[roi]))

        gt_mean = float(np.mean(gt_vel))
        results.append(
            {
                "site": sdir.name.encode("ascii", "replace").decode("ascii"),
                "gt_sensor": gt_type,
                "xs_width_m": round(xs_width_m, 1),
                "gt_mean_ms": round(gt_mean, 4),
                "pivlab_mean_ms": piv_mean,
                "dis_medium_mean_ms": round(dis_mean, 4),
                "v6_int8_mean_ms": round(v6_mean, 4),
                "dis_abs_err_ms": round(abs(dis_mean - gt_mean), 4),
                "v6_int8_abs_err_ms": round(abs(v6_mean - gt_mean), 4),
            }
        )

    out = {
        "dataset": "Bandini et al. (2021) — Zenodo 5149856 (Zero-Shot Cross-Country Validation)",
        "sites": results,
        "overall_mae_dis_medium_ms": round(float(np.mean([r["dis_abs_err_ms"] for r in results])), 4),
        "overall_mae_v6_int8_ms": round(float(np.mean([r["v6_int8_abs_err_ms"] for r in results])), 4),
    }
    (ROOT / "results" / "bandini_adcp_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
