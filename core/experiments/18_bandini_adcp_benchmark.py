"""Zero-shot validation on Bandini et al. (2021) — Zenodo 5149856 (Nordic rivers, v7 fixed protocol).

Fixes applied via hydrocast.bandini_eval:
  - SHA-256 + distance-array duplicate guard: excludes Ätran (corrupted Kilan MFpro.mat copy)
    from the 4-river in-situ ADCP/MFpro MAE and evaluates Ätran separately vs. PIV.mat (46.6 m).
  - Krokån MFpro.mat vel_0_2 reference when vel_surf exhibits probe dropout.
  - Nadir water mask + flow-perpendicular cross-section width for metric m/px.
  - FB-consistency-gated adaptive stride (TRiVIA 2.1 principle) + equal max_pairs=12.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bandini_eval import (
    compute_nadir_water_mask_and_mpp,
    load_bandini_sites,
    read_bandini_clip,
)
from hydrocast.dl_models import segment_nadir_water
from hydrocast.hydronet_infer import HydroNetV7ONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field


def main() -> None:
    base = ROOT / "data" / "bandini_5149856" / "Zenodo"
    v7_path = ROOT / "edge_model" / "hydronet_v7.onnx"
    v7_refiner = HydroNetV7ONNXRefiner(v7_path) if v7_path.exists() else None

    sites = load_bandini_sites(base)
    valid_adcp_rows = []
    excluded_piv_rows = []

    for meta in sites:
        frames, fps = read_bandini_clip(meta["video_path"], target_width=480, max_frames=48)
        if len(frames) < 4:
            continue

        # Pre-segment nadir water BEFORE adaptive striding so static banks do not dominate median disp
        pre_water_mask = segment_nadir_water(frames)["water_mask"]
        static_mask = ~pre_water_mask

        # Initial pixel-space flow with stabilization + masked FB-gated adaptive stride
        vel_px = compute_mean_velocity_field(
            frames,
            method="dis_medium",
            fps=1.0,
            meters_per_pixel=1.0,
            use_glare_filter=True,
            use_stabilization=True,
            max_pairs=12,
            stride="auto",
            static_mask=static_mask,
        )
        stride_used = int(vel_px["stride_used"])
        water_mask, mpp, width_px = compute_nadir_water_mask_and_mpp(
            frames,
            xs_width_m=float(meta["xs_width_m"]),
            u_px=vel_px["u_ms"],
            v_px=vel_px["v_ms"],
        )
        static_mask = ~water_mask

        # Equal max_pairs=12 and identical stride_used + stabilization for DIS-Medium and HydroNet v7
        vel_dis = compute_mean_velocity_field(
            frames,
            method="dis_medium",
            fps=fps,
            meters_per_pixel=mpp,
            use_glare_filter=True,
            use_stabilization=True,
            max_pairs=12,
            stride=stride_used,
            static_mask=static_mask,
            return_temporal_qc=True,
        )
        spd_dis = np.hypot(vel_dis["u_ms"], vel_dis["v_ms"])
        dis_mean = float(np.mean(spd_dis[water_mask])) if np.any(water_mask) else float(np.mean(spd_dis))

        v7_mean = None
        v7_qc_pct = None
        if v7_refiner is not None:
            res_v7 = v7_refiner.refine_sequence(
                frames,
                base_method="dis_medium",
                fps=fps,
                meters_per_pixel=mpp,
                use_glare_filter=True,
                use_stabilization=True,
                max_pairs=12,
                stride=stride_used,
                static_mask=static_mask,
                return_temporal_qc=True,
            )
            spd_v7 = np.hypot(res_v7["u_ms"], res_v7["v_ms"])
            v7_mean = float(np.mean(spd_v7[water_mask])) if np.any(water_mask) else float(np.mean(spd_v7))
            v7_qc_pct = float(res_v7.get("qc_pass_pct", 0.0))

        row: dict[str, object] = {
            "site": meta["site"],
            "gt_sensor": meta["gt_sensor"],
            "gt_field": meta["gt_field"],
            "is_duplicate_gt": meta["is_duplicate_gt"],
            "duplicate_of": meta["duplicate_of"],
            "xs_width_m": meta["xs_width_m"],
            "nadir_width_px": round(width_px, 1),
            "mpp": round(mpp, 5),
            "stride_used": stride_used,
            "water_mask_pct": round(100.0 * float(np.mean(water_mask)), 1),
            "gt_mean_ms": meta["gt_mean_ms"],
            "pivlab_mean_ms": meta["pivlab_mean_ms"],
            "dis_medium_mean_ms": round(dis_mean, 4),
            "v7_mean_ms": round(v7_mean, 4) if v7_mean is not None else None,
            "dis_qc_pass_pct": round(float(vel_dis.get("qc_pass_pct", 0.0)), 1),
            "v7_qc_pass_pct": round(v7_qc_pct, 1) if v7_qc_pct is not None else None,
        }

        if meta["is_duplicate_gt"]:
            piv_ref = float(meta["pivlab_mean_ms"]) if meta["pivlab_mean_ms"] is not None else float("nan")
            row["dis_abs_err_vs_piv_ms"] = round(abs(dis_mean - piv_ref), 4) if np.isfinite(piv_ref) else None
            row["v7_abs_err_vs_piv_ms"] = (
                round(abs(v7_mean - piv_ref), 4) if (v7_mean is not None and np.isfinite(piv_ref)) else None
            )
            excluded_piv_rows.append(row)
        else:
            gt_ref = float(meta["gt_mean_ms"])
            row["dis_abs_err_ms"] = round(abs(dis_mean - gt_ref), 4)
            row["v7_abs_err_ms"] = round(abs(v7_mean - gt_ref), 4) if v7_mean is not None else None
            valid_adcp_rows.append(row)

    out = {
        "dataset": "Bandini et al. (2021) — Zenodo 5149856 (v7 Fixed Zero-Shot Cross-Country Validation)",
        "n_valid_insitu_sites": len(valid_adcp_rows),
        "valid_insitu_sites": valid_adcp_rows,
        "excluded_duplicate_gt_sites": excluded_piv_rows,
        "overall_4river_mae_dis_medium_ms": round(float(np.mean([r["dis_abs_err_ms"] for r in valid_adcp_rows])), 4),
        "overall_4river_mae_v7_ms": (
            round(float(np.mean([r["v7_abs_err_ms"] for r in valid_adcp_rows])), 4)
            if v7_refiner is not None and valid_adcp_rows
            else None
        ),
    }
    (ROOT / "results" / "bandini_adcp_validation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
