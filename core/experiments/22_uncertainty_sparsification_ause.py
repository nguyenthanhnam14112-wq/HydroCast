"""Experiment 22: Zero-GT Uncertainty Sparsification (AUSE, AURG) & ECE Calibration on Bodart 07+08.

Evaluates whether HydroCast's observability gates (Temporal Consistency QC + HydroNet v7 conf_map)
predict real metric velocity error (EPE in m/s) without Ground Truth, following:
  - Ilg et al. (2018) ECCV / Poggi et al. (2020) CVPR: AUSE & AURG over 0%-99% sparsification
  - Kim & Huang (2026) arXiv:2611.19188 / Stone & Peterson (2026) IROS: ECE reliability calibration
  - Hao et al. (2026) J. Hydrol. 10.1016/j.jhydrol.2026.136025: Temporal confidence QC
Explicitly benchmarks the 0 KB classical baseline (`RAW dis_medium + Temporal Consistency QC`)
against `HydroNet v7 (532.8 KB) + Temporal Consistency QC`.
"""

from __future__ import annotations

import json
import pathlib
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bodart_gt import (
    build_bodart_exact_homography,
    evaluate_on_bodart_scenario,
    find_sibling_ref_blender,
    parse_bodart_ref_blender,
)
from hydrocast.hydronet_infer import HydroNetV7ONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field

FRACS = np.linspace(0.0, 0.99, 50)
_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def _bilinear_sample_map(field: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Sample a 2D map at floating-point pixel coordinates using bilinear cv2.remap (matching bodart_gt)."""
    mx = px.astype(np.float32).reshape(-1, 1)
    my = py.astype(np.float32).reshape(-1, 1)
    return cv2.remap(field.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def _sparsification_curve(epe: np.ndarray, unc: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (sp_est_norm, sp_opt_norm, ause) for uncertainty array `unc`."""
    n = len(epe)
    e0 = max(float(np.mean(epe)), 1e-9)
    order_est = np.argsort(unc, kind="mergesort")
    order_opt = np.argsort(epe, kind="mergesort")

    sp_est = np.empty(len(FRACS), dtype=np.float64)
    sp_opt = np.empty(len(FRACS), dtype=np.float64)
    for i, f in enumerate(FRACS):
        k = max(1, int(round((1.0 - float(f)) * n)))
        sp_est[i] = float(np.mean(epe[order_est[:k]])) / e0
        sp_opt[i] = float(np.mean(epe[order_opt[:k]])) / e0

    ause = float(_TRAPZ(sp_est - sp_opt, FRACS))
    return sp_est, sp_opt, ause


def _compute_ece(conf: np.ndarray, epe: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error comparing confidence c vs empirical inlier rate 1(EPE <= median)."""
    c = np.clip(np.asarray(conf, dtype=np.float64), 0.0, 1.0)
    med = float(np.median(epe))
    inlier = (epe <= med).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(c), 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (c >= lo) & (c <= hi if b == n_bins - 1 else c < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(np.mean(inlier[in_bin])) - float(np.mean(c[in_bin])))
    return round(float(ece), 4)


def _block_bootstrap_ause_diff_ci(
    epe: np.ndarray,
    unc_est: np.ndarray,
    unc_rand: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 300,
    seed: int = 42,
) -> tuple[float, float]:
    """2m x 2m spatial block-bootstrap 95% CI on (AUSE_est - AUSE_random)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(block_ids)
    n_blk = len(uniq)
    if n_blk < 2:
        return 0.0, 0.0

    blk_idx = [np.nonzero(block_ids == b)[0] for b in uniq]
    diffs = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        sel_blks = rng.integers(0, n_blk, size=n_blk)
        idx = np.concatenate([blk_idx[j] for j in sel_blks])
        _, _, a_est = _sparsification_curve(epe[idx], unc_est[idx])
        _, _, a_rnd = _sparsification_curve(epe[idx], unc_rand[idx])
        diffs[b_i] = a_est - a_rnd
    return round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)


def _summarize_estimator(
    name: str,
    epe: np.ndarray,
    unc: np.ndarray,
    unc_rand: np.ndarray,
    block_ids: np.ndarray,
    compute_ci: bool = True,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    sp_est, sp_opt, ause = _sparsification_curve(epe, unc)
    sp_rand, _, ause_rand = _sparsification_curve(epe, unc_rand)
    aurg = float(_TRAPZ(sp_rand - sp_est, FRACS))
    n = len(epe)
    e0 = float(np.mean(epe))
    order = np.argsort(unc, kind="mergesort")
    e50 = float(np.mean(epe[order[: max(1, n // 2)]]))
    rho, pval = spearmanr(unc, epe)
    ece = _compute_ece(1.0 - unc, epe)
    res: dict[str, object] = {
        "estimator": name,
        "ause": round(ause, 4),
        "aurg": round(aurg, 4),
        "ece_reliability": ece,
        "epe_full_ms": round(e0, 4),
        "epe_at_50pct_kept_ms": round(e50, 4),
        "error_drop_at_50pct_pct": round(100.0 * (1.0 - e50 / max(e0, 1e-9)), 1),
        "spearman_rho_vs_epe": round(float(rho), 4) if np.isfinite(rho) else 0.0,
        "spearman_p": float(f"{pval:.3e}") if np.isfinite(pval) else 1.0,
    }
    if compute_ci:
        ci_lo, ci_hi = _block_bootstrap_ause_diff_ci(epe, unc, unc_rand, block_ids)
        res["ause_minus_random"] = round(ause - ause_rand, 4)
        res["ause_diff_block_ci95"] = [ci_lo, ci_hi]
    return res, sp_est, sp_opt


def main() -> None:
    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_vel = bodart_root / "00_reference_velocities" / "ref_time-averaged_vel.dat"
    v7 = HydroNetV7ONNXRefiner(ROOT / "edge_model" / "hydronet_v7.onnx")

    rng = np.random.default_rng(42)
    scenarios = ["07_oblique00", "08_oblique01"]

    per_scene: dict[str, object] = {}
    pool_v7_epe, pool_dis_epe = [], []
    pool_conf, pool_v7_qc, pool_comb, pool_dis_qc, pool_blk = [], [], [], [], []
    plot_data: dict[str, dict[str, np.ndarray]] = {}

    for sc_idx, sc in enumerate(scenarios):
        vp = next((bodart_root / sc).glob("*.mp4"))
        gp = next((bodart_root / sc).glob("GRP_*.dat"))

        holder_v7: dict[str, np.ndarray] = {}
        holder_dis: dict[str, np.ndarray] = {}

        def _flow_v7(frames: list[np.ndarray], fps: float) -> tuple[np.ndarray, np.ndarray]:
            res = v7.refine_sequence(
                frames,
                base_method="dis_medium",
                fps=fps,
                meters_per_pixel=1.0,
                use_glare_filter=True,
                max_pairs=12,
                return_temporal_qc=True,
            )
            holder_v7["conf"] = res["conf_map"]
            holder_v7["qc_w"] = res["temporal_qc"]["weights"]
            return res["u_ms"] / fps, res["v_ms"] / fps

        def _flow_dis(frames: list[np.ndarray], fps: float) -> tuple[np.ndarray, np.ndarray]:
            vel = compute_mean_velocity_field(
                frames,
                method="dis_medium",
                fps=fps,
                meters_per_pixel=1.0,
                use_glare_filter=True,
                max_pairs=12,
                return_temporal_qc=True,
            )
            holder_dis["qc_w"] = vel["temporal_qc"]["weights"]
            return vel["u_ms"] / fps, vel["v_ms"] / fps

        ev_v7 = evaluate_on_bodart_scenario(
            vp, gp, ref_vel, _flow_v7, target_width=480, max_frames=24, return_pointwise=True
        )
        ev_dis = evaluate_on_bodart_scenario(
            vp, gp, ref_vel, _flow_dis, target_width=480, max_frames=24, return_pointwise=True
        )

        cap = cv2.VideoCapture(str(vp))
        ok, fr0 = cap.read()
        cap.release()
        h0, w0 = fr0.shape[:2]
        res_w, res_h = 480, int(round(h0 * 480.0 / float(w0)))
        rb = parse_bodart_ref_blender(find_sibling_ref_blender(gp))
        _, H_w2i = build_bodart_exact_homography(rb["K"], res_w, res_h)

        pts = np.stack([ev_v7["X"], ev_v7["Y"], np.ones_like(ev_v7["X"])], axis=1)
        uv_h = pts @ H_w2i.T
        px = np.clip(uv_h[:, 0] / uv_h[:, 2], 0.0, float(res_w - 1))
        py = np.clip(uv_h[:, 1] / uv_h[:, 2], 0.0, float(res_h - 1))

        epe_v7 = ev_v7["pointwise_epe_ms"]
        epe_dis = ev_dis["pointwise_epe_ms"]

        c_gt = _bilinear_sample_map(holder_v7["conf"], px, py)
        qc_v7_gt = _bilinear_sample_map(holder_v7["qc_w"], px, py)
        qc_dis_gt = _bilinear_sample_map(holder_dis["qc_w"], px, py)

        unc_conf = 1.0 - c_gt
        unc_v7_qc = 1.0 - qc_v7_gt
        unc_comb = 1.0 - (c_gt * qc_v7_gt)
        unc_dis_qc = 1.0 - qc_dis_gt
        unc_rand = rng.random(len(epe_v7))

        bx = np.floor(ev_v7["X"] / 2.0).astype(np.int64)
        by = np.floor(ev_v7["Y"] / 2.0).astype(np.int64)
        blk_ids = sc_idx * 100000 + (bx + 500) * 1000 + (by + 500)

        est_rows = []
        curves: dict[str, np.ndarray] = {}
        for label, epe_arr, u_arr in [
            ("HydroNet v7 + Temporal Consistency QC", epe_v7, unc_v7_qc),
            ("RAW dis_medium + Temporal Consistency QC (0 KB)", epe_dis, unc_dis_qc),
            ("HydroNet v7 Combined (conf * QC)", epe_v7, unc_comb),
            ("HydroNet v7 conf_map", epe_v7, unc_conf),
            ("Random baseline", epe_v7, unc_rand),
        ]:
            row, sp_est, sp_opt = _summarize_estimator(
                label, epe_arr, u_arr, unc_rand, blk_ids, compute_ci=(label != "Random baseline")
            )
            est_rows.append(row)
            curves[label] = sp_est
            if label == "HydroNet v7 + Temporal Consistency QC":
                curves["Oracle"] = sp_opt

        per_scene[sc] = {
            "n_gt_points": int(len(epe_v7)),
            "n_spatial_blocks": int(len(np.unique(blk_ids))),
            "mean_epe_v7_ms": round(float(np.mean(epe_v7)), 4),
            "mean_epe_dis_ms": round(float(np.mean(epe_dis)), 4),
            "estimators": est_rows,
        }
        plot_data[sc] = curves

        pool_v7_epe.append(epe_v7)
        pool_dis_epe.append(epe_dis)
        pool_conf.append(unc_conf)
        pool_v7_qc.append(unc_v7_qc)
        pool_comb.append(unc_comb)
        pool_dis_qc.append(unc_dis_qc)
        pool_blk.append(blk_ids)

    p_v7 = np.concatenate(pool_v7_epe)
    p_dis = np.concatenate(pool_dis_epe)
    p_conf = np.concatenate(pool_conf)
    p_v7_qc = np.concatenate(pool_v7_qc)
    p_comb = np.concatenate(pool_comb)
    p_dis_qc = np.concatenate(pool_dis_qc)
    p_blk = np.concatenate(pool_blk)
    p_rand = np.random.default_rng(42).random(len(p_v7))

    pooled_rows = []
    for label, epe_arr, u_arr in [
        ("HydroNet v7 + Temporal Consistency QC", p_v7, p_v7_qc),
        ("RAW dis_medium + Temporal Consistency QC (0 KB)", p_dis, p_dis_qc),
        ("HydroNet v7 Combined (conf * QC)", p_v7, p_comb),
        ("HydroNet v7 conf_map", p_v7, p_conf),
        ("Random baseline", p_v7, p_rand),
    ]:
        row, _, _ = _summarize_estimator(
            label, epe_arr, u_arr, p_rand, p_blk, compute_ci=(label != "Random baseline")
        )
        pooled_rows.append(row)

    out_obj = {
        "protocol": "Ilg et al. (2018) / Poggi et al. (2020) / Kim & Huang (2026) Sparsification AUSE, AURG & 10-bin ECE (0%-99% removal, bilinear sampling, Exact-K Bodart 07+08, max_pairs=12, 2m x 2m block CI)",
        "pooled_07_08": {
            "n_gt_points": int(len(p_v7)),
            "n_spatial_blocks": int(len(np.unique(p_blk))),
            "mean_epe_v7_ms": round(float(np.mean(p_v7)), 4),
            "mean_epe_dis_ms": round(float(np.mean(p_dis)), 4),
            "estimators": pooled_rows,
        },
        "per_scenario": per_scene,
    }

    out_json = ROOT / "results" / "uncertainty_sparsification_ause.json"
    out_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    # 2-panel dark publication figure
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    style_map = {
        "Oracle": ("#10b981", "--", 2.2),
        "HydroNet v7 + Temporal Consistency QC": ("#38bdf8", "-", 2.4),
        "RAW dis_medium + Temporal Consistency QC (0 KB)": ("#fb7185", "-", 2.1),
        "HydroNet v7 Combined (conf * QC)": ("#a78bfa", "-.", 2.0),
        "HydroNet v7 conf_map": ("#f59e0b", "-", 1.9),
        "Random baseline": ("#94a3b8", ":", 1.8),
    }

    for ax, sc in zip(axes, scenarios):
        ax.set_facecolor("#151a24")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

        c_dict = plot_data[sc]
        ause_lookup = {r["estimator"]: r["ause"] for r in per_scene[sc]["estimators"]}
        for label in [
            "Oracle",
            "HydroNet v7 + Temporal Consistency QC",
            "RAW dis_medium + Temporal Consistency QC (0 KB)",
            "HydroNet v7 Combined (conf * QC)",
            "HydroNet v7 conf_map",
            "Random baseline",
        ]:
            col, ls, lw = style_map[label]
            lbl_txt = label if label == "Oracle" else f"{label} (AUSE={ause_lookup[label]:.3f})"
            ax.plot(FRACS * 100.0, c_dict[label], color=col, linestyle=ls, linewidth=lw, label=lbl_txt)

        ax.set_title(
            f"Bodart {sc} (Exact-K, n={per_scene[sc]['n_gt_points']}, v7 EPE={per_scene[sc]['mean_epe_v7_ms']:.3f} m/s)",
            color="white",
            fontsize=10.0,
            fontweight="bold",
        )
        ax.set_xlabel("Fraction of Highest-Uncertainty Pixels Removed (%)", color="#cbd5e1")
        ax.set_ylabel("Normalized Mean Velocity EPE (Lower = Better)", color="#cbd5e1")
        ax.set_xlim(0, 99)
        ax.set_ylim(0.10, 1.08)
        ax.grid(alpha=0.22, color="#475569")
        ax.legend(loc="lower left", fontsize=7.5, facecolor="#0e1117", edgecolor="#334155", labelcolor="white")

    plt.tight_layout()
    out_png = ROOT / "docs" / "assets" / "uncertainty_sparsification_ause.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
