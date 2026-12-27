"""v7 Statistical Rigor Benchmark: Spatial Block-Bootstrap 95% CIs, Exact-K Bodart 07+08, Bank Leakage & Rotated Glare.

Protocol Fixes in v7:
  - Exact analytical Blender K homography via `evaluate_on_bodart_scenario` (zero double-RANSAC).
  - Equal `max_pairs=12` across all classical, HydroNet v7, and NeuFlow v2 models.
  - Spatial block-bootstrap 95% CIs (2m x 2m world blocks) to respect spatial autocorrelation
    (no invalid iid pixel-level Wilcoxon p-values).
  - Explicit static bank leakage MAE (`bank_mae_px`) on Bodart 07+08.
  - Genuine MAE & MAPE on both Rotated 90° and Rotated 180° Glare OOD.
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
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bodart_gt import evaluate_on_bodart_scenario
from hydrocast.hydronet_infer import HydroNetV7ONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field, estimate_flow
from hydrocast.preprocess import suppress_glare
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def spatial_block_bootstrap_ci(
    values: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """95% CI via cluster/block bootstrap over 2D world spatial blocks (respects spatial autocorrelation)."""
    rng = np.random.default_rng(seed)
    unique_blocks = np.unique(block_ids)
    n_blocks = len(unique_blocks)
    if n_blocks < 2:
        m = float(np.mean(values)) if len(values) else 0.0
        return round(m, 4), round(m, 4)

    block_sums = np.array([float(np.sum(values[block_ids == b])) for b in unique_blocks], dtype=np.float64)
    block_cnts = np.array([int(np.sum(block_ids == b)) for b in unique_blocks], dtype=np.float64)

    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        boot_means[i] = float(np.sum(block_sums[idx]) / max(float(np.sum(block_cnts[idx])), 1.0))
    return round(float(np.percentile(boot_means, 2.5)), 4), round(float(np.percentile(boot_means, 97.5)), 4)


def _eval_rotated_glare(
    bench: dict,
    rot_code: int,
    v7_refiner: HydroNetV7ONNXRefiner | None,
) -> dict[str, object]:
    rot_frs = [cv2.rotate(f, rot_code) for f in bench["frames"]]
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        gt_u = -cv2.rotate(bench["gt_v_ms"], rot_code)
        gt_v = cv2.rotate(bench["gt_u_ms"], rot_code)
    else:  # 180 deg
        gt_u = -cv2.rotate(bench["gt_u_ms"], rot_code)
        gt_v = -cv2.rotate(bench["gt_v_ms"], rot_code)
    obs = cv2.rotate(bench["obstacle_mask"].astype(np.uint8), rot_code) > 0
    valid = ~obs
    gt_spd = np.hypot(gt_u, gt_v)
    mov = valid & (gt_spd > 0.15)

    dis = compute_mean_velocity_field(
        rot_frs,
        method="dis_medium",
        fps=bench["fps"],
        meters_per_pixel=bench["meters_per_pixel"],
        use_glare_filter=True,
        max_pairs=12,
    )
    dis_epe = float(np.mean(np.hypot(dis["u_ms"][valid] - gt_u[valid], dis["v_ms"][valid] - gt_v[valid])))
    dis_spd = np.hypot(dis["u_ms"], dis["v_ms"])
    dis_mape = float(100.0 * np.mean(np.abs(dis_spd[mov] - gt_spd[mov]) / np.maximum(gt_spd[mov], 0.15)))

    out: dict[str, object] = {
        "note": "In-distribution synthetic D4 rotation-equivariance + glare check (NOT OOD)",
        "dis_medium_epe_ms": round(dis_epe, 4),
        "dis_medium_mape_pct": round(dis_mape, 2),
    }
    if v7_refiner is not None:
        v7 = v7_refiner.refine_sequence(
            rot_frs,
            base_method="dis_medium",
            fps=bench["fps"],
            meters_per_pixel=bench["meters_per_pixel"],
            use_glare_filter=True,
            max_pairs=12,
        )
        v7_epe = float(np.mean(np.hypot(v7["u_ms"][valid] - gt_u[valid], v7["v_ms"][valid] - gt_v[valid])))
        v7_spd = np.hypot(v7["u_ms"], v7["v_ms"])
        v7_mape = float(100.0 * np.mean(np.abs(v7_spd[mov] - gt_spd[mov]) / np.maximum(gt_spd[mov], 0.15)))
        out["v7_epe_ms"] = round(v7_epe, 4)
        out["v7_mape_pct"] = round(v7_mape, 2)
        out["epe_improvement_pct"] = round(100.0 * (1.0 - v7_epe / max(dis_epe, 1e-6)), 1)
    return out


def _eval_syn_locked_test(v7_refiner: HydroNetV7ONNXRefiner | None) -> dict[str, object] | None:
    """Evaluate DIS-Medium vs HydroNet v7 on the 20 locked synthetic test scenes (cache_v7_npz/te_syn_*.npz)."""
    cache_dir = ROOT / "data" / "cache_v7_npz"
    idx_path = cache_dir / "index.json"
    if not idx_path.exists():
        return None
    info = json.loads(idx_path.read_text(encoding="utf-8"))
    te_files = [cache_dir / f for f in info.get("te_syn_files", []) if (cache_dir / f).exists()]
    if not te_files:
        return None

    dis_epes, dis_banks, v7_epes, v7_banks = [], [], [], []
    for p in te_files:
        with np.load(p) as sm:
            x = sm["x"].astype(np.float32)  # [u_init, v_init, g0_norm, g1_norm]
            y = sm["y"].astype(np.float32)  # [u_gt, v_gt] in px
            wat = sm["valid_water"].astype(bool)
            stat = sm["static_mask"].astype(bool)
        u_in, v_in = x[0], x[1]
        g0_u8 = np.clip(np.round(x[2] * 255.0), 0, 255).astype(np.uint8)
        g1_u8 = np.clip(np.round(x[3] * 255.0), 0, 255).astype(np.uint8)
        dis_epes.append(float(np.mean(np.hypot(u_in[wat] - y[0][wat], v_in[wat] - y[1][wat]))))
        if np.any(stat):
            dis_banks.append(float(np.mean(np.hypot(u_in[stat], v_in[stat]))))
        if v7_refiner is not None:
            ur, vr, _ = v7_refiner.refine(u_in, v_in, g0_u8, g1_u8, fps=1.0, meters_per_pixel=1.0)
            v7_epes.append(float(np.mean(np.hypot(ur[wat] - y[0][wat], vr[wat] - y[1][wat]))))
            if np.any(stat):
                v7_banks.append(float(np.mean(np.hypot(ur[stat], vr[stat]))))

    res: dict[str, object] = {
        "n_scenes": len(te_files),
        "dis_medium_water_epe_px": round(float(np.mean(dis_epes)), 4),
        "dis_medium_bank_mae_px": round(float(np.mean(dis_banks)), 4) if dis_banks else None,
    }
    if v7_epes:
        d_m = float(np.mean(dis_epes))
        v_m = float(np.mean(v7_epes))
        res["v7_water_epe_px"] = round(v_m, 4)
        res["v7_bank_mae_px"] = round(float(np.mean(v7_banks)), 4) if v7_banks else None
        res["water_epe_improvement_pct"] = round(100.0 * (1.0 - v_m / max(d_m, 1e-6)), 1)
    return res


def main() -> None:
    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_vel = bodart_root / "00_reference_velocities" / "ref_time-averaged_vel.dat"
    scenarios = [
        (
            "Bodart_07_oblique00",
            bodart_root / "07_oblique00" / "oblique00.mp4",
            bodart_root / "07_oblique00" / "GRP_oblique00.dat",
            ref_vel,
        ),
        (
            "Bodart_08_oblique01",
            bodart_root / "08_oblique01" / "oblique01.mp4",
            bodart_root / "08_oblique01" / "GRP_oblique01.dat",
            ref_vel,
        ),
    ]

    v7_path = ROOT / "edge_model" / "hydronet_v7.onnx"
    v7_refiner = HydroNetV7ONNXRefiner(v7_path) if v7_path.exists() else None

    pipelines: list[tuple[str, str, float]] = [
        ("dis_fast", "Classical CV", 0.0),
        ("dis_medium", "Classical CV", 0.0),
    ]
    if v7_refiner is not None:
        pipelines.append(
            ("DIS-Med + HydroNet v7 FP32", "Edge-ONNX (v7)", round(v7_path.stat().st_size / 1024.0, 1))
        )
    neuflow_path = ROOT / "data" / "models" / "neuflow_mixed.onnx"
    if neuflow_path.exists():
        pipelines.append(("neuflow_v2", "DL ONNX (40.2 MB)", round(neuflow_path.stat().st_size / 1024.0, 1)))

    all_epe: dict[str, np.ndarray] = {}
    all_blocks: dict[str, np.ndarray] = {}
    rows: list[dict[str, object]] = []

    for model_name, paradigm, size_kb in pipelines:
        epe_parts, mape_parts, blk_parts = [], [], []
        fps_list, bank_list = [], []

        for sc_idx, (sc_name, vid_p, grp_p, ref_p) in enumerate(scenarios):
            fps_box: list[float] = []

            def _flow_fn(frames, fps, m=model_name, box=fps_box):
                if m in ("dis_fast", "dis_medium", "neuflow_v2"):
                    vel = compute_mean_velocity_field(
                        frames,
                        method=m,
                        fps=fps,
                        meters_per_pixel=1.0,
                        use_glare_filter=True,
                        max_pairs=12,
                    )
                    box.append(float(vel["cpu_fps"]))
                    return vel["u_ms"] / fps, vel["v_ms"] / fps
                res = v7_refiner.refine_sequence(
                    frames,
                    base_method="dis_medium",
                    fps=fps,
                    meters_per_pixel=1.0,
                    use_glare_filter=True,
                    max_pairs=12,
                )
                box.append(float(res["cpu_fps"]))
                return res["u_ms"] / fps, res["v_ms"] / fps

            ev = evaluate_on_bodart_scenario(
                vid_p,
                grp_p,
                ref_p,
                _flow_fn,
                target_width=480,
                max_frames=24,
                return_pointwise=True,
            )
            epe_parts.append(ev["pointwise_epe_ms"])
            mape_parts.append(ev["pointwise_mape_pct"])
            # 2.0m x 2.0m spatial blocks keyed by (scenario, bx, by)
            bx = np.floor(ev["X"] / 2.0).astype(np.int64)
            by = np.floor(ev["Y"] / 2.0).astype(np.int64)
            blk_ids = sc_idx * 100000 + (bx + 500) * 1000 + (by + 500)
            blk_parts.append(blk_ids)
            fps_list.append(fps_box[0])
            bank_list.append(float(ev["bank_mae_px"]))

        cat_epe = np.concatenate(epe_parts)
        cat_mape = np.concatenate(mape_parts)
        cat_blk = np.concatenate(blk_parts)
        all_epe[model_name] = cat_epe
        all_blocks[model_name] = cat_blk

        epe_ci = spatial_block_bootstrap_ci(cat_epe, cat_blk)
        mape_ci = spatial_block_bootstrap_ci(cat_mape, cat_blk)
        rows.append(
            {
                "model": model_name,
                "paradigm": paradigm,
                "size_kb": size_kb,
                "n_gt_points": int(len(cat_epe)),
                "n_spatial_blocks": int(len(np.unique(cat_blk))),
                "mean_epe_ms": round(float(np.mean(cat_epe)), 4),
                "epe_block_ci95_lo": epe_ci[0],
                "epe_block_ci95_hi": epe_ci[1],
                "mean_mape_pct": round(float(np.mean(cat_mape)), 2),
                "mape_block_ci95_lo": round(mape_ci[0], 2),
                "mape_block_ci95_hi": round(mape_ci[1], 2),
                "mean_bank_mae_px": round(float(np.mean(bank_list)), 4),
                "mean_cpu_fps": round(float(np.mean(fps_list)), 2),
            }
        )

    # Paired spatial block-bootstrap delta-EPE (HydroNet v7 minus DIS-Medium)
    paired_delta = {}
    if "DIS-Med + HydroNet v7 FP32" in all_epe and "dis_medium" in all_epe:
        diff_epe = all_epe["DIS-Med + HydroNet v7 FP32"] - all_epe["dis_medium"]
        ci_lo, ci_hi = spatial_block_bootstrap_ci(diff_epe, all_blocks["dis_medium"])
        paired_delta["v7_minus_dis_medium_epe_ms"] = {
            "mean_delta": round(float(np.mean(diff_epe)), 4),
            "block_ci95_lo": ci_lo,
            "block_ci95_hi": ci_hi,
        }

    # Free NeuFlow v2 ORT session arena before generating rotated glare OOD clips
    import gc
    from hydrocast.dl_models import get_model_pool
    get_model_pool().clear()
    gc.collect()

    # Genuine Vector EPE & MAPE on Rotated 90° and 180° Synthetic Glare + 20 locked synthetic test scenes
    bench = generate_synthetic_river_boulder(width=480, height=320, num_frames=16, add_glare=True, seed=99)
    rot90 = _eval_rotated_glare(bench, cv2.ROTATE_90_CLOCKWISE, v7_refiner)
    rot180 = _eval_rotated_glare(bench, cv2.ROTATE_180, v7_refiner)
    syn_locked = _eval_syn_locked_test(v7_refiner)

    out_summary = {
        "protocol": "Exact-K Bodart 07+08, equal max_pairs=12, 2mx2m spatial block-bootstrap 95% CIs, bank leakage MAE, 20-scene syn_locked_test",
        "held_out_bodart_07_08": rows,
        "paired_block_bootstrap_delta": paired_delta,
        "synthetic_rotation_equivariance_90": rot90,
        "synthetic_rotation_equivariance_180": rot180,
        "synthetic_locked_test_20": syn_locked,
    }

    pd.DataFrame(rows).to_csv(ROOT / "results" / "statistical_rigor_benchmark.csv", index=False)
    (ROOT / "results" / "statistical_rigor_benchmark.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    # Pareto chart with spatial block-bootstrap 95% CI error bars
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#151a24")
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")

    colors = {
        "dis_fast": "#94a3b8",
        "dis_medium": "#38bdf8",
        "DIS-Med + HydroNet v7 FP32": "#22d3ee",
        "neuflow_v2": "#fb7185",
    }
    for r in rows:
        x_kb = max(1.0, float(r["size_kb"]))
        y = float(r["mean_mape_pct"])
        yerr = [[max(0.0, y - float(r["mape_block_ci95_lo"]))], [max(0.0, float(r["mape_block_ci95_hi"]) - y)]]
        c = colors.get(str(r["model"]), "#ffffff")
        ax.errorbar(x_kb, y, yerr=yerr, fmt="o", markersize=9, color=c, ecolor=c, elinewidth=2, capsize=5, zorder=4)
        ax.annotate(
            f"{r['model']}\n({y:.1f}%, {r['mean_cpu_fps']:.1f} FPS)",
            (x_kb, y),
            xytext=(8, 6 if "v7" in str(r["model"]) else -16),
            textcoords="offset points",
            color="white" if "v7" in str(r["model"]) else "#cbd5e1",
            fontsize=8,
            fontweight="bold" if "v7" in str(r["model"]) else "normal",
        )

    ax.set_xscale("log")
    ax.set_xlim(0.7, 90000)
    ax.set_xlabel("Model Weights Size (KB, log scale; Classical CV = 1 KB baseline)", color="#cbd5e1")
    ax.set_ylabel("Held-Out Exact-K Bodart 07+08 Speed MAPE (% ± 95% Block-Bootstrap CI)", color="#cbd5e1")
    ax.set_title("HydroCast v7 Pareto Frontier: Size vs. Metric Speed Error (Spatial Block CI)", color="white", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.22, color="#475569", which="both")
    plt.tight_layout()
    fig.savefig(ROOT / "docs" / "assets" / "pareto_ci_benchmark.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
