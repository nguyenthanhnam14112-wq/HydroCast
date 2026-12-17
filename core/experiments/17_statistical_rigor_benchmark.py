"""ViSlim-style statistical rigor benchmark: 95% Bootstrap CIs & Paired Wilcoxon tests.

Evaluates HydroNet v6 (FP32 534 KB & INT8 216 KB) vs. classical DIS-Fast, DIS-Medium,
and NeuFlow v2 on held-out Bodart 07+08 true metric .dat points and Rotated Glare OOD.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bodart_gt import parse_bodart_grp, parse_bodart_ref_vel
from hydrocast.hydronet_infer import HydroNetV6ONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    means = [float(np.mean(rng.choice(arr, size=arr.size, replace=True))) for _ in range(n_boot)]
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def _load_bodart_clip(video_path: pathlib.Path, target_width: int = 480, max_frames: int = 24) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        if w != target_width:
            fr = cv2.resize(fr, (target_width, int(round(h * target_width / float(w)))))
        frames.append(fr)
    cap.release()
    return frames, fps


def _bodart_pointwise_errors(
    u_px: np.ndarray,
    v_px: np.ndarray,
    fps: float,
    res_w: int,
    res_h: int,
    grp_path: pathlib.Path,
    ref_vel_path: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray]:
    grp = parse_bodart_grp(grp_path)
    sx = res_w / float(grp["orig_w"])
    sy = res_h / float(grp["orig_h"])
    img_pts = grp["img_ij"].copy()
    img_pts[:, 0] *= sx
    img_pts[:, 1] *= sy
    H_img2world, _ = cv2.findHomography(img_pts, grp["world_xy"], cv2.RANSAC, 0.5)
    H_world2img, _ = cv2.findHomography(grp["world_xy"], img_pts, cv2.RANSAC, 3.0)

    ref = parse_bodart_ref_vel(ref_vel_path)
    n = len(ref["X"])
    ones = np.ones((n, 1), dtype=np.float64)
    w_pts = np.column_stack([ref["X"], ref["Y"], ones])
    im_h = (H_world2img @ w_pts.T).T
    im_x = im_h[:, 0] / im_h[:, 2]
    im_y = im_h[:, 1] / im_h[:, 2]

    gt_spd = np.hypot(ref["vx"], ref["vy"])
    valid = (im_x >= 4.0) & (im_x < res_w - 5.0) & (im_y >= 4.0) & (im_y < res_h - 5.0) & (gt_spd > 0.15)

    ix = im_x[valid].astype(np.float32)
    iy = im_y[valid].astype(np.float32)
    du = cv2.remap(u_px.astype(np.float32), ix, iy, cv2.INTER_LINEAR).ravel()
    dv = cv2.remap(v_px.astype(np.float32), ix, iy, cv2.INTER_LINEAR).ravel()

    p0_h = np.column_stack([ix, iy, np.ones(len(ix), dtype=np.float64)])
    p1_h = np.column_stack([ix + du, iy + dv, np.ones(len(ix), dtype=np.float64)])
    w0_h = (H_img2world @ p0_h.T).T
    w1_h = (H_img2world @ p1_h.T).T
    x0, y0 = w0_h[:, 0] / w0_h[:, 2], w0_h[:, 1] / w0_h[:, 2]
    x1, y1 = w1_h[:, 0] / w1_h[:, 2], w1_h[:, 1] / w1_h[:, 2]

    pred_vx = (x1 - x0) * fps
    pred_vy = (y1 - y0) * fps
    epe = np.hypot(pred_vx - ref["vx"][valid], pred_vy - ref["vy"][valid])
    mape = 100.0 * np.abs(np.hypot(pred_vx, pred_vy) - gt_spd[valid]) / np.maximum(gt_spd[valid], 0.15)
    return epe, mape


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

    v6_fp32 = HydroNetV6ONNXRefiner(ROOT / "edge_model" / "hydronet_v6.onnx")
    v6_int8 = HydroNetV6ONNXRefiner(ROOT / "edge_model" / "hydronet_v6_int8.onnx")

    pipelines = [
        ("dis_fast", "Classical CV", 0.0),
        ("dis_medium", "Classical CV", 0.0),
        ("DIS-Med + HydroNet v6 FP32", "PINN-ONNX (534 KB)", round((ROOT / "edge_model" / "hydronet_v6.onnx").stat().st_size / 1024.0, 1)),
        ("DIS-Med + HydroNet v6 INT8", "PINN-ONNX (216 KB)", round((ROOT / "edge_model" / "hydronet_v6_int8.onnx").stat().st_size / 1024.0, 1)),
    ]
    neuflow_path = ROOT / "data" / "models" / "neuflow_mixed.onnx"
    if neuflow_path.exists():
        pipelines.append(("neuflow_v2", "DL ONNX (40.2 MB)", round(neuflow_path.stat().st_size / 1024.0, 1)))

    # Preload Bodart clips
    loaded_clips = []
    for name, vid_p, grp_p, ref_p in scenarios:
        frs, fps = _load_bodart_clip(vid_p, target_width=480, max_frames=24)
        loaded_clips.append((name, frs, fps, grp_p, ref_p))

    all_epe_by_model: dict[str, np.ndarray] = {}
    all_mape_by_model: dict[str, np.ndarray] = {}
    rows: list[dict[str, object]] = []

    for model_name, paradigm, size_kb in pipelines:
        epe_list: list[np.ndarray] = []
        mape_list: list[np.ndarray] = []
        fps_list: list[float] = []

        for _, frs, fps, grp_p, ref_p in loaded_clips:
            t0 = time.perf_counter()
            if model_name in ("dis_fast", "dis_medium", "neuflow_v2"):
                vel = compute_mean_velocity_field(frs, method=model_name, fps=fps, meters_per_pixel=1.0, use_glare_filter=True)
                u_px, v_px = vel["u_ms"] / fps, vel["v_ms"] / fps
                cpu_fps = float(vel["cpu_fps"])
            elif model_name == "DIS-Med + HydroNet v6 FP32":
                res = v6_fp32.refine_sequence(frs, base_method="dis_medium", fps=fps, meters_per_pixel=1.0, use_glare_filter=True, max_pairs=12)
                u_px, v_px = res["u_ms"] / fps, res["v_ms"] / fps
                cpu_fps = float(res["cpu_fps"])
            else:
                res = v6_int8.refine_sequence(frs, base_method="dis_medium", fps=fps, meters_per_pixel=1.0, use_glare_filter=True, max_pairs=12)
                u_px, v_px = res["u_ms"] / fps, res["v_ms"] / fps
                cpu_fps = float(res["cpu_fps"])
            _ = time.perf_counter() - t0
            fps_list.append(cpu_fps)

            h, w = frs[0].shape[:2]
            epe, mape = _bodart_pointwise_errors(u_px, v_px, fps, w, h, grp_p, ref_p)
            epe_list.append(epe)
            mape_list.append(mape)

        cat_epe = np.concatenate(epe_list)
        cat_mape = np.concatenate(mape_list)
        all_epe_by_model[model_name] = cat_epe
        all_mape_by_model[model_name] = cat_mape

        epe_ci = bootstrap_ci(cat_epe)
        mape_ci = bootstrap_ci(cat_mape)
        rows.append(
            {
                "model": model_name,
                "paradigm": paradigm,
                "size_kb": size_kb,
                "n_gt_points": int(len(cat_epe)),
                "mean_epe_ms": round(float(np.mean(cat_epe)), 4),
                "epe_ci95_lo": epe_ci[0],
                "epe_ci95_hi": epe_ci[1],
                "mean_mape_pct": round(float(np.mean(cat_mape)), 2),
                "mape_ci95_lo": round(mape_ci[0], 2),
                "mape_ci95_hi": round(mape_ci[1], 2),
                "mean_cpu_fps": round(float(np.mean(fps_list)), 2),
            }
        )

    # Paired Wilcoxon tests comparing HydroNet v6 INT8 against dis_medium and dis_fast
    v6i_epe = all_epe_by_model["DIS-Med + HydroNet v6 INT8"]
    v6i_mape = all_mape_by_model["DIS-Med + HydroNet v6 INT8"]
    wilcoxon_tests = {}
    for base in ("dis_medium", "dis_fast"):
        _, p_epe = wilcoxon(v6i_epe, all_epe_by_model[base])
        _, p_mape = wilcoxon(v6i_mape, all_mape_by_model[base])
        wilcoxon_tests[f"v6_int8_vs_{base}"] = {
            "epe_p_value": float(f"{p_epe:.3e}"),
            "mape_p_value": float(f"{p_mape:.3e}"),
            "delta_epe_ms": round(float(np.mean(v6i_epe) - np.mean(all_epe_by_model[base])), 4),
            "delta_mape_pct": round(float(np.mean(v6i_mape) - np.mean(all_mape_by_model[base])), 2),
        }

    # Also compute Rotated 90° Glare synthetic check (20 frames)
    bench = generate_synthetic_river_boulder(width=480, height=320, num_frames=16, add_glare=True, seed=99)
    rot_frs = [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in bench["frames"]]
    gt_u_rot = -cv2.rotate(bench["gt_v_ms"], cv2.ROTATE_90_CLOCKWISE)
    gt_v_rot = cv2.rotate(bench["gt_u_ms"], cv2.ROTATE_90_CLOCKWISE)
    obs_rot = cv2.rotate(bench["obstacle_mask"].astype(np.uint8), cv2.ROTATE_90_CLOCKWISE) > 0
    valid_rot = ~obs_rot

    dis_rot = compute_mean_velocity_field(rot_frs, method="dis_medium", fps=bench["fps"], meters_per_pixel=bench["meters_per_pixel"], use_glare_filter=True)
    v6i_rot = v6_int8.refine_sequence(rot_frs, base_method="dis_medium", fps=bench["fps"], meters_per_pixel=bench["meters_per_pixel"], use_glare_filter=True, max_pairs=12)
    rot_err_dis = np.hypot(dis_rot["u_ms"][valid_rot] - gt_u_rot[valid_rot], dis_rot["v_ms"][valid_rot] - gt_v_rot[valid_rot])
    rot_err_v6i = np.hypot(v6i_rot["u_ms"][valid_rot] - gt_u_rot[valid_rot], v6i_rot["v_ms"][valid_rot] - gt_v_rot[valid_rot])

    out_summary = {
        "held_out_bodart_07_08": rows,
        "paired_wilcoxon_tests": wilcoxon_tests,
        "rotated_90_glare_ood": {
            "dis_medium_mae_ms": round(float(np.mean(rot_err_dis)), 4),
            "v6_int8_mae_ms": round(float(np.mean(rot_err_v6i)), 4),
            "improvement_pct": round(100.0 * (1.0 - float(np.mean(rot_err_v6i)) / max(float(np.mean(rot_err_dis)), 1e-6)), 1),
        },
    }

    pd.DataFrame(rows).to_csv(ROOT / "results" / "statistical_rigor_benchmark.csv", index=False)
    (ROOT / "results" / "statistical_rigor_benchmark.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    # Pareto Frontier chart with 95% CI error bars
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#151a24")
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")

    colors = {
        "dis_fast": "#94a3b8",
        "dis_medium": "#38bdf8",
        "DIS-Med + HydroNet v6 FP32": "#a78bfa",
        "DIS-Med + HydroNet v6 INT8": "#22d3ee",
        "neuflow_v2": "#fb7185",
    }
    for r in rows:
        x_kb = max(1.0, float(r["size_kb"]))
        y = float(r["mean_mape_pct"])
        yerr = [[y - float(r["mape_ci95_lo"])], [float(r["mape_ci95_hi"]) - y]]
        c = colors.get(str(r["model"]), "#ffffff")
        ax.errorbar(x_kb, y, yerr=yerr, fmt="o", markersize=9, color=c, ecolor=c, elinewidth=2, capsize=5, zorder=4)
        ax.annotate(
            f"{r['model']}\n({y:.1f}%, {r['mean_cpu_fps']:.1f} FPS)",
            (x_kb, y),
            xytext=(8, 6 if "INT8" in str(r["model"]) else -16),
            textcoords="offset points",
            color="white" if "v6" in str(r["model"]) else "#cbd5e1",
            fontsize=8,
            fontweight="bold" if "v6" in str(r["model"]) else "normal",
        )

    ax.set_xscale("log")
    ax.set_xlim(0.7, 90000)
    ax.set_xlabel("Model Weights Size (KB, log scale; Classical CV = 1 KB baseline)", color="#cbd5e1")
    ax.set_ylabel("Held-Out Bodart 07+08 Speed MAPE (% ± 95% Bootstrap CI)", color="#cbd5e1")
    ax.set_title("HydroCast Pareto Frontier: Model Size vs. Metric Speed Error (95% CI)", color="white", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.22, color="#475569", which="both")
    plt.tight_layout()
    fig.savefig(ROOT / "docs" / "assets" / "pareto_ci_benchmark.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
