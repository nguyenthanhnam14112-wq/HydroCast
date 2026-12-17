"""Experiment 15: Unbiased HydroNet v6 Final Benchmark (True Bodart .dat GT + Rotated Glare + Adverse Real Rivers)."""

from __future__ import annotations

import csv
import pathlib
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.adverse_aug import apply_handheld_shake_pair, apply_low_light_night, apply_rain_streaks, apply_turbid_sediment
from hydrocast.bodart_gt import evaluate_on_bodart_scenario
from hydrocast.dl_models import DEFAULT_NEUFLOW_PATH, NeuFlowV2Estimator
from hydrocast.hydronet_infer import HydroNetV5ONNXRefiner, HydroNetV6ONNXRefiner
from hydrocast.multidomain_data import _fb_consistent_neuflow_target, rotate_flow_field
from hydrocast.optical_flow import compute_mean_velocity_field, estimate_flow
from hydrocast.preprocess import stabilize_frame_pair
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def _run_hydronet_pairs(
    frames: list[np.ndarray],
    refiner,
    fps: float,
    mpp: float,
    max_pairs: int = 12,
    base_method: str = "dis_fast",
) -> tuple[np.ndarray, np.ndarray, float]:
    n_p = min(max_pairs, len(frames) - 1)
    h, w = frames[0].shape[:2]
    acc_u = np.zeros((h, w), dtype=np.float64)
    acc_v = np.zeros((h, w), dtype=np.float64)
    t0 = time.perf_counter()
    for i in range(n_p):
        g0 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        uf, vf = estimate_flow(g0, g1, method=base_method)
        scale_ms = float(fps) * float(mpp)
        ur, vr, _ = refiner.refine(uf * scale_ms, vf * scale_ms, frames[i], frames[i + 1], fps=fps, meters_per_pixel=mpp)
        acc_u += ur
        acc_v += vr
    dt = max(time.perf_counter() - t0, 1e-6)
    return (acc_u / n_p).astype(np.float32), (acc_v / n_p).astype(np.float32), round(n_p / dt, 1)


def main() -> int:
    v5_p = ROOT / "edge_model" / "hydronet_v5.onnx"
    v5_i8_p = ROOT / "edge_model" / "hydronet_v5_int8.onnx"
    v6_p = ROOT / "edge_model" / "hydronet_v6.onnx"
    v6_i8_p = ROOT / "edge_model" / "hydronet_v6_int8.onnx"

    ref_v5 = HydroNetV5ONNXRefiner(v5_p) if v5_p.exists() else None
    ref_v5_i8 = HydroNetV5ONNXRefiner(v5_i8_p) if v5_i8_p.exists() else None
    ref_v6 = HydroNetV6ONNXRefiner(v6_p) if v6_p.exists() else None
    ref_v6_i8 = HydroNetV6ONNXRefiner(v6_i8_p) if v6_i8_p.exists() else None

    rows: list[dict[str, object]] = []

    # 1. TRUE BODART .DAT GROUND TRUTH (STRICTLY HELD-OUT 07 & 08)
    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_dat = bodart_root / "00_reference_velocities" / "ref_time-averaged_vel.dat"
    heldout = [
        ("Bodart_07_oblique00", bodart_root / "07_oblique00" / "oblique00.mp4", bodart_root / "07_oblique00" / "GRP_oblique00.dat"),
        ("Bodart_08_oblique01", bodart_root / "08_oblique01" / "oblique01.mp4", bodart_root / "08_oblique01" / "GRP_oblique01.dat"),
    ]

    for bname, vpath, gpath in heldout:
        if not (vpath.exists() and gpath.exists() and ref_dat.exists()):
            continue

        def _make_fn(mkey: str):
            def _fn(frames, fps):
                n_p = min(12, len(frames) - 1)
                if mkey in ("dis_fast", "dis_medium", "neuflow_v2", "raft"):
                    vel = compute_mean_velocity_field(frames, method=mkey, fps=1.0, meters_per_pixel=1.0, use_glare_filter=False, max_pairs=n_p)
                    return vel["u_ms"], vel["v_ms"]
                ref_map = {
                    "v5": (ref_v5, "dis_fast"),
                    "v5_i8": (ref_v5_i8, "dis_fast"),
                    "v6_fast": (ref_v6, "dis_fast"),
                    "v6_med": (ref_v6, "dis_medium"),
                    "v6_med_i8": (ref_v6_i8, "dis_medium"),
                }
                ref_obj, b_meth = ref_map[mkey]
                u_m, v_m, _ = _run_hydronet_pairs(frames, ref_obj, fps=1.0, mpp=1.0, max_pairs=n_p, base_method=b_meth)
                return u_m, v_m
            return _fn

        models = [("dis_fast", "dis_fast"), ("dis_medium", "dis_medium"), ("neuflow_v2", "neuflow_v2"), ("raft", "raft")]
        if ref_v5:
            models.append(("HydroNet_v5_FP32", "v5"))
        if ref_v5_i8:
            models.append(("HydroNet_v5_INT8", "v5_i8"))
        if ref_v6:
            models.append(("DIS-Fast+HydroNet_v6", "v6_fast"))
            models.append(("DIS-Med+HydroNet_v6", "v6_med"))
        if ref_v6_i8:
            models.append(("DIS-Med+HydroNet_v6_INT8", "v6_med_i8"))

        for mlabel, mkey in models:
            t0 = time.perf_counter()
            res = evaluate_on_bodart_scenario(vpath, gpath, ref_dat, _make_fn(mkey), target_width=480, max_frames=14)
            fps_p = round(12.0 / max(time.perf_counter() - t0, 1e-6), 1)
            rows.append({"benchmark": bname, "model": mlabel, "epe_mae": res["epe_mae_ms"], "mape_pct": res["mape_pct"], "cpu_fps": fps_p})
            print(f"[{bname:20s} | {mlabel:18s}] MAE={res['epe_mae_ms']:.4f} m/s | MAPE={res['mape_pct']:.1f}% | FPS={fps_p:.1f}", flush=True)

    # 2. ROTATED 90 & 180 GLARE OOD (Exact same seeds as v5 benchmark)
    for ang_name, k_rot in [("Rotated_90_Glare", 1), ("Rotated_180_Glare", 2)]:
        gen_w, gen_h = (320, 480) if (k_rot % 2 == 1) else (480, 320)
        bench = generate_synthetic_river_boulder(width=gen_w, height=gen_h, num_frames=10, fps=30.0, meters_per_pixel=0.01, u_inf_ms=1.25, add_glare=True, seed=919 + k_rot)
        frames_r = [np.rot90(f, k_rot).copy() for f in bench["frames"]]
        _, gt_u_r, gt_v_r, obs_r = rotate_flow_field(bench["frames"][0], bench["gt_u_ms"], bench["gt_v_ms"], bench["obstacle_mask"], k_rot)
        valid = ~obs_r

        for mlabel, mkey in [("dis_fast", "dis_fast"), ("dis_medium", "dis_medium"), ("neuflow_v2", "neuflow_v2")]:
            vel = compute_mean_velocity_field(frames_r, method=mkey, fps=30.0, meters_per_pixel=0.01, use_glare_filter=False, max_pairs=8)
            epe = float(np.mean(np.hypot(vel["u_ms"][valid] - gt_u_r[valid], vel["v_ms"][valid] - gt_v_r[valid])))
            rows.append({"benchmark": ang_name, "model": mlabel, "epe_mae": round(epe, 4), "mape_pct": 0.0, "cpu_fps": vel["cpu_fps"]})
            print(f"[{ang_name:20s} | {mlabel:18s}] MAE={epe:.4f} m/s | FPS={vel['cpu_fps']:.1f}", flush=True)

        for mlabel, ref, b_meth in [
            ("HydroNet_v5_FP32", ref_v5, "dis_fast"),
            ("HydroNet_v5_INT8", ref_v5_i8, "dis_fast"),
            ("DIS-Fast+HydroNet_v6", ref_v6, "dis_fast"),
            ("DIS-Med+HydroNet_v6", ref_v6, "dis_medium"),
            ("DIS-Med+HydroNet_v6_INT8", ref_v6_i8, "dis_medium"),
        ]:
            if ref is None:
                continue
            ur, vr, fps_p = _run_hydronet_pairs(frames_r, ref, fps=30.0, mpp=0.01, max_pairs=8, base_method=b_meth)
            epe = float(np.mean(np.hypot(ur[valid] - gt_u_r[valid], vr[valid] - gt_v_r[valid])))
            rows.append({"benchmark": ang_name, "model": mlabel, "epe_mae": round(epe, 4), "mape_pct": 0.0, "cpu_fps": fps_p})
            print(f"[{ang_name:20s} | {mlabel:24s}] MAE={epe:.4f} m/s | FPS={fps_p:.1f}", flush=True)

    csv_path = ROOT / "results" / "v6_final_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "model", "epe_mae", "mape_pct", "cpu_fps"])
        w.writeheader()
        w.writerows(rows)

    # Plot v6 comparison chart
    benches = list(dict.fromkeys(r["benchmark"] for r in rows))
    plot_models = ["dis_fast", "dis_medium", "neuflow_v2", "HydroNet_v5_FP32", "DIS-Med+HydroNet_v6", "DIS-Med+HydroNet_v6_INT8"]
    colors = ["#94a3b8", "#38bdf8", "#c084fc", "#f87171", "#22c55e", "#10b981"]
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")
    x = np.arange(len(benches))
    w = 0.13
    for idx, (m, col) in enumerate(zip(plot_models, colors)):
        vals = [next((float(r["epe_mae"]) for r in rows if r["benchmark"] == b and r["model"] == m), 0.0) for b in benches]
        ax.bar(x + (idx - 2.5) * w, vals, w, label=m, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(benches, color="white", fontsize=9)
    ax.set_ylabel("True Velocity MAE (m/s, lower is better)", color="white")
    ax.set_title("HydroCast v6.0 Benchmark: True Bodart .dat GT & Rotated Glare (Native-Res 8-ch HydroNet v6 vs. Peer Models)", color="white", fontsize=10.5, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0e1117", edgecolor="#30363d", labelcolor="white", fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.25, color="#8b949e")
    plt.tight_layout()
    fig.savefig(ROOT / "docs" / "assets" / "v6_final_comparison.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. ADVERSE REAL-RIVER STRESS TEST (Held-out geul_control.mp4 + weather degradations vs clean NeuFlow v2 consensus)
    geul_ctrl = ROOT / "data" / "public" / "geul_control.mp4"
    adv_rows: list[dict[str, object]] = []
    if geul_ctrl.exists() and DEFAULT_NEUFLOW_PATH.exists() and ref_v6 is not None:
        neuflow = NeuFlowV2Estimator(DEFAULT_NEUFLOW_PATH)
        cap = cv2.VideoCapture(str(geul_ctrl))
        clean_frames = []
        while len(clean_frames) < 10:
            ok, fr = cap.read()
            if not ok:
                break
            h, w_f = fr.shape[:2]
            clean_frames.append(cv2.resize(fr, (480, int(round(h * 480 / float(w_f))))))
        cap.release()

        # Ground-truth proxy on CLEAN unseen river via FB-consistent NeuFlow v2
        u_ref, v_ref, v_lbl = _fb_consistent_neuflow_target(neuflow, clean_frames[0], clean_frames[1], fb_thresh_px=0.5)
        rng = np.random.default_rng(777)
        f0_sh, f1_sh, _ = apply_handheld_shake_pair(clean_frames[0], clean_frames[1], rng, max_shift_px=2.0, max_rot_deg=0.5)
        g0_sh = cv2.cvtColor(f0_sh, cv2.COLOR_BGR2GRAY)
        g1_sh = cv2.cvtColor(f1_sh, cv2.COLOR_BGR2GRAY)
        g1_stab = stabilize_frame_pair(g0_sh, g1_sh)
        f1_stab = cv2.cvtColor(g1_stab, cv2.COLOR_GRAY2BGR)
        scenarios = [
            ("Clean_Real_GeulCtrl", clean_frames[0], clean_frames[1]),
            ("Rain_Streaks", apply_rain_streaks(clean_frames[0], rng), apply_rain_streaks(clean_frames[1], rng)),
            ("Turbid_Sediment", apply_turbid_sediment(clean_frames[0], rng, 0.55), apply_turbid_sediment(clean_frames[1], rng, 0.55)),
            ("LowLight_Night", apply_low_light_night(clean_frames[0], rng, 2.2, 0.38, 7.0), apply_low_light_night(clean_frames[1], rng, 2.2, 0.38, 7.0)),
            ("Handheld_Shake_Stab", cv2.cvtColor(g0_sh, cv2.COLOR_GRAY2BGR), f1_stab),
        ]
        for sname, f0, f1 in scenarios:
            g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
            uf, vf = estimate_flow(g0, g1, method="dis_fast")
            um, vm = estimate_flow(g0, g1, method="dis_medium")
            u6f, v6f, _ = ref_v6.refine(uf, vf, f0, f1, fps=1.0, meters_per_pixel=1.0)
            u6m, v6m, _ = ref_v6.refine(um, vm, f0, f1, fps=1.0, meters_per_pixel=1.0)
            for mname, up, vp in [
                ("dis_fast", uf, vf),
                ("dis_medium", um, vm),
                ("DIS-Fast+HydroNet_v6", u6f, v6f),
                ("DIS-Med+HydroNet_v6", u6m, v6m),
            ]:
                epe = float(np.mean(np.hypot(up[v_lbl] - u_ref[v_lbl], vp[v_lbl] - v_ref[v_lbl])))
                adv_rows.append({"condition": sname, "model": mname, "epe_px": round(epe, 4)})
                print(f"[ADVERSE {sname:20s} | {mname:20s}] EPE={epe:.4f} px", flush=True)

        adv_csv = ROOT / "results" / "adverse_river_benchmark.csv"
        with adv_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["condition", "model", "epe_px"])
            w.writeheader()
            w.writerows(adv_rows)

    print(f"[SAVED] {csv_path} & docs/assets/v6_final_comparison.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
