"""Experiment 23: Zero-Shot Real Fixed-Camera River OOD Benchmark (Zenodo 21047541 + Geul Control).

Evaluates strictly zero-shot across all 13 real fixed-camera clips from Khan & Young (2026)
Zenodo 21047541 (BSF, First dam, UWRL — including Night, Low-light, Snow, Sun-glare) plus
held-out `data/public/geul_control.mp4`:
  - Compares `dis_medium` (0 KB), `DIS-Med + HydroNet v7` (532.8 KB), and `neuflow_v2` (40.2 MB).
  - Measures static-bank leakage (`bank_mae_px` on static bank masks via `detect_static_obstacles`),
    Temporal Consistency QC pass rate (`qc_pass_pct`), consensus water EPE vs `NeuFlow v2` on
    high-QC water pixels, and CPU throughput (FPS).
"""

from __future__ import annotations

import gc
import json
import pathlib
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.dl_models import DEFAULT_NEUFLOW_PATH, get_model_pool
from hydrocast.hydronet_infer import HydroNetV7ONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.preprocess import detect_static_obstacles


def _load_clip(video_path: pathlib.Path, target_w: int = 480, max_frames: int = 36) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        if w != target_w:
            fr = cv2.resize(fr, (target_w, int(round(h * target_w / float(w)))))
        frames.append(fr)
    cap.release()
    return frames, fps


def _classify_condition(name: str) -> str:
    low = name.lower()
    if "night" in low:
        return "Night"
    if "low_light" in low:
        return "Low-Light"
    if "snow" in low:
        return "Snow"
    if "glare" in low:
        return "Sun-Glare"
    return "Daylight"


def main() -> None:
    z_dir = ROOT / "data" / "diverse_rivers_21047541"
    clips: list[tuple[str, str, pathlib.Path]] = []
    if z_dir.exists():
        for vp in sorted(z_dir.rglob("*.mp4")):
            site = vp.parent.name
            clips.append((f"{site}/{vp.stem}", _classify_condition(vp.stem), vp))
    geul_ctrl = ROOT / "data" / "public" / "geul_control.mp4"
    if geul_ctrl.exists():
        clips.append(("Geul/geul_control", "Daylight-Control", geul_ctrl))

    if not clips:
        raise FileNotFoundError("No real-river OOD clips found in data/diverse_rivers_21047541 or data/public/geul_control.mp4")

    v7 = HydroNetV7ONNXRefiner(ROOT / "edge_model" / "hydronet_v7.onnx")
    has_neuflow = DEFAULT_NEUFLOW_PATH.exists()
    pool = get_model_pool() if has_neuflow else None

    rows: list[dict[str, object]] = []
    for clip_id, cond, vp in clips:
        frames, fps = _load_clip(vp, target_w=480, max_frames=36)
        if len(frames) < 4:
            continue

        obs_mask = detect_static_obstacles(frames[: min(24, len(frames))], std_thresh=4.0)
        water_mask = ~obs_mask
        has_bank = int(np.sum(obs_mask)) >= 50
        has_water = int(np.sum(water_mask)) >= 100

        # 1. DIS-Medium (0 KB)
        vel_dis = compute_mean_velocity_field(
            frames,
            method="dis_medium",
            fps=1.0,
            meters_per_pixel=1.0,
            use_glare_filter=True,
            max_pairs=10,
            stride="auto",
            static_mask=obs_mask,
            return_temporal_qc=True,
        )
        stride_used = int(vel_dis["stride_used"])
        dis_u, dis_v = vel_dis["u_ms"], vel_dis["v_ms"]
        dis_spd = np.hypot(dis_u, dis_v)
        dis_bank = float(np.mean(dis_spd[obs_mask])) if has_bank else 0.0

        # 2. DIS-Med + HydroNet v7 (532.8 KB)
        vel_v7 = v7.refine_sequence(
            frames,
            base_method="dis_medium",
            fps=1.0,
            meters_per_pixel=1.0,
            use_glare_filter=True,
            max_pairs=10,
            stride=stride_used,
            static_mask=obs_mask,
            return_temporal_qc=True,
        )
        v7_u, v7_v = vel_v7["u_ms"], vel_v7["v_ms"]
        v7_spd = np.hypot(v7_u, v7_v)
        v7_bank = float(np.mean(v7_spd[obs_mask])) if has_bank else 0.0

        row: dict[str, object] = {
            "clip": clip_id,
            "condition": cond,
            "fps": round(fps, 2),
            "stride_used": stride_used,
            "static_bank_pct": round(100.0 * float(np.mean(obs_mask)), 1),
            "dis_bank_mae_px": round(dis_bank, 4),
            "v7_bank_mae_px": round(v7_bank, 4),
            "dis_qc_pass_pct": round(float(vel_dis.get("qc_pass_pct", 0.0)), 1),
            "v7_qc_pass_pct": round(float(vel_v7.get("qc_pass_pct", 0.0)), 1),
            "dis_cpu_fps": float(vel_dis["cpu_fps"]),
            "v7_cpu_fps": float(vel_v7["cpu_fps"]),
        }

        # 3. NeuFlow v2 (40.2 MB) consensus reference
        if has_neuflow and pool is not None:
            vel_nf = compute_mean_velocity_field(
                frames,
                method="neuflow_v2",
                fps=1.0,
                meters_per_pixel=1.0,
                use_glare_filter=True,
                max_pairs=10,
                stride=stride_used,
                static_mask=obs_mask,
                model_pool=pool,
                return_temporal_qc=True,
            )
            nf_u, nf_v = vel_nf["u_ms"], vel_nf["v_ms"]
            nf_spd = np.hypot(nf_u, nf_v)
            nf_bank = float(np.mean(nf_spd[obs_mask])) if has_bank else 0.0

            qc_mask_nf = vel_nf["temporal_qc"]["qc_mask"] & water_mask
            eval_mask = qc_mask_nf if int(np.sum(qc_mask_nf)) >= 100 else water_mask
            if has_water:
                dis_vs_nf = float(np.mean(np.hypot(dis_u[eval_mask] - nf_u[eval_mask], dis_v[eval_mask] - nf_v[eval_mask])))
                v7_vs_nf = float(np.mean(np.hypot(v7_u[eval_mask] - nf_u[eval_mask], v7_v[eval_mask] - nf_v[eval_mask])))
            else:
                dis_vs_nf, v7_vs_nf = 0.0, 0.0

            row["nf_bank_mae_px"] = round(nf_bank, 4)
            row["nf_qc_pass_pct"] = round(float(vel_nf.get("qc_pass_pct", 0.0)), 1)
            row["nf_cpu_fps"] = float(vel_nf["cpu_fps"])
            row["dis_vs_neuflow_epe_px"] = round(dis_vs_nf, 4)
            row["v7_vs_neuflow_epe_px"] = round(v7_vs_nf, 4)

        rows.append(row)
        print(
            f"[{cond:15s}] {clip_id:34s} s={stride_used} | bank: dis={dis_bank:.4f} v7={v7_bank:.4f} "
            f"| qc%: dis={row['dis_qc_pass_pct']:4.1f} v7={row['v7_qc_pass_pct']:4.1f}",
            flush=True,
        )

    if pool is not None:
        pool.clear()
        gc.collect()

    summary: dict[str, object] = {
        "n_clips": len(rows),
        "mean_dis_bank_mae_px": round(float(np.mean([r["dis_bank_mae_px"] for r in rows])), 4),
        "mean_v7_bank_mae_px": round(float(np.mean([r["v7_bank_mae_px"] for r in rows])), 4),
        "mean_dis_qc_pass_pct": round(float(np.mean([r["dis_qc_pass_pct"] for r in rows])), 1),
        "mean_v7_qc_pass_pct": round(float(np.mean([r["v7_qc_pass_pct"] for r in rows])), 1),
        "mean_dis_cpu_fps": round(float(np.mean([r["dis_cpu_fps"] for r in rows])), 2),
        "mean_v7_cpu_fps": round(float(np.mean([r["v7_cpu_fps"] for r in rows])), 2),
    }
    if has_neuflow:
        summary["mean_nf_bank_mae_px"] = round(float(np.mean([r["nf_bank_mae_px"] for r in rows])), 4)
        summary["mean_nf_cpu_fps"] = round(float(np.mean([r["nf_cpu_fps"] for r in rows])), 2)
        summary["mean_dis_vs_neuflow_epe_px"] = round(float(np.mean([r["dis_vs_neuflow_epe_px"] for r in rows])), 4)
        summary["mean_v7_vs_neuflow_epe_px"] = round(float(np.mean([r["v7_vs_neuflow_epe_px"] for r in rows])), 4)

    out = {
        "dataset": "Khan & Young (2026) Zenodo 21047541 (13 fixed-camera clips: Night, Low-Light, Snow, Sun-Glare, Daylight) + Geul Control",
        "summary": summary,
        "clips": rows,
    }
    (ROOT / "results" / "diverse_real_rivers_ood.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2-panel dark summary chart
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=150)
    fig.patch.set_facecolor("#0e1117")
    for ax in axes:
        ax.set_facecolor("#151a24")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    labels = [r["clip"].split("/")[-1][:18] for r in rows]
    x = np.arange(len(labels))
    w = 0.27 if has_neuflow else 0.36
    axes[0].bar(x - w / 2 if not has_neuflow else x - w, [r["dis_bank_mae_px"] for r in rows], width=w, color="#38bdf8", label="dis_medium (0 KB)")
    axes[0].bar(x + w / 2 if not has_neuflow else x, [r["v7_bank_mae_px"] for r in rows], width=w, color="#22d3ee", label="HydroNet v7 (533 KB)")
    if has_neuflow:
        axes[0].bar(x + w, [r["nf_bank_mae_px"] for r in rows], width=w, color="#fb7185", label="NeuFlow v2 (40.2 MB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=38, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Static Bank Leakage (px, Lower = Better)", color="#cbd5e1")
    axes[0].set_title(
        f"Real Fixed-Camera OOD: Bank Leakage\n(dis={summary['mean_dis_bank_mae_px']:.3f} vs v7={summary['mean_v7_bank_mae_px']:.3f} px)",
        color="white",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].grid(axis="y", alpha=0.22, color="#475569")
    axes[0].legend(fontsize=8, facecolor="#0e1117", edgecolor="#334155", labelcolor="white")

    w2 = 0.36
    axes[1].bar(x - w2 / 2, [r["dis_qc_pass_pct"] for r in rows], width=w2, color="#94a3b8", label="dis_medium QC Pass %")
    axes[1].bar(x + w2 / 2, [r["v7_qc_pass_pct"] for r in rows], width=w2, color="#10b981", label="HydroNet v7 QC Pass %")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=38, ha="right", fontsize=7.5)
    axes[1].set_ylabel("Temporal Consistency QC Pass (%)", color="#cbd5e1")
    axes[1].set_title(
        f"Adverse-Weather Temporal QC Pass Rate\n(dis={summary['mean_dis_qc_pass_pct']:.1f}% vs v7={summary['mean_v7_qc_pass_pct']:.1f}%)",
        color="white",
        fontsize=10,
        fontweight="bold",
    )
    axes[1].grid(axis="y", alpha=0.22, color="#475569")
    axes[1].legend(fontsize=8, facecolor="#0e1117", edgecolor="#334155", labelcolor="white")

    plt.tight_layout()
    out_png = ROOT / "docs" / "assets" / "diverse_real_rivers_ood.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
