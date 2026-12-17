"""Experiment 03: Evaluate HydroCast on real public river videos & generate demo GIFs."""

from __future__ import annotations

import json
import pathlib
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from hydrocast.habitat_score import compute_habitat_suitability, extract_cast_recommendations
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.preprocess import detect_static_obstacles
from hydrocast.synthetic_bench import generate_synthetic_river_boulder
from hydrocast.visualize import save_comparison_gif

REAL_VIDEOS = [
    {
        "key": "geul_hommerich_ortho",
        "filename": "geul_hommerich_ortho.mp4",
        "source": "Zenodo 15002591 (Hommerich, Geul River)",
        "meters_per_pixel": 0.015,
        "species": "stream_trout",
    },
    {
        "key": "geul_control",
        "filename": "geul_control.mp4",
        "source": "localdevices/pyorc (Geul Control)",
        "meters_per_pixel": 0.015,
        "species": "stream_trout",
    },
    {
        "key": "ngwerere_20191103",
        "filename": "ngwerere_20191103.mp4",
        "source": "localdevices/pyorc (Ngwerere River)",
        "meters_per_pixel": 0.020,
        "species": "river_carp",
    },
]


def load_resized_frames(path: pathlib.Path, max_frames: int = 30, target_width: int = 480) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > target_width:
            scale = target_width / float(w)
            frame = cv2.resize(frame, (target_width, int(round(h * scale))))
        frames.append(frame)
    cap.release()
    return frames, fps


def main() -> int:
    public_dir = ROOT / "data" / "public"
    results_dir = ROOT / "results"
    assets_dir = ROOT / "docs" / "assets"
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic boulder demo GIF
    bench = generate_synthetic_river_boulder(add_glare=False, seed=42)
    vel_syn = compute_mean_velocity_field(
        bench["frames"],
        method="dis_medium",
        fps=float(bench["fps"]),
        meters_per_pixel=float(bench["meters_per_pixel"]),
        use_glare_filter=False,
    )
    phys_syn = compute_physics_fields(
        vel_syn["u_ms"], vel_syn["v_ms"], meters_per_pixel=float(bench["meters_per_pixel"])
    )
    eddy_syn, seam_syn = detect_eddy_and_seam_masks(
        phys_syn["speed_ms"], phys_syn["vorticity_s1"], phys_syn["shear_s1"], bench["obstacle_mask"]
    )
    hsi_syn = compute_habitat_suitability(
        phys_syn["speed_ms"], phys_syn["vorticity_s1"], phys_syn["shear_s1"], bench["obstacle_mask"], species="stream_trout"
    )
    spots_syn = extract_cast_recommendations(
        hsi_syn, phys_syn["u_ms"], phys_syn["v_ms"], bench["obstacle_mask"],
        top_k=3, meters_per_pixel=float(bench["meters_per_pixel"]),
    )
    save_comparison_gif(
        bench["frames"], phys_syn["u_ms"], phys_syn["v_ms"], phys_syn["speed_ms"],
        eddy_syn, seam_syn, hsi_syn, spots_syn, bench["obstacle_mask"],
        assets_dir / "demo_boulder_eddy.gif",
    )
    print("[GIF ] Saved docs/assets/demo_boulder_eddy.gif")

    # 2. Real river videos
    real_records = []
    for item in REAL_VIDEOS:
        vpath = public_dir / item["filename"]
        if not vpath.exists():
            print(f"[SKIP] Missing {vpath}")
            continue
        frames, fps = load_resized_frames(vpath, max_frames=30, target_width=480)
        if len(frames) < 4:
            continue

        obs_mask = detect_static_obstacles(frames)
        mpp = float(item["meters_per_pixel"])
        vel = compute_mean_velocity_field(
            frames, method="dis_medium", fps=fps, meters_per_pixel=mpp,
            use_glare_filter=True, use_stabilization=False,
        )
        phys = compute_physics_fields(vel["u_ms"], vel["v_ms"], meters_per_pixel=mpp)
        eddy, seam = detect_eddy_and_seam_masks(
            phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs_mask
        )
        hsi = compute_habitat_suitability(
            phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs_mask, species=item["species"]
        )
        spots = extract_cast_recommendations(
            hsi, phys["u_ms"], phys["v_ms"], obs_mask, top_k=3, meters_per_pixel=mpp
        )

        valid = ~obs_mask
        spd_valid = phys["speed_ms"][valid]
        rec = {
            "dataset": item["key"],
            "source": item["source"],
            "resolution": f"{frames[0].shape[1]}x{frames[0].shape[0]}",
            "video_fps": round(fps, 2),
            "cpu_fps": vel["cpu_fps"],
            "mean_speed_ms": round(float(np.mean(spd_valid)), 3),
            "p95_speed_ms": round(float(np.percentile(spd_valid, 95)), 3),
            "eddy_area_pct": round(100.0 * float(np.mean(eddy[valid])), 2),
            "seam_area_pct": round(100.0 * float(np.mean(seam[valid])), 2),
            "top_hsi_score": spots[0]["hsi_score"] if spots else 0.0,
            "top_spots": spots,
        }
        real_records.append(rec)
        print(
            f"[REAL] {item['key']}: mean={rec['mean_speed_ms']} m/s, "
            f"p95={rec['p95_speed_ms']} m/s, eddy={rec['eddy_area_pct']}%, "
            f"seam={rec['seam_area_pct']}%, CPU_FPS={rec['cpu_fps']}"
        )

        if item["key"] == "geul_hommerich_ortho" or (
            item["key"] == "ngwerere_20191103" and not (assets_dir / "demo_real_river.gif").exists()
        ):
            save_comparison_gif(
                frames, phys["u_ms"], phys["v_ms"], phys["speed_ms"],
                eddy, seam, hsi, spots, obs_mask,
                assets_dir / "demo_real_river.gif",
            )
            print("[GIF ] Saved docs/assets/demo_real_river.gif")

    out_json = results_dir / "real_river_metrics.json"
    out_json.write_text(json.dumps(real_records, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
