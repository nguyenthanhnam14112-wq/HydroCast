"""Multi-segment long rocky river reach analyzer, mosaic stitcher, and global spot ranker."""

from __future__ import annotations

import cv2
import numpy as np

from .synthetic_bench import generate_synthetic_river_boulder


def generate_synthetic_long_reach(
    num_segments: int = 3,
    width: int = 360,
    height: int = 220,
    num_frames: int = 12,
    seed: int = 101,
) -> list[dict[str, object]]:
    """Generate sequential rocky river segments (upstream rapid -> boulder garden -> pool)."""
    configs = [
        {"label": "Reach 1: Upper Rapid", "scenario": "multi_scale_boulders", "u_inf_ms": 1.35},
        {"label": "Reach 2: Mixed Boulder Garden", "scenario": "multi_scale_boulders", "u_inf_ms": 1.15},
        {"label": "Reach 3: Lower Pool", "scenario": "two_boulders", "u_inf_ms": 0.95},
    ]
    segments: list[dict[str, object]] = []
    for i in range(max(1, num_segments)):
        cfg = configs[i % len(configs)]
        label = cfg["label"] if i < len(configs) else f"Reach {i + 1}"
        bench = generate_synthetic_river_boulder(
            width=width,
            height=height,
            num_frames=num_frames,
            u_inf_ms=float(cfg["u_inf_ms"]),
            add_glare=False,
            seed=seed + i * 37,
            scenario=str(cfg["scenario"]),
        )
        bench["label"] = label
        segments.append(bench)
    return segments


def stitch_reach_overlays(
    segment_overlays: list[np.ndarray],
    segment_labels: list[str] | None = None,
    try_auto_stitch: bool = False,
) -> np.ndarray:
    """Stitch sequential river segment overlays into one unified reach-strip panorama."""
    if not segment_overlays:
        return np.zeros((120, 320, 3), dtype=np.uint8)
    if len(segment_overlays) == 1:
        return segment_overlays[0].copy()

    if try_auto_stitch:
        try:
            stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
            status, pano = stitcher.stitch(segment_overlays)
            if status == cv2.Stitcher_OK and pano is not None and pano.shape[1] >= segment_overlays[0].shape[1]:
                return pano
        except Exception:
            pass

    target_h = int(min(img.shape[0] for img in segment_overlays))
    header_h = 26
    panels: list[np.ndarray] = []
    divider = np.full((target_h + header_h, 4, 3), (36, 44, 58), dtype=np.uint8)

    for idx, img in enumerate(segment_overlays):
        h, w = img.shape[:2]
        if h != target_h:
            new_w = max(1, int(round(w * (target_h / float(h)))))
            resized = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
        else:
            resized = img.copy()

        bar = np.full((header_h, resized.shape[1], 3), (18, 24, 34), dtype=np.uint8)
        lbl = segment_labels[idx] if segment_labels and idx < len(segment_labels) else f"Reach {idx + 1}"
        cv2.putText(bar, lbl, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 235, 255), 1, cv2.LINE_AA)
        panel = np.vstack([bar, resized])
        if idx > 0:
            panels.append(divider)
        panels.append(panel)

    return np.hstack(panels)


def rank_global_reach_spots(
    segment_results: list[dict[str, object]],
    top_k: int = 5,
) -> list[dict[str, object]]:
    """Aggregate and globally rank Top-K fishing spots across all river segments."""
    all_spots: list[dict[str, object]] = []
    for seg_idx, seg in enumerate(segment_results, start=1):
        label = str(seg.get("label", f"Reach {seg_idx}"))
        for s in seg.get("spots", []):
            row: dict[str, object] = {
                "River Reach": label,
                "HSI Score": float(s["hsi_score"]),
                "Flow Speed (m/s)": float(s["local_speed_ms"]),
                "Target (X, Y)": f"({s['target_x']}, {s['target_y']})",
                "Cast Entry (X, Y)": f"({s['cast_x']}, {s['cast_y']})",
            }
            if "est_depth_m" in s:
                row["Est. Depth (m)"] = float(s["est_depth_m"])
            all_spots.append(row)

    all_spots.sort(key=lambda r: float(r["HSI Score"]), reverse=True)
    ranked: list[dict[str, object]] = []
    for g_rank, row in enumerate(all_spots[:top_k], start=1):
        ranked.append({"Global Rank": f"#{g_rank}", **row})
    return ranked
