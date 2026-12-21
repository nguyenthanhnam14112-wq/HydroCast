"""Bandini et al. (2021) Zenodo 5149856 zero-shot Nordic river evaluation utilities.

Fixes known dataset & geometry pitfalls:
  1. SHA-256 + distance-array duplicate guard: detects that Ätran/MFpro.mat is a misplaced
     copy of Kilan/MFpro.mat (28.6 m span vs. Ätran PIV.mat 46.6 m span), excludes Ätran
     from the 4-river in-situ ADCP/MFpro MAE, and reports Ätran separately vs. PIV.mat.
  2. Krokån MFpro.mat `vel_0_2` fix when `vel_surf` exhibits near-surface probe dropout.
  3. Nadir water mask (`segment_nadir_water`) + flow-perpendicular cross-section width
     for accurate m/px scaling on nadir UAV clips.
  4. UTF-8 normalized Nordic site names (`Krokån`, `Ätran`, `Guden_GamleSkibelundvej`, etc.).
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

import cv2
import numpy as np
import scipy.io

from .dl_models import segment_nadir_water


def normalize_bandini_site_name(raw_name: str) -> str:
    """Normalize CP437/CP850-unzipped Nordic river directory names to clean UTF-8."""
    low = raw_name.lower()
    if "krok" in low:
        return "Krokån"
    if "tran" in low:
        return "Ätran"
    return raw_name


def _finite_nonneg(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    return a[np.isfinite(a) & (a >= 0.0)]


def load_bandini_sites(base_dir: str | pathlib.Path) -> list[dict[str, object]]:
    """Discover and validate all Bandini et al. (2021) sites with duplicate-GT detection."""
    base = pathlib.Path(base_dir)
    site_dirs = sorted([d for d in base.iterdir() if d.is_dir()])

    seen_file_hashes: dict[str, str] = {}
    seen_dist_sigs: dict[str, str] = {}
    sites: list[dict[str, object]] = []

    for sdir in site_dirs:
        mp4s = sorted((sdir / "Video_PIV").glob("*.mp4"))
        if not mp4s:
            continue
        site_name = normalize_bandini_site_name(sdir.name)
        gt_file = sdir / "ADCP.mat" if (sdir / "ADCP.mat").exists() else sdir / "MFpro.mat"
        if not gt_file.exists():
            continue
        gt_type = "ADCP" if gt_file.name == "ADCP.mat" else "OTT MFpro"

        file_sha = hashlib.sha256(gt_file.read_bytes()).hexdigest()
        gt_mat = scipy.io.loadmat(str(gt_file))
        dist_arr = np.asarray(gt_mat["distance"], dtype=np.float64).ravel()
        dist_fin = dist_arr[np.isfinite(dist_arr)]
        dist_sig = hashlib.sha256(np.round(dist_fin, 4).tobytes()).hexdigest()
        gt_xs_width_m = float(np.max(dist_fin) - np.min(dist_fin)) if dist_fin.size >= 2 else 0.0

        # PIV.mat reference (width + mean surface velocity)
        piv_mean = None
        piv_xs_width_m = None
        piv_path = sdir / "PIV.mat"
        if piv_path.exists():
            piv_mat = scipy.io.loadmat(str(piv_path))
            if "v_surface_UAV" in piv_mat:
                pv = _finite_nonneg(piv_mat["v_surface_UAV"])
                if pv.size > 0:
                    piv_mean = float(np.mean(pv))
            if "distance_UAV_in_XS" in piv_mat:
                pd = np.asarray(piv_mat["distance_UAV_in_XS"], dtype=np.float64).ravel()
                pd = pd[np.isfinite(pd)]
                if pd.size >= 2:
                    piv_xs_width_m = float(np.max(pd) - np.min(pd))

        # Duplicate / mismatched in-situ GT guard
        dup_of = None
        if file_sha in seen_file_hashes:
            dup_of = seen_file_hashes[file_sha]
        elif dist_sig in seen_dist_sigs:
            dup_of = seen_dist_sigs[dist_sig]
        seen_file_hashes.setdefault(file_sha, site_name)
        seen_dist_sigs.setdefault(dist_sig, site_name)

        span_mismatch = (
            piv_xs_width_m is not None
            and gt_xs_width_m > 0.0
            and abs(piv_xs_width_m - gt_xs_width_m) > 5.0
        )
        is_duplicate_gt = (dup_of is not None) or span_mismatch

        # Velocity field selection: Krokån MFpro.mat vel_surf has near-surface probe dropout
        vel_surf = _finite_nonneg(gt_mat["vel_surf"]) if "vel_surf" in gt_mat else np.array([])
        vel_0_2 = _finite_nonneg(gt_mat["vel_0_2"]) if "vel_0_2" in gt_mat else np.array([])
        gt_field = "vel_surf"
        gt_vel = vel_surf
        if (
            site_name == "Krokån"
            and vel_0_2.size >= 10
            and (vel_surf.size == 0 or float(np.mean(vel_surf)) < 0.75 * float(np.mean(vel_0_2)))
        ):
            gt_field = "vel_0_2"
            gt_vel = vel_0_2

        xs_width_m = float(piv_xs_width_m) if (is_duplicate_gt and piv_xs_width_m) else float(gt_xs_width_m)
        gt_mean_ms = float(np.mean(gt_vel)) if gt_vel.size > 0 else float("nan")

        sites.append(
            {
                "site": site_name,
                "raw_dir": sdir.name,
                "video_path": mp4s[0],
                "gt_sensor": gt_type,
                "gt_field": gt_field,
                "gt_sha256": file_sha[:16],
                "is_duplicate_gt": bool(is_duplicate_gt),
                "duplicate_of": dup_of,
                "xs_width_m": round(xs_width_m, 2),
                "gt_mean_ms": round(gt_mean_ms, 4) if np.isfinite(gt_mean_ms) else None,
                "pivlab_mean_ms": round(piv_mean, 4) if piv_mean is not None else None,
            }
        )

    return sites


def estimate_perpendicular_river_width_px(
    water_mask: np.ndarray,
    u_px: np.ndarray,
    v_px: np.ndarray,
) -> float:
    """Measure river cross-section width in pixels perpendicular to dominant flow direction."""
    h, w = water_mask.shape[:2]
    ys, xs = np.nonzero(water_mask)
    if xs.size < 100:
        return float(w)

    ux = float(np.median(u_px[water_mask]))
    vy = float(np.median(v_px[water_mask]))
    mag = float(np.hypot(ux, vy))
    if mag < 1e-4:
        # Fallback to image width if flow direction is degenerate
        return float(np.percentile(xs, 95) - np.percentile(xs, 5))

    # Unit normal perpendicular to dominant flow
    nx = -vy / mag
    ny = ux / mag
    proj = xs.astype(np.float64) * nx + ys.astype(np.float64) * ny
    width_px = float(np.percentile(proj, 97.5) - np.percentile(proj, 2.5))
    return max(width_px, 0.25 * float(min(h, w)))


def read_bandini_clip(
    video_path: str | pathlib.Path,
    target_width: int = 480,
    max_frames: int = 48,
) -> tuple[list[np.ndarray], float]:
    """Load and resize a Bandini nadir UAV clip."""
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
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


def compute_nadir_water_mask_and_mpp(
    frames: list[np.ndarray],
    xs_width_m: float,
    u_px: np.ndarray,
    v_px: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Segment nadir water channel and compute metric meters-per-pixel across perpendicular width."""
    seg = segment_nadir_water(frames)
    water_mask = seg["water_mask"]
    width_px = estimate_perpendicular_river_width_px(water_mask, u_px, v_px)
    mpp = float(xs_width_m) / max(width_px, 1.0)
    return water_mask, mpp, width_px
