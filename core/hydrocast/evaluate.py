"""Quantitative evaluation metrics and 95% bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np

from .fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from .habitat_score import compute_habitat_suitability


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 300, seed: int = 42
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via 95% percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    if arr.size > 4000:
        rng = np.random.default_rng(seed)
        arr = rng.choice(arr, size=4000, replace=False)
    else:
        rng = np.random.default_rng(seed)

    means = np.empty(n_boot, dtype=np.float64)
    n = arr.size
    for i in range(n_boot):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = np.mean(sample)
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _f1_and_iou(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    p = pred & valid
    g = gt & valid
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return float(f1), float(iou)


def benchmark_against_ground_truth(
    pred_u_ms: np.ndarray,
    pred_v_ms: np.ndarray,
    gt_u_ms: np.ndarray,
    gt_v_ms: np.ndarray,
    obstacle_mask: np.ndarray,
    gt_eddy_mask: np.ndarray,
    gt_seam_mask: np.ndarray,
    gt_hsi: np.ndarray,
    meters_per_pixel: float = 0.01,
) -> dict[str, float]:
    """Evaluate predicted velocity, eddy/seam masks, and HSI capture against ground truth."""
    valid = ~obstacle_mask
    # Exclude 10px outer border from error metrics to avoid boundary padding artifacts
    h, w = valid.shape
    interior = valid.copy()
    if h > 24 and w > 24:
        interior[:10, :] = False
        interior[-10:, :] = False
        interior[:, :10] = False
        interior[:, -10:] = False

    du = pred_u_ms[interior] - gt_u_ms[interior]
    dv = pred_v_ms[interior] - gt_v_ms[interior]
    epe = np.hypot(du, dv)
    mae_mean, mae_lo, mae_hi = bootstrap_ci(epe)
    rmse = float(np.sqrt(np.mean(epe ** 2)))

    pred_speed = np.hypot(pred_u_ms[interior], pred_v_ms[interior])
    gt_speed = np.hypot(gt_u_ms[interior], gt_v_ms[interior])
    speed_mae = float(np.mean(np.abs(pred_speed - gt_speed)))

    # Angular error (degrees) where flow is non-trivial (> 0.1 m/s)
    moving = gt_speed > 0.10
    if np.any(moving):
        dot = (
            pred_u_ms[interior][moving] * gt_u_ms[interior][moving]
            + pred_v_ms[interior][moving] * gt_v_ms[interior][moving]
        )
        denom = np.maximum(pred_speed[moving] * gt_speed[moving], 1e-6)
        cos_a = np.clip(dot / denom, -1.0, 1.0)
        ang_err = float(np.mean(np.degrees(np.arccos(cos_a))))
    else:
        ang_err = 0.0

    pred_phys = compute_physics_fields(pred_u_ms, pred_v_ms, meters_per_pixel=meters_per_pixel)
    pred_eddy, pred_seam = detect_eddy_and_seam_masks(
        pred_phys["speed_ms"], pred_phys["vorticity_s1"], pred_phys["shear_s1"], obstacle_mask
    )
    eddy_f1, eddy_iou = _f1_and_iou(pred_eddy, gt_eddy_mask, interior)
    seam_f1, seam_iou = _f1_and_iou(pred_seam, gt_seam_mask, interior)

    pred_hsi = compute_habitat_suitability(
        pred_phys["speed_ms"], pred_phys["vorticity_s1"], pred_phys["shear_s1"], obstacle_mask
    )
    # Top-10% predicted HSI zone overlap with top-15% ground truth HSI
    pred_top = (pred_hsi >= np.percentile(pred_hsi[interior], 90)) & interior
    gt_top = (gt_hsi >= np.percentile(gt_hsi[interior], 85)) & interior
    hsi_precision = float(np.sum(pred_top & gt_top) / max(int(np.sum(pred_top)), 1))

    return {
        "epe_mae_ms": round(mae_mean, 4),
        "epe_ci95_low": round(mae_lo, 4),
        "epe_ci95_high": round(mae_hi, 4),
        "epe_rmse_ms": round(rmse, 4),
        "speed_mae_ms": round(speed_mae, 4),
        "angular_err_deg": round(ang_err, 2),
        "eddy_f1": round(eddy_f1, 4),
        "eddy_iou": round(eddy_iou, 4),
        "seam_f1": round(seam_f1, 4),
        "seam_iou": round(seam_iou, 4),
        "hsi_top10_precision": round(hsi_precision, 4),
    }
