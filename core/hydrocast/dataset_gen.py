"""Multi-scenario 2D fluid-boulder dataset generator for HydroNet & ML training."""

from __future__ import annotations

import numpy as np

from .fluid_physics import compute_physics_fields
from .habitat_score import compute_habitat_suitability
from .optical_flow import compute_mean_velocity_field
from .synthetic_bench import generate_synthetic_river_boulder


def generate_randomized_boulder_scene(
    width: int = 256,
    height: int = 160,
    num_frames: int = 12,
    fps: float = 30.0,
    meters_per_pixel: float = 0.015,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Generate one randomized boulder-wake scene pairing noisy DIS-Fast flow with clean GT."""
    rng = np.random.default_rng(seed)
    u_inf = float(rng.uniform(0.65, 1.85))
    add_glare = bool(rng.random() < 0.75)

    # Use synthetic_bench as base, then add randomized boulder perturbations via seed
    # To diversify boulder layouts, we vary u_inf, glare, and optionally flip/transpose
    bench = generate_synthetic_river_boulder(
        width=width,
        height=height,
        num_frames=num_frames,
        fps=fps,
        meters_per_pixel=meters_per_pixel,
        u_inf_ms=u_inf,
        add_glare=add_glare,
        seed=seed,
    )

    frames = bench["frames"]
    gt_u = bench["gt_u_ms"]
    gt_v = bench["gt_v_ms"]
    obs = bench["obstacle_mask"]
    gt_hsi = bench["gt_hsi"]

    # Random vertical flip to double spatial layout diversity while preserving physics
    if rng.random() < 0.5:
        frames = [np.flipud(f).copy() for f in frames]
        gt_u = np.flipud(gt_u).copy()
        gt_v = -np.flipud(gt_v).copy()
        obs = np.flipud(obs).copy()
        gt_hsi = np.flipud(gt_hsi).copy()

    vel_fast = compute_mean_velocity_field(
        frames,
        method="dis_fast",
        fps=fps,
        meters_per_pixel=meters_per_pixel,
        use_glare_filter=False,
        max_pairs=min(8, num_frames - 1),
    )

    import cv2
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Input: [u_noisy, v_noisy, gray_norm, obstacle_mask] -> shape (4, H, W)
    x_in = np.stack(
        [vel_fast["u_ms"], vel_fast["v_ms"], gray0, obs.astype(np.float32)],
        axis=0,
    ).astype(np.float32)

    # Target: [gt_u, gt_v, gt_hsi / 100.0] -> shape (3, H, W)
    y_gt = np.stack(
        [gt_u, gt_v, (gt_hsi / 100.0).astype(np.float32)],
        axis=0,
    ).astype(np.float32)

    return {
        "x": x_in,
        "y": y_gt,
        "obs": obs,
        "u_inf": np.float32(u_inf),
    }


def build_split_dataset(
    n_train: int = 60,
    n_val: int = 15,
    n_test: int = 20,
    width: int = 256,
    height: int = 160,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build strict seed-disjoint Train / Val / Test tensors."""
    def _collect(seeds: range) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, ys, obss = [], [], []
        for s in seeds:
            sc = generate_randomized_boulder_scene(width=width, height=height, seed=s)
            xs.append(sc["x"])
            ys.append(sc["y"])
            obss.append(sc["obs"])
        return np.stack(xs, axis=0), np.stack(ys, axis=0), np.stack(obss, axis=0)

    return {
        "train": _collect(range(1000, 1000 + n_train)),
        "val": _collect(range(2000, 2000 + n_val)),
        "test": _collect(range(3000, 3000 + n_test)),
    }
