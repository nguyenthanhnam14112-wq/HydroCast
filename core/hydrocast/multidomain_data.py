"""Multi-domain dataset builder: 360-deg Synthetic + Real Rivers + Bodart (Zenodo 6956608)."""

from __future__ import annotations

import pathlib
import cv2
import numpy as np

from .dl_models import DEFAULT_NEUFLOW_PATH, NeuFlowV2Estimator
from .optical_flow import estimate_flow
from .preprocess import detect_static_obstacles
from .synthetic_bench import generate_synthetic_river_boulder

ROOT = pathlib.Path(__file__).resolve().parents[2]


def rotate_flow_field(
    img: np.ndarray, u: np.ndarray, v: np.ndarray, obs: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact vector-consistent 90*k degree CCW rotation in image coordinates (x right, y down)."""
    k = k % 4
    if k == 0:
        return img, u, v, obs
    img_r = np.rot90(img, k).copy()
    obs_r = np.rot90(obs, k).copy()
    if k == 1:  # 90 deg CCW: x' = y, y' = W-1-x => u' = v, v' = -u
        u_r = np.rot90(v, 1).copy()
        v_r = -np.rot90(u, 1).copy()
    elif k == 2:  # 180 deg: u' = -u, v' = -v
        u_r = -np.rot90(u, 2).copy()
        v_r = -np.rot90(v, 2).copy()
    else:  # 270 deg CCW (90 deg CW): u' = -v, v' = u
        u_r = -np.rot90(v, 3).copy()
        v_r = np.rot90(u, 3).copy()
    return img_r, u_r, v_r, obs_r


def _fb_consistent_neuflow_target(
    neuflow: NeuFlowV2Estimator, f0: np.ndarray, f1: np.ndarray, fb_thresh_px: float = 0.75
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = f0.shape[:2]
    u_fw, v_fw = neuflow.estimate(f0, f1)
    u_bw, v_bw = neuflow.estimate(f1, f0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = np.clip(xx + u_fw, 0, w - 1)
    my = np.clip(yy + v_fw, 0, h - 1)
    u_bw_w = cv2.remap(u_bw, mx, my, cv2.INTER_LINEAR)
    v_bw_w = cv2.remap(v_bw, mx, my, cv2.INTER_LINEAR)
    fb_err = np.hypot(u_fw + u_bw_w, v_fw + v_bw_w)
    valid_lbl = fb_err < fb_thresh_px
    return u_fw.astype(np.float32), v_fw.astype(np.float32), valid_lbl


def _extract_video_samples(
    video_path: pathlib.Path,
    neuflow: NeuFlowV2Estimator,
    width: int = 256,
    height: int = 160,
    max_samples: int = 12,
    frame_stride: int = 4,
) -> list[dict[str, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    raw_frames = []
    while len(raw_frames) < max_samples * frame_stride + 4:
        ok, fr = cap.read()
        if not ok:
            break
        raw_frames.append(cv2.resize(fr, (width, height)))
    cap.release()
    if len(raw_frames) < 4:
        return []

    obs_mask = detect_static_obstacles(raw_frames[: min(20, len(raw_frames))])
    samples: list[dict[str, np.ndarray]] = []
    for idx in range(0, min(len(raw_frames) - 1, max_samples * frame_stride), frame_stride):
        f0, f1 = raw_frames[idx], raw_frames[idx + 1]
        g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        u_fast, v_fast = estimate_flow(g0, g1, method="dis_fast")
        u_gt, v_gt, valid_lbl = _fb_consistent_neuflow_target(neuflow, f0, f1)

        x_in = np.stack([u_fast, v_fast, g0.astype(np.float32) / 255.0, obs_mask.astype(np.float32)], axis=0)
        y_uv = np.stack([u_gt, v_gt], axis=0)
        samples.append(
            {
                "x": x_in.astype(np.float32),
                "y": y_uv.astype(np.float32),
                "valid_lbl": valid_lbl,
                "water": ~obs_mask,
            }
        )
    return samples


def build_multidomain_v3_dataset(
    width: int = 256,
    height: int = 160,
    n_syn_train: int = 36,
    n_syn_val: int = 10,
) -> dict[str, dict[str, np.ndarray]]:
    """Build multi-domain Train/Val tensors in pixel/frame space with strict OOD hold-outs."""
    tr_x, tr_y, tr_lbl, tr_wat = [], [], [], []
    va_x, va_y, va_lbl, va_wat = [], [], [], []

    def _add_syn(seeds: range, out_lists: tuple[list, list, list, list]) -> None:
        lx, ly, ll, lw = out_lists
        for s in seeds:
            rng = np.random.default_rng(s)
            u_inf = float(rng.uniform(0.6, 1.9))
            add_glare = bool(rng.random() < 0.75)
            k_rot = int(rng.integers(0, 4))
            # Generate square-friendly or resized scene so 90-deg rot always matches (height, width)
            gen_w, gen_h = (height, width) if (k_rot % 2 == 1) else (width, height)
            bench = generate_synthetic_river_boulder(
                width=gen_w, height=gen_h, num_frames=6, fps=30.0, meters_per_pixel=0.015,
                u_inf_ms=u_inf, add_glare=add_glare, seed=s,
            )
            f0, f1 = bench["frames"][0], bench["frames"][1]
            # Convert GT from m/s to pixels/frame
            scale_px = 1.0 / (float(bench["fps"]) * float(bench["meters_per_pixel"]))
            u_gt_px = bench["gt_u_ms"] * scale_px
            v_gt_px = bench["gt_v_ms"] * scale_px
            obs = bench["obstacle_mask"]

            # Apply exact vector-consistent rotation
            f0_r, u_gt_r, v_gt_r, obs_r = rotate_flow_field(f0, u_gt_px, v_gt_px, obs, k_rot)
            f1_r = np.rot90(f1, k_rot).copy() if k_rot != 0 else f1
            g0 = cv2.cvtColor(f0_r, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(f1_r, cv2.COLOR_BGR2GRAY)
            u_fast, v_fast = estimate_flow(g0, g1, method="dis_fast")

            x_in = np.stack([u_fast, v_fast, g0.astype(np.float32) / 255.0, obs_r.astype(np.float32)], axis=0)
            y_uv = np.stack([u_gt_r, v_gt_r], axis=0)
            lx.append(x_in.astype(np.float32))
            ly.append(y_uv.astype(np.float32))
            ll.append(~obs_r)
            lw.append(~obs_r)

    _add_syn(range(4000, 4000 + n_syn_train), (tr_x, tr_y, tr_lbl, tr_wat))
    _add_syn(range(5000, 5000 + n_syn_val), (va_x, va_y, va_lbl, va_wat))

    # Domain 2 & 3: Real Rivers + Bodart (train scenarios 01..05 only; hold out 06..08 & geul_control!)
    if DEFAULT_NEUFLOW_PATH.exists():
        neuflow = NeuFlowV2Estimator(DEFAULT_NEUFLOW_PATH)
        real_train_vids = [
            ROOT / "data" / "public" / "geul_hommerich_ortho.mp4",
            ROOT / "data" / "public" / "ngwerere_20191103.mp4",
        ]
        bodart_dir = ROOT / "data" / "bodart_6956608"
        if bodart_dir.exists():
            all_bodart = sorted(bodart_dir.rglob("*.mp4")) + sorted(bodart_dir.rglob("*.avi"))
            # Strictly train only on scenarios 01..05 (keep 06..08 for Zero-Shot OOD test)
            for vp in all_bodart:
                name_low = vp.as_posix().lower()
                if any(tag in name_low for tag in ("01_", "02_", "03_", "04_", "05_")):
                    real_train_vids.append(vp)

        for vp in real_train_vids:
            if not vp.exists():
                continue
            samps = _extract_video_samples(vp, neuflow, width=width, height=height, max_samples=6, frame_stride=4)
            # Put 80% into train, 20% into val (at least 1 in val if >=3 samples)
            for idx, sm in enumerate(samps):
                if idx == len(samps) - 1 and len(samps) >= 3:
                    va_x.append(sm["x"])
                    va_y.append(sm["y"])
                    va_lbl.append(sm["valid_lbl"])
                    va_wat.append(sm["water"])
                else:
                    tr_x.append(sm["x"])
                    tr_y.append(sm["y"])
                    tr_lbl.append(sm["valid_lbl"])
                    tr_wat.append(sm["water"])

    return {
        "train": {
            "x": np.stack(tr_x, axis=0),
            "y": np.stack(tr_y, axis=0),
            "valid_lbl": np.stack(tr_lbl, axis=0),
            "water": np.stack(tr_wat, axis=0),
        },
        "val": {
            "x": np.stack(va_x, axis=0),
            "y": np.stack(va_y, axis=0),
            "valid_lbl": np.stack(va_lbl, axis=0),
            "water": np.stack(va_wat, axis=0),
        },
    }
