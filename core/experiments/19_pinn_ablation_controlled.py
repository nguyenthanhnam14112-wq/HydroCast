"""Controlled A/B Ablation: Pure EPE U-Net vs. Physics-Informed (Grad + Continuity) HydroNet v6.

Trains two identical HydroNetV6 (126,915 params) models under the EXACT same seed, dataset,
batch order, optimizer, and 25-epoch schedule on GPU, toggling ONLY physics loss terms
(lambda_grad, lambda_div). Evaluates both on held-out Bodart 07, Bodart 08, and Rotated 90° Glare.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bodart_gt import evaluate_on_bodart_scenario
from hydrocast.hydronet_v6 import HydroNetV6, compute_v6_features, hydronet_v6_loss
from hydrocast.optical_flow import estimate_flow
from hydrocast.preprocess import suppress_glare
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


class CachedV6Dataset(Dataset):
    def __init__(self, paths: list[pathlib.Path], crop_size: int = 256, augment: bool = True, seed: int = 42) -> None:
        self.paths = paths
        self.crop_size = crop_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with np.load(self.paths[idx]) as sm:
            x, y, lbl, wat = sm["x"], sm["y"], sm["valid_lbl"], sm["water"]
        _, h, w = x.shape
        cs = self.crop_size
        if h < cs or w < cs:
            ph, pw = max(0, cs - h), max(0, cs - w)
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
            y = np.pad(y, ((0, 0), (0, ph), (0, pw)), mode="edge")
            lbl = np.pad(lbl, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            wat = np.pad(wat, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            _, h, w = x.shape
        if self.augment:
            y0 = int(self.rng.integers(0, h - cs + 1)) if h > cs else 0
            x0 = int(self.rng.integers(0, w - cs + 1)) if w > cs else 0
        else:
            y0 = (h - cs) // 2
            x0 = (w - cs) // 2
        return (
            torch.from_numpy(x[:, y0 : y0 + cs, x0 : x0 + cs].copy()).float(),
            torch.from_numpy(y[:, y0 : y0 + cs, x0 : x0 + cs].copy()).float(),
            torch.from_numpy(lbl[y0 : y0 + cs, x0 : x0 + cs].copy()).bool(),
            torch.from_numpy(wat[y0 : y0 + cs, x0 : x0 + cs].copy()).bool(),
        )


def train_variant(
    train_paths: list[pathlib.Path],
    val_paths: list[pathlib.Path],
    lambda_grad: float,
    lambda_div: float,
    epochs: int = 25,
    seed: int = 42,
) -> tuple[HydroNetV6, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_tr = CachedV6Dataset(train_paths, augment=True, seed=seed)
    ds_va = CachedV6Dataset(val_paths, augment=False, seed=seed)
    dl_tr = DataLoader(ds_tr, batch_size=8, shuffle=True, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=8, shuffle=False)

    model = HydroNetV6(base_ch=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_epe = 1e9
    best_state = None
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for xb, yb, lb, wb in dl_tr:
            xb, yb, lb, wb = xb.to(device), yb.to(device), lb.to(device), wb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss, _ = hydronet_v6_loss(pred, yb, lb, wb, lambda_grad=lambda_grad, lambda_div=lambda_div, lambda_conf=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        val_epes = []
        with torch.no_grad():
            for xb, yb, lb, wb in dl_va:
                xb, yb, lb, wb = xb.to(device), yb.to(device), lb.to(device), wb.to(device)
                pred = model(xb)
                _, parts = hydronet_v6_loss(pred, yb, lb, wb, lambda_grad=0.0, lambda_div=0.0, lambda_conf=0.0)
                val_epes.append(parts["epe_px"])
        mean_ve = float(np.mean(val_epes))
        if mean_ve < best_val_epe:
            best_val_epe = mean_ve
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, round(best_val_epe, 4), round(time.perf_counter() - t0, 2)


def eval_torch_model(model: HydroNetV6, frames: list[np.ndarray], max_pairs: int = 12) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    grays = [suppress_glare(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames]
    n_pairs = min(len(grays) - 1, max_pairs)
    u_acc, v_acc = None, None
    with torch.no_grad():
        for i in range(n_pairs):
            g0, g1 = grays[i], grays[i + 1]
            u_b, v_b = estimate_flow(g0, g1, method="dis_medium")
            h, w = g0.shape
            ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
            feats = compute_v6_features(u_b, v_b, g0, g1)
            if ph > 0 or pw > 0:
                feats = np.pad(feats, ((0, 0), (0, ph), (0, pw)), mode="edge")
            inp = torch.from_numpy(feats[None]).float().to(device)
            out = model(inp)[0].cpu().numpy()
            up, vp = out[0, :h, :w], out[1, :h, :w]
            if u_acc is None:
                u_acc, v_acc = up.copy(), vp.copy()
            else:
                u_acc += up
                v_acc += vp
    return u_acc / max(n_pairs, 1), v_acc / max(n_pairs, 1)


def main() -> None:
    cache_dir = ROOT / "data" / "cache_v6_npz"
    all_npz = sorted(cache_dir.glob("*.npz"))
    train_paths = [p for p in all_npz if "val" not in p.name]
    val_paths = [p for p in all_npz if "val" in p.name]
    if not val_paths:
        split = int(0.9 * len(all_npz))
        train_paths, val_paths = all_npz[:split], all_npz[split:]

    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_vel = bodart_root / "00_reference_velocities" / "ref_time-averaged_vel.dat"

    # Pre-build rotated 90 deg glare test
    bench = generate_synthetic_river_boulder(width=480, height=320, num_frames=16, add_glare=True, seed=99)
    rot_frs = [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in bench["frames"]]
    gt_u_rot = -cv2.rotate(bench["gt_v_ms"], cv2.ROTATE_90_CLOCKWISE)
    gt_v_rot = cv2.rotate(bench["gt_u_ms"], cv2.ROTATE_90_CLOCKWISE)
    valid_rot = ~(cv2.rotate(bench["obstacle_mask"].astype(np.uint8), cv2.ROTATE_90_CLOCKWISE) > 0)

    variants = [
        ("UNet_EPE_Only", 0.0, 0.0),
        ("UNet_PINN_Grad_Cont", 0.25, 0.02),
    ]
    results = []
    for name, lg, ld in variants:
        model, best_ve, sec = train_variant(train_paths, val_paths, lambda_grad=lg, lambda_div=ld, epochs=25, seed=42)
        b07 = evaluate_on_bodart_scenario(
            bodart_root / "07_oblique00" / "oblique00.mp4",
            bodart_root / "07_oblique00" / "GRP_oblique00.dat",
            ref_vel,
            lambda frs, fps, m=model: eval_torch_model(m, frs, max_pairs=12),
        )
        b08 = evaluate_on_bodart_scenario(
            bodart_root / "08_oblique01" / "oblique01.mp4",
            bodart_root / "08_oblique01" / "GRP_oblique01.dat",
            ref_vel,
            lambda frs, fps, m=model: eval_torch_model(m, frs, max_pairs=12),
        )
        ur, vr = eval_torch_model(model, rot_frs, max_pairs=12)
        ur_ms = ur * bench["fps"] * bench["meters_per_pixel"]
        vr_ms = vr * bench["fps"] * bench["meters_per_pixel"]
        rot_mae = float(np.mean(np.hypot(ur_ms[valid_rot] - gt_u_rot[valid_rot], vr_ms[valid_rot] - gt_v_rot[valid_rot])))
        results.append(
            {
                "variant": name,
                "lambda_grad": lg,
                "lambda_div": ld,
                "train_time_s": sec,
                "best_val_epe_px": best_ve,
                "bodart07_epe_ms": b07["epe_mae_ms"],
                "bodart07_mape_pct": b07["mape_pct"],
                "bodart08_epe_ms": b08["epe_mae_ms"],
                "bodart08_mape_pct": b08["mape_pct"],
                "rot90_glare_mae_ms": round(rot_mae, 4),
            }
        )

    out = {
        "protocol": "Controlled A/B (seed=42, 25 epochs, identical cache_v6_npz split, HydroNetV6 126,915 params)",
        "n_train": len(train_paths),
        "n_val": len(val_paths),
        "results": results,
    }
    (ROOT / "results" / "pinn_ablation_controlled.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
