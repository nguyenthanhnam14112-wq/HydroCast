"""Controlled 3-Seed Factorial Ablation on clean cache_v7_npz (BN+ReLU6 vs GN+SiLU & Loss Terms).

Compares 5 arms across seeds [42, 137, 2026] under identical data splits, GPU D4 augmentation,
batch_size=16, 20-epoch cosine schedule, and exact-K Bodart 07/08 + Rotated 90° Glare evaluation:
  A_EPE_Static        : BN+ReLU6, EPE + Static(0.50) + Conf(0.15)
  B_+SupGrad          : A + SupGrad(0.20)
  C_+Div2D            : B + Div2D(0.02)
  D_Full_v7_BN_ReLU6  : B + EdgeSmooth(0.05) + Census3x3(0.15)  [Production v7]
  E_Full_v7_GN_SiLU   : D with GroupNorm + SiLU backbone control
"""

from __future__ import annotations

import gc
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.bodart_gt import evaluate_on_bodart_scenario
from hydrocast.hydronet_v7 import (
    HydroNetV7,
    apply_d4_transform_4ch,
    calibrate_bn_d4,
    compute_v7_input,
    hydronet_v7_loss,
)
from hydrocast.optical_flow import estimate_flow
from hydrocast.preprocess import suppress_glare
from hydrocast.synthetic_bench import generate_synthetic_river_boulder

ARMS = [
    ("A_EPE_Static", "bn", dict(lambda_static=0.50, lambda_grad=0.0, lambda_edge_smooth=0.0, lambda_census=0.0, lambda_conf=0.15, lambda_div=0.0)),
    ("B_+SupGrad", "bn", dict(lambda_static=0.50, lambda_grad=0.20, lambda_edge_smooth=0.0, lambda_census=0.0, lambda_conf=0.15, lambda_div=0.0)),
    ("C_+Div2D", "bn", dict(lambda_static=0.50, lambda_grad=0.20, lambda_edge_smooth=0.0, lambda_census=0.0, lambda_conf=0.15, lambda_div=0.02)),
    ("D_Full_v7_BN_ReLU6", "bn", dict(lambda_static=0.50, lambda_grad=0.20, lambda_edge_smooth=0.05, lambda_census=0.15, lambda_conf=0.15, lambda_div=0.0)),
    ("E_Full_v7_GN_SiLU", "gn", dict(lambda_static=0.50, lambda_grad=0.20, lambda_edge_smooth=0.05, lambda_census=0.15, lambda_conf=0.15, lambda_div=0.0)),
]

SEEDS = [42, 137, 2026]


def load_compact_tensor_dataset(paths: list[pathlib.Path], crop_size: int = 256) -> TensorDataset:
    """Load and center/water-crop all .npz files once into compact float16/bool tensors (~240 MB total)."""
    xs, ys, ws, ss = [], [], [], []
    cs = crop_size
    for p in paths:
        with np.load(p) as sm:
            x = sm["x"]
            y = sm["y"]
            wat = sm["valid_water"]
            stat = sm["static_mask"]
        _, h, w = x.shape
        if h < cs or w < cs:
            ph, pw = max(0, cs - h), max(0, cs - w)
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
            y = np.pad(y, ((0, 0), (0, ph), (0, pw)), mode="edge")
            wat = np.pad(wat, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            stat = np.pad(stat, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            _, h, w = x.shape
        y0 = (h - cs) // 2
        x0 = (w - cs) // 2
        xs.append(x[:, y0 : y0 + cs, x0 : x0 + cs].astype(np.float16))
        ys.append(y[:, y0 : y0 + cs, x0 : x0 + cs].astype(np.float16))
        ws.append(wat[y0 : y0 + cs, x0 : x0 + cs].astype(bool))
        ss.append(stat[y0 : y0 + cs, x0 : x0 + cs].astype(bool))
    return TensorDataset(
        torch.from_numpy(np.stack(xs, axis=0)),
        torch.from_numpy(np.stack(ys, axis=0)),
        torch.from_numpy(np.stack(ws, axis=0)),
        torch.from_numpy(np.stack(ss, axis=0)),
    )


def apply_d4_batch_gpu(
    xb: torch.Tensor,
    yb: torch.Tensor,
    wb: torch.Tensor,
    sb: torch.Tensor,
    k_rot: int,
    flip_h: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact D4 dihedral transform on GPU for batch (xb[B,4,H,W], yb[B,2,H,W], wb[B,H,W], sb[B,H,W])."""
    xo = apply_d4_transform_4ch(xb, k_rot=k_rot, flip_h=flip_h)
    yo = yb
    wo = wb
    so = sb
    if flip_h:
        yo = torch.flip(yo, dims=[3])
        yo = torch.cat([-yo[:, 0:1], yo[:, 1:2]], dim=1)
        wo = torch.flip(wo, dims=[2])
        so = torch.flip(so, dims=[2])
    k = int(k_rot) % 4
    if k != 0:
        yo = torch.rot90(yo, k=k, dims=[2, 3])
        wo = torch.rot90(wo, k=k, dims=[1, 2])
        so = torch.rot90(so, k=k, dims=[1, 2])
        u, v = yo[:, 0:1], yo[:, 1:2]
        if k == 1:
            yo = torch.cat([v, -u], dim=1)
        elif k == 2:
            yo = torch.cat([-u, -v], dim=1)
        else:
            yo = torch.cat([-v, u], dim=1)
    return xo, yo, wo, so


def train_arm_seed(
    ds_tr: TensorDataset,
    ds_va: TensorDataset,
    norm: str,
    loss_kw: dict[str, float],
    seed: int,
    epochs: int = 20,
    batch_size: int = 16,
) -> tuple[HydroNetV7, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_x, tr_y, tr_w, tr_s = ds_tr.tensors
    va_x, va_y, va_w, _ = ds_va.tensors
    n_tr = len(tr_x)
    n_va = len(va_x)
    gen = torch.Generator().manual_seed(seed)

    model = HydroNetV7(base_ch=32, norm=norm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_epe = 1e9
    best_state = None
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = tr_x[idx].to(device, dtype=torch.float32)
            yb = tr_y[idx].to(device, dtype=torch.float32)
            wb = tr_w[idx].to(device)
            sb = tr_s[idx].to(device)
            k_rot = int(rng.integers(0, 4))
            flip_h = bool(rng.random() < 0.5)
            xb, yb, wb, sb = apply_d4_batch_gpu(xb, yb, wb, sb, k_rot, flip_h)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(xb)
                loss, _ = hydronet_v7_loss(pred, yb, wb, static_mask=sb, g0=xb[:, 2:3], g1=xb[:, 3:4], **loss_kw)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        va_epes = []
        with torch.no_grad():
            for start in range(0, n_va, batch_size):
                xb = va_x[start : start + batch_size].to(device, dtype=torch.float32)
                yb = va_y[start : start + batch_size].to(device, dtype=torch.float32)
                wb = va_w[start : start + batch_size].to(device)
                pred = model(xb)
                _, parts = hydronet_v7_loss(
                    pred, yb, wb, lambda_static=0.0, lambda_grad=0.0, lambda_edge_smooth=0.0, lambda_census=0.0, lambda_conf=0.0, lambda_div=0.0
                )
                va_epes.append(parts["epe_px"])
        mean_ve = float(np.mean(va_epes))
        if mean_ve < best_val_epe:
            best_val_epe = mean_ve
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    if norm == "bn":
        class _F32Loader:
            def __iter__(self):
                for start in range(0, min(n_tr, batch_size * 16), batch_size):
                    yield tr_x[start : start + batch_size].float()

        calibrate_bn_d4(model, _F32Loader(), device, max_batches=16)
    model.eval()
    return model, round(best_val_epe, 4), round(time.perf_counter() - t0, 2)


def eval_torch_v7(model: HydroNetV7, frames: list[np.ndarray], max_pairs: int = 12) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    grays = [suppress_glare(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), mode="ssims") for f in frames]
    n_pairs = min(len(grays) - 1, max_pairs)
    u_acc, v_acc = None, None
    with torch.no_grad():
        for i in range(n_pairs):
            g0, g1 = grays[i], grays[i + 1]
            u_b, v_b = estimate_flow(g0, g1, method="dis_medium")
            h, w = g0.shape
            ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
            x4 = compute_v7_input(u_b, v_b, g0, g1)
            if ph > 0 or pw > 0:
                x4 = np.pad(x4, ((0, 0), (0, ph), (0, pw)), mode="edge")
            inp = torch.from_numpy(x4[None]).float().to(device)
            out = model(inp)[0].cpu().numpy()
            up, vp = out[0, :h, :w], out[1, :h, :w]
            if u_acc is None:
                u_acc, v_acc = up.copy(), vp.copy()
            else:
                u_acc += up
                v_acc += vp
    return u_acc / max(n_pairs, 1), v_acc / max(n_pairs, 1)


def main() -> None:
    cache_dir = ROOT / "data" / "cache_v7_npz"
    idx_file = cache_dir / "index.json"
    if not idx_file.exists():
        raise FileNotFoundError(f"Missing {idx_file}. Run 21_train_hydronet_v7_gpu.py first.")
    info = json.loads(idx_file.read_text(encoding="utf-8"))
    tr_paths = [cache_dir / f for f in info["tr_files"]]
    va_paths = [cache_dir / f for f in info["va_files"]]

    print(f"[DATA ] Preloading compact 256x256 float16 tensors ({len(tr_paths)} train / {len(va_paths)} val)...", flush=True)
    ds_tr_shared = load_compact_tensor_dataset(tr_paths, crop_size=256)
    ds_va_shared = load_compact_tensor_dataset(va_paths, crop_size=256)

    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_vel = bodart_root / "00_reference_velocities" / "ref_time-averaged_vel.dat"

    bench = generate_synthetic_river_boulder(width=480, height=320, num_frames=16, add_glare=True, seed=99)
    rot_frs = [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in bench["frames"]]
    gt_u_rot = -cv2.rotate(bench["gt_v_ms"], cv2.ROTATE_90_CLOCKWISE)
    gt_v_rot = cv2.rotate(bench["gt_u_ms"], cv2.ROTATE_90_CLOCKWISE)
    valid_rot = ~(cv2.rotate(bench["obstacle_mask"].astype(np.uint8), cv2.ROTATE_90_CLOCKWISE) > 0)

    partial_path = ROOT / "results" / "pinn_ablation_partial.json"
    completed: dict[str, dict] = (
        json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.exists() else {}
    )

    arm_summaries = []
    for arm_name, norm, loss_kw in ARMS:
        seed_runs = []
        for seed in SEEDS:
            run_key = f"{arm_name}__{seed}"
            if run_key in completed:
                rec = completed[run_key]
                seed_runs.append(rec)
                print(f"[RESUME {arm_name} | seed={seed}] val={rec['val_epe_px']:.4f} bodart_epe={rec['bodart_mean_epe_ms']:.4f}", flush=True)
                continue

            model, val_epe, sec = train_arm_seed(
                ds_tr_shared, ds_va_shared, norm=norm, loss_kw=loss_kw, seed=seed, epochs=20, batch_size=16
            )
            b07 = evaluate_on_bodart_scenario(
                bodart_root / "07_oblique00" / "oblique00.mp4",
                bodart_root / "07_oblique00" / "GRP_oblique00.dat",
                ref_vel,
                lambda frs, fps, m=model: eval_torch_v7(m, frs, max_pairs=12),
            )
            b08 = evaluate_on_bodart_scenario(
                bodart_root / "08_oblique01" / "oblique01.mp4",
                bodart_root / "08_oblique01" / "GRP_oblique01.dat",
                ref_vel,
                lambda frs, fps, m=model: eval_torch_v7(m, frs, max_pairs=12),
            )
            ur, vr = eval_torch_v7(model, rot_frs, max_pairs=12)
            ur_ms = ur * bench["fps"] * bench["meters_per_pixel"]
            vr_ms = vr * bench["fps"] * bench["meters_per_pixel"]
            rot_mae = float(np.mean(np.hypot(ur_ms[valid_rot] - gt_u_rot[valid_rot], vr_ms[valid_rot] - gt_v_rot[valid_rot])))

            rec = {
                "seed": seed,
                "train_time_s": sec,
                "val_epe_px": val_epe,
                "bodart07_epe_ms": b07["epe_mae_ms"],
                "bodart08_epe_ms": b08["epe_mae_ms"],
                "bodart_mean_epe_ms": round(0.5 * (b07["epe_mae_ms"] + b08["epe_mae_ms"]), 4),
                "bodart_mean_mape_pct": round(0.5 * (b07["mape_pct"] + b08["mape_pct"]), 2),
                "bodart_bank_mae_px": round(0.5 * (b07["bank_mae_px"] + b08["bank_mae_px"]), 4),
                "rot90_glare_mae_ms": round(rot_mae, 4),
            }
            seed_runs.append(rec)
            completed[run_key] = rec
            partial_path.write_text(json.dumps(completed, indent=2), encoding="utf-8")
            print(
                f"[{arm_name} | seed={seed}] val={val_epe:.4f} bodart_epe={rec['bodart_mean_epe_ms']:.4f} "
                f"mape={rec['bodart_mean_mape_pct']:.2f}% bank={rec['bodart_bank_mae_px']:.4f} rot90={rot_mae:.4f} ({sec}s)",
                flush=True,
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        def _ms(k: str) -> dict[str, float]:
            vals = [float(r[k]) for r in seed_runs]
            return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}

        arm_summaries.append(
            {
                "arm": arm_name,
                "norm": norm,
                "loss_weights": loss_kw,
                "val_epe_px": _ms("val_epe_px"),
                "bodart_mean_epe_ms": _ms("bodart_mean_epe_ms"),
                "bodart_mean_mape_pct": _ms("bodart_mean_mape_pct"),
                "bodart_bank_mae_px": _ms("bodart_bank_mae_px"),
                "rot90_glare_mae_ms": _ms("rot90_glare_mae_ms"),
                "seeds": seed_runs,
            }
        )

    out = {
        "protocol": "3-seed controlled factorial ablation on cache_v7_npz (seeds=[42, 137, 2026], 20 epochs, batch_size=16, GPU D4 aug, Exact-K Bodart 07/08)",
        "n_train": len(tr_paths),
        "n_val": len(va_paths),
        "arms": arm_summaries,
    }
    (ROOT / "results" / "pinn_ablation_controlled.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
