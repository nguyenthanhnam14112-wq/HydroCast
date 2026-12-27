"""Controlled 3-Seed Validation-Only Factorial Ablation on clean cache_v7_npz (6 Arms).

Strict Anti-Leakage Protocol:
  - In-RAM full-frame float16 tensors with per-sample random water-biased 256x256 crop
    and per-sample D4 dihedral augmentation (exact parity with 21_train_hydronet_v7_gpu.py).
  - Evaluates ALL 6 arms strictly on VALIDATION cameras (03_side00 + 04_side01) + val_epe_px
    + synthetic D4 rotation check; NEVER touches locked test (07_oblique00, 08_oblique01).
  - Includes F_A_EPE_Static_GN_SiLU so BN+ReLU6 vs GN+SiLU is compared fairly under A_EPE_Static.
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
    ("F_A_EPE_Static_GN_SiLU", "gn", dict(lambda_static=0.50, lambda_grad=0.0, lambda_edge_smooth=0.0, lambda_census=0.0, lambda_conf=0.15, lambda_div=0.0)),
]

SEEDS = [42, 137, 2026]


def load_full_ram_samples(paths: list[pathlib.Path]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Preload full-resolution float16/bool samples in RAM for fast random cropping + per-sample D4."""
    samples = []
    for p in paths:
        with np.load(p) as sm:
            samples.append((
                sm["x"].astype(np.float16),
                sm["y"].astype(np.float16),
                sm["valid_water"].astype(bool),
                sm["static_mask"].astype(bool),
            ))
    return samples


def _sample_random_batch(
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    indices: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
    crop_size: int = 256,
    augment: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cs = crop_size
    b = len(indices)
    x_np = np.empty((b, 4, cs, cs), dtype=np.float32)
    y_np = np.empty((b, 2, cs, cs), dtype=np.float32)
    w_np = np.empty((b, cs, cs), dtype=bool)
    s_np = np.empty((b, cs, cs), dtype=bool)

    for bi, idx in enumerate(indices):
        x, y, wat, stat = samples[int(idx)]
        _, h, w = x.shape
        if h < cs or w < cs:
            ph, pw = max(0, cs - h), max(0, cs - w)
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
            y = np.pad(y, ((0, 0), (0, ph), (0, pw)), mode="edge")
            wat = np.pad(wat, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            stat = np.pad(stat, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            _, h, w = x.shape

        if augment:
            y0 = int(rng.integers(0, h - cs + 1))
            x0 = int(rng.integers(0, w - cs + 1))
            for _ in range(3):
                if int(wat[y0 : y0 + cs, x0 : x0 + cs].sum()) >= 500:
                    break
                y0 = int(rng.integers(0, h - cs + 1))
                x0 = int(rng.integers(0, w - cs + 1))
        else:
            y0 = (h - cs) // 2
            x0 = (w - cs) // 2

        xc = x[:, y0 : y0 + cs, x0 : x0 + cs].astype(np.float32)
        yc = y[:, y0 : y0 + cs, x0 : x0 + cs].astype(np.float32)
        wc = wat[y0 : y0 + cs, x0 : x0 + cs]
        sc = stat[y0 : y0 + cs, x0 : x0 + cs]

        if augment:
            if rng.random() < 0.5:
                xc = xc[:, :, ::-1]
                yc = yc[:, :, ::-1]
                wc = wc[:, ::-1]
                sc = sc[:, ::-1]
                xc[0] = -xc[0]
                yc[0] = -yc[0]
            k_rot = int(rng.integers(0, 4))
            if k_rot != 0:
                xc = np.rot90(xc, k_rot, axes=(1, 2))
                yc = np.rot90(yc, k_rot, axes=(1, 2))
                wc = np.rot90(wc, k_rot)
                sc = np.rot90(sc, k_rot)
                uf, vf = xc[0].copy(), xc[1].copy()
                ug, vg = yc[0].copy(), yc[1].copy()
                if k_rot == 1:
                    xc[0], xc[1] = vf, -uf
                    yc[0], yc[1] = vg, -ug
                elif k_rot == 2:
                    xc[0], xc[1] = -uf, -vf
                    yc[0], yc[1] = -ug, -vg
                else:
                    xc[0], xc[1] = -vf, uf
                    yc[0], yc[1] = -vg, ug

        x_np[bi] = xc
        y_np[bi] = yc
        w_np[bi] = wc
        s_np[bi] = sc

    return (
        torch.from_numpy(x_np).to(device, non_blocking=True),
        torch.from_numpy(y_np).to(device, non_blocking=True),
        torch.from_numpy(w_np).to(device, non_blocking=True),
        torch.from_numpy(s_np).to(device, non_blocking=True),
    )


def train_arm_seed(
    tr_samples: list,
    va_samples: list,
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
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n_tr = len(tr_samples)
    n_va = len(va_samples)

    model = HydroNetV7(base_ch=32, norm=norm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_epe = 1e9
    best_state = None
    t0 = time.perf_counter()

    # Keep fixed center-cropped val batches on CPU and stream batch_size=16 to GPU
    cpu_dev = torch.device("cpu")
    va_batches = [
        _sample_random_batch(va_samples, np.arange(s, min(s + batch_size, n_va)), rng, cpu_dev, augment=False)
        for s in range(0, n_va, batch_size)
    ]

    for ep_i in range(epochs):
        t_ep = time.perf_counter()
        model.train()
        perm = rng.permutation(n_tr)
        # drop_last=True keeps exact [16, 4, 256, 256] shape every step (avoids cuDNN backward recompile)
        for start in range(0, n_tr - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb, wb, sb = _sample_random_batch(tr_samples, idx, rng, device, augment=True)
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
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for xb_c, yb_c, wb_c, _ in va_batches:
                xb = xb_c.to(device, non_blocking=True)
                yb = yb_c.to(device, non_blocking=True)
                wb = wb_c.to(device, non_blocking=True)
                pred = model(xb)
                _, parts = hydronet_v7_loss(
                    pred, yb, wb, lambda_static=0.0, lambda_grad=0.0, lambda_edge_smooth=0.0, lambda_census=0.0, lambda_conf=0.0, lambda_div=0.0
                )
                va_epes.append(parts["epe_px"])
        mean_ve = float(np.mean(va_epes))
        if ep_i in (0, 9, epochs - 1):
            print(f"    ep {ep_i + 1}/{epochs} val_px={mean_ve:.4f} ({time.perf_counter() - t_ep:.1f}s)", flush=True)
        if mean_ve < best_val_epe:
            best_val_epe = mean_ve
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    if norm == "bn":
        class _BNLoader:
            def __iter__(self):
                for s in range(0, min(n_tr, batch_size * 16), batch_size):
                    xb, _, _, _ = _sample_random_batch(
                        tr_samples, np.arange(s, min(s + batch_size, n_tr)), rng, device, augment=True
                    )
                    yield xb

        calibrate_bn_d4(model, _BNLoader(), device, max_batches=16)
    model.eval()
    return model, round(best_val_epe, 4), round(time.perf_counter() - t0, 2)


def precompute_eval_inputs(frames: list[np.ndarray], max_pairs: int = 12) -> tuple[torch.Tensor, int, int]:
    """Precompute padded [N_pairs, 4, H_pad, W_pad] input tensor once for fast GPU ablation eval."""
    grays = [suppress_glare(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), mode="ssims") for f in frames]
    n_pairs = min(len(grays) - 1, max_pairs)
    h, w = grays[0].shape
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    xs = []
    for i in range(n_pairs):
        g0, g1 = grays[i], grays[i + 1]
        u_b, v_b = estimate_flow(g0, g1, method="dis_medium")
        x4 = compute_v7_input(u_b, v_b, g0, g1)
        if ph > 0 or pw > 0:
            x4 = np.pad(x4, ((0, 0), (0, ph), (0, pw)), mode="edge")
        xs.append(x4)
    return torch.from_numpy(np.stack(xs, axis=0)).float(), h, w


def eval_torch_v7_cached(model: HydroNetV7, cached: tuple[torch.Tensor, int, int]) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    inp, h, w = cached
    use_amp = device.type == "cuda"
    outs = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        for s in range(0, len(inp), 4):
            outs.append(model(inp[s : s + 4].to(device, non_blocking=True)).float().cpu().numpy())
    out = np.concatenate(outs, axis=0)
    u_m = np.mean(out[:, 0, :h, :w], axis=0)
    v_m = np.mean(out[:, 1, :h, :w], axis=0)
    return u_m, v_m


def main() -> None:
    cache_dir = ROOT / "data" / "cache_v7_npz"
    idx_file = cache_dir / "index.json"
    if not idx_file.exists():
        raise FileNotFoundError(f"Missing {idx_file}. Run 21_train_hydronet_v7_gpu.py first.")
    info = json.loads(idx_file.read_text(encoding="utf-8"))
    tr_paths = [cache_dir / f for f in info["tr_files"]]
    va_paths = [cache_dir / f for f in info["va_files"]]

    print(f"[DATA ] Preloading full-frame float16 tensors in RAM ({len(tr_paths)} train / {len(va_paths)} val)...", flush=True)
    tr_samples = load_full_ram_samples(tr_paths)
    va_samples = load_full_ram_samples(va_paths)

    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_vel = bodart_root / "00_reference_velocities" / "ref_time-averaged_vel.dat"

    bench = generate_synthetic_river_boulder(width=480, height=320, num_frames=16, add_glare=True, seed=99)
    rot_frs = [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in bench["frames"]]
    gt_u_rot = -cv2.rotate(bench["gt_v_ms"], cv2.ROTATE_90_CLOCKWISE)
    gt_v_rot = cv2.rotate(bench["gt_u_ms"], cv2.ROTATE_90_CLOCKWISE)
    valid_rot = ~(cv2.rotate(bench["obstacle_mask"].astype(np.uint8), cv2.ROTATE_90_CLOCKWISE) > 0)

    # Precompute validation flow inputs once so 18-run GPU ablation does not repeat DIS-Medium
    def _read_480(vp: pathlib.Path, n_max: int = 24) -> list[np.ndarray]:
        cap = cv2.VideoCapture(str(vp))
        frs = []
        while len(frs) < n_max:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            if w != 480:
                fr = cv2.resize(fr, (480, int(round(h * 480.0 / float(w)))))
            frs.append(fr)
        cap.release()
        return frs

    c03 = precompute_eval_inputs(_read_480(bodart_root / "03_side00" / "side00.mp4"), max_pairs=12)
    c04 = precompute_eval_inputs(_read_480(bodart_root / "04_side01" / "side01.mp4"), max_pairs=12)
    c_rot = precompute_eval_inputs(rot_frs, max_pairs=12)

    partial_path = ROOT / "results" / "pinn_ablation_v73_partial.json"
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
                print(
                    f"[RESUME {arm_name} | seed={seed}] val_px={rec['val_epe_px']:.4f} val03_04_epe={rec['val_bodart03_04_epe_ms']:.4f}",
                    flush=True,
                )
                continue

            model, val_epe, sec = train_arm_seed(
                tr_samples, va_samples, norm=norm, loss_kw=loss_kw, seed=seed, epochs=20, batch_size=16
            )
            # Strictly VALIDATION cameras 03_side00 + 04_side01 (NEVER locked test 07/08!)
            b03 = evaluate_on_bodart_scenario(
                bodart_root / "03_side00" / "side00.mp4",
                bodart_root / "03_side00" / "GRP_side00.dat",
                ref_vel,
                lambda frs, fps, m=model: eval_torch_v7_cached(m, c03),
            )
            b04 = evaluate_on_bodart_scenario(
                bodart_root / "04_side01" / "side01.mp4",
                bodart_root / "04_side01" / "GRP_side01.dat",
                ref_vel,
                lambda frs, fps, m=model: eval_torch_v7_cached(m, c04),
            )
            ur, vr = eval_torch_v7_cached(model, c_rot)
            ur_ms = ur * bench["fps"] * bench["meters_per_pixel"]
            vr_ms = vr * bench["fps"] * bench["meters_per_pixel"]
            rot_epe = float(np.mean(np.hypot(ur_ms[valid_rot] - gt_u_rot[valid_rot], vr_ms[valid_rot] - gt_v_rot[valid_rot])))

            rec = {
                "seed": seed,
                "train_time_s": sec,
                "val_epe_px": val_epe,
                "val_bodart03_epe_ms": b03["epe_mae_ms"],
                "val_bodart04_epe_ms": b04["epe_mae_ms"],
                "val_bodart03_04_epe_ms": round(0.5 * (b03["epe_mae_ms"] + b04["epe_mae_ms"]), 4),
                "val_bodart03_04_mape_pct": round(0.5 * (b03["mape_pct"] + b04["mape_pct"]), 2),
                "val_bodart03_04_bank_mae_px": round(0.5 * (b03["bank_mae_px"] + b04["bank_mae_px"]), 4),
                "rot90_glare_epe_ms": round(rot_epe, 4),
            }
            seed_runs.append(rec)
            completed[run_key] = rec
            partial_path.write_text(json.dumps(completed, indent=2), encoding="utf-8")
            print(
                f"[{arm_name} | seed={seed}] val_px={val_epe:.4f} val03_04_epe={rec['val_bodart03_04_epe_ms']:.4f} "
                f"mape={rec['val_bodart03_04_mape_pct']:.2f}% bank={rec['val_bodart03_04_bank_mae_px']:.4f} rot90={rot_epe:.4f} ({sec}s)",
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
                "val_bodart03_04_epe_ms": _ms("val_bodart03_04_epe_ms"),
                "val_bodart03_04_mape_pct": _ms("val_bodart03_04_mape_pct"),
                "val_bodart03_04_bank_mae_px": _ms("val_bodart03_04_bank_mae_px"),
                "rot90_glare_epe_ms": _ms("rot90_glare_epe_ms"),
                "seeds": seed_runs,
            }
        )

    out = {
        "protocol": "Validation-only 6-arm 3-seed controlled factorial ablation (seeds=[42, 137, 2026], 20 epochs, batch_size=16, random water-biased 256x256 crop + per-sample GPU D4 aug, evaluated strictly on Validation Bodart 03_side00 + 04_side01; ZERO locked test 07/08 leakage)",
        "n_train": len(tr_paths),
        "n_val": len(va_paths),
        "arms": arm_summaries,
    }
    (ROOT / "results" / "pinn_ablation_controlled.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if partial_path.exists():
        partial_path.unlink()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
