"""Experiment 21: Build clean cache_v7_npz & Train HydroNet v7 on RTX 4060 GPU + ONNX Export/Parity.

Strict Camera-Disjoint Split:
  - Bodart Exact-K Train: 01_bridge00, 02_bridge01, 05_drone00, 06_drone01
  - Bodart Exact-K Val:   03_side00, 04_side01 (unseen oblique side-bank cameras)
  - Bodart Locked Test:   07_oblique00, 08_oblique01 (NEVER loaded here)
  - Synthetic Randomized: 200 Train / 30 Val / 20 Locked Test (divergence-free, isotropic blobs, banks)
  - Real Rivers:          geul_hommerich_ortho.mp4, ngwerere_20191103.mp4
                          (explicitly excludes bodart_article_cases, geul_control.mp4, and Bandini)
"""

from __future__ import annotations

import csv
import json
import pathlib
import shutil
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.adverse_aug import augment_adverse_pair
from hydrocast.bodart_gt import rasterize_bodart_gt_flow
from hydrocast.dl_models import DEFAULT_NEUFLOW_PATH, NeuFlowV2Estimator
from hydrocast.hydronet_v7 import HydroNetV7, calibrate_bn_d4, compute_v7_input, hydronet_v7_loss
from hydrocast.multidomain_data import _fb_consistent_neuflow_target
from hydrocast.optical_flow import estimate_flow
from hydrocast.preprocess import detect_static_obstacles, suppress_glare
from hydrocast.synthetic_bench import generate_synthetic_river_boulder

from verify_onnx_parity import export_hydronet_v7_onnx, verify_onnx_model

BODART_TRAIN_SCENES = ["01_bridge00", "02_bridge01", "05_drone00", "06_drone01"]
BODART_VAL_SCENES = ["03_side00", "04_side01"]
BODART_LOCKED_TEST_SCENES = ["07_oblique00", "08_oblique01"]


def _resize_to_width(frame: np.ndarray, target_w: int = 480) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == target_w:
        return frame
    new_h = int(round(h * target_w / float(w)))
    return cv2.resize(frame, (target_w, new_h), interpolation=cv2.INTER_LINEAR)


def d4_transform_v7_numpy(
    x: np.ndarray,
    y: np.ndarray,
    water: np.ndarray,
    static: np.ndarray,
    k_rot: int,
    hflip: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact D4 dihedral transform for 4-ch x=[u, v, g0, g1], 2-ch y=[u_gt, v_gt], water, static."""
    xo = x.copy()
    yo = y.copy()
    wo = water.copy()
    so = static.copy()

    if hflip:
        xo = xo[:, :, ::-1].copy()
        yo = yo[:, :, ::-1].copy()
        wo = wo[:, ::-1].copy()
        so = so[:, ::-1].copy()
        xo[0] = -xo[0]
        yo[0] = -yo[0]

    k = int(k_rot) % 4
    if k != 0:
        xr = np.rot90(xo, k, axes=(1, 2)).copy()
        yr = np.rot90(yo, k, axes=(1, 2)).copy()
        wo = np.rot90(wo, k).copy()
        so = np.rot90(so, k).copy()
        uf, vf = xr[0].copy(), xr[1].copy()
        ug, vg = yr[0].copy(), yr[1].copy()
        if k == 1:
            xr[0], xr[1] = vf, -uf
            yr[0], yr[1] = vg, -ug
        elif k == 2:
            xr[0], xr[1] = -uf, -vf
            yr[0], yr[1] = -ug, -vg
        else:
            xr[0], xr[1] = -vf, uf
            yr[0], yr[1] = -vg, ug
        xo, yo = xr, yr

    return xo, yo, wo, so


class HydroNetV7Dataset(Dataset):
    """Lazily loads disk-cached float16/bool .npz samples (low RAM footprint) with 256x256 crops + D4."""

    def __init__(
        self,
        sample_paths: list[pathlib.Path],
        crop_size: int = 256,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.sample_paths = sample_paths
        self.crop_size = crop_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.sample_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with np.load(self.sample_paths[idx]) as sm:
            x = sm["x"].astype(np.float32)
            y = sm["y"].astype(np.float32)
            wat = sm["valid_water"].astype(bool)
            stat = sm["static_mask"].astype(bool)

        _, h, w = x.shape
        cs = self.crop_size
        if h < cs or w < cs:
            ph, pw = max(0, cs - h), max(0, cs - w)
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
            y = np.pad(y, ((0, 0), (0, ph), (0, pw)), mode="edge")
            wat = np.pad(wat, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            stat = np.pad(stat, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            _, h, w = x.shape

        if self.augment:
            y0 = int(self.rng.integers(0, h - cs + 1))
            x0 = int(self.rng.integers(0, w - cs + 1))
            for _ in range(3):
                if int(wat[y0 : y0 + cs, x0 : x0 + cs].sum()) >= 500:
                    break
                y0 = int(self.rng.integers(0, h - cs + 1))
                x0 = int(self.rng.integers(0, w - cs + 1))
        else:
            y0 = (h - cs) // 2
            x0 = (w - cs) // 2

        xc = x[:, y0 : y0 + cs, x0 : x0 + cs]
        yc = y[:, y0 : y0 + cs, x0 : x0 + cs]
        wc = wat[y0 : y0 + cs, x0 : x0 + cs]
        sc = stat[y0 : y0 + cs, x0 : x0 + cs]

        if self.augment:
            k_rot = int(self.rng.integers(0, 4))
            hflip = bool(self.rng.random() < 0.5)
            xc, yc, wc, sc = d4_transform_v7_numpy(xc, yc, wc, sc, k_rot, hflip)

        return (
            torch.from_numpy(np.ascontiguousarray(xc, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(yc, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(wc)),
            torch.from_numpy(np.ascontiguousarray(sc)),
        )


def _make_v7_sample(
    f0: np.ndarray,
    f1: np.ndarray,
    u_gt_px: np.ndarray,
    v_gt_px: np.ndarray,
    valid_water: np.ndarray,
    static_mask: np.ndarray,
    use_ssims: bool = True,
) -> dict[str, np.ndarray]:
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY) if f0.ndim == 3 else f0
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY) if f1.ndim == 3 else f1
    if use_ssims:
        g0 = suppress_glare(g0, mode="ssims")
        g1 = suppress_glare(g1, mode="ssims")
    u_init, v_init = estimate_flow(g0, g1, method="dis_medium")
    x_in = compute_v7_input(u_init, v_init, g0, g1)
    y_uv = np.stack([u_gt_px, v_gt_px], axis=0).astype(np.float32)
    return {
        "x": x_in.astype(np.float16),
        "y": y_uv.astype(np.float16),
        "valid_water": valid_water.astype(bool),
        "static_mask": static_mask.astype(bool),
    }


def build_v7_dataset(
    cache_dir: pathlib.Path,
    target_w: int = 480,
) -> tuple[list[pathlib.Path], list[pathlib.Path], dict[str, int]]:
    assert set(BODART_TRAIN_SCENES).isdisjoint(BODART_VAL_SCENES)
    assert set(BODART_TRAIN_SCENES).isdisjoint(BODART_LOCKED_TEST_SCENES)
    assert set(BODART_VAL_SCENES).isdisjoint(BODART_LOCKED_TEST_SCENES)

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_file = cache_dir / "index.json"
    if meta_file.exists():
        info = json.loads(meta_file.read_text(encoding="utf-8"))
        tr_paths = [cache_dir / name for name in info["tr_files"]]
        va_paths = [cache_dir / name for name in info["va_files"]]
        if len(tr_paths) >= 200 and len(va_paths) >= 30 and all(p.exists() for p in tr_paths[:5]):
            print(f"[DATA ] Loaded {len(tr_paths)} train / {len(va_paths)} val from {cache_dir}", flush=True)
            return tr_paths, va_paths, info["counts"]

    tr_paths: list[pathlib.Path] = []
    va_paths: list[pathlib.Path] = []
    te_syn_paths: list[pathlib.Path] = []
    counts = {
        "bodart_gt_train": 0,
        "bodart_gt_val": 0,
        "syn_train": 0,
        "syn_val": 0,
        "syn_locked_test": 0,
        "real_train": 0,
    }

    def _save_sample(sm: dict[str, np.ndarray], split: str) -> pathlib.Path:
        if split == "tr":
            idx = len(tr_paths)
            p = cache_dir / f"tr_{idx:04d}.npz"
            tr_paths.append(p)
        elif split == "va":
            idx = len(va_paths)
            p = cache_dir / f"va_{idx:04d}.npz"
            va_paths.append(p)
        else:
            idx = len(te_syn_paths)
            p = cache_dir / f"te_syn_{idx:04d}.npz"
            te_syn_paths.append(p)
        np.savez(
            p,
            x=sm["x"],
            y=sm["y"],
            valid_water=sm["valid_water"],
            static_mask=sm["static_mask"],
        )
        return p

    # 1. Exact-K Bodart disjoint split
    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_dir = bodart_root / "00_reference_velocities"
    ref_avg = ref_dir / "ref_time-averaged_vel.dat"

    def _load_bodart(scenes: list[str], split: str, stride: int, max_pairs: int, key: str) -> None:
        for sc in scenes:
            sc_dir = bodart_root / sc
            if not sc_dir.exists():
                continue
            vp = next(sc_dir.glob("*.mp4"), None)
            gp = next(sc_dir.glob("GRP_*.dat"), None)
            if vp is None or gp is None:
                continue
            cap = cv2.VideoCapture(str(vp))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            frames = []
            while len(frames) < max_pairs * stride + 2:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(_resize_to_width(fr, target_w=target_w))
            cap.release()
            if len(frames) < 4:
                continue
            res_h, res_w = frames[0].shape[:2]
            for idx in range(0, min(len(frames) - 1, max_pairs * stride), stride):
                dat_p = ref_dir / f"ref_vel{idx:04d}.dat"
                if not dat_p.exists():
                    dat_p = ref_avg
                u_gt, v_gt, valid_w, static_m = rasterize_bodart_gt_flow(
                    res_w,
                    res_h,
                    fps,
                    gp,
                    dat_p,
                    clip_frames=frames[: min(24, len(frames))],
                    return_static_mask=True,
                )
                if int(valid_w.sum()) < 500:
                    continue
                sm = _make_v7_sample(frames[idx], frames[idx + 1], u_gt, v_gt, valid_w, static_m, use_ssims=True)
                _save_sample(sm, split)
                counts[key] += 1

    print("[DATA ] Extracting Exact-K Bodart GT (Train: 01,02,05,06 | Val: 03,04 | Locked Test: 07,08)...", flush=True)
    _load_bodart(BODART_TRAIN_SCENES, "tr", stride=3, max_pairs=55, key="bodart_gt_train")
    _load_bodart(BODART_VAL_SCENES, "va", stride=5, max_pairs=24, key="bodart_gt_val")
    print(f"        Bodart Exact-K: train={counts['bodart_gt_train']}, val={counts['bodart_gt_val']}", flush=True)

    # 2. Clean Divergence-Free Randomized Synthetic (200 Train / 30 Val / 20 Locked Test)
    print("[DATA ] Generating divergence-free randomized synthetic samples (200 tr / 30 va / 20 te)...", flush=True)
    rng_aug = np.random.default_rng(2027)

    def _add_syn(seeds: range, split: str, key: str, allow_adverse: bool) -> None:
        for s in seeds:
            rng = np.random.default_rng(s)
            u_inf = float(rng.uniform(0.40, 2.20))
            mpp = float(rng.uniform(0.009, 0.016))
            add_glare = bool(rng.random() < 0.75)
            bench = generate_synthetic_river_boulder(
                width=480,
                height=320,
                num_frames=4,
                fps=30.0,
                meters_per_pixel=mpp,
                u_inf_ms=u_inf,
                add_glare=add_glare,
                seed=s,
                scenario="randomized",
                include_banks=True,
            )
            f0, f1 = bench["frames"][0], bench["frames"][1]
            if allow_adverse and rng_aug.random() < 0.40:
                f0, f1, _ = augment_adverse_pair(f0, f1, rng_aug)
            scale_px = 1.0 / (float(bench["fps"]) * float(bench["meters_per_pixel"]))
            u_gt = (bench["gt_u_ms"] * scale_px).astype(np.float32)
            v_gt = (bench["gt_v_ms"] * scale_px).astype(np.float32)
            obs = bench["obstacle_mask"].astype(bool)
            water = ~obs
            sm = _make_v7_sample(f0, f1, u_gt, v_gt, water, obs, use_ssims=True)
            _save_sample(sm, split)
            counts[key] += 1

    _add_syn(range(20000, 20200), "tr", "syn_train", allow_adverse=True)
    _add_syn(range(21000, 21030), "va", "syn_val", allow_adverse=False)
    _add_syn(range(22000, 22020), "te", "syn_locked_test", allow_adverse=False)
    print(
        f"        Synthetic: train={counts['syn_train']}, val={counts['syn_val']}, locked_test={counts['syn_locked_test']}",
        flush=True,
    )

    # 3. Clean Real Public Rivers ONLY (explicitly exclude bodart_article_cases, geul_control, Bandini)
    if DEFAULT_NEUFLOW_PATH.exists():
        print("[DATA ] Extracting clean real-river pseudo-labels (geul_hommerich_ortho, ngwerere_20191103)...", flush=True)
        neuflow = NeuFlowV2Estimator(DEFAULT_NEUFLOW_PATH)
        real_vids = [
            (ROOT / "data" / "public" / "geul_hommerich_ortho.mp4", 20),
            (ROOT / "data" / "public" / "ngwerere_20191103.mp4", 20),
        ]
        for vp, n_s in real_vids:
            if not vp.exists():
                continue
            cap = cv2.VideoCapture(str(vp))
            raw_frames = []
            while len(raw_frames) < n_s * 3 + 2:
                ok, fr = cap.read()
                if not ok:
                    break
                raw_frames.append(_resize_to_width(fr, target_w=target_w))
            cap.release()
            if len(raw_frames) < 4:
                continue
            static_m = detect_static_obstacles(raw_frames[: min(24, len(raw_frames))], std_thresh=4.0)
            for idx in range(0, min(len(raw_frames) - 1, n_s * 3), 3):
                f0, f1 = raw_frames[idx], raw_frames[idx + 1]
                u_gt, v_gt, v_lbl = _fb_consistent_neuflow_target(neuflow, f0, f1, fb_thresh_px=0.5)
                valid_w = v_lbl & (~static_m)
                if int(valid_w.sum()) < 500:
                    continue
                sm = _make_v7_sample(f0, f1, u_gt, v_gt, valid_w, static_m, use_ssims=True)
                _save_sample(sm, "tr")
                counts["real_train"] += 1
        print(f"        Real rivers: train={counts['real_train']}", flush=True)

    index_obj = {
        "version": "v7",
        "bodart_splits": {
            "train": BODART_TRAIN_SCENES,
            "val": BODART_VAL_SCENES,
            "locked_test": BODART_LOCKED_TEST_SCENES,
        },
        "excluded_sources": ["data/bodart_article_cases", "geul_control.mp4", "data/bandini_5149856"],
        "counts": counts,
        "tr_files": [p.name for p in tr_paths],
        "va_files": [p.name for p in va_paths],
        "te_syn_files": [p.name for p in te_syn_paths],
    }
    meta_file.write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    return tr_paths, va_paths, counts


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GPU  ] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    cache_dir = ROOT / "data" / "cache_v7_npz"
    tr_paths, va_paths, counts = build_v7_dataset(cache_dir, target_w=480)

    ds_tr = HydroNetV7Dataset(tr_paths, crop_size=256, augment=True, seed=42)
    ds_va = HydroNetV7Dataset(va_paths, crop_size=256, augment=False, seed=42)
    dl_tr = DataLoader(ds_tr, batch_size=16, shuffle=True, num_workers=0, pin_memory=False)
    dl_va = DataLoader(ds_va, batch_size=16, shuffle=False, num_workers=0, pin_memory=False)

    model = HydroNetV7(base_ch=32, norm="bn").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] HydroNetV7(base_ch=32, norm='bn') params={n_params:,}", flush=True)

    epochs = 40
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_epe = 1e9
    best_state = None
    log_rows = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_epe_sum, tr_stat_sum, tr_tot_sum, nb = 0.0, 0.0, 0.0, 0
        for xb, yb, wb, sb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)
            sb = sb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(xb)
                loss, parts = hydronet_v7_loss(
                    pred,
                    yb,
                    wb,
                    static_mask=sb,
                    g0=xb[:, 2:3],
                    g1=xb[:, 3:4],
                    lambda_static=0.50,
                    lambda_grad=0.0,
                    lambda_edge_smooth=0.0,
                    lambda_census=0.0,
                    lambda_conf=0.15,
                    lambda_div=0.0,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            tr_epe_sum += parts["epe_px"]
            tr_stat_sum += parts["static_px"]
            tr_tot_sum += parts["total"]
            nb += 1
        sched.step()

        model.eval()
        va_epe_sum, va_stat_sum, vnb = 0.0, 0.0, 0
        with torch.no_grad():
            for xb, yb, wb, sb in dl_va:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                wb = wb.to(device, non_blocking=True)
                sb = sb.to(device, non_blocking=True)
                pred = model(xb)
                _, parts = hydronet_v7_loss(
                    pred,
                    yb,
                    wb,
                    static_mask=sb,
                    lambda_static=0.50,
                    lambda_grad=0.0,
                    lambda_edge_smooth=0.0,
                    lambda_census=0.0,
                    lambda_conf=0.0,
                    lambda_div=0.0,
                )
                va_epe_sum += parts["epe_px"]
                va_stat_sum += parts["static_px"]
                vnb += 1

        tr_epe = tr_epe_sum / max(nb, 1)
        tr_stat = tr_stat_sum / max(nb, 1)
        va_epe = va_epe_sum / max(vnb, 1)
        va_stat = va_stat_sum / max(vnb, 1)
        log_rows.append(
            {
                "epoch": ep,
                "lr": round(sched.get_last_lr()[0], 6),
                "train_total": round(tr_tot_sum / max(nb, 1), 4),
                "train_epe_px": round(tr_epe, 4),
                "train_static_px": round(tr_stat, 4),
                "val_epe_px": round(va_epe, 4),
                "val_static_px": round(va_stat, 4),
            }
        )
        if va_epe < best_val_epe:
            best_val_epe = va_epe
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, 40) or va_epe <= best_val_epe:
            print(
                f"[EP {ep:02d}/{epochs}] tr_epe={tr_epe:.4f} tr_stat={tr_stat:.4f} | va_epe={va_epe:.4f} va_stat={va_stat:.4f}",
                flush=True,
            )

    train_s = round(time.perf_counter() - t_start, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    print("[BN   ] Running 8-way D4 isotropic BatchNorm calibration...", flush=True)
    calibrate_bn_d4(model, dl_tr, device, max_batches=32)

    pt_path = ROOT / "edge_model" / "hydronet_v7.pt"
    onnx_path = ROOT / "edge_model" / "hydronet_v7.onnx"
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), str(pt_path))

    meta_props = {
        "model": "HydroNetV7",
        "version": "7.1-A_EPE_Static",
        "params": str(n_params),
        "input_channels": "4",
        "output_channels": "3",
        "best_val_epe_px": f"{best_val_epe:.4f}",
        "train_samples": str(len(tr_paths)),
        "val_samples": str(len(va_paths)),
    }
    export_hydronet_v7_onnx(model, onnx_path, metadata=meta_props)
    flutter_onnx = ROOT / "hydrocast_app" / "assets" / "models" / "hydronet_v7.onnx"
    flutter_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, flutter_onnx)
    parity = verify_onnx_model(model, onnx_path)

    log_csv = ROOT / "results" / "hydronet_v7_gpu_log.csv"
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    summary = {
        "model": "HydroNetV7",
        "params": n_params,
        "epochs": epochs,
        "batch_size": 16,
        "train_time_s": train_s,
        "best_val_epe_px": round(best_val_epe, 4),
        "counts": counts,
        "onnx_parity": parity,
    }
    (ROOT / "results" / "hydronet_v7_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
