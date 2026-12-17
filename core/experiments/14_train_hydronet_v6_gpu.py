"""Experiment 14: Train Native-Resolution HydroNet v6 on RTX 4060 GPU using True Bodart .dat GT + Adverse Synthetic + Real Rivers."""

from __future__ import annotations

import csv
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

from hydrocast.adverse_aug import augment_adverse_pair
from hydrocast.bodart_gt import rasterize_bodart_gt_flow
from hydrocast.dl_models import DEFAULT_NEUFLOW_PATH, NeuFlowV2Estimator
from hydrocast.hydronet_v6 import HydroNetV6, compute_v6_features, hydronet_v6_loss
from hydrocast.multidomain_data import _fb_consistent_neuflow_target
from hydrocast.optical_flow import estimate_flow
from hydrocast.synthetic_bench import generate_synthetic_river_boulder


def _resize_to_width(frame: np.ndarray, target_w: int = 480) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == target_w:
        return frame
    new_h = int(round(h * target_w / float(w)))
    return cv2.resize(frame, (target_w, new_h), interpolation=cv2.INTER_LINEAR)


def _d4_transform_sample(
    x: np.ndarray,
    y: np.ndarray,
    valid_lbl: np.ndarray,
    water: np.ndarray,
    k_rot: int,
    hflip: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply exact dihedral D4 (4-way rotation + optional horizontal flip) to 8-ch v6 sample."""
    # Channels: 0:u_f, 1:v_f, 2:g0, 3:g1, 4:dg, 5:warp_err, 6:gx, 7:gy
    x_out = x.copy()
    y_out = y.copy()
    lbl_out = valid_lbl.copy()
    wat_out = water.copy()

    if hflip:
        x_out = x_out[:, :, ::-1].copy()
        y_out = y_out[:, :, ::-1].copy()
        lbl_out = lbl_out[:, ::-1].copy()
        wat_out = wat_out[:, ::-1].copy()
        x_out[0] = -x_out[0]
        x_out[6] = -x_out[6]
        y_out[0] = -y_out[0]

    k = k_rot % 4
    if k != 0:
        x_rot = np.rot90(x_out, k, axes=(1, 2)).copy()
        y_rot = np.rot90(y_out, k, axes=(1, 2)).copy()
        lbl_out = np.rot90(lbl_out, k).copy()
        wat_out = np.rot90(wat_out, k).copy()

        uf, vf = x_rot[0].copy(), x_rot[1].copy()
        gx, gy = x_rot[6].copy(), x_rot[7].copy()
        ug, vg = y_rot[0].copy(), y_rot[1].copy()
        if k == 1:
            x_rot[0], x_rot[1] = vf, -uf
            x_rot[6], x_rot[7] = gy, -gx
            y_rot[0], y_rot[1] = vg, -ug
        elif k == 2:
            x_rot[0], x_rot[1] = -uf, -vf
            x_rot[6], x_rot[7] = -gx, -gy
            y_rot[0], y_rot[1] = -ug, -vg
        else:
            x_rot[0], x_rot[1] = -vf, uf
            x_rot[6], x_rot[7] = -gy, gx
            y_rot[0], y_rot[1] = -vg, ug
        x_out, y_out = x_rot, y_rot

    return x_out, y_out, lbl_out, wat_out


class HydroNetV6Dataset(Dataset):
    """Loads disk-cached native-resolution .npz samples on demand and applies random 256x256 crops + D4 symmetry."""

    def __init__(self, sample_paths: list[pathlib.Path], crop_size: int = 256, augment: bool = True, seed: int = 42) -> None:
        self.sample_paths = sample_paths
        self.crop_size = crop_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.sample_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with np.load(self.sample_paths[idx]) as sm:
            x, y, lbl, wat = sm["x"], sm["y"], sm["valid_lbl"], sm["water"]
        _, h, w = x.shape
        cs = self.crop_size

        # Pad if either dimension < crop_size
        if h < cs or w < cs:
            ph = max(0, cs - h)
            pw = max(0, cs - w)
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
            y = np.pad(y, ((0, 0), (0, ph), (0, pw)), mode="edge")
            lbl = np.pad(lbl, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            wat = np.pad(wat, ((0, ph), (0, pw)), mode="constant", constant_values=False)
            _, h, w = x.shape

        if self.augment:
            # Prefer crops containing valid labels
            y0 = int(self.rng.integers(0, h - cs + 1))
            x0 = int(self.rng.integers(0, w - cs + 1))
            for _ in range(3):
                if int(lbl[y0 : y0 + cs, x0 : x0 + cs].sum()) >= 500:
                    break
                y0 = int(self.rng.integers(0, h - cs + 1))
                x0 = int(self.rng.integers(0, w - cs + 1))
        else:
            y0 = (h - cs) // 2
            x0 = (w - cs) // 2

        xc = x[:, y0 : y0 + cs, x0 : x0 + cs]
        yc = y[:, y0 : y0 + cs, x0 : x0 + cs]
        lc = lbl[y0 : y0 + cs, x0 : x0 + cs]
        wc = wat[y0 : y0 + cs, x0 : x0 + cs]

        if self.augment:
            k_rot = int(self.rng.integers(0, 4))
            hflip = bool(self.rng.random() < 0.5)
            xc, yc, lc, wc = _d4_transform_sample(xc, yc, lc, wc, k_rot, hflip)

        return (
            torch.from_numpy(np.ascontiguousarray(xc, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(yc, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(lc)),
            torch.from_numpy(np.ascontiguousarray(wc)),
        )


def _make_sample(
    f0: np.ndarray,
    f1: np.ndarray,
    u_gt_px: np.ndarray,
    v_gt_px: np.ndarray,
    valid_lbl: np.ndarray,
    water: np.ndarray,
) -> dict[str, np.ndarray]:
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    u_fast, v_fast = estimate_flow(g0, g1, method="dis_fast")
    x_in = compute_v6_features(u_fast, v_fast, f0, f1)
    y_uv = np.stack([u_gt_px, v_gt_px], axis=0).astype(np.float32)
    return {
        "x": x_in.astype(np.float16),
        "y": y_uv.astype(np.float16),
        "valid_lbl": valid_lbl.astype(bool),
        "water": water.astype(bool),
    }


def build_v6_dataset(cache_dir: pathlib.Path, target_w: int = 480) -> tuple[list[pathlib.Path], list[pathlib.Path], dict[str, int]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_file = cache_dir / "index.json"
    if meta_file.exists():
        info = json.loads(meta_file.read_text(encoding="utf-8"))
        tr_paths = [cache_dir / name for name in info["tr_files"]]
        va_paths = [cache_dir / name for name in info["va_files"]]
        if len(tr_paths) > 100 and all(p.exists() for p in tr_paths[:5]):
            print(f"[DATA ] Loaded {len(tr_paths)} train / {len(va_paths)} val disk-cached samples from {cache_dir}", flush=True)
            return tr_paths, va_paths, info["counts"]

    tr_paths: list[pathlib.Path] = []
    va_paths: list[pathlib.Path] = []
    counts = {"bodart_gt_train": 0, "bodart_gt_val": 0, "syn_train": 0, "syn_val": 0, "real_train": 0}

    def _save_sample(sm: dict[str, np.ndarray], split: str) -> pathlib.Path:
        idx = len(tr_paths) if split == "tr" else len(va_paths)
        p = cache_dir / f"{split}_{idx:04d}.npz"
        np.savez(p, x=sm["x"], y=sm["y"], valid_lbl=sm["valid_lbl"], water=sm["water"])
        if split == "tr":
            tr_paths.append(p)
        else:
            va_paths.append(p)
        return p

    # 1. TRUE BODART .DAT GROUND TRUTH (strictly 01..05 train, 06 val; 07 & 08 HELD OUT!)
    bodart_root = ROOT / "data" / "bodart_6956608" / "02_dataset"
    ref_dir = bodart_root / "00_reference_velocities"
    ref_avg = ref_dir / "ref_time-averaged_vel.dat"

    train_scenarios = ["01_bridge00", "02_bridge01", "03_side00", "04_side01", "05_drone00"]
    val_scenarios = ["06_drone01"]

    def _load_bodart_scenarios(scenarios: list[str], split: str, stride: int, max_pairs: int, key: str) -> None:
        for sc in scenarios:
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
                u_gt, v_gt, valid = rasterize_bodart_gt_flow(res_w, res_h, fps, gp, dat_p)
                if int(valid.sum()) < 500:
                    continue
                sm = _make_sample(frames[idx], frames[idx + 1], u_gt, v_gt, valid, valid)
                _save_sample(sm, split)
                counts[key] += 1

    print("[DATA ] Extracting True Bodart .dat GT (01..05 train, 06 val; 07/08 strictly held out)...", flush=True)
    _load_bodart_scenarios(train_scenarios, "tr", stride=3, max_pairs=55, key="bodart_gt_train")
    _load_bodart_scenarios(val_scenarios, "va", stride=5, max_pairs=24, key="bodart_gt_val")
    print(f"        Bodart .dat GT: train={counts['bodart_gt_train']}, val={counts['bodart_gt_val']}", flush=True)

    # 2. NATIVE-RES SYNTHETIC RIVER-BOULDER (Glare + Rain + Turbid + Low-Light, 360-deg via D4)
    print("[DATA ] Generating native-res 480x320 synthetic river-boulder + adverse weather samples...", flush=True)
    rng_aug = np.random.default_rng(2026)

    def _add_syn(seeds: range, split: str, key: str, allow_adverse: bool) -> None:
        for s in seeds:
            rng = np.random.default_rng(s)
            u_inf = float(rng.uniform(0.45, 2.20))
            mpp = float(rng.uniform(0.009, 0.016))
            add_glare = bool(rng.random() < 0.78)
            bench = generate_synthetic_river_boulder(
                width=480, height=320, num_frames=4, fps=30.0, meters_per_pixel=mpp,
                u_inf_ms=u_inf, add_glare=add_glare, seed=s,
            )
            f0, f1 = bench["frames"][0], bench["frames"][1]
            if allow_adverse and rng_aug.random() < 0.35:
                f0, f1, _ = augment_adverse_pair(f0, f1, rng_aug)
            scale_px = 1.0 / (float(bench["fps"]) * float(bench["meters_per_pixel"]))
            u_gt = (bench["gt_u_ms"] * scale_px).astype(np.float32)
            v_gt = (bench["gt_v_ms"] * scale_px).astype(np.float32)
            water = ~bench["obstacle_mask"]
            sm = _make_sample(f0, f1, u_gt, v_gt, water, water)
            _save_sample(sm, split)
            counts[key] += 1

    _add_syn(range(10000, 10180), "tr", "syn_train", allow_adverse=True)
    _add_syn(range(11000, 11020), "va", "syn_val", allow_adverse=False)
    print(f"        Synthetic: train={counts['syn_train']}, val={counts['syn_val']}", flush=True)

    # 3. REAL PUBLIC RIVERS (FB-consistent NeuFlow v2 at 480w; geul_control.mp4 strictly held out)
    if DEFAULT_NEUFLOW_PATH.exists():
        import gc
        print("[DATA ] Extracting FB-consistent real-river samples at 480w...", flush=True)
        neuflow = NeuFlowV2Estimator(DEFAULT_NEUFLOW_PATH)
        real_vids: list[tuple[pathlib.Path, int]] = [
            (ROOT / "data" / "public" / "geul_hommerich_ortho.mp4", 16),
            (ROOT / "data" / "public" / "ngwerere_20191103.mp4", 16),
        ]
        art_dir = ROOT / "data" / "bodart_article_cases"
        if art_dir.exists():
            for vp in sorted(art_dir.rglob("*.mp4")):
                real_vids.append((vp, 6))
        div_dir = ROOT / "data" / "diverse_rivers_21047541"
        if div_dir.exists():
            all_div = sorted(list(div_dir.rglob("*.mp4")) + list(div_dir.rglob("*.avi")))
            n_tr_div = max(0, int(len(all_div) * 0.7))
            for vp in all_div[:n_tr_div]:
                real_vids.append((vp, 8))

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
            for idx in range(0, min(len(raw_frames) - 1, n_s * 3), 3):
                f0, f1 = raw_frames[idx], raw_frames[idx + 1]
                u_gt, v_gt, v_lbl = _fb_consistent_neuflow_target(neuflow, f0, f1, fb_thresh_px=0.6)
                if int(v_lbl.sum()) < 500:
                    continue
                water = np.ones(f0.shape[:2], dtype=bool)
                sm = _make_sample(f0, f1, u_gt, v_gt, v_lbl, water)
                _save_sample(sm, "tr")
                counts["real_train"] += 1
        del neuflow
        gc.collect()
        print(f"        Real rivers: train={counts['real_train']}", flush=True)

    meta_file.write_text(
        json.dumps(
            {
                "tr_files": [p.name for p in tr_paths],
                "va_files": [p.name for p in va_paths],
                "counts": counts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return tr_paths, va_paths, counts


def main() -> int:
    t0 = time.perf_counter()
    cache_dir = ROOT / "data" / "cache_v6_npz"
    tr_samples, va_samples, counts = build_v6_dataset(cache_dir=cache_dir, target_w=480)
    data_s = time.perf_counter() - t0
    print(f"[DATA ] Total Train={len(tr_samples)}, Val={len(va_samples)} ready in {data_s:.1f}s | {counts}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = HydroNetV6(base_ch=32).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] HydroNetV6 (params={n_params:,}) on {device} ({gpu_name})", flush=True)

    train_ds = HydroNetV6Dataset(tr_samples, crop_size=160, augment=True, seed=42)
    val_ds = HydroNetV6Dataset(va_samples, crop_size=160, augment=False, seed=99)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0, pin_memory=False)

    epochs = 60
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    log_rows = []
    t_tr = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_tot = 0.0
        steps = 0
        for bx, by, blbl, bwat in train_loader:
            bx, by, blbl, bwat = bx.to(device), by.to(device), blbl.to(device), bwat.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(bx)
            loss, _ = hydronet_v6_loss(pred, by, blbl, bwat)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_tot += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        v_tot, v_epe, v_grad, v_div, v_steps = 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for bx, by, blbl, bwat in val_loader:
                bx, by, blbl, bwat = bx.to(device), by.to(device), blbl.to(device), bwat.to(device)
                vp = model(bx)
                _, vs = hydronet_v6_loss(vp, by, blbl, bwat)
                v_tot += vs["total"]
                v_epe += vs["epe_px"]
                v_grad += vs["grad_l1"]
                v_div += vs["div_res"]
                v_steps += 1

        v_tot /= max(v_steps, 1)
        v_epe /= max(v_steps, 1)
        v_grad /= max(v_steps, 1)
        v_div /= max(v_steps, 1)

        if v_tot < best_val:
            best_val = v_tot
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        log_rows.append(
            {
                "epoch": ep,
                "train_loss": round(tr_tot / max(steps, 1), 5),
                "val_total": round(v_tot, 5),
                "val_epe_px": round(v_epe, 5),
                "val_grad_l1": round(v_grad, 5),
                "val_div_res": round(v_div, 5),
            }
        )
        if ep in (1, 10, 25, 45, 70, epochs):
            print(
                f"  Ep {ep:02d}/{epochs} | tr={tr_tot/max(steps,1):.4f} | val_tot={v_tot:.4f} | val_EPE_px={v_epe:.4f} | div={v_div:.4f}",
                flush=True,
            )

    train_s = time.perf_counter() - t_tr
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with (res_dir / "hydronet_v6_gpu_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    model.cpu()
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    edge_dir = ROOT / "edge_model"
    edge_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = edge_dir / "hydronet_v6.onnx"
    dummy = torch.randn(1, 8, 256, 256)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )
    fp32_kb = fp32_path.stat().st_size / 1024.0

    int8_path = edge_dir / "hydronet_v6_int8.onnx"
    int8_kb = 0.0
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
        int8_kb = int8_path.stat().st_size / 1024.0
    except Exception as exc:
        print(f"[WARN ] INT8 skipped: {exc}")
        int8_path.unlink(missing_ok=True)

    meta = {
        "device": str(device),
        "gpu_name": gpu_name,
        "params": n_params,
        "train_samples": len(tr_samples),
        "val_samples": len(va_samples),
        "dataset_breakdown": counts,
        "epochs": epochs,
        "train_time_s": round(train_s, 2),
        "data_build_s": round(data_s, 2),
        "fp32_kb": round(fp32_kb, 1),
        "int8_kb": round(int8_kb, 1),
        "best_val_total": round(best_val, 5),
    }
    (res_dir / "hydronet_v6_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[META ]", json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
