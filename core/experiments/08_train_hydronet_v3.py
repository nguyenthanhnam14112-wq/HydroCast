"""Experiment 08: Multi-Domain Training & Scaling Study for HydroNet v3 (Tiny & Base -> ONNX)."""

from __future__ import annotations

import csv
import pathlib
import sys
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.hydronet_v3 import HydroNetV3, hydronet_v3_loss
from hydrocast.multidomain_data import build_multidomain_v3_dataset


def train_variant(name: str, base_ch: int, ds: dict, epochs: int = 28) -> dict:
    tr, va = ds["train"], ds["val"]
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(tr["x"]),
            torch.from_numpy(tr["y"]),
            torch.from_numpy(tr["valid_lbl"]),
            torch.from_numpy(tr["water"]),
        ),
        batch_size=12,
        shuffle=True,
    )
    vx = torch.from_numpy(va["x"])
    vy = torch.from_numpy(va["y"])
    vlbl = torch.from_numpy(va["valid_lbl"])
    vwat = torch.from_numpy(va["water"])

    torch.manual_seed(42)
    model = HydroNetV3(base_ch=base_ch)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = None
    best_vel_l1 = 0.0
    t0 = time.perf_counter()

    print(f"[TRAIN] {name} (base_ch={base_ch}, params={n_params:,}, train={len(tr['x'])}, val={len(va['x'])})")
    for ep in range(1, epochs + 1):
        model.train()
        for bx, by, blbl, bwat in loader:
            opt.zero_grad(set_to_none=True)
            pred = model(bx)
            loss, _ = hydronet_v3_loss(pred, by, blbl, bwat)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(vx)
            vloss, vstats = hydronet_v3_loss(vp, vy, vlbl, vwat)
        if vstats["total"] < best_val:
            best_val = vstats["total"]
            best_vel_l1 = vstats["vel_l1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, epochs):
            print(f"  Ep {ep:02d}/{epochs} | val_total={vstats['total']:.4f} | val_vel_L1_px={vstats['vel_l1']:.4f} | div={vstats['div_res']:.4f}")

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    edge_dir = ROOT / "edge_model"
    edge_dir.mkdir(parents=True, exist_ok=True)
    fname = "hydronet_v3.onnx" if name == "HydroNetV3-Base" else "hydronet_v3_tiny.onnx"
    onnx_path = edge_dir / fname
    dummy = torch.randn(1, 4, 160, 256)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "output": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_kb = onnx_path.stat().st_size / 1024.0
    print(f"[ONNX ] Exported {onnx_path.name} ({onnx_kb:.1f} KB) in {elapsed:.1f}s")
    return {
        "variant": name,
        "base_ch": base_ch,
        "params": n_params,
        "onnx_kb": round(onnx_kb, 1),
        "train_time_s": round(elapsed, 2),
        "best_val_total": round(best_val, 5),
        "best_val_vel_l1_px": round(best_vel_l1, 5),
    }


def main() -> int:
    print("[DATA ] Building multi-domain 360-deg dataset (Synthetic + Real Rivers + Bodart train split)...")
    t0 = time.perf_counter()
    ds = build_multidomain_v3_dataset(width=256, height=160, n_syn_train=36, n_syn_val=10)
    print(f"[DATA ] Built train={len(ds['train']['x'])}, val={len(ds['val']['x'])} samples in {time.perf_counter() - t0:.1f}s")

    rows = [
        train_variant("HydroNetV3-Tiny", base_ch=16, ds=ds, epochs=25),
        train_variant("HydroNetV3-Base", base_ch=28, ds=ds, epochs=28),
    ]
    out_csv = ROOT / "results" / "hydronet_v3_scaling.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[SAVED] {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
