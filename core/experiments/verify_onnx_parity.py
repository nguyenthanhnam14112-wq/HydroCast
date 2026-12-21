"""Verify PyTorch <-> ONNX numerical parity, 0 BatchNorm nodes, metadata, and CPU latency for HydroNet v7."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.hydronet_v7 import HydroNetV7


def export_hydronet_v7_onnx(
    model: HydroNetV7,
    onnx_path: pathlib.Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Export HydroNetV7 to FP32 ONNX opset 17 with constant folding (0 BN nodes) and metadata."""
    model = model.cpu().eval()
    dummy = torch.randn(1, 4, 272, 480, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*Constant folding.*onnx::Slice.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=r".*legacy TorchScript-based ONNX export.*", category=DeprecationWarning)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "height", 3: "width"},
            },
        )
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)
    if metadata:
        for k, v in metadata.items():
            entry = proto.metadata_props.add()
            entry.key = str(k)
            entry.value = str(v)
        onnx.save(proto, str(onnx_path))


def verify_onnx_model(
    model: HydroNetV7,
    onnx_path: pathlib.Path,
    max_diff_tol: float = 1e-4,
    latency_budget_ms: float = 75.0,
    n_warmup: int = 3,
    n_bench: int = 12,
) -> dict[str, object]:
    """Run parity checks across 3 dynamic shapes, verify 0 BN nodes, and benchmark CPU latency."""
    model = model.cpu().eval()
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    bn_nodes = [n.name for n in proto.graph.node if n.op_type == "BatchNormalization"]
    meta = {p.key: p.value for p in proto.metadata_props}

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(2026)
    shapes = [(1, 4, 160, 256), (1, 4, 272, 480), (1, 4, 320, 480)]
    shape_diffs: dict[str, float] = {}

    for sh in shapes:
        x_np = rng.uniform(-2.0, 2.0, size=sh).astype(np.float32)
        x_np[:, 2:4] = np.clip((x_np[:, 2:4] + 2.0) / 4.0, 0.0, 1.0)
        with torch.no_grad():
            y_pt = model(torch.from_numpy(x_np)).numpy()
        y_ox = sess.run(None, {in_name: x_np})[0]
        diff = float(np.max(np.abs(y_pt - y_ox)))
        shape_diffs[f"{sh[2]}x{sh[3]}"] = round(diff, 8)
        if diff >= max_diff_tol:
            raise AssertionError(f"ONNX parity failed at {sh}: max_abs_diff={diff:.3e} >= {max_diff_tol}")

    if len(bn_nodes) != 0:
        raise AssertionError(f"Expected 0 BatchNormalization nodes in ONNX graph, found {len(bn_nodes)}")

    # CPU latency benchmark at 272x480
    x_bench = rng.uniform(0.0, 1.0, size=(1, 4, 272, 480)).astype(np.float32)
    for _ in range(n_warmup):
        _ = sess.run(None, {in_name: x_bench})
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _ = sess.run(None, {in_name: x_bench})
    elapsed_ms = 1000.0 * (time.perf_counter() - t0) / max(n_bench, 1)
    cpu_fps = 1000.0 / max(elapsed_ms, 1e-3)

    return {
        "onnx_path": str(onnx_path),
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "bn_node_count": len(bn_nodes),
        "max_abs_diff_by_shape": shape_diffs,
        "max_abs_diff_overall": max(shape_diffs.values()),
        "cpu_latency_272x480_ms": round(elapsed_ms, 2),
        "cpu_fps_272x480": round(cpu_fps, 2),
        "within_latency_budget": bool(elapsed_ms < latency_budget_ms),
        "metadata_props": meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify HydroNet v7 PyTorch<->ONNX parity and CPU speed.")
    parser.add_argument("--ci-smoke", action="store_true", help="Run self-contained smoke export+parity check.")
    parser.add_argument("--pt", type=str, default=str(ROOT / "edge_model" / "hydronet_v7.pt"))
    parser.add_argument("--onnx", type=str, default=str(ROOT / "edge_model" / "hydronet_v7.onnx"))
    args = parser.parse_args()

    if args.ci_smoke:
        torch.manual_seed(42)
        model = HydroNetV7(base_ch=32, norm="bn").eval()
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "smoke_v7.onnx"
            export_hydronet_v7_onnx(model, p, metadata={"version": "v7-ci-smoke", "input_channels": "4"})
            report = verify_onnx_model(model, p, n_warmup=1, n_bench=4)
        print(json.dumps(report, indent=2))
        return

    pt_path = pathlib.Path(args.pt)
    onnx_path = pathlib.Path(args.onnx)
    model = HydroNetV7(base_ch=32, norm="bn")
    if pt_path.exists():
        state = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    else:
        raise FileNotFoundError(f"PyTorch checkpoint not found: {pt_path}")

    report = verify_onnx_model(model, onnx_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
