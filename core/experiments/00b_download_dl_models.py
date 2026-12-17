"""Download pretrained ONNX models (NeuFlow v2 & eWaSR-Lite) into data/models/."""

from __future__ import annotations

import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "data" / "models"

MODELS = [
    {
        "name": "neuflow_mixed.onnx",
        "urls": [
            "https://github.com/ibaiGorordo/ONNX-NeuFlowV2-Optical-Flow/releases/download/0.1.0/neuflow_mixed.onnx",
            "https://huggingface.co/bukuroo/NeuFlowV2-ONNX/resolve/main/neuflow_mixed.onnx",
        ],
        "desc": "NeuFlow v2 Optical Flow (Apache-2.0, ~40.2 MB)",
    },
    {
        "name": "ewasr_lite_mastr1325_384x512.onnx",
        "urls": [
            "https://github.com/huyhau0504-cmd/ewasr-lite/releases/download/v1.0/ewasr_lite_mastr1325_384x512.onnx",
        ],
        "desc": "eWaSR-Lite Water/Obstacle Segmentation (~89.2 MB)",
    },
]


def download_with_fallback(urls: list[str], dest: pathlib.Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / (1024*1024):.1f} MB)")
        return True
    for url in urls:
        try:
            print(f"[GET ] {dest.name} <- {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "HydroCast-Downloader/2.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            dest.write_bytes(data)
            print(f"[OK  ] Saved {dest.name} ({len(data) / (1024*1024):.1f} MB)")
            return True
        except Exception as exc:
            print(f"[WARN] Failed {url}: {exc}")
    return False


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    for m in MODELS:
        if download_with_fallback(m["urls"], MODEL_DIR / m["name"]):
            ok_count += 1
    if ok_count == 0:
        print("[FAIL] No ONNX models could be downloaded.")
        return 1
    print(f"[DONE] Ready {ok_count}/{len(MODELS)} ONNX models in {MODEL_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
