"""Download external OOD benchmark (Bodart et al. Zenodo 6956608) & RAFT INT8 ONNX."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
BODART_ZIP = ROOT / "data" / "bodart_6956608.zip"
BODART_DIR = ROOT / "data" / "bodart_6956608"
RAFT_PATH = ROOT / "data" / "models" / "raft_int8.onnx"

BODART_URL = "https://zenodo.org/api/records/6956608/files/02_dataset.zip/content"
RAFT_URL = "https://huggingface.co/opencv/optical_flow_estimation_raft/resolve/main/optical_flow_estimation_raft_2023aug_int8bq.onnx"


def curl_download(url: str, dest: pathlib.Path, min_bytes: int = 1_000_000, timeout_s: int = 240) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / (1024*1024):.1f} MB)")
        return True
    print(f"[GET ] {dest.name} <- {url}")
    cmd = ["curl.exe", "-L", "--retry", "3", "--retry-delay", "3", "-m", str(timeout_s), "-s", "-S", url, "-o", str(dest)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[OK  ] Saved {dest.name} ({dest.stat().st_size / (1024*1024):.1f} MB)")
        return True
    print(f"[WARN] Failed {dest.name}: rc={res.returncode} {res.stderr.strip()}")
    if dest.exists() and dest.stat().st_size < min_bytes:
        dest.unlink(missing_ok=True)
    return False


def main() -> int:
    ok_bodart = curl_download(BODART_URL, BODART_ZIP, min_bytes=50_000_000, timeout_s=240)
    if ok_bodart and not BODART_DIR.exists():
        print(f"[UNZIP] Extracting {BODART_ZIP.name} -> {BODART_DIR} ...")
        BODART_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(BODART_ZIP, "r") as zf:
            zf.extractall(BODART_DIR)
        videos = sorted(BODART_DIR.rglob("*.mp4")) + sorted(BODART_DIR.rglob("*.avi"))
        dats = sorted(BODART_DIR.rglob("*.dat"))
        print(f"[OK  ] Extracted {len(videos)} videos, {len(dats)} .dat reference files")
        for v in videos[:12]:
            print(f"  VID: {v.relative_to(BODART_DIR)} ({v.stat().st_size / (1024*1024):.2f} MB)")

    ok_raft = curl_download(RAFT_URL, RAFT_PATH, min_bytes=20_000_000, timeout_s=180)
    print(f"[DONE] Bodart={ok_bodart}, RAFT_INT8={ok_raft}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
