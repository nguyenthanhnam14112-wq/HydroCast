"""Download Zenodo 21047541 diverse real-river videos (Low-light, Night, Snow, Sun-glare)."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "diverse_rivers_21047541"
ZIP_PATH = OUT_DIR / "Example_videos.zip"
ZENODO_URL = "https://zenodo.org/records/21047541/files/Example_videos.zip?download=1"
EXPECTED_MIN_BYTES = 400_000_000


def _download_with_resume() -> None:
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        for attempt in range(1, 6):
            cmd = [
                curl_bin,
                "-L",
                "-C",
                "-",
                "--retry",
                "5",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "30",
                "-A",
                "HydroCast/1.0",
                "-o",
                str(ZIP_PATH),
                ZENODO_URL,
            ]
            print(f"[DOWN ] curl attempt {attempt}/5 -> {ZIP_PATH}", flush=True)
            res = subprocess.run(cmd, check=False)
            if ZIP_PATH.exists() and ZIP_PATH.stat().st_size >= EXPECTED_MIN_BYTES and res.returncode == 0:
                return
            size_mb = ZIP_PATH.stat().st_size / (1024 * 1024) if ZIP_PATH.exists() else 0.0
            print(f"[WARN ] curl rc={res.returncode}, current size={size_mb:.1f} MB, resuming...", flush=True)
    else:
        req = urllib.request.Request(ZENODO_URL, headers={"User-Agent": "HydroCast/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, ZIP_PATH.open("wb") as f:
            shutil.copyfileobj(resp, f, length=1024 * 1024)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(OUT_DIR.rglob("*.mp4")) + list(OUT_DIR.rglob("*.avi")) + list(OUT_DIR.rglob("*.mov"))
    if len(existing) >= 5:
        print(f"[SKIP ] Already extracted {len(existing)} video clips in {OUT_DIR}")
        return 0

    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < EXPECTED_MIN_BYTES:
        _download_with_resume()

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024) if ZIP_PATH.exists() else 0.0
    print(f"[OK   ] Archive size: {size_mb:.1f} MB", flush=True)
    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < EXPECTED_MIN_BYTES:
        print("[FAIL ] Incomplete download; please re-run script to resume.")
        return 1

    print(f"[UNZIP] Extracting {ZIP_PATH} -> {OUT_DIR} ...", flush=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(OUT_DIR)

    vids = sorted(
        list(OUT_DIR.rglob("*.mp4")) + list(OUT_DIR.rglob("*.avi")) + list(OUT_DIR.rglob("*.mov"))
    )
    print(f"[DONE ] Extracted {len(vids)} real river clips:")
    for v in vids:
        print(f"  - {v.relative_to(OUT_DIR)} ({v.stat().st_size / (1024 * 1024):.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
