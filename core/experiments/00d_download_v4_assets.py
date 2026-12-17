"""Download Bodart et al. (Zenodo 6956608) 00_article_cases.zip (91.7 MB, CC BY 4.0)."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
ZIP_PATH = ROOT / "data" / "bodart_article_cases.zip"
OUT_DIR = ROOT / "data" / "bodart_article_cases"
URL = "https://zenodo.org/records/6956608/files/00_article_cases.zip?download=1"


def main() -> int:
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not (ZIP_PATH.exists() and ZIP_PATH.stat().st_size >= 85_000_000):
        print(f"[GET ] {ZIP_PATH.name} <- {URL}")
        cmd = ["curl.exe", "-L", "-C", "-", "--retry", "3", "--retry-delay", "3", "-m", "240", "-s", "-S", URL, "-o", str(ZIP_PATH)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 85_000_000:
            print(f"[ERR ] Download failed: rc={res.returncode} {res.stderr.strip()}")
            return 1
        print(f"[OK  ] Saved {ZIP_PATH.name} ({ZIP_PATH.stat().st_size / (1024*1024):.1f} MB)")
    else:
        print(f"[SKIP] {ZIP_PATH.name} already exists")

    if not OUT_DIR.exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(OUT_DIR)
        vids = sorted(OUT_DIR.rglob("*.mp4"))
        print(f"[UNZIP] Extracted {len(vids)} MP4 videos:")
        for v in vids:
            print(f"  - {v.relative_to(OUT_DIR)} ({v.stat().st_size / (1024*1024):.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
