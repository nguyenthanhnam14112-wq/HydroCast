"""Download open-access river velocimetry datasets into data/public/."""

from __future__ import annotations

import pathlib
import sys
import urllib.request

import cv2

ROOT = pathlib.Path(__file__).resolve().parents[2]
PUBLIC_DIR = ROOT / "data" / "public"

DATASETS = [
    {
        "name": "geul_hommerich_ortho.mp4",
        "url": "https://zenodo.org/api/records/15002591/files/20241010_081717_ortho.mp4/content",
        "source": "Zenodo 15002591 (Hommerich Station, Geul River, CC-BY-4.0)",
    },
    {
        "name": "geul_control.mp4",
        "url": "https://raw.githubusercontent.com/localdevices/pyorc/main/examples/geul/dk_control.mp4",
        "source": "localdevices/pyorc examples/geul",
    },
    {
        "name": "geul_cam_config.json",
        "url": "https://raw.githubusercontent.com/localdevices/pyorc/main/examples/geul/dk_cam_config.json",
        "source": "localdevices/pyorc examples/geul",
    },
    {
        "name": "ngwerere_20191103.mp4",
        "url": "https://raw.githubusercontent.com/localdevices/pyorc/main/examples/ngwerere/ngwerere_20191103.mp4",
        "source": "localdevices/pyorc examples/ngwerere",
    },
    {
        "name": "ngwerere.json",
        "url": "https://raw.githubusercontent.com/localdevices/pyorc/main/examples/ngwerere/ngwerere.json",
        "source": "localdevices/pyorc examples/ngwerere",
    },
]


def download_file(url: str, dest: pathlib.Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / 1024:.1f} KB)")
        return
    print(f"[GET ] {dest.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "HydroCast-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"[OK  ] Saved {dest.name} ({len(data) / 1024:.1f} KB)")


def verify_video(path: pathlib.Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"[ERR ] Cannot open video: {path.name}")
        return False
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, _ = cap.read()
    cap.release()
    print(f"[VID ] {path.name}: {w}x{h}, {frames} frames, {fps:.2f} fps, first_frame_ok={ok}")
    return ok and frames > 1


def main() -> int:
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    ok_videos = 0
    for item in DATASETS:
        dest = PUBLIC_DIR / item["name"]
        try:
            download_file(item["url"], dest)
            if dest.suffix.lower() == ".mp4":
                if verify_video(dest):
                    ok_videos += 1
        except Exception as exc:
            print(f"[WARN] Failed {item['name']} ({item['source']}): {exc}")
    if ok_videos == 0:
        print("[FAIL] No public river videos could be downloaded/verified.")
        return 1
    print(f"[DONE] Verified {ok_videos} public river video(s) in {PUBLIC_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
