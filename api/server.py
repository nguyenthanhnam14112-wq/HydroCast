"""HydroCast Hybrid Cloud API Server (Online High-Precision Mode: NeuFlow v2 / RAFT / eWaSR-Lite).

Run locally or on a cloud GPU/CPU instance:
    python api/server.py --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.dl_models import DEFAULT_EWASR_PATH, EWaSRWaterSegmenter
from hydrocast.fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from hydrocast.habitat_score import HSI_BIOLOGICAL_VALIDATION_STATUS, compute_habitat_suitability, extract_cast_recommendations
from hydrocast.hydronet_infer import HydroNetV6ONNXRefiner
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.perspective import (
    compute_4pt_homography,
    compute_tilt_homography,
    load_bodart_grp_homography,
    orthorectify_frames,
)
from hydrocast.preprocess import detect_static_obstacles
from hydrocast.stillwater_bathymetry import compute_flow_confidence


def apply_perspective_config(
    frames: list[np.ndarray],
    mpp: float,
    perspective: dict | None = None,
) -> tuple[list[np.ndarray], float, bool]:
    """Apply optional oblique perspective orthorectification (tilt / 4pt / grp) to video frames."""
    if not perspective:
        return frames, mpp, False
    mode = str(perspective.get("mode", "uniform")).lower()
    if mode == "uniform":
        return frames, mpp, False
    fh, fw = frames[0].shape[:2]
    if mode == "tilt":
        H_i2w, _ = compute_tilt_homography(
            fw,
            fh,
            camera_height_m=float(perspective.get("camera_height_m", 4.0)),
            tilt_deg=float(perspective.get("tilt_deg", 30.0)),
            vfov_deg=float(perspective.get("vfov_deg", 45.0)),
        )
        ortho = orthorectify_frames(frames, H_i2w, out_width=480, max_out_height=360)
        return ortho["frames"], float(ortho["meters_per_pixel"]), True
    if mode == "4pt":
        pts4 = perspective["img_pts_4"]
        real_w = float(perspective["real_width_m"])
        real_l = float(perspective["real_length_m"])
        H_i2w, _ = compute_4pt_homography(pts4, real_w, real_l)
        ortho = orthorectify_frames(
            frames, H_i2w, world_bounds=(0.0, real_w, 0.0, real_l), out_width=480, max_out_height=360
        )
        return ortho["frames"], float(ortho["meters_per_pixel"]), True
    if mode == "grp":
        H_i2w, _, bounds = load_bodart_grp_homography(str(perspective["grp_text"]), fw, fh, is_text=True)
        ortho = orthorectify_frames(frames, H_i2w, world_bounds=bounds, out_width=480, max_out_height=360)
        return ortho["frames"], float(ortho["meters_per_pixel"]), True
    raise ValueError(f"Unsupported perspective mode: {mode}")


class HydroCastAPIHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "hydrocast-online-api",
                    "models": {
                        "neuflow_v2": (ROOT / "data" / "models" / "neuflow_mixed.onnx").exists(),
                        "raft": (ROOT / "data" / "models" / "raft.onnx").exists(),
                        "ewasr_lite": DEFAULT_EWASR_PATH.exists(),
                        "hydronet_v6": (ROOT / "edge_model" / "hydronet_v6.onnx").exists(),
                        "hydronet_v6_int8": (ROOT / "edge_model" / "hydronet_v6_int8.onnx").exists(),
                    },
                },
            )
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/analyze":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            video_b64 = req["video_b64"]
            method = req.get("method", "neuflow_v2")
            species = req.get("species", "stream_trout")
            mpp = float(req.get("meters_per_pixel", 0.015))
            use_dl_seg = bool(req.get("use_dl_seg", False))
            use_hydronet_v6 = bool(req.get("use_hydronet_v6", False))
            perspective = req.get("perspective")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(base64.b64decode(video_b64))
                tmp_path = pathlib.Path(tmp.name)

            cap = cv2.VideoCapture(str(tmp_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
            frames = []
            while len(frames) < 16:
                ok, fr = cap.read()
                if not ok:
                    break
                h, w = fr.shape[:2]
                if w > 480:
                    fr = cv2.resize(fr, (480, int(round(h * 480.0 / float(w)))))
                frames.append(fr)
            cap.release()
            tmp_path.unlink(missing_ok=True)

            if len(frames) < 2:
                self._send_json(400, {"error": "Video has fewer than 2 readable frames"})
                return

            frames, mpp, ortho_applied = apply_perspective_config(frames, mpp, perspective)

            obs_mask = (
                ~EWaSRWaterSegmenter(DEFAULT_EWASR_PATH).segment(frames[0])["water_mask"]
                if (use_dl_seg and DEFAULT_EWASR_PATH.exists())
                else detect_static_obstacles(frames)
            )
            v6_path = ROOT / "edge_model" / "hydronet_v6.onnx"
            if use_hydronet_v6 and v6_path.exists() and method in ("dis_fast", "dis_medium"):
                vel = HydroNetV6ONNXRefiner(v6_path).refine_sequence(
                    frames, base_method=method, fps=fps, meters_per_pixel=mpp, max_pairs=12
                )
            else:
                vel = compute_mean_velocity_field(frames, method=method, fps=fps, meters_per_pixel=mpp, max_pairs=12)
            phys = compute_physics_fields(vel["u_ms"], vel["v_ms"], meters_per_pixel=mpp)
            eddy, seam = detect_eddy_and_seam_masks(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs_mask)
            hsi = compute_habitat_suitability(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs_mask, species=species)
            spots = extract_cast_recommendations(hsi, phys["u_ms"], phys["v_ms"], obs_mask, top_k=3, meters_per_pixel=mpp)

            g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
            conf = compute_flow_confidence(g0, g1)

            self._send_json(
                200,
                {
                    "method": method,
                    "ortho_applied": ortho_applied,
                    "meters_per_pixel": round(mpp, 5),
                    "cpu_fps": vel["cpu_fps"],
                    "mean_speed_ms": round(float(np.mean(phys["speed_ms"][~obs_mask])), 3),
                    "signal_confidence": conf["mean_confidence"],
                    "is_stillwater": conf["is_stillwater"],
                    "eddy_pct": round(100.0 * float(np.mean(eddy[~obs_mask])), 2),
                    "seam_pct": round(100.0 * float(np.mean(seam[~obs_mask])), 2),
                    "hsi_validation_status": HSI_BIOLOGICAL_VALIDATION_STATUS["status"],
                    "spots": spots,
                },
            )
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="HydroCast Hybrid Cloud API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), HydroCastAPIHandler)
    print(f"HydroCast Cloud API listening on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
