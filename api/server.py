"""HydroCast Hybrid Cloud API Server (Production-Hardened v7: NeuFlow v2 / RAFT / eWaSR / HydroNet v7).

Run locally or on a cloud GPU/CPU instance:
    python api/server.py --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import json
import logging
import os
import pathlib
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from hydrocast.dl_models import DEFAULT_EWASR_PATH, DEFAULT_HYDRONET_V6_PATH, DEFAULT_HYDRONET_V7_PATH, get_model_pool
from hydrocast.fluid_physics import compute_physics_fields, detect_eddy_and_seam_masks
from hydrocast.habitat_score import HSI_BIOLOGICAL_VALIDATION_STATUS, compute_habitat_suitability, extract_cast_recommendations
from hydrocast.optical_flow import compute_mean_velocity_field
from hydrocast.perspective import (
    compute_4pt_homography,
    compute_tilt_homography,
    load_bodart_grp_homography,
    orthorectify_frames,
)
from hydrocast.preprocess import detect_static_obstacles
from hydrocast.stillwater_bathymetry import compute_flow_confidence

logger = logging.getLogger("hydrocast.api")

MAX_BODY_BYTES = 25 * 1024 * 1024  # 25 MB upload limit
_CONCURRENCY_SEM = threading.BoundedSemaphore(2)


ALLOWED_FLOW_METHODS = frozenset({"dis_fast", "dis_medium", "farneback", "fft_lspiv", "neuflow_v2", "raft"})


def apply_perspective_config(
    frames: list[np.ndarray],
    mpp: float,
    perspective: dict | None = None,
) -> tuple[list[np.ndarray], float, bool]:
    """Apply optional oblique perspective orthorectification (tilt / 4pt / grp) to video frames."""
    if not perspective:
        return frames, mpp, False
    if not isinstance(perspective, dict):
        raise ValueError("'perspective' must be a JSON object.")
    mode = str(perspective.get("mode", "uniform")).lower()
    if mode == "uniform":
        return frames, mpp, False
    fh, fw = frames[0].shape[:2]
    try:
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
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid perspective configuration: {exc}") from exc
    raise ValueError(f"Unsupported perspective mode: {mode}")


def _check_api_key(headers) -> bool:
    expected = os.environ.get("HYDROCAST_API_KEY", "").strip()
    if not expected:
        return True
    provided = headers.get("X-API-Key", "").strip()
    if not provided:
        auth = headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class HydroCastAPIHandler(BaseHTTPRequestHandler):
    def _send_common_headers(self, extra_headers: dict[str, str] | None = None) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", os.environ.get("HYDROCAST_CORS_ORIGIN", "*"))
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key, Authorization")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)

    def _send_json(self, code: int, payload: dict, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_common_headers(extra_headers)
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._send_common_headers()
        self.end_headers()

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
                        "hydronet_v7": DEFAULT_HYDRONET_V7_PATH.exists(),
                        "hydronet_v6": DEFAULT_HYDRONET_V6_PATH.exists(),
                    },
                },
            )
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/analyze":
            self._send_json(404, {"error": "Not found"})
            return

        if not _check_api_key(self.headers):
            self._send_json(401, {"error": "Unauthorized"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return

        if length <= 0:
            self._send_json(400, {"error": "Empty request body"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": f"Payload exceeds {MAX_BODY_BYTES // (1024 * 1024)} MB limit"})
            return

        if not _CONCURRENCY_SEM.acquire(blocking=False):
            self._send_json(
                429,
                {"error": "Server busy; retry shortly"},
                extra_headers={"Retry-After": "5"},
            )
            return

        request_id = uuid.uuid4().hex[:12]
        tmp_path: pathlib.Path | None = None
        try:
            raw_body = self.rfile.read(length)
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Malformed JSON payload", "request_id": request_id})
                return

            if not isinstance(req, dict) or "video_b64" not in req or not isinstance(req["video_b64"], str):
                self._send_json(400, {"error": "Missing string field 'video_b64'", "request_id": request_id})
                return

            try:
                video_bytes = base64.b64decode(req["video_b64"], validate=True)
            except (binascii.Error, ValueError):
                self._send_json(400, {"error": "Invalid base64 encoding in 'video_b64'", "request_id": request_id})
                return

            method = str(req.get("method", "dis_medium"))
            if method not in ALLOWED_FLOW_METHODS:
                self._send_json(400, {"error": f"Unsupported flow method: {method}", "request_id": request_id})
                return
            species = str(req.get("species", "stream_trout"))
            try:
                mpp = float(req.get("meters_per_pixel", 0.015))
            except (TypeError, ValueError):
                self._send_json(400, {"error": "meters_per_pixel must be a valid number", "request_id": request_id})
                return
            if not np.isfinite(mpp) or mpp <= 0.0:
                self._send_json(400, {"error": "meters_per_pixel must be positive finite", "request_id": request_id})
                return
            use_dl_seg = bool(req.get("use_dl_seg", False))
            use_hydronet_v7 = bool(req.get("use_hydronet_v7", False))
            use_hydronet_v6 = bool(req.get("use_hydronet_v6", False))
            use_glare_filter = bool(req.get("use_glare_filter", True))
            apply_qc_gating = bool(req.get("apply_qc_gating", False))
            raw_stride = req.get("stride", None)
            if raw_stride is not None:
                if isinstance(raw_stride, str) and raw_stride.lower() == "auto":
                    req_stride: int | str | None = "auto"
                else:
                    try:
                        s_int = int(raw_stride)
                    except (TypeError, ValueError):
                        self._send_json(400, {"error": "stride must be 'auto' or an integer >= 1", "request_id": request_id})
                        return
                    if s_int < 1:
                        self._send_json(400, {"error": "stride must be >= 1", "request_id": request_id})
                        return
                    req_stride = s_int
            else:
                req_stride = None
            perspective = req.get("perspective")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(video_bytes)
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

            if len(frames) < 2:
                self._send_json(400, {"error": "Video has fewer than 2 readable frames", "request_id": request_id})
                return

            try:
                frames, mpp, ortho_applied = apply_perspective_config(frames, mpp, perspective)
            except ValueError as ve:
                self._send_json(400, {"error": str(ve), "request_id": request_id})
                return

            pool = get_model_pool()
            if use_dl_seg and DEFAULT_EWASR_PATH.exists():
                seg = pool.get_ewasr(DEFAULT_EWASR_PATH).segment(frames[0], camera_view="auto", frames_for_nadir=frames)
                obs_mask = ~seg["water_mask"]
            else:
                obs_mask = detect_static_obstacles(frames)

            stride_arg: int | str = req_stride if req_stride is not None else ("auto" if len(frames) >= 6 else 1)

            if use_hydronet_v7 and DEFAULT_HYDRONET_V7_PATH.exists() and method in ("dis_fast", "dis_medium"):
                vel = pool.get_hydronet_v7(DEFAULT_HYDRONET_V7_PATH).refine_sequence(
                    frames,
                    base_method=method,
                    fps=fps,
                    meters_per_pixel=mpp,
                    use_glare_filter=use_glare_filter,
                    max_pairs=12,
                    stride=stride_arg,
                    static_mask=obs_mask,
                    return_temporal_qc=(len(frames) >= 3),
                )
            elif use_hydronet_v6 and DEFAULT_HYDRONET_V6_PATH.exists() and method in ("dis_fast", "dis_medium"):
                vel = pool.get_hydronet_v6(DEFAULT_HYDRONET_V6_PATH).refine_sequence(
                    frames,
                    base_method=method,
                    fps=fps,
                    meters_per_pixel=mpp,
                    use_glare_filter=use_glare_filter,
                    max_pairs=12,
                )
            else:
                vel = compute_mean_velocity_field(
                    frames,
                    method=method,
                    fps=fps,
                    meters_per_pixel=mpp,
                    use_glare_filter=use_glare_filter,
                    max_pairs=12,
                    stride=stride_arg,
                    static_mask=obs_mask,
                    model_pool=pool,
                    return_temporal_qc=(len(frames) >= 3),
                )

            phys = compute_physics_fields(vel["u_ms"], vel["v_ms"], meters_per_pixel=mpp)
            eddy, seam = detect_eddy_and_seam_masks(phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs_mask)
            hsi = compute_habitat_suitability(
                phys["speed_ms"], phys["vorticity_s1"], phys["shear_s1"], obs_mask, species=species
            )
            qc_gating_applied = bool(apply_qc_gating and "temporal_qc" in vel)
            if qc_gating_applied:
                hsi = (hsi * vel["temporal_qc"]["weights"]).astype(np.float32)
            spots = extract_cast_recommendations(
                hsi, phys["u_ms"], phys["v_ms"], obs_mask, top_k=3, meters_per_pixel=mpp
            )

            g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
            conf = compute_flow_confidence(g0, g1)

            valid = ~obs_mask
            if np.any(valid):
                mean_spd = float(np.mean(phys["speed_ms"][valid]))
                eddy_pct = 100.0 * float(np.mean(eddy[valid]))
                seam_pct = 100.0 * float(np.mean(seam[valid]))
            else:
                mean_spd, eddy_pct, seam_pct = 0.0, 0.0, 0.0

            qc_pct_raw = float(vel.get("qc_pass_pct", 0.0))
            qc_pct = round(qc_pct_raw, 1) if np.isfinite(qc_pct_raw) else 0.0
            hn_conf = None
            if "conf_map" in vel and np.any(valid):
                cm_val = float(np.mean(vel["conf_map"][valid]))
                if np.isfinite(cm_val):
                    hn_conf = round(cm_val, 3)

            self._send_json(
                200,
                {
                    "request_id": request_id,
                    "method": method,
                    "ortho_applied": ortho_applied,
                    "stride_used": int(vel.get("stride_used", 1)),
                    "qc_gating_applied": qc_gating_applied,
                    "meters_per_pixel": round(float(mpp), 5),
                    "cpu_fps": float(vel["cpu_fps"]),
                    "mean_speed_ms": round(mean_spd, 3),
                    "signal_confidence": float(conf["mean_confidence"]),
                    "temporal_qc_pass_pct": qc_pct,
                    "hydronet_conf": hn_conf,
                    "is_stillwater": bool(conf["is_stillwater"]),
                    "eddy_pct": round(eddy_pct, 2),
                    "seam_pct": round(seam_pct, 2),
                    "hsi_validation_status": HSI_BIOLOGICAL_VALIDATION_STATUS["status"],
                    "spots": spots,
                },
            )
        except Exception:
            logger.exception("Unhandled error in /analyze [request_id=%s]", request_id)
            self._send_json(500, {"error": "Internal processing error", "request_id": request_id})
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            _CONCURRENCY_SEM.release()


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
