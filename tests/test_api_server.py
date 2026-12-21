"""Integration & security tests for hardened api/server.py."""

from __future__ import annotations

import base64
import json
import os
import pathlib
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.server import MAX_BODY_BYTES, HydroCastAPIHandler


def _start_test_server() -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), HydroCastAPIHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _make_tiny_mp4_b64(static_all: bool = False) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        p = pathlib.Path(tmp.name)
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(p), fourcc, 15.0, (128, 96))
        for i in range(6):
            if static_all:
                fr = np.full((96, 128, 3), 80, dtype=np.uint8)
            else:
                fr = np.full((96, 128, 3), 80, dtype=np.uint8)
                cv2.circle(fr, (20 + i * 6, 48), 8, (220, 220, 220), -1)
            vw.write(fr)
        vw.release()
        return base64.b64encode(p.read_bytes()).decode("ascii")
    finally:
        p.unlink(missing_ok=True)


def test_api_health_security_headers_and_error_guards():
    srv, url = _start_test_server()
    try:
        # 1. /health + OWASP headers
        with urllib.request.urlopen(f"{url}/health", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert resp.headers.get("Cache-Control") == "no-store"
            body = json.loads(resp.read().decode("utf-8"))
            assert body["status"] == "ok"
            assert "hydronet_v7" in body["models"]

        # 2. 413 Payload Too Large (via Content-Length header without allocating 25 MB)
        import http.client
        host, port_s = url.replace("http://", "").split(":")
        conn = http.client.HTTPConnection(host, int(port_s), timeout=5)
        conn.putrequest("POST", "/analyze")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(MAX_BODY_BYTES + 10))
        conn.endheaders()
        resp_413 = conn.getresponse()
        assert resp_413.status == 413
        conn.close()

        # 3. 400 Invalid base64
        req_bad = urllib.request.Request(
            f"{url}/analyze",
            data=json.dumps({"video_b64": "!!!not_valid_base64!!!"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_bad, timeout=5)
            raise AssertionError("Expected HTTP 400 for invalid base64")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # 4. 100%-masked static video must still return 200 with finite JSON (allow_nan=False)
        b64_static = _make_tiny_mp4_b64(static_all=True)
        req_ok = urllib.request.Request(
            f"{url}/analyze",
            data=json.dumps({"video_b64": b64_static, "method": "dis_fast", "use_glare_filter": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=15) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert np.isfinite(data["mean_speed_ms"])
            assert np.isfinite(data["eddy_pct"])
            assert np.isfinite(data["seam_pct"])

        # 5. 400 on malformed client parameters (non-numeric mpp, invalid method, bad perspective)
        for bad_payload in (
            {"video_b64": b64_static, "meters_per_pixel": "not_a_number"},
            {"video_b64": b64_static, "method": "nonexistent_engine"},
            {"video_b64": b64_static, "perspective": "invalid_not_dict"},
            {"video_b64": b64_static, "perspective": {"mode": "4pt"}},
        ):
            req_inv = urllib.request.Request(
                f"{url}/analyze",
                data=json.dumps(bad_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req_inv, timeout=10)
                raise AssertionError(f"Expected HTTP 400 for {bad_payload}")
            except urllib.error.HTTPError as err:
                assert err.code == 400, f"Expected 400, got {err.code} for {bad_payload}"

        # 6. 200 with use_hydronet_v7=True
        b64_moving = _make_tiny_mp4_b64(static_all=False)
        req_v7 = urllib.request.Request(
            f"{url}/analyze",
            data=json.dumps({"video_b64": b64_moving, "method": "dis_fast", "use_hydronet_v7": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_v7, timeout=20) as resp:
            assert resp.status == 200
            data_v7 = json.loads(resp.read().decode("utf-8"))
            assert np.isfinite(data_v7["mean_speed_ms"])

        # 7. 429 concurrency guard when semaphore is saturated
        from api import server as api_server_mod
        assert api_server_mod._CONCURRENCY_SEM.acquire(timeout=2.0)
        assert api_server_mod._CONCURRENCY_SEM.acquire(timeout=2.0)
        try:
            req_busy = urllib.request.Request(
                f"{url}/analyze",
                data=json.dumps({"video_b64": b64_static}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req_busy, timeout=5)
                raise AssertionError("Expected HTTP 429 when concurrency semaphore is full")
            except urllib.error.HTTPError as err:
                assert err.code == 429
                assert err.headers.get("Retry-After") == "5"
        finally:
            api_server_mod._CONCURRENCY_SEM.release()
            api_server_mod._CONCURRENCY_SEM.release()

        # 8. Optional HYDROCAST_API_KEY guard (401 without key, 200 with valid X-API-Key)
        os.environ["HYDROCAST_API_KEY"] = "secret-test-key"
        try:
            req_unauth = urllib.request.Request(
                f"{url}/analyze",
                data=json.dumps({"video_b64": b64_static}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req_unauth, timeout=5)
                raise AssertionError("Expected HTTP 401 when API key missing")
            except urllib.error.HTTPError as err:
                assert err.code == 401

            req_auth = urllib.request.Request(
                f"{url}/analyze",
                data=json.dumps({"video_b64": b64_static, "method": "dis_fast"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-API-Key": "secret-test-key"},
                method="POST",
            )
            with urllib.request.urlopen(req_auth, timeout=15) as resp:
                assert resp.status == 200
        finally:
            os.environ.pop("HYDROCAST_API_KEY", None)
    finally:
        srv.shutdown()
        srv.server_close()
