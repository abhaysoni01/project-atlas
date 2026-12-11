"""Local browser UI for the Level 3 camera tracker (stdlib HTTP server)."""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from grounder import VisionGrounder
from runner import load_env_file, render_overlay
from segmenter_tracker import SegmenterTracker


ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
MAX_FRAME_BYTES = 5 * 1024 * 1024


class ManualBoxGrounder:
    """Use one browser-drawn box, then report no automatic re-detection."""

    def __init__(self, box: list[float]) -> None:
        self.ready: dict[str, Any] | None = {
            "present": True, "bbox": list(box), "bbox_normalized": True,
            "confidence": 1.0,
        }
        self.last_error: str | None = None

    @property
    def pending(self) -> bool:
        return self.ready is not None

    def poll(self) -> dict[str, Any] | None:
        result, self.ready = self.ready, None
        return result

    def submit(self, _frame: np.ndarray, _description: str) -> None:
        self.ready = {"present": False}

    def close(self) -> None:
        pass


class TrackerSession:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.grounder: VisionGrounder | None = None
        self.tracker: SegmenterTracker | None = None
        self.prompt = ""

    def reset(self, prompt: str, mode: str, box: list[float] | None,
              recheck_interval: int) -> None:
        with self.lock:
            if self.grounder is not None:
                self.grounder.close()
            if mode == "manual":
                assert box is not None
                self.grounder = ManualBoxGrounder(box)
                self.tracker = SegmenterTracker(self.grounder, recheck_interval=1_000_000)
                # The seed is already available; don't immediately request a re-check.
                self.tracker.last_ground_submitted = 1
            else:
                self.grounder = VisionGrounder(mock_bbox=box if mode == "mock" else None)
                self.tracker = SegmenterTracker(self.grounder, recheck_interval=recheck_interval)
            self.prompt = prompt

    def process(self, encoded_frame: bytes) -> dict[str, Any]:
        frame_data = np.frombuffer(encoded_frame, dtype=np.uint8)
        frame = cv2.imdecode(frame_data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("The browser sent an unreadable JPEG frame")
        with self.lock:
            if self.tracker is None or self.grounder is None:
                raise RuntimeError("Choose options and start tracking first")
            result = self.tracker.process_frame(frame, time.perf_counter(), self.prompt)
            overlay = render_overlay(frame, result)
            ok, encoded = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if not ok:
                raise RuntimeError("Could not encode the annotated frame")
            metrics = {
                "status": result["status"],
                "area_px": result["area_px"],
                "centroid_px": result["centroid_px"],
                "fps": result["fps_instant"],
                "confidence": result["confidence"],
            }
            return {
                "image": base64.b64encode(encoded.tobytes()).decode("ascii"),
                "metrics": metrics,
                "grounder_error": self.grounder.last_error,
            }

    def close(self) -> None:
        with self.lock:
            if self.grounder is not None:
                self.grounder.close()
                self.grounder = None
            self.tracker = None


SESSION = TrackerSession()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "AtlasVisionLocal/1.0"

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"ok": True, "tracker_ready": SESSION.tracker is not None})
            return
        if self.path != "/":
            self._json(404, {"error": "Not found"})
            return
        try:
            page = PAGE.read_bytes()
        except OSError as exc:
            self._json(500, {"error": f"Could not load browser page: {exc}"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self) -> None:
        try:
            if self.path == "/reset":
                self._reset()
            elif self.path == "/frame":
                self._frame()
            else:
                self._json(404, {"error": "Not found"})
        except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _body(self, maximum: int) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length <= 0 or length > maximum:
            raise ValueError(f"Request body must be between 1 and {maximum} bytes")
        return self.rfile.read(length)

    def _reset(self) -> None:
        request = json.loads(self._body(64 * 1024).decode("utf-8"))
        prompt = str(request.get("prompt", "")).strip()
        mode = request.get("mode")
        if not prompt:
            raise ValueError("Enter a target description")
        if mode not in {"manual", "mock", "api"}:
            raise ValueError("Choose manual, mock, or API grounding mode")
        try:
            recheck_interval = int(request.get("recheck_interval", 60))
        except (TypeError, ValueError) as exc:
            raise ValueError("Re-check interval must be a whole number of frames") from exc
        if not 15 <= recheck_interval <= 300:
            raise ValueError("Re-check interval must be from 15 to 300 frames")
        box = None
        if mode in {"manual", "mock"}:
            box = request.get("box")
            if (not isinstance(box, list) or len(box) != 4
                    or any(not isinstance(value, (int, float)) for value in box)
                    or any(value < 0 or value > 1 for value in box)
                    or box[2] <= 0 or box[3] <= 0):
                raise ValueError("Selection needs normalized x,y,width,height values in [0,1]")
        else:
            import os
            missing = [key for key in ("VISION_API_URL", "VISION_API_KEY", "VISION_MODEL")
                       if not os.environ.get(key, "").strip()]
            if missing:
                raise ValueError("Set these in candidate/vision/.env before API mode: "
                                 + ", ".join(missing))
        SESSION.reset(prompt, mode, box, recheck_interval)
        self._json(200, {"ok": True, "mode": mode})

    def _frame(self) -> None:
        if self.headers.get("Content-Type", "").split(";")[0] != "image/jpeg":
            raise ValueError("Send camera frames as image/jpeg")
        result = SESSION.process(self._body(MAX_FRAME_BYTES))
        self._json(200, result)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep the local console readable while the browser sends several frames per second.
        if self.path in {"/", "/health"}:
            super().log_message(format, *args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the local Project Atlas tracker web page")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    load_env_file(ROOT / ".env")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), RequestHandler)
    print(f"Project Atlas tracker: http://127.0.0.1:{args.port}")
    print("Listening on this computer only. Press Ctrl+C in this terminal to stop.")
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping local tracker server...")
    finally:
        SESSION.close()
        server.server_close()


if __name__ == "__main__":
    main()
