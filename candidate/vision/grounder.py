"""Asynchronous prompt-to-region adapter for OpenAI-compatible vision APIs."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np


GROUNDING_INSTRUCTIONS = (
    "Locate the single object matching the user's description in this image. "
    "Return only JSON with keys present (boolean), bbox ([x,y,width,height] normalized 0..1), "
    "and confidence (0..1). The box must tightly enclose visible target pixels. "
    "If the target is absent or uncertain, use present=false and bbox=null."
)


class VisionGrounder:
    """Runs semantic grounding in a worker thread; polling never waits."""

    def __init__(self, mock_bbox: list[float] | None = None, timeout_s: float = 20.0) -> None:
        self.mock_bbox = mock_bbox
        self.timeout_s = timeout_s
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-grounder")
        self._future: concurrent.futures.Future[dict[str, Any]] | None = None
        self.last_error: str | None = None

    @property
    def pending(self) -> bool:
        return self._future is not None and not self._future.done()

    def submit(self, frame: np.ndarray, description: str) -> None:
        if self._future is not None and not self._future.done():
            return
        image = frame.copy()
        if self.mock_bbox is not None:
            self._future = self._pool.submit(lambda: {
                "present": True, "bbox": list(self.mock_bbox),
                "bbox_normalized": True, "confidence": 0.99,
            })
        else:
            self._future = self._pool.submit(self._request, image, description)

    def poll(self) -> dict[str, Any] | None:
        if self._future is None or not self._future.done():
            return None
        future, self._future = self._future, None
        try:
            value = future.result()
            self.last_error = None
            return value
        except Exception as exc:  # keep network failures out of the frame loop
            self.last_error = f"{type(exc).__name__}: {exc}"
            return {"present": False, "error": self.last_error}

    def _request(self, frame: np.ndarray, description: str) -> dict[str, Any]:
        api_url = os.environ.get("VISION_API_URL", "").strip()
        api_key = os.environ.get("VISION_API_KEY", "").strip()
        model = os.environ.get("VISION_MODEL", "").strip()
        if not api_url or not api_key or not model:
            raise RuntimeError("Set VISION_API_URL, VISION_API_KEY, and VISION_MODEL, or use --mock-box for offline mode")

        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise RuntimeError("Could not encode frame for grounding")
        image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
        endpoint = api_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": 180,
            "messages": [
                {"role": "system", "content": GROUNDING_INSTRUCTIONS},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Description: {description}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}},
                ]},
            ],
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Grounding API HTTP {exc.code}: {detail}") from exc
        text = payload["choices"][0]["message"]["content"]
        if isinstance(text, list):
            text = "\n".join(part.get("text", "") for part in text if isinstance(part, dict))
        match = re.search(r"\{.*\}", str(text), re.DOTALL)
        if not match:
            raise ValueError(f"Grounding response did not contain JSON: {str(text)[:200]}")
        result = json.loads(match.group(0))
        box = result.get("bbox")
        if result.get("present") and (not isinstance(box, list) or len(box) != 4):
            raise ValueError("Grounding JSON must contain a four-value bbox when present=true")
        result["bbox_normalized"] = True
        return result

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
