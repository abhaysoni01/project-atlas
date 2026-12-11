"""Fast local mask propagation, cleanup, and spatial measurements."""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np


def clean_mask(mask: np.ndarray, min_area: int = 24) -> np.ndarray:
    """Morphologically denoise a binary mask and retain its best component."""
    binary = (mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return np.zeros_like(binary)
    best = max(range(1, count), key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]))
    if int(stats[best, cv2.CC_STAT_AREA]) < min_area:
        return np.zeros_like(binary)
    return np.where(labels == best, 255, 0).astype(np.uint8)


def mask_geometry(mask: np.ndarray) -> dict[str, Any]:
    """Compute all reported geometry directly from the cleaned binary mask."""
    return _geometry_from_clean(clean_mask(mask))


def _geometry_from_clean(clean: np.ndarray) -> dict[str, Any]:
    height, width = clean.shape[:2]
    area = int(cv2.countNonZero(clean))
    if area == 0:
        return {
            "mask": clean, "centroid_px": None, "centroid_norm": None,
            "bbox": None, "orientation_deg": None, "area_px": 0,
            "area_pct": 0.0,
        }

    moments = cv2.moments(clean, binaryImage=True)
    cx = float(moments["m10"] / moments["m00"])
    cy = float(moments["m01"] / moments["m00"])
    angle = math.degrees(0.5 * math.atan2(
        2.0 * float(moments["mu11"]),
        float(moments["mu20"]) - float(moments["mu02"]),
    ))
    # PCA axes are undirected; normalize to the conventional [-90, 90) range.
    angle = ((angle + 90.0) % 180.0) - 90.0
    x, y, box_w, box_h = cv2.boundingRect(clean)
    bbox = [int(x), int(y), int(box_w), int(box_h)]
    return {
        "mask": clean,
        "centroid_px": [cx, cy],
        "centroid_norm": [cx / max(1, width - 1), cy / max(1, height - 1)],
        "bbox": bbox,
        "orientation_deg": angle,
        "area_px": area,
        "area_pct": 100.0 * area / float(width * height),
    }


def _normalized_histogram(frame: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    if cv2.countNonZero(mask) < 24:
        return None
    hist = cv2.calcHist([frame], [0, 2], mask, [16, 16], [0, 256, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


class SegmenterTracker:
    """Frame processor using an async grounder and a sparse-flow mask tracker."""

    def __init__(self, grounder: Any, recheck_interval: int = 90) -> None:
        self.grounder = grounder
        self.recheck_interval = recheck_interval
        self.frame_idx = 0
        self.prev_gray: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.appearance: np.ndarray | None = None
        self.prev_centroid: tuple[float, float] | None = None
        self.prev_timestamp_ms: float | None = None
        self.last_ground_sync_ms: float | None = None
        self.last_ground_submitted = -10_000
        self.status = "LOST"
        self.reacquire_frames = 0
        self.latency_history: list[float] = []
        self.last_process_time = time.perf_counter()

    def _initialize(self, frame: np.ndarray, result: dict[str, Any]) -> bool:
        if (not result or result.get("present") is False
                or float(result.get("confidence", 1.0) or 0.0) < 0.25):
            self.mask = None
            self.appearance = None
            self.status = "LOST"
            return False
        height, width = frame.shape[:2]
        box = result.get("bbox")
        if not box or len(box) != 4:
            return False
        x, y, bw, bh = map(float, box)
        if result.get("bbox_normalized", True):
            x, bw = x * width, bw * width
            y, bh = y * height, bh * height
        x0 = max(0, min(width - 1, int(round(x))))
        y0 = max(0, min(height - 1, int(round(y))))
        x1 = max(x0 + 1, min(width, int(round(x + bw))))
        y1 = max(y0 + 1, min(height, int(round(y + bh))))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return False

        gc_mask = np.zeros((height, width), np.uint8)
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(frame, gc_mask, (x0, y0, x1 - x0, y1 - y0),
                        bg_model, fg_model, 3, cv2.GC_INIT_WITH_RECT)
            candidate = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            candidate = np.zeros((height, width), np.uint8)
        candidate = clean_mask(candidate)
        if cv2.countNonZero(candidate) == 0:
            return False

        # Reject a box-only hallucination when GrabCut finds almost no
        # foreground inside the grounded region.
        region_area = max(1, (x1 - x0) * (y1 - y0))
        fraction = cv2.countNonZero(candidate[y0:y1, x0:x1]) / region_area
        if fraction < 0.02 or fraction > 0.98:
            return False
        self.mask = candidate
        self.appearance = _normalized_histogram(frame, candidate)
        self.status = "REACQUIRING"
        self.reacquire_frames = 0
        self.prev_centroid = None
        return True

    def _warp_mask(self, gray: np.ndarray) -> tuple[np.ndarray | None, float, float]:
        if self.mask is None or self.prev_gray is None:
            return None, 0.0, 0.0
        previous = (self.mask > 0).astype(np.uint8)
        points = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=120, qualityLevel=0.01, minDistance=4,
            mask=self.mask, blockSize=5,
        )
        if points is None or len(points) < 3:
            return None, 0.0, 0.0
        next_points, status, errors = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, points, None,
            winSize=(15, 15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if next_points is None or status is None:
            return None, 0.0, 0.0
        good = status.reshape(-1).astype(bool)
        if int(good.sum()) < 3:
            return None, float(good.mean()), 0.0
        src = points.reshape(-1, 2)[good]
        dst = next_points.reshape(-1, 2)[good]
        affine, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                       ransacReprojThreshold=3.0)
        if affine is None:
            shift = np.median(dst - src, axis=0)
            affine = np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]], np.float32)
            inlier_fraction = float(good.mean())
        else:
            inlier_fraction = float(np.asarray(inliers).mean()) if inliers is not None else float(good.mean())
        # Median observed point displacement remains meaningful when an
        # object rotates around the frame center (affine translation alone does not).
        shift_mag = float(np.linalg.norm(np.median(dst - src, axis=0)))
        h, w = self.mask.shape[:2]
        warped = cv2.warpAffine(previous, affine, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return warped * 255, inlier_fraction, shift_mag

    def process_frame(self, frame: np.ndarray, timestamp: float, description: str) -> dict[str, Any]:
        """Process a BGR frame. Timestamp is seconds on the input media clock."""
        started = time.perf_counter()
        self.frame_idx += 1
        height, width = frame.shape[:2]
        timestamp_ms = float(timestamp) * 1000.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Poll only; never wait for the API from the frame-processing thread.
        grounded = self.grounder.poll()
        initialized_now = False
        if grounded is not None:
            self.last_ground_sync_ms = timestamp_ms
            initialized_now = self._initialize(frame, grounded)

        if self.mask is not None and self.prev_gray is not None and not initialized_now:
            propagated, flow_confidence, shift = self._warp_mask(gray)
            if propagated is not None:
                candidate = clean_mask(propagated)
                hist = _normalized_histogram(frame, candidate)
                previous_area = max(1, cv2.countNonZero(self.mask))
                candidate_area = cv2.countNonZero(candidate)
                area_ratio = candidate_area / previous_area
                appearance_score = 0.0
                if hist is not None and self.appearance is not None:
                    distance = cv2.compareHist(self.appearance, hist, cv2.HISTCMP_BHATTACHARYYA)
                    appearance_score = max(0.0, 1.0 - float(distance))
                max_shift = max(80.0, 0.20 * math.hypot(width, height))
                plausible = shift <= max_shift and 0.30 <= area_ratio <= 3.0
                confidence = 0.55 * flow_confidence + 0.45 * appearance_score
                if plausible and candidate_area >= 24 and appearance_score >= 0.18 and confidence >= 0.20:
                    self.mask = candidate
                    self._last_confidence = confidence
                    # Slowly adapt the appearance model to illumination changes.
                    if hist is not None and self.appearance is not None:
                        self.appearance = 0.92 * self.appearance + 0.08 * hist
                        cv2.normalize(self.appearance, self.appearance, alpha=1.0, norm_type=cv2.NORM_L1)
                    if self.status == "REACQUIRING":
                        self.reacquire_frames += 1
                        if self.reacquire_frames >= 2:
                            self.status = "TRACKING"
                    else:
                        self.status = "TRACKING"
                else:
                    self.mask = None
                    self.status = "LOST"
                    self._last_confidence = confidence
            else:
                self.mask = None
                self.status = "LOST"

        # Ground at startup, periodically, or after loss. A single in-flight
        # request prevents API backlogs when the source is faster than the VLM.
        if (self.mask is None and not self.grounder.pending
            and self.frame_idx - self.last_ground_submitted >= 15) or (
            self.mask is not None and self.frame_idx - self.last_ground_submitted >= self.recheck_interval
            and not self.grounder.pending
        ):
            self.grounder.submit(frame, description)
            self.last_ground_submitted = self.frame_idx
            if self.status == "LOST":
                self.status = "REACQUIRING"

        geometry = (_geometry_from_clean(self.mask) if self.mask is not None
                    else _geometry_from_clean(np.zeros((height, width), np.uint8)))
        if geometry["area_px"] == 0:
            self.status = "LOST" if self.last_ground_sync_ms is not None else "REACQUIRING"
            self.prev_centroid = None
        centroid = geometry["centroid_px"]
        velocity = None
        if centroid is not None and self.prev_centroid is not None and self.prev_timestamp_ms is not None:
            dt = max(1e-6, timestamp_ms - self.prev_timestamp_ms) / 1000.0
            velocity = [
                (centroid[0] - self.prev_centroid[0]) / dt,
                (centroid[1] - self.prev_centroid[1]) / dt,
            ]
        if centroid is not None:
            self.prev_centroid = (centroid[0], centroid[1])
            self.prev_timestamp_ms = timestamp_ms

        finished = time.perf_counter()
        elapsed = finished - started
        self.latency_history.append(elapsed * 1000.0)
        if len(self.latency_history) > 300:
            self.latency_history.pop(0)
        fps = 1.0 / max(1e-6, finished - self.last_process_time)
        self.last_process_time = finished
        age = None if self.last_ground_sync_ms is None else max(0.0, timestamp_ms - self.last_ground_sync_ms)
        self.prev_gray = gray
        return {
            "frame_idx": self.frame_idx,
            "timestamp_ms": timestamp_ms,
            "status": self.status,
            "centroid_px": geometry["centroid_px"],
            "centroid_norm": geometry["centroid_norm"],
            "bbox": geometry["bbox"],
            "orientation_deg": geometry["orientation_deg"],
            "area_px": geometry["area_px"],
            "area_pct": geometry["area_pct"],
            "velocity_px_s": velocity,
            "fps_instant": fps,
            "vlm_sync_age_ms": age,
            "confidence": getattr(self, "_last_confidence", None),
            "mask": geometry["mask"],
            "processing_ms": elapsed * 1000.0,
        }
