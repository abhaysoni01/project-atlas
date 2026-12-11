"""Offline mask-geometry, loss/reacquisition, artifact, and FPS checks."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from grounder import VisionGrounder
from runner import directory_frames, render_overlay, video_frames
from segmenter_tracker import SegmenterTracker, mask_geometry


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"


def angle_error(a: float, b: float) -> float:
    return abs(((a - b + 90.0) % 180.0) - 90.0)


def test_rotated_mask_geometry() -> dict:
    h, w = 240, 320
    mask = np.zeros((h, w), np.uint8)
    box = cv2.boxPoints(((151.0, 109.0), (96.0, 42.0), 27.0))
    polygon = np.round(box).astype(np.int32)
    cv2.fillConvexPoly(mask, polygon, 255)
    result = mask_geometry(mask)
    ground_pixels = np.column_stack(np.nonzero(mask))
    gt_y, gt_x = ground_pixels.mean(axis=0)
    gt_area = int(np.count_nonzero(mask))
    angle_err = angle_error(float(result["orientation_deg"]), 27.0)
    assert abs(result["centroid_px"][0] - gt_x) < 0.75, result
    assert abs(result["centroid_px"][1] - gt_y) < 0.75, result
    assert abs(result["area_px"] - gt_area) / gt_area < 0.02, result
    assert angle_err < 2.0, result
    return {
        "centroid_error_px": [round(result["centroid_px"][0] - gt_x, 4),
                              round(result["centroid_px"][1] - gt_y, 4)],
        "area_px": result["area_px"], "ground_truth_area_px": gt_area,
        "orientation_deg": round(result["orientation_deg"], 3),
        "orientation_error_deg": round(angle_err, 3),
    }


def synthetic_frame(index: int, present: bool = True, size: tuple[int, int] = (640, 480)) -> np.ndarray:
    width, height = size
    frame = np.zeros((height, width, 3), np.uint8)
    # Fine background texture gives optical flow non-target features to ignore.
    cv2.rectangle(frame, (20, 20), (width - 20, height - 20), (10, 10, 10), 1)
    if present:
        dx = int(round(2.0 * math.sin(index / 12.0)))
        center = (320 + dx, 240)
        poly = cv2.boxPoints((center, (150, 100), 18.0)).astype(np.int32)
        cv2.fillConvexPoly(frame, poly, (20, 35, 230))
        cv2.line(frame, (center[0] - 40, center[1]), (center[0] + 35, center[1] - 15),
                 (40, 220, 250), 5)
    return frame


def run_sequence_test() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    grounder = VisionGrounder(mock_bbox=[0.34, 0.27, 0.32, 0.46])
    tracker = SegmenterTracker(grounder, recheck_interval=12)
    records = []
    status_history = []
    writer = None
    jsonl_path = OUT / "tracks.jsonl"
    video_path = OUT / "annotated.mp4"
    input_path = OUT / "synthetic_input.mp4"
    frames = 72
    try:
        input_writer = cv2.VideoWriter(str(input_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                       30.0, (640, 480))
        for idx in range(frames):
            input_writer.write(synthetic_frame(idx, not (24 <= idx < 39)))
        input_writer.release()
        with jsonl_path.open("w", encoding="utf-8") as stream:
            for idx, (frame, timestamp, source_fps) in enumerate(video_frames(str(input_path))):
                result = tracker.process_frame(frame, timestamp, "the red angled test panel")
                status_history.append(result["status"])
                record = {k: v for k, v in result.items() if k not in {"mask", "processing_ms"}}
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                records.append(record)
                overlay = render_overlay(frame, result)
                if writer is None:
                    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             source_fps, (frame.shape[1], frame.shape[0]))
                writer.write(overlay)
                # Let the mock future resolve naturally; production has no wait here.
                time.sleep(0.001)
    finally:
        if writer is not None:
            writer.release()
        grounder.close()

    tracking_before = [i for i, s in enumerate(status_history[:24]) if s == "TRACKING"]
    lost_during = [i for i, s in enumerate(status_history[24:39], 24) if s == "LOST"]
    reacquiring_after = [i for i, s in enumerate(status_history[39:], 39) if s == "REACQUIRING"]
    tracking_after = [i for i, s in enumerate(status_history[39:], 39) if s == "TRACKING"]
    assert tracking_before, status_history
    assert lost_during, status_history
    assert reacquiring_after and tracking_after, status_history
    assert lost_during[0] < reacquiring_after[0] < tracking_after[0], status_history
    assert all(r["area_px"] == 0 for r in records[24:39] if r["status"] == "LOST")

    # Exercise the live frame-directory adapter through the same core API.
    directory_count = 0
    with tempfile.TemporaryDirectory(prefix="atlas-vision-frames-") as temp_dir:
        for idx in range(5):
            cv2.imwrite(str(Path(temp_dir) / f"frame_{idx:03d}.png"), synthetic_frame(idx))
        live_grounder = VisionGrounder(mock_bbox=[0.34, 0.27, 0.32, 0.46])
        live_tracker = SegmenterTracker(live_grounder)
        try:
            for frame, timestamp, _ in directory_frames(temp_dir, 30.0):
                live_tracker.process_frame(frame, timestamp, "the red angled test panel")
                directory_count += 1
                time.sleep(0.002)
        finally:
            live_grounder.close()
    assert directory_count == 5
    return {
        "frames": frames,
        "transitions_verified": ["TRACKING", "LOST", "REACQUIRING", "TRACKING"],
        "frame_directory_frames_processed": directory_count,
        "statuses": {status: status_history.count(status) for status in set(status_history)},
        "input_video": str(input_path), "tracks_jsonl": str(jsonl_path), "annotated_video": str(video_path),
    }


def run_fps_benchmark(frame_count: int = 180) -> dict:
    grounder = VisionGrounder(mock_bbox=[0.34, 0.27, 0.32, 0.46])
    tracker = SegmenterTracker(grounder, recheck_interval=10_000)
    latencies: list[float] = []
    try:
        # Warm the worker, GrabCut, and optical-flow paths before timed frames.
        for idx in range(24):
            tracker.process_frame(synthetic_frame(idx), idx / 30.0, "red panel")
            time.sleep(0.003)
        start = time.perf_counter()
        for idx in range(frame_count):
            frame = synthetic_frame(idx + 24)
            before = time.perf_counter()
            tracker.process_frame(frame, (idx + 24) / 30.0, "red panel")
            latencies.append((time.perf_counter() - before) * 1000.0)
        wall = time.perf_counter() - start
    finally:
        grounder.close()
    average = statistics.mean(latencies)
    p95 = float(np.percentile(np.asarray(latencies), 95))
    fps = 1000.0 / average
    result = {"frames": frame_count, "average_latency_ms": round(average, 3),
              "p95_latency_ms": round(p95, 3), "fps_from_avg_latency": round(fps, 2),
              "wall_fps": round(frame_count / wall, 2), "resolution": "640x480"}
    assert fps >= 15.0, result
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps-only", action="store_true")
    parser.add_argument("--frames", type=int, default=180)
    args = parser.parse_args()

    result = {"geometry": test_rotated_mask_geometry()}
    if not args.fps_only:
        result["sequence"] = run_sequence_test()
    result["benchmark"] = run_fps_benchmark(args.frames)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
