"""CLI runner for video, camera, and frame-directory inputs."""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker

cv2.setNumThreads(1)


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE lines without overwriting the process environment."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def video_frames(path: str) -> Iterator[tuple[np.ndarray, float, float]]:
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame, idx / fps, fps
            idx += 1
    finally:
        capture.release()


def camera_frames(index: int) -> Iterator[tuple[np.ndarray, float, float]]:
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {index}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    start = time.perf_counter()
    idx = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame, time.perf_counter() - start, fps
            idx += 1
    finally:
        capture.release()


def directory_frames(path: str, fps: float) -> Iterator[tuple[np.ndarray, float, float]]:
    files = sorted(p for p in glob.glob(str(Path(path) / "*"))
                   if Path(p).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        raise RuntimeError(f"No supported images found in frame directory: {path}")
    for idx, filename in enumerate(files):
        frame = cv2.imread(filename, cv2.IMREAD_COLOR)
        if frame is not None:
            yield frame, idx / fps, fps


def render_overlay(frame: np.ndarray, result: dict) -> np.ndarray:
    canvas = frame.copy()
    mask = result.get("mask")
    if mask is not None and result["area_px"]:
        tint = np.zeros_like(canvas)
        tint[:, :, 1] = 220
        selected = mask > 0
        canvas[selected] = cv2.addWeighted(canvas, 0.48, tint, 0.52, 0)[selected]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (30, 255, 80), 2)
        cx, cy = map(lambda v: int(round(v)), result["centroid_px"])
        cv2.drawMarker(canvas, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        angle = np.deg2rad(result["orientation_deg"] or 0.0)
        length = max(20, min(result["bbox"][2:]) // 2)
        end = (int(round(cx + length * np.cos(angle))), int(round(cy + length * np.sin(angle))))
        cv2.arrowedLine(canvas, (cx, cy), end, (255, 170, 0), 2, tipLength=0.2)
    color = (0, 220, 0) if result["status"] == "TRACKING" else (0, 190, 255)
    cv2.putText(canvas, f"{result['status']}  {result['fps_instant']:.1f} FPS",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2, cv2.LINE_AA)
    if result.get("bbox"):
        x, y, w, h = result["bbox"]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 255, 0), 1)
    return canvas


def _parse_box(value: str | None) -> list[float] | None:
    if not value:
        return None
    values = [float(part.strip()) for part in value.split(",")]
    if len(values) != 4:
        raise ValueError("--mock-box expects x,y,width,height as four normalized values")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt-driven object segmentation and localization")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="Input video path")
    source.add_argument("--live", choices=("camera", "frame_dir"), help="Live camera or sequential frame directory")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index for --live camera")
    parser.add_argument("--frame-dir", help="Directory of ordered frames for --live frame_dir")
    parser.add_argument("--prompt", required=True, help="Plain-English target description")
    parser.add_argument("--mock-box", help="Offline normalized grounding box: x,y,width,height")
    parser.add_argument("--env-file", default=".env", help="Optional env file (default: candidate/vision/.env)")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate for a frame directory")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale frames before tracking (e.g. 0.75)")
    parser.add_argument("--output-jsonl", default="out/tracks.jsonl")
    parser.add_argument("--output-video", default="out/annotated.mp4")
    parser.add_argument("--no-video-output", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Show an annotated live preview")
    parser.add_argument("--fast", action="store_true", help="Process file/directory input as fast as possible")
    args = parser.parse_args()
    if args.live == "frame_dir" and not args.frame_dir:
        parser.error("--live frame_dir requires --frame-dir")

    root = Path(__file__).resolve().parent
    load_env_file(Path(args.env_file) if Path(args.env_file).is_absolute() else root / args.env_file)
    mock_box = _parse_box(args.mock_box)
    grounder = VisionGrounder(mock_bbox=mock_box)
    tracker = SegmenterTracker(grounder)
    frames = (video_frames(args.video) if args.video else
              camera_frames(args.camera) if args.live == "camera" else
              directory_frames(args.frame_dir or "", args.fps))
    json_path = Path(args.output_jsonl)
    if not json_path.is_absolute():
        json_path = root / json_path
    json_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    output_path = Path(args.output_video)
    if not output_path.is_absolute():
        output_path = root / output_path

    count = 0
    wall_origin = time.perf_counter()
    media_origin: float | None = None
    try:
        with json_path.open("w", encoding="utf-8") as records:
            for frame, timestamp, source_fps in frames:
                if media_origin is None:
                    media_origin = timestamp
                if not args.fast and args.live != "camera":
                    due = wall_origin + max(0.0, timestamp - media_origin)
                    delay = due - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                if args.scale != 1.0:
                    frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
                result = tracker.process_frame(frame, timestamp, args.prompt)
                overlay = render_overlay(frame, result)
                record = {key: value for key, value in result.items()
                          if key not in {"mask", "processing_ms"}}
                records.write(json.dumps(record, separators=(",", ":")) + "\n")
                if not args.no_video_output:
                    if writer is None:
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        height, width = overlay.shape[:2]
                        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 max(1.0, source_fps), (width, height))
                    writer.write(overlay)
                if args.preview:
                    cv2.imshow("Prompt-driven object tracker", overlay)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                count += 1
    finally:
        if writer is not None:
            writer.release()
        if args.preview:
            cv2.destroyAllWindows()
        grounder.close()
    if grounder.last_error:
        print(f"Grounder note: {grounder.last_error}")
    print(f"Processed {count} frames; tracks: {json_path}")
    if not args.no_video_output:
        print(f"Annotated video: {output_path}")


if __name__ == "__main__":
    main()
