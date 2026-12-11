"""Offline tracker evaluation on one or more DAVIS 2017 sequences.

This uses the first-frame ground-truth mask only to make an initial bounding
box, then evaluates propagated masks against later annotations. It measures
tracking/segmentation, not natural-language grounding.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from runner import render_overlay
from segmenter_tracker import SegmenterTracker


class InitialBoxGrounder:
    """A deterministic offline seed; deliberately offers no later re-detection."""

    def __init__(self, initial: dict) -> None:
        self._ready: dict | None = initial
        self._submit_count = 0

    @property
    def pending(self) -> bool:
        return self._ready is not None

    def poll(self) -> dict | None:
        result, self._ready = self._ready, None
        return result

    def submit(self, _frame: np.ndarray, _description: str) -> None:
        self._submit_count += 1
        # A later blank response avoids cheating with ground-truth boxes during
        # re-acquisition. This test follows the DAVIS first-frame-mask protocol.
        self._ready = {"present": False}

    def close(self) -> None:
        pass


def load_label_mask(path: Path) -> np.ndarray:
    # DAVIS annotations are indexed PNGs; Pillow preserves palette indices.
    label = np.asarray(Image.open(path))
    if label.ndim == 3:
        raise ValueError(f"Expected an indexed or grayscale label PNG, got {label.shape}: {path}")
    return label


def box_from_mask(mask: np.ndarray, margin: int = 8) -> list[float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("The selected object is absent from the first annotated frame")
    h, w = mask.shape
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(w, int(xs.max()) + margin + 1)
    y1 = min(h, int(ys.max()) + margin + 1)
    return [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h]


def mask_iou(predicted: np.ndarray, truth: np.ndarray) -> float:
    pred = predicted > 0
    gt = truth > 0
    union = int(np.count_nonzero(pred | gt))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(pred & gt) / union)


def evaluate_sequence(root: Path, sequence: str, object_id: int,
                      max_frames: int, out: Path) -> dict:
    frames_dir = root / "JPEGImages" / "480p" / sequence
    labels_dir = root / "Annotations" / "480p" / sequence
    if not frames_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError(f"Missing image or annotation folder for sequence {sequence!r}")
    frame_paths = sorted(frames_dir.glob("*.jpg"))[:max_frames]
    if not frame_paths:
        raise ValueError(f"No JPG frames found in {frames_dir}")
    label_paths = {p.stem: p for p in labels_dir.glob("*.png")}
    pairs = [(p, label_paths[p.stem]) for p in frame_paths if p.stem in label_paths]
    if not pairs:
        raise ValueError(f"No matching annotation PNGs found in {labels_dir}")

    first_labels = load_label_mask(pairs[0][1])
    if not np.any(first_labels == object_id):
        raise ValueError(f"Object id {object_id} is absent from {sequence}'s first mask")
    seed_box = box_from_mask(first_labels == object_id)
    tracker = SegmenterTracker(InitialBoxGrounder({
        "present": True, "bbox": seed_box, "bbox_normalized": True, "confidence": 1.0,
    }))
    # The seed response is preloaded offline (rather than submitted in frame 1).
    tracker.last_ground_submitted = 1
    pred_dir = out / "pred_masks"
    pred_dir.mkdir(parents=True, exist_ok=True)
    video_writer = None
    rows: list[dict] = []
    try:
        for idx, (frame_path, label_path) in enumerate(pairs):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            gt_labels = load_label_mask(label_path)
            truth = (gt_labels == object_id).astype(np.uint8) * 255
            result = tracker.process_frame(frame, idx / 30.0, f"DAVIS object id {object_id}")
            prediction = result["mask"] if result.get("mask") is not None else np.zeros_like(truth)
            score = mask_iou(prediction, truth)
            cv2.imwrite(str(pred_dir / f"{frame_path.stem}.png"), prediction)
            overlay = render_overlay(frame, result)
            if video_writer is None:
                video_writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                                                cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                                                (frame.shape[1], frame.shape[0]))
            video_writer.write(overlay)
            rows.append({
                "frame": frame_path.stem,
                "status": result["status"],
                "iou": round(score, 6),
                "predicted_area_px": int(cv2.countNonZero(prediction)),
                "ground_truth_area_px": int(cv2.countNonZero(truth)),
            })
    finally:
        if video_writer is not None:
            video_writer.release()
        tracker.grounder.close()

    if not rows:
        raise ValueError(f"No frames were evaluated for {sequence}")
    with (out / "frame_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    scores = [row["iou"] for row in rows]
    summary = {
        "dataset": "DAVIS 2017 TrainVal 480p",
        "sequence": sequence,
        "object_id": object_id,
        "frames_evaluated": len(rows),
        "mean_iou": round(float(np.mean(scores)), 6),
        "median_iou": round(float(np.median(scores)), 6),
        "tracking_frames": sum(row["status"] == "TRACKING" for row in rows),
        "lost_frames": sum(row["status"] == "LOST" for row in rows),
        "initialization": "ground-truth first-frame mask bounding box; no VLM used",
        "artifacts": ["frame_metrics.csv", "annotated.mp4", "pred_masks/", "summary.json"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate mask tracking on DAVIS 2017")
    parser.add_argument("--davis-root", required=True,
                        help="Extracted DAVIS folder containing JPEGImages/ and Annotations/")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sequence", nargs="+",
                           help="One or more sequence folders, e.g. blackswan bear")
    selection.add_argument("--all-sequences", action="store_true",
                           help="Run every sequence present in the extracted 480p dataset")
    parser.add_argument("--object-id", type=int, default=1,
                        help="Indexed annotation value for target object; default 1")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--output", default="candidate/vision/out/davis_eval")
    args = parser.parse_args()

    root = Path(args.davis_root)
    output = Path(args.output)
    if not output.is_absolute():
        output = Path.cwd() / output
    if args.all_sequences:
        image_root = root / "JPEGImages" / "480p"
        sequences = sorted(p.name for p in image_root.iterdir() if p.is_dir())
        if not sequences:
            raise SystemExit(f"No DAVIS sequences found under {image_root}")
    else:
        sequences = args.sequence

    results = []
    for sequence in sequences:
        sequence_output = output / sequence if args.all_sequences or len(sequences) > 1 else output
        try:
            summary = evaluate_sequence(root, sequence, args.object_id,
                                        args.max_frames, sequence_output)
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from exc
        results.append(summary)
        print(json.dumps(summary, indent=2))

    if len(results) > 1:
        total_frames = sum(row["frames_evaluated"] for row in results)
        dataset_summary = {
            "dataset": "DAVIS 2017 TrainVal 480p",
            "object_id": args.object_id,
            "sequence_count": len(results),
            "total_frames": total_frames,
            "sequence_macro_mean_iou": round(float(np.mean(
                [row["mean_iou"] for row in results])), 6),
            "frame_weighted_mean_iou": round(float(sum(
                row["mean_iou"] * row["frames_evaluated"] for row in results
            ) / max(1, total_frames)), 6),
            "sequences": [{"sequence": row["sequence"],
                           "frames": row["frames_evaluated"],
                           "mean_iou": row["mean_iou"],
                           "median_iou": row["median_iou"]} for row in results],
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "dataset_summary.json").write_text(
            json.dumps(dataset_summary, indent=2), encoding="utf-8",
        )
        print("Dataset summary:")
        print(json.dumps(dataset_summary, indent=2))


if __name__ == "__main__":
    main()
