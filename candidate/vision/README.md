# Level 3 Vision Pipeline

Prompt-driven object segmentation and localization for a video, camera, or sequential frame directory. All input modes call the same `SegmenterTracker.process_frame(frame, timestamp, description)` API.

## Design

- `grounder.py` calls an OpenAI-compatible vision chat-completions endpoint in a one-worker background thread. The frame loop only polls the future; it never waits for network completion. It requests a normalized target box, presence flag, and confidence. Credentials come from environment variables or `.env`.
- `segmenter_tracker.py` initializes a pixel mask with GrabCut from the grounded region, propagates it with sparse optical flow, rejects implausible shifts or weak appearance matches, and reports `LOST` with zero mask area when evidence disappears. Lost tracking triggers asynchronous re-grounding.
- The cleaned binary mask uses morphological close/open and largest-component selection. Centroid, normalized centroid, tight box, PCA principal-axis angle, area, velocity, and status are derived from that mask.
- `runner.py` shares that pipeline across video, camera, and frame-directory sources. It writes JSONL spatial records and an annotated MP4 (or live preview).

This is an efficient hybrid baseline. Busy backgrounds, long occlusions, very small targets, and objects visually similar to their surroundings can challenge classical mask propagation; the tracker reports loss and asks the grounder to reacquire instead of maintaining an unsupported mask.

## Install (Windows / Python 3.11+)

From the repository root:

```powershell
py -3 -m venv candidate/vision/.venv
candidate/vision/.venv/Scripts/python.exe -m pip install -r candidate/vision/requirements.txt
```

## Verify offline

No API key is needed for the synthetic geometry, tracking, loss/reacquisition, or FPS checks:

```powershell
candidate/vision/.venv/Scripts/python.exe candidate/vision/test_and_benchmark.py
```

The script checks a known rotated mask, processes a 640×480 synthetic sequence with the target absent and returning, writes `out/tracks.jsonl` and `out/annotated.mp4`, and prints average/p95 latency and FPS. Its mock box is only for offline verification; use the API grounder for an arbitrary prompt at evaluation.

## Run on a video

For a live VLM grounder, copy `.env.example` to `.env`, then set the evaluator-provided values:

```text
VISION_API_URL=https://your-openai-compatible-endpoint/v1
VISION_API_KEY=your-evaluator-provided-key
VISION_MODEL=your-vision-model
```

Run:

```powershell
candidate/vision/.venv/Scripts/python.exe candidate/vision/runner.py `
  --video path/to/input.mp4 `
  --prompt "the red coffee mug near the left edge"
```

The default outputs are `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`. Each JSON line includes `frame_idx`, `timestamp_ms`, `status`, `centroid_px`, `centroid_norm`, `bbox`, `orientation_deg`, `area_px`, `area_pct`, `velocity_px_s`, `fps_instant`, and `vlm_sync_age_ms`.

Video and frame-directory inputs follow their media timestamps by default, giving the asynchronous grounder time to return while preserving the input cadence. Add `--fast` to process stored input as fast as the machine allows.

## Run live or offline

Camera index 0 with preview:

```powershell
candidate/vision/.venv/Scripts/python.exe candidate/vision/runner.py `
  --live camera --camera 0 --preview `
  --prompt "the silver wrench"
```

Sequential image directory:

```powershell
candidate/vision/.venv/Scripts/python.exe candidate/vision/runner.py `
  --live frame_dir --frame-dir path/to/frames --fps 30 `
  --prompt "the yellow hard hat"
```

Offline wiring check with an explicit normalized mock region `[x,y,width,height]`:

```powershell
candidate/vision/.venv/Scripts/python.exe candidate/vision/runner.py `
  --video path/to/input.mp4 `
  --prompt "the object in the marked region" `
  --mock-box 0.30,0.20,0.25,0.40
```

For lower-resolution CPUs, `--scale 0.75` scales frames before processing. The output coordinates and boxes then refer to the processed resolution.
