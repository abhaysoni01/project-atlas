# Level 3 Vision Pipeline

Prompt-driven object segmentation and localization for a video, camera, or sequential frame directory. All input modes call the same `SegmenterTracker.process_frame(frame, timestamp, description)` API.

## Design

- `grounder.py` calls an OpenAI-compatible vision chat-completions endpoint in a one-worker background thread. The frame loop only polls the future; it never waits for network completion. It requests a normalized target box, presence flag, and confidence. Credentials come from environment variables or `.env`.
- `segmenter_tracker.py` initializes a pixel mask with GrabCut from the grounded region, propagates local shape changes with dense optical flow inside a padded target region, and rejects implausible motion or weak appearance matches. It compares the current appearance with both an adaptive model and the initial appearance anchor to reduce background drift. Lost tracking reports a zero-area `LOST` mask and triggers asynchronous re-grounding.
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

## Verify tracking on real annotated video

For a quantitative real-video check, download the DAVIS 2017 **TrainVal 480p images and annotations** from the [official DAVIS downloads page](https://davischallenge.org/davis2017/code.html) and extract the archive outside this Git repository. DAVIS provides frames and per-frame object masks; its benchmark page specifies 480p for official metrics. Run one sequence and one object id (the default is 1):

```powershell
candidate/vision/.venv/Scripts/python.exe candidate/vision/verify_davis.py `
  --davis-root C:/datasets/DAVIS `
  --sequence blackswan bear dog `
  --object-id 1 `
  --max-frames 120
```

Pass one or more sequence names after `--sequence`, or run the full extracted dataset with `--all-sequences`. Batch mode creates a folder per sequence and a `dataset_summary.json` with sequence-macro and frame-weighted IoU. Object id 1 is used in every sequence by default; change it with `--object-id` to select another annotation object. Set `--max-frames` to cap work per sequence.

The test derives an initial box from the first ground-truth mask, then lets the local tracker run without any further ground-truth hints. It reports per-frame and mean Intersection-over-Union (IoU), writes predicted masks, a CSV, and an annotated video under `out/davis_eval/`. This measures the visual tracker; it does not measure text understanding or the API grounder.

Observed comparison: across 14 varied sequences and 993 annotated frames, frame-weighted mean IoU increased from 0.360 to 0.439 after changing mask propagation. `car-turn` improved from 0.396 to 0.731; `flamingo` from 0.128 to 0.352; and `gold-fish` from 0.126 to 0.351. `bike-packing` and `bmx-trees` remain weak, so inspect those outputs before treating the tracker as robust. These are project-side IoU measurements, not the official combined DAVIS J&F score. The synthetic 640 x 480 benchmark measured 43 FPS after the change on this machine.

To test language-based object selection on a dataset designed for it, see [Refer-YouTube-VOS](https://youtube-vos.org/dataset/rvos/), which pairs video objects with natural-language expressions. Read the dataset's terms and download instructions before use. The current offline mock-box mode does not consume that dataset's expressions automatically.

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

## Open the tracker in a browser

Start the local web page from the repository root:

```powershell
candidate/vision/.venv/Scripts/python.exe candidate/vision/web_app.py
```

Open `http://127.0.0.1:8765` in a browser and allow camera access. **Manual selection** lets you drag a box around the object; it then tracks that object without an API key, but cannot automatically find it again after loss. Mock-box mode checks a fixed region, and API mode uses the values in `candidate/vision/.env` to understand the text prompt. The page has a re-check interval setting: lower values can correct drift sooner, but increase vision API requests. The server binds to this computer only. It returns annotated frames to the browser and does not make a public website.

For lower-resolution CPUs, `--scale 0.75` scales frames before processing. The output coordinates and boxes then refer to the processed resolution.
