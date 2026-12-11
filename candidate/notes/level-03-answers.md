# Level 3 Engineering Answers

1. **Hybrid Architecture & Sampling Rate**: `VisionGrounder` submits semantic requests to a single background worker, and `process_frame` only polls for completed results. Across repeated 640×480 CPU runs, the loop measured 39.29–56.96 FPS; the latest run measured 56.96 FPS with 17.556 ms average and 21.464 ms p95 processing latency. Network latency is reported separately as `vlm_sync_age_ms`.

2. **Mask Image Processing**: Grounding initializes a pixel mask with GrabCut; each frame propagates it with sparse optical flow, applies morphological close/open, and retains the largest connected component. Centroid, tight pixel bounding box, PCA orientation, area, normalized coordinates, and velocity are calculated from that cleaned binary mask. A synthetic 27° rotated polygon matched centroid and pixel area exactly, with 0.467° orientation error.

3. **Failure & Re-Acquisition Handling**: The tracker rejects large shifts, weak optical-flow support, weak appearance matches, and empty masks. On loss it emits `LOST` with `area_px = 0`, starts a new grounding request asynchronously, and returns through `REACQUIRING` before `TRACKING`; the synthetic absent-and-returning sequence verified that transition.

4. **Live API Readiness**: Install `candidate/vision/requirements.txt`, set `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` in `candidate/vision/.env` (or the process environment), then run `runner.py` with `--prompt` and either `--video`, `--live camera`, or `--live frame_dir`. Offline testing uses `--mock-box` and requires no key. Long occlusions or a target visually indistinguishable from its background can still delay re-acquisition or produce a conservative `LOST` state.
