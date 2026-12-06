# perception

Perception for the Intel Physical AI hackathon (SO-101 arm sorting coloured Duplo bricks into coloured bowls). A RealSense D415
(colour + depth) watches the table and the code turns each frame into:

1. **Persistent ids** for every cube and bowl - kept while an object is hidden, moved, lifted or carried; a new brick gets a new
   number, a brick that comes back gets its old one (`perception.tracking`).
2. **A masked feed for the VLA** - only the objects you choose are in colour, everything else is grey or black, and an object the VLA
   is handling never disappears from it. Click an object to focus it, click again to hide it (it stays tracked); the choice is also
   written to `selection.json`.

3. **Cubes left in the initial plate** - a count from the overhead camera (`perception.plate`, shown in the live app) that tells the
   policy whether to keep picking from the lavender plate or stop.
4. **Cubes in the work area** - a count for the middle of the table (`perception.workarea`, shown in the live app): more than one cube
   there is a stop signal for the manipulator.

It is built to keep working under the arm's shadow, lamp glare, a locked or drifting camera white balance, fast arm moves, and any camera
angle (including low and sideways views).

## Documentation

| Read this | For |
| --- | --- |
| **[docs/USAGE.md](docs/USAGE.md)** | install, start the app, first-time setup, controls, feeding the VLA, recording and analysing runs, using the library, troubleshooting |
| **[docs/ALGORITHM.md](docs/ALGORITHM.md)** | how it works: detection, calibration, identity tracking, the per-frame follower, the masked feed, what guards against what, settings, measured results, limits |
| **[docs/SAFETY.md](docs/SAFETY.md)** | the hand guard: stop the arm when a hand enters the workspace (YOLO hand model on OpenVINO, NPU/GPU/CPU) |
| [NOTES-footage-2026-12-05.md](NOTES-footage-2026-12-05.md) | the first footage analysis that started this work (historical) |

## Quick start

```bash
# tests, no camera needed (from this folder)
PYTHONPATH=src:tests python -m unittest discover -s tests

# live app on the RealSense (macOS needs root; `env` keeps PYTHONPATH through sudo)
sudo env PYTHONPATH=<repo>/perception/src <venv>/bin/python <repo>/perception/scripts/live_app.py --lock-camera
```

In the window: draw the ROI on the table (`O`), check the colours (`K`), press **Calibrate** (`C`) with the table clear, then work.
`R` records a run for later analysis (`scripts/analyze_recording.py`, `replay_recording.py`, `eval_recording.py`). Details in USAGE.md.

From Python:

```python
from perception.tracking import ColorBlobConfig, ColorBlobDetector, SceneTracker, FastLocator, render

tracker = SceneTracker(ColorBlobDetector(ColorBlobConfig.hackathon()))
follower = FastLocator()
tracker.calibrate(frame.color, frame.depth)                            # once, clear table
tracks = follower.refine(frame.color, tracker.update(frame.color, depth=frame.depth))
masked = render(frame.color, tracks, keep=["cube:3", "basket:1"], mode="grey")   # keep=None keeps everything
```

## Layout

```
perception/
  docs/                  USAGE.md, ALGORITHM.md
  scripts/               live_app.py (the app), track_demo.py, pick_roi.py, render_tracking_video.py,
                         count_plate.py, count_work_area.py, analyze_recording.py, replay_recording.py, eval_recording.py, camera_*.py
  src/perception/
    sources/             Frame sources: images, videos, webcams, RealSenseSource (incl. exposure / white-balance lock)
    tracking/            detector.py (colour blobs), tracker.py (identity), follow.py (per-frame outlines, re-acquire),
                         palette.py (colour list), selection.py, render.py (overlay + masked feed), table.py (depth plane),
                         fixtures.py (bowl pieces), occlusion.py, colour.py, types.py
    plate/               counter.py: PlateCounter, cubes left in the initial plate (docs/USAGE.md 8b)
    workarea/            counter.py: WorkAreaCounter, cubes in the middle of the table + stop signal (docs/USAGE.md 8c)
    pieces.py            shared: split cube-coloured pixels into one piece per cube
    app/                 live_app.py (window), worker.py (tracker thread), recorder.py, replay.py, analysis.py, evaluate.py
    antiglare/           dual-camera glare fusion (baseline, not part of the tracking pipeline)
    safety/              yolo_hand.py (YOLO hand model, OpenVINO), runner.py (background thread, fail-safe `safe` flag), hand_guard.py (optional colour check),
                         bricks.py (loose / out-of-reach brick alarms, see scripts/safety_check.py)
  models/                hand_yolov8n_ft2 (OpenVINO IR, see models/README.md);  training/hand_yolo/  how it was made
  tests/                 287 tests + fixtures (synthetic scenes, a real low-angle frame)
  roi.json, colours.json, selection.json   per-machine settings written by the app (not source)
```

## Status

Verified on two live recordings with depth (a high-angle one with auto exposure, and a low-angle / sideways one with the camera
locked), by replaying them through `scripts/eval_recording.py`; on the second, cubes detected rose from 82.9 % to 96.7 % and ids issued
after the first 5 s fell from 5 to 0. The numbers and what each change did are in ALGORITHM.md section 12. Known limits (cubes fully
inside a closed hand, bowls partly hidden behind similar-hue bricks in low views, ...) are in section 13.

Not built: streaming the masked feed as a virtual camera to Physical AI Studio, OpenVINO export, latency and power benchmarks, and the
dual-camera antiglare fusion beyond a baseline.
