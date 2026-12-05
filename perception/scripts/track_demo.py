"""Run the tracker on an image / video / webcam / RealSense and show or save the debug + masked views.

  python scripts/track_demo.py tests/fixtures/scene.webp --keep cube:1 basket:1 --out /tmp/out
  python scripts/track_demo.py 0 --keep cube:2 --mode black --show
  # RealSense, LIVE (macOS needs sudo; `env` keeps PYTHONPATH through sudo):
  sudo env PYTHONPATH=perception/src .venv/bin/python perception/scripts/track_demo.py realsense \
      --hackathon --show --keep cube:4 basket:1
  ... realsense:<serial> to pick a camera, --no-reset to skip the hardware reset

Live mode (default for realsense / webcam with --show): the tracker runs on a worker thread and always
takes the NEWEST frame, so the camera view never stalls; the overlay uses the latest finished result
(about 11 Hz at 1280x720 on a laptop CPU). In the window:  c = calibrate on the current frame
(arm parked, no hands in view),  q = quit.

Recommended for the hackathon scene:  --hackathon [--roi roi.json]
  --hackathon  brick/bowl colour preset (red, blue, green bricks; orange, cyan, lavender bowls)
  --calibrate  also calibrate on the first frame (or just press c once the scene is clear)
  --roi        workspace polygon from scripts/pick_roi.py
"""

from __future__ import annotations

import argparse
import dataclasses
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from perception.sources import exit_cleanly, open_source
from perception.tracking import ColorBlobConfig, ColorBlobDetector, SceneTracker, draw_debug, load_roi, render


def label(img, text, org, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def calibrate(tracker: SceneTracker, color, depth) -> str:
    """Calibrate with depth if possible, else colour only. Returns what was learned."""
    if depth is not None:
        try:
            tracker.calibrate(color, depth)
            return "calibrated (colour + depth table plane)"
        except ValueError as e:  # e.g. not enough valid depth to fit the plane
            tracker.calibrate(color, None)
            return f"calibrated colour-only ({e})"
    tracker.calibrate(color, None)
    return "calibrated (colour only)"


class Worker(threading.Thread):
    """Runs tracker.update on the newest submitted frame; older unprocessed frames are dropped."""

    def __init__(self, tracker: SceneTracker):
        super().__init__(daemon=True)
        self.tracker = tracker
        self.lock = threading.Lock()  # guards the tracker (update vs calibrate)
        self._cv = threading.Condition()
        self._pending = None
        self._halt = False
        self.snapshot: list = []
        self.update_ms = 0.0
        self.updates = 0

    def submit(self, color, depth) -> None:
        with self._cv:
            self._pending = (color, depth)
            self._cv.notify()

    def stop(self) -> None:
        with self._cv:
            self._halt = True
            self._cv.notify()
        self.join(timeout=2)

    def run(self) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._halt:
                    self._cv.wait()
                if self._halt:
                    return
                color, depth = self._pending
                self._pending = None
            t0 = time.perf_counter()
            with self.lock:
                self.tracker.update(color, depth)
                snap = [dataclasses.replace(t) for t in self.tracker.tracks]  # shallow copies, safe to draw from
            dt = (time.perf_counter() - t0) * 1000
            self.snapshot = snap
            self.update_ms = dt if self.updates == 0 else 0.8 * self.update_ms + 0.2 * dt
            self.updates += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="image path, video path, camera index, or realsense[:serial]")
    ap.add_argument("--keep", nargs="*", default=None, help="ids to keep in colour, e.g. cube:1 basket:2 (default: all)")
    ap.add_argument("--mode", choices=["grey", "black"], default="grey")
    ap.add_argument("--repeat", type=int, default=10, help="frames to feed when source is a single image")
    ap.add_argument("--out", type=Path, help="directory to write debug.png and masked.png (last frame)")
    ap.add_argument("--show", action="store_true", help="live window (q to quit, c to calibrate)")
    ap.add_argument("--max-frames", type=int, default=None, help="stop after N frames (RealSense without --show: 90)")
    ap.add_argument("--step", type=int, default=1, help="synchronous mode only: track every Nth frame")
    ap.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=None,
                    help="worker-thread live mode (default: on for realsense/webcam with --show)")
    ap.add_argument("--crop", help="x0,y0,x1,y1 in source pixels")
    ap.add_argument("--width", type=int, default=1280, help="RealSense only")
    ap.add_argument("--height", type=int, default=720, help="RealSense only")
    ap.add_argument("--fps", type=int, default=30, help="RealSense only")
    ap.add_argument("--no-reset", action="store_true", help="RealSense only: skip the hardware reset")
    ap.add_argument("--hackathon", action="store_true", help="use the scene's brick-colour preset")
    ap.add_argument("--calibrate", action="store_true", help="calibrate on the first frame (arm parked, no hands)")
    ap.add_argument("--roi", type=Path, help="workspace polygon json from scripts/pick_roi.py")
    args = ap.parse_args()

    is_rs = args.source.startswith("realsense")
    live_source = is_rs or args.source.isdigit()
    realtime = args.realtime if args.realtime is not None else (live_source and args.show)
    max_frames = args.max_frames if args.max_frames is not None else (90 if is_rs and not args.show else None)
    rs_kwargs = dict(width=args.width, height=args.height, fps=args.fps, reset=not args.no_reset)
    x0, y0, x1, y1 = (int(v) for v in args.crop.split(",")) if args.crop else (0, 0, None, None)

    cfg = ColorBlobConfig.hackathon() if args.hackathon else ColorBlobConfig()
    if args.roi:
        cfg.roi = load_roi(args.roi)
    tracker = SceneTracker(ColorBlobDetector(cfg))
    worker = Worker(tracker) if realtime else None
    if worker:
        worker.start()

    tracks: list = []
    debug = masked = None
    note, note_until, last_t, disp_fps = "", 0.0, time.perf_counter(), 0.0
    with open_source(args.source, args.repeat, **rs_kwargs) as src:
        for n, frame in enumerate(src):
            color = frame.color[y0:y1, x0:x1]
            depth = None if frame.depth is None else frame.depth[y0:y1, x0:x1]
            if n == 0 and args.calibrate:
                note, note_until = calibrate(tracker, color, depth), time.time() + 4
            if worker:
                worker.submit(color, depth)
                tracks = worker.snapshot
            elif n % args.step == 0:
                tracks = tracker.update(color, depth)
            debug = draw_debug(color, tracks)
            masked = render(color, tracks, args.keep, args.mode)
            if args.show:
                now = time.perf_counter()
                disp_fps = 0.9 * disp_fps + 0.1 / max(now - last_t, 1e-6)
                last_t = now
                hud = f"display {disp_fps:4.1f} fps"
                if worker:
                    hud += f" | tracker {worker.update_ms:4.0f} ms ({1000 / max(worker.update_ms, 1):4.1f} Hz)"
                label(debug, hud + " | c=calibrate q=quit", (10, 24))
                if note and time.time() < note_until:
                    label(debug, note, (10, 50))
                cv2.imshow("tracker | masked", np.hstack([debug, masked]))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    with (worker.lock if worker else threading.Lock()):
                        note, note_until = calibrate(tracker, color, depth), time.time() + 4
                    print(note)
            if max_frames is not None and n + 1 >= max_frames:
                break
    if worker:
        worker.stop()
    cv2.destroyAllWindows()

    for t in tracker.tracks:
        print(f"{t.key:10s} {t.state.value:13s} hue={t.hue:5.1f} at=({t.centroid[0]:.0f},{t.centroid[1]:.0f}) container={t.container}")
    if worker:
        print(f"tracker: {worker.updates} updates, ~{worker.update_ms:.0f} ms each")
    if args.out and debug is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / "debug.png"), debug)
        cv2.imwrite(str(args.out / "masked.png"), masked)
        print(f"wrote {args.out}/debug.png and masked.png")
    if is_rs:
        exit_cleanly(0)  # skip librealsense's crashy interpreter-shutdown teardown (the source is closed by now)


if __name__ == "__main__":
    main()
