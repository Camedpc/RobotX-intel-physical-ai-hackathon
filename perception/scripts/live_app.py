"""Live preview app: numbered cubes, click-to-select, ROI drawing, recording.

  sudo env PYTHONPATH=<repo>/perception/src <venv>/bin/python <repo>/perception/scripts/live_app.py

Toolbar (or the keyboard shortcut in brackets):
  Record [R]        save raw / tracked / masked videos to --out-dir (press again to stop)
  Draw ROI [O]      click the corners of the table area, Enter or right-click to finish
  Clear ROI         track the whole view again
  Calibrate [C]     learn permanent clutter + the table plane (arm parked, no hands in view)
  View [V]          Tracking / Masked / Split
  Mask [M]          grey or black out everything that is not selected
  Select none [X]   click a cube (or its number) or press 1-9 to select; selected cubes stay in colour
  Quit [Q]

Source defaults to the RealSense camera; a video file or camera index also works.
The ROI is saved to roi.json next to this package and loaded again on the next start.
"""

from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path

from perception.app import LiveApp, Worker
from perception.sources import exit_cleanly, open_source
from perception.tracking import ColorBlobConfig, ColorBlobDetector, SceneTracker

HERE = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default="realsense", help="realsense[:serial] (default), video path, or camera index")
    ap.add_argument("--roi", type=Path, default=HERE / "roi.json", help="where the ROI polygon is stored")
    ap.add_argument("--out-dir", type=Path, default=HERE / "recordings", help="where recordings are saved")
    ap.add_argument("--no-hackathon", action="store_true", help="do not use the hackathon colour preset")
    ap.add_argument("--max-width", type=int, default=1600, help="scale the window down to this width if wider")
    ap.add_argument("--mask", choices=["grey", "black"], default="grey", help="start with this mask mode")
    ap.add_argument("--width", type=int, default=1280, help="RealSense only")
    ap.add_argument("--height", type=int, default=720, help="RealSense only")
    ap.add_argument("--fps", type=int, default=30, help="RealSense only; also the recording frame rate")
    ap.add_argument("--no-reset", action="store_true", help="RealSense only: skip the hardware reset")
    ap.add_argument("--max-frames", type=int, default=None, help="stop after N frames (for testing)")
    args = ap.parse_args()

    detector = ColorBlobDetector(ColorBlobConfig() if args.no_hackathon else ColorBlobConfig.hackathon())
    tracker = SceneTracker(detector)
    worker = Worker(tracker)
    worker.start()
    app = LiveApp(tracker, detector, worker, roi_path=args.roi, out_dir=args.out_dir,
                  fps=args.fps, max_width=args.max_width, mask_mode=args.mask)
    rs_kwargs = dict(width=args.width, height=args.height, fps=args.fps, reset=not args.no_reset)
    try:
        with open_source(args.source, 1, **rs_kwargs) as src:
            app.run(islice(src, args.max_frames) if args.max_frames else src)
    finally:
        worker.stop()
    if args.source.startswith("realsense"):
        exit_cleanly(0)  # skip librealsense's crashy interpreter-shutdown teardown (the source is closed by now)


if __name__ == "__main__":
    main()
