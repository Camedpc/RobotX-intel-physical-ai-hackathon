"""How many cubes are in the work area (the middle of the table)? Several of them means the manipulator should stop.

  python scripts/count_work_area.py frame.jpg
  python scripts/count_work_area.py clip.mp4 --work-area work_area.json --show
  sudo env PYTHONPATH=<repo>/perception/src <venv>/bin/python scripts/count_work_area.py realsense --seconds 2

The area is a polygon: make it with `python scripts/pick_roi.py <source> --out work_area.json` (click around the middle of
the table where the robot works). Without a file a guess for a front camera view is used.

Exit code (for shell scripts): 0 = at most --max-cubes (default 1) cubes in the area, 1 = too many (stop), 2 = no frames.
From Python: `from perception.workarea import WorkAreaCounter` (see docs/USAGE.md, "Cubes in the work area").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from perception.sources import exit_cleanly, open_source
from perception.tracking import load_roi
from perception.workarea import WorkAreaConfig, WorkAreaCounter, draw_work_area


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default="realsense", help="realsense[:serial] (default), image, video file or camera index")
    ap.add_argument("--work-area", type=Path, help='JSON {"roi": [[x, y], ...]} (normalised) of the work area')
    ap.add_argument("--max-cubes", type=int, default=1, help="more than this many cubes in the area is too many (default 1)")
    ap.add_argument("--seconds", type=float, default=2.0, help="live sources: how long to watch before answering (default 2)")
    ap.add_argument("--show", action="store_true", help="show the annotated frames in a window (q quits)")
    ap.add_argument("--save", type=Path, help="write the last annotated frame to this image file")
    ap.add_argument("--width", type=int, default=1280, help="RealSense only")
    ap.add_argument("--height", type=int, default=720, help="RealSense only")
    ap.add_argument("--fps", type=int, default=30, help="RealSense only")
    args = ap.parse_args()

    cfg = WorkAreaConfig(max_cubes=args.max_cubes)
    if args.work_area:
        cfg.area = load_roi(args.work_area)
    counter = WorkAreaCounter(cfg)
    live = args.source.startswith("realsense") or args.source.isdigit()
    res, last_print, t0, last_frame = None, -1.0, None, None
    with open_source(args.source, 15, width=args.width, height=args.height, fps=args.fps) as src:
        for frame in src:
            t0 = frame.timestamp if t0 is None else t0
            t = frame.timestamp - t0
            res, last_frame = counter.update(frame.color), frame.color
            if int(t) != last_print:
                last_print = int(t)
                print(f"t={t:5.1f}s  {res.text}  (this frame: {res.raw_count})")
            if args.show:
                cv2.imshow("work area", draw_work_area(frame.color, res))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if live and t >= args.seconds:
                break
    if res is None:
        print("no frames", file=sys.stderr)
        return 2
    if args.save:
        cv2.imwrite(str(args.save), draw_work_area(last_frame, res))
    print(f"RESULT: {res.text}")
    code = 1 if res.too_many else 0
    if args.source.startswith("realsense"):
        exit_cleanly(code)  # skip librealsense's crashy interpreter-shutdown teardown
    return code


if __name__ == "__main__":
    sys.exit(main())
