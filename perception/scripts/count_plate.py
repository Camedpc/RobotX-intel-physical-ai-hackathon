"""How many cubes are left in the initial (lavender) plate? Command-line front end of perception.plate.PlateCounter.

  # an image, a video or the overhead RealSense; prints one line per second and the final answer
  python scripts/count_plate.py frame.jpg
  python scripts/count_plate.py clip.mp4 --show
  sudo env PYTHONPATH=<repo>/perception/src <venv>/bin/python scripts/count_plate.py realsense --seconds 3

Exit code (for shell scripts): 0 = at least one cube is left, 1 = the plate is empty, 2 = plate not found.
From Python: `from perception.plate import PlateCounter` (see docs/USAGE.md, "Cubes left in the plate").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from perception.plate import PlateConfig, PlateCounter, draw_plate
from perception.sources import exit_cleanly, open_source
from perception.tracking import load_roi


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default="realsense", help="realsense[:serial] (default), image, video file or camera index")
    ap.add_argument("--plate-roi", type=Path, help='JSON {"roi": [[x, y], ...]} (normalised) of the plate instead of finding it by colour')
    ap.add_argument("--seconds", type=float, default=2.0, help="live sources: how long to watch before answering (default 2)")
    ap.add_argument("--show", action="store_true", help="show the annotated frames in a window (q quits)")
    ap.add_argument("--save", type=Path, help="write the last annotated frame to this image file")
    ap.add_argument("--width", type=int, default=1280, help="RealSense only")
    ap.add_argument("--height", type=int, default=720, help="RealSense only")
    ap.add_argument("--fps", type=int, default=30, help="RealSense only")
    args = ap.parse_args()

    counter = PlateCounter(PlateConfig(plate_roi=load_roi(args.plate_roi) if args.plate_roi else None))
    live = args.source.startswith("realsense") or args.source.isdigit()
    res, last_print, t0 = None, -1.0, None
    with open_source(args.source, 15, width=args.width, height=args.height, fps=args.fps) as src:
        for frame in src:
            t0 = frame.timestamp if t0 is None else t0
            t = frame.timestamp - t0
            res = counter.update(frame.color, frame.depth)
            if int(t) != last_print:
                last_print = int(t)
                print(f"t={t:5.1f}s  {res.text}  (this frame: {res.raw_count}, arm covers {res.obstructed:.1%})")
            if args.show:
                cv2.imshow("plate", draw_plate(frame.color, res))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if live and t >= args.seconds and res.settled:
                break
            if args.save:
                cv2.imwrite(str(args.save), draw_plate(frame.color, res))
    if res is None:
        print("no frames", file=sys.stderr)
        return 2
    print(f"RESULT: {res.text}" + ("  [settled]" if res.settled else "  [not settled]"))
    code = 2 if not res.plate_found else 0 if res.has_cubes else 1
    if args.source.startswith("realsense"):
        exit_cleanly(code)  # skip librealsense's crashy interpreter-shutdown teardown
    return code


if __name__ == "__main__":
    sys.exit(main())
