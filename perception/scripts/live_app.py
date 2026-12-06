"""Live preview app: numbered cubes, click-to-select, ROI drawing, recording.

  sudo env PYTHONPATH=<repo>/perception/src <venv>/bin/python <repo>/perception/scripts/live_app.py

Toolbar (or the keyboard shortcut in brackets):
  Record [R]        save raw / tracked / masked videos to --out-dir (press again to stop)
  Draw ROI [O]      click the corners of the table area, Enter or right-click to finish
  Clear ROI         track the whole view again
  Calibrate [C]     learn permanent clutter + the table plane (arm parked, no hands in view)
  View [V]          Tracking / Masked / Split
  Mask [M]          grey or black out everything that is not selected
  Reset [X]         clear all focus / hidden marks
  Click an object   (or press 1-9 for a cube) cycles it: focus -> hidden -> normal. Focused objects are the only ones
                    in colour; a hidden object is greyed out but still tracked. Several at once is fine.
                    The choice is written to selection.json (--selection) for the VLA side.
  Colours [K]       panel listing every colour accepted as a cube: [-] [+] change its tolerance, [x] remove it
  Add colour [A]    click an object to learn its colour (warns about risky colours); saved to colours.json
  Camera [L]        lock the RealSense's exposure / gain / white balance (press again for auto)
  Quit [Q]

The top-right corner of the view counts the cubes left in the initial (lavender) plate (Calibrate [C] re-finds the plate), and
under it the cubes in the work area, the middle of the table: more than --max-cubes (1) shows a red STOP.

Source defaults to the RealSense camera; a video file or camera index also works.
The ROI is saved to roi.json next to this package and loaded again on the next start.
"""

from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path

from perception.app import LiveApp, Worker
from perception.plate import PlateConfig, PlateCounter
from perception.sources import exit_cleanly, open_source
from perception.workarea import WorkAreaConfig, WorkAreaCounter
from perception.tracking import ColorBlobConfig, ColorBlobDetector, SceneTracker, load_roi

HERE = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default="realsense", help="realsense[:serial] (default), video path, or camera index")
    ap.add_argument("--roi", type=Path, default=HERE / "roi.json", help="where the ROI polygon is stored")
    ap.add_argument("--selection", type=Path, default=HERE / "selection.json", help="where the focus / hidden choice is written for the VLA")
    ap.add_argument("--colours", type=Path, default=HERE / "colours.json", help="where the cube colour list is stored")
    ap.add_argument("--out-dir", type=Path, default=HERE / "recordings", help="where recordings are saved")
    ap.add_argument("--no-hackathon", action="store_true", help="do not use the hackathon colour preset")
    ap.add_argument("--max-width", type=int, default=1600, help="scale the window down to this width if wider")
    ap.add_argument("--mask", choices=["grey", "black"], default="grey", help="start with this mask mode")
    ap.add_argument("--paint", choices=["own", "standard"], default="own",
                    help="kept objects in their own colours, or standard ones (cubes green, bowls blue); P toggles it")
    ap.add_argument("--width", type=int, default=1280, help="RealSense only")
    ap.add_argument("--height", type=int, default=720, help="RealSense only")
    ap.add_argument("--fps", type=int, default=30, help="RealSense only; also the recording frame rate")
    ap.add_argument("--no-reset", action="store_true", help="RealSense only: skip the hardware reset")
    ap.add_argument("--lock-camera", action="store_true",
                    help="RealSense only: freeze exposure / gain / white balance at what the auto modes chose after ~1.5 s")
    ap.add_argument("--exposure", type=float, help="RealSense only: fixed exposure in microseconds (locks the camera)")
    ap.add_argument("--gain", type=float, help="RealSense only: fixed gain (locks the camera)")
    ap.add_argument("--white-balance", type=float, help="RealSense only: fixed white balance in Kelvin (locks the camera)")
    ap.add_argument("--no-plate", action="store_true", help="do not count the cubes left in the lavender plate")
    ap.add_argument("--plate-roi", type=Path, default=None,
                    help="JSON {\"roi\": [[x, y], ...]} (normalised) of the plate; default: find the lavender plate by colour")
    ap.add_argument("--no-work-area", action="store_true", help="do not count the cubes in the work area (middle of the table)")
    ap.add_argument("--work-area", type=Path, default=HERE / "work_area.json",
                    help='JSON {"roi": [[x, y], ...]} (normalised) of the work area; made with pick_roi.py --out work_area.json. '
                         "If the file does not exist a guess for a front camera view is used")
    ap.add_argument("--max-cubes", type=int, default=1, help="more cubes than this in the work area shows STOP (default 1)")
    ap.add_argument("--max-frames", type=int, default=None, help="stop after N frames (for testing)")
    args = ap.parse_args()

    detector = ColorBlobDetector(ColorBlobConfig() if args.no_hackathon else ColorBlobConfig.hackathon())
    tracker = SceneTracker(detector)
    worker = Worker(tracker)
    worker.start()
    plate = None
    if not args.no_plate:
        plate = PlateCounter(PlateConfig(plate_roi=load_roi(args.plate_roi) if args.plate_roi else None))
    work = None
    if not args.no_work_area:
        wcfg = WorkAreaConfig(max_cubes=args.max_cubes)
        if args.work_area.exists():
            wcfg.area = load_roi(args.work_area)
        work = WorkAreaCounter(wcfg)
    app = LiveApp(tracker, detector, worker, roi_path=args.roi, out_dir=args.out_dir,
                  fps=args.fps, max_width=args.max_width, mask_mode=args.mask, paint=args.paint, selection_path=args.selection,
                  colours_path=args.colours, plate_counter=plate, work_area_counter=work)
    rs_kwargs = dict(width=args.width, height=args.height, fps=args.fps, reset=not args.no_reset,
                     exposure_us=args.exposure, gain=args.gain, white_balance=args.white_balance,
                     lock_after_frames=int(1.5 * args.fps) if args.lock_camera else None)
    try:
        with open_source(args.source, 1, **rs_kwargs) as src:
            app.run(islice(src, args.max_frames) if args.max_frames else src)
    finally:
        worker.stop()
    if args.source.startswith("realsense"):
        exit_cleanly(0)  # skip librealsense's crashy interpreter-shutdown teardown (the source is closed by now)


if __name__ == "__main__":
    main()
