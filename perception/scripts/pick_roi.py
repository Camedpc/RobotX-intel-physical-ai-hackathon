"""Click the table workspace on one frame and save it as a normalised polygon (roi.json).

Everything outside the polygon is ignored by the detector (the arm's base, the far edge, clutter
beyond the table). Use the saved file with:  track_demo.py ... --roi roi.json

  python scripts/pick_roi.py tests/fixtures/scene.webp --out roi.json
  sudo env PYTHONPATH=perception/src .venv/bin/python perception/scripts/pick_roi.py realsense --out roi.json

Keys: left click = add a point, u = undo, r = reset, Enter/Space = save, ESC = quit without saving.
Pick points around the area where bricks and bowls can be, in order around the outline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from perception.sources import exit_cleanly, open_source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="image path, video path, camera index, or realsense[:serial]")
    ap.add_argument("--out", type=Path, default=Path("roi.json"))
    args = ap.parse_args()

    with open_source(args.source, repeat=1) as src:
        frame = src.read()
    if frame is None:
        raise SystemExit("could not read a frame")
    img = frame.color
    h, w = img.shape[:2]
    pts: list[tuple[int, int]] = []

    def redraw() -> None:
        view = img.copy()
        if len(pts) >= 2:
            cv2.polylines(view, [np.array(pts, np.int32)], len(pts) >= 3, (0, 255, 0), 2)
        for p in pts:
            cv2.circle(view, p, 4, (0, 0, 255), -1)
        cv2.imshow("pick ROI (Enter saves)", view)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
            redraw()

    cv2.namedWindow("pick ROI (Enter saves)")
    cv2.setMouseCallback("pick ROI (Enter saves)", on_mouse)
    redraw()
    saved = False
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == 27:
            break
        if k in (ord("u"),) and pts:
            pts.pop()
            redraw()
        if k == ord("r"):
            pts.clear()
            redraw()
        if k in (13, 32) and len(pts) >= 3:
            args.out.write_text(json.dumps({"roi": [[round(x / w, 5), round(y / h, 5)] for x, y in pts]}, indent=1))
            print(f"saved {len(pts)} points to {args.out}")
            saved = True
            break
    cv2.destroyAllWindows()
    if args.source.startswith("realsense"):
        exit_cleanly(0 if saved else 1)


if __name__ == "__main__":
    main()
