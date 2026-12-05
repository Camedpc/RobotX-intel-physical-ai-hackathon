"""Render an annotated video of the tracker: overlay | id-masked view, plus a per-track state timeline.

  python scripts/render_tracking_video.py clip.mov --crop 113,132,1392,851 --step 5 \
      --hackathon --calibrate --keep cube:4 basket:1 --out outputs/tracked.mp4

Left:   every track with its id and state (green visible, orange occluded, red moved/unseen,
        magenta held, cyan in basket); hidden tracks are drawn as a box at their remembered spot.
Right:  the same frame with only the --keep ids in colour, everything else grey (or black).
Bottom: one row per track over time, coloured by state, with a cursor at the current frame.

--step N processes every Nth source frame (the tracker's timing parameters were tuned at ~7 fps on
a 36 fps clip, i.e. --step 5). Output plays at real speed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from perception.tracking import (
    ColorBlobConfig, ColorBlobDetector, SceneTracker, TrackState, draw_debug, load_roi, render,
)

STATE_BGR = {
    TrackState.VISIBLE: (0, 200, 0),
    TrackState.OCCLUDED: (0, 165, 255),
    TrackState.MOVED_UNSEEN: (0, 0, 255),
    TrackState.HELD: (255, 0, 255),
    TrackState.IN_BASKET: (255, 200, 0),
}
ABSENT = (60, 60, 60)


def label(img, text, org, scale=0.55, colour=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def timeline_image(history: list[dict], keys: list[str], width: int, row_h: int = 22, left: int = 90):
    """Static timeline (rows = tracks, columns = processed frames). Returns (image, x-position per frame)."""
    n = len(history)
    h = row_h * len(keys) + 30
    img = np.full((h, width, 3), 30, np.uint8)
    plot_w = width - left - 10
    xs = [left + int(i * plot_w / n) for i in range(n + 1)]
    for r, k in enumerate(keys):
        y0 = 4 + r * row_h
        label(img, k, (6, y0 + row_h - 7), 0.5)
        for i in range(n):
            st = history[i].get(k)
            col = STATE_BGR[st] if st is not None else ABSENT
            cv2.rectangle(img, (xs[i], y0), (xs[i + 1], y0 + row_h - 3), col, -1)
    # legend
    x = left
    for st, col in STATE_BGR.items():
        cv2.rectangle(img, (x, h - 22), (x + 14, h - 8), col, -1)
        label(img, st.value, (x + 20, h - 9), 0.45)
        x += 150
    return img, xs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/tracked.mp4"))
    ap.add_argument("--crop", help="x0,y0,x1,y1 in source pixels (e.g. to cut a screen recording)")
    ap.add_argument("--step", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--scale", type=float, default=0.6, help="output scale")
    ap.add_argument("--keep", nargs="*", default=None, help="ids kept in colour in the right panel (default: all)")
    ap.add_argument("--mode", choices=["grey", "black"], default="grey")
    ap.add_argument("--hackathon", action="store_true")
    ap.add_argument("--calibrate", action="store_true", help="calibrate on the first processed frame")
    ap.add_argument("--roi", type=Path)
    ap.add_argument("--timeline-png", type=Path, help="also write the full timeline as an image")
    args = ap.parse_args()

    cfg = ColorBlobConfig.hackathon() if args.hackathon else ColorBlobConfig()
    if args.roi:
        cfg.roi = load_roi(args.roi)
    tracker = SceneTracker(ColorBlobDetector(cfg))

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    x0, y0, x1, y1 = (int(v) for v in args.crop.split(",")) if args.crop else (0, 0, None, None)

    panels, history, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.step == 0:
            img = frame[y0:y1, x0:x1]
            if not panels and args.calibrate:
                tracker.calibrate(img)
            tracks = tracker.update(img, t=i / fps)  # video time, so "hidden for 5 s" means 5 s of video
            left = draw_debug(img, tracks)
            right = render(img, tracks, args.keep, args.mode)
            label(left, f"t={i / fps:5.1f}s  tracks: {sum(t.seen for t in tracks)} seen / {len(tracks)}", (10, 24), 0.65)
            label(right, "kept: " + (" ".join(args.keep) if args.keep else "all"), (10, 24), 0.65)
            both = np.hstack([left, right])
            panels.append(cv2.resize(both, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA))
            history.append({t.key: t.state for t in tracker.tracks})
        i += 1
    cap.release()
    if not panels:
        raise SystemExit("no frames processed")

    keys = sorted({k for rec in history for k in rec}, key=lambda k: (k.split(":")[0] != "basket", int(k.split(":")[1])))
    width = panels[0].shape[1]
    tl, xs = timeline_image(history, keys, width)
    if args.timeline_png:
        args.timeline_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.timeline_png), tl)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    h = panels[0].shape[0] + tl.shape[0]
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps / args.step, (width, h))
    for n, p in enumerate(panels):
        strip = tl.copy()
        cv2.line(strip, (xs[n], 0), (xs[n], strip.shape[0] - 28), (255, 255, 255), 2)
        writer.write(np.vstack([p, strip]))
    writer.release()
    print(f"wrote {args.out}  ({len(panels)} frames, {width}x{h}, {fps / args.step:.1f} fps)")


if __name__ == "__main__":
    main()
