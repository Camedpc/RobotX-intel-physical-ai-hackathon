"""Safety check on the overhead camera: alarm when more than 2 bricks are off the plates, or when a brick lies
outside the arm's working space. See perception/safety/bricks.py for how bricks and plates are judged.

  # Studio's overhead feed (/dev/video42), the annotated view in a browser at http://127.0.0.1:8767
  PYTHONPATH=perception/src .venv/bin/python perception/scripts/safety_check.py 42 --serve 8767
  # the RealSense itself, in a window
  PYTHONPATH=perception/src .venv/bin/python perception/scripts/safety_check.py realsense:<serial> --show
  # a recorded video, annotated into a file
  python scripts/safety_check.py overhead.mp4 --video checked.mp4

Draw the arm's working space (and, if needed, the table) on the live camera and pass it with --workspace:

  python scripts/pick_roi.py 42 --out workspace.json

Alarm changes are printed (one JSON line each with --json); the exit status is 2 when an alarm went on.
Keys in the window: q or ESC quits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from perception.safety import LIVE_APP_COLOURS, SafetyConfig, SafetyMonitor, SafetyStatus, ViewServer, draw
from perception.sources import exit_cleanly, open_source


class Reporter:
    """Prints alarms as they go on and off."""

    def __init__(self, source: str, as_json: bool) -> None:
        self.source, self.as_json = source, as_json
        self.raised: dict[str, str] = {}
        self.alarmed = False

    def update(self, status: SafetyStatus) -> None:
        for alarm in self.raised.keys() - status.alarms.keys():
            self._print(status.t, alarm, None)
        for alarm, message in status.alarms.items():
            if alarm not in self.raised:
                self._print(status.t, alarm, message)
                self.alarmed = True
        self.raised = dict(status.alarms)

    def _print(self, t: float, alarm: str, message: str | None) -> None:
        if self.as_json:
            line = {"source": self.source, "t": round(t, 2), "alarm": alarm, "on": message is not None, "message": message}
            print(json.dumps(line), flush=True)
        elif message is None:
            print(f"t={t:7.2f}s  cleared: {alarm}", flush=True)
        else:
            print(f"t={t:7.2f}s  ALERT {alarm}: {message}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="realsense[:serial], a camera index (42 = Studio's overhead feed), or a video file")
    ap.add_argument("--workspace", type=Path, help='the arm\'s working space, {"roi": [[x, y], ...]} normalised')
    ap.add_argument("--table", type=Path, help="where bricks can lie, same format (default: the whole table)")
    ap.add_argument("--colours", type=Path, default=LIVE_APP_COLOURS if LIVE_APP_COLOURS.exists() else None,
                    help="the live app's colour list (default: perception/colours.json); 'none' for the preset")
    ap.add_argument("--max-loose", type=int, default=2, help="bricks allowed off the plates (default 2)")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds a condition must last to alarm (default 1)")
    ap.add_argument("--show", action="store_true", help="show the annotated view in a window")
    ap.add_argument("--serve", type=int, metavar="PORT", help="serve the annotated view on http://127.0.0.1:PORT")
    ap.add_argument("--video", type=Path, help="write the annotated view to this MP4")
    ap.add_argument("--json", action="store_true", help="print alarm changes as JSON lines")
    ap.add_argument("--width", type=int, default=640, help="RealSense colour size (default 640x480, as recorded)")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args(argv)

    config = SafetyConfig(max_loose=args.max_loose, hold_s=args.hold)
    if args.workspace:
        config.workspace = SafetyConfig.load_polygon(args.workspace)
    if args.table:
        config.table = SafetyConfig.load_polygon(args.table)
    colours = None if args.colours is None or str(args.colours) == "none" else args.colours
    monitor = SafetyMonitor(config, colours)
    reporter = Reporter(args.source, args.json)
    server = ViewServer(args.serve) if args.serve else None
    if server:
        print(f"live view on http://127.0.0.1:{args.serve}", flush=True)
    writer = None
    realsense = args.source.startswith("realsense")
    kwargs = {"width": args.width, "height": args.height, "fps": args.fps} if realsense else {}
    try:
        with open_source(args.source, repeat=1, **kwargs) as source:
            start = None
            for count, frame in enumerate(source):
                start = frame.timestamp if start is None else start
                t = frame.timestamp - start if frame.timestamp else count / args.fps  # files may carry no timestamps
                status = monitor.step(frame.color, t)
                reporter.update(status)
                if not (args.show or args.serve or args.video):
                    continue
                view = draw(frame.color, status, monitor)
                if server:
                    server.publish(view, status)
                if args.video:
                    if writer is None:
                        args.video.parent.mkdir(parents=True, exist_ok=True)
                        size = (view.shape[1], view.shape[0])
                        writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter.fourcc(*"mp4v"), args.fps, size)
                    writer.write(view)
                if args.show:
                    cv2.imshow("safety check (overhead)", view)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if server:
            server.close()
        if args.show:
            cv2.destroyAllWindows()
    code = 2 if reporter.alarmed else 0
    if realsense:
        exit_cleanly(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
