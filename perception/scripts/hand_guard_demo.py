"""Try the hand guard on a video / webcam / RealSense and see what it costs.

  python scripts/hand_guard_demo.py VIDEO.mp4                       # YOLO hand model (needs openvino); overlay window, q / ESC quits
  python scripts/hand_guard_demo.py VIDEO.mp4 --no-show             # headless: prints stops, device and the CPU bill
  python scripts/hand_guard_demo.py VIDEO.mp4 --device NPU          # force NPU / GPU / CPU (default: first that works)
  python scripts/hand_guard_demo.py VIDEO.mp4 --detector colour     # the older skin-colour check (optional extra)
  sudo env PYTHONPATH=perception/src .venv/bin/python perception/scripts/hand_guard_demo.py realsense --zone roi.json

--detector colour uses the first --calib-frames frames as the EMPTY scene (keep hands out of view while they are read);
the YOLO detector needs no calibration. The guard runs through GuardRunner exactly as it would beside the robot loop:
submit() never blocks, it is capped at --max-hz.
"""

from __future__ import annotations

import argparse
import time

import cv2

from perception.safety import GuardRunner, HandGuard, HandGuardConfig, YoloHandConfig, YoloHandGuard
from perception.sources import open_source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video path, camera index, or realsense[:serial]")
    ap.add_argument("--zone", help="normalised polygon json (same format as roi.json); default: whole frame")
    ap.add_argument("--detector", choices=("yolo", "colour"), default="yolo")
    ap.add_argument("--device", help="OpenVINO device for --detector yolo: NPU, GPU or CPU (default: first that works)")
    ap.add_argument("--calib-frames", type=int, default=15, help="colour detector only")
    ap.add_argument("--max-hz", type=float, default=10.0, help="guard rate cap; YOLO on CPU costs ~60 ms of CPU per frame, so keep it low there")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    if args.detector == "yolo":
        cfg = YoloHandConfig.with_zone_file(args.zone, device=args.device) if args.zone else YoloHandConfig(device=args.device)
        guard = YoloHandGuard(cfg)
        print(f"hand model on {guard.device}")
    else:
        cfg = HandGuardConfig.with_zone_file(args.zone) if args.zone else HandGuardConfig()
        guard = HandGuard(cfg)
    runner = GuardRunner(guard, on_stop=lambda r: print(f"  STOP  ({r})"), on_clear=lambda: print("  clear"),
                         max_hz=args.max_hz)
    runner.start()
    cpu0, wall0, n = time.process_time(), time.perf_counter(), 0
    with open_source(args.source, repeat=1) as src:
        for frame in src:
            runner.submit(frame.color, frame.timestamp)
            if n == 0 and args.detector == "colour":
                runner.calibrate(args.calib_frames, spacing_s=0.0)
            n += 1
            if not args.no_show:
                safe, why = runner.status()
                s, view = runner.state, frame.color.copy()
                for x, y, w, h, *_ in (s.boxes or ([s.bbox] if s.bbox else [])):
                    cv2.rectangle(view, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(view, "SAFE" if safe else f"STOP: {why}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (0, 160, 0) if safe else (0, 0, 255), 2)
                cv2.imshow("hand guard", view)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            if args.max_frames and n >= args.max_frames:
                break
            if args.source.endswith((".mp4", ".avi", ".mov")):
                time.sleep(max(0.0, 1 / 30 - 0.001))  # roughly real time, so max-hz and CPU numbers mean something
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    runner.stop()
    print(f"{n} frames in {wall:.1f}s; guard processed {runner.processed} (avg {runner.ms_avg:.2f} ms each)")
    print(f"process CPU incl. video decode + display: {100 * cpu / wall:.1f}% of one core")


if __name__ == "__main__":
    main()
