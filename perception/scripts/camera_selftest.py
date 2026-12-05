"""Headless RealSense self-test: reset, stream N frames, report stats, save a snapshot.

    sudo .venv/bin/python perception/scripts/camera_selftest.py [--serial S] [--width W --height H --fps F]
        [--frames N] [--out DIR] [--no-reset]

Exits 0 when color+depth frames arrive, 1 otherwise. No window, no key presses.
"""
import argparse
import os
import sys
import time

if sys.platform == "darwin" and os.geteuid() != 0:
    sys.exit("Run with sudo (macOS needs root for RealSense USB access).")

import cv2
import numpy as np
import pyrealsense2 as rs

# One long-lived context (temporary ones race with the USB polling thread).
CTX = rs.context()
time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--out", default=".")
    ap.add_argument("--no-reset", action="store_true")
    args = ap.parse_args()

    devices = list(CTX.query_devices())
    if not devices:
        print("FAIL: no RealSense device found")
        return 1
    for d in devices:
        print("device:", d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number),
              "USB", d.get_info(rs.camera_info.usb_type_descriptor), flush=True)

    if not args.no_reset:
        for d in devices:
            if not args.serial or d.get_info(rs.camera_info.serial_number) == args.serial:
                d.hardware_reset()
        print("hardware reset sent", flush=True)
        time.sleep(5)
        for _ in range(15):
            if CTX.query_devices().size():
                break
            time.sleep(1)
        time.sleep(1)

    cfg = rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)

    pipe = rs.pipeline(CTX)
    try:
        pipe.start(cfg)
    except RuntimeError as e:
        print(f"FAIL: pipeline.start: {e}", flush=True)
        return 1

    got, t0, last = 0, None, None
    try:
        for _ in range(args.frames):
            frames = pipe.wait_for_frames(10000)
            c, dp = frames.get_color_frame(), frames.get_depth_frame()
            if not c or not dp:
                continue
            if t0 is None:
                t0 = time.time()
            got += 1
            last = (np.asanyarray(c.get_data()).copy(), np.asanyarray(dp.get_data()).copy())
    except RuntimeError as e:
        print(f"FAIL: while streaming: {e}", flush=True)
    finally:
        pipe.stop()

    if not got:
        print("FAIL: no frames received")
        return 1
    dt = max(time.time() - t0, 1e-6)
    color, depth = last
    valid = depth[depth > 0]
    print(f"OK: {got} frames, ~{(got - 1) / dt:.1f} fps, color {color.shape}, depth {depth.shape}")
    print(f"depth valid pixels: {100 * valid.size / depth.size:.1f}%"
          + (f", median {np.median(valid) * 0.001:.2f} m (assuming 1 mm units)" if valid.size else ""))
    os.makedirs(args.out, exist_ok=True)
    cv2.imwrite(os.path.join(args.out, "selftest_color.png"), color)
    vis = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=0.03), cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(args.out, "selftest_depth.png"), vis)
    print("snapshots saved to", os.path.abspath(args.out))
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # skip librealsense's crashy interpreter-shutdown teardown
