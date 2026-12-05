"""List RealSense cameras and show a live color + depth preview.

macOS needs root for USB access, so run with the venv's python under sudo:

    sudo .venv/bin/python perception/scripts/camera_preview.py                 # first camera
    sudo .venv/bin/python perception/scripts/camera_preview.py --serial 1234   # a specific camera
    sudo .venv/bin/python perception/scripts/camera_preview.py --list          # just list devices

(Standalone, verified-working original. The library equivalent is
perception.sources.RealSenseSource, which uses the same sequence and workarounds.)

Press q or ESC in the preview window to quit.
"""
import argparse
import os
import sys
import time

# On macOS librealsense segfaults (instead of raising) when it can't open USB
# devices without root, so fail early with a readable message.
if sys.platform == "darwin" and os.geteuid() != 0:
    sys.exit(
        "Run this with sudo (macOS needs root for RealSense USB access):\n"
        f"    sudo {sys.executable} {' '.join(sys.argv)}"
    )

import cv2
import numpy as np
import pyrealsense2 as rs

# One long-lived context for the whole process. Creating and destroying
# temporary contexts races with librealsense's USB polling thread on macOS
# and segfaults intermittently.
CTX = rs.context()
time.sleep(1)


def list_devices():
    devices = list(CTX.query_devices())
    if not devices:
        print("No RealSense devices found. Run with sudo and check the USB 3 cable.")
        return []
    for i, d in enumerate(devices):
        info = lambda k: d.get_info(k) if d.supports(k) else "?"
        print(
            f"[{i}] {info(rs.camera_info.name)} | serial {info(rs.camera_info.serial_number)}"
            f" | fw {info(rs.camera_info.firmware_version)}"
            f" | USB {info(rs.camera_info.usb_type_descriptor)}"
        )
    return devices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", help="serial number of the camera to open")
    ap.add_argument("--list", action="store_true", help="list devices and exit")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-reset", action="store_true", help="skip the hardware reset")
    args = ap.parse_args()

    devices = list_devices()
    if args.list or not devices:
        return 0 if devices else 1

    if not args.no_reset:
        # Power-cycles the camera's firmware; clears a stuck "failed to set
        # power state" on macOS. The device re-enumerates, so wait for it.
        for d in devices:
            if not args.serial or d.get_info(rs.camera_info.serial_number) == args.serial:
                d.hardware_reset()
        print("Hardware reset sent, waiting for the camera to come back...")
        time.sleep(4)
        for _ in range(10):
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
        sys.exit(
            f"Could not start the camera: {e}\n"
            "Close realsense-viewer / other scripts using it, unplug and replug "
            "the camera, then try again."
        )
    align = rs.align(rs.stream.color)  # depth pixels line up with color pixels
    colorizer = rs.colorizer()
    print("Streaming. Press q / ESC in the window to quit.")

    try:
        first = True
        while True:
            # The first frames after a reset can take a long time to arrive.
            ok, frames = pipe.try_wait_for_frames(15000 if first else 2000)
            if not ok:
                if first:
                    print("No frames received within 15 s.")
                    break
                continue
            first = False
            frames = align.process(frames)
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color or not depth:
                continue
            color_img = np.asanyarray(color.get_data())
            depth_img = np.asanyarray(colorizer.colorize(depth).get_data())
            cv2.imshow("color | depth", np.hstack((color_img, depth_img)))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    code = main()
    # librealsense's USB polling thread segfaults during normal interpreter
    # shutdown on macOS; exit immediately after our cleanup to avoid the crash.
    sys.stdout.flush()
    os._exit(code)
