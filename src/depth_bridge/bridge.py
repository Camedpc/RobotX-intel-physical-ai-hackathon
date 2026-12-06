"""RealSense colour + depth -> virtual USB cameras, so Physical AI Studio records depth like any camera.

librealsense locks every video node of a camera while it streams, so Studio cannot open a D415's colour
node while this bridge reads its depth. The bridge therefore streams both colour and depth from each D415
and republishes them on v4l2loopback devices that Studio records as ordinary USB cameras:

    overhead_rgb   (/dev/video42)  colour, as before
    overhead_depth (/dev/video40)  depth aligned to the colour image, colourised
    side_rgb       (/dev/video43)
    side_depth     (/dev/video41)

Depth is aligned to the colour camera (same viewpoint, pixel for pixel) and colourised with
``src/sim/depth_color.colorize`` using that camera's near/far from src/sim/layout.yaml, so real and
simulated depth images look the same. Colour and depth come from the same frameset, so they stay in sync.

Run (after ./setup_loopback.sh, see README.md):
    uv run bridge.py
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
import yaml
from linuxpy.video.device import BufferType, Device, PixelFormat

SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM_DIR))
from depth_color import colorize  # noqa: E402  (shared with the simulator on purpose)

WIDTH, HEIGHT, FPS = 640, 480, 30

# Which physical camera is which, by librealsense serial number (printed on `rs-enumerate-devices` and in
# the error below). Serials survive replugging into other USB ports.
DEFAULT_SERIALS = {"overhead": "348322060655", "side": "243622061121"}
# Loopback device numbers: (depth, rgb). Must match setup_loopback.sh.
DEFAULT_LOOPBACK = {"overhead": (40, 42), "side": (41, 43)}


def find_device(serial: str) -> rs.device:
    devs = rs.context().query_devices()
    for dev in devs:
        if dev.get_info(rs.camera_info.serial_number) == serial:
            return dev
    found = [d.get_info(rs.camera_info.serial_number) for d in devs]
    raise SystemExit(f"No RealSense with serial {serial}. Connected serials: {found}")


def open_loopback(nr: int) -> Device:
    dev = Device.from_id(nr)
    dev.open()
    dev.set_format(BufferType.VIDEO_OUTPUT, WIDTH, HEIGHT, PixelFormat.YUYV)
    return dev


def rgb_to_yuyv(rgb: np.ndarray) -> bytes:
    yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV)
    y, u, v = yuv[..., 0], yuv[..., 1], yuv[..., 2]
    out = np.empty((rgb.shape[0], rgb.shape[1] * 2), dtype=np.uint8)
    out[:, 0::2] = y
    out[:, 1::4] = ((u[:, 0::2].astype(np.uint16) + u[:, 1::2]) // 2).astype(np.uint8)
    out[:, 3::4] = ((v[:, 0::2].astype(np.uint16) + v[:, 1::2]) // 2).astype(np.uint8)
    return out.tobytes()


def yuyv_to_rgb(buf: bytes) -> np.ndarray:
    return cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(HEIGHT, WIDTH, 2), cv2.COLOR_YUV2RGB_YUYV)


def _red_border(rgb: np.ndarray, w: int = 12) -> np.ndarray:
    out = rgb.copy()
    out[:w], out[-w:], out[:, :w], out[:, -w:] = (255, 0, 0), (255, 0, 0), (255, 0, 0), (255, 0, 0)
    return out


class CameraBridge(threading.Thread):
    """One D415: colour + aligned, colourised depth to two loopback devices, in its own thread."""

    def __init__(self, name: str, cam_cfg: dict, serial: str, loops: tuple[int, int], preview: bool) -> None:
        super().__init__(name=name, daemon=True)
        self.cam = name
        self.preview = preview
        self.stop_event = threading.Event()
        self.frames = 0
        self.reconnects = 0
        self.error: BaseException | None = None
        self.serial = serial

        d = cam_cfg["depth"]
        self.near, self.far = float(d["near"]), float(d["far"])
        self.pipe: rs.pipeline | None = None
        self.align = rs.align(rs.stream.color)
        port = self._start()

        depth_nr, rgb_nr = loops
        self.out_depth = None if preview else open_loopback(depth_nr)
        self.out_rgb = None if preview else open_loopback(rgb_nr)
        print(f"{name}: D415 {serial} on {port} -> /dev/video{rgb_nr} {name}_rgb, "
              f"/dev/video{depth_nr} {name}_depth (range {self.near}-{self.far} m)", flush=True)

    def _start(self) -> str:
        port = find_device(self.serial).get_info(rs.camera_info.physical_port).split("/")[-4]
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
        cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        return port

    def _stop_pipe(self) -> None:
        if self.pipe is not None:
            try:
                self.pipe.stop()
            except RuntimeError:  # already stopped / device gone
                pass
            self.pipe = None

    def grab(self) -> tuple[np.ndarray, np.ndarray]:
        fs = self.align.process(self.pipe.wait_for_frames(2000))
        rgb = np.asanyarray(fs.get_color_frame().get_data())
        depth_m = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * self.scale
        return rgb, colorize(depth_m, self.near, self.far)

    def run(self) -> None:
        # A D415 that drops off USB must never leave the loopback devices unfed: Studio's camera query
        # then hangs and eats memory. So on any camera error keep repeating the last frames at ~30 fps
        # (with a red border so it's visible) while reconnecting in the background.
        last = None
        try:
            while not self.stop_event.is_set():
                try:
                    rgb, depth_rgb = self.grab()
                    last = (rgb_to_yuyv(rgb), rgb_to_yuyv(depth_rgb))
                    self.out_rgb.write(last[0])
                    self.out_depth.write(last[1])
                    self.frames += 1
                except RuntimeError as e:
                    print(f"{self.cam}: camera error ({e}); reconnecting, holding last frame", flush=True)
                    self._reconnect(last)
        except BaseException as e:  # surface unexpected errors in the main thread
            self.error = e

    def _reconnect(self, last: tuple[bytes, bytes] | None) -> None:
        self._stop_pipe()
        if last is None:
            black = rgb_to_yuyv(np.zeros((HEIGHT, WIDTH, 3), np.uint8))
            last = (black, black)
        held = [rgb_to_yuyv(_red_border(yuyv_to_rgb(b))) for b in last]
        next_try = 0.0
        while not self.stop_event.is_set():
            self.out_rgb.write(held[0])
            self.out_depth.write(held[1])
            if time.monotonic() >= next_try:
                try:
                    port = self._start()
                    self.reconnects += 1
                    print(f"{self.cam}: reconnected on {port}", flush=True)
                    return
                except (RuntimeError, SystemExit) as e:
                    self._stop_pipe()
                    next_try = time.monotonic() + 2
                    print(f"{self.cam}: still waiting for D415 {self.serial} ({e})", flush=True)
            time.sleep(1 / FPS)

    def close(self) -> None:
        self._stop_pipe()
        for out in (self.out_rgb, self.out_depth):
            if out is not None:
                out.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layout", type=Path, default=SIM_DIR / "layout.yaml")
    ap.add_argument("--serial", action="append", default=[], metavar="NAME=SERIAL", help="e.g. overhead=348322060655")
    ap.add_argument("--preview", action="store_true", help="save PNGs per camera to ./preview and exit")
    args = ap.parse_args()

    serials = DEFAULT_SERIALS | dict(a.split("=", 1) for a in args.serial)
    layout = yaml.safe_load(args.layout.read_text())
    cams = {n: c for n, c in layout["cameras"].items() if "depth" in c and n in serials}
    bridges = [CameraBridge(n, c, serials[n], DEFAULT_LOOPBACK[n], args.preview) for n, c in cams.items()]

    try:
        if args.preview:
            Path("preview").mkdir(exist_ok=True)
            for b in bridges:
                for _ in range(15):  # let auto-exposure settle
                    rgb, depth_rgb = b.grab()
                cv2.imwrite(f"preview/{b.cam}_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(f"preview/{b.cam}_depth.png", cv2.cvtColor(depth_rgb, cv2.COLOR_RGB2BGR))
            print("wrote preview/*.png")
            return

        stop = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        for b in bridges:
            b.start()
        t0 = time.monotonic()
        while not stop.wait(10):
            dead = [b for b in bridges if not b.is_alive()]
            if dead:
                raise SystemExit(f"{dead[0].cam} stopped: {dead[0].error!r}")
            dt = time.monotonic() - t0
            print("  ".join(f"{b.cam} {b.frames / dt:.1f} fps" + (f" ({b.reconnects} reconnects)" if b.reconnects else "") for b in bridges), flush=True)
    finally:
        for b in bridges:
            b.stop_event.set()
        for b in bridges:
            if b.is_alive():
                b.join(timeout=3)
            b.close()


if __name__ == "__main__":
    main()
