"""RealSense source, ported from the verified `scripts/camera_preview.py` / `camera_selftest.py`.

Yields `Frame(color=BGR uint8, depth=float32 metres aligned to color)`.
Nothing else in the package imports pyrealsense2; it is imported lazily here.

macOS workarounds carried over from the working scripts (D415, pyrealsense2-macosx 2.56.5):
  * must run as root - without it librealsense segfaults instead of raising, so we check first;
  * ONE long-lived `rs.context()` per process (temporary contexts race with the USB polling
    thread and segfault), created lazily and followed by a 1 s settle;
  * `hardware_reset()` before `pipeline.start()` clears "failed to set power state";
  * the first frames after a reset are slow: 15 s timeout for the first, 2 s afterwards;
  * the polling thread segfaults at normal interpreter shutdown: scripts that used a
    RealSenseSource must end with `exit_cleanly(code)` (flush + os._exit) after `close()`.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

from .base import Frame, FrameSource

_CTX = None  # module-level on purpose, see above


def _check_root() -> None:
    if sys.platform == "darwin" and os.geteuid() != 0:
        raise PermissionError(
            "macOS needs root for RealSense USB access (librealsense segfaults otherwise). "
            "Run with: sudo env PYTHONPATH=<repo>/perception/src <venv>/bin/python <script>"
        )


def _context(rs):
    global _CTX
    if _CTX is None:
        _CTX = rs.context()
        time.sleep(1)
    return _CTX


def exit_cleanly(code: int = 0) -> None:
    """End the process without librealsense's crashy interpreter-shutdown teardown (macOS)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


class RealSenseSource(FrameSource):
    """One physical camera. Create one instance per camera (give each its `serial`)."""

    def __init__(
        self,
        serial: str | None = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        with_depth: bool = True,
        reset: bool = True,
        first_frame_timeout_ms: int = 15000,
        frame_timeout_ms: int = 2000,
        max_consecutive_timeouts: int = 5,
        max_start_attempts: int = 3,
    ):
        _check_root()
        import pyrealsense2 as rs

        self._rs = rs
        self._pipe = None
        self._ctx = _context(rs)
        self._first_timeout, self._timeout = first_frame_timeout_ms, frame_timeout_ms
        self._max_timeouts = max_consecutive_timeouts
        self._with_depth = with_depth
        self._first, self._i = True, 0
        self.depth_scale: float | None = None

        devices = list(self._ctx.query_devices())
        if serial:
            devices = [d for d in devices if self._serial_of(d) == serial]
        if not devices:
            raise RuntimeError(
                f"No RealSense device found{f' with serial {serial}' if serial else ''}. "
                "Check sudo (macOS) and that the cable is USB 3."
            )
        self.serial = self._serial_of(devices[0])

        if reset:
            self._reset_device(settle_s=4)

        def make_config():
            cfg = rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            if with_depth:
                cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            return cfg

        # "failed to set power state" is intermittent on macOS right after (or without) a reset.
        # What cleared it in the working scripts: another hardware reset and a longer wait.
        for attempt in range(1, max_start_attempts + 1):
            pipe = rs.pipeline(self._ctx)
            try:
                profile = pipe.start(make_config())
                break
            except RuntimeError as e:
                if attempt == max_start_attempts:
                    raise RuntimeError(
                        f"Could not start camera {self.serial} after {attempt} attempts: {e}. Close "
                        "realsense-viewer / other scripts using it, unplug and replug the camera "
                        "(USB 3 cable), then try again."
                    ) from e
                print(f"RealSense start failed ({e}); resetting the camera and retrying "
                      f"({attempt}/{max_start_attempts - 1})...", flush=True)
                self._reset_device(settle_s=6)
        self._pipe = pipe
        self._align = rs.align(rs.stream.color) if with_depth else None  # depth onto color pixels
        if with_depth:
            self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

    def _serial_of(self, dev) -> str:
        return dev.get_info(self._rs.camera_info.serial_number)

    def _reset_device(self, settle_s: float) -> None:
        """Hardware reset of this camera; it re-enumerates, so wait for it to come back.

        Mirrors the verified scripts: sleep first (the old entry lingers for a moment), then poll the
        device count only (no get_info on a half-initialised device), then a final settle."""
        for dev in self._ctx.query_devices():
            if self._serial_of(dev) == self.serial:
                dev.hardware_reset()
                break
        time.sleep(settle_s)
        for _ in range(15):
            if len(list(self._ctx.query_devices())):
                break
            time.sleep(1)
        time.sleep(1)

    def read(self) -> Frame | None:
        """Next aligned frame. None after `max_consecutive_timeouts` timeouts in a row.

        Raises RuntimeError if the very first frame never arrives."""
        if self._pipe is None:
            return None
        timeouts = 0
        while True:
            ok, frames = self._pipe.try_wait_for_frames(self._first_timeout if self._first else self._timeout)
            if not ok:
                if self._first:
                    raise RuntimeError(f"No frames received within {self._first_timeout / 1000:.0f} s")
                timeouts += 1
                if timeouts >= self._max_timeouts:
                    return None
                continue
            self._first = False
            if self._align is not None:
                frames = self._align.process(frames)
            color = frames.get_color_frame()
            depth = frames.get_depth_frame() if self._with_depth else None
            if not color or (self._with_depth and not depth):
                continue
            idx, self._i = self._i, self._i + 1
            return Frame(
                color=np.asanyarray(color.get_data()).copy(),  # the SDK recycles its buffers
                depth=None if depth is None else np.asanyarray(depth.get_data()).astype(np.float32) * self.depth_scale,
                timestamp=frames.get_timestamp() / 1000.0,
                index=idx,
                source_id=self.serial,
            )

    def close(self) -> None:
        if self._pipe is not None:
            pipe, self._pipe = self._pipe, None
            pipe.stop()
