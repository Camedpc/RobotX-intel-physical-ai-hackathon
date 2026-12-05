"""Background tracker thread and calibration helper, shared by the demo scripts and the live app."""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable

from perception.tracking import SceneTracker


def calibrate(tracker: SceneTracker, color, depth) -> str:
    """Calibrate with depth if possible, else colour only. Returns a message saying what was learned."""
    if depth is not None:
        try:
            tracker.calibrate(color, depth)
            return "Calibrated (colour + depth table plane)"
        except ValueError as e:  # e.g. not enough valid depth to fit the plane
            tracker.calibrate(color, None)
            return f"Calibrated colour-only ({e})"
    tracker.calibrate(color, None)
    return "Calibrated (colour only)"


class Worker(threading.Thread):
    """Runs tracker.update on the newest submitted frame; older unprocessed frames are dropped.

    `snapshot` is a list of shallow Track copies that is safe to draw from while the next update runs.
    Hold `lock` around anything else that touches the tracker (calibrate, swap_ids...).

    `on_update(t, depth, tracks, forgotten, captured_at, events=..., ms=..., lat_ms=...)`, if set, is called on this
    thread after every update (outside the lock) with the frame time, its depth, the snapshot, the keys
    forgotten in this update, the perf_counter moment the frame was captured, the tracker's decision
    events, the update time in ms and the latency (capture of the frame -> result published, ms). The live app
    uses it to log the session."""

    def __init__(self, tracker: SceneTracker, on_update: Callable | None = None):
        super().__init__(daemon=True)
        self.tracker = tracker
        self.on_update = on_update
        self.lock = threading.Lock()
        self._cv = threading.Condition()
        self._pending = None
        self._halt = False
        self.snapshot: list = []
        self.update_ms = 0.0
        self.updates = 0

    def submit(self, color, depth, t: float | None = None) -> None:
        """Queue the newest frame; `t` is its capture time in seconds (drives the 5 s forgetting)."""
        with self._cv:
            self._pending = (color, depth, t, time.perf_counter())
            self._cv.notify()

    def stop(self) -> None:
        with self._cv:
            self._halt = True
            self._cv.notify()
        self.join(timeout=2)

    def run(self) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._halt:
                    self._cv.wait()
                if self._halt:
                    return
                color, depth, t, captured_at = self._pending
                self._pending = None
            t0 = time.perf_counter()
            with self.lock:
                self.tracker.update(color, depth, t=t)
                snap = [dataclasses.replace(tr) for tr in self.tracker.tracks]
                forgotten = list(self.tracker.forgotten)
                events = list(self.tracker.events)
            dt = (time.perf_counter() - t0) * 1000
            self.snapshot = snap
            self.update_ms = dt if self.updates == 0 else 0.8 * self.update_ms + 0.2 * dt
            self.updates += 1
            if self.on_update is not None:
                lat = (time.perf_counter() - captured_at) * 1000  # frame captured -> its result published
                self.on_update(captured_at if t is None else t, depth, snap, forgotten, captured_at, events=events, ms=dt,
                               lat_ms=lat)
