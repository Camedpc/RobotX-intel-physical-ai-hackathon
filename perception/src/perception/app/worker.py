"""Background tracker thread and calibration helper, shared by the demo scripts and the live app."""

from __future__ import annotations

import dataclasses
import threading
import time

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
    Hold `lock` around anything else that touches the tracker (calibrate, swap_ids...)."""

    def __init__(self, tracker: SceneTracker):
        super().__init__(daemon=True)
        self.tracker = tracker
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
            self._pending = (color, depth, t)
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
                color, depth, t = self._pending
                self._pending = None
            t0 = time.perf_counter()
            with self.lock:
                self.tracker.update(color, depth, t=t)
                snap = [dataclasses.replace(t) for t in self.tracker.tracks]
            dt = (time.perf_counter() - t0) * 1000
            self.snapshot = snap
            self.update_ms = dt if self.updates == 0 else 0.8 * self.update_ms + 0.2 * dt
            self.updates += 1
