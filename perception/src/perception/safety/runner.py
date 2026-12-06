"""Background thread around HandGuard: the main loop only calls `submit(frame)` and reads `safe`.

Never blocks the caller, drops frames it has no time for (newest wins), and is capped at `max_hz` so it stays a
sliver of CPU. `safe` is computed when read, so a frozen camera, a hung thread or an exception all read as NOT safe.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from .hand_guard import GuardState, HandGuard


class GuardRunner(threading.Thread):
    def __init__(self, guard: HandGuard, on_stop: Callable[[str], None] | None = None,
                 on_clear: Callable[[], None] | None = None, max_hz: float = 20.0, stale_s: float = 0.5):
        super().__init__(daemon=True, name="hand-guard")
        self.guard, self.on_stop, self.on_clear = guard, on_stop, on_clear
        self.min_dt, self.stale_s = 1.0 / max_hz, stale_s
        self._cv = threading.Condition()
        self._pending = None
        self._halt = False
        self._calib_left = 0
        self._calib_frames: list = []
        self._calib_last = 0.0
        self._state = GuardState(True, "starting")
        self._error: str | None = None
        self._last_submit = 0.0  # perf_counter of the last frame received (0 = never)
        self._stopped_reported = True  # callbacks fire on edges; we start stopped
        self.processed = 0
        self.ms_avg = 0.0

    # -- consumer side ---------------------------------------------------------------------------------------------
    @property
    def state(self) -> GuardState:
        return self._state

    @property
    def safe(self) -> bool:
        """True only if frames are arriving, the detector is healthy, it is calibrated and no hand is in the zone."""
        return self.status()[0]

    def status(self) -> tuple[bool, str]:
        """(safe, reason). Evaluated now, so it also catches a thread that died or a camera that froze."""
        if self._error:
            return False, f"guard error: {self._error}"
        if not self._last_submit or time.perf_counter() - self._last_submit > self.stale_s:
            return False, "no frames"
        if self._calib_left > 0:
            return False, "calibrating"
        s = self._state
        return (not s.stop), s.reason

    def calibrate(self, n_frames: int = 15, spacing_s: float = 0.1) -> None:
        """Learn the empty scene from the next `n_frames` frames. The area must be clear; `safe` is False meanwhile."""
        with self._cv:
            self._calib_frames, self._calib_left, self._calib_last = [], max(3, n_frames), 0.0
            self._calib_spacing = spacing_s

    # -- producer side ---------------------------------------------------------------------------------------------
    def submit(self, color, t: float | None = None) -> None:
        now = time.perf_counter()
        with self._cv:
            self._last_submit = now
            self._pending = (color, now if t is None else t)
            self._cv.notify()

    def stop(self) -> None:
        with self._cv:
            self._halt = True
            self._cv.notify()
        self.join(timeout=2)

    # -- thread ----------------------------------------------------------------------------------------------------
    def run(self) -> None:
        next_ok = 0.0
        while True:
            with self._cv:
                while not self._halt:
                    now = time.perf_counter()
                    if self._pending is not None and now >= next_ok:
                        break
                    wait = self.stale_s / 2
                    if self._pending is not None:
                        wait = min(wait, next_ok - now)
                    self._cv.wait(timeout=max(wait, 0.001))
                    self._edge()  # a stale camera is reported even while no frame arrives
                if self._halt:
                    return
                color, t = self._pending
                self._pending = None
            next_ok = time.perf_counter() + self.min_dt
            try:
                if self._calib_left > 0:
                    self._collect(color)
                else:
                    self._state = self.guard.update(color, t)
                    self.processed += 1
                    self.ms_avg = self._state.ms if self.processed == 1 else 0.9 * self.ms_avg + 0.1 * self._state.ms
            except Exception as e:  # fail safe: a broken detector must stop the arm, not silently pass
                self._error = f"{type(e).__name__}: {e}"
            self._edge()

    def _collect(self, color) -> None:
        now = time.perf_counter()
        if now - self._calib_last < self._calib_spacing:
            return
        self._calib_last = now
        self._calib_frames.append(color)
        self._calib_left -= 1
        if self._calib_left == 0:
            frames, self._calib_frames = self._calib_frames, []
            self.guard.calibrate(frames)
            self._state = GuardState(False, "", calibrated=True)

    def _edge(self) -> None:
        safe, reason = self.status()
        if not safe and not self._stopped_reported:
            self._stopped_reported = True
            if self.on_stop:
                self.on_stop(reason)
        elif safe and self._stopped_reported:
            self._stopped_reported = False
            if self.on_clear:
                self.on_clear()
