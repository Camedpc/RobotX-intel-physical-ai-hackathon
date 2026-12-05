"""Records the live session to three mp4 files at a constant frame rate.

  rec_<time>_raw.mp4      the camera colour stream, untouched
  rec_<time>_tracked.mp4  the overlay (numbered cubes, states, ROI)
  rec_<time>_masked.mp4   only the selected objects in colour (everything in colour if none selected)

The preview loop does not run at an exact rate, so frames are written against a wall clock: a slow
loop repeats the last frame to catch up, a fast one skips. The videos therefore play at real speed.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

NAMES = ("raw", "tracked", "masked")


class Recorder:
    def __init__(self, out_dir: str | Path, fps: float = 30.0):
        self.out_dir = Path(out_dir)
        self.fps = float(fps)
        self.paths: dict[str, Path] = {}
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._t0 = 0.0
        self._written = 0
        self.active = False

    def start(self, now: float | None = None) -> list[Path]:
        """Begin a recording. Files are created on the first frame (the size is only known then)."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.paths = {n: self.out_dir / f"rec_{stamp}_{n}.mp4" for n in NAMES}
        self._writers.clear()
        self._t0 = time.perf_counter() if now is None else now
        self._written = 0
        self.active = True
        return list(self.paths.values())

    def elapsed(self, now: float | None = None) -> float:
        return 0.0 if not self.active else (time.perf_counter() if now is None else now) - self._t0

    def write(self, raw: np.ndarray, tracked: np.ndarray, masked: np.ndarray, now: float | None = None) -> None:
        if not self.active:
            return
        now = time.perf_counter() if now is None else now
        due = int((now - self._t0) * self.fps) + 1
        n = min(due - self._written, int(2 * self.fps))  # never dump more than 2 s of repeats at once
        if n <= 0:
            return
        for name, img in zip(NAMES, (raw, tracked, masked)):
            w = self._writer(name, img)
            for _ in range(n):
                w.write(img)
        self._written += n

    def _writer(self, name: str, img: np.ndarray) -> cv2.VideoWriter:
        w = self._writers.get(name)
        if w is None:
            h, wd = img.shape[:2]
            w = cv2.VideoWriter(str(self.paths[name]), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (wd, h))
            if not w.isOpened():
                raise RuntimeError(f"cannot open video writer for {self.paths[name]}")
            self._writers[name] = w
        return w

    def stop(self) -> list[Path]:
        """Finish the recording; returns the files that were actually written."""
        for w in self._writers.values():
            w.release()
        saved = [self.paths[n] for n in NAMES if n in self._writers]
        self._writers.clear()
        self.active = False
        return saved
