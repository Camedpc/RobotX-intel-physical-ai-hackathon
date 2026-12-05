"""Records the live session: three mp4 videos plus everything needed to replay it exactly.

  rec_<time>_raw.mp4      the camera colour stream, untouched
  rec_<time>_tracked.mp4  the overlay (numbered cubes, states, ROI)
  rec_<time>_masked.mp4   only the selected objects in colour (everything in colour if none selected)

  rec_<time>_depth/NNNNNN.png   the depth frame the tracker was given for update N (16-bit PNG, millimetres,
                                0 = no data); written by a background thread so the display stays smooth
  rec_<time>_events.log         plain text, one line per decision: NEW / RECLAIM / STATE / FORGOT / ABSORB /
                                ABSORBED / IGNORED from the tracker, SELECT from the user, with the video time. Read this first
  rec_<time>_tracks.jsonl       one line per tracker update: camera time, video time, depth file, every track
  rec_<time>_meta.json          fps, frame size, ROI, tracker + detector settings, counters
  rec_<time>_calib_color.png / _calib_depth.png   the frame the tracker was last calibrated on (if any)

`perception.app.replay` feeds these back through the tracker (same frames, same timestamps, same
calibration), so a bad moment seen in the live video can be reproduced and debugged offline.

The preview loop does not run at an exact rate, so video frames are written against a wall clock: a slow
loop repeats the last frame to catch up, a fast one skips. The videos therefore play at real speed.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

NAMES = ("raw", "tracked", "masked")
DEPTH_SCALE = 1000.0  # PNG value = metres * DEPTH_SCALE (millimetres), 0 = no data


def encode_depth(depth_m: np.ndarray) -> np.ndarray:
    """float32 metres -> uint16 millimetres. NaN / negative / out-of-range become 0 ("no data")."""
    mm = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0) * DEPTH_SCALE
    return np.clip(np.rint(mm), 0, 65535).astype(np.uint16)


def decode_depth(png: np.ndarray) -> np.ndarray:
    return png.astype(np.float32) / DEPTH_SCALE


def format_event(video_t: float, kind: str, key: str, info: str = "") -> str:
    return f"{video_t:7.2f}s  {kind:8} {key:9} {info}".rstrip()


def track_row(t) -> dict:
    """One track as a JSON-able dict (what the replay compares against)."""
    return {
        "key": t.key,
        "state": t.state.value,
        "seen": bool(t.seen),
        "c": [round(float(t.centroid[0]), 1), round(float(t.centroid[1]), 1)],
        "area": int(t.area),
        "hue": round(float(t.hue), 1),
        "in": t.container,
        "amb": list(t.ambiguous_with),
    }


class Recorder:
    def __init__(self, out_dir: str | Path, fps: float = 30.0, max_pending_depth: int = 24):
        self.out_dir = Path(out_dir)
        self.fps = float(fps)
        self.paths: dict[str, Path] = {}
        self.extra_paths: list[Path] = []  # depth folder, track log, meta, calibration (after stop())
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._t0 = 0.0
        self._written = 0
        self.active = False
        # sidecar state
        self._stem: Path | None = None
        self._meta: dict = {}
        self._log = None
        self._events = None  # text events log
        self._log_lock = threading.Lock()
        self._depth_q: queue.Queue = queue.Queue(maxsize=max_pending_depth)
        self._depth_thread: threading.Thread | None = None
        self._updates = 0
        self._depth_saved = 0
        self._depth_dropped = 0
        self._size: tuple[int, int] | None = None
        self.stats: dict = {}  # extra numbers written into meta.json at stop (e.g. the follower's cost)

    # ---- lifecycle ----------------------------------------------------------

    def start(self, now: float | None = None, meta: dict | None = None, calibration=None) -> list[Path]:
        """Begin a recording. Videos are created on the first frame (the size is only known then).

        `meta`: JSON-able settings to store (tracker / detector config, ROI...). `calibration`: the
        (colour, depth) frame the tracker is currently calibrated on, saved so a replay can redo it."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self._stem = self.out_dir / f"rec_{stamp}"
        self.paths = {n: self.out_dir / f"rec_{stamp}_{n}.mp4" for n in NAMES}
        self._writers.clear()
        self._t0 = time.perf_counter() if now is None else now
        self._written = 0
        self._updates = self._depth_saved = self._depth_dropped = 0
        self._size = None
        self.extra_paths = []
        self._meta = {"fps": self.fps, "depth_scale": DEPTH_SCALE, "stamp": stamp, "calibration": None, **(meta or {})}
        self._log = open(self._side("tracks.jsonl"), "w", encoding="utf-8")
        self._events = open(self._side("events.log"), "w", encoding="utf-8")
        self._events.write(f"# {stamp}  video times in seconds; kinds: NEW RECLAIM STATE FORGOT ABSORB ABSORBED IGNORED SWAP SELECT COLOUR CAMERA DEPTH-OFF\n")
        self._depth_q = queue.Queue(maxsize=self._depth_q.maxsize)
        self._depth_thread = threading.Thread(target=self._depth_worker, daemon=True)
        self._depth_thread.start()
        if calibration is not None:
            self.save_calibration(*calibration)
        self.active = True
        self._write_meta()
        return list(self.paths.values())

    def stop(self) -> list[Path]:
        """Finish the recording; returns the video files that were actually written."""
        for w in self._writers.values():
            w.release()
        saved = [self.paths[n] for n in NAMES if n in self._writers]
        self._writers.clear()
        was_active, self.active = self.active, False
        if was_active:
            if self._depth_thread is not None:
                self._depth_q.put(None)  # sentinel: finish what is queued, then stop
                self._depth_thread.join(timeout=30)
                self._depth_thread = None
            with self._log_lock:
                for name in ("_log", "_events"):
                    f = getattr(self, name)
                    if f is not None:
                        f.close()
                        setattr(self, name, None)
            self._write_meta(final=True)
            self.extra_paths = [p for p in (self._side("events.log"), self._side("tracks.jsonl"), self._side("meta.json"), self._side("depth"),
                                            self._side("calib_color.png"), self._side("calib_depth.png")) if p.exists()]
        return saved

    # ---- videos -------------------------------------------------------------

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
        self._size = (raw.shape[1], raw.shape[0])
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

    # ---- depth, track log, calibration ---------------------------------------

    def log_update(self, t: float, depth: np.ndarray | None, tracks: Iterable, forgotten: Iterable[str] = (),
                   captured_at: float | None = None, events: Iterable[dict] = (), ms: float | None = None,
                   selection: dict | None = None, lat_ms: float | None = None) -> None:
        """Record one tracker update. `t` is the camera timestamp the tracker used; `captured_at` is the
        wall-clock (perf_counter) moment that frame was captured, which places it on the video timeline.
        `events` are the tracker's decisions for this update, `ms` how long it took, `selection` the
        user's focus / hidden sets. Safe to call from the tracker thread."""
        if not self.active:
            return
        n = self._updates
        self._updates += 1
        depth_name = None
        if depth is not None:
            name = f"{n:06d}.png"
            try:
                self._depth_q.put_nowait((name, encode_depth(depth)))
                depth_name = name
            except queue.Full:  # the disk cannot keep up: drop the depth, keep the log line
                self._depth_dropped += 1
        events = list(events)
        video_t = round(self.elapsed(captured_at), 4)
        row = {
            "n": n,
            "t": round(float(t), 4),
            "video_t": video_t,
            "depth": depth_name,
            "ms": None if ms is None else round(float(ms), 1),
            "lat_ms": None if lat_ms is None else round(float(lat_ms), 1),
            "tracks": [track_row(tr) for tr in tracks],
            "forgotten": list(forgotten),
            "events": events,
            "selection": selection,
        }
        with self._log_lock:
            if self._log is not None:
                self._log.write(json.dumps(row) + "\n")
                self._log.flush()
            if self._events is not None and events:
                for ev in events:
                    self._events.write(format_event(video_t, ev["kind"], ev["key"], ev["info"]) + "\n")
                self._events.flush()

    def log_config_change(self, setting: dict, now: float | None = None) -> None:
        """A detector setting changed mid-recording (cube_hues, roi): stored with its video time so the
        replay applies it at the same moment."""
        if not self.active:
            return
        self._meta.setdefault("changes", []).append({"video_t": round(self.elapsed(now), 4), "set": setting})
        self._write_meta()

    def log_event(self, kind: str, key: str, info: str = "", now: float | None = None) -> None:
        """A user action (e.g. SELECT) in the events log, placed on the video timeline."""
        if not self.active:
            return
        with self._log_lock:
            if self._events is not None:
                self._events.write(format_event(round(self.elapsed(now), 4), kind, key, info) + "\n")
                self._events.flush()

    def save_calibration(self, color: np.ndarray, depth: np.ndarray | None) -> None:
        """Store the frame the tracker was calibrated on (replaced if called again while recording)."""
        if self._stem is None:
            return
        cv2.imwrite(str(self._side("calib_color.png")), color)
        if depth is not None:
            cv2.imwrite(str(self._side("calib_depth.png")), encode_depth(depth))
        self._meta["calibration"] = {"color": self._side("calib_color.png").name,
                                     "depth": self._side("calib_depth.png").name if depth is not None else None,
                                     "at_video_t": round(self.elapsed(), 3) if self.active else 0.0}

    def _side(self, suffix: str) -> Path:
        assert self._stem is not None
        return self._stem.with_name(f"{self._stem.name}_{suffix}")

    def _depth_worker(self) -> None:
        folder = self._side("depth")
        folder.mkdir(exist_ok=True)
        while (item := self._depth_q.get()) is not None:
            name, png = item
            if cv2.imwrite(str(folder / name), png, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                self._depth_saved += 1

    def _write_meta(self, final: bool = False) -> None:
        meta = dict(self._meta)
        if final:
            meta.update(self.stats)
            meta.update({"size": list(self._size) if self._size else None, "video_frames": self._written,
                         "updates": self._updates, "depth_saved": self._depth_saved, "depth_dropped": self._depth_dropped})
        self._side("meta.json").write_text(json.dumps(meta, indent=1, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    if hasattr(o, "value"):  # enums
        return o.value
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")
