"""Replay a live recording through the tracker, frame by frame, exactly as it was run.

A recording made by the live app (see `recorder.py`) holds the camera video, the depth frames and one
log line per tracker update with the timestamp and the resulting tracks. `replay()` rebuilds the tracker
from the stored settings, calibrates it on the stored frame, feeds it the same frames (colour from the
raw video, depth from the PNGs) at the same timestamps, and reports

  * every decision event the tracker reports (new id, re-claimed id and why, state change, forgotten, bowl
    pieces merged, detections ignored), and
  * where the replay differs from what the live run showed.

Colour comes from the mp4 (lossy, and within one video frame of the instant the tracker saw), depth and
timestamps are exact, so tiny differences are possible; a large number of them means the tracker code
changed since the recording (the point of replaying: check a fix against the real moment it was made for).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path

import cv2

from perception.tracking import ColorBlobConfig, ColorBlobDetector, SceneTracker, TrackerConfig
from perception.tracking.tracker import ClassConfig

from .recorder import decode_depth, format_event
from .worker import calibrate


def recording_stem(path: str | Path) -> Path:
    """`rec_20261205_025415`, given any of its files (or the stem itself)."""
    p = Path(path)
    name = p.name
    for suffix in ("_raw.mp4", "_tracked.mp4", "_masked.mp4", "_tracks.jsonl", "_meta.json", "_depth"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return p.with_name(name.rstrip("_"))


def _from_dict(cls, data: dict):
    """Build a dataclass from stored settings, ignoring keys that no longer exist."""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


def build_tracker(meta: dict) -> SceneTracker:
    det = dict(meta.get("detector") or {})
    if det.get("cube_hues") is not None:
        det["cube_hues"] = tuple(tuple(h) for h in det["cube_hues"])
    if det.get("roi") is not None:
        det["roi"] = tuple(tuple(p) for p in det["roi"])
    trk = dict(meta.get("tracker") or {})
    for cls in ("cube", "basket"):
        if isinstance(trk.get(cls), dict):
            trk[cls] = _from_dict(ClassConfig, trk[cls])
    return SceneTracker(ColorBlobDetector(_from_dict(ColorBlobConfig, det)), _from_dict(TrackerConfig, trk))


@dataclass
class Replay:
    events: list[str] = field(default_factory=list)  # human-readable id events
    differences: list[str] = field(default_factory=list)  # where the replay disagrees with the live log
    updates: int = 0


def replay(path: str | Path, on_event: Callable[[str], None] | None = None) -> Replay:
    stem = recording_stem(path)
    side = lambda s: stem.with_name(f"{stem.name}_{s}")  # noqa: E731
    meta = json.loads(side("meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in side("tracks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    fps = float(meta["fps"])
    tracker = build_tracker(meta)

    cal = meta.get("calibration")
    if cal:
        color = cv2.imread(str(stem.parent / cal["color"]))
        depth = None
        if cal.get("depth"):
            depth = decode_depth(cv2.imread(str(stem.parent / cal["depth"]), cv2.IMREAD_UNCHANGED))
        calibrate(tracker, color, depth)  # falls back to colour-only like the live app did

    out = Replay()
    emit = lambda s: (out.events.append(s), on_event(s) if on_event else None)  # noqa: E731
    changes = sorted(meta.get("changes", []), key=lambda c: c["video_t"])  # cube_hues / roi changed mid-recording
    cfg = tracker.detector.cfg
    cap = cv2.VideoCapture(str(side("raw.mp4")))
    pos, frame = -1, None
    for row in rows:
        # the video frame whose time slot contains the moment the tracker's frame was captured
        while changes and changes[0]["video_t"] <= row["video_t"]:
            for key, value in changes.pop(0)["set"].items():
                if key == "cube_hues":
                    cfg.cube_hues = None if value is None else tuple(tuple(h) for h in value)
                elif key == "roi":
                    cfg.roi = None if value is None else tuple(tuple(pt) for pt in value)
        want = max(0, int(row["video_t"] * fps + 1e-3))
        while pos < want:  # sequential decode: seeking in an mp4 is slow and imprecise
            ok, img = cap.read()
            if not ok:
                break
            pos, frame = pos + 1, img
        if frame is None:
            break
        depth = None
        if row.get("depth"):
            png = cv2.imread(str(side("depth") / row["depth"]), cv2.IMREAD_UNCHANGED)
            depth = None if png is None else decode_depth(png)
        tracks = tracker.update(frame, depth=depth, t=row["t"])
        out.updates += 1
        for ev in tracker.events:  # the tracker explains each decision: NEW / RECLAIM / STATE / FORGOT / ABSORB / IGNORED
            emit(format_event(row["video_t"], ev["kind"], ev["key"], ev["info"]))
        cur = {tr.key: (tr.state.value, tr.container) for tr in tracks}
        live = {r["key"]: r["state"] for r in row["tracks"]}
        mine = {k: v[0] for k, v in cur.items()}
        if live != mine:
            out.differences.append(
                f"{row['video_t']:7.2f}s  live {sorted(live.items())}  vs  replay {sorted(mine.items())}"
            )
    cap.release()
    return out

