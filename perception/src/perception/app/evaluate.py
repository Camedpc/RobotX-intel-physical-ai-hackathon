"""Reliability numbers for a recording, to judge a change to the detector or tracker on real data.

  python scripts/eval_recording.py recordings/rec_20261205_043242
  python scripts/eval_recording.py recordings/rec_... --baseline dark_known=false,fill_holes=false

Replays the recording (same frames, depth, calibration and timestamps as the live run, see replay.py) and counts:

  dropouts       updates where a cube that stands still was not detected although it is there (the tracker still
                 calls it VISIBLE: nothing covers it, it did not move). These are what shadows and glare cause.
  detected       share of cube-updates in which the cube was detected
  new / forgot   ids issued after the start / forgotten (id churn)
  state changes  per cube (flapping)
  tracker ms     mean update time

By default the detector and tracker use TODAY's default settings (only the scene-specific ROI and colour list come
from the recording), so the numbers judge the current code. `--stored` uses the settings stored in the recording
instead, which reproduces the live run exactly (what replay_recording.py does).

`--baseline k=v,...` runs the same recording a second time with those detector settings overridden and prints
both side by side, so "was it better before" is one command.
"""

from __future__ import annotations

import json
import time
from dataclasses import fields
from pathlib import Path

import cv2

from .recorder import decode_depth
from .replay import build_tracker, recording_stem
from .worker import calibrate


def _coerce(old, text: str):
    if isinstance(old, bool):
        return text.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(old, int):
        return int(float(text))
    if isinstance(old, float):
        return float(text)
    return None if text.strip().lower() in ("none", "null") else float(text) if text.replace(".", "", 1).isdigit() else text


def parse_overrides(spec: str | None) -> dict:
    """"min_value=40,fill_holes=false" -> {"min_value": "40", "fill_holes": "false"} (coerced when applied)."""
    out = {}
    for part in filter(None, (spec or "").split(",")):
        k, _, v = part.partition("=")
        out[k.strip()] = v.strip()
    return out


def evaluate(path: str | Path, detector: dict | None = None, tracker: dict | None = None, limit_s: float | None = None,
             stored: bool = False, adapt: bool = True) -> dict:
    stem = recording_stem(path)
    side = lambda s: stem.with_name(f"{stem.name}_{s}")  # noqa: E731
    meta = json.loads(side("meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in side("tracks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tr = build_tracker(meta)
    if not stored:  # judge today's defaults; keep only what belongs to the scene
        scene = {"roi": tr.detector.cfg.roi, "cube_hues": tr.detector.cfg.cube_hues}
        tr.detector.cfg = type(tr.detector.cfg)(**scene)
        tr.cfg = type(tr.cfg)()
    for target, overrides in ((tr.detector.cfg, detector), (tr.cfg, tracker)):
        names = {f.name for f in fields(target)}
        for k, v in (overrides or {}).items():
            if k not in names:
                raise KeyError(f"no such setting: {k}")
            setattr(target, k, _coerce(getattr(target, k), v) if isinstance(v, str) else v)
    cal = meta.get("calibration")
    if cal:
        color = cv2.imread(str(stem.parent / cal["color"]))
        depth = decode_depth(cv2.imread(str(stem.parent / cal["depth"]), cv2.IMREAD_UNCHANGED)) if cal.get("depth") else None
        calibrate(tr, color, depth)
        if adapt and tr.detector.cfg.cube_hues:  # what Calibrate does in the live app: re-centre the colours on the bricks seen
            from perception.tracking import ObjectClass, Palette

            cfg = tr.detector.cfg
            pal, listed = Palette.from_cube_hues(cfg.cube_hues), cfg.cube_hues
            cfg.cube_hues = None
            blobs = [(d.hue, d.area) for d in tr.detector.detect(color).detections if d.cls is ObjectClass.CUBE]
            cfg.cube_hues = listed
            names = pal.names()
            moved = pal.recentre(blobs)
            cfg.cube_hues = pal.cube_hues()
            shifted = ", ".join(f"{names[i]} {oh:.0f}+-{ot:.0f}->{nh:.0f}+-{nt:.0f}" for i, oh, ot, nh, nt in moved)
    fps = float(meta["fps"])
    cap = cv2.VideoCapture(str(side("raw.mp4")))
    pos, frame = -1, None
    m = {"recentred": locals().get("shifted", ""), "updates": 0, "cube_updates": 0, "detected": 0, "dropouts": 0, "new": 0, "forgot": 0, "state_changes": 0, "ms": []}
    for row in rows:
        if limit_s is not None and row["video_t"] > limit_s:
            break
        want = max(0, int(row["video_t"] * fps + 1e-3))
        while pos < want:
            ok, img = cap.read()
            if not ok:
                break
            pos, frame = pos + 1, img
        if frame is None:
            break
        depth = decode_depth(cv2.imread(str(side("depth") / row["depth"]), cv2.IMREAD_UNCHANGED)) if row.get("depth") else None
        t0 = time.perf_counter()
        tracks = tr.update(frame, depth=depth, t=row["t"])
        m["ms"].append((time.perf_counter() - t0) * 1000)
        m["updates"] += 1
        for t in tracks:
            if t.cls.value != "cube":
                continue
            m["cube_updates"] += 1
            m["detected"] += bool(t.seen)
            m["dropouts"] += bool(not t.seen and t.state.value == "visible" and t.speed < tr.cfg.hold_max_speed)
        for e in tr.events:
            if e["key"].startswith("cube"):
                m["new"] += e["kind"] == "NEW" and row["video_t"] > 5
                m["forgot"] += e["kind"] == "FORGOT"
                m["state_changes"] += e["kind"] == "STATE"
    cap.release()
    ms = m.pop("ms")
    m["detected_pct"] = 100.0 * m["detected"] / max(1, m["cube_updates"])
    m["dropout_pct"] = 100.0 * m["dropouts"] / max(1, m["cube_updates"])
    m["tracker_ms"] = sum(ms) / max(1, len(ms))
    return m


def report(results: dict[str, dict]) -> str:
    rows = [("cube-updates", "cube_updates", "{:d}"), ("detected", "detected_pct", "{:.1f} %"),
            ("dropouts (still brick missed)", "dropouts", "{:d}"), ("dropouts, share", "dropout_pct", "{:.2f} %"),
            ("ids issued after 5 s", "new", "{:d}"), ("ids forgotten", "forgot", "{:d}"),
            ("state changes", "state_changes", "{:d}"), ("tracker ms / update", "tracker_ms", "{:.1f}")]
    names = list(results)
    out = [f"{'':34}" + "".join(f"{n:>16}" for n in names)]
    for label, key, fmt in rows:
        out.append(f"{label:34}" + "".join(f"{fmt.format(results[n][key]):>16}" for n in names))
    note = [f"colour bands widened at calibration ({n}): {r['recentred']}" for n, r in results.items() if r.get("recentred")]
    return "\n".join(out + note)
