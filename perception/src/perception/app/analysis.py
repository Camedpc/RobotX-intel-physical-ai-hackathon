"""One-page report on a recording, from its track log alone (no video decoding, runs in a second).

  python scripts/analyze_recording.py recordings/rec_20261205_025415

Sections: timing, ids issued per class (id churn), one line per track (when it lived, how much of that it
was seen, time per state), the tracker's decision events, the user's selection changes, and a FLAGS list
that points at what to look at in the videos: late id births, short-lived or oversized tracks, centroid
jumps, state flapping, bowls out of sight. Thresholds are arguments so they can be tuned per scene.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .recorder import format_event
from .replay import recording_stem


def load_rows(path: str | Path) -> tuple[dict, list[dict]]:
    stem = recording_stem(path)
    side = lambda s: stem.with_name(f"{stem.name}_{s}")  # noqa: E731
    meta = json.loads(side("meta.json").read_text(encoding="utf-8")) if side("meta.json").exists() else {}
    rows = [json.loads(line) for line in side("tracks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return meta, rows


def analyze(
    path: str | Path,
    settle_s: float = 3.0,  # ids born after this are "late births"
    jump_px: float = 120.0,  # centroid move between consecutive updates that is worth a look
    flap_changes: int = 6,  # state changes within flap_window_s
    flap_window_s: float = 10.0,
    bowl_unseen_s: float = 3.0,
    short_life_s: float = 3.0,
    max_events: int = 60,
) -> str:
    meta, rows = load_rows(path)
    if not rows:
        return "no tracker updates in this recording"
    out: list[str] = []
    flags: list[str] = []
    vt = [r["video_t"] for r in rows]
    dur = vt[-1] - vt[0]
    gaps = [b - a for a, b in zip(vt, vt[1:])]
    out.append(f"== {recording_stem(path).name}: {len(rows)} tracker updates over {dur:.1f} s"
               f" ({len(rows) / dur:.1f} Hz)" if dur > 0 else f"== {len(rows)} update(s)")
    if gaps:
        out.append(f"   update gap: median {statistics.median(gaps) * 1000:.0f} ms, max {max(gaps) * 1000:.0f} ms")
        if max(gaps) > 0.5:
            flags.append(f"TIMING   an update gap of {max(gaps):.2f} s at {vt[gaps.index(max(gaps))]:.1f}s (tracker or camera stalled)")
    ms = [r["ms"] for r in rows if r.get("ms") is not None]
    if ms:
        ms_sorted = sorted(ms)
        out.append(f"   tracker time: mean {statistics.mean(ms):.0f} ms, p95 {ms_sorted[int(0.95 * (len(ms) - 1))]:.0f} ms, max {max(ms):.0f} ms")
    lat = [r["lat_ms"] for r in rows if r.get("lat_ms") is not None]
    if lat:
        lat_sorted = sorted(lat)
        out.append(f"   overlay latency of the tracker (frame captured -> result published): mean {statistics.mean(lat):.0f} ms, "
                   f"p95 {lat_sorted[int(0.95 * (len(lat) - 1))]:.0f} ms, max {max(lat):.0f} ms"
                   + (f"   | per-frame follower: {meta['follow_ms']:.1f} ms" if meta.get("follow_ms") else ""))
        if statistics.mean(lat) > 80:
            flags.append(f"LATENCY  the tracker's result is on average {statistics.mean(lat):.0f} ms old when published: outlines "
                         "of fast bricks lag unless the per-frame follower is on")
    if meta.get("depth_dropped"):
        flags.append(f"DEPTH    {meta['depth_dropped']} depth frame(s) dropped (disk too slow): replay of those updates is colour-only")
    if meta.get("has_depth") is False:
        out.append("   no depth in this recording (colour only)")

    # ---- per-track stats ---------------------------------------------------
    info: dict[str, dict] = {}
    prev_row: dict[str, dict] = {}
    changes: dict[str, list[float]] = defaultdict(list)
    for i, r in enumerate(rows):
        dt = (vt[i + 1] - vt[i]) if i + 1 < len(rows) else 0.0
        for tr in r["tracks"]:
            k = tr["key"]
            d = info.setdefault(k, {"first": r["video_t"], "last": r["video_t"], "n": 0, "seen": 0, "state_s": Counter(),
                                    "area": [], "cls": k.split(":")[0]})
            d["last"] = r["video_t"]
            d["n"] += 1
            d["seen"] += bool(tr["seen"])
            d["state_s"][tr["state"]] += dt
            if tr["seen"]:
                d["area"].append(tr["area"])
            p = prev_row.get(k)
            if p is not None:
                if p["state"] != tr["state"]:
                    changes[k].append(r["video_t"])
                if p["seen"] and tr["seen"]:
                    j = math.hypot(tr["c"][0] - p["c"][0], tr["c"][1] - p["c"][1])
                    if j > jump_px:
                        flags.append(f"JUMP     {k} moved {j:.0f}px in one update at {r['video_t']:.1f}s (area {p['area']} -> {tr['area']})")
            prev_row[k] = tr
        for k in list(prev_row):
            if k not in {tr["key"] for tr in r["tracks"]}:
                del prev_row[k]
    forgot = {k: r["video_t"] for r in rows for k in r["forgotten"]}

    cube_areas = [statistics.median(d["area"]) for k, d in info.items() if d["cls"] == "cube" and d["area"]]
    typical_cube = statistics.median(cube_areas) if cube_areas else None

    out.append("")
    out.append("-- ids issued (a class that issues more ids than it ever has objects alive means id churn)")
    for cls in ("cube", "basket"):
        keys = [k for k in info if info[k]["cls"] == cls]
        alive = [sum(1 for tr in r["tracks"] if tr["key"].startswith(cls + ":")) for r in rows]
        out.append(f"   {cls}: {len(keys)} ids issued, at most {max(alive)} alive at once")
        if len(keys) > max(alive):
            flags.append(f"CHURN    {cls}: {len(keys)} ids issued but never more than {max(alive)} alive: some ids were burned")

    out.append("")
    out.append("-- tracks (first..last seen in log, % of updates detected, seconds per state)")
    for k in sorted(info, key=lambda k: (info[k]["cls"], int(k.split(":")[1]))):
        d = info[k]
        states = " ".join(f"{s}={v:.1f}s" for s, v in d["state_s"].most_common() if v >= 0.05)
        end = f"  FORGOT at {forgot[k]:.1f}s" if k in forgot else ""
        out.append(f"   {k:9} {d['first']:6.1f}..{d['last']:6.1f}s  detected {100 * d['seen'] / d['n']:3.0f}%  {states}{end}")
        life = d["last"] - d["first"]
        if d["first"] > settle_s:
            flags.append(f"LATE-ID  {k} was born at {d['first']:.1f}s (lived {life:.1f}s, median area {int(statistics.median(d['area'])) if d['area'] else 0})"
                         " - a new object, a split-off piece, or a lost id re-issued")
        if d["cls"] == "cube" and typical_cube and d["area"] and statistics.median(d["area"]) > 2.5 * typical_cube and life < 10:
            flags.append(f"OVERSIZE {k} median area {int(statistics.median(d['area']))} is {statistics.median(d['area']) / typical_cube:.1f}x a typical brick: probably a piece of a bowl or the arm")
        if life < short_life_s and d["first"] > settle_s:
            flags.append(f"SHORT    {k} lived only {life:.1f}s")
        ch = changes[k]
        for a in range(len(ch)):
            n_in = sum(1 for x in ch if ch[a] <= x <= ch[a] + flap_window_s)
            if n_in >= flap_changes:
                flags.append(f"FLAPPING {k} changed state {n_in} times within {flap_window_s:.0f}s from {ch[a]:.1f}s")
                break
        if d["cls"] == "basket":
            unseen_run, run_start, worst = 0.0, None, (0.0, 0.0)
            for i, r in enumerate(rows):
                tr = next((x for x in r["tracks"] if x["key"] == k), None)
                if tr is not None and not tr["seen"]:
                    run_start = r["video_t"] if run_start is None else run_start
                    unseen_run = r["video_t"] - run_start
                    worst = max(worst, (unseen_run, run_start))
                else:
                    run_start = None
            if worst[0] >= bowl_unseen_s:
                flags.append(f"BOWL-OUT {k} not detected for {worst[0]:.1f}s from {worst[1]:.1f}s (bowls should not leave: check the arm / lighting at that time)")

    # ---- events ----------------------------------------------------------------
    ev = [(r["video_t"], e) for r in rows for e in r.get("events", [])]
    kinds = Counter(e["kind"] for _, e in ev)
    out.append("")
    out.append("-- decision events: " + (", ".join(f"{k} {n}" for k, n in kinds.most_common()) or "none logged"))
    shown = [(t, e) for t, e in ev if e["kind"] in ("NEW", "RECLAIM", "ABSORB", "ABSORBED", "FORGOT", "SWAP")]
    for t, e in shown[:max_events]:
        out.append("   " + format_event(t, e["kind"], e["key"], e["info"]))
    if len(shown) > max_events:
        out.append(f"   ... {len(shown) - max_events} more (see the _events.log file)")
    ignored = Counter(e["info"].split(":")[0] for _, e in ev if e["kind"] == "IGNORED")
    if ignored:
        out.append("   ignored detections: " + ", ".join(f"{n}x {why}" for why, n in ignored.most_common()))

    # ---- selection ------------------------------------------------------------------
    sel_changes, last = [], None
    for r in rows:
        s = r.get("selection")
        if s is not None and s != last:
            sel_changes.append((r["video_t"], s))
            last = s
    if sel_changes:
        out.append("")
        out.append("-- selection over time (focus = only these in colour; hidden = never shown in colour)")
        for t, s in sel_changes[:max_events]:
            out.append(f"   {t:7.2f}s  focus={s.get('focus', [])} hidden={s.get('hidden', [])}")

    out.append("")
    out.append(f"-- FLAGS ({len(flags)})" if flags else "-- FLAGS: none")
    out += [f"   {f}" for f in flags]
    return "\n".join(out)
