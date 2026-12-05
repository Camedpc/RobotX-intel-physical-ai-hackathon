#!/usr/bin/env python
"""Combine per-frame anomaly scores into one decision per window of frames / per clip.

    python scripts/aggregate.py --csv outputs/x/scores.csv --good green_good --bad green_defect --window 2.0

One blurry or half-hidden frame should not reject a good brick, and a mark visible in only some frames of a clip
should still be caught. So instead of judging single frames, take the scores of all frames inside a sliding window
(`--window` seconds) and summarise them with a robust statistic (`--stat`: median | q75 | mean | max).

Input: scores.csv written by score.py (columns folder, name, score, zone). Frame names must end in `_<seconds>s`
(make_dataset.py names crops `<video>_<seconds>s.png`); the clip id is everything before that.
Prints, per statistic: window-level AUROC (good windows vs defect windows) and the clip-level maximum window score
for every clip, so you can see whether the clips separate.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

STATS = {
    "single": None,
    "median": np.median,
    "mean": np.mean,
    "q75": lambda x: np.quantile(x, 0.75),
    "max": np.max,
}


def auroc(good, bad) -> float:
    g, b = np.array(good), np.array(bad)
    if len(g) == 0 or len(b) == 0:
        return float("nan")
    return float(((b[:, None] > g[None, :]).mean() + 0.5 * (b[:, None] == g[None, :]).mean()))


def load(csv_path: Path, col: str):
    clips = defaultdict(lambda: defaultdict(list))  # folder -> clip -> [(t, score)]
    for row in csv.DictReader(csv_path.open()):
        m = re.match(r"(.+)_([\d.]+)s$", row["name"])
        if not m:
            continue
        clips[row["folder"]][m.group(1)].append((float(m.group(2)), float(row[col])))
    return clips


def windows(frames, win: float, min_frames: int):
    """(t_centre, [scores]) for windows of `win` seconds stepping half a window; windows with too few frames skipped."""
    frames = sorted(frames)
    if not frames:
        return []
    out, t0, end = [], frames[0][0], frames[-1][0]
    step = max(win / 2, 1e-6)
    t = t0
    while t <= end:
        sc = [s for ft, s in frames if t <= ft < t + win]
        if len(sc) >= min_frames:
            out.append((t + win / 2, sc))
        t += step
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--good", nargs="+", required=True, help="folder name(s) in the csv holding good frames")
    ap.add_argument("--bad", nargs="+", required=True, help="folder name(s) holding defective frames")
    ap.add_argument("--window", type=float, default=2.0, help="seconds per window (default 2)")
    ap.add_argument("--min-frames", type=int, default=3, help="skip windows with fewer frames (default 3)")
    ap.add_argument("--col", default="zone", choices=["zone", "score"], help="per-frame score to combine (default centre zone)")
    args = ap.parse_args(argv)

    clips = load(Path(args.csv), args.col)
    res = {}
    print(f"window {args.window}s, >= {args.min_frames} frames, score column '{args.col}'\n")
    print(f"{'statistic':<10}{'window AUROC':>14}{'good windows':>14}{'bad windows':>13}")
    for name, fn in STATS.items():
        vals = {"good": [], "bad": []}
        clip_max = {}
        for kind, folders in (("good", args.good), ("bad", args.bad)):
            for f in folders:
                for clip, frames in clips.get(f, {}).items():
                    if fn is None:
                        sc = [s for _, s in frames]
                    else:
                        sc = [float(fn(w)) for _, w in windows(frames, args.window, args.min_frames)]
                    if sc:
                        vals[kind] += sc
                        clip_max[(kind, clip)] = (max(sc), float(np.median(sc)), len(sc))
        res[name] = clip_max
        print(f"{name:<10}{auroc(vals['good'], vals['bad']):>14.3f}{len(vals['good']):>14}{len(vals['bad']):>13}")
    print("\nper clip (max / median over windows) - good clips should stay below defective ones:")
    for name in ("median", "q75"):
        print(f"  {name}:")
        for (kind, clip), (mx, md, n) in sorted(res[name].items()):
            print(f"    {'GOOD  ' if kind == 'good' else 'DEFECT'} {clip:<24} max {mx:.3f}  median {md:.3f}  ({n} windows)")


if __name__ == "__main__":
    main()
