"""Light, local: summarise the cases of one or more x-batch campaigns of sweep.py.

    python analyze.py RESULT_DIR [RESULT_DIR ...] [--csv OUT.csv]

RESULT_DIR = resultats/<campaign> (searched recursively for <case>/scores.csv). Cases whose names differ only by the
trailing _f<fold> are pooled into one variant.

Per variant and colour (and per pose), with the per-frame score = highest map value inside the brick outline:
  frame AUROC   frames of defect captures against frames of held-out good captures (weak: the defect is hidden in many frames)
  cap AUROC     captures, each summarised by the mean of its 10 % highest frames; defect captures against the held-out goods of the same fold
  sep           defect captures scoring above EVERY held-out good capture of the same colour in the fold, over (defect captures x folds)
  worst         the defect captures most often below a good one (to look at)
"""
import argparse, csv, json, os, re, sys
from collections import defaultdict
import numpy as np


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg): return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def top10(v):
    v = np.sort(np.asarray(v, float)); v = v[~np.isnan(v)]
    return float(v[-max(1, len(v) // 10):].mean()) if len(v) else float("nan")


def load(dirs):
    V = defaultdict(dict)   # variant -> fold name -> rows
    for d in dirs:
        for root, _, fs in os.walk(d):
            if "scores.csv" in fs:
                name = os.path.basename(root); V[re.sub(r"_f-?\d+$", "", name)][name] = (list(csv.DictReader(open(os.path.join(root, "scores.csv")))), json.load(open(os.path.join(root, "meta.json"))) if os.path.exists(os.path.join(root, "meta.json")) else {})
    return V


def summarise(folds, key="score_in_brick", agg=top10):
    out = {}
    for group in ("colour", "pose"):
        vals = sorted({r[group] for rows, _ in folds.values() for r in rows})
        for g in vals + (["ALL"] if group == "colour" else []):
            fp, fn, cp, cn, sep, n, low = [], [], [], [], 0, 0, defaultdict(int)
            for rows, _ in folds.values():
                caps = defaultdict(list); lab = {}; col = {}
                for r in rows:
                    if g != "ALL" and r[group] != g: continue
                    v = float(r[key]); caps[r["scan"]].append(v); lab[r["scan"]] = r["label"]; col[r["scan"]] = r["colour"]; (fp if r["label"] == "defect" else fn).append(v)
                a = {s: agg(v) for s, v in caps.items()}
                for s in a:
                    if lab[s] != "defect": cn.append(a[s]); continue
                    goods = [a[t] for t in a if lab[t] == "good" and col[t] == col[s]]; cp.append(a[s])
                    if goods:
                        n += 1; ok = a[s] > max(goods); sep += ok
                        if not ok: low[s] += 1
            out[(group, g)] = dict(frame_auroc=auroc(fp, fn), cap_auroc=auroc(cp, cn), sep=sep, n=n, worst=sorted(low, key=lambda s: -low[s])[:4])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--csv"); ap.add_argument("--key", default="score_in_brick"); a = ap.parse_args()
    V = load(a.dirs); rows = []
    for v in sorted(V):
        S = summarise(V[v], a.key); metas = [m for _, m in V[v].values()]
        t = np.mean([m.get("t_train_s", np.nan) for m in metas]); ms = np.mean([m.get("score_ms_per_frame", np.nan) for m in metas]); miss = sum(sum(m.get("frames_without_brick", {}).values()) for m in metas)
        print(f"\n## {v}   ({len(V[v])} folds, train {t:.0f} s, {ms:.0f} ms/frame, frames without brick {miss})")
        for (grp, g), s in S.items():
            print(f"  {grp:6s} {g:10s} frame AUROC {s['frame_auroc']:.3f}   capture AUROC {s['cap_auroc']:.3f}   separated {s['sep']}/{s['n']}   worst: {', '.join(x[-6:] for x in s['worst'])}")
            rows.append(dict(variant=v, group=grp, value=g, folds=len(V[v]), train_s=round(float(t)), ms_per_frame=round(float(ms)), **{k: (round(x, 4) if isinstance(x, float) else x) for k, x in s.items()}))
    if a.csv and rows:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
