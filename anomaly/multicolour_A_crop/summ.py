"""Local, light: compact comparison of variants made of per-colour cases named <variant>_<colour>_f<fold>.

    python summ.py RESULT_DIR [RESULT_DIR ...] [--folds 0,1] [--key score_in_brick] [--detail]
Per variant: for each colour and each pose, `sep` = defect captures above every held-out good capture of the same colour and fold
(capture score = mean of its 10 % highest frames), over defect captures x folds; fA = frame AUROC and cA = capture AUROC, computed
inside each case (one model, one scale) and averaged over cases. margin = median over defect captures of capture score / highest good capture score.
--detail lists the defect captures that fail, with the number of folds in which they fail.
"""
import argparse, csv, json, os, re, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import auroc, top10
COL = ["blue", "red", "beige", "green"]; POSE = ["studs_up", "studs_down", "side"]

ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--folds", default=""); ap.add_argument("--key", default="score_in_brick"); ap.add_argument("--detail", action="store_true"); ap.add_argument("--only", default=""); a = ap.parse_args()
V = defaultdict(list)
for d in a.dirs:
    for root, _, fs in os.walk(d):
        if "scores.csv" not in fs: continue
        m = re.match(r"(.+)_(blue|red|beige|green)_f(-?\d+)$", os.path.basename(root))
        if not m or (a.folds and m.group(3) not in a.folds.split(",")) or (a.only and not re.search(a.only, m.group(1))): continue
        V[m.group(1)].append((m.group(2), int(m.group(3)), list(csv.DictReader(open(os.path.join(root, "scores.csv")))), json.load(open(os.path.join(root, "meta.json")))))
print("%-22s %5s | %s | %s | %s" % ("variant", "cases", "  ".join("%-17s" % c for c in COL), "  ".join("%-17s" % p for p in POSE), "ALL sep   fA    cA   margin  train_s ms/fr miss"))
for v in sorted(V):
    sep = defaultdict(lambda: [0, 0]); fa = defaultdict(list); ca = defaultdict(list); marg = []; fails = defaultdict(int)
    for col, fold, rows, meta in V[v]:
        caps = defaultdict(list); info = {}
        for r in rows:
            x = float(r[a.key])
            if x == x: caps[r["scan"]].append(x); info[r["scan"]] = (r["label"], r["pose"])
        sc = {s: top10(x) for s, x in caps.items()}; goods = [sc[s] for s in sc if info[s][0] == "good"]; gmax = max(goods)
        for s in sc:
            if info[s][0] != "defect": continue
            ok = sc[s] > gmax; marg.append(sc[s] / gmax)
            for k in (col, info[s][1], "ALL"): sep[k][0] += ok; sep[k][1] += 1
            if not ok: fails[s[-6:] + ":" + col + "/" + info[s][1]] += 1
        for k, sel in [(col, lambda s: True), ("ALL", lambda s: True)] + [(p, (lambda s, p=p: info[s][1] == p)) for p in POSE]:
            pos = [x for s in caps if info[s][0] == "defect" and sel(s) for x in caps[s]]; neg = [x for s in caps if info[s][0] == "good" and sel(s) for x in caps[s]]
            if pos and neg: fa[k].append(auroc(pos, neg)); ca[k].append(auroc([sc[s] for s in sc if info[s][0] == "defect" and sel(s)], [sc[s] for s in sc if info[s][0] == "good" and sel(s)]))
    cell = lambda k: "%2d/%-2d %.3f %.3f" % (sep[k][0], sep[k][1], np.mean(fa[k]) if fa[k] else float("nan"), np.mean(ca[k]) if ca[k] else float("nan"))
    ms = [m for *_, m in V[v]]
    print("%-22s %5d | %s | %s | %3d/%-3d %.3f %.3f %.2f  %5.0f %5.0f %4d" % (v, len(V[v]), "  ".join(cell(c) for c in COL), "  ".join(cell(p) for p in POSE), sep["ALL"][0], sep["ALL"][1], np.mean(fa["ALL"]), np.mean(ca["ALL"]), np.median(marg),
          np.mean([m["t_train_s"] for m in ms]), np.mean([m["score_ms_per_frame"] for m in ms]), sum(sum(m["frames_without_brick"].values()) for m in ms)))
    if a.detail: print("    fails:", ", ".join("%s x%d" % (k, n) for k, n in sorted(fails.items(), key=lambda t: -t[1])))
