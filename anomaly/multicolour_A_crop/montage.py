"""Local, light: crop next to its anomaly map, from a case folder with maps.npz / crops.npz.

    python montage.py CASE_DIR OUT.jpg [--scans a,b,..] [--label defect|good] [--n 8] [--pick top|spread]
One row per capture (default: every test capture of the label), n frames: the highest-scoring ones (top) or evenly spread.
Colour scale common to the whole case: black = median of the maps of the held-out good captures inside the brick, white-hot = `--vmax`
(default: 1.5 x the highest in-brick value over the good captures) so that anything brighter than a good brick saturates.
"""
import argparse, csv, os, sys, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument("case"); ap.add_argument("out"); ap.add_argument("--scans", default=""); ap.add_argument("--label", default="defect"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--pick", default="top"); ap.add_argument("--vmax", type=float, default=0); a = ap.parse_args()
M = np.load(os.path.join(a.case, "maps.npz")); C = np.load(os.path.join(a.case, "crops.npz")); rows = list(csv.DictReader(open(os.path.join(a.case, "scores.csv"))))
maps, crops, masks = M["maps"].astype(np.float32), C["crops"], C["masks"]; scan = np.array([r["scan"] for r in rows]); lab = np.array([r["label"] for r in rows]); sc = np.array([float(r["score_in_brick"]) for r in rows]); frame = np.array([int(r["frame"]) for r in rows])
mk = np.stack([cv2.resize(m, (64, 64), interpolation=cv2.INTER_NEAREST) > 0 for m in masks]); g = lab == "good"
lo = float(np.median(maps[g][mk[g]])); top_good = float(np.nanmax(sc[g])); hi = a.vmax or 1.5 * top_good
scans = a.scans.split(",") if a.scans else sorted(set(scan[lab == a.label]))
out = []
for s in scans:
    s = [x for x in set(scan) if x.endswith(s)][0]; idx = np.nonzero(scan == s)[0]
    pick = idx[np.argsort(-sc[idx])[:a.n]] if a.pick == "top" else idx[np.linspace(0, len(idx) - 1, a.n).astype(int)]
    pick = pick[np.argsort(frame[pick])]; row = []
    for i in pick:
        c = cv2.resize(crops[i], (192, 192)); h = np.clip((maps[i] - lo) / (hi - lo), 0, 1); hm = cv2.applyColorMap((255 * cv2.resize(h, (192, 192))).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.putText(c, "%s f%d %.2f" % (s[-6:], frame[i], sc[i] / top_good), (3, 12), 0, 0.4, (255, 255, 255), 1); row.append(np.vstack([c, hm]))
    while len(row) < a.n: row.append(np.zeros((384, 192, 3), np.uint8))
    out.append(np.hstack(row))
cv2.imwrite(a.out, np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 82]); print("scale: black %.3g, saturates at %.3g; label on each crop = score / highest good-capture frame score (%.3g)" % (lo, hi, top_good))
