r"""Flatten the brick: paint what the camera saw, and the anomaly heat, onto the top face and the four side walls
laid out as a cross (top in the middle, each wall folded down next to its edge).

    python unfold.py SCAN_DIR KEY      (after poses_kin.py and heat_ov.py ... KEY)
    -> SCAN_DIR/flat_photo.png, flat_val_KEY.png (heat x 255, 0 = not seen), flat_heat_KEY.png (a ready-made picture), flat_KEY.json

A spot of plastic is sampled in every frame where the box fits the blue outline (0.90 or more), its face is turned to
the camera by 15 degrees or more, and it is not behind the gripper fingers or outside the picture.
Photo: median colour over those frames. Heat: 25th percentile over the frames that saw the spot (5 or more), so a
mark on the plastic stays and a reflection, which moves, fades.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from common import cam
from perception.inspect360.segment import GRIPPER_POLY
TEX, HALF, HGT, MIN_ANG, MIN_IOU, MIN_VIEWS = 4.0, 15.9, 19.2, 15.0, 0.90, 5
out = Path(sys.argv[1]); key = sys.argv[2]; P = np.load(out / "poses.npz"); Hm = np.load(out / f"heat_{key}.npz"); hrow = {int(f): i for i, f in enumerate(Hm["frame"])}
side = HALF * 2 + HGT * 2; N = int(round(side * TEX)); c = (np.arange(N) + 0.5) / TEX - side / 2; X, Y = np.meshgrid(c, -c); d = np.maximum(np.abs(X), np.abs(Y)) - HALF
FACES = {"top": ((np.abs(X) <= HALF) & (np.abs(Y) <= HALF), (0, 0, 1)), "wall 1": ((X > HALF) & (np.abs(Y) <= HALF), (1, 0, 0)), "wall 2": ((Y > HALF) & (np.abs(X) <= HALF), (0, 1, 0)),
         "wall 3": ((X < -HALF) & (np.abs(Y) <= HALF), (-1, 0, 0)), "wall 4": ((Y < -HALF) & (np.abs(X) <= HALF), (0, -1, 0))}
pts = np.zeros((N, N, 3)); pts[..., 0] = np.clip(X, -HALF, HALF); pts[..., 1] = np.clip(Y, -HALF, HALF); pts[..., 2] = HGT / 2 - np.maximum(d, 0)
grip = np.zeros((480, 640), np.uint8); cv2.fillPoly(grip, [GRIPPER_POLY], 1)
S = {f: dict(col=[], heat=[], ang=[]) for f in FACES}; cap = cv2.VideoCapture(str(out / "sweep_wrist.mp4")); used = 0
for k in range(len(P["frame"])):
    ok, img = cap.read()
    if not ok: break
    if P["iou"][k] < MIN_IOU: continue
    R, t = P["R"][k], P["t"][k]; used += 1
    for f, (mask, nrm) in FACES.items():
        p = pts[mask]; pc = p @ R.T + t; cosv = -(pc / np.linalg.norm(pc, axis=1, keepdims=True)) @ (R @ np.array(nrm, float)); ang = float(np.degrees(np.arcsin(np.clip(np.median(cosv), -1, 1))))
        if ang < MIN_ANG: continue
        px = cam.project(pc); x, y = px[:, 0].astype(np.float32), px[:, 1].astype(np.float32); xi, yi = np.clip(np.round(x).astype(int), 0, 639), np.clip(np.round(y).astype(int), 0, 479)
        good = (x >= 1) & (x < 638) & (y >= 1) & (y < 478) & (grip[yi, xi] == 0)
        col = cv2.remap(img, x[None], y[None], cv2.INTER_LINEAR)[0].astype(np.float32); col[~good] = np.nan; h = np.full(len(p), np.nan, np.float32)
        if k in hrow:
            m = Hm["maps"][hrow[k]].astype(np.float32); cx, cy, sd = Hm["geom"][hrow[k]]
            h = cv2.remap(m, ((x - (cx - sd / 2)) / sd * 64 - 0.5)[None], ((y - (cy - sd / 2)) / sd * 64 - 0.5)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))[0]; h[~good] = np.nan
        S[f]["col"].append(col); S[f]["heat"].append(h); S[f]["ang"].append(ang)
photo = np.full((N, N, 3), 28, np.uint8); heat = np.full((N, N), np.nan, np.float32); info = {}
import warnings; warnings.simplefilter("ignore")
for f, (mask, _) in FACES.items():
    s = S[f]; e = dict(views=len(s["ang"]), best_angle=round(max(s["ang"]), 1) if s["ang"] else None, covered=0.0, heat_max=None)
    if s["ang"]:
        col = np.array(s["col"]); hh = np.array(s["heat"]); seen = (~np.isnan(col[:, :, 0])).sum(0) > 0; cc = np.full((mask.sum(), 3), 28.0); cc[seen] = np.nanmedian(col[:, seen], 0); photo[mask] = np.round(cc)
        cnt = (~np.isnan(hh)).sum(0); ok = cnt >= MIN_VIEWS; hv = np.full(mask.sum(), np.nan, np.float32)
        if ok.any(): hv[ok] = np.nanpercentile(hh[:, ok], 25, axis=0); e.update(covered=round(float(ok.mean()), 3), heat_max=round(float(np.nanmax(hv)), 4), heat_median=round(float(np.nanmedian(hv)), 4))
        heat[mask] = hv
    info[f] = e
v = heat[np.isfinite(heat)]; lo = float(np.median(v)) if len(v) else 0.0; hi = float(v.max()) if len(v) else 1.0; mad = float(np.median(np.abs(v - lo))) if len(v) else 0.0
grey = cv2.cvtColor(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.55; a = np.clip((np.nan_to_num(heat, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)[..., None]
colr = np.array([36, 102, 231], np.float32) + a * (np.array([138, 224, 255], np.float32) - np.array([36, 102, 231], np.float32)); img_h = grey * (1 - a) + colr * a; img_h[~np.isfinite(heat)] = grey[~np.isfinite(heat)] * 0.6
for im in (photo, img_h):
    for f, (mask, _) in FACES.items():
        ys, xs = np.nonzero(mask); cv2.rectangle(im, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (90, 90, 90), 1)
val = np.where(np.isfinite(heat), np.clip(np.round(np.nan_to_num(heat) * 255), 1, 255), 0).astype(np.uint8); cv2.imwrite(str(out / f"flat_val_{key}.png"), val)      # 0 = not seen, else heat x 255
cv2.imwrite(str(out / "flat_photo.png"), photo); cv2.imwrite(str(out / f"flat_heat_{key}.png"), np.clip(img_h, 0, 255).astype(np.uint8))
hot = max((f for f in info if info[f]["heat_max"] is not None), key=lambda f: info[f]["heat_max"], default=None)
json.dump(dict(model=key, frames_used=used, frames=int(len(P["frame"])), faces=info, lo=round(lo, 4), hi=round(hi, 4), spread=round(mad, 4), peak_over_spread=round((hi - lo) / mad, 1) if mad else None, hottest_face=hot, size=N), open(out / f"flat_{key}.json", "w"), indent=1)
print(f"{key}: {used} of {len(P['frame'])} frames used | " + " | ".join(f"{f}: {e['views']} views, best {e['best_angle']} deg, {100*e['covered']:.0f} % painted, heat max {e['heat_max']}" for f, e in info.items()) + f" | brick median {lo:.3f}, peak {hi:.3f} on {hot}")
