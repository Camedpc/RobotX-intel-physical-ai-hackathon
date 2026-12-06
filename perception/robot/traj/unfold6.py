r"""Flatten the whole brick, all six faces, whichever way it lies: paint what the camera saw (and the anomaly heat, if asked)
onto the stud face, the four walls folded out round it, and the hollow face folded out beyond wall A.

    python unfold6.py SCAN_DIR [OUT_DIR] [--key KEY]      (after poses_any.py SCAN_DIR [OUT_DIR]; KEY after heat_ov.py ... KEY)
    -> OUT_DIR/flat_photo.png, flat.json; with KEY also flat_val_KEY.png (heat x 255, 0 = not seen), flat_heat_KEY.png, flat_KEY.json

Layout, 4 px per mm, x to the right, y up, the stud face seen from outside in the middle (faces named as in inspect360/model.py):

                 +--------+
                 | wall B |
        +--------+--------+--------+--------+
        | wall C | studs  | wall A | hollow |          a face that lies on the table, or that the camera never saw, stays dark
        +--------+--------+--------+--------+
                 | wall D |
                 +--------+

The stud tops are painted at their own height (4.5 mm above the face), and a spot of the stud face hidden behind a stud in a
frame is not sampled in that frame; so the studs come out round and in place. The hollow face is painted in its opening plane.
A spot is sampled in a frame when the model fits the outline there (poses.npz "fit" >= 0.90), the spot's face is turned to
the camera by 15 degrees or more, and the spot is in the picture, not behind the gripper fingers.
Photo: median colour over the frames that see the face most squarely (within 12 degrees of the best one, 40 at most).
Heat: 25th percentile over all the frames that saw the spot (5 or more), so a mark stays and a reflection, which moves, fades.
flat.json: per face its rectangle in the picture, how many frames painted it, the best angle, the share painted, and "spread":
how much the frames disagree on the colour of a spot (median over the face, grey levels) - small when the mapping is right.
"""
import argparse, json, sys, warnings
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
from perception.inspect360.model import BRICK
from perception.inspect360.segment import GRIPPER_POLY
TEX, MIN_ANG, MIN_FIT, MIN_VIEWS, NEAR_BEST, MAX_VIEWS = 4.0, 15.0, 0.90, 5, 12.0, 40
h, Hh, SH, SR, SP = BRICK.width / 2, BRICK.height, BRICK.stud_height, BRICK.stud_radius, BRICK.stud_pitch
X0, X1, Y0, Y1 = -h - Hh, h + Hh + 2 * h, -h - Hh, h + Hh; NX, NY = int(round((X1 - X0) * TEX)), int(round((Y1 - Y0) * TEX))
X, Y = np.meshgrid(X0 + (np.arange(NX) + 0.5) / TEX, Y1 - (np.arange(NY) + 0.5) / TEX); _in = lambda v, a, b: (v > a) & (v <= b)
STUDS = np.array([(sx * SP / 2, sy * SP / 2) for sx in (-1, 1) for sy in (-1, 1)]); _on_stud = (np.hypot(X[..., None] - STUDS[:, 0], Y[..., None] - STUDS[:, 1]) <= SR).any(-1)
# face -> (texels of the layout, outward normal, the 3D point of each texel in the brick's frame)
FACES = {"studs": (_in(X, -h, h) & _in(Y, -h, h), (0, 0, 1), lambda x, y: np.stack([x, y, np.full_like(x, Hh / 2)], -1)),
         "A": (_in(X, h, h + Hh) & _in(Y, -h, h), (1, 0, 0), lambda x, y: np.stack([np.full_like(x, h), y, Hh / 2 - (x - h)], -1)),
         "B": (_in(Y, h, h + Hh) & _in(X, -h, h), (0, 1, 0), lambda x, y: np.stack([x, np.full_like(x, h), Hh / 2 - (y - h)], -1)),
         "C": (_in(X, -h - Hh, -h) & _in(Y, -h, h), (-1, 0, 0), lambda x, y: np.stack([np.full_like(x, -h), y, Hh / 2 - (-h - x)], -1)),
         "D": (_in(Y, -h - Hh, -h) & _in(X, -h, h), (0, -1, 0), lambda x, y: np.stack([x, np.full_like(x, -h), Hh / 2 - (-h - y)], -1)),
         "hollow": (_in(X, h + Hh, 3 * h + Hh) & _in(Y, -h, h), (0, 0, -1), lambda x, y: np.stack([h - (x - h - Hh), y, np.full_like(x, -Hh / 2)], -1))}
PTS = {f: fn(X[m], Y[m]) for f, (m, _, fn) in FACES.items()}; ONS = _on_stud[FACES["studs"][0]]; PTS["studs"][ONS, 2] += SH
RECT = {f: [int(np.nonzero(m)[1].min()), int(np.nonzero(m)[0].min()), int(np.nonzero(m)[1].max()) + 1, int(np.nonzero(m)[0].max()) + 1] for f, (m, _, _) in FACES.items()}


def hidden_by_stud(p, c):
    """For the points p of the stud face that are not on a stud: is the way to the camera at c (brick frame) cut by a stud?"""
    d = c - p; s = SH / np.maximum(d[:, 2], 1e-6); a = p[:, :2]; e = d[:, :2] * s[:, None]; hid = np.zeros(len(p), bool); L = np.maximum((e * e).sum(1), 1e-9)
    for q in STUDS:
        u = np.clip(((q - a) * e).sum(1) / L, 0, 1); hid |= np.hypot(*(a + e * u[:, None] - q).T) < SR
    return hid


def unfold(P, imgs, cam, heat=None):
    """P: poses.npz of poses_any.py; imgs: the frames; heat: heat_KEY.npz or None. -> photo (NY, NX, 3), heat map (NY, NX; nan = not seen) or None, info"""
    fit = P["fit"] if "fit" in P.files else P["iou"]; grip = np.zeros((480, 640), np.uint8); cv2.fillPoly(grip, [GRIPPER_POLY], 1); hrow = {int(f): i for i, f in enumerate(heat["frame"])} if heat is not None else {}
    S = {f: dict(col=[], heat=[], ang=[], k=[]) for f in FACES}; used = 0
    for k in range(len(P["frame"])):
        img = imgs[k]
        if img is None or fit[k] < MIN_FIT: continue
        R, t = P["R"][k], P["t"][k]; c = -R.T @ t; used += 1
        for f, (mask, nrm, _) in FACES.items():
            p = PTS[f]; nrm = np.array(nrm, float); v = c - p; cosv = (v @ nrm) / np.linalg.norm(v, axis=1); ang = float(np.degrees(np.arcsin(np.clip(np.median(cosv), -1, 1))))
            if ang < MIN_ANG: continue
            px = cam.project(p @ R.T + t); x, y = px[:, 0].astype(np.float32), px[:, 1].astype(np.float32); xi, yi = np.clip(np.round(x).astype(int), 0, 639), np.clip(np.round(y).astype(int), 0, 479)
            good = (x >= 1) & (x < 638) & (y >= 1) & (y < 478) & (grip[yi, xi] == 0) & (cosv > np.sin(np.radians(MIN_ANG)))
            if f == "studs": good[~ONS] &= ~hidden_by_stud(p[~ONS], c)
            col = cv2.remap(img, x[None], y[None], cv2.INTER_LINEAR)[0].astype(np.float32); col[~good] = np.nan; S[f]["col"].append(col); S[f]["ang"].append(ang); S[f]["k"].append(k)
            if heat is not None:
                hv = np.full(len(p), np.nan, np.float32)
                if k in hrow:
                    m = heat["maps"][hrow[k]].astype(np.float32); cx, cy, sd = heat["geom"][hrow[k]]
                    hv = cv2.remap(m, ((x - (cx - sd / 2)) / sd * 64 - 0.5)[None], ((y - (cy - sd / 2)) / sd * 64 - 0.5)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))[0]; hv[~good] = np.nan
                S[f]["heat"].append(hv)
    photo = np.full((NY, NX, 3), 28, np.uint8); hm = np.full((NY, NX), np.nan, np.float32) if heat is not None else None; info = {}; warnings.simplefilter("ignore")
    for f, (mask, _, _) in FACES.items():
        s = S[f]; e = dict(rect=RECT[f], views=len(s["ang"]), best_angle=round(max(s["ang"]), 1) if s["ang"] else None, painted=0.0, spread=None)
        if s["ang"]:
            ang = np.array(s["ang"]); order = np.argsort(-ang); sel = [i for i in order if ang[i] >= ang.max() - NEAR_BEST][:MAX_VIEWS]; col = np.array([s["col"][i] for i in sel]); seen = (~np.isnan(col[:, :, 0])).sum(0) > 0
            cc = np.full((mask.sum(), 3), 28.0); cc[seen] = np.nanmedian(col[:, seen], 0); photo[mask] = np.round(cc); e.update(painted=round(float(seen.mean()), 3), photo_views=len(sel))
            g = col @ np.array([0.114, 0.587, 0.299], np.float32); n = (~np.isnan(g)).sum(0); ok = n >= 3
            if ok.any(): e["spread"] = round(float(np.median(np.nanmedian(np.abs(g[:, ok] - np.nanmedian(g[:, ok], 0)), 0))), 2)
            if heat is not None:
                hh = np.array(s["heat"]); cnt = (~np.isnan(hh)).sum(0); ok = cnt >= MIN_VIEWS; hv = np.full(mask.sum(), np.nan, np.float32)
                if ok.any(): hv[ok] = np.nanpercentile(hh[:, ok], 25, axis=0); e.update(covered=round(float(ok.mean()), 3), heat_max=round(float(np.nanmax(hv)), 4), heat_median=round(float(np.nanmedian(hv)), 4))
                hm[mask] = hv
        info[f] = e
    return photo, hm, dict(frames_used=used, frames=int(len(P["frame"])), faces=info, size=[NX, NY], px_per_mm=TEX, lie=str(P["lie"]) if "lie" in P.files else None)


def frame(im):
    for f, r in RECT.items(): cv2.rectangle(im, (r[0], r[1]), (r[2] - 1, r[3] - 1), (90, 90, 90), 1)
    return im


def run(scan, out=None, key=None, log=print):
    from common import cam
    scan = Path(scan); out = Path(out) if out else scan; P = np.load(out / "poses.npz"); cap = cv2.VideoCapture(str(scan / "sweep_wrist.mp4")); imgs = []
    for k in range(len(P["frame"])): ok, im = cap.read(); imgs.append(im if ok else None)
    heat = np.load(out / f"heat_{key}.npz") if key else None; photo, hm, info = unfold(P, imgs, cam, heat); cv2.imwrite(str(out / "flat_photo.png"), frame(photo.copy())); json.dump(info, open(out / "flat.json", "w"), indent=1)
    if key:
        v = hm[np.isfinite(hm)]; lo = float(np.median(v)) if len(v) else 0.0; hi = float(v.max()) if len(v) else 1.0; mad = float(np.median(np.abs(v - lo))) if len(v) else 0.0
        grey = cv2.cvtColor(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.55; a = np.clip((np.nan_to_num(hm, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)[..., None]
        colr = np.array([36, 102, 231], np.float32) + a * (np.array([138, 224, 255], np.float32) - np.array([36, 102, 231], np.float32)); img_h = grey * (1 - a) + colr * a; img_h[~np.isfinite(hm)] = grey[~np.isfinite(hm)] * 0.6
        cv2.imwrite(str(out / f"flat_val_{key}.png"), np.where(np.isfinite(hm), np.clip(np.round(np.nan_to_num(hm) * 255), 1, 255), 0).astype(np.uint8)); cv2.imwrite(str(out / f"flat_heat_{key}.png"), frame(np.clip(img_h, 0, 255).astype(np.uint8)))
        hot = max((f for f in info["faces"] if info["faces"][f].get("heat_max") is not None), key=lambda f: info["faces"][f]["heat_max"], default=None)
        json.dump(dict(info, model=key, lo=round(lo, 4), hi=round(hi, 4), spread=round(mad, 4), peak_over_spread=round((hi - lo) / mad, 1) if mad else None, hottest_face=hot), open(out / f"flat_{key}.json", "w"), indent=1)
    log(f"{info['frames_used']} of {info['frames']} frames used | " + " | ".join(f"{f}: {e['views']} views, best {e['best_angle']} deg, {100 * e['painted']:.0f} % painted, spread {e['spread']}" for f, e in info["faces"].items()))
    return photo, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scan"); ap.add_argument("out", nargs="?"); ap.add_argument("--key"); a = ap.parse_args(); run(a.scan, a.out, a.key)
