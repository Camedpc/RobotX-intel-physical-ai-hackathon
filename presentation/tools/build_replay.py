r"""Build a replay of a real inspection for the presentation page: the brick pose in every frame and the six-face maps
(photo and anomaly heat) as they are known "so far" at regular moments of the scan.

    python build_replay.py --perception REPO --scan1 DIR --scan2 DIR [--key r18] [--out presentation/data/replay] [--every 3]

REPO is a checkout that has perception/robot/traj (unfold6.py, common.py). Each scan DIR holds sweep_wrist.mp4, poses.npz
(poses_any.py) and heat_KEY.npz (heat_ov.py). scan1 is the brick as first put down, scan2 the same brick after the flip.

The painting is unfold6.py's, frame by frame: same texels, same visibility tests, same fusion (photo: median of the
squarest views; heat: 25th percentile once 5 frames saw the spot). The only change is that the fusion is redone on the
frames seen so far, every `--every` frames. In scan2 only the faces that scan1 left unpainted are filled.
With --check the final maps of scan1 are compared with unfold6.unfold() on the whole scan.

Written in --out: replay.json and, per moment, a photo atlas (PNG, alpha 0 = not painted) and a heat atlas
(8-bit PNG, value x 255, 0 = no value yet); and every camera frame as a JPEG, with the brick's eight corners projected
in it (replay.json, "px") so the page can draw the faces over the video.
--camera-only redoes just that last part on an existing replay (a few seconds).
"""
import argparse, json, sys, time, warnings
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--perception", required=True); ap.add_argument("--scan1", required=True); ap.add_argument("--scan2")
ap.add_argument("--key", default="r18"); ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "replay"))
ap.add_argument("--every", type=int, default=3); ap.add_argument("--check", action="store_true"); ap.add_argument("--camera-only", action="store_true")
a = ap.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(a.perception) / "perception" / "robot" / "traj"))
import unfold6 as U                    # noqa: E402  (the real unfolding code)
from common import cam                 # noqa: E402
from perception.inspect360.model import FACE_CORNERS   # noqa: E402
warnings.simplefilter("ignore")
NAMES = list(U.FACES)


def sample(scan, faces):
    """unfold6's per-frame sampling. -> P, per face {col (n, N, 3), heat (n, N), ang (n,), k (n,)}"""
    scan = Path(scan); P = np.load(scan / "poses.npz"); heat = np.load(scan / f"heat_{a.key}.npz")
    fit = P["fit"] if "fit" in P.files else P["iou"]; hrow = {int(f): i for i, f in enumerate(heat["frame"])}
    grip = np.zeros((480, 640), np.uint8); cv2.fillPoly(grip, [U.GRIPPER_POLY], 1)
    cap = cv2.VideoCapture(str(scan / "sweep_wrist.mp4")); S = {f: dict(col=[], heat=[], ang=[], k=[]) for f in faces}
    for k in range(len(P["frame"])):
        ok, img = cap.read()
        if not ok or fit[k] < U.MIN_FIT: continue
        R, t = P["R"][k], P["t"][k]; c = -R.T @ t
        for f in faces:
            p = U.PTS[f]; nrm = np.array(U.FACES[f][1], float); v = c - p; cosv = (v @ nrm) / np.linalg.norm(v, axis=1)
            ang = float(np.degrees(np.arcsin(np.clip(np.median(cosv), -1, 1))))
            if ang < U.MIN_ANG: continue
            px = cam.project(p @ R.T + t); x, y = px[:, 0].astype(np.float32), px[:, 1].astype(np.float32)
            xi, yi = np.clip(np.round(x).astype(int), 0, 639), np.clip(np.round(y).astype(int), 0, 479)
            good = (x >= 1) & (x < 638) & (y >= 1) & (y < 478) & (grip[yi, xi] == 0) & (cosv > np.sin(np.radians(U.MIN_ANG)))
            if f == "studs": good[~U.ONS] &= ~U.hidden_by_stud(p[~U.ONS], c)
            col = cv2.remap(img, x[None], y[None], cv2.INTER_LINEAR)[0].astype(np.float32); col[~good] = np.nan
            hv = np.full(len(p), np.nan, np.float32)
            if k in hrow:
                m = heat["maps"][hrow[k]].astype(np.float32); cx, cy, sd = heat["geom"][hrow[k]]
                hv = cv2.remap(m, ((x - (cx - sd / 2)) / sd * 64 - 0.5)[None], ((y - (cy - sd / 2)) / sd * 64 - 0.5)[None], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))[0]; hv[~good] = np.nan
            s = S[f]; s["col"].append(col); s["heat"].append(hv); s["ang"].append(ang); s["k"].append(k)
    return P, {f: {n: np.array(v) for n, v in s.items()} for f, s in S.items()}


def percentile25(hh):
    """np.nanpercentile(hh, 25, axis=0) without the per-column loop; nan where fewer than MIN_VIEWS values."""
    cnt = (~np.isnan(hh)).sum(0); srt = np.sort(hh, axis=0); pos = 0.25 * (np.maximum(cnt, 1) - 1); lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(cnt, 1) - 1); col = np.arange(hh.shape[1]); out = srt[lo, col] + (srt[hi, col] - srt[lo, col]) * (pos - lo)
    out[cnt < U.MIN_VIEWS] = np.nan; return out


def fuse(S, upto, photo, hm):
    """unfold6's fusion on the frames <= upto; writes into the atlases (photo BGRA, hm float, nan = no value)."""
    for f, s in S.items():
        n = int(np.searchsorted(s["k"], upto, side="right")) if len(s["k"]) else 0
        if not n: continue
        mask = U.FACES[f][0]; ang = s["ang"][:n]; order = np.argsort(-ang, kind="stable")
        sel = [i for i in order if ang[i] >= ang.max() - U.NEAR_BEST][:U.MAX_VIEWS]; col = s["col"][sel]; seen = (~np.isnan(col[:, :, 0])).sum(0) > 0
        cc = np.zeros((mask.sum(), 4)); cc[seen, :3] = np.nanmedian(col[:, seen], 0); cc[seen, 3] = 255; photo[mask] = np.round(cc)
        hm[mask] = percentile25(s["heat"][:n])


def face_quads():
    """Where each face's atlas rectangle sits in the brick frame: 3D point of its top-left corner, and one pixel step right / down (mm)."""
    q = {}
    for f, (_, nrm, fn) in U.FACES.items():
        x0, y0, x1, y1 = U.RECT[f]; x = np.array([U.X0 + x0 / U.TEX]); y = np.array([U.Y1 - y0 / U.TEX]); d = 1 / U.TEX
        p0 = fn(x, y)[0]; q[f] = dict(rect=U.RECT[f], origin=p0.round(4).tolist(), du=(fn(x + d, y)[0] - p0).round(5).tolist(),
                                      dv=(fn(x, y - d)[0] - p0).round(5).tolist(), normal=list(nrm))
    return q


def camera(scan, si):
    """Every frame of the scan as s<si>_f<k>.jpg; -> per frame the eight brick corners in the picture (16 numbers)."""
    scan = Path(scan); P = np.load(scan / "poses.npz"); cap = cv2.VideoCapture(str(scan / "sweep_wrist.mp4")); px = []
    for k in range(len(P["frame"])):
        ok, img = cap.read()
        if ok: cv2.imwrite(str(out / f"s{si}_f{k:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        px.append(np.asarray(cam.project(U.BRICK.corners @ P["R"][k].T + P["t"][k]))[:, :2].round(1).ravel().tolist())
    return px


out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
if a.camera_only:
    J = json.load(open(out / "replay.json")); J["corners"] = {f: list(c) for f, c in FACE_CORNERS.items()}
    for si, scan in enumerate([s for s in (a.scan1, a.scan2) if s], 1):
        for fr, px in zip(J["scans"][si - 1]["frames"], camera(scan, si)): fr["px"] = px
        J["scans"][si - 1]["video"] = True
    json.dump(J, open(out / "replay.json", "w")); print(f"camera frames and corners added to {out}"); sys.exit()
for old in out.glob("s?_*.png"): old.unlink()
photo = np.zeros((U.NY, U.NX, 4), np.uint8); hm = np.full((U.NY, U.NX), np.nan, np.float32); scans = []; t0 = time.time(); fuse_s = []
faces = NAMES
for si, scan in enumerate([s for s in (a.scan1, a.scan2) if s], 1):
    P, S = sample(scan, faces); fit = P["fit"] if "fit" in P.files else P["iou"]; n = len(P["frame"]); marks = []
    for k in list(range(a.every - 1, n, a.every)) + ([n - 1] if (n - 1) % a.every != a.every - 1 else []):
        t1 = time.time(); fuse(S, k, photo, hm); fuse_s.append(time.time() - t1); name = f"s{si}_{k:03d}"
        cv2.imwrite(str(out / f"{name}.png"), photo); cv2.imwrite(str(out / f"{name}h.png"), np.where(np.isfinite(hm), np.clip(np.round(np.nan_to_num(hm) * 255), 1, 255), 0).astype(np.uint8))
        marks.append(dict(frame=k, photo=f"{name}.png", heat=f"{name}h.png"))
    if a.check and si == 1:
        cap = cv2.VideoCapture(str(Path(scan) / "sweep_wrist.mp4")); imgs = [cap.read()[1] for _ in range(n)]
        ref_photo, ref_hm, _ = U.unfold(P, imgs, cam, np.load(Path(scan) / f"heat_{a.key}.npz")); on = photo[..., 3] > 0
        print(f"check against unfold6.unfold: photo max difference {int(np.abs(ref_photo[on].astype(int) - photo[on][:, :3].astype(int)).max())} grey levels, "
              f"heat max difference {float(np.nanmax(np.abs(ref_hm - hm))):.2e}, same painted texels: {bool(((ref_photo != 28).any(-1) == on).mean() > 0.999)}, same heat texels: {bool((np.isfinite(ref_hm) == np.isfinite(hm)).all())}")
    painted = {f: float((photo[U.FACES[f][0]][:, 3] > 0).mean()) for f in NAMES}; px = camera(scan, si)
    scans.append(dict(source=Path(scan).name, lie=str(P["lie"]) if "lie" in P.files else None, fps=30, faces=list(faces), video=True,
                      frames=[dict(R=P["R"][k].round(5).ravel().tolist(), t=P["t"][k].round(2).tolist(), ok=bool(fit[k] >= U.MIN_FIT), px=px[k]) for k in range(n)], marks=marks,
                      painted={f: round(v, 3) for f, v in painted.items()}))
    faces = [f for f in NAMES if painted[f] < 0.5]          # the next scan only fills what is still missing
    print(f"scan {si} ({Path(scan).name}, {scans[-1]['lie']}): {n} frames, {len(marks)} moments, faces painted so far: " + ", ".join(f"{f} {100 * v:.0f} %" for f, v in painted.items()))
v = hm[np.isfinite(hm)]
json.dump(dict(key=a.key, atlas=[U.NX, U.NY], px_per_mm=U.TEX, brick=dict(width=U.BRICK.width, height=U.BRICK.height), camera=dict(fx=float(cam.fx), fy=float(cam.fy), width=640, height=480),
               faces=face_quads(), corners={f: list(c) for f, c in FACE_CORNERS.items()}, heat=dict(median=round(float(np.median(v)), 4), p99=round(float(np.percentile(v, 99)), 4), max=round(float(v.max()), 4)), scans=scans), open(out / "replay.json", "w"))
print(f"wrote {out} in {time.time() - t0:.1f} s; one fusion of the frames so far: median {1000 * np.median(fuse_s):.0f} ms, slowest {1000 * max(fuse_s):.0f} ms; "
      f"final heat: median {np.median(v):.3f}, 99th percentile {np.percentile(v, 99):.3f}, max {v.max():.3f}")
