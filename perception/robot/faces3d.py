"""Paint what the camera saw during an inspection turn onto the brick's six faces, and (if anomaly maps are given)
the anomaly score seen on each spot of the plastic, combined over all the frames that show it.

    python faces3d.py OUT.json SCAN_DIR POSES.npz [MAPS.npz] [--iou 0.93]

POSES.npz : per-frame brick pose from perception.inspect360 (outputs/faces3d/driver/poses_batch.py)
MAPS.npz  : per-frame anomaly maps of the brick crop with the crop geometry (outputs/anomalib_sweep/code/sweep.py)
Each face is a grid of texels TEX per mm. A texel is sampled in every frame where its face is turned to the camera
(more than 15 degrees off edge-on), not under the gripper fingers, and where the model fits the outline (--iou).
Per texel: median colour; anomaly "mean" over the views, and "persistent" = 25th percentile over the views (a mark on
the plastic is there in every view of it; a reflection moves and is only there in some).
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from perception.inspect360 import Camera
from perception.inspect360.model import BRICK, FACES, FACE_CORNERS, FACE_NORMALS
from perception.inspect360.segment import GRIPPER_POLY
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("scan"); ap.add_argument("poses"); ap.add_argument("maps", nargs="?"); ap.add_argument("--iou", type=float, default=0.93)
ap.add_argument("--tex", type=float, default=1.5)
a = ap.parse_args(); cam = Camera.wrist_640x480(); P = np.load(a.poses, allow_pickle=True); C = BRICK.corners
grip = np.zeros((480, 640), np.uint8); cv2.fillPoly(grip, [GRIPPER_POLY], 1)
maps = {}
if a.maps:
    M = np.load(a.maps, allow_pickle=True); name = str(P["scan"])
    for i in np.nonzero(M["scan"] == name)[0]: maps[int(M["frame"][i])] = (M["maps"][i].astype(np.float32), M["geom"][i])
    print(f"anomaly maps for {len(maps)} frames of {name}, side {M['maps'].shape[-1]}")
def grid(face):
    c0, c1, c2, c3 = C[list(FACE_CORNERS[face])]; w = max(int(round(np.linalg.norm(c1 - c0) * a.tex)), 2); h = max(int(round(np.linalg.norm(c3 - c0) * a.tex)), 2)
    u = (np.arange(w) + 0.5) / w; v = (np.arange(h) + 0.5) / h
    return (c0 + u[None, :, None] * (c1 - c0) + v[:, None, None] * (c3 - c0)).reshape(-1, 3), h, w
G = {f: grid(f) for f in FACES}; col = {f: [] for f in FACES}; ano = {f: [] for f in FACES}
cap = cv2.VideoCapture(str(Path(a.scan) / "sweep_wrist.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, int(P["frame"][0])); used = 0
for n, k in enumerate(P["frame"]):
    ok, img = cap.read()
    if not ok: break
    if not P["iou"][n] >= a.iou: continue
    used += 1; R, t = P["R"][n], P["t"][n]
    for f in FACES:
        pts, h, w = G[f]; pc = pts @ R.T + t; nrm = R @ np.array(FACE_NORMALS[f], float)
        cosv = -(pc / np.linalg.norm(pc, axis=1, keepdims=True)) @ nrm
        if np.median(cosv) < 0.26: continue
        px = cam.project(pc); x, y = px[:, 0], px[:, 1]; inside = (x >= 1) & (x < 638) & (y >= 1) & (y < 478)
        xi, yi = np.clip(np.round(x).astype(int), 0, 639), np.clip(np.round(y).astype(int), 0, 479); good = inside & (grip[yi, xi] == 0)
        c = cv2.remap(img, x.astype(np.float32).reshape(h, w), y.astype(np.float32).reshape(h, w), cv2.INTER_LINEAR).reshape(-1, 3).astype(np.float32); c[~good] = np.nan; col[f].append(c)
        if int(k) in maps:
            m, (cx, cy, side, ang) = maps[int(k)]; A = cv2.getRotationMatrix2D((float(cx), float(cy)), float(ang), 1.0); A[0, 2] += side / 2 - cx; A[1, 2] += side / 2 - cy
            q = (np.c_[x, y, np.ones(len(x))] @ A.T) / side * m.shape[0] - 0.5
            s = cv2.remap(m, q[:, 0].astype(np.float32).reshape(h, w), q[:, 1].astype(np.float32).reshape(h, w), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan")).reshape(-1)
            s[~good] = np.nan; ano[f].append(s)
out = {"scan": str(P["scan"]), "roles": json.loads(str(P["roles"])), "frames_used": used, "frames": int(len(P["frame"])), "faces": {}}
import warnings; warnings.simplefilter("ignore")
for f in FACES:
    pts, h, w = G[f]; e = {"h": h, "w": w, "corners": C[list(FACE_CORNERS[f])].round(2).tolist(), "views": len(col[f])}
    if col[f]:
        c = np.nanmedian(np.array(col[f]), 0); e["seen"] = (~np.isnan(c[:, 0])).astype(int).tolist(); e["rgb"] = np.nan_to_num(c[:, ::-1], nan=60).round().astype(int).reshape(-1).tolist()
    if ano[f]:
        s = np.array(ano[f]); cnt = (~np.isnan(s)).sum(0); e["count"] = cnt.tolist()
        for key, v in (("mean", np.nanmean(s, 0)), ("persistent", np.nanpercentile(s, 25, axis=0)), ("max", np.nanmax(s, 0))):
            v[cnt < 5] = np.nan; e[key] = [None if np.isnan(x) else round(float(x), 3) for x in v]
    out["faces"][f] = e
    print(f"{f:7s} {e['views']:4d} views" + (f", persistent anomaly max {np.nanmax(np.array([x if x is not None else np.nan for x in e['persistent']], float)):.2f}" if "persistent" in e else ""))
json.dump(out, open(a.out, "w")); print(f"used {used} of {len(P['frame'])} frames (overlap >= {a.iou}) -> {a.out}")
# flat picture of the six faces, to check the painting
tiles = []
for f in FACES:
    e = out["faces"][f]; im = np.full((60, 60, 3), 40, np.uint8)
    if "rgb" in e: t = np.array(e["rgb"], np.uint8).reshape(e["h"], e["w"], 3)[:, :, ::-1]; im[:t.shape[0], :t.shape[1]] = t
    tiles.append(cv2.putText(cv2.resize(im, (240, 240), interpolation=cv2.INTER_NEAREST), f, (6, 232), 0, 0.6, (0, 255, 255), 2))
cv2.imwrite(a.out.replace(".json", "_faces.jpg"), np.hstack(tiles))
