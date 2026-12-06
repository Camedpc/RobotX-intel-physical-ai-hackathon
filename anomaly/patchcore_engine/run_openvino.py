"""Run a model exported by engine_export.py on a wrist video (640x480) and print the score of every frame.

    python run_openvino.py MODEL_DIR VIDEO [--out maps.npz] [--device CPU]

MODEL_DIR holds model.xml and model.bin. Needs openvino, opencv, numpy. The brick is the blue blob nearest to where
it was in the previous frame (the largest one in the first frame). Outputs of the model, as Anomalib exports them:
pred_score (0 to 1, above 0.5 = anomalous by Anomalib's own threshold) and anomaly_map (256x256, same scale).
--out saves the maps reduced to 64x64 with the crop square of each frame (centre x, y, side, 0) for the 3D view.
"""
import argparse, os, sys
import cv2, numpy as np, openvino as ov
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brick_crop as B

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("video"); ap.add_argument("--out"); ap.add_argument("--device", default="CPU")
a = ap.parse_args(); SIZE = 256
net = ov.Core().compile_model(os.path.join(a.model, "model.xml"), a.device)


def find(frame, near):
    m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (B.HUE_LO, B.SAT_MIN, B.VAL_MIN), (B.HUE_HI, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    ok = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 2000]
    if not ok: return None
    i = max(ok, key=lambda i: st[i, cv2.CC_STAT_AREA]) if near is None else min(ok, key=lambda i: np.hypot(*(cen[i] - near)))
    if near is not None and np.hypot(*(cen[i] - near)) > 120: return None
    ys, xs = np.nonzero(lab == i); hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)).reshape(-1, 2).astype(np.float32)
    x, y, bw, bh = cv2.boundingRect(hull); (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(hull)
    return hull, (x + bw / 2.0, y + bh / 2.0), B.PAD * max(bw, bh), (rcx, rcy), B.PAD * max(rw, rh), float(ang) % 90.0


cap = cv2.VideoCapture(a.video); near = None; k = -1; maps, frames, geoms, scores = [], [], [], []
while True:
    ok, img = cap.read(); k += 1
    if not ok: break
    f = find(img, near)
    if f is None: continue
    near = np.array(f[1]); crop, mask, g = B.cut(img, f, "mask", SIZE, 1 / 2.25)
    o = net(np.ascontiguousarray((crop[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None]))
    s = float(np.asarray(o[0]).ravel()[0]); scores.append(s); frames.append(k); geoms.append([g["cx"], g["cy"], g["side"], 0.0])
    maps.append(cv2.resize(np.asarray(o[2])[0, 0], (64, 64), interpolation=cv2.INTER_AREA)); print(k, round(s, 3))
s = np.array(scores); print(f"{len(s)} frames with the brick of {k}; score median {np.median(s):.2f}, highest {s.max():.2f}; above 0.5: {(s > 0.5).sum()}")
if a.out: np.savez(a.out, maps=np.array(maps, np.float16), frame=np.array(frames), geom=np.array(geoms), score=s, scan=np.array([os.path.basename(os.path.dirname(os.path.abspath(a.video)))] * len(s)))
