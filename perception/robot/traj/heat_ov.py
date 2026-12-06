r"""Anomaly maps of every frame of a scan with one of the exported Anomalib models (needs OpenVINO: run with
C:\Users\camille\code\.venv-station-x64\Scripts\python.exe).

    python heat_ov.py SCAN_DIR MODEL_DIR KEY [--step N]     -> SCAN_DIR/heat_KEY.npz

MODEL_DIR holds model.xml / model.bin as Anomalib's OpenVINO exporter writes them (anomaly/patchcore_engine). The brick
is the blue blob at the centre poses_kin.py found for the frame; the crop is the tight masked 256 px one the models
were trained on. heat_KEY.npz: maps (n, 64, 64), frame, geom (crop centre x, y, side px), score (highest map value on the brick).
"""
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, openvino as ov
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "anomaly" / "patchcore_engine")); sys.dont_write_bytecode = True
import brick_crop as B
sys.path.insert(0, str(Path(__file__).resolve().parent)); import brick_colour
ap = argparse.ArgumentParser(); ap.add_argument("scan"); ap.add_argument("model"); ap.add_argument("key"); ap.add_argument("--step", type=int, default=1)
a = ap.parse_args(); out = Path(a.scan); P = np.load(out / "poses.npz"); net = ov.Core().compile_model(str(Path(a.model) / "model.xml"), "CPU")
names = [o.get_any_name() if o.get_names() else str(k) for k, o in enumerate(net.outputs)]; im = next((k for k, n in enumerate(names) if "anomaly_map" in n), 2)
HUE = float(P["hue"]) if "hue" in P.files else 104.0
cap = cv2.VideoCapture(str(out / "sweep_wrist.mp4")); maps, frames, geoms, scores = [], [], [], []; t0 = time.time()
for k in range(len(P["frame"])):
    ok, img = cap.read()
    if not ok: break
    if k % a.step or P["centre"][k][0] < 0: continue
    m = brick_colour.mask(img, HUE)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    okb = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 1500]
    if not okb: continue
    i = min(okb, key=lambda i: np.hypot(*(cen[i] - P["centre"][k]))); ys, xs = np.nonzero(lab == i)
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)).reshape(-1, 2).astype(np.float32); x, y, bw, bh = cv2.boundingRect(hull); (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(hull)
    crop, mask, g = B.cut(img, (hull, (x + bw / 2.0, y + bh / 2.0), B.PAD * max(bw, bh), (rcx, rcy), B.PAD * max(rw, rh), float(ang) % 90.0), "mask", 256, 1 / 2.25)
    o = net(np.ascontiguousarray((crop[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None])); am = np.asarray(o[im]).reshape(256, 256)
    maps.append(cv2.resize(am, (64, 64), interpolation=cv2.INTER_AREA)); frames.append(k); geoms.append([g["cx"], g["cy"], g["side"]]); scores.append(float(am[mask > 0].max()))
np.savez_compressed(out / f"heat_{a.key}.npz", maps=np.array(maps, np.float16), frame=np.array(frames), geom=np.array(geoms, np.float32), score=np.array(scores, np.float32))
print(f"{a.key}: {len(frames)} frames in {time.time() - t0:.1f} s; outputs {names}; map on the brick: median of the frame peaks {np.median(scores):.3f}, highest {max(scores):.3f}")
