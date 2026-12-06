r"""Anomaly heat of one three-point scan (run with a Python that has OpenVINO: C:\Users\camille\code\.venv-station-x64).

    python heat.py outputs\scans3\NAME

Writes in the scan folder: frames/NNN.jpg (every recorded frame), heat.bin (one 64x64 uint8 map per frame, 255 = vmax),
heat.json (per frame: time, point, crop square in the image, highest heat on the brick; threshold, vmax, model name).

The model is read from outputs/scans3/model/ : embed.onnx (or embed.xml; normalised RGB 256x256 crop -> patch embedding)
and memory_bank.npy (PatchCore). Optional threshold.json {"threshold": x}. Without a model only the frames are written.
"""
import csv, json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "outputs/anomalib_sweep/code_export")); sys.dont_write_bytecode = True
import brick_crop as B
MODEL = ROOT / "outputs/scans3/model"; SIZE, SIDE = 256, 64
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def find(frame, guess):
    """The blue blob nearest to where the plan expects the brick; same result layout as brick_crop.find_brick."""
    h, w = frame.shape[:2]; m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (B.HUE_LO, B.SAT_MIN, B.VAL_MIN), (B.HUE_HI, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    best, bd = None, 0.45 * h
    for i in range(1, n):
        d = float(np.hypot(cen[i, 0] - guess[0], cen[i, 1] - guess[1]))
        if st[i, cv2.CC_STAT_AREA] >= 2000 and d < bd: best, bd = i, d
    if best is None: return None
    ys, xs = np.nonzero(lab == best); hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)).reshape(-1, 2).astype(np.float32)
    x, y, bw, bh = cv2.boundingRect(hull); (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(hull)
    return hull, (x + bw / 2.0, y + bh / 2.0), B.PAD * max(bw, bh), (rcx, rcy), B.PAD * max(rw, rh), float(ang) % 90.0


class Model:
    def __init__(self):
        import openvino as ov
        f = next(p for p in (MODEL / "embed.xml", MODEL / "embed.onnx") if p.exists())
        self.net = ov.Core().compile_model(str(f), "CPU"); self.bank = np.load(MODEL / "memory_bank.npy").astype(np.float32); self.b2 = (self.bank ** 2).sum(1)
        self.name = f.name + " + memory bank of %d" % len(self.bank)

    def maps(self, crops):
        """crops: list of BGR uint8 256x256 -> anomaly maps (n, 256, 256), as anomalib's PatchCore computes them."""
        out = []
        for i in range(0, len(crops), 8):
            x = ((np.stack(crops[i:i + 8])[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)
            e = self.net(np.ascontiguousarray(x))[0]; n, c, hh, ww = e.shape; e = e.transpose(0, 2, 3, 1).reshape(-1, c)
            d = np.sqrt(np.maximum((e ** 2).sum(1)[:, None] + self.b2[None] - 2 * e @ self.bank.T, 0).min(1)).reshape(n, hh, ww)
            out += [cv2.GaussianBlur(cv2.resize(p, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST), (33, 33), 4, borderType=cv2.BORDER_REFLECT_101) for p in d]
        return np.stack(out)


def threshold():
    """Highest heat a good brick gave on a frame (99.5 % of the held-out good frames of the earlier scans)."""
    if (MODEL / "threshold.json").exists(): return float(json.load(open(MODEL / "threshold.json"))["threshold"]), "set in model/threshold.json"
    v = [float(r["score_in_brick"]) for p in (ROOT / "outputs/anomalib_sweep/resultats/anom_maps_v1").glob("*/480_patchcore*/scores.csv") for r in csv.DictReader(open(p)) if r["label"] == "good"]
    return (float(np.percentile(v, 99.5)), "99.5 % of the good frames of the earlier vertical-turn scans") if v else (10.0, "default")


if __name__ == "__main__":
    out = Path(sys.argv[1]); P = json.load(open(out / "plan.json")); rows = np.load(out / "sweep_states.npy"); (out / "frames").mkdir(exist_ok=True)
    has = (MODEL / "memory_bank.npy").exists() and ((MODEL / "embed.onnx").exists() or (MODEL / "embed.xml").exists()); model = Model() if has else None
    cap = cv2.VideoCapture(str(out / "sweep_wrist.mp4")); fr, crops, masks, at = [], [], [], []
    for i in range(len(rows)):
        ok, img = cap.read()
        if not ok: break
        cv2.imwrite(str(out / "frames" / f"{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82]); t = float(rows[i, 1]); pf = P["frames"][min(len(P["frames"]) - 1, int(round(t * 30)))]
        rec = dict(i=i, t=round(t, 2), point=int(1 + (t >= P["cut_s"][0]) + (t >= P["cut_s"][1])), geom=None, score=None); fr.append(rec)
        f = find(img, pf["px"])
        if f is None: continue
        c, m, g = B.cut(img, f, "mask", SIZE, 1 / 2.25); rec["geom"] = [round(g["cx"], 1), round(g["cy"], 1), g["side"]]; crops.append(c); masks.append(m); at.append(i)
    thr, why = threshold(); vmax = 1.6 * thr; heat = np.zeros((len(fr), SIDE, SIDE), np.uint8)
    if model and crops:
        M = model.maps(crops)
        for k, i in enumerate(at):
            fr[i]["score"] = round(float(M[k][masks[k] > 0].max()), 2) if (masks[k] > 0).any() else None
            heat[i] = np.clip(cv2.resize(M[k], (SIDE, SIDE), interpolation=cv2.INTER_AREA) / vmax * 255, 0, 255)
    (out / "heat.bin").write_bytes(heat.tobytes())
    json.dump(dict(model=model.name if model else None, threshold=round(thr, 2), threshold_from=why, vmax=round(vmax, 2), side=SIDE, frames=fr), open(out / "heat.json", "w"))
    sc = [f["score"] for f in fr if f["score"] is not None]
    print(f"{len(fr)} frames, brick found on {len(at)}; " + (f"highest heat {max(sc):.1f}, {sum(s > thr for s in sc)} frames above {thr:.1f}" if sc else "no model in outputs/scans3/model: frames only"))
