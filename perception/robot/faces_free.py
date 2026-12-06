r"""Brick pose in every frame of a scan where the whole arm moves (three-point scan), for faces3d.py.

    python faces_free.py SCAN_DIR OUT_DIR      -> OUT_DIR/poses.npz, OUT_DIR/maps.npz (if SCAN_DIR has heat.bin), OUT_DIR/fit.mp4

The camera's place comes from the joint readings (arm model + hand-eye). The brick stands still on the table, studs up:
its place and its turn about the vertical are fitted once to the outlines of all frames, then every frame gets a small
correction fitted to its own outline (the arm model is a few millimetres off).
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from perception.inspect360 import Camera
from perception.inspect360.model import BRICK
from perception.inspect360.orbit import Outline, model_hull
from perception.inspect360.segment import brick_mask
from perception.inspect360.track import FrameResult, visibility, face_roles, _iou
from perception.inspect360.render import draw
scan, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); C = Camera.wrist_640x480()
S = np.load(scan / "sweep_states.npy"); P = json.load(open(scan / "plan.json")); p0 = np.array(P["brick_mm"][:2] + [BRICK.corners[:, 2].mean() + 0.0])
Tc = [cam_pose({j: kin.ticks_to_rad(j, units_to_ticks(j, u)) for j, u in zip(JOINTS, r[2:7])}) for r in S]
cap = cv2.VideoCapture(str(scan / "sweep_wrist.mp4")); O, imgs, near, colour, cols = {}, [], None, None, []
for i in range(len(S)):
    ok, f = cap.read()
    if not ok: break
    imgs.append(f); pf = P["frames"][min(len(P["frames"]) - 1, int(round(S[i, 1] * 30)))]
    b = brick_mask(f, near=np.array(pf["px"], float) if near is None else near, colour=colour)
    if b is None: continue
    near = b.centre; cols.append(b.colour); colour = np.median(cols, 0) if len(cols) >= 15 else colour; O[i] = Outline(0.0, b, f.shape[:2])
half = float(np.ptp(BRICK.corners[:, 2]) / 2)


def pose(x, i, lagged=None):
    """Brick axes and centre in the camera frame of frame i, for the brick at x = (x, y, z of its centre in mm, yaw)."""
    T = Tc[i] if lagged is None else lagged; Rw = Rotation.from_euler("z", x[3]).as_matrix(); Rc = T[:3, :3].T
    return Rc @ Rw, Rc @ (np.array(x[:3]) - T[:3, 3] * 1000)


def fit_all():
    pick = [i for i in sorted(O) if O[i].ok.mean() > 0.6][::6]; best = None
    for yaw in np.radians([0, 22.5, 45, 67.5]):
        s = least_squares(lambda x: np.concatenate([O[i].residuals(C, *pose(x, i)) for i in pick]), [p0[0], p0[1], half, yaw], x_scale=[2, 2, 2, 0.05], diff_step=1e-4, loss="soft_l1", f_scale=3.0, max_nfev=60)
        e = float(np.abs(s.fun).mean())
        if best is None or e < best[0]: best = (e, s.x, len(pick))
    return best
best = fit_all(); x = best[1]
# second look: the brick is the blob where the arm model expects it (a blue bowl comes into view at the third point)
O = {}; off = np.zeros(2)
for i, f in enumerate(imgs):
    R, t = pose(x, i); mh = model_hull(C, R, t); c = mh.mean(0); am = cv2.contourArea(mh.astype(np.float32)); b = brick_mask(f, near=c + off, colour=colour)
    if b is not None and np.hypot(*(b.centre - c - off)) < 45 and np.hypot(*(b.centre - c)) < 150 and 0.5 * am < b.area < 1.8 * am: O[i] = Outline(0.0, b, f.shape[:2]); off = b.centre - c
best = fit_all(); x = best[1]
print(f"brick on the table: centre ({x[0]:.1f}, {x[1]:.1f}, {x[2]:.1f}) mm (plan {P['brick_mm'][:2]}), turned {np.degrees(x[3]) % 90:.1f} deg; outline error {best[0]:.1f} px over {best[2]} frames; brick outlined in {len(O)} of {len(imgs)} frames")
# per frame: small correction on top, started from the neighbour's, held close to it
w, w0 = np.array([120.0, 120, 120, 3, 3, 2]), np.array([60.0, 60, 60, 0.1, 0.1, 0.1]); D = np.zeros((len(imgs), 6)); d = np.zeros(6)
for i in range(len(imgs)):
    if i in O and O[i].ok.mean() >= 0.5:
        R, t = pose(x, i)
        d = least_squares(lambda v: np.concatenate([O[i].residuals(C, Rotation.from_rotvec(v[:3]).as_matrix() @ R, t + v[3:]), (v - d) * w, v * w0]), d, x_scale=[0.05] * 3 + [2] * 3, diff_step=1e-4, loss="soft_l1", f_scale=2.0, max_nfev=25).x
    D[i] = d
res, poses = [], []
for i in range(len(imgs)):
    R, t = pose(x, i); R, t = Rotation.from_rotvec(D[i, :3]).as_matrix() @ R, t + D[i, 3:]; poses.append((R, t)); fa, ed, ci = visibility(R, t)
    res.append(FrameResult(i, float(S[i, 6]), R, t, C.project(BRICK.corners @ R.T + t), fa, ed, ci, _iou(model_hull(C, R, t), O[i].hull) if i in O else float("nan"), i in O))
roles = face_roles(poses); iou = np.array([r.iou for r in res])
print(f"overlap of the model with the brick's outline: median {np.nanmedian(iou):.3f}, worst tenth {np.nanpercentile(iou, 10):.3f}, frames at 0.93 or more: {(iou >= 0.93).sum()} of {len(res)}; correction up to {np.degrees(np.abs(D[:, :3]).max()):.1f} deg, {np.abs(D[:, 3:]).max():.1f} mm")
np.savez(out / "poses.npz", scan=scan.name, frame=np.arange(len(res)), roll=S[:len(res), 6], R=np.array([r.R for r in res]), t=np.array([r.t for r in res]), corners=np.array([r.corners for r in res]), iou=iou, roles=json.dumps(roles))
if (scan / "heat.bin").exists():
    H = json.load(open(scan / "heat.json")); m = np.frombuffer((scan / "heat.bin").read_bytes(), np.uint8).reshape(-1, H["side"], H["side"]).astype(np.float32) / 255 * H["vmax"]
    k = [f["i"] for f in H["frames"] if f["geom"]]; np.savez(out / "maps.npz", maps=m[k].astype(np.float16), scan=np.array([scan.name] * len(k)), frame=np.array(k), geom=np.array([H["frames"][i]["geom"] + [0.0] for i in k]))
    print(f"anomaly maps: {len(k)} frames, threshold {H['threshold']}")
vw = cv2.VideoWriter(str(out / "fit.mp4"), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), 30, (1280, 480))
for r, f in zip(res, imgs):
    r.roles = roles; g = draw(f.copy(), r); cv2.putText(g, "overlap %.2f" % r.iou, (8, 470), 0, 0.55, (0, 255, 0) if r.iou >= 0.93 else (0, 0, 255), 2); vw.write(np.hstack([f, g]))
vw.release(); n = np.linspace(0, len(res) - 1, 8).astype(int)
cv2.imwrite(str(out / "fit_sheet.jpg"), np.vstack([np.hstack([cv2.resize(draw(imgs[i].copy(), res[i]), (480, 360)) for i in n[:4]]), np.hstack([cv2.resize(draw(imgs[i].copy(), res[i]), (480, 360)) for i in n[4:]])]))
