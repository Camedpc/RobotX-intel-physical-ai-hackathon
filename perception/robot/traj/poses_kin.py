r"""Where the brick is in every frame of a recorded path, from the arm's joint readings (no tracker).

    python poses_kin.py SCAN_DIR        -> SCAN_DIR/poses.npz, SCAN_DIR/poses_sheet.jpg

The brick does not move during a scan and the camera's place is known from the joints, so one brick pose on the table
(x, y, height, turn about the vertical) is fitted to the blue outline over 30 frames. Then each frame gets a small
correction of the camera's direction and distance (the arm sags a little, differently along the path) so that the box sits on the outline.
Assumes the brick stands on its base or on its studs (not on a side wall).
poses.npz: frame, R, t (camera <- brick, mm), shift (camera correction: degrees, distance %), iou (box against blue outline, after the correction),
centre (blue blob centre, px), brick (x, y, z mm, turn deg), q (joints, rad).
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from common import JOINTS, cam, cam_pose
from perception.inspect360.model import BRICK
import brick_colour
HUE = [104.0]      # the brick's hue, read from the scan (brick_colour.hue_of), never declared
C = BRICK.corners.astype(float)


def blob(img, near):
    m = brick_colour.mask(img, HUE[0])
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    ok = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 1500]
    if not ok: return None
    i = min(ok, key=lambda i: np.hypot(*(cen[i] - near)))
    if np.hypot(*(cen[i] - near)) > 150: return None
    ys, xs = np.nonzero(lab == i); return cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)).reshape(-1, 2).astype(np.float32)


def pose(Tc, b):
    """camera <- brick for the brick at b = (x, y, z mm, turn rad) on the table; Tc = base <- camera, metres."""
    c, s = np.cos(b[3]), np.sin(b[3]); Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); Rc = Tc[:3, :3]
    return Rc.T @ Rb, Rc.T @ (np.array(b[:3]) - 1000 * Tc[:3, 3])


def box(Tc, b):
    R, t = pose(Tc, b); pc = C @ R.T + t
    return cam.project(pc).astype(np.float32) if (pc[:, 2] > 20).all() else None


def iou(hull, px, shift=(0, 0)):
    a = np.zeros((240, 320), np.uint8); c = np.zeros((240, 320), np.uint8); cv2.fillConvexPoly(a, np.round(hull / 2).astype(np.int32), 1)
    cv2.fillConvexPoly(c, np.round((cv2.convexHull(px).reshape(-1, 2) + shift) / 2).astype(np.int32), 1); u = (a | c).sum()
    return float((a & c).sum()) / u if u else 0.0


if __name__ == "__main__":
    out = Path(sys.argv[1]); rows = np.load(out / "sweep_states.npy"); P = json.load(open(out / "plan.json")); b0 = np.array(P["brick_mm"][:2])
    Tc = [cam_pose(dict(zip(JOINTS, r[8:13]))) for r in rows]; cap = cv2.VideoCapture(str(out / "sweep_wrist.mp4")); hulls, imgs = [], {}
    G = [box(T, [b0[0], b0[1], 9.6, 0.0]) for T in Tc]; HUE[0] = brick_colour.hue_of(out, [None if g is None else g.mean(0) for g in G]); print(f"brick colour read from the pictures: {brick_colour.name(HUE[0])} (hue {HUE[0]:.0f})")
    keep = set(np.linspace(0, len(rows) - 1, 12).astype(int).tolist())
    for i in range(len(rows)):
        ok, img = cap.read()
        if not ok: hulls.append(None); continue
        g = box(Tc[i], [b0[0], b0[1], 9.6, 0.0]); hulls.append(None if g is None else blob(img, g.mean(0)))
        if i in keep: imgs[i] = img
    use = [i for i in np.linspace(0, len(rows) - 1, 30).astype(int) if hulls[i] is not None]
    def cost(v):
        s = 0.0
        for i in use:
            px = box(Tc[i], v); s += 0.0 if px is None else iou(hulls[i], px)
        return -s / len(use)
    best = min(([b0[0], b0[1], 9.6, np.radians(a)] for a in range(0, 90, 6)), key=cost)
    r = minimize(cost, best, method="Nelder-Mead", options=dict(initial_simplex=[np.array(best) + d for d in ([0, 0, 0, 0], [4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 0.1])], xatol=0.05, fatol=1e-4, maxiter=400)); b = r.x
    # per frame: a small turn of the camera (3 angles) and a small change of distance, so that the box sits on the outline
    def fix(Ri, ti, v):
        dR = cv2.Rodrigues(np.array(v[:3], float))[0]; return dR @ Ri, (dR @ ti) * (1 + v[3])
    def hexa(Ri, ti):
        pc = C @ Ri.T + ti; return cam.project(pc).astype(np.float32) if (pc[:, 2] > 20).all() else None
    R, t, sh, io, ce = [], [], [], [], []; prev = np.zeros(4)
    for i in range(len(rows)):
        Ri, ti = pose(Tc[i], b); px = hexa(Ri, ti)
        if hulls[i] is None or px is None: R.append(Ri); t.append(ti); sh.append([0, 0]); io.append(0.0); ce.append([-1, -1]); continue
        M = cv2.moments(hulls[i]); c1 = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]); M = cv2.moments(cv2.convexHull(px)); d = c1 - np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        def c(v):
            q = hexa(*fix(Ri, ti, v)); return 1.0 if q is None else 1 - iou(hulls[i], q) + 0.02 * float(np.abs(v - prev).sum())
        starts = [np.array([-d[1] / cam.fy, d[0] / cam.fx, 0, 0]), prev]; v0 = min(starts, key=c)
        v = minimize(c, v0, method="Nelder-Mead", options=dict(initial_simplex=[v0 + e for e in ([0, 0, 0, 0], [.02, 0, 0, 0], [0, .02, 0, 0], [0, 0, .05, 0], [0, 0, 0, .04])], xatol=1e-3, fatol=1e-4, maxiter=120)).x
        Rf, tf = fix(Ri, ti, v); prev = v; R.append(Rf); t.append(tf); q = hexa(Rf, tf); io.append(iou(hulls[i], q)); ce.append(c1.tolist()); sh.append([np.degrees(np.linalg.norm(v[:3])), 100 * v[3]])
    io = np.array(io); sh = np.array(sh)
    np.savez_compressed(out / "poses.npz", frame=np.arange(len(rows)), R=np.array(R), t=np.array(t), shift=sh, iou=io, centre=np.array(ce), brick=np.r_[b[:3], np.degrees(b[3]) % 90], q=rows[:, 8:13], hue=HUE[0])
    tiles = []
    for i in sorted(imgs):
        im = imgs[i].copy(); px = hexa(R[i], t[i])
        if px is not None:
            for e in ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)): cv2.line(im, tuple(np.round(px[e[0]]).astype(int).tolist()), tuple(np.round(px[e[1]]).astype(int).tolist()), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(im, f"{rows[i, 1]:.1f} s  fit {io[i]:.2f}  camera corrected {sh[i][0]:.1f} deg", (6, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(cv2.resize(im, (320, 240)))
    cv2.imwrite(str(out / "poses_sheet.jpg"), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, 12, 4)]))
    print(f"brick at x {b[0]:.0f} y {b[1]:.0f} mm (placing said {b0[0]:.0f} {b0[1]:.0f}), centre {b[2]:.0f} mm above the table, turned {np.degrees(b[3]) % 90:.0f} deg | box on outline: median {np.median(io):.2f}, {int((io >= 0.9).sum())} of {len(io)} frames at 0.90 or more | camera direction corrected by {np.median(sh[:, 0]):.1f} deg (median), {sh[:, 0].max():.1f} at most")
