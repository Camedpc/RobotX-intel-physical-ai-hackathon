r"""Where the brick is in every frame of a recorded path, whichever way it lies: studs up, studs down or on a side wall.

    python poses_any.py SCAN_DIR [OUT_DIR]      -> OUT_DIR/poses.npz, poses_sheet.jpg, poses.json   (OUT_DIR = SCAN_DIR if not given)

Same idea as poses_kin.py (the brick does not move, the camera's place is known from the joints, then each frame gets a
small correction of the camera because the arm's kinematics are a few degrees and millimetres off), with these differences:
  1. the model is the box AND its four studs (4.5 mm high, 9.4 mm across), so the outline is right when the studs stick out sideways;
  2. the way the brick lies is not assumed: "studs_up", "studs_down" and "side" (stud face pointing to any of 360 deg) are all
     fitted, and the outline tells standing from lying and, lying, which way the studs point; up against down, which the outline
     barely tells, is decided by looking at the face on top (hollow stud rings, or the tube of the hollow face: see top_face());
  3. the outline is the coloured blob itself, not its convex hull, scored so that a patch of tape or a highlight missing from
     the colour mask does not pull the model inwards (see Obs.score()); the blob includes the brick's dark parts (inside of the
     hollow face) and the pieces a glare cuts off (see colour_mask(), Obs); a pale brick gets a lower saturation threshold (colour_thr());
  4. the per-frame correction has 7 numbers, not 4 (see fix()): the camera may also move round the brick. With the camera turning on
     itself only, the outline could be matched while the faces inside it were up to 10 px off, because the camera's height above the
     table is not what the joints say; the correction is then smoothed along the path and frames that stand apart are marked (fit_frames()).
poses.npz keeps what heat_ov.py and unfold.py read: frame, R, t (camera <- brick, mm), shift (degrees the camera turned on itself,
distance %, and added here: degrees the brick was turned), iou (model outline against the coloured blob), centre (blob centre, px),
brick (x, y, z mm, turn deg: 0-90 standing, 0-360 lying, where the stud face points), q, hue. It adds: lie, Rb (table <- brick rotation),
fit (the robust outline score that was optimised, 0.5 or less = frame not to be used; unfold6.py reads it), iou_box (hull of the box
against hull of the blob, the number poses_kin.py reports), edge_px, edge_n (independent check, see edge_check()), scores (outline
score as studs_up, studs_down, side, side with the studs pointing the other way), top (stud holes, tube ring, evidence for studs up),
top_tex (the top face flattened, for a look), thr (saturation threshold used). poses.json: the same in short, and "sure": false when up against
down was decided on thin evidence (under 0.5: tape over the tube of the hollow face, typically).
The fitted z is not the brick's real height above the table: it absorbs the error on the camera's height (often 10 mm or more).
"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
from perception.inspect360.model import BRICK, EDGES, FACE_CORNERS, FACE_NORMALS
import brick_colour
W, H, SH, SR, SP = BRICK.width, BRICK.height, BRICK.stud_height, BRICK.stud_radius, BRICK.stud_pitch
C = BRICK.corners.astype(float); _a = np.linspace(0, 2 * np.pi, 16, endpoint=False); _ring = np.stack([np.cos(_a), np.sin(_a), np.zeros(16)], 1) * SR
STUDS = [(sx * SP / 2, sy * SP / 2) for sx in (-1, 1) for sy in (-1, 1)]
RIMS = np.array([[_ring + (x, y, H / 2 + SH), _ring + (x, y, H / 2)] for x, y in STUDS])      # (4 studs, top/base, 16, 3)
PTS = np.vstack([C, RIMS.reshape(-1, 3)])                                                      # 8 corners then 4 x 32 stud points
# table <- brick before the turn about the vertical, and the height of the box centre above the table
LIES = {"studs_up": (np.eye(3), H / 2), "studs_down": (np.diag([1.0, -1.0, -1.0]), H / 2 + SH), "side": (np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]), W / 2)}
PAD = 30


def chroma(img, hue):
    """How much of the brick's colour each pixel carries (saturation along the brick's hue, 0-255), hue distance (0-90), brightness."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32); dh = np.radians((hsv[..., 0] - hue) * 2); return hsv[..., 1] * np.cos(dh), np.abs(np.degrees(np.arctan2(np.sin(dh), np.cos(dh)))) / 2, hsv[..., 2]


def colour_thr(imgs, hue, near):
    """The saturation a pixel needs to count as brick: 55 as in brick_colour.mask for a vivid brick, down to 30 for a pale one
    (beige: its shaded walls are at 35-50, the table and the fingers under 20). Read from the pictures, where the brick is expected."""
    v = []
    for img, c in zip(imgs, near):
        if img is None or c is None: continue
        ch, dh, val = chroma(img, hue); y, x = np.ogrid[0:480, 0:640]; sel = (np.hypot(x - c[0], y - c[1]) < 60) & (dh <= 11) & (ch >= 25) & (val >= 40)
        if sel.sum() > 400: v.append(float(np.median(ch[sel])))
    return float(np.clip(0.45 * np.median(v), 30, 55)) if v else 55.0


def colour_mask(img, hue, thr, parts=None):
    """The brick-coloured pixels. Blue: brick_colour.mask unchanged. Others: saturation along the brick's hue >= thr, hue within 13.
    Plus, for every colour, the brick's dark parts (inside of the hollow face, deep shade: brightness 12 to 60), where the hue
    drifts: hue within 18. Without them a brick showing its hollow face loses that face from its outline.
    parts: chroma(img, hue) if already computed."""
    ch, dh, val = parts if parts is not None else chroma(img, hue); dark = (val >= 12) & (val < 60) & (ch >= thr) & (dh <= 18)
    if 96 <= hue <= 118: return brick_colour.mask(img, hue) | (dark.astype(np.uint8) * 255)
    return (((ch >= thr) & (dh <= 13) & (val >= 40)) | dark).astype(np.uint8) * 255


def Rb_of(lie, yaw): c, s = np.cos(yaw), np.sin(yaw); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ LIES[lie][0]


def pose(Tc, lie, b):
    """camera <- brick for the brick lying `lie` at b = (x, y, z mm, turn rad); Tc = base <- camera, metres."""
    Rc = Tc[:3, :3]; return Rc.T @ Rb_of(lie, b[3]), Rc.T @ (np.array(b[:3], float) - 1000 * Tc[:3, 3])


def fix(R, t, v):
    """The per-frame correction of where the camera is, 7 numbers: a small turn of the camera on itself (3 angles: moves the
    brick in the picture), a change of distance, and a small turn of the brick on itself (3 angles: the same as moving the camera
    round the brick, it changes which faces show and how much)."""
    dR = cv2.Rodrigues(np.array(v[:3], float))[0]; return dR @ R @ cv2.Rodrigues(np.array(v[4:7], float))[0], (dR @ t) * (1 + v[3])


def polys(cam, R, t):
    """The model's outline as convex pieces in pixels: the box, then each stud (None when behind the camera)."""
    pc = PTS @ R.T + t
    if (pc[:, 2] < 20).any(): return None
    px = cam.project(pc).astype(np.float32); return [cv2.convexHull(px[:8]).reshape(-1, 2)] + [cv2.convexHull(px[8 + 32 * k:40 + 32 * k]).reshape(-1, 2) for k in range(4)]


def paint(ps, roi, shift=(0, 0)):
    x0, y0, w, h = roi; m = np.zeros((h, w), np.uint8)
    for p in ps: cv2.fillConvexPoly(m, np.round((p + shift - (x0, y0)) * 8).astype(np.int32), 1, lineType=8, shift=3)
    return m


class Obs:
    """What one frame shows of the brick: S the coloured blob (holes filled), Hl its convex hull, both cut to roi.
    The blob is the coloured piece nearest to where the brick is expected, plus every coloured piece within 20 px of it, plus
    every coloured piece within 60 px that a glare (pixels 35 brighter than the picture's median) links to it: a wall that
    mirrors the lamp turns white and cuts the brick's colour in two or three, and all the pieces are the brick."""
    def __init__(self, img, hue, near, thr=55.0):
        self.ok = False; parts = chroma(img, hue); m = colour_mask(img, hue, thr, parts)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        ok = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 1500]
        if not ok: return
        i = min(ok, key=lambda i: np.hypot(*(cen[i] - near)))
        if np.hypot(*(cen[i] - near)) > 150: return
        dist = cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 3); val = parts[2]; nb, lb = cv2.connectedComponents(((m > 0) | (val >= np.median(val) + 35)).astype(np.uint8), connectivity=8); mine = lb[lab == i][0]
        join = [k for k in np.unique(lab[dist <= 60]) if k and st[k, cv2.CC_STAT_AREA] >= 150 and (dist[lab == k].min() <= 20 or lb[lab == k][0] == mine)]; blob = np.isin(lab, join).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(blob); x0, y0 = max(x - PAD, 0), max(y - PAD, 0); x1, y1 = min(x + w + PAD, 640), min(y + h + PAD, 480); self.roi = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        blob = blob[y0:y1, x0:x1]; cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); self.S = np.zeros_like(blob); cv2.drawContours(self.S, cs, -1, 1, -1)
        self.hull = cv2.convexHull(np.vstack(cs)).reshape(-1, 2).astype(np.float32) + (x0, y0); self.Hl = np.zeros_like(blob); cv2.fillConvexPoly(self.Hl, np.round(self.hull - (x0, y0)).astype(np.int32), 1)
        M = cv2.moments(self.Hl, True); self.c = np.array([M["m10"] / M["m00"] + x0, M["m01"] / M["m00"] + y0]); self.area = float(cv2.countNonZero(self.S)); self.noH = 1 - self.Hl; self.edge = bool(x <= 1 or y <= 1 or x + w >= 639 or y + h >= 479); self.ok = True

    def score(self, ps, shift=(0, 0)):
        """1 = the model outline is the brick's. Counted against it: model outside the blob's hull, blob outside the model.
        (A model pixel inside the hull but not coloured costs nothing: tape, a highlight, the gap between two studs.)"""
        if ps is None: return 0.0
        M = paint(ps, self.roi, shift); both = cv2.countNonZero(cv2.bitwise_and(M, self.S)); return 1.0 - (cv2.countNonZero(cv2.bitwise_and(M, self.noH)) + self.area - both) / max(cv2.countNonZero(M) + self.area - both, 1.0)

    def iou(self, ps):
        if ps is None: return 0.0
        M = paint(ps, self.roi); both = cv2.countNonZero(cv2.bitwise_and(M, self.S)); return both / max(cv2.countNonZero(M) + self.area - both, 1.0)

    def iou_box(self, ps):
        if ps is None: return 0.0
        M = paint(ps[:1], self.roi); both = cv2.countNonZero(cv2.bitwise_and(M, self.Hl)); return both / max(cv2.countNonZero(M) + cv2.countNonZero(self.Hl) - both, 1.0)


def centre_of(ps): M = cv2.moments(ps[0]); return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])


def fit_static(cam, Tc, obs, use, lie, b0, yaws):
    """One brick pose for the whole scan under one lie. Each frame's model is first slid onto the blob's centre (the arm's sag
    moves it by tens of pixels), the outline is scored there, and the slides themselves are kept small by x, y, z."""
    def cost(v):
        s = 0.0
        for i in use:
            ps = polys(cam, *pose(Tc[i], lie, v))
            if ps is None: continue
            d = obs[i].c - centre_of(ps); s += obs[i].score(ps, d) - 0.15 * min(float(np.hypot(*d)) / 100.0, 1.0)
        return -s / len(use)
    z = LIES[lie][1]; best = min(([b0[0], b0[1], z, a] for a in yaws), key=cost)
    r = minimize(cost, best, method="Nelder-Mead", options=dict(initial_simplex=[np.array(best) + d for d in ([0, 0, 0, 0], [4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 0.1])], xatol=0.05, fatol=1e-4, maxiter=300))
    return r.x, -r.fun


def fit_frames(cam, Tc, obs, lie, b, frames, retry=True, turn=True, smooth=False):
    """Per frame: the small camera correction (see fix) that puts the model outline on the blob. -> {i: (R, t, v, score)}
    Starts at the middle frame and walks out both ways, each frame starting from its neighbour's correction; a frame that
    still fits badly is tried again from other turns about the line of sight and other distances. turn=False: camera turn and distance only.
    smooth=True: a second pass. The camera's error changes slowly along the path, the outline's noise does not: every frame is fitted
    again, pulled towards the median correction of its 15 neighbours, so a frame whose outline says little (or lies: glare) follows them."""
    out = {}; frames = [i for i in frames if obs[i].ok]; mid = len(frames) // 2; Z = np.zeros(7)
    STEP = np.array([.02, .02, .05, .04, .06, .06, .06])
    for seq in (frames[mid:], frames[mid - 1::-1] if mid else []):
        prev = out[frames[mid]][2] if frames[mid] in out else Z
        for i in seq:
            Ri, ti = pose(Tc[i], lie, b); ps = polys(cam, Ri, ti)
            if ps is None: continue
            o = obs[i]
            def c(v): return 1.0 - o.score(polys(cam, *fix(Ri, ti, v))) + 0.02 * float(np.abs(v - prev).sum())
            def aim(rz, s, base=Z):
                """the correction that turns by rz about the line of sight, changes the distance by s, and puts the model's centre on the blob's"""
                v = base.copy(); v[:4] = (0, 0, rz, s); q = polys(cam, *fix(Ri, ti, v))
                if q is None: return v
                d = o.c - centre_of(q); v[:3] = cv2.Rodrigues(cv2.Rodrigues(np.array([-d[1] / cam.fy, d[0] / cam.fx, 0.0]))[0] @ cv2.Rodrigues(np.array([0, 0, rz], float))[0])[0].ravel(); return v
            def go(v0, k, it):
                """Nelder-Mead over the first k numbers of the correction, the others kept."""
                f = lambda x: c(np.r_[x, v0[k:]]); x = minimize(f, v0[:k], method="Nelder-Mead", options=dict(initial_simplex=[v0[:k]] + [v0[:k] + np.eye(k)[j] * STEP[j] for j in range(k)], xatol=1e-3, fatol=1e-4, maxiter=it)).x; return np.r_[x, v0[k:]]
            v = go(min([aim(0, 0, prev), prev], key=c), 4, 150)
            if retry and c(v) > 0.08:
                for v0 in sorted((aim(rz, s) for rz in (-0.2, -0.1, 0, 0.1, 0.2) for s in (-0.12, 0, 0.12)), key=c)[:3]:
                    v2 = go(v0, 4, 150)
                    if c(v2) < c(v): v = v2
            if turn: v = go(v, 7, 400)
            Rf, tf = fix(Ri, ti, v); prev = v; out[i] = (Rf, tf, v, o.score(polys(cam, Rf, tf)))
    if smooth and len(out) > 15:
        ks = [i for i in frames if i in out]; V = np.array([out[i][2] for i in ks])
        for n, i in enumerate(ks):
            Ri, ti = pose(Tc[i], lie, b); o = obs[i]; vm = np.median(V[max(n - 7, 0):n + 8], 0)
            def c(v): return 1.0 - o.score(polys(cam, *fix(Ri, ti, v))) + 0.05 * float(np.abs(v - vm).sum())
            v0 = min([V[n], vm], key=c); v = minimize(c, v0, method="Nelder-Mead", options=dict(initial_simplex=[v0] + [v0 + np.eye(7)[j] * STEP[j] * 0.5 for j in range(7)], xatol=1e-3, fatol=1e-4, maxiter=300)).x
            Rf, tf = fix(Ri, ti, v); out[i] = (Rf, tf, v, o.score(polys(cam, Rf, tf)))
        # a frame whose correction stands apart from the scan's (distance by 15 % or more) or from its neighbours' (distance by 5 %, turn of
        # the brick by 10 deg or more) has locked onto something else than the whole brick (part of it hidden by glare or shade): its score is not to be trusted
        V2 = np.array([out[i][2] for i in ks]); s0 = np.median(V2[:, 3])
        for n, i in enumerate(ks):
            vm = np.median(V2[max(n - 7, 0):n + 8], 0); off = np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(V2[n, 4:7])[0] @ cv2.Rodrigues(vm[4:7])[0].T)[0]))
            if abs(V2[n, 3] - s0) > 0.15 or abs(V2[n, 3] - vm[3]) > 0.05 or off > 10: out[i] = out[i][:3] + (min(out[i][3], 0.5),)
    return out


def rings(tex, cx, cy, mm, r=np.arange(0, 9.01, 0.75)):
    """Brightness of a face picture on circles round (cx, cy) mm (mm per px `mm`, centre of the picture = 0, 0), radii r:
    the median round each circle, so that a patch of tape or a highlight on part of the circle does not count."""
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False); n = tex.shape[0]
    x = ((cx + r[:, None] * np.cos(a)) / mm + n / 2 - 0.5).astype(np.float32); y = (n / 2 - 0.5 - (cy + r[:, None] * np.sin(a)) / mm).astype(np.float32); return np.median(cv2.remap(tex, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 1)


def top_face(cam, imgs, fr, up, outline):
    """Is the face on top the stud face or the hollow one? fr: per-frame poses {i: (R, t, ...)} of a standing brick, `up` says
    which of the model's faces is on top in them; outline = outline score as studs_up minus as studs_down (both with the camera turn and distance only).
    The top face is flattened from every frame (median picture), once in its own plane and once 4.5 mm above it, where stud
    tops would be. Three clues, each cut to +-2 and added, positive = studs up:
      hole  a Duplo stud is a hollow ring: at the four stud places the middle is darker than the rim (brightness at 4.5 mm minus
            inside 1.5 mm, in the picture taken at stud-top height);
      tube  the hollow face has one tube in the middle: a bright ring at 5-6 mm, darker inside and beyond 8 mm (counted against);
            both in units of half the picture's own contrast, so a pale brick weighs like a vivid one;
      outline  studs on top stick out of the box's outline, studs underneath lift it: the outline score of the two models, per 0.002.
    -> dict(hole, tube, contrast, outline, evidence, up, views, tex)"""
    n = 64; mm = W / n; g = (np.arange(n) + 0.5) * mm - W / 2; X, Y = np.meshgrid(g, -g); sgn = 1.0 if up else -1.0; tex = {}
    for d in (0.0, SH):
        P3 = np.stack([X, Y, np.full_like(X, sgn * (H / 2 + d))], -1).reshape(-1, 3); st = []
        for i, f in fr.items():
            if f[3] < 0.85: continue
            px = cam.project(P3 @ f[0].T + f[1]).astype(np.float32); st.append(cv2.remap(cv2.cvtColor(imgs[i], cv2.COLOR_BGR2GRAY), px[:, 0].reshape(n, n), px[:, 1].reshape(n, n), cv2.INTER_LINEAR).astype(np.float32))
        if len(st) < 3: return dict(hole=0.0, tube=0.0, contrast=0.0, outline=round(outline, 4), evidence=round(float(np.clip(outline / 0.002, -2, 2)), 2), up=bool(outline > 0), views=len(st))
        tex[d] = cv2.GaussianBlur(np.median(st, 0), (0, 0), 1.0)
    med = float(np.median(tex[0.0])); core = tex[0.0][4:60, 4:60]; sg = 1.4826 * float(np.median(np.abs(core - np.median(core)))) / med + 0.01
    pc = rings(tex[0.0], 0, 0, mm) / med; tube = float(pc[7:9].mean() - max(pc[:3].mean(), pc[11:].mean())); hole = float(np.median([(lambda q: q[6] - q[:3].mean())(rings(tex[SH], x, y, mm) / med) for x, y in STUDS]))
    ev = float(np.clip((max(hole, 0) - max(tube, 0)) / (0.5 * sg), -2, 2) + np.clip(outline / 0.002, -2, 2))
    return dict(hole=round(hole, 3), tube=round(tube, 3), contrast=round(sg, 3), outline=round(outline, 4), evidence=round(ev, 2), up=bool(ev > 0), views=len(st), tex=np.hstack([tex[0.0], tex[SH]]))


def solve(cam, Tc, imgs, hue, b0, log=print):
    """Everything from the frames: the lie, the static pose, the per-frame poses. -> dict (see the module docstring)."""
    n = len(Tc); near = []
    for T in Tc:
        ps = polys(cam, *pose(T, "studs_up", [b0[0], b0[1], 9.6, 0.0])); near.append(None if ps is None else centre_of(ps))
    thr = colour_thr(imgs[::10], hue, near[::10]); log(f"  colour threshold {thr:.0f}")
    obs = [Obs(imgs[i], hue, near[i], thr) if imgs[i] is not None and near[i] is not None else None for i in range(n)]
    for i in range(n):
        if obs[i] is None: obs[i] = type("No", (), dict(ok=False))()
    good = [i for i in range(n) if obs[i].ok and not obs[i].edge]; use = [good[k] for k in np.unique(np.linspace(0, len(good) - 1, 30).astype(int))] if good else []
    if len(use) < 8: return None
    cand = {}
    for lie, yaws in (("studs_up", np.radians(np.arange(0, 90, 6))), ("studs_down", np.radians(np.arange(0, 90, 6))), ("side", np.radians(np.arange(0, 360, 10)))):
        b, s = fit_static(cam, Tc, obs, use, lie, b0, yaws); fr = fit_frames(cam, Tc, obs, lie, b, use, retry=False, turn=False); cand[lie] = (b, float(np.median([f[3] for f in fr.values()])) if fr else 0.0, fr)
        log(f"  {lie:10s} static {s:.3f}  per-frame median {cand[lie][1]:.3f}  x {b[0]:.0f} y {b[1]:.0f} z {b[2]:.1f} turn {np.degrees(b[3]) % 360:.0f}")
    # the outline tells lying from standing, and which way the studs point when lying; standing, the face on top tells up from down
    top = dict(hole=0.0, tube=0.0, evidence=0.0); bf = cand["side"][0] + np.array([0, 0, 0, np.pi]); ff = fit_frames(cam, Tc, obs, "side", bf, use, retry=False, turn=False); flip = float(np.median([f[3] for f in ff.values()])) if ff else 0.0
    if cand["side"][1] >= max(cand["studs_up"][1], cand["studs_down"][1]): lie = "side"
    else:
        k = max(("studs_up", "studs_down"), key=lambda k: cand[k][1]); top = top_face(cam, imgs, fit_frames(cam, Tc, obs, k, cand[k][0], use, retry=False), k == "studs_up", cand["studs_up"][1] - cand["studs_down"][1]); lie = "studs_up" if top["up"] else "studs_down"
        log(f"  face on top: stud holes {top['hole']:+.2f}, tube ring {top['tube']:+.2f}, outline {top['outline']:+.4f} -> evidence {top['evidence']:+.1f} -> {lie}")
    b = cand[lie][0]; fr = fit_frames(cam, Tc, obs, lie, b, [i for i in range(n) if obs[i].ok], smooth=True)
    R, t, sh, io, fi, ib, ce = [], [], [], [], [], [], []
    for i in range(n):
        if i in fr:
            Rf, tf, v, sc = fr[i]; ps = polys(cam, Rf, tf); R.append(Rf); t.append(tf); sh.append([np.degrees(np.linalg.norm(v[:3])), 100 * v[3], np.degrees(np.linalg.norm(v[4:7]))]); io.append(obs[i].iou(ps)); fi.append(sc); ib.append(obs[i].iou_box(ps)); ce.append(obs[i].c.tolist())
        else:
            Ri, ti = pose(Tc[i], lie, b); R.append(Ri); t.append(ti); sh.append([0, 0, 0]); io.append(0.0); fi.append(0.0); ib.append(0.0); ce.append([-1, -1])
    ep, en = [], []
    for i in range(n):
        o = edge_check(cam, cv2.GaussianBlur(cv2.cvtColor(imgs[i], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0), R[i], t[i]) if i in fr else np.array([]); ok = np.isfinite(o); ep.append(float(np.median(np.abs(o[ok]))) if ok.sum() >= 5 else np.nan); en.append([int(ok.sum()), len(o)])
    return dict(edge_px=np.array(ep), edge_n=np.array(en), lie=lie, b=b, R=np.array(R), t=np.array(t), shift=np.array(sh), iou=np.array(io), fit=np.array(fi), iou_box=np.array(ib), centre=np.array(ce), scores=dict({k: v[1] for k, v in cand.items()}, side_flipped=flip), top=top, thr=thr, obs=obs)


def facing(R, t):
    """Which faces are turned to the camera: {face: True/False}."""
    return {f: float((R @ np.array(n, float)) @ (R @ (C[list(FACE_CORNERS[f])].mean(0)) + t)) < 0 for f, n in FACE_NORMALS.items()}


EDGE_FACES = {e: [f for f, cs in FACE_CORNERS.items() if e[0] in cs and e[1] in cs] for e in EDGES}


def edge_check(cam, grey, R, t, reach=8.0):
    """An independent look at the pose, with nothing the fit used: the box edges where two visible faces meet (never part
    of the outline) should lie on a brightness edge of the picture. The rim of the hollow face is left out: its wall is
    1.5 mm thick and the strongest step there is the inner side of the wall, not the brick's edge. grey: the frame, float32, lightly blurred.
    -> offsets in px (signed, across the edge) of the strongest brightness step found within `reach` px of each sample point
    (three quarters of each edge, 9 points), nan where there is no clear step. Right pose: about 1 px. Unrelated: about reach/2."""
    pc = C @ R.T + t
    if (pc[:, 2] < 20).any(): return np.array([])
    px = cam.project(pc); vis = facing(R, t); off = []; u = np.arange(-reach, reach + 0.01, 0.5)
    for e, fs in EDGE_FACES.items():
        if not (vis[fs[0]] and vis[fs[1]]) or "hollow" in fs: continue
        a, b = px[e[0]], px[e[1]]; d = b - a; L = float(np.hypot(*d))
        if L < 20: continue
        nrm = np.array([-d[1], d[0]]) / L
        for s in np.linspace(0.125, 0.875, 9):
            q = a + s * d; xs = (q[0] + u * nrm[0]).astype(np.float32); ys = (q[1] + u * nrm[1]).astype(np.float32)
            if xs.min() < 2 or ys.min() < 2 or xs.max() > 637 or ys.max() > 477: continue
            pr = cv2.remap(grey, xs[None], ys[None], cv2.INTER_LINEAR)[0]; g = np.abs(np.convolve(pr, [1, 0, -1], "same"))[1:-1]; k = int(np.argmax(g))
            off.append(u[1:-1][k] if g[k] >= 4.0 and g[k] >= 2.5 * np.median(g) and 0 < k < len(g) - 1 else np.nan)
    return np.array(off)


def wire(im, cam, R, t, k=1.0):
    """Draw the model as the camera sees it (k = picture scale): visible box edges in yellow, those of the stud face in magenta,
    studs in cyan (their top rims when the stud face is turned to the camera; otherwise only what sticks out past the box)."""
    pc = PTS @ R.T + t
    if (pc[:, 2] < 20).any(): return im
    px = cam.project(pc) * k; vis = facing(R, t); P = lambda q: tuple(np.round(q * 4).astype(int).tolist()); ov = np.zeros_like(im)
    for s in range(4):
        q = px[8 + 32 * s:40 + 32 * s]; cv2.polylines(ov, [np.round(cv2.convexHull(q.astype(np.float32)).reshape(-1, 2) * 4).astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA, 2)
        if vis["studs"]: cv2.polylines(ov, [np.round(q[:16] * 4).astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA, 2)
    if not vis["studs"]: cv2.fillConvexPoly(ov, np.round(cv2.convexHull(px[:8].astype(np.float32)).reshape(-1, 2) * 4).astype(np.int32), (0, 0, 0), cv2.LINE_AA, 2)
    for e, fs in EDGE_FACES.items():
        if vis[fs[0]] or vis[fs[1]]: cv2.line(ov, P(px[e[0]]), P(px[e[1]]), (255, 0, 255) if "studs" in fs else (0, 255, 255), 1, cv2.LINE_AA, 2)
    a = ov.max(2, keepdims=True).astype(np.float32) / 255; im[:] = (im * (1 - a) + ov * a).astype(np.uint8); return im


def sheet(cam, imgs, rows, D, path, n=12):
    tiles = []
    for i in np.linspace(0, len(imgs) - 1, n).astype(int):
        im = cv2.resize(imgs[i], (1280, 960), interpolation=cv2.INTER_LINEAR); wire(im, cam, D["R"][i], D["t"][i], 2.0)
        cv2.putText(im, f"{i}  {D['lie']}  fit {D['fit'][i]:.2f}  iou {D['iou'][i]:.2f}  cam {D['shift'][i][0]:.1f} deg  edges {D['edge_px'][i]:.1f} px" + ("" if D['fit'][i] >= 0.9 else "  NOT USED"), (10, 34), 0, 0.9, (255, 255, 255) if D['fit'][i] >= 0.9 else (80, 80, 255), 2, cv2.LINE_AA); tiles.append(cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, n, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def run(scan, out=None, log=print):
    from common import JOINTS, cam, cam_pose
    scan = Path(scan); out = Path(out) if out else scan; out.mkdir(parents=True, exist_ok=True); rows = np.load(scan / "sweep_states.npy"); b0 = np.array(json.load(open(scan / "plan.json"))["brick_mm"][:2])
    Tc = [cam_pose(dict(zip(JOINTS, r[8:13]))) for r in rows]; cap = cv2.VideoCapture(str(scan / "sweep_wrist.mp4")); imgs = []
    for i in range(len(rows)): ok, im = cap.read(); imgs.append(im if ok else None)
    G = [polys(cam, *pose(T, "studs_up", [b0[0], b0[1], 9.6, 0.0])) for T in Tc]; hue = brick_colour.hue_of(scan, [None if g is None else centre_of(g) for g in G]); log(f"brick colour read from the pictures: {brick_colour.name(hue)} (hue {hue:.0f})")
    t0 = time.time(); D = solve(cam, Tc, imgs, hue, b0, log)
    if D is None: log("the brick was not found in enough frames"); return None
    b, io, sh = D["b"], D["iou"], D["shift"]
    np.savez_compressed(out / "poses.npz", frame=np.arange(len(rows)), R=D["R"], t=D["t"], shift=sh, iou=io, centre=D["centre"], brick=np.r_[b[:3], np.degrees(b[3]) % 360], q=rows[:, 8:13], hue=hue,
                        lie=D["lie"], Rb=Rb_of(D["lie"], b[3]), fit=D["fit"], iou_box=D["iou_box"], edge_px=D["edge_px"], edge_n=D["edge_n"], scores=np.array([D["scores"][k] for k in ("studs_up", "studs_down", "side", "side_flipped")]), top=np.array([D["top"]["hole"], D["top"]["tube"], D["top"]["evidence"]]), top_tex=D["top"].get("tex", np.zeros((0, 0), np.float32)).astype(np.float32), thr=D["thr"])
    sheet(cam, imgs, rows, D, out / "poses_sheet.jpg")
    if "tex" in D["top"]: cv2.imwrite(str(out / "top_face.png"), cv2.resize(np.clip(D["top"]["tex"], 0, 255).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
    info = dict(lie=D["lie"], sure=bool(D["lie"] == "side" or abs(D["top"]["evidence"]) >= 0.5), scores={k: round(v, 4) for k, v in D["scores"].items()}, top={k: v for k, v in D["top"].items() if k != "tex"}, brick=[round(float(v), 2) for v in np.r_[b[:3], np.degrees(b[3]) % 360]], hue=round(hue, 1), colour=brick_colour.name(hue), frames=len(rows), iou_median=round(float(np.median(io)), 4), iou_ge90=round(float((io >= 0.9).mean()), 4),
                fit_median=round(float(np.median(D["fit"])), 4), usable=round(float((D["fit"] >= 0.9).mean()), 4), iou_box_median=round(float(np.median(D["iou_box"])), 4), edge_px_median=round(float(np.nanmedian(D["edge_px"])), 2), edge_found=round(float(D["edge_n"][:, 0].sum() / max(D["edge_n"][:, 1].sum(), 1)), 3), shift_median=round(float(np.median(sh[:, 0])), 2), shift_max=round(float(sh[:, 0].max()), 2), seconds=round(time.time() - t0, 1))
    json.dump(info, open(out / "poses.json", "w"), indent=1)
    log(f"{D['lie']}: brick at x {b[0]:.0f} y {b[1]:.0f} mm, turned {np.degrees(b[3]) % 360:.0f} deg | model on outline: median {np.median(io):.2f}, {int((io >= 0.9).sum())} of {len(io)} frames at 0.90 or more | inner edges {np.nanmedian(D['edge_px']):.1f} px off the picture's (median) | camera direction corrected by {np.median(sh[:, 0]):.1f} deg (median), {sh[:, 0].max():.1f} at most | {time.time() - t0:.0f} s")
    return D, imgs, info


if __name__ == "__main__": run(*sys.argv[1:3])
