"""Helper of methods/envelope.py: the harness's look()/good() for many poses at once (numpy), a grid search of every
pose of the arm that sees a brick, and a hill climb to sharpen the best ones. Kinematic model only, nothing is sent.

Poses are rows [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll] in radians.
"""
import numpy as np
from common import GP, JOINTS, LENS_MIN, R0, R1, TIP_Z, CAM_Z, TIP_BRICK, WRIST_Z, CLEAR_PX, EDGE_PX, brick
from armlib import T_GC, cam, kin

ORI = [np.array(j["origin"], float) for j in kin.chain.chain]            # the five joint frames; every joint turns about its z
assert len(ORI) == 5 and all(np.allclose(j["axis"], [0, 0, 1]) for j in kin.chain.chain)
T_GT = np.array(kin.T_gt, float)
QLO = np.array([kin.lo[j] + 0.03 for j in JOINTS]); QHI = np.array([kin.hi[j] - 0.03 for j in JOINTS]); QLO[4], QHI[4] = R0, R1
POLY = GP.astype(float)

# what the harness asks (HARD) and what this method asks of itself (SOFT): the model and the real arm differ by a few mm
HARD = dict(tip_z=TIP_Z, cam_z=CAM_Z, tip_brick=TIP_BRICK, lens=LENS_MIN, wrist_z=WRIST_Z, grip=CLEAR_PX, edge=EDGE_PX, dmin=0.11, dmax=0.21)
SOFT = dict(tip_z=TIP_Z + 0.007, cam_z=CAM_Z + 0.007, tip_brick=TIP_BRICK + 0.007, lens=LENS_MIN + 0.008, wrist_z=WRIST_Z + 0.007,
            grip=CLEAR_PX + 18, edge=EDGE_PX + 15, dmin=0.115, dmax=0.205)


def rz(a):
    a = np.asarray(a, float); T = np.zeros(a.shape + (4, 4)); c, s = np.cos(a), np.sin(a)
    T[..., 0, 0] = c; T[..., 0, 1] = -s; T[..., 1, 0] = s; T[..., 1, 1] = c; T[..., 2, 2] = 1; T[..., 3, 3] = 1
    return T


def arm_part(lift, elbow, wflex):
    """Frame just before the wrist-roll rotation, in the frame that turns with the shoulder pan."""
    return ORI[1] @ rz(lift) @ ORI[2] @ rz(elbow) @ ORI[3] @ rz(wflex) @ ORI[4]


def grip_dist(px):
    """px from the brick centre to the fingers' outline (+ outside), as cv2.pointPolygonTest does."""
    a = POLY; b = np.roll(POLY, -1, axis=0); ab = b - a; ap = px[:, None, :] - a[None]
    t = np.clip((ap * ab).sum(-1) / (ab * ab).sum(-1), 0, 1); d = np.linalg.norm(ap - t[..., None] * ab, axis=-1).min(1)
    x, y = px[:, 0:1], px[:, 1:2]; ay, by = a[None, :, 1], b[None, :, 1]; ax, bx = a[None, :, 0], b[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return np.where(cross.sum(1) % 2 == 1, -d, d)


def finish(G, pan, p):
    """Marks of poses whose gripper frame in the pan frame is G (N,4,4), for pan angles (N,), brick at p."""
    T = (ORI[0] @ rz(pan)) @ G; Tc = T @ T_GC; c = Tc[:, :3, 3]; tcp = (T @ T_GT)[:, :3, 3]; d = c - p; n = np.linalg.norm(d, axis=1); v = d / n[:, None]
    rad = p[:2] / np.linalg.norm(p[:2]); tan = np.array([-rad[1], rad[0]])
    pc = np.einsum("nji,nj->ni", Tc[:, :3, :3], p - c); front = pc[:, 2] > 0.02; px = np.full((len(pc), 2), -999.0)
    if front.any(): px[front] = cam.project(pc[front])
    px = np.where(np.isfinite(px), px, -999.0)
    return dict(az=np.degrees(np.arctan2(v[:, :2] @ tan, v[:, :2] @ rad)), el=np.degrees(np.arcsin(v[:, 2])), dist=n, px=px, grip=grip_dist(px),
                edge=np.minimum.reduce([px[:, 0], 640 - px[:, 0], px[:, 1], 480 - px[:, 1]]), tip_z=tcp[:, 2], cam_z=c[:, 2],
                tip_brick=np.linalg.norm(tcp - p, axis=1), lens=np.hypot(c[:, 0], c[:, 1]), wrist_z=T[:, 2, 3])


def looks(Q, p):
    """common.look() for poses Q (N,5)."""
    Q = np.atleast_2d(Q); return finish(arm_part(Q[:, 1], Q[:, 2], Q[:, 3]) @ rz(Q[:, 4]), Q[:, 0], p)


def slack(L, lim):
    """Per pose, the room left on each requirement (>= 0 = met), in comparable units (mm, and px / 5)."""
    return dict(fingertip_table=(L["tip_z"] - lim["tip_z"]) * 1000, camera_table=(L["cam_z"] - lim["cam_z"]) * 1000, fingertip_brick=(L["tip_brick"] - lim["tip_brick"]) * 1000,
                base=(L["lens"] - lim["lens"]) * 1000, wrist_table=(L["wrist_z"] - lim["wrist_z"]) * 1000, fingers_in_image=(L["grip"] - lim["grip"]) / 5,
                image_border=(L["edge"] - lim["edge"]) / 5, too_close=(L["dist"] - lim["dmin"]) * 1000, too_far=(lim["dmax"] - L["dist"]) * 1000)


SAFE_KEYS = ("fingertip_table", "camera_table", "fingertip_brick", "base", "wrist_table")


def safe(L, lim):
    """Nothing touches anything (the brick may be out of view)."""
    s = slack(L, lim); return np.minimum.reduce([s[k] for k in SAFE_KEYS]) >= 0


def feasible(L, lim):
    s = slack(L, lim); return np.minimum.reduce(list(s.values())) >= 0


def grid(p, lim=SOFT, step=6.0, roll_step=10.0, pan_half=20.0, pan_step=4.0, el_max=62.0):
    """Every grid pose that meets `lim` for the brick at p. Returns (Q (N,5), marks dict). The pan is only tried where
    it can bring the brick into the useful part of the image."""
    ax = [np.arange(QLO[i], QHI[i] + 1e-9, np.radians(step)) for i in (1, 2, 3)]; l, e, w = [m.ravel() for m in np.meshgrid(*ax, indexing="ij")]
    A = arm_part(l, e, w); rolls = np.linspace(R0, R1, int(round(np.degrees(R1 - R0) / roll_step)) + 1); P0 = ORI[0]; axis = P0[:2, 3]
    rho_p = np.linalg.norm(p[:2] - axis); phi_p = np.arctan2(p[1] - axis[1], p[0] - axis[0]); ray = np.r_[cam.normalise(np.array([[320.0, 170.0]]))[0], 1.0]
    offs = np.radians(np.arange(-pan_half, pan_half + 1e-9, pan_step)); Qs = []; Ls = []
    for r in rolls:
        G = A @ rz(r); T = P0 @ G; Tc = T @ T_GC; c = Tc[:, :3, 3]; tcp = (T @ T_GT)[:, :3, 3]
        ok = (T[:, 2, 3] >= lim["wrist_z"]) & (tcp[:, 2] >= lim["tip_z"]) & (c[:, 2] >= lim["cam_z"]) & (c[:, 2] <= p[2] + lim["dmax"] * np.sin(np.radians(el_max)))
        dirn = Tc[:, :3, :3] @ ray; ok &= dirn[:, 2] < -0.05
        idx = np.where(ok)[0]
        if not len(idx): continue
        s = (p[2] - c[idx, 2]) / dirn[idx, 2]; h = c[idx, :2] + s[:, None] * dirn[idx, :2] - axis          # where the image's useful centre meets the table, pan at 0
        keep = np.abs(np.linalg.norm(h, axis=1) - rho_p) < 0.06; idx = idx[keep]; h = h[keep]
        if not len(idx): continue
        # the pan frame is mirrored by the first joint's origin: find the pan that brings h onto the brick numerically from two probes
        base = -(phi_p - np.arctan2(h[:, 1], h[:, 0])) if P0[0, 0] < 0 else phi_p - np.arctan2(h[:, 1], h[:, 0])
        pan = (base[:, None] + offs[None]).ravel(); ii = np.repeat(idx, len(offs)); pan = (pan + np.pi) % (2 * np.pi) - np.pi
        m = (pan >= QLO[0]) & (pan <= QHI[0]); pan, ii = pan[m], ii[m]
        if not len(ii): continue
        L = finish(G[ii], pan, p); f = feasible(L, lim) & (L["el"] <= el_max)
        if f.any():
            Qs.append(np.c_[pan[f], l[ii[f]], e[ii[f]], w[ii[f]], np.full(f.sum(), r)]); Ls.append({k: v[f] for k, v in L.items()})
    if not Qs: return np.zeros((0, 5)), {}
    return np.concatenate(Qs), {k: np.concatenate([L[k] for L in Ls]) for k in Ls[0]}


def climb(Q, p, score, lim=SOFT, rounds=25, n=400, sigma=4.0, free=(0, 1, 2, 3, 4), rng=None):
    """Sharpen each pose of Q (M,5) on its own: random steps, keep the best that still meets `lim`. `score(L, k)` gives
    the mark to maximise for the candidates of pose k (arrays). Returns the improved Q."""
    rng = rng or np.random.default_rng(0); Q = Q.copy(); M = len(Q); best = np.array([score(looks(Q[k:k + 1], p), k)[0] for k in range(M)]); mask = np.zeros(5); mask[list(free)] = 1
    for it in range(rounds):
        sg = np.radians(sigma) * (0.75 ** (it // 3)); C = np.clip(Q[:, None, :] + rng.normal(0, sg, (M, n, 5)) * mask, QLO, QHI).reshape(-1, 5)
        L = looks(C, p); f = feasible(L, lim)
        for k in range(M):
            sl = slice(k * n, (k + 1) * n); sc = np.where(f[sl], score({a: b[sl] for a, b in L.items()}, k), -1e9); j = int(np.argmax(sc))
            if sc[j] > best[k]: best[k] = sc[j]; Q[k] = C[sl][j]
    return Q, best
