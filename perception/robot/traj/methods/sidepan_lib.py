"""Helper of methods/sidepan.py: the harness's look() and good() for many poses at once (numpy, no loop), so that
whole paths and maps can be checked in milliseconds. Kinematic model only. Checked against common.look (see __main__)."""
import numpy as np
from common import JOINTS, GP, TIP_Z, CAM_Z, TIP_BRICK, WRIST_Z, CLEAR_PX, EDGE_PX
from armlib import LENS_MIN, T_GC, cam, kin

_CH = [(np.array(j["origin"], float), j["name"] if j["type"] in ("revolute", "continuous") else None, np.array(j.get("axis", [0, 0, 1]), float)) for j in kin.chain.chain]
PAN_X = float(kin.chain.chain[0]["origin"][0][3]) if kin.chain.chain[0].get("name") == "shoulder_pan" else 0.0388      # the shoulder-pan axis is at x = 39 mm
TIP_PAN, CAM_PAN, LIFT_MIN, OFF_MAX = 0.105, 0.095, np.radians(-85.0), 0.75
_TGT = kin.T_gt; _D = np.array(cam.dist, float); _POLY = GP.astype(float)


def _rot(axis, ang):
    """Rodrigues, ang (N,) -> (N, 4, 4)."""
    a = axis / np.linalg.norm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3)[None] + np.sin(ang)[:, None, None] * K[None] + (1 - np.cos(ang))[:, None, None] * (K @ K)[None]
    T = np.zeros((len(ang), 4, 4)); T[:, :3, :3] = R; T[:, 3, 3] = 1; return T


def fk(Q):
    """Q (N, 5) radians in JOINTS order -> gripper_link poses (N, 4, 4)."""
    Q = np.atleast_2d(Q); T = np.broadcast_to(np.eye(4), (len(Q), 4, 4))
    for origin, name, axis in _CH:
        T = T @ origin
        if name in JOINTS: T = T @ _rot(axis, Q[:, JOINTS.index(name)])
    return T


def _poly_dist(px):
    """Signed distance to the fingers' outline, + outside (as -cv2.pointPolygonTest)."""
    A = _POLY; B = np.roll(_POLY, -1, axis=0); d = np.full(len(px), np.inf); inside = np.zeros(len(px), bool)
    for a, b in zip(A, B):
        ab = b - a; t = np.clip(((px - a) @ ab) / (ab @ ab), 0, 1); d = np.minimum(d, np.linalg.norm(px - (a + t[:, None] * ab), axis=1))
        c = (a[1] > px[:, 1]) != (b[1] > px[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"): xi = a[0] + (px[:, 1] - a[1]) * ab[0] / ab[1] if ab[1] != 0 else np.full(len(px), np.inf)
        inside ^= c & (px[:, 0] < xi)
    return np.where(inside, -d, d)


def look(Q, p):
    """Arrays over the poses Q (N, 5): az, el (deg), dist, px (N, 2), grip, edge, tip_z, cam_z, tip_brick, lens, wrist_z."""
    Tg = fk(Q); Tc = Tg @ T_GC; c = Tc[:, :3, 3]; d = c - p; n = np.linalg.norm(d, axis=1); v = d / n[:, None]
    rad = p[:2] / np.linalg.norm(p[:2]); tan = np.array([-rad[1], rad[0]]); tcp = (Tg @ _TGT)[:, :3, 3]
    pc = np.einsum("nji,nj->ni", Tc[:, :3, :3], p - c)                      # brick in the camera frame
    z = np.maximum(pc[:, 2], 1e-6); x, y = pc[:, 0] / z, pc[:, 1] / z; r2 = x * x + y * y
    k = 1 + _D[0] * r2 + _D[1] * r2 ** 2 + _D[4] * r2 ** 3
    xd = x * k + 2 * _D[2] * x * y + _D[3] * (r2 + 2 * x * x); yd = y * k + _D[2] * (r2 + 2 * y * y) + 2 * _D[3] * x * y
    px = np.c_[cam.fx * xd + cam.cx, cam.fy * yd + cam.cy]; px[pc[:, 2] <= 0.02] = -999.0
    return dict(az=np.degrees(np.arctan2(v[:, :2] @ tan, v[:, :2] @ rad)), el=np.degrees(np.arcsin(v[:, 2])), dist=n, px=px, grip=_poly_dist(px),
                edge=np.minimum(np.minimum(px[:, 0], 640 - px[:, 0]), np.minimum(px[:, 1], 480 - px[:, 1])), tip_z=tcp[:, 2], cam_z=c[:, 2],
                tip_brick=np.linalg.norm(tcp - p, axis=1), lens=np.hypot(c[:, 0], c[:, 1]), wrist_z=Tg[:, 2, 3],
                tip_pan=np.hypot(tcp[:, 0] - PAN_X, tcp[:, 1]), cam_pan=np.hypot(c[:, 0] - PAN_X, c[:, 1]), wrist_pan=np.hypot(Tg[:, 0, 3] - PAN_X, Tg[:, 1, 3]),
                off=np.where(pc[:, 2] > 0.02, np.sqrt(r2), 9.0))            # tangent of the angle between the optical axis and the brick


def guard(Q, L, m_mm=0.0):
    """This method's own safety rule, which the harness does not have: the harness only keeps the camera off the base
    axis, so it accepts poses where the gripper leans back INTO the robot's base. Here the fingertips, the wrist and the
    camera must also stay clear of the shoulder-pan axis, and the arm must not fold right back."""
    return (L["tip_pan"] >= TIP_PAN + m_mm) & (L["wrist_pan"] >= TIP_PAN + m_mm) & (L["cam_pan"] >= CAM_PAN + m_mm) & (Q[:, 1] >= LIFT_MIN)


def real(L, m=0.0):
    """This method's own rule on what counts as a view: the brick less than 37 degrees off the optical axis. The lens
    model (a polynomial) folds back beyond 50 degrees: a brick 60 degrees off the axis, far outside the real picture,
    is computed as being in the middle of it, and the harness (same model) counts it as seen. Those are not views."""
    return L["off"] <= OFF_MAX - m


def good(L, m_px=0.0, m_mm=0.0):
    """(safe, seen) arrays, as common.good, with optional extra margins (pixels, metres)."""
    safe = (L["tip_z"] >= TIP_Z + m_mm) & (L["cam_z"] >= CAM_Z + m_mm) & (L["tip_brick"] >= TIP_BRICK + m_mm) & (L["lens"] >= LENS_MIN + m_mm) & (L["wrist_z"] >= WRIST_Z + m_mm)
    seen = (L["grip"] >= CLEAR_PX + m_px) & (L["edge"] >= EDGE_PX + m_px) & (L["dist"] >= 0.11 + m_mm) & (L["dist"] <= 0.21 - m_mm)
    return safe, seen


def walls(az, el):
    """Best angle (deg) on a wall facing each direction (every 5 deg) from views at az, el (deg)."""
    if len(az) == 0: return np.zeros(72)
    a = np.radians(np.arange(0, 360, 5)); az, el = np.radians(az), np.radians(el)
    return np.maximum(np.degrees(np.arcsin(np.clip(np.cos(el)[None] * np.cos(az[None] - a[:, None]), -1, 1))).max(axis=1), 0)


SUB = 4                                             # checks per 10 deg of roll
LOQ = np.array([kin.lo[j] + 0.08 for j in JOINTS[:4]]); HIQ = np.array([kin.hi[j] - 0.08 for j in JOINTS[:4]]); LOQ[1] = max(LOQ[1], LIFT_MIN)


def sample(X, rolls, sub=SUB):
    """Knots X (K, 4) at roll angles `rolls` (K,) -> poses (N, 5) every 1/sub of a knot interval, straight lines between knots."""
    u = np.arange((len(rolls) - 1) * sub + 1) / sub; i = np.minimum(u.astype(int), len(rolls) - 2); f = (u - i)[:, None]
    return np.c_[X[i] * (1 - f) + X[i + 1] * f, rolls[i] * (1 - f[:, 0]) + rolls[i + 1] * f[:, 0]]


def unwrap(az): return np.where(az < -100, az + 360, az)      # camera side counted from the left front round by the front and the right to the left rear


def weights(free, sub=SUB):
    """Per checked pose: 1 where the brick must be in view, 0 round the knots marked free (the arm is changing side there)."""
    k = 1.0 - np.asarray(free, float); u = np.arange((len(k) - 1) * sub + 1) / sub; i = np.minimum(u.astype(int), len(k) - 2); f = u - i
    return k[i] * (1 - f) + k[i + 1] * f


def bearing(xy): return float(np.arctan2(xy[1], xy[0] - PAN_X))      # of the brick, seen from the shoulder-pan axis


def refine(X0, rolls, xy, free=None, az_ref=None, m_px=14.0, m_mm=0.007, nfev=40, w_el=1.0):
    """Local polish of a path given by knots: lower the camera where it can be lowered while every checked pose keeps
    the brick in view clear of the fingers and everything safe (with margins), and the path stays smooth. Where the arm
    changes side (free knots) only safety counts, with a larger margin."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    p = np.array([xy[0], xy[1], 0.012]); K = len(rolls); h = lambda v: np.maximum(v, 0.0); w = weights(np.zeros(K) if free is None else free); ms = m_mm + 0.006 * (1 - w)
    if az_ref is None: az_ref = look(sample(X0, rolls), p)["az"]
    waz = np.where(np.abs(az_ref) > 95, 6.0, 25.0)          # views from the rear are scarce: they must not drift round to the sides while the camera is lowered
    def res(x):
        X = x.reshape(K, 4); Q = sample(X, rolls); L = look(Q, p); mm = lambda key, lim: h(lim + ms - L[key]) / 0.002
        r = [w * w_el * (L["el"] - 5) / 10, w * ((L["az"] - az_ref + 180) % 360 - 180) / waz, w * h(CLEAR_PX + m_px - L["grip"]) / 4, w * h(EDGE_PX + m_px - L["edge"]) / 4, w * h(0.11 + m_mm - L["dist"]) / 0.002, w * h(L["dist"] - 0.21 + m_mm) / 0.002,
             mm("tip_z", TIP_Z), mm("cam_z", CAM_Z), mm("tip_brick", TIP_BRICK), mm("lens", LENS_MIN), mm("wrist_z", WRIST_Z), mm("tip_pan", TIP_PAN), mm("wrist_pan", TIP_PAN), mm("cam_pan", CAM_PAN), w * h(np.minimum(L["off"], 3.0) - OFF_MAX + 0.04) / 0.01]
        d1 = np.diff(X, axis=0); d2 = np.diff(X, 2, axis=0)
        return np.concatenate([np.concatenate(r), (d2 / 0.06).ravel(), (h(np.abs(d1) - 0.45) / 0.03).ravel()])
    N = (K - 1) * SUB + 1; nr = 15 * N + 4 * (K - 2) + 4 * (K - 1); S = lil_matrix((nr, 4 * K), dtype=int)
    for n in range(N):
        i = min(n // SUB, K - 2)
        for b in range(15): S[b * N + n, 4 * i:4 * i + 8] = 1
    o = 15 * N
    for k in range(K - 2):
        for j in range(4): S[o + 4 * k + j, [4 * k + j, 4 * k + 4 + j, 4 * k + 8 + j]] = 1
    o += 4 * (K - 2)
    for k in range(K - 1):
        for j in range(4): S[o + 4 * k + j, [4 * k + j, 4 * k + 4 + j]] = 1
    lo, hi = np.tile(LOQ, K), np.tile(HIQ, K)
    s = least_squares(res, np.clip(X0.ravel(), lo + 1e-4, hi - 1e-4), bounds=(lo, hi), jac_sparsity=S, max_nfev=nfev, x_scale=0.1)
    return s.x.reshape(K, 4)


def settle(X, rolls, xy, free, rounds=3, nfev=40):
    """Polish; if a checked pose is still not safe, give up seeing the brick round it (free knots) and polish again."""
    p = np.array([xy[0], xy[1], 0.012]); free = np.array(free, bool)
    for n in range(rounds):
        X = refine(X, rolls, xy, free, nfev=nfev); Q = sample(X, rolls); L = look(Q, p); bad = ~(good(L, 0, 0.003)[0] & guard(Q, L, 0.003))
        if not bad.any(): break
        for i in np.nonzero(bad)[0]: free[[i // SUB, min(-(-i // SUB), len(rolls) - 1)]] = True
    return X, free


def check(X, rolls, xy, m_px=0.0, m_mm=0.0):
    """(number of checked poses not safe or breaking this method's guard, number with the brick not well in view, walls (72,))."""
    p = np.array([xy[0], xy[1], 0.012]); Q = sample(X, rolls); L = look(Q, p); safe, seen = good(L, m_px, m_mm); safe &= guard(Q, L, m_mm); seen &= real(L); k = safe & seen
    return int((~safe).sum()), int((~seen).sum()), walls(L["az"][k], L["el"][k])


def frames(X, rolls, w_max=40.0, v_max=70.0, fps=30):
    """Knots -> (t (n,), Q (n, 5)) at `fps`: the roll never stops; it turns at w_max deg/s and slows down where another
    joint would have to go faster than v_max deg/s."""
    f = lambda r: np.stack([np.interp(r, rolls, X[:, j]) for j in range(4)], axis=1)      # straight lines between knots, exactly what refine() and check() test
    r = np.linspace(rolls[0], rolls[-1], 20 * (len(rolls) - 1) + 1); q = f(r)
    dt = np.maximum(np.diff(r) / np.radians(w_max), np.abs(np.diff(q, axis=0)).max(axis=1) / np.radians(v_max))
    w = 31; pad = np.pad(dt, w, mode="edge"); mx = np.array([pad[i:i + 2 * w + 1].max() for i in range(len(dt))])          # slow down early, speed up late
    pad = np.pad(mx, w, mode="edge"); dt = np.convolve(pad, np.ones(2 * w + 1) / (2 * w + 1), mode="same")[w:-w]
    t = np.r_[0, np.cumsum(dt)]; ts = np.arange(0, t[-1] + 1e-9, 1 / fps); rs = np.interp(ts, t, r)
    return ts, np.c_[f(rs), rs]


if __name__ == "__main__":
    import common
    rng = np.random.default_rng(1); p = common.brick((0.19, 0.03)); worst = 0
    Q = np.c_[rng.uniform(-0.5, 0.5, 300), rng.uniform(-0.6, 0.6, 300), rng.uniform(-0.3, 0.8, 300), rng.uniform(0.6, 1.7, 300), rng.uniform(-3, 3, 300)]; L = look(Q, p)
    for i, q in enumerate(Q):
        R = common.look(dict(zip(JOINTS, q)), p)
        if R["px"][0] < -900: continue
        for k in ("az", "el", "dist", "grip", "edge", "tip_z", "cam_z", "tip_brick", "lens", "wrist_z"): worst = max(worst, abs(R[k] - L[k][i]) / (1 if k in ("az", "el", "grip", "edge") else 0.001))
    print("largest difference with common.look (deg, px or mm):", worst)
