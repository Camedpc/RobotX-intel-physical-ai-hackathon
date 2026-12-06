r"""Offline optimiser behind methods/lookup.py. Simulation only: kinematic model, nothing talks to the arm.

    python lookup_build.py 160 170 150 ...     optimise these brick distances from the pan axis (mm), in this order, and merge
                                               them into lookup_table.json (each starts from the nearest distance already there;
                                               the very first one starts cold from the wrist held vertical above the brick)
    python lookup_build.py check               harness marks over the whole table, every 2.5 mm, bearings -40/-20/0/20/40 deg

For a brick at distance rho from the pan axis, straight ahead, the unknowns are the four non-roll joints at K values of the wrist
roll, spread evenly over its whole range; between them a natural cubic spline. The cost, evaluated on a roll sample every
~3.4 deg with a vectorised copy of the harness geometry, is
    - (mean + 2 x soft-minimum) over the 72 wall directions of the best angle at which a frame sees that wall
    + penalties for every clearance, for the brick's place in the image and for joint speed, each with a margin stricter
      than the harness (see MARGINS), + a little smoothing, + a pull towards the neighbouring distance's solution.
Minimised by L-BFGS-B with numeric gradients.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1]))
from common import JOINTS, R0, R1, REF, GP, TIP_Z, CAM_Z, TIP_BRICK, WRIST_Z, CLEAR_PX, EDGE_PX, GRID, evaluate, look, brick
from armlib import LENS_MIN, T_GC, cam, kin, ik_axis

TABLE = HERE / "lookup_table.json"
K = 10                                   # control points per joint
ROLL_SPEED = 36.0                        # deg/s, constant
M = 101                                  # roll samples used by the optimiser
# margins added to the harness limits: m, m, m, m, m, px, px, m (camera-brick distance, both ends), rad (joint limits)
MARGINS = dict(tip_z=0.010, cam_z=0.010, tip_brick=0.012, wrist_z=0.010, lens=0.008, grip=28.0, edge=25.0, dist=0.008, joint=0.06)
SPEED_MAX = 60.0                         # deg/s for the non-roll joints (the person's limit is about 90)
PAN_MAX = np.radians(45)                 # the pan may leave the brick's bearing by this much at most

knots = np.linspace(R0, R1, K); rolls = np.linspace(R0, R1, M)
B = np.stack([CubicSpline(knots, np.eye(K)[k], bc_type="natural")(rolls) for k in range(K)], 1)            # (M, K): control points -> samples
dB = np.stack([CubicSpline(knots, np.eye(K)[k], bc_type="natural")(rolls, 1) for k in range(K)], 1)        # d/droll
LO = np.array([kin.lo[j] for j in JOINTS[:4]]) + MARGINS["joint"]; HI = np.array([kin.hi[j] for j in JOINTS[:4]]) - MARGINS["joint"]
LO[0], HI[0] = -PAN_MAX, PAN_MAX
DIRS = np.radians(np.arange(0, 360, 5))
# The arm is symmetric about its pan axis, which is NOT the origin of the base frame: it stands at PAN_XY, and a positive pan
# turns the arm by PAN_SIGN x angle about it. So the table is indexed by the brick's distance rho from the pan axis.
PAN_XY = np.array([0.03884, 0.0]); PAN_SIGN = -1.0
BEAR = np.radians(40)                    # the harness measures lens-to-base from the frame origin, so that one mark depends on the
                                         # bearing: it is kept for every bearing (about the pan axis) from -BEAR to +BEAR


def place(rho, bearing=0.0): return PAN_XY + rho * np.array([np.cos(bearing), np.sin(bearing)])


def lens_worst(c):
    """Smallest distance from the frame origin to the camera (n, 3 at bearing 0) when the whole scene turns about the pan axis by -BEAR, 0, +BEAR."""
    d = c[:, :2] - PAN_XY; out = np.full(len(c), np.inf)
    for b in (-BEAR, 0.0, BEAR):
        cb, sb = np.cos(b), np.sin(b); out = np.minimum(out, np.hypot(PAN_XY[0] + cb * d[:, 0] - sb * d[:, 1], PAN_XY[1] + sb * d[:, 0] + cb * d[:, 1]))
    return out

# ---- vectorised copy of the harness geometry (checked against common.look in selftest) -------------------------------
_chain = [(j["origin"], j["type"] in ("revolute", "continuous"), None if j.get("axis") is None else np.asarray(j["axis"], float) / np.linalg.norm(j["axis"]), j["name"]) for j in kin.chain.chain]


def _rot(axis, th):
    c, s = np.cos(th), np.sin(th); x, y, z = axis; C = 1 - c; R = np.zeros((len(th), 4, 4)); R[:, 3, 3] = 1
    R[:, 0, 0] = c + x * x * C; R[:, 0, 1] = x * y * C - z * s; R[:, 0, 2] = x * z * C + y * s
    R[:, 1, 0] = y * x * C + z * s; R[:, 1, 1] = c + y * y * C; R[:, 1, 2] = y * z * C - x * s
    R[:, 2, 0] = z * x * C - y * s; R[:, 2, 1] = z * y * C + x * s; R[:, 2, 2] = c + z * z * C
    return R


def fk(Q):
    """Q (n, 5) -> gripper_link poses (n, 4, 4)."""
    T = np.broadcast_to(np.eye(4), (len(Q), 4, 4))
    for origin, moving, axis, name in _chain:
        T = T @ origin
        if moving and name in JOINTS: T = T @ _rot(axis, Q[:, JOINTS.index(name)])
    return T


_E = np.stack([GP, np.roll(GP, -1, 0)], 1).astype(float)      # polygon edges (n, 2, 2)


def grip_dist(px):
    """Distance in px from the gripper polygon, negative inside (= -cv2.pointPolygonTest)."""
    a, b = _E[None, :, 0], _E[None, :, 1]; p = px[:, None, :]; ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1); d = np.linalg.norm(p - (a + t[..., None] * ab), axis=-1).min(1)
    y = p[..., 1]; cross = ((a[..., 1] > y) != (b[..., 1] > y)) & (p[..., 0] < a[..., 0] + (y - a[..., 1]) / np.where(ab[..., 1] == 0, 1e-9, ab[..., 1]) * ab[..., 0])
    return np.where(cross.sum(1) % 2 == 1, -d, d)


def looks(Q, p):
    """The harness's look() for many poses at once: dict of arrays."""
    T = fk(Q); Tc = T @ T_GC; c = Tc[:, :3, 3]; d = c - p; n = np.linalg.norm(d, axis=1); v = d / n[:, None]
    tcp = (T @ kin.T_gt)[:, :3, 3]; rad = p[:2] / np.linalg.norm(p[:2]); tan = np.array([-rad[1], rad[0]])
    pc = np.einsum("nji,nj->ni", Tc[:, :3, :3], p - c); z = np.maximum(pc[:, 2], 1e-3); x, y = pc[:, 0] / z, pc[:, 1] / z
    k1, k2, p1, p2, k3 = cam.dist; r2 = x * x + y * y; f = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    u = cam.fx * (x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cam.cx; w = cam.fy * (y * f + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cam.cy
    px = np.stack([u, w], 1); px[pc[:, 2] <= 0.02] = -999.0
    return dict(az=np.arctan2(v[:, :2] @ tan, v[:, :2] @ rad), el=np.arcsin(v[:, 2]), dist=n, px=px, grip=grip_dist(px), edge=np.minimum.reduce([u, 640 - u, w, 480 - w]),
                tip_z=tcp[:, 2], cam_z=c[:, 2], tip_brick=np.linalg.norm(tcp - p, axis=1), lens=np.hypot(c[:, 0], c[:, 1]), lens_worst=lens_worst(c), wrist_z=T[:, 2, 3])


def walls(L, beta=60.0):
    """Soft version of the harness's wall angles (rad) for the 72 directions, all frames taken as usable."""
    s = np.cos(L["el"])[:, None] * np.cos(L["az"][:, None] - DIRS[None, :]); w = np.exp(beta * (s - s.max(0)))
    return np.arcsin(np.clip((s * w).sum(0) / w.sum(0), -1, 1))


def h(x, scale): return np.maximum(x, 0) / scale


def cost(x, p, prev=None, wpen=30.0, parts=False):
    C = x.reshape(K, 4); q = B @ C; L = looks(np.c_[q, rolls], p); wa = walls(L); m = MARGINS
    ws = np.exp(-25.0 * (wa - wa.min())); gain = wa.mean() + 2.0 * (wa * ws).sum() / ws.sum()
    pen = (h(TIP_Z + m["tip_z"] - L["tip_z"], 0.004) ** 2 + h(CAM_Z + m["cam_z"] - L["cam_z"], 0.004) ** 2 + h(TIP_BRICK + m["tip_brick"] - L["tip_brick"], 0.004) ** 2
           + h(WRIST_Z + m["wrist_z"] - L["wrist_z"], 0.004) ** 2 + h(LENS_MIN + m["lens"] - L["lens_worst"], 0.004) ** 2
           + h(CLEAR_PX + m["grip"] - L["grip"], 8.0) ** 2 + h(EDGE_PX + m["edge"] - L["edge"], 8.0) ** 2
           + h(0.11 + m["dist"] - L["dist"], 0.004) ** 2 + h(L["dist"] - 0.21 + m["dist"], 0.004) ** 2).mean()
    pen += (h(LO - q, 0.02) ** 2 + h(q - HI, 0.02) ** 2).sum(1).mean()
    sp = np.abs(dB @ C) * ROLL_SPEED; pen += (h(sp - SPEED_MAX, 6.0) ** 2).sum(1).mean()
    smooth = 2e-3 * (np.diff(C, 2, axis=0) ** 2).sum() + 2e-4 * ((dB @ C) ** 2).mean()
    near = 0.0 if prev is None else 0.02 * ((C - prev) ** 2).mean()
    if parts: return dict(gain=gain, pen=pen, smooth=smooth, near=near)
    return -gain + wpen * pen + smooth + near


def frames_of(C, bearing=0.0, fps=30):
    """The frames the method returns, from control points C (K, 4)."""
    n = int(np.degrees(R1 - R0) / ROLL_SPEED * fps) + 1; r = R0 + np.radians(ROLL_SPEED) * np.arange(n) / fps
    q = CubicSpline(knots, C, bc_type="natural")(r); q[:, 0] += PAN_SIGN * bearing
    return [dict(t=i / fps, q={**{j: float(q[i, k]) for k, j in enumerate(JOINTS[:4])}, "wrist_roll": float(r[i])}) for i in range(n)]


def load(): return {float(k): np.array(v) for k, v in json.load(open(TABLE))["control"].items()} if TABLE.exists() else {}


def save(tab):
    json.dump(dict(roll_speed_deg_s=ROLL_SPEED, roll_knots_rad=knots.tolist(), pan_axis_xy=PAN_XY.tolist(), pan_sign=PAN_SIGN, joints=JOINTS[:4], margins=MARGINS, speed_max=SPEED_MAX,
                   control={f"{r:.0f}": np.round(tab[r], 5).tolist() for r in sorted(tab)}), open(TABLE, "w"), indent=0)


def start(rho, tilt=0.0, height=0.135):
    q, e, _ = ik_axis(brick(place(rho)), height, tilt, [REF]); return np.tile([q[j] for j in JOINTS[:4]], (K, 1))


def optimise(rho, C0, prev=None, iters=400):
    """Cold start (prev None): three rounds with a growing penalty weight. Warm start from a neighbour: two shorter rounds."""
    p = brick(place(rho)); x = C0.ravel().copy()
    if prev is not None: iters = 150
    for wpen in (10.0, 100.0, 1000.0)[prev is not None:]:
        res = minimize(cost, x, args=(p, prev, wpen), method="L-BFGS-B", options=dict(maxiter=iters, maxfun=iters * 60)); x = res.x
    return x.reshape(K, 4)


def report(rho, C, bearing=0.0):
    """Harness marks for a brick rho m from the pan axis at this bearing (deg, about the pan axis)."""
    return evaluate(frames_of(C, np.radians(bearing)), place(rho, np.radians(bearing)))


def selftest():
    rng = np.random.default_rng(1); p = brick((0.2, 0.03))
    for _ in range(200):
        q = {j: REF[j] + rng.normal(0, 0.3) for j in JOINTS}; a = look(q, p); b = looks(np.array([[q[j] for j in JOINTS]]), p)
        for k in ("el", "dist", "grip", "edge", "tip_z", "cam_z", "tip_brick", "lens", "wrist_z"):
            va = a[k]; vb = float(b[k][0]) if k != "el" else float(np.degrees(b[k][0]))
            if a["px"][0] > -900: assert abs(va - vb) < 1e-2 * max(1, abs(va)), (k, va, vb)
        if a["px"][0] > -900: assert abs(a["az"] - np.degrees(b["az"][0])) < 1e-3
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "selftest": selftest()
    elif a and a[0] == "check":
        tab = load(); rs = sorted(tab); bad = 0; worst = lens = grip = 1e9
        for r in np.arange(rs[0], rs[-1] + 0.1, 2.5):
            i = min(np.searchsorted(rs, r, "right") - 1, len(rs) - 2); f = (r - rs[i]) / (rs[i + 1] - rs[i]); C = (1 - f) * tab[rs[i]] + f * tab[rs[i + 1]]
            for b in (-40, -20, 0, 20, 40):
                m = report(r / 1000, C, b); bad += not (m["ok"] and m["unseen"] == 0); worst = min(worst, m["wall_worst"]); lens = min(lens, m["lens_min_mm"]); grip = min(grip, m["grip_min_px"])
                if b == 0 or not (m["ok"] and m["unseen"] == 0): print(f"rho {r:6.1f} b {b:3d} | {'OK  ' if m['ok'] else 'FAIL'} worst {m['wall_worst']:4.1f} med {m['wall_median']:4.1f} unsafe {m['unsafe']} unseen {m['unseen']} lens {m['lens_min_mm']} grip {m['grip_min_px']} speed {m['max_joint_speed']}")
        print("places not perfect (unsafe, unseen or wall under 15):", bad, "| over all: wall worst", worst, "lens min", lens, "grip min", grip)
    else:
        tab = load()
        for r in [float(v) for v in a]:
            t0 = time.time(); near = min(tab, key=lambda k: abs(k - r)) if tab else None
            C0 = tab[near] if near is not None else start(r / 1000); C = optimise(r / 1000, C0, None if near is None else tab[near])
            tab[r] = C; save(tab); m = report(r / 1000, C); c = cost(C.ravel(), brick(place(r / 1000)), parts=True)
            print(f"r {r:.0f} from {near} | {time.time() - t0:.0f} s | gain {c['gain']:.3f} pen {c['pen']:.5f} | worst {m['wall_worst']} med {m['wall_median']} unsafe {m['unsafe']} unseen {m['unseen']} lens {m['lens_min_mm']} grip {m['grip_min_px']} speed {m['max_joint_speed']} ok {m['ok']}", flush=True)
