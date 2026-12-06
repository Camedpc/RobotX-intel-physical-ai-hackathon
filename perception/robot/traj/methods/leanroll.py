"""leanroll: one continuous turn of the wrist roll, the wrist leaning as the roll turns, the roll slowing where the lean changes.

In plain words
- The camera sits 30 deg off the roll axis, so with the wrist vertical it always looks down at 60 deg and sees the
  walls at 27 deg. Leaning the wrist axis lowers the camera, but the arm can only lean in its own vertical plane
  (towards or away from the base). So the roll axis always goes through the brick, and: while the roll carries the
  camera round the far side of the brick the wrist leans away from the base; while it carries the camera round the
  base side the wrist leans towards the base. The lean swaps side once, in the middle of the turn, when the camera is
  beside the brick: there the lean changes nothing to how the side-facing walls are seen, so that moment is free.
- The roll never stops and never reverses. It runs at ROLL_MAX where the pose does not change and slows down (to
  about 15-25 deg/s) during the swap so that the other joints stay under JOINT_MAX.
- How much lean, at each roll angle: for the brick's place, a table of 29 poses (lean every 2.5 deg from -35 to +35,
  each solved by a few Newton steps from its neighbour) is checked at every 5 deg of roll with the harness's own
  safety and visibility tests, taken with margins (M). Near the base the allowed lean depends on the roll angle (the
  camera must stay 104 mm from the base axis), far from the base it is the arm's reach that limits leaning away. A
  shortest-path pass over the roll then picks for each roll angle the allowed lean that sees best the wall that roll
  angle is in charge of (the one facing the camera when the wrist is vertical), the lean changing by at most STEP_L
  degrees per 5 deg of roll. Nothing random, no per-brick optimisation: under 0.1 s, same answer every time.

What bounds the result: the walls facing sideways (square to the arm's plane) cannot be seen above about 28 deg by
any lean in the arm's plane, because the camera is never more than 69 mm to the side of the brick at 147 mm from it.
So wall_worst stays at 27-28 everywhere, as for the vertical wrist; the lean raises every other direction (median 37
to 45 instead of 28). The path reaches, direction by direction, the best this family of poses can give.

Options kept for comparison (leanroll_variants.py): SHIFTS_WIDE lets the axis pass in front of or behind the brick
(+0 on the marks, but the brick then moves fast in the image); DIST 0.140 keeps the fingertips safe even with the
brick 10 mm from where it is believed to be, for about 2 deg less on the walls.

plan(xy, **over) accepts overrides of the constants below.
"""
import cv2, numpy as np
from common import JOINTS, R0, R1, REF, N4, LO, HI, GP, TIP_Z, CAM_Z, TIP_BRICK, WRIST_Z, CLEAR_PX, EDGE_PX, brick
from armlib import LENS_MIN, T_GC, cam, kin

DIST = 0.135                         # m, wrist to the aim point along the roll axis
LEANS = np.arange(-35.0, 35.1, 2.5)  # deg, + = wrist further from the base than the aim point
SHIFTS = np.array([0.0])             # m, aim point minus brick along the radius (+ = away from the base). Only 0: the axis goes through the brick
SHIFTS_WIDE = np.array([-0.030, -0.015, 0.0, 0.015, 0.030])   # the variant that lets the aim point slide (see leanroll_variants.py)
DROLL = 5.0                          # deg of roll between two decisions
STEP_L, STEP_S = 10.0, 0.015         # most the lean / the shift may change per DROLL of roll
W_L, W_S = 0.02, 0.02                # weight of (lean change in deg)^2 and (shift change in mm)^2 in the cost
ROLL_MAX = 60.0                      # deg/s, roll speed where the pose does not change
JOINT_MAX = 70.0                     # deg/s, the other joints (the harness's guide is 90)
ROLL_ACC = 240.0                     # deg/s2, how fast the roll speed may change
# margins on top of the harness limits, because the real arm sags by a few mm / degrees
M = dict(grip=CLEAR_PX + 12, edge=EDGE_PX + 10, lens=LENS_MIN + 0.004, tip_z=TIP_Z + 0.003, cam_z=CAM_Z + 0.005, tip_brick=TIP_BRICK + 0.002,
         wrist_z=WRIST_Z + 0.005, dmin=0.115, dmax=0.200)

_J5 = kin.chain.chain[-1]; assert _J5["name"] == "wrist_roll"
_AX = np.asarray(_J5["axis"], float) / np.linalg.norm(_J5["axis"])
_KX = np.array([[0, -_AX[2], _AX[1]], [_AX[2], 0, -_AX[0]], [-_AX[1], _AX[0], 0]])
_TIP = kin.T_gt[:3, 3]; _RC, _TC = T_GC[:3, :3], T_GC[:3, 3]
_DIST5 = np.array(cam.dist, float)


def _fk0(x): return kin.chain.fk({**dict(zip(N4, x)), "wrist_roll": 0.0})


def _ik(aim, rad, lean, x0, dist=DIST, iters=12):
    """Newton steps to the joints that put the roll axis through `aim`, the wrist `dist` from it, leaning `lean` deg in
    the arm's plane. Returns (joints, miss in mm, lean miss in deg)."""
    L = np.radians(lean); x = np.clip(np.asarray(x0, float), LO, HI)
    def res(x):
        T = _fk0(x); a = -T[:3, 2]
        return np.r_[T[:3, 3] + dist * a - aim, 0.1 * (np.arctan2(-(a[:2] @ rad), -a[2]) - L)]
    r = res(x)
    for _ in range(iters):
        if np.abs(r).max() < 2e-6: break
        J = np.empty((4, 4))
        for i in range(4):
            d = np.zeros(4); d[i] = 1e-6; J[:, i] = (res(x + d) - r) / 1e-6
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]; n = np.abs(dx).max()
        x = np.clip(x + dx * min(1.0, 0.4 / max(n, 1e-9)), LO, HI); r = res(x)
    return x, 1000 * float(np.linalg.norm(r[:3])), float(np.degrees(abs(r[3]) * 10))


def sweep(x, rolls, p):
    """What common.look() gives, for the 4 joints x at every roll in `rolls` (radians), in one go."""
    T0 = _fk0(x); s, c = np.sin(rolls)[:, None, None], np.cos(rolls)[:, None, None]
    Rr = np.eye(3) + s * _KX + (1 - c) * (_KX @ _KX)                      # roll about its axis
    Rg = T0[:3, :3] @ Rr; o = T0[:3, 3]; tip = o + Rg @ _TIP; cc = o + Rg @ _TC; Rc = Rg @ _RC
    d = cc - p; n = np.linalg.norm(d, axis=1); v = d / n[:, None]
    rad = p[:2] / np.linalg.norm(p[:2]); tan = np.array([-rad[1], rad[0]])
    pc = np.einsum("nji,nj->ni", Rc, p - cc)                              # brick in the camera frame
    px = np.full((len(rolls), 2), -999.0); f = pc[:, 2] > 0.02
    if f.any(): px[f] = cv2.projectPoints(pc[f].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, _DIST5)[0].reshape(-1, 2)
    grip = np.array([-cv2.pointPolygonTest(GP, (float(u), float(w)), True) for u, w in px])
    return dict(az=np.degrees(np.arctan2(v[:, :2] @ tan, v[:, :2] @ rad)), el=np.degrees(np.arcsin(v[:, 2])), dist=n, grip=grip, vr=v[:, :2] @ rad, vt=v[:, :2] @ tan,
                edge=np.minimum(np.minimum(px[:, 0], 640 - px[:, 0]), np.minimum(px[:, 1], 480 - px[:, 1])), tip_z=tip[:, 2], cam_z=cc[:, 2],
                tip_brick=np.linalg.norm(tip - p, axis=1), lens=np.hypot(cc[:, 0], cc[:, 1]), wrist_z=np.full(len(rolls), o[2]), px=px)


def fine(S, m=M):
    """Safe and seen, with the margins m."""
    return ((S["tip_z"] >= m["tip_z"]) & (S["cam_z"] >= m["cam_z"]) & (S["tip_brick"] >= m["tip_brick"]) & (S["lens"] >= m["lens"]) & (S["wrist_z"] >= m["wrist_z"])
            & (S["grip"] >= m["grip"]) & (S["edge"] >= m["edge"]) & (S["dist"] >= m["dmin"]) & (S["dist"] <= m["dmax"]))


def table(xy, leans=LEANS, shifts=SHIFTS, droll=DROLL, dist=DIST, margins=M, trim=0.0):
    """Every pose of the table: its joints, and at each roll its cost (inf where it is not allowed). Each roll angle is
    in charge of the wall that would face the camera with the wrist vertical; the cost is minus how square-on the pose
    sees that wall (60 x the sine of the angle). So the lean is used fully where the camera is in the arm's plane, and
    it swaps side exactly when the camera passes beside the brick."""
    p = brick(xy); rad = p[:2] / np.linalg.norm(p[:2]); ra, rb = R0 + np.radians(trim), R1 - np.radians(trim); rolls = np.linspace(ra, rb, int(round(np.degrees(rb - ra) / droll)) + 1)
    x00 = np.array([REF[j] for j in N4]); x00[0] = np.arctan2(xy[1], xy[0]); i0 = int(np.argmin(np.abs(leans)))
    X = np.full((len(shifts), len(leans), 4), np.nan); C = np.full((len(shifts), len(leans), len(rolls)), np.inf); AZ = np.zeros_like(C); EL = np.zeros_like(C)
    seed0 = x00; c0 = s0 = None
    for a in np.argsort(np.abs(shifts)):
        aim = p + np.r_[shifts[a] * rad, 0.0]
        for order in (range(i0, len(leans)), range(i0 - 1, -1, -1)):
            seed = seed0
            for b in order:
                x, e, le = _ik(aim, rad, leans[b], seed, dist)
                if e > 0.3 or le > 0.3: break                              # out of reach: so are the stronger leans
                seed = x
                if b == i0 and abs(shifts[a]) < 1e-9: seed0 = x
                S = sweep(x, rolls, p)
                if c0 is None: c0, s0 = np.cos(np.radians(S["az"])), np.sin(np.radians(S["az"]))      # first pose solved: no lean, no shift
                ok = fine(S, margins); X[a, b] = x; AZ[a, b] = S["az"]; EL[a, b] = S["el"]; C[a, b, ok] = -60 * (S["vr"] * c0 + S["vt"] * s0)[ok]
    return dict(p=p, rad=rad, rolls=rolls, X=X, C=C, AZ=AZ, EL=EL, leans=leans, shifts=shifts)


def schedule(tb, step_l=STEP_L, step_s=STEP_S, w_l=W_L, w_s=W_S):
    """For each roll, the pose of the table that puts the camera lowest, the pose changing little from one roll to the
    next (shortest path through the table). Returns the indices (shift, lean) per roll, or None."""
    ns, nl, nr = tb["C"].shape; C = tb["C"].reshape(ns * nl, nr)
    Lg = np.repeat(tb["leans"][None], ns, 0).ravel(); Sg = np.repeat(tb["shifts"][:, None], nl, 1).ravel()
    dL = np.abs(Lg[:, None] - Lg[None]); dS = np.abs(Sg[:, None] - Sg[None])
    P = w_l * dL ** 2 + w_s * (1000 * dS) ** 2; P[(dL > step_l + 1e-9) | (dS > step_s + 1e-9)] = np.inf
    cost = C[:, 0].copy(); back = np.zeros((nr, ns * nl), int)
    for k in range(1, nr):
        tot = cost[:, None] + P; back[k] = tot.argmin(0); cost = tot[back[k], np.arange(ns * nl)] + C[:, k]
    if not np.isfinite(cost.min()): return None
    path = [int(cost.argmin())]
    for k in range(nr - 1, 0, -1): path.append(int(back[k][path[-1]]))
    path = np.array(path[::-1]); return path // nl, path % nl


def retime(rolls, Q, roll_max=ROLL_MAX, joint_max=JOINT_MAX, roll_acc=ROLL_ACC):
    """Frames at 30 per second along the path Q(roll): the roll as fast as roll_max, slowed where the other joints
    would pass joint_max, its speed changing by at most roll_acc."""
    fr = np.linspace(rolls[0], rolls[-1], int(np.degrees(rolls[-1] - rolls[0]) * 2) + 1)          # every half degree of roll
    Qf = np.stack([np.interp(fr, rolls, Q[:, i]) for i in range(4)], 1)
    k = np.ones(9) / 9; Qp = np.pad(Qf, ((4, 4), (0, 0)), mode="edge"); Qf = np.stack([np.convolve(Qp[:, i], k, "valid") for i in range(4)], 1)   # round the corners (4 deg of roll)
    g = np.abs(np.gradient(Qf, fr, axis=0)).max(1)                                                  # joint rad per roll rad
    w = np.minimum(np.radians(roll_max), np.radians(joint_max) / np.maximum(g, 1e-9)); ds = fr[1] - fr[0]; a = np.radians(roll_acc)
    w[0] = min(w[0], np.radians(roll_max) / 3); w[-1] = min(w[-1], np.radians(roll_max) / 3)        # start and end gently
    for i in range(1, len(w)): w[i] = min(w[i], np.sqrt(w[i - 1] ** 2 + 2 * a * ds))
    for i in range(len(w) - 2, -1, -1): w[i] = min(w[i], np.sqrt(w[i + 1] ** 2 + 2 * a * ds))
    t = np.r_[0.0, np.cumsum(2 * ds / (w[1:] + w[:-1]))]; ts = np.arange(0.0, t[-1] + 1 / 30, 1 / 30); ts[-1] = min(ts[-1], t[-1])
    rr = np.interp(ts, t, fr); qq = np.stack([np.interp(ts, t, Qf[:, i]) for i in range(4)], 1)
    return [dict(t=float(tt), q={**{j: float(v) for j, v in zip(N4, q)}, "wrist_roll": float(r)}) for tt, q, r in zip(ts, qq, rr)]


def plan(xy, **over):
    o = dict(leans=LEANS, shifts=SHIFTS, droll=DROLL, dist=DIST, margins=M, step_l=STEP_L, step_s=STEP_S, w_l=W_L, w_s=W_S, roll_max=ROLL_MAX, joint_max=JOINT_MAX, roll_acc=ROLL_ACC, trim=0.0); o.update(over)
    tb = table(xy, o["leans"], o["shifts"], o["droll"], o["dist"], o["margins"], o["trim"])
    sch = schedule(tb, o["step_l"], o["step_s"], o["w_l"], o["w_s"])
    if sch is None: return None
    Q = tb["X"][sch[0], sch[1]]
    fr = retime(tb["rolls"], Q, o["roll_max"], o["joint_max"], o["roll_acc"])
    if over.get("info") is not None: over["info"].update(tb=tb, sch=sch)
    return fr
