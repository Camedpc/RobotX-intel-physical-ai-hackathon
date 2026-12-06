"""leanlaw: the wrist leans towards the camera's side as the roll turns, by a closed-form law. No solver, no search.

In plain words. The wrist roll turns its whole range at a constant speed. At every instant (30 per second):

1. Where the brick sits in the picture is fixed by a rule, not searched. On the far side of the turn the brick is held
   low and to the right of the image (pixel `px`, `D` m from the camera): that alone lowers the camera from 60 to
   about 45 degrees above the table, because the ray to that corner is 43 degrees off the roll axis instead of 30,
   and it stays clear of the fingers, which fill the bottom centre. When the camera passes on the base side and the
   brick is near the base, the brick slides back to the middle-top of the image (`pxc`, `Dc`), which brings the
   camera back over the brick and away from the base. The blend depends only on the brick's distance to the base.
2. The lean of the roll axis (in the arm's vertical plane, the only lean this arm has) is the one that puts the camera
   `el` degrees above the table. For a fixed roll, the height of the camera is a sine of the lean, so this is one
   arcsine. The lean comes out towards whichever side the camera is on: away from the base when the camera is on the
   far side, towards the base when it is on the base side, and it swaps sign as the camera passes the two sides.
3. That lean is cut back to what is allowed. Four limits are, for a fixed roll, each of the form
   a cos(lean) + b sin(lean) <= c, so each allowed stretch of lean is an arccosine: fingertips `tipz` above the table,
   camera `lens` from the base axis, arm within reach, wrist flex inside its range. This is what makes the lean small
   on the base side for a near brick and on the far side for a far brick, without any table of cases.
4. The lean is smoothed over time and not allowed to change faster than `rate` deg/s, nor faster than what keeps the
   other joints near `jrate` deg/s (the lean is slowed where the arm is stretched). The limits of step 3 are widened
   backwards and forwards in time first, so the slowed lean still respects them.
5. The joints follow by trigonometry (leanlaw_kin.py): the pan from the brick's bearing, then a two-link triangle.

Margins against the real arm: 10 mm on the camera-to-base limit, 7 mm on the fingertip height, 3 degrees on the wrist
flex, about 14 px on the fingers in the image and 20 px on the image border.
"""
import sys
from pathlib import Path
import numpy as np
from common import JOINTS, R0, R1, brick, cam, kin
from armlib import LENS_MIN
sys.path.insert(0, str(Path(__file__).resolve().parent))
import leanlaw_kin as K

P = dict(px=(510.0, 320.0), D=0.17,          # far side: the brick's pixel and its distance to the camera (m)
         pxc=(310.0, 190.0), Dc=0.147,       # base side, near bricks: the same, brick back under the wrist
         ra=0.17, rb=0.22, pw=1.0,           # bricks nearer than ra use pxc fully on the base side, further than rb not at all
         el=34.0,                            # deg: the camera height above the table the lean aims at
         tn=-30.0, tp=40.0,                  # deg: the lean is never outside this window (- = wrist beyond the brick, + = wrist towards the base)
         speed=34.0,                         # deg/s: wrist roll, constant
         lens=LENS_MIN + 0.010, tipz=0.042, reach=0.006, wf=0.05,     # limits with their margins (m, m, m, rad)
         smooth=1.0, smooth2=0.2, rate=40.0, jrate=60.0)
_t, _Rgc = kin.T_gc[:3, 3], kin.T_gc[:3, :3]; _TCP = kin.T_gt[:3, 3]; _A0 = K.RG0 @ np.array([0, 0, -1.0]); _LW = float(np.linalg.norm(K.GW0)); TWO = 2 * np.pi


def _ray(px):
    """Direction from the camera to what is seen at this pixel, in the gripper's frame."""
    n = cam.normalise(np.array(px, float))[0]; r = np.r_[n, 1.0]; return _Rgc @ (r / np.linalg.norm(r))


def _arcs(a, b, c, lo, hi):
    """The parts of [lo, hi] where a cos(x) + b sin(x) <= c."""
    R = np.hypot(a, b)
    if c >= R: return [(lo, hi)]
    if c < -R: return []
    f, d = np.arctan2(b, a), np.arccos(c / R); out = []
    for k in (-2, -1, 0, 1, 2):
        x0, x1 = max(f + d + TWO * k, lo), min(f + TWO - d + TWO * k, hi)
        if x1 > x0: out.append((x0, x1))
    return out


def _both(A, B): return [(max(a0, b0), min(a1, b1)) for a0, a1 in A for b0, b1 in B if min(a1, b1) > max(a0, b0)]


class Frame:
    """One roll angle, the brick at one place in the picture. Everything here is independent of the lean, which then
    enters only as the sine and cosine of th = (lean of the axis at the zero pose) - lean."""
    def __init__(s, p, roll, rg, D, P):
        s.p, s.roll = p, roll; A = K.RG0 @ K._rot_z(K.SROLL * roll)
        s.u = A @ rg; s.w0 = A @ (_t + D * rg); k = A @ (_TCP - _t - D * rg)             # ray, brick seen from the wrist, fingertip seen from the brick
        d = p[:2] - K.PAN_XY; m = np.hypot(*d); sn = (s.w0[1] + K.Y0) / m; s.ok = abs(sn) < 0.95
        if not s.ok: return
        s.pan = np.arctan2(d[1], d[0]) - np.arcsin(sn); s.rho = m * np.sqrt(1 - sn * sn); s.Rz = K._rot_z(s.pan); pp = s.Rz[:2, :2].T @ p[:2]
        lo, hi = K.ALPHA0 - np.radians(P["tp"]), K.ALPHA0 - np.radians(P["tn"])
        S = _arcs(-k[2], k[0], p[2] - P["tipz"], lo, hi)                                                             # fingertips above the table
        cy = pp[1] - D * s.u[1]; X = np.sqrt(max(P["lens"] ** 2 - cy * cy, 0.0))
        S = _both(S, _arcs(s.u[0], s.u[2], (pp[0] - X) / D, lo, hi))                                                 # camera clear of the base
        C = np.array([s.rho - K.S0[0], p[2] - K.S0[1]]); n = np.array([s.w0[0] + _LW * _A0[0], s.w0[2] + _LW * _A0[2]]); Lr = K.L1 + K.L2 - P["reach"]
        S = _both(S, _arcs(-(C[0] * n[0] + C[1] * n[1]), -(C[0] * n[1] - C[1] * n[0]), -(C @ C + n @ n - Lr * Lr) / 2, lo, hi))    # within reach
        b = K.HI["wrist_flex"] - P["wf"] + K.A2; n2 = n + K.L2 * np.array([np.cos(b), np.sin(b)])                   # wrist flex within its range
        s.S = _both(S, _arcs(-(C[0] * n2[0] + C[1] * n2[1]), -(C[0] * n2[1] - C[1] * n2[0]), (K.L1 ** 2 - C @ C - n2 @ n2) / 2, lo, hi))

    def theta_for(s, el):
        """The lean that puts the camera el rad above the table: sin(el) = sin(th) u_x - cos(th) u_z. The smaller of the two."""
        a = np.arcsin(min(np.sin(el) / np.hypot(s.u[0], s.u[2]), 1.0)); g = np.arctan2(s.u[2], s.u[0])
        return min(((x - K.ALPHA0 + np.pi) % TWO - np.pi + K.ALPHA0 for x in (g + a, g + np.pi - a)), key=lambda x: abs(x - K.ALPHA0))

    def span(s, th):
        """The allowed stretch of lean nearest to th."""
        return min(s.S, key=lambda ab: abs(min(max(th, ab[0]), ab[1]) - th)) if s.S else None

    def joints(s, th):
        c, sn = np.cos(th), np.sin(th); w = np.array([c * s.w0[0] + sn * s.w0[2], s.w0[1], -sn * s.w0[0] + c * s.w0[2]])
        return K.solve(np.r_[K.PAN_XY + s.Rz[:2, :2] @ np.array([s.rho - w[0], K.Y0]), s.p[2] - w[2]], K.ALPHA0 - th, s.roll)


def side(roll):
    """+1 when the camera is on the far side of the roll axis (away from the base), -1 on the base side."""
    c = K.gripper_R0(0.0, roll) @ _t; return float(c[0] / np.hypot(c[0], c[1]))


def _smooth(x, sec):
    k = int(sec * 30) | 1
    if k < 3: return np.asarray(x)
    pad = np.r_[[x[0]] * (k // 2), x, [x[-1]] * (k // 2)]; return np.convolve(pad, np.ones(k) / k, "valid")


def plan(xy, P=P):
    p = brick(xy); rg = _ray(P["px"]); w = np.radians(P["speed"]); n = int((R1 - R0) / w * 30) + 1; rolls = R0 + w * np.arange(n) / 30
    r = float(np.hypot(*xy)); lb = min(max((r - P["ra"]) / (P["rb"] - P["ra"]), 0.0), 1.0); bw, bc = _t + P["D"] * rg, _t + P["Dc"] * _ray(P["pxc"]); F = []
    for ro in rolls:                                                  # 1. where the brick sits in the picture
        lam = 1 - (1 - lb) * max(-side(ro), 0.0) ** P["pw"]; bg = bc + lam * (bw - bc); D = float(np.linalg.norm(bg - _t)); F.append(Frame(p, ro, (bg - _t) / D, D, P))
    if not all(f.ok for f in F): return None
    want = _smooth(_smooth([f.theta_for(np.radians(P["el"])) for f in F], P["smooth"]), P["smooth"])                # 2. the lean aimed at
    sp = [f.span(t) for f, t in zip(F, want)]                                                                         # 3. what is allowed
    if any(t is None for t in sp): return None
    lo, hi = np.array(sp).T.copy(); L = np.full(n, np.radians(P["rate"]) / 30); e = 0.01
    for i, f in enumerate(F):                                         # 4. how fast the joints move per unit of lean here
        t = min(max(want[i], lo[i]), hi[i]); qa, qb = f.joints(t - e), f.joints(t + e)
        if qa and qb: L[i] = min(L[i], np.radians(P["jrate"]) / 30 / max(max(abs(qb[j] - qa[j]) for j in JOINTS[:4]) / (2 * e), 1e-6))
    L = np.minimum(L, np.minimum(np.r_[L[1:], L[-1]], np.r_[L[0], L[:-1]]))
    for i in range(1, n): hi[i] = min(hi[i], hi[i - 1] + L[i]); lo[i] = max(lo[i], lo[i - 1] - L[i])                  # the limits, made reachable at that speed
    for i in range(n - 2, -1, -1): hi[i] = min(hi[i], hi[i + 1] + L[i]); lo[i] = max(lo[i], lo[i + 1] - L[i])
    th = np.zeros(n)
    for i in range(n):
        a, b = (lo[i], hi[i]) if lo[i] <= hi[i] else ((lo[i] + hi[i]) / 2,) * 2
        if i: a, b = max(a, min(th[i - 1] - L[i], b)), min(b, max(th[i - 1] + L[i], a))
        th[i] = min(max(want[i], a), b)
    th = _smooth(th, P["smooth2"]); out = []
    for i, (f, t) in enumerate(zip(F, th)):                           # 5. the joints
        q = f.joints(t)
        if q is None: return None
        out.append(dict(t=i / 30, q=q))
    return out
