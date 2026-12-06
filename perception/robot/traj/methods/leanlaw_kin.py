"""Closed-form kinematics of the SO-101 for the leanlaw method: no solver, only trigonometry.

The arm is a planar 3-joint chain (shoulder lift, elbow, wrist flex) in a vertical plane that the shoulder pan turns
round the base axis, plus the wrist roll. The constants are read once from the URDF chain at import (pivot places at
the zero pose and the turning sense of each joint), so this file follows the same model as armlib.

    gripper_R(pan, lean, roll)  orientation of the gripper for a roll axis leaning `lean` rad from vertical, away from the base (+)
    solve(o, lean, roll, pan)   the joints that put the wrist point at o with that lean (None when out of reach)
"""
import numpy as np
from common import JOINTS, kin

_Z = {j: 0.0 for j in JOINTS}
def _fk(q): return kin.chain.fk(q)
def _pivots(q):
    T = np.eye(4); pts = []
    for j in kin.chain.chain:
        T = T @ j["origin"]
        if j["type"] in ("revolute", "continuous"):
            pts.append(T[:3, 3].copy()); a = j["axis"] / np.linalg.norm(j["axis"]); th = q[j["name"]]
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); R = np.eye(4); R[:3, :3] = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K; T = T @ R
    return pts

_P = _pivots(_Z); PAN_XY = _P[0][:2].copy()                     # the base axis, in the robot frame
def _rz(p): return np.array([p[0] - PAN_XY[0], p[2]])           # a point of the arm plane (pan = 0) as (distance from the base axis, height)
S0, E0, W0 = _rz(_P[1]), _rz(_P[2]), _rz(_P[3]); G0 = _rz(_fk(_Z)[:3, 3]); Y0 = float(_fk(_Z)[1, 3])   # shoulder, elbow, wrist-flex pivots, wrist point; its small offset off the plane
L1, L2 = float(np.linalg.norm(E0 - S0)), float(np.linalg.norm(W0 - E0)); A1, A2 = np.arctan2(*(E0 - S0)[::-1]), np.arctan2(*(W0 - E0)[::-1])
RG0 = _fk(_Z)[:3, :3].copy(); _a0 = -RG0[:, 2]; ALPHA0 = float(np.arctan2(_a0[0], -_a0[2]))                # lean of the roll axis at the zero pose
def _sense(j):                                                  # +1 when the joint turns the wrist point from the base axis towards up (counter-clockwise in (r, z))
    d = 1e-4; p0 = _rz(_fk(_Z)[:3, 3]); p1 = _rz(_fk({**_Z, j: d})[:3, 3]); k = {"shoulder_lift": S0, "elbow_flex": E0, "wrist_flex": W0}[j]
    u, v = p0 - k, p1 - p0; return float(np.sign(u[0] * v[1] - u[1] * v[0]))
SG = [_sense(j) for j in JOINTS[1:4]]
SPAN = float(np.sign(_fk({**_Z, "shoulder_pan": 1e-3})[1, 3] - Y0))                                        # +1 when the pan turns the arm counter-clockwise seen from above
SROLL = float(np.sign((RG0.T @ _fk({**_Z, "wrist_roll": 1e-3})[:3, :3])[1, 0]))
GW0 = G0 - W0
LO = {j: kin.lo[j] + 0.03 for j in JOINTS}; HI = {j: kin.hi[j] - 0.03 for j in JOINTS}


def _rot_y(t): c, s = np.cos(t), np.sin(t); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def _rot_z(t): c, s = np.cos(t), np.sin(t); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def gripper_R0(lean, roll):
    """Gripper orientation with the pan at zero."""
    return _rot_y(-(lean - ALPHA0)) @ RG0 @ _rot_z(SROLL * roll)


def solve(o, lean, roll):
    """Joints for the wrist point at o (robot frame, m), the roll axis leaning `lean` rad from vertical in the arm's
    plane (+ = fingertips pointing away from the base). Returns a dict of the 5 joints, or None when out of reach."""
    dx, dy = o[0] - PAN_XY[0], o[1] - PAN_XY[1]; r = np.hypot(dx, dy)
    if r < abs(Y0) + 1e-6: return None
    pan = np.arctan2(dy, dx) - np.arcsin(Y0 / r); g = np.array([np.sqrt(r * r - Y0 * Y0), o[2]])
    th3 = lean - ALPHA0                                          # turn of the last link in (r, z), counter-clockwise
    c, s = np.cos(th3), np.sin(th3); w = g - np.array([c * GW0[0] - s * GW0[1], s * GW0[0] + c * GW0[1]])
    v = w - S0; d = float(np.linalg.norm(v))
    if d > L1 + L2 - 1e-4 or d < abs(L1 - L2) + 1e-4: return None
    ca = (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d); a = np.arctan2(v[1], v[0]) + np.arccos(np.clip(ca, -1, 1))     # elbow up
    e = S0 + L1 * np.array([np.cos(a), np.sin(a)]); b = np.arctan2(*(w - e)[::-1])
    t1, t2 = a - A1, b - A2
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    return dict(shoulder_pan=float(SPAN * pan), shoulder_lift=float(SG[0] * wrap(t1)), elbow_flex=float(SG[1] * wrap(t2 - t1)), wrist_flex=float(SG[2] * wrap(th3 - t2)), wrist_roll=float(roll))


def inside(q): return q is not None and all(LO[j] <= q[j] <= HI[j] for j in JOINTS[:4])
