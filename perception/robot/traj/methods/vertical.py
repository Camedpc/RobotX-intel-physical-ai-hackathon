"""Baseline: the wrist straight above the brick, the roll turns its whole range at 40 deg/s. What the first scans did."""
import numpy as np
from common import JOINTS, R0, R1, REF, brick
from armlib import ik_axis


def plan(xy):
    q, e, _ = ik_axis(brick(xy), 0.135, 0.0, [REF])
    if e > 8: return None
    w = np.radians(40); n = int((R1 - R0) / w * 30) + 1
    return [dict(t=i / 30, q={**{j: float(q[j]) for j in JOINTS[:4]}, "wrist_roll": float(R0 + w * i / 30)}) for i in range(n)]
