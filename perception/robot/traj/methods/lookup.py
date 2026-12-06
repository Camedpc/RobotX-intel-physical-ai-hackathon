r"""Optimised offline, looked up at run time.

The arm is the same all round its pan axis, so the best way to turn the camera round a brick depends only on how far the
brick is from that axis; the brick's bearing is simply added to the pan joint. (The pan axis stands 38.8 mm in front of
the origin of the base frame, so "distance" and "bearing" are taken from the axis, not from the origin. The one harness
limit that is not symmetric, lens to base origin, was kept offline for every bearing within +-40 deg of straight ahead.)
lookup_build.py therefore worked out, once, for a brick every 10 mm from 110 to 220 mm from the pan axis (that is 149
to 259 mm from the base origin straight ahead), one continuous motion: the wrist roll turns its whole range (-168 to +172 deg)
at a constant 36 deg/s (9.4 s) and the four other joints follow it as smooth curves (10 control points per joint over the
roll range, natural cubic spline between them). Those curves were optimised to show every side-wall direction at the
best angle, while keeping every clearance of the harness with a margin (fingertips, camera and wrist 10 mm higher,
fingertips 12 mm further from the brick, lens 8 mm further from the base, brick 28 px further from the fingers and 25 px
further from the image border, non-roll joints under 60 deg/s) so that a few mm or degrees of sag do not break it.

What the optimiser found: rather than staying above the brick, the arm swings its pan from side to side (20 to 40 deg
each way) and leans the wrist (up to 35-55 deg from vertical) while the roll turns, so that the camera looks at the
brick from the side and from further away (120-200 mm), with the brick held near the left or right side of the image,
away from the fingers. Weak spot: bricks close to the base (160 mm), where the lens-to-base limit leaves little room.

plan(xy) only reads the table (lookup_table.json): control points interpolated linearly between the two nearest
distances, bearing added to the pan, spline sampled at 30 frames a second. No search, no inverse kinematics: about a
millisecond. Bricks outside the table's distances, or more than 40 deg to the side of straight ahead (seen from the
pan axis), give None: nothing was checked there.
"""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

_t = json.load(open(Path(__file__).with_name("lookup_table.json")))
_R = np.array(sorted(float(k) for k in _t["control"])); _C = np.array([_t["control"][f"{r:.0f}"] for r in _R])      # mm; (distances, knots, 4 joints)
_KNOTS = np.array(_t["roll_knots_rad"]); _W = np.radians(_t["roll_speed_deg_s"]); _J = _t["joints"]; _AXIS = np.array(_t["pan_axis_xy"]); _SIGN = _t["pan_sign"]
BEAR_MAX = np.radians(40.01)


def plan(xy, fps=30):
    d = np.asarray(xy, float)[:2] - _AXIS; r = 1000 * float(np.hypot(*d)); bearing = float(np.arctan2(d[1], d[0]))
    if not _R[0] <= r <= _R[-1] or abs(bearing) > BEAR_MAX: return None
    i = min(int(np.searchsorted(_R, r, "right")) - 1, len(_R) - 2); f = (r - _R[i]) / (_R[i + 1] - _R[i])
    n = int((_KNOTS[-1] - _KNOTS[0]) / _W * fps) + 1; roll = _KNOTS[0] + _W * np.arange(n) / fps
    q = CubicSpline(_KNOTS, (1 - f) * _C[i] + f * _C[i + 1], bc_type="natural")(roll); q[:, 0] += _SIGN * bearing
    return [dict(t=k / fps, q={**{j: float(q[k, c]) for c, j in enumerate(_J)}, "wrist_roll": float(roll[k])}) for k in range(n)]
