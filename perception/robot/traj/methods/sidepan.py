"""Side views by panning: the arm sweeps round the brick with the shoulder pan, the roll axis passing BESIDE the brick.

In plain words. With the roll axis through the brick the camera looks down at 60 degrees whatever the roll. Here the
arm is panned to one side of the brick, so that the roll axis meets the table 5 to 10 cm away from it, and the brick
sits in a lower corner of the picture, beside the fingers instead of above them (around pixel 527, 355 or 113, 355).
Seen there, the brick is 20 to 30 degrees further from the roll axis than in the middle of the picture, so the camera
is that much lower: 26 to 37 degrees above the table for the front and the sides, instead of 60. The wrist roll turns
the same way from start to end and never stops (40 deg/s, slower only where another joint would exceed 70 deg/s), and
the shoulder pan follows it so that the brick stays in its corner while the camera goes round:

  1. roll -168 to about -40 deg: the pan sweeps from one side of the brick to the other, the camera goes round the
     front half of the brick (left side, front, right side), 26 to 40 degrees above the table;
  2. roll about -40 to +90: the elbow folds, the gripper comes back towards the base on the right of the brick: right
     rear views (down to 16 degrees above the table for far bricks, 40 to 48 for near ones);
  3. roll about +90 to +110: the arm passes over to the left of the brick (the brick stays in the picture, seen from above);
  4. roll +110 to +162: left rear views, the brick in the other lower corner.

Where the path comes from (sidepan_map.py and sidepan_build.py, run once by hand, results in sidepan_table.npz):
  - a map, for one brick place, of every pose (5 joints on a grid) that is safe and shows the brick, with what it sees;
  - the best chain of map poses, one per 10 degrees of roll, the camera always going the same way round the brick
    (dynamic programming: low camera, rear views counted three times, little time, little joint travel);
  - a local polish that lowers the camera further and restores margins (14 px in the image, 7 mm in space).
The table holds one such path (about 34 knots of 4 joints) for 9 brick distances, 150 to 250 mm. plan() takes the one
whose distance from the shoulder-pan axis is nearest, turns it to the brick's bearing with the shoulder pan, polishes
it for the exact place (10 steps, a few tenths of a second) and samples it at 30 frames/s, straight lines between knots.

Two rules here are NOT in the harness (sidepan_lib.guard and sidepan_lib.real); both remove poses that the harness
accepts and that are wrong on the real arm:
  - fingertips, wrist and camera must stay 95-105 mm clear of the shoulder-pan axis: the harness only checks the camera
    against the base axis and accepts the gripper leaning back into the robot's base;
  - the brick must be less than 37 degrees off the optical axis: the lens model folds back beyond 50 degrees, so a
    brick 60 degrees off the axis, outside the real picture, is computed in the middle of it and counted as seen.
plan() returns None rather than a path with a frame that breaks the harness's safety rules or the first rule, or with
a frame that the harness would count as a view by the lens fold.
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from common import JOINTS, brick
import sidepan_lib as sl

_T = dict(np.load(HERE / "sidepan_table.npz")); _KEYS = sorted(k[1:] for k in _T if k[0] == "X")
NFEV = 10          # polish steps at plan time (the table paths are already polished for their own places)
_RP = np.array([int(k) / 1000 - sl.PAN_X for k in _KEYS])          # each table path's brick distance from the shoulder-pan axis


def _try(k, xy):
    """Table path k turned to this brick and polished: (frames t, Q, frames not safe, frames the harness would count as seen though the brick is outside the real picture, worst wall)."""
    X, rolls, free = _T["X" + k].copy(), _T["rolls" + k], _T["free" + k]; X[:, 0] -= sl.bearing(xy)      # table paths are for a brick straight ahead; + pan turns the arm to -y
    X, free = sl.settle(X, rolls, xy, free, rounds=3, nfev=NFEV); t, Q = sl.frames(X, rolls)
    L = sl.look(Q, brick(xy)); safe, seen = sl.good(L); safe &= sl.guard(Q, L); k = safe & seen & sl.real(L)
    return t, Q, int((~safe).sum()), int((safe & seen & ~sl.real(L)).sum()), sl.walls(L["az"][k], L["el"][k]).min()


def plan(xy):
    rp = float(np.hypot(xy[0] - sl.PAN_X, xy[1])); best = None
    for i in np.argsort(np.abs(_RP - rp))[:3]:          # nearest table path first; the next ones only if it leaves an unsafe frame, a false view, or a wall badly seen
        t, Q, bad, fake, worst = _try(_KEYS[i], xy)
        if bad == 0 and fake == 0 and (best is None or worst > best[2]): best = (t, Q, worst)
        if best is not None and best[2] >= 20: break
    if best is None: return None
    return [dict(t=float(a), q={j: float(v) for j, v in zip(JOINTS, q)}) for a, q in zip(best[0], best[1])]
