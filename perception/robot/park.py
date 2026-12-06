"""Bring the arm back to its rest position (the search view, clear of the table) after a turn round a brick.

    python park.py                      move
    python park.py --plan               print the planned clearances from where the arm is now, do not move
    python park.py --sim STATES.npy     the same from the last pose of a recorded turn, without the arm
    from park import park; park(arm)    the same move inside a program that already holds the arm

Two steps, because the camera sits 68 mm off the wrist-roll axis and swings towards the trunk when the roll unwinds
(collision of 2026-12-06: roll and arm moved together from the end of the turn, the camera passed 26 mm from the trunk):
  1. roll held still, pan held still: the wrist goes out and up to a pose where the camera is 150 mm from the trunk
     whatever the roll;
  2. from there the roll unwinds to 0 while the arm comes back to the rest position (camera 100 mm from the trunk or more).
The whole way is checked in the model first (camera to the trunk = the shoulder-pan axis, 38.8 mm in front of the frame
origin; fingertip height) and nothing moves if it fails. While moving, the arm stops and holds if the camera, from the
joint readings, comes closer than planned by 15 mm, or if a joint is 20 degrees from its command.
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
REF = {j: kin.ticks_to_rad(j, units_to_ticks(j, u)) for j, u in zip(JOINTS, (0, 6.6, 9.4, 81.8, 0))}
TRUNK = np.array([0.0388, 0.0]); CLEAR = 0.090; TIP_Z = 0.040; LIVE = 0.015; LAG = 230
REST, _e1, _ = ik_axis(np.array([0.2, 0.0, 0.012]), 0.20, 11.6, [REF]); REST["wrist_roll"] = 0.0      # the rest position
OUT, _e2, _ = ik_axis(np.array([0.26, 0.0, 0.012]), 0.18, 0.0, [REF, REST])
def trunk(q): return float(np.hypot(*(cam_pose(q)[:2, 3] - TRUNK)))
def way(a, b, n=80):
    """Closest camera-to-trunk distance and lowest fingertips along the joint-space move a -> b (as Arm.move does it)."""
    P = [{j: a[j] + (3 * s * s - 2 * s ** 3) * (b[j] - a[j]) for j in JOINTS} for s in np.linspace(0, 1, n)]
    return min(trunk(q) for q in P), min(geom(q)[2][2] for q in P)
def plan(q0, say=print):
    """The steps from q0 to the rest position, or None if the way is not safe in the model."""
    if max(_e1, _e2) > 3: return None
    a = {**OUT, "shoulder_pan": q0["shoulder_pan"], "wrist_roll": q0["wrist_roll"]}
    steps = [("1. out and up, roll held", q0, a), ("2. roll unwinds while the arm comes back", a, REST)]
    d0 = trunk(q0); floor = min(CLEAR, d0 - 0.003); ok = True
    say(f"park from: camera {d0*1000:.0f} mm from the trunk, roll {np.degrees(q0['wrist_roll']):.0f} deg, fingertips {geom(q0)[2][2]*1000:.0f} mm up")
    for name, x, y in steps:
        d, z = way(x, y); good = d >= floor and z >= min(TIP_Z, geom(q0)[2][2] - 0.003); ok &= good
        say(f"  {name}: camera stays {d*1000:.0f} mm from the trunk or more, fingertips {z*1000:.0f} mm up or more  {'ok' if good else 'NOT SAFE'}")
    return steps if ok else None
def park(arm, speed=50.0, say=print):
    steps = plan(arm.q(), say)
    if steps is None: sys.exit("park: the way back is NOT SAFE in the model. Arm left where it is.")
    seen = [9.0]
    for name, x, y in steps:
        lim = max(way(x, y)[0] - LIVE, 0.0)
        def guard(ticks, lim=lim):
            d = trunk(kin.q_from_ticks(ticks)); seen[0] = min(seen[0], d); return d < lim
        if not arm.move(y, speed, stop=guard, lag=LAG, settle=0.2 if y is REST else 0.0):
            sys.exit(f"STOP: during '{name}' the camera came {seen[0]*1000:.0f} mm from the trunk, closer than planned. Holding.")
    say(f"parked: fingertips {geom(arm.q())[2][2]*1000:.0f} mm above the table; camera stayed {seen[0]*1000:.0f} mm from the trunk or more (joint readings)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", action="store_true"); ap.add_argument("--sim"); ap.add_argument("--speed", type=float, default=50.0); args = ap.parse_args()
    if args.sim: sys.exit(0 if plan(dict(zip(JOINTS, np.load(args.sim)[-1, 8:13]))) else "park: the way back is NOT SAFE in the model.")
    arm = Arm()
    if args.plan: sys.exit(0 if plan(arm.q()) else "park: the way back is NOT SAFE in the model.")
    park(arm, args.speed)
