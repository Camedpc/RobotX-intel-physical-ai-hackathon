"""Hold the inspection pose at the wrist angle where the camera is closest to the robot's own body, with the camera
lens a chosen distance from the base axis, so a person can see whether it clears.

    python clearance_test.py LENS_MM         (goes out first, turns the wrist there, then comes in slowly and holds)
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
want = float(sys.argv[1]) / 1000.0; DIST = 0.135
REF = {j: kin.ticks_to_rad(j, units_to_ticks(j, u)) for j, u in zip(JOINTS, (0, 6.6, 9.4, 81.8, 0))}
SAG = Path(__file__).parent / "sag.json"; bias = json.load(open(SAG)) if SAG.exists() else {j: 0.0 for j in JOINTS}
arm = Arm(); q = arm.q(); o, a, tcp = geom(q); hit = o + ((o[2] - 0.012) / -a[2]) * a; th = np.arctan2(hit[1], hit[0])
lens = lambda q: float(np.hypot(*cam_pose(q)[:2, 3]))
rolls = [kin.ticks_to_rad("wrist_roll", units_to_ticks("wrist_roll", u)) for u in np.arange(-93, 96, 1.0)]
def pose(r, seed):
    qq, e, t = ik_axis(np.array([r * np.cos(th), r * np.sin(th), 0.012]), DIST, 0.0, [seed, REF]); return qq, e, t
def worst(qq): return min(((lens({**qq, "wrist_roll": r}), r) for r in rolls))
lo, hi = 0.10, 0.24
for _ in range(14):
    mid = (lo + hi) / 2; qq, e, t = pose(mid, q)
    if worst(qq)[0] < want: lo = mid
    else: hi = mid
R = hi; q_in, e, t = pose(R, q); d, r_crit = worst(q_in)
if e > 3: sys.exit(f"cannot reach that pose ({e:.0f} mm off)")
print(f"target: cube {R*1000:.0f} mm from the base axis, lens {d*1000:.0f} mm from it at wrist roll {ticks_to_units('wrist_roll', kin.rad_to_ticks('wrist_roll', r_crit)):.0f} units, tilt {t:.1f} deg")
cmd = lambda qq: {j: qq[j] + bias[j] for j in JOINTS}
q_out, e, _ = ik_axis(np.array([0.20 * np.cos(th), 0.20 * np.sin(th), 0.012]), DIST, 0.0, [q, REF], roll=q["wrist_roll"])
arm.move(cmd(q_out), 20.0, lag=200)                                   # out, away from the body, wrist angle unchanged
arm.move(cmd({**q_out, "wrist_roll": r_crit}), 30.0, lag=200)          # turn the wrist to the critical angle, out there
arm.move(cmd({**q_in, "wrist_roll": r_crit}), 10.0, settle=1.0, lag=200)  # come in slowly
qn = arm.q(); o, a, _ = geom(qn); hit = o + ((o[2] - 0.012) / -a[2]) * a
print(f"holding: lens {lens(qn)*1000:.0f} mm from the base axis, at height {cam_pose(qn)[2, 3]*1000:.0f} mm; axis meets the table {np.hypot(*hit[:2])*1000:.0f} mm from the base axis; tilt {tilt_of(qn):.1f} deg")
if len(sys.argv) > 2 and sys.argv[2] == "sweep":       # full wrist turn at this spot, as in an inspection
    track = []
    for u in (95.4, -93.3, 95.4):
        arm.move(cmd({**q_in, "wrist_roll": kin.ticks_to_rad("wrist_roll", units_to_ticks("wrist_roll", u))}), 30.0, lag=200, each=lambda now: track.append(lens(kin.q_from_ticks(now))))
    arm.move(cmd({**q_in, "wrist_roll": r_crit}), 30.0, lag=200)
    print(f"full turn done, both ways: lens between {min(track)*1000:.0f} and {max(track)*1000:.0f} mm from the base axis")
