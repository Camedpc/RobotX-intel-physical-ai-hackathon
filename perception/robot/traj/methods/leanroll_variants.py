"""Variants of leanroll, to see what run time buys in wall angle. Simulation only.

    python perception/robot/traj/methods/leanroll_variants.py            the table of variants over the 12 brick places
    python perception/robot/traj/methods/leanroll_variants.py robust     the recommended variant with the brick 5 mm off where the plan thinks it is

Columns: ok = places passing the harness test; worst = lowest wall_worst over the places; median = mean of wall_median;
unseen / unsafe = frames summed over the places; time = longest run; joint, roll = highest speeds (deg/s);
px/frame = how far a corner of the brick moves in the image between two frames (highest, and typical), the measure of motion blur
when the exposure lasts the whole frame; plan = longest planning time.
"""
import sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1]))
from common import GRID, JOINTS, N4, R0, R1, brick, evaluate
from armlib import cam_pose, to_pixel
import leanroll as m

CORNERS = np.array([[sx * 0.0159, sy * 0.0159, z] for sx in (-1, 1) for sy in (-1, 1) for z in (-0.0096, 0.0096)])


def blur(frames, xy):
    """Pixels a brick corner moves from one frame to the next: (highest, median over frames of the fastest corner)."""
    P = []
    for f in frames:
        T = cam_pose(f["q"]); px = [to_pixel(T, brick(xy) + c) for c in CORNERS]
        P.append([p if p is not None else [np.nan, np.nan] for p in px])
    d = np.linalg.norm(np.diff(np.array(P, float), axis=0), axis=2).max(1); d = d[np.isfinite(d)]
    return float(d.max()), float(np.median(d))


def two_pass(xy, roll_max=90.0, **kw):
    """Idea (a): a whole turn at one fixed pose leaning away from the base, the roll reverses while the wrist swaps to a
    fixed pose leaning towards the base, a whole turn back."""
    tb = m.table(xy, leans=np.arange(-35.0, 36.0, 5.0)); ns, nl, nr = tb["C"].shape; C = tb["C"].reshape(ns * nl, nr); X = tb["X"].reshape(ns * nl, 4); far = np.cos(np.radians(tb["AZ"][0, 7])) > 0
    allok = np.isfinite(C).all(1)
    if not allok.any(): return None
    a = np.where(allok, np.where(far, C, 0).sum(1), np.inf).argmin(); b = np.where(allok, np.where(~far, C, 0).sum(1), np.inf).argmin()
    out = m.retime(tb["rolls"], np.repeat(X[a][None], nr, 0), roll_max); back = m.retime(tb["rolls"], np.repeat(X[b][None], nr, 0), roll_max)
    n = max(int(np.degrees(np.abs(X[a] - X[b]).max()) / 70 * 1.5 * 30), 6); t0 = out[-1]["t"]; fr = list(out)
    for i in range(1, n + 1):
        s = i / n; s = 3 * s * s - 2 * s ** 3; fr.append(dict(t=t0 + i / 30, q={**{j: float(X[a][k] + s * (X[b][k] - X[a][k])) for k, j in enumerate(N4)}, "wrist_roll": float(R1)}))
    t0 = fr[-1]["t"]
    for i, f in enumerate(back[1:]): fr.append(dict(t=t0 + f["t"], q={**f["q"], "wrist_roll": float(R0 + R1 - f["q"]["wrist_roll"])}))
    return fr


VARIANTS = [
    ("recommended (leanroll.py): roll 60", m.plan, {}),
    ("roll 40", m.plan, dict(roll_max=40.0)),
    ("roll 90", m.plan, dict(roll_max=90.0)),
    ("roll 120", m.plan, dict(roll_max=120.0)),
    ("roll 60, slow flip (lean step 5)", m.plan, dict(step_l=5.0)),
    ("roll 60, sharp flip (lean step 20)", m.plan, dict(step_l=20.0)),
    ("roll 90, sharp flip (lean step 20)", m.plan, dict(roll_max=90.0, step_l=20.0)),
    ("roll 60, joints up to 90", m.plan, dict(joint_max=90.0)),
    ("aim point free to slide +-30 mm", m.plan, dict(shifts=m.SHIFTS_WIDE, leans=np.arange(-35.0, 36.0, 5.0))),
    ("lean table every 5 deg instead of 2.5", m.plan, dict(leans=np.arange(-35.0, 36.0, 5.0))),
    ("lean at most 15", m.plan, dict(leans=np.arange(-15.0, 16.0, 5.0))),
    ("lean at most 25", m.plan, dict(leans=np.arange(-25.0, 26.0, 5.0))),
    ("no lean (table reduced to the vertical pose)", m.plan, dict(leans=np.array([0.0]), shifts=np.array([0.0]))),
    ("sweep cut by 20 deg at each end (300 deg)", m.plan, dict(trim=20.0)),
    ("sweep cut by 40 deg at each end (260 deg)", m.plan, dict(trim=40.0)),
    ("no extra margins (harness limits only)", m.plan, dict(margins=dict(grip=m.CLEAR_PX, edge=m.EDGE_PX, lens=m.LENS_MIN, tip_z=m.TIP_Z, cam_z=m.CAM_Z, tip_brick=m.TIP_BRICK, wrist_z=m.WRIST_Z, dmin=0.11, dmax=0.21))),
    ("wrist 140 mm from the brick instead of 135", m.plan, dict(dist=0.140)),
    ("wrist 145 mm from the brick", m.plan, dict(dist=0.145)),
    ("two passes at fixed poses, roll 90, reversal", two_pass, {}),
    ("two passes at fixed poses, roll 60, reversal", two_pass, dict(roll_max=60.0)),
]


def run(name, fn, kw, offsets=((0.0, 0.0),)):
    R = []; tp = 0.0
    for xy in GRID:
        t0 = time.time(); fr = fn(xy, **kw); tp = max(tp, time.time() - t0)
        if fr is None: R.append(None); continue
        for dx, dy in offsets:
            xy2 = (xy[0] + dx, xy[1] + dy); e = evaluate(fr, xy2); e["blur"] = blur(fr, xy2); R.append(e)
    ok = [r for r in R if r is not None and r["ok"]]; got = [r for r in R if r is not None]
    if not got: print(f"{name:46s} | no path anywhere"); return
    print(f"{name:46s} | ok {len(ok):2d}/{len(R)} | worst {min(r['wall_worst'] for r in got):4.1f} | median {np.mean([r['wall_median'] for r in got]):4.1f} | unseen {sum(r['unseen'] for r in got):3d} unsafe {sum(r['unsafe'] for r in got):3d}"
          f" | time {max(r['time_s'] for r in got):4.1f} s | joint {max(r['max_joint_speed'] for r in got):5.1f} roll {max(r['max_roll_speed'] for r in got):5.1f}"
          f" | px/frame {max(r['blur'][0] for r in got):4.1f} max {np.mean([r['blur'][1] for r in got]):4.1f} typ | plan {tp:.2f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "robust":
        for dist in (0.135, 0.140):
            for d in (0.005, 0.010):
                run(f"wrist {1000*dist:.0f}, brick {1000*d:.0f} mm off (4 ways)", m.plan, dict(dist=dist), offsets=((d, 0), (-d, 0), (0, d), (0, -d)))
    else:
        for v in VARIANTS: run(*v)
