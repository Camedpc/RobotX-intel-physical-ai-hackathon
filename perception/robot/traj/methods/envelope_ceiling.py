r"""The ceiling: for a brick 160, 200 and 250 mm from the base, and for each camera side round it (every 10 degrees),
the lowest the camera can look at the brick from, all five joints free, the harness's limits met (once exactly, once
with this method's margins), the whole brick in view clear of the fingers. Simulation only.

    python perception/robot/traj/methods/envelope_ceiling.py      writes outputs/traj/envelope/envelope.json

Side (azimuth): direction from the brick to the camera seen from above, 0 = away from the base, 180 = towards it,
+90 = to the left seen from the base. A wall whose outward normal points to side a is seen at 90 - elevation by a
camera on side a.
"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from common import JOINTS, OUT, brick
import envelope_lib as E

SIDES = np.arange(-180, 180, 10)


def adiff(a, b): return (a - b + 180) % 360 - 180


def ceiling(xy, lim, rng):
    p = brick(xy); Q, L = E.grid(p, lim, step=5.0, pan_half=28.0, el_max=75.0); seeds = []; owner = []
    for k, a in enumerate(SIDES):
        m = np.where(np.abs(adiff(L["az"], a)) <= 5)[0] if len(Q) else []
        for i in (m[np.argsort(L["el"][m])[:4]] if len(m) else []): seeds.append(Q[i]); owner.append(k)
    owner = np.array(owner); seeds = np.array(seeds)
    score = lambda Lc, i: np.where(np.abs(adiff(Lc["az"], SIDES[owner[i]])) <= 5, -Lc["el"], -1e9)
    Qc, best = E.climb(seeds, p, score, lim, rounds=27, n=300, sigma=5.0, rng=rng); rows = []
    for k, a in enumerate(SIDES):
        m = np.where(owner == k)[0]
        if not len(m) or best[m].max() < -1e8: rows.append(dict(side=int(a), el=None)); continue
        q = Qc[m[np.argmax(best[m])]]; Lq = E.looks(q, p); s = {n: float(v[0]) for n, v in E.slack(Lq, lim).items()}
        why = [n for n, v in s.items() if v < 1.5] + [f"{j}_limit" for i, j in enumerate(JOINTS) if min(q[i] - E.QLO[i], E.QHI[i] - q[i]) < np.radians(1.5)]
        rows.append(dict(side=int(a), el=round(float(Lq["el"][0]), 1), wall=round(90 - float(Lq["el"][0]), 1), cam_height_mm=round(float(Lq["cam_z"][0]) * 1000), dist_mm=round(float(Lq["dist"][0]) * 1000),
                         limited_by=why, q_deg=[round(float(np.degrees(v)), 1) for v in q]))
    # best angle on a wall facing each direction, from any reachable pose (a camera a little to one side may do better than the one in front)
    el = np.array([r["el"] if r["el"] is not None else 90.0 for r in rows])
    for k, a in enumerate(SIDES): rows[k]["wall_ceiling"] = round(float(np.degrees(np.arcsin(np.cos(np.radians(el)) * np.cos(np.radians(adiff(SIDES, a))))).max()), 1)
    return rows


if __name__ == "__main__":
    rng = np.random.default_rng(0); res = dict(note="side = azimuth of the camera round the brick, deg (0 away from the base, 180 towards it); el = lowest elevation of the camera seen from the brick; "
               "wall = 90 - el; wall_ceiling = best angle any reachable pose gives on a wall facing that side", sides=SIDES.tolist(), hard_limits=E.HARD, margin_limits=E.SOFT, bricks={})
    for r in (0.16, 0.20, 0.25):
        t = time.time(); e = dict(with_margin=ceiling((r, 0.0), E.SOFT, rng), harness_limits=ceiling((r, 0.0), E.HARD, rng)); res["bricks"][str(int(r * 1000))] = e
        print(f"\nbrick {1000*r:.0f} mm ({time.time()-t:.0f} s)   side: wall angle with margin / at the harness limits   [limited by, with margin]")
        for a, b in zip(e["with_margin"], e["harness_limits"]):
            f = lambda x: f"{x['wall']:5.1f}" if x["el"] is not None else "  -  "
            print(f"  {a['side']:5d}: {f(a)} / {f(b)}   ceiling on that wall {a['wall_ceiling']:5.1f} / {b['wall_ceiling']:5.1f}   {', '.join(a.get('limited_by', ['unreachable']))}")
        for k in ("with_margin", "harness_limits"):
            w = [x["wall_ceiling"] for x in e[k]]; print(f"  {k}: worst wall {min(w):.1f}, median {np.median(w):.1f}")
    (OUT / "envelope").mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT / "envelope" / "envelope.json", "w"), indent=1)
