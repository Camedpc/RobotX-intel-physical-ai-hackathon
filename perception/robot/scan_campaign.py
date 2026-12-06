"""Several inspection scans of the blue brick around one spot: scan, push the brick somewhere else with the closed
fingers, search again, scan ... Each scan is a full run of inspect_brick.py (search, place, turn), as in the pipeline.

    python scan_campaign.py OUT [--n 5] [--first 1]      writes OUT/scan1 ... scanN and OUT/campaign.json
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=5); ap.add_argument("--first", type=int, default=1)
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
claim()
OFFS = np.array([(35, 25), (-30, 30), (-35, -25), (30, -30), (0, 40), (40, 0), (0, -40), (-40, 0)]) / 1000.0   # where to send the brick, from its first place
SAG = Path(__file__).parent / "sag.json"; CJ = out / "campaign.json"
camp = json.load(open(CJ)) if CJ.exists() else {"scans": []}

def ik_tip(target, seed, roll):
    """Joints that put the fingertips at `target` (robot frame, m), as upright as the arm can."""
    names = JOINTS[:4]; lo = np.array([kin.lo[j] + 0.02 for j in names]); hi = np.array([kin.hi[j] - 0.02 for j in names]); best = None
    rng = np.random.default_rng(1)
    for sd in [seed] + [{j: seed[j] + rng.normal(0, 0.3) for j in JOINTS} for _ in range(5)]:
        x0 = np.clip([sd[j] for j in names], lo + 0.01, hi - 0.01)
        def res(x):
            q = dict(zip(names, x), wrist_roll=roll); return np.concatenate([geom(q)[2] - target, [0.03 * np.radians(tilt_of(q))], 1e-3 * (x - x0)])
        sol = least_squares(res, x0, bounds=(lo, hi)); q = dict(zip(names, sol.x), wrist_roll=roll)
        e = 1000 * float(np.linalg.norm(geom(q)[2] - target)); cost = e + 0.1 * tilt_of(q) + 10 * max(abs(q[j] - seed[j]) for j in names)
        if best is None or cost < best[0]: best = (cost, q, e)
    return best[1], best[2]

def plan_push(p, target, others, q0, z_hi):
    """Waypoints (fingertip positions) and joints for pushing the brick at p towards target, or None with the reason."""
    v = target - p; L = min(float(np.linalg.norm(v)), 0.055)
    if L < 0.015: return None, "already there"
    d = v / np.linalg.norm(v); S = p - 0.045 * d; E = p + (L - 0.035) * d; end = p + L * d
    if not 0.195 <= np.linalg.norm(end) <= 0.27: return None, "would leave the brick outside 19.5 to 27 cm from the base"
    for pt, gap in [(x, 30) for x in np.linspace(S, E, 8)] + [(end, 40)]:
        if not 0.11 <= np.linalg.norm(pt) <= 0.29: return None, "finger path out of reach"
        for poly in others:
            if cv2.pointPolygonTest(np.array(poly, np.float32), (float(pt[0] * 1000), float(pt[1] * 1000)), True) > -gap: return None, "too close to another object"
    n = max(int(np.ceil(np.linalg.norm(E - S) / 0.01)), 1)
    pts = [np.r_[S, z_hi], np.r_[S, 0.016]] + [np.r_[S + (E - S) * k / n, 0.016] for k in range(1, n + 1)] + [np.r_[E, 0.07]]
    qs = []; seed = q0
    for pt in pts:
        q, e = ik_tip(pt, seed, q0["wrist_roll"])
        if e > 2.5 or tilt_of(q) > 35: return None, f"arm cannot reach the push path ({e:.0f} mm off, tilt {tilt_of(q):.0f} deg)"
        if np.hypot(*cam_pose(q)[:2, 3]) < LENS_MIN: return None, "camera would come too close to the robot's body"
        qs.append(q); seed = q
    return (pts, qs, L, d), ""

def push(k, log, outward=False):
    p = np.array(log["brick_mm"][:2]) / 1000.0; others = log.get("others_mm", []); home = np.array(camp["home_mm"]) / 1000.0
    bias = json.load(open(SAG)) if SAG.exists() else {j: 0.0 for j in JOINTS}
    arm = Arm(); q0 = arm.q(); z_hi = max(geom(q0)[2][2], 0.045); why = []
    # every direction, 45 mm: take the safe one that ends farthest from the places already scanned
    if lens_closest(q0) >= LENS_MIN:        # safe to turn the wrist here: push with the camera on the side away from the body
        ends = [kin.ticks_to_rad('wrist_roll', units_to_ticks('wrist_roll', u)) for u in (-93.3, 95.4)]
        q0 = {**q0, 'wrist_roll': max(ends, key=lambda r: np.hypot(*cam_pose({**q0, 'wrist_roll': r})[:2, 3]))}; arm.move(q0, 60.0)
    been = [np.array(s["brick_mm"]) / 1000.0 for s in camp["scans"]] + [p]; plan = None; best = -1
    for an in ([np.degrees(np.arctan2(p[1], p[0]))] if outward else np.arange(0, 360, 20)):
        t = p + 0.045 * np.array([np.cos(np.radians(an)), np.sin(np.radians(an))]); far = min(np.linalg.norm(t - b) for b in been)
        if far <= best: continue
        pl, reason = plan_push(p, t, others, q0, z_hi)
        if pl: plan, best = pl, far
        else: why.append(reason)
    if plan is None:
        arm.ph.closePort(); print(f"   no safe push found ({'; '.join(sorted(set(why)))})"); return None
    pts, qs, L, d = plan; cmd = lambda q: {j: q[j] + bias[j] for j in JOINTS}
    print(f"   pushing the brick {L*1000:.0f} mm towards x {(p + L*d)[0]*1000:.0f} y {(p + L*d)[1]*1000:.0f} mm")
    arm.move(cmd(qs[0]), 40.0); arm.move(cmd(qs[1]), 30.0, settle=0.6); z = geom(arm.q())[2][2]
    if abs(z - 0.016) > 0.003:                      # fingertips not where planned (sag): correct the height once
        fix = 0.016 - z
        for i in range(1, len(pts) - 1):
            pts[i][2] += fix; qs[i], _ = ik_tip(pts[i], qs[i], q0["wrist_roll"])
        arm.move(cmd(qs[1]), 20.0, settle=0.6); z = geom(arm.q())[2][2]
    for q in qs[2:-1]: arm.move(cmd(q), 25.0)
    tip = geom(arm.q())[2]; arm.move(cmd(qs[-1]), 40.0, settle=0.5); arm.ph.closePort()
    print(f"   fingertips were {z*1000:.0f} mm above the table; push ended at x {tip[0]*1000:.0f} y {tip[1]*1000:.0f} mm")
    return {"from_mm": (p * 1000).round(1).tolist(), "planned_to_mm": ((p + L * d) * 1000).round(1).tolist(), "tip_height_mm": round(z * 1000, 1)}

import shutil
k = args.first; tries = 0
while k <= args.n:
    d = out / f"scan{k}"; print(f"--- scan {k} of {args.n} ---", flush=True)
    if d.exists(): shutil.rmtree(d)
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "inspect_brick.py"), str(d), "--go"], capture_output=True, text=True)
    print("\n".join("   " + l for l in r.stdout.strip().splitlines()[1:]), flush=True)
    if r.returncode != 0 and (d / "log.json").exists() and tries < 2:       # refused, too close to the base: push the brick outward, scan again
        tries += 1; print("   " + r.stderr.strip().splitlines()[-1]); camp.setdefault("home_mm", json.load(open(d / "log.json"))["brick_mm"][:2])
        if push(k, json.load(open(d / "log.json")), outward=True) is None: break
        continue
    if r.returncode != 0 or not (d / "log.json").exists(): print("   scan failed:", r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode); break
    log = json.load(open(d / "log.json")); camp.setdefault("home_mm", log["brick_mm"][:2])
    entry = {"scan": k, "brick_mm": log["brick_mm"][:2], "off_axis_mm": log["off_axis_mm"], "frames": log.get("sweep_frames"), "t": log["t"]}
    if k < args.n: entry["push"] = push(k, log)
    camp["scans"] = [s for s in camp["scans"] if s["scan"] != k] + [entry]; json.dump(camp, open(CJ, "w"), indent=1); k += 1; tries = 0
print("campaign finished" if k > args.n else "campaign stopped early")
