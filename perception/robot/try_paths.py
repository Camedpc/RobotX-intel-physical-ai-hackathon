r"""Try other inspection paths round the brick, to see its side walls more squarely.

  python try_paths.py OUT --from SCAN_DIR --path ring            plan only: prints the moves, sends nothing
  python try_paths.py OUT --from SCAN_DIR --path ring --go       do it; writes OUT/sweep_wrist.mp4, sweep_1080.mp4,
                                                                  sweep_states.npy, plan.json
SCAN_DIR is a run of inspect_brick.py (its log.json gives where the brick is); or give --brick X Y in mm.

  --path ring    the camera goes round the brick as low as the arm can at each side, all five joints moving
  --path leans   plain wrist turns with the roll axis through the brick, leaning --leans degrees in the arm's plane
                 (+ = wrist on the base side of the brick)
Every move is checked in the kinematic model before anything is sent: fingertips, camera and wrist above the table,
fingertips away from the brick, camera away from the robot's base. A move that fails goes over the pose above the
brick instead; if that fails too, the pose is left out.
"""
import argparse, json, queue, sys, threading, time
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from perception.inspect360.segment import GRIPPER_POLY

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--from", dest="src"); ap.add_argument("--brick", type=float, nargs=2)
ap.add_argument("--path", choices=("ring", "leans"), default="ring"); ap.add_argument("--go", action="store_true")
ap.add_argument("--leans", default="-20,10"); ap.add_argument("--floor", type=int, default=35, help="ring: lowest camera height above the table, degrees")
ap.add_argument("--speed", type=float, default=20.0); ap.add_argument("--step", type=int, default=10)
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
xy = args.brick if args.brick else json.load(open(Path(args.src) / "log.json"))["brick_mm"][:2]
p = np.array([xy[0] / 1000, xy[1] / 1000, 0.012]); rad = p[:2] / np.linalg.norm(p[:2]); tan = np.array([-rad[1], rad[0]])
REF = {j: kin.ticks_to_rad(j, units_to_ticks(j, u)) for j, u in zip(JOINTS, (0, 6.6, 9.4, 81.8, 0))}
ROLL = tuple(kin.ticks_to_rad("wrist_roll", units_to_ticks("wrist_roll", u)) for u in (-93.3, 95.4))
LO = np.array([kin.lo[j] + 0.02 for j in JOINTS]); HI = np.array([kin.hi[j] - 0.02 for j in JOINTS]); LO[4], HI[4] = ROLL
GP = GRIPPER_POLY.astype(np.float32); rng = np.random.default_rng(0)


def safe(q):
    """Clear of the table, the brick and the robot's own base (model)."""
    T = cam_pose(q); c = T[:3, 3]; o, a, tcp = geom(q)
    return bool(tcp[2] >= 0.030 and c[2] >= 0.035 and o[2] >= 0.045 and np.linalg.norm(tcp - p) >= 0.030 and np.linalg.norm(c - p) >= 0.07
                and np.hypot(c[0], c[1]) >= LENS_MIN)
def view(q):
    """(side of the brick the camera is on, its height above the table, both in degrees; brick well in view and pose safe)."""
    T = cam_pose(q); d = T[:3, 3] - p; v = d / np.linalg.norm(d); px = to_pixel(T, p)
    ok = px is not None and 40 <= px[0] <= 600 and 40 <= px[1] <= 440 and cv2.pointPolygonTest(GP, (float(px[0]), float(px[1])), True) < -25 and safe(q)
    return float(np.degrees(np.arctan2(v[:2] @ tan, v[:2] @ rad))), float(np.degrees(np.arcsin(v[2]))), bool(ok)
def leg_ok(q0, q1, n=40):
    return all(safe({j: q0[j] + s * (q1[j] - q0[j]) for j in JOINTS}) for s in np.linspace(0, 1, n))


def ik_lean(tilt, dist=0.135):
    names = JOINTS[:4]; best = None; r3 = np.r_[rad, 0]
    for sd in [REF] + [{j: REF[j] + rng.normal(0, 0.4) for j in JOINTS} for _ in range(8)]:
        x0 = np.clip([sd[j] for j in names], LO[:4] + 0.01, HI[:4] - 0.01)
        def res(x):
            o, a, _ = geom(dict(zip(names, x), wrist_roll=0.0))
            return np.concatenate([o + dist * a - p, [0.1 * (np.arctan2(a @ r3, -a[2]) - np.radians(tilt))], 1e-4 * (x - x0)])
        s = least_squares(res, x0, bounds=(LO[:4], HI[:4])); r = res(s.x); e = 1000 * np.linalg.norm(r[:3]); te = abs(np.degrees(r[3] / 0.1))
        if best is None or e + te < best[0]: best = (e + te, dict(zip(names, s.x), wrist_roll=0.0), e, te)
    return best[1] if best[2] < 2.5 and best[3] < 1.5 else None


def ring(floor, step, seeds_n=14):
    """One pose per side of the brick (az = -170 .. 170), as low as the arm reaches, chained for the smallest joint steps."""
    cands = []
    for az in range(-170, 171, step):
        here, levels = [], 0
        for el in range(floor, 66, 5):
            v = np.array([np.cos(np.radians(el)) * np.cos(np.radians(az)), np.cos(np.radians(el)) * np.sin(np.radians(az)), np.sin(np.radians(el))])
            target = p + 0.147 * np.r_[v[0] * rad + v[1] * tan, v[2]]; got = []
            starts = [REF] + [c[0] for c in (cands[-1] if cands else [])][:4] + [{j: rng.uniform(LO[i], HI[i]) for i, j in enumerate(JOINTS)} for _ in range(seeds_n)]
            for sd in starts:
                x0 = np.clip([sd[j] for j in JOINTS], LO + 0.01, HI - 0.01)
                def res(x):
                    T = cam_pose(dict(zip(JOINTS, x))); pc = np.linalg.inv(T) @ np.r_[p, 1]; off = np.array([pc[0], pc[1]]) / max(pc[2], 0.02)
                    return np.concatenate([(T[:3, 3] - target) * 10, np.sign(off) * np.maximum(np.abs(off) - 0.12, 0)])
                s = least_squares(res, x0, bounds=(LO, HI)); q = dict(zip(JOINTS, s.x))
                if np.linalg.norm(cam_pose(q)[:3, 3] - target) < 0.004 and view(q)[2] and all(max(abs(q[j] - g[0][j]) for j in JOINTS) > 0.1 for g in got):
                    got.append((q, el))
            if got: here += got; levels += 1
            if levels == 2: break
        if here: cands.append(here)
    if not cands: return []
    cost = [[0.02 * (el - floor) for _, el in cands[0]]]; back = []
    for i in range(1, len(cands)):
        row, bk = [], []
        for q, el in cands[i]:
            js = [max(cost[-1][k], max(abs(q[j] - cands[i - 1][k][0][j]) for j in JOINTS)) for k in range(len(cands[i - 1]))]
            k = int(np.argmin(js)); row.append(js[k] + 0.002 * (el - floor)); bk.append(k)
        cost.append(row); back.append(bk)
    k = int(np.argmin(cost[-1])); chain = [k]
    for bk in reversed(back): k = bk[k]; chain.append(k)
    return [c[k][0] for c, k in zip(cands, chain[::-1])]


# ---- plan: a list of (name, pose, record while going there) ------------------------------------------------------
home = ik_lean(0.0) or ik_lean(-10.0) or ik_lean(10.0)
if home is None: sys.exit("no pose above the brick: brick out of reach")
home = {**home}; way = []
if args.path == "leans":
    for t in (float(x) for x in args.leans.split(",")):
        q = ik_lean(t)
        if q is None or lens_closest(q) < LENS_MIN: print(f"lean {t:+.0f}: the arm cannot (reach or camera too close to the base), left out"); continue
        way += [(f"lean {t:+.0f} start", {**q, "wrist_roll": ROLL[0]}, False), (f"lean {t:+.0f} turn", {**q, "wrist_roll": ROLL[1]}, True)]
else:
    qs = ring(args.floor, args.step)
    for i, q in enumerate(qs):
        az, el, _ = view(q); rewind = i > 0 and abs(q["wrist_roll"] - qs[i - 1]["wrist_roll"]) > np.pi
        way.append((f"side {az:+4.0f} height {el:2.0f}" + (" (after wrist rewind)" if rewind else ""), q, i > 0 and not rewind))
if not way: sys.exit("nothing to do")

def route(q0, plan):
    """Insert the pose above the brick where a direct move is not safe; drop poses that cannot be reached safely."""
    legs, cur = [], q0
    for name, q, rec in plan:
        if leg_ok(cur, q): legs.append((name, q, rec)); cur = q; continue
        via = {**home, "wrist_roll": cur["wrist_roll"]}; via2 = {**home, "wrist_roll": q["wrist_roll"]}
        if leg_ok(cur, via) and leg_ok(via, via2) and leg_ok(via2, q):
            legs += [("  over the brick", via, False), ("  over the brick, wrist turned", via2, False), (name, q, False)]; cur = q
        else: print(f"   {name}: no safe way there, left out")
    return legs

def show(q0, legs):
    cur = q0; tot = 0
    for name, q, rec in legs:
        d = max(abs(np.degrees(q[j] - cur[j])) for j in JOINTS); t = max(d / args.speed * 1.5, 0.25); tot += t; o, a, tcp = geom(q); c = cam_pose(q)[:3, 3]
        print(f"  {name:38s} {'REC' if rec else '   '} biggest joint move {d:5.1f} deg, {t:4.1f} s | fingertips {tcp[2]*1000:3.0f} mm, camera {c[2]*1000:3.0f} mm above the table | joints {np.round([np.degrees(q[j]) for j in JOINTS]).astype(int).tolist()}")
        cur = q
    print(f"  {len(legs)} moves, about {tot:.0f} s, {sum(r for _, _, r in legs)} recorded")

print(f"brick at x {p[0]*1000:.0f} y {p[1]*1000:.0f} mm ({np.hypot(*p[:2])*1000:.0f} mm from the base); path: {args.path}")
if not args.go:
    legs = route(home, way); print("plan, starting from the pose above the brick:"); show(home, legs)
    json.dump({"brick_mm": (p * 1000).tolist(), "path": args.path, "legs": [[n, [float(q[j]) for j in JOINTS], bool(r)] for n, q, r in legs]}, open(out / "plan.json", "w"), indent=1)
    sys.exit("plan only (add --go)")

# ---- do it -------------------------------------------------------------------------------------------------------
SAG = Path(__file__).parent / "sag.json"; bias = json.load(open(SAG)) if SAG.exists() else {j: 0.0 for j in JOINTS}
arm = Arm(); cap = open_camera(); q0 = arm.q()
if not safe(q0):      # e.g. resting low: first straight to the pose above the brick is not checked by the model
    sys.exit("the arm is not in a pose the model calls safe (too low?). Run inspect_brick.py OUT --go --no-sweep first, it places the wrist above the brick.")
legs = route(q0, way + [("back above the brick", {**home, "wrist_roll": way[-1][1]["wrist_roll"]}, False)]); show(q0, legs)
Q = queue.Queue(maxsize=200); rows = []
def writer():
    mk = lambda n, sz: cv2.VideoWriter(str(out / n), cv2.VideoWriter_fourcc(*"mp4v"), 30, sz)
    w1, w3 = mk("sweep_1080.mp4", (1920, 1080)), mk("sweep_wrist.mp4", (640, 480))
    while (item := Q.get()) is not None: w1.write(item[0]); w3.write(item[1])
    w1.release(); w3.release()
wt = threading.Thread(target=writer); wt.start(); leg_i = [0]
def rec(now):
    ok, f = cap.read()
    if ok:
        Q.put((cap.full, f)); rows.append([time.time()] + [ticks_to_units(j, now[j]) for j in JOINTS] + [(now["gripper"] - 2047) / 14.92, leg_i[0]])
        publish(f, f"{args.path}: {legs[leg_i[0]][0]}")
try:
    for i, (name, q, r) in enumerate(legs):
        leg_i[0] = i; arm.move({j: q[j] + bias.get(j, 0.0) for j in JOINTS}, args.speed, each=rec if r else None, settle=0.3)
finally:
    Q.put(None); wt.join(); cap.release()
    np.save(out / "sweep_states.npy", np.array(rows))
    json.dump({"brick_mm": (p * 1000).tolist(), "path": args.path, "frames": len(rows), "legs": [[n, [float(q[j]) for j in JOINTS], bool(r)] for n, q, r in legs]}, open(out / "plan.json", "w"), indent=1)
print(f"{len(rows)} frames recorded in {out}")
