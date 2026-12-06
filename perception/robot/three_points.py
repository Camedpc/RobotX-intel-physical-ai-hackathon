r"""Inspection in three points: the wrist goes to three places off the brick's centre, 120 degrees apart round it.
At each place the wrist roll turns a third of its range while the camera looks at the brick from the side; the roll
never stops: it keeps turning while the other four joints go to the next place.

  python three_points.py OUT --from SCAN_DIR        plan only: writes OUT/plan.json (for the page three_points.html)
  python three_points.py OUT --from SCAN_DIR --go   run OUT/plan.json's motion on the arm and record it

Planning (kinematic model, nothing sent): for each third of the roll range, the four other joints are chosen so that
the camera is as low above the table as it can be over that third, with the whole brick in view clear of the fingers,
fingertips and camera clear of the table and the brick, camera clear of the robot's base.
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from perception.inspect360.segment import GRIPPER_POLY

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--from", dest="src"); ap.add_argument("--brick", type=float, nargs=2)
ap.add_argument("--go", action="store_true"); ap.add_argument("--roll-speed", type=float, default=40.0, help="deg/s of the wrist roll, constant over the whole path")
ap.add_argument("--joint-speed", type=float, default=60.0, help="deg/s allowed for the other joints between two points")
ap.add_argument("--min-wall", type=float, default=15.0)
ap.add_argument("--triangle", type=float, help="mm. Fixed triangle instead of the search: the wrist stays vertical at the height it has above the brick and goes to the three corners of a triangle centred on the brick, this far from its centre")
ap.add_argument("--tri-turn", type=float, default=0.0, help="deg. 0: each corner is on the side where the camera is during its third of the turn (camera further out, lower); 180: the opposite side")
ap.add_argument("--tri-lean", type=float, default=0.0, help="deg. Lean of the wrist at the corners. The arm can only lean towards or away from its base, so each corner leans by this angle times how much its camera side faces away from the base (+) or towards it (-); the sideways part of the triangle stays a shift")
ap.add_argument("--tri-height", type=float, default=135.0, help="mm from the wrist to the table point under it")
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
xy = args.brick if args.brick else json.load(open(Path(args.src) / "log.json"))["brick_mm"][:2]
p = np.array([xy[0] / 1000, xy[1] / 1000, 0.012]); rad = p[:2] / np.linalg.norm(p[:2]); tan = np.array([-rad[1], rad[0]])
REF = {j: kin.ticks_to_rad(j, units_to_ticks(j, u)) for j, u in zip(JOINTS, (0, 6.6, 9.4, 81.8, 0))}
R0, R1 = (kin.ticks_to_rad("wrist_roll", units_to_ticks("wrist_roll", u)) for u in (-93.3, 95.4))
N4 = JOINTS[:4]; LO = np.array([kin.lo[j] + 0.03 for j in N4]); HI = np.array([kin.hi[j] - 0.03 for j in N4])
GP = GRIPPER_POLY.astype(np.float32); rng = np.random.default_rng(0)
TIP_Z, CAM_Z, TIP_BRICK, CLEAR_PX, EDGE_PX = 0.035, 0.045, 0.033, 62.0, 100.0     # clearances asked of the model


def look(q):
    """Everything about one pose: where the camera is round the brick, what it sees, how much room there is."""
    T = cam_pose(q); c = T[:3, 3]; d = c - p; n = np.linalg.norm(d); v = d / n; o, a, tcp = geom(q); px = to_pixel(T, p)
    if px is None: px = np.array([-999.0, -999.0])
    grip = -cv2.pointPolygonTest(GP, (float(px[0]), float(px[1])), True)              # px from the fingers (+ = outside)
    edge = min(px[0], 640 - px[0], px[1], 480 - px[1])
    return dict(az=float(np.degrees(np.arctan2(v[:2] @ tan, v[:2] @ rad))), el=float(np.degrees(np.arcsin(v[2]))), dist=float(n), px=px, grip=float(grip), edge=float(edge),
                tip_z=float(tcp[2]), cam_z=float(c[2]), tip_brick=float(np.linalg.norm(tcp - p)), lens=float(np.hypot(c[0], c[1])), wrist_z=float(o[2]), T=T)
def good(L):
    safe = L["tip_z"] >= TIP_Z and L["cam_z"] >= CAM_Z and L["tip_brick"] >= TIP_BRICK and L["lens"] >= LENS_MIN and L["wrist_z"] >= 0.05
    return bool(safe), bool(L["grip"] >= CLEAR_PX and L["edge"] >= EDGE_PX and 0.11 <= L["dist"] <= 0.21)


LAST = Path(__file__).parent / "three_points_last.json"      # the three poses of the last plan: a head start for the next one
WARM = json.load(open(LAST)) if LAST.exists() else None


def station(rolls, k=0):
    """The four joints that give the lowest camera over these roll angles, the brick staying fully in view and all clear."""
    h = lambda x: max(x, 0.0)
    def res(x):
        r = []
        for roll in rolls:
            L = look(dict(zip(N4, x), wrist_roll=roll))
            r += [(L["el"] - 20) / 12, 6 * h(CLEAR_PX + 8 - L["grip"]) / 20, 6 * h(EDGE_PX + 8 - L["edge"]) / 20, 300 * h(TIP_Z + 0.007 - L["tip_z"]), 300 * h(CAM_Z + 0.004 - L["cam_z"]),
                  300 * h(TIP_BRICK + 0.007 - L["tip_brick"]), 300 * h(LENS_MIN + 0.015 - L["lens"]), 100 * h(0.115 - L["dist"]), 100 * h(L["dist"] - 0.20)]
        return np.array(r)
    best = None; wide = [REF] + [{j: REF[j] + rng.normal(0, 0.5) for j in JOINTS} for _ in range(40)]
    quick = [dict(zip(N4, WARM[k]))] + [{j: WARM[k][n] + rng.normal(0, 0.08) for n, j in enumerate(N4)} for _ in range(5)] if WARM else []
    for n, sd in enumerate(quick + wide):       # the last plan's poses first; the wide search only when they do not fit this brick
        if n == len(quick) and best is not None: break
        x0 = np.clip([sd[j] for j in N4], LO + 0.01, HI - 0.01)
        s = least_squares(res, x0, bounds=(LO, HI), max_nfev=120)
        Ls = [look(dict(zip(N4, s.x), wrist_roll=r)) for r in rolls]; ok = all(all(good(L)) for L in Ls); el = float(np.mean([L["el"] for L in Ls]))
        if ok and (best is None or el < best[0]): best = (el, s.x)
    return None if best is None else dict(zip(N4, best[1]))


def frames_of(q):
    """Origins of the arm's joints, the fingertip point and the camera, for the drawings (metres, robot frame)."""
    T = np.eye(4); pts = [[0, 0, 0]]
    for j in kin.chain.chain:
        T = T @ j["origin"]
        if j["type"] in ("revolute", "continuous"):
            pts.append(T[:3, 3].tolist()); T = T @ np.r_[np.c_[cv2.Rodrigues(j["axis"] / np.linalg.norm(j["axis"]) * q[j["name"]])[0], [0, 0, 0]], [[0, 0, 0, 1]]]
    return pts + [(T @ kin.T_gt)[:3, 3].tolist()]


def make_plan():
    cuts = np.linspace(R0, R1, 4); st = []
    for k in range(3):
        if args.triangle is not None:
            if k == 0: qc, e, _ = ik_axis(p, args.tri_height / 1000, 0.0, [REF])
            a = np.radians(look({**qc, "wrist_roll": (cuts[k] + cuts[k + 1]) / 2})["az"] + args.tri_turn); aim = p + args.triangle / 1000 * np.r_[np.cos(a) * rad + np.sin(a) * tan, 0]
            if args.tri_lean:
                aim = p + args.triangle / 1000 * np.r_[np.sin(a) * tan, 0]; T = np.radians(args.tri_lean) * np.cos(a); d = args.tri_height / 1000
                def res(x):
                    o, ax, _ = geom(dict(zip(N4, x), wrist_roll=0.0)); return np.r_[o + d * ax - aim, 0.1 * (np.arctan2(-(ax[:2] @ rad), -ax[2]) - T)]
                sol = least_squares(res, [qc[j] for j in N4], bounds=(LO, HI)); q = dict(zip(N4, sol.x)); e = 1000 * float(np.linalg.norm(res(sol.x)[:3])); tl = float(np.degrees(res(sol.x)[3] / 0.1 + T))
            else: q, e, tl = ik_axis(aim, args.tri_height / 1000, 0.0, [qc, REF]); q = {j: q[j] for j in N4}
            if e > 8: sys.exit(f"corner {k + 1}: the arm cannot hold the wrist vertical there (off by {e:.0f} mm)")
            print(f"corner {k + 1}: {args.triangle:.0f} mm from the brick's centre, towards side {np.degrees(a):+.0f}; wrist axis {tl:.1f} deg from vertical")
        else: q = station(np.linspace(cuts[k], cuts[k + 1], 7), k)
        if q is None: sys.exit(f"point {k + 1}: no pose keeps the brick in view and everything clear over its third of the turn")
        st.append(q); L = [look({**q, "wrist_roll": r}) for r in np.linspace(cuts[k], cuts[k + 1], 7)]
        print(f"point {k + 1}: roll {np.degrees(cuts[k]):+.0f} to {np.degrees(cuts[k + 1]):+.0f} deg | camera on side {L[0]['az']:+.0f} to {L[-1]['az']:+.0f}, {min(x['el'] for x in L):.0f} to {max(x['el'] for x in L):.0f} deg above the table | "
              f"fingertips {min(x['tip_z'] for x in L)*1000:.0f} mm up, {min(x['tip_brick'] for x in L)*1000:.0f} mm from the brick | joints {np.round([np.degrees(q[j]) for j in N4]).astype(int).tolist()}")
    # timing: the roll turns at constant speed; the other joints change point around each cut, as fast as allowed
    w = np.radians(args.roll_speed); total = (R1 - R0) / w
    blend = [1.5 * max(abs(st[k + 1][j] - st[k][j]) for j in N4) / np.radians(args.joint_speed) for k in range(2)]
    tc = [(cuts[k + 1] - R0) / w for k in range(2)]
    def at(t):
        q = dict(st[0])
        for k in range(2):
            s = np.clip((t - (tc[k] - blend[k] / 2)) / blend[k], 0, 1); s = 3 * s * s - 2 * s ** 3
            if s > 0: q = {j: st[k][j] + s * (st[k + 1][j] - st[k][j]) for j in N4}
        return {**q, "wrist_roll": R0 + w * t}
    fr = []; n = int(total * 30) + 1
    for i in range(n):
        t = i / 30; q = at(t); L = look(q); safe, seen = good(L); k = 0 if t < tc[0] else 1 if t < tc[1] else 2
        moving = any(abs(t - tc[m]) < blend[m] / 2 for m in range(2))
        fr.append(dict(t=round(t, 3), q=[round(float(q[j]), 5) for j in JOINTS], az=round(L["az"], 1), el=round(L["el"], 1), dist=round(L["dist"] * 1000), px=[round(float(v)) for v in L["px"]],
                       safe=safe, seen=seen, point=k + 1, moving=bool(moving), tip_z=round(L["tip_z"] * 1000), tip_brick=round(L["tip_brick"] * 1000),
                       arm=np.round(np.array(frames_of(q)) * 1000, 1).tolist(), cam=np.round(L["T"][:3, 3] * 1000, 1).tolist(), R=np.round(L["T"][:3, :3], 4).tolist()))
    use = [f for f in fr if f["seen"] and f["safe"]]; az, el = np.radians([f["az"] for f in use]), np.radians([f["el"] for f in use])
    wall = [round(float(max(np.degrees(np.arcsin(np.clip(np.cos(el) * np.cos(az - a), -1, 1))).max(), 0)), 1) for a in np.radians(np.arange(0, 360, 5))]
    frames15 = [int((np.degrees(np.arcsin(np.clip(np.cos(el) * np.cos(az - a), -1, 1))) >= args.min_wall).sum()) for a in np.radians(np.arange(0, 360, 5))]
    plan = dict(brick_mm=(p * 1000).round(1).tolist(), roll_deg=[float(np.degrees(R0)), float(np.degrees(R1))], cuts_deg=np.degrees(cuts).round(1).tolist(), roll_speed=args.roll_speed, joint_speed=args.joint_speed,
                stations=[[float(q[j]) for j in N4] for q in st], blend_s=[round(b, 2) for b in blend], cut_s=[round(float(x), 2) for x in tc], total_s=round(total, 2), min_wall=args.min_wall,
                wall=wall, frames15=frames15, camera=dict(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy), gripper_poly=GRIPPER_POLY.tolist(), frames=fr,
                limits=dict(tip_z=TIP_Z * 1000, cam_z=CAM_Z * 1000, tip_brick=TIP_BRICK * 1000))
    lens = [float(np.hypot(f["cam"][0], f["cam"][1])) for f in fr]; plan["lens_min_mm"] = round(min(lens), 1)
    print(f"camera lens to the base axis: {min(lens):.0f} mm at the closest (t = {fr[int(np.argmin(lens))]['t']:.1f} s); limit {LENS_MIN*1000:.0f} mm")
    if args.triangle is None: json.dump(plan["stations"], open(LAST, "w"))
    unsafe = sum(not f["safe"] for f in fr); unseen = sum(not f["seen"] for f in fr)
    print(f"whole path: {total:.1f} s, roll at {args.roll_speed:.0f} deg/s without stopping; changes of point take {blend[0]:.1f} s and {blend[1]:.1f} s")
    print(f"frames: {len(fr)} | not clear (model): {unsafe} | brick not fully in view: {unseen}")
    print(f"a side wall, whichever way it faces, is seen at {min(wall):.0f} deg at worst (median {np.median(wall):.0f}, best {max(wall):.0f}); asked: {args.min_wall:.0f} | frames showing it at {args.min_wall:.0f} deg or more: at least {min(frames15)}")
    return plan, at, total


plan, at, total = make_plan()
json.dump(plan, open(out / "plan.json", "w"), separators=(",", ":"))
if not args.go: sys.exit(f"plan only -> {out / 'plan.json'} (add --go to run it)")
if any(not f["safe"] for f in plan["frames"]) or min(plan["wall"]) < args.min_wall: sys.exit("the plan does not pass its own checks; not moving")

# ---- run: go to point 1 with the roll at its start, then the whole path in one go, recording -----------------------
import queue, threading
SAG = Path(__file__).parent / "sag.json"; bias = json.load(open(SAG)) if SAG.exists() else {j: 0.0 for j in JOINTS}
arm = Arm(); cap = open_camera(); q0 = arm.q(); start = at(0.0)
for s in np.linspace(0, 1, 40):
    if not good(look({j: q0[j] + s * (start[j] - q0[j]) for j in JOINTS}))[0]: sys.exit("the way from here to point 1 is not clear in the model. Run inspect_brick.py OUT --go --no-sweep first.")
arm.move({j: start[j] + bias.get(j, 0.0) for j in JOINTS}, 40.0, settle=0.5)
Q = queue.Queue(maxsize=300); rows = []
def writer():
    mk = lambda n, sz: cv2.VideoWriter(str(out / n), cv2.VideoWriter_fourcc(*"mp4v"), 30, sz)
    w1, w3 = mk("sweep_1080.mp4", (1920, 1080)), mk("sweep_wrist.mp4", (640, 480))
    while (item := Q.get()) is not None: w1.write(item[0]); w3.write(item[1])
    w1.release(); w3.release()
wt = threading.Thread(target=writer); wt.start(); closest = [9.0]; t0 = time.time()
try:
    while True:
        t = min(time.time() - t0, total); q = at(t); arm.write({j: kin.rad_to_ticks(j, q[j] + bias.get(j, 0.0)) for j in JOINTS}); now = arm.read()
        if STOPF.exists(): arm.write(now); sys.exit("EMERGENCY STOP pressed. Holding.")
        cnow = cam_pose(kin.q_from_ticks(now))[:3, 3]; closest[0] = min(closest[0], float(np.hypot(cnow[0], cnow[1])))
        if np.hypot(cnow[0], cnow[1]) < LENS_MIN - 0.004: arm.write(now); sys.exit(f"STOP: camera {np.hypot(cnow[0], cnow[1])*1000:.0f} mm from the base axis (limit {LENS_MIN*1000:.0f}). Holding.")
        if max(abs(now[j] - kin.rad_to_ticks(j, q[j] + bias.get(j, 0.0))) for j in JOINTS) > 300: arm.write(now); sys.exit("STOP: a joint is far from its command (blocked?). Holding.")
        ok, f = cap.read()
        if ok: Q.put((cap.full, f)); rows.append([time.time(), t] + [ticks_to_units(j, now[j]) for j in JOINTS] + [(now["gripper"] - 2047) / 14.92]); publish(f, f"three points: {t:.1f} / {total:.1f} s")
        if t >= total: break
finally:
    Q.put(None); wt.join(); cap.release(); np.save(out / "sweep_states.npy", np.array(rows))
print(f"{len(rows)} frames recorded in {out} ({time.time() - t0:.1f} s); camera lens came {closest[0]*1000:.0f} mm from the base axis at the closest, from the joint readings (limit {LENS_MIN*1000:.0f})")
