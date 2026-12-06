"""Raise the camera, find the blue 2x2 brick, put the wrist-roll axis vertically through it, turn around it.

  python inspect_brick.py OUT          plan only: where the arm is, what the camera sees now
  python inspect_brick.py OUT --go     do it; writes OUT/sweep_wrist.mp4, sweep_states.npy, log.json and stage pictures

Inspection pose: roll axis vertical (TILT), through the brick centre, wrist DIST above it (camera ~14 cm from the
brick, which then stays in the middle of the image while the wrist turns).
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from wrist_finder import WristFinder, draw
from perception.tracking.colour import hue_distance

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--go", action="store_true")
ap.add_argument("--hue", default="104", help="hue of the brick to inspect (OpenCV 0-180), or bleu / vert / rouge / jaune / creme"); ap.add_argument("--label", default="", help="free text stored in log.json, e.g. good / defect"); ap.add_argument("--tilt", type=float, default=0.0); ap.add_argument("--dist", type=float, default=0.135)
ap.add_argument("--speed", type=float, default=70.0); ap.add_argument("--search-speed", type=float, default=60.0); ap.add_argument("--sweep-speed", type=float, default=30.0)
ap.add_argument("--no-sweep", action="store_true")
ap.add_argument("--wind", choices=("near", "minus", "plus"), default="near", help="which end of its travel the wrist is turned to while going above the brick: the nearer one, or always the -93 / +95 end")
ap.add_argument("--then", nargs=2, metavar=("METHOD", "OUT"), help="with --no-sweep: once above the brick, play traj/methods/METHOD.py round it, record into OUT and come back to rest, with the same arm and camera (no restart)")
ap.add_argument("--start-away", type=float, help="test: first go to a search view turned this many degrees, so the brick has to be searched for (not timed)")
ap.add_argument("--zone", type=float, nargs=3, default=[200.0, 0.0, 80.0], help="with --hue any: centre x y and radius (mm, robot frame) of the place where the brick is put; the brick nearest its centre is taken")
args = ap.parse_args(); args.hue = None if args.hue == "any" else float({'bleu': 104, 'vert': 79, 'rouge': 176, 'jaune': 27, 'creme': 24}.get(args.hue, args.hue)); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
HI, ROLL_A, ROLL_B = 0.20, -93.3, 95.4
REF = {j: kin.ticks_to_rad(j, units_to_ticks(j, u)) for j, u in zip(JOINTS, (0, 6.6, 9.4, 81.8, 0))}
roll_a, roll_b = (kin.ticks_to_rad("wrist_roll", units_to_ticks("wrist_roll", u)) for u in (ROLL_A, ROLL_B))
arm = Arm(); cap = open_camera(); fd = WristFinder(); log = {"t": {}, "hue": args.hue, "label": args.label}
SAG = Path(__file__).parent / "sag.json"          # how far the joints hung below their command last time: a head start
if args.start_away is not None and args.go:
    q = arm.q(); o, a, tcp = geom(q); d0 = (o[2] - 0.012) / -a[2]; hit = o + d0 * a
    if tcp[2] < 0.08:
        qq, e, _ = ik_axis(np.r_[hit[:2], 0.012], HI, min(tilt_of(q), 12), [q, REF]); arm.move(qq, 40.0); q = qq
    an = np.radians(args.start_away); qq, e, _ = ik_axis(np.array([0.2 * np.cos(an), 0.2 * np.sin(an), 0.012]), HI, 11.6, [q, REF]); arm.move(qq, 40.0, settle=0.5)
clock = time.time()

STAGE = ['starting']
def frame(n=3):
    for _ in range(n): ok, f = cap.read()
    return f
def blue(f, q):
    """Blue 2x2 bricks fully in view: [(candidate, position on the table in the robot frame)]."""
    T = cam_pose(q); d = cam_depth(T)
    if d is None: return [], []
    cands = fd.find(f, d)
    if args.hue is None:      # any colour: the whole brick nearest the centre of the zone; its colour is then kept for the rest of the run
        near = [(float(np.hypot(*(to_table(T, c.centre)[0][:2] * 1000 - args.zone[:2]))), c) for c in cands if c.kind == "cube" and not c.cut and 0.35 <= c.rel_size <= 1.9]
        near = [x for x in near if x[0] <= args.zone[2]]
        if not near: publish(draw(f, cands, None), STAGE[0]); return [], cands
        args.hue = float(min(near, key=lambda x: x[0])[1].hue); log["hue"] = args.hue; log["hue_from"] = "seen"
    good0 = [c for c in cands if c.kind == "cube" and not c.cut and hue_distance(c.hue, args.hue) <= 9 and 0.35 <= c.rel_size <= 1.9]
    good = good0; publish(draw(f, cands, good[0] if good else None), STAGE[0])
    return [(c, to_table(T, c.centre)[0]) for c in good], cands
def shot(name, f, cands, tgt=None, text=""):
    img = draw(f, cands, tgt); cv2.putText(img, text, (8, 470), 0, 0.55, (0, 255, 255), 2); cv2.imwrite(str(out / f"{name}.jpg"), img)

q = arm.q(); o, a, tcp = geom(q); f = frame(5); found, cands = blue(f, q)
print(f"start: fingertips {tcp[2]*1000:.0f} mm, tilt {tilt_of(q):.0f} deg; blue bricks in view now: {[np.round(p[:2]*1000).tolist() for _, p in found]}")
shot("0_start", f, cands, found[0][0] if found else None)
if not args.go: sys.exit("plan only (add --go)")

# ---- 1. raise and search -------------------------------------------------------------------------------------------
t0 = time.time(); arm.gripper(2077); STAGE[0] = '1. searching for the blue brick'
d0 = (o[2] - 0.012) / -a[2]; hit = o + d0 * a; th0 = np.degrees(np.arctan2(hit[1], hit[0])); seed = q
def look(r, ang, tilt):
    global seed
    aim = np.array([r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang)), 0.012])
    qq, e, _ = ik_axis(aim, HI, tilt, [seed, REF]); return qq if e < 8 else None
if tcp[2] < 0.08 and not found:            # straight up first
    for d in np.linspace(d0, HI, 4)[1:]:
        qq, e, _ = ik_axis(np.r_[hit[:2], 0.012], d, min(tilt_of(q), 12), [seed, REF])
        if e < 8 and path_low_point(seed, qq) >= tcp[2] - 0.003: arm.move(qq, args.speed); seed = qq
hits = []
def watch(ticks):
    ok, f = cap.read()
    if not ok: return False
    fnd, _ = blue(f, kin.q_from_ticks(ticks)); hits.append(bool(fnd)); return len(hits) >= 3 and all(hits[-3:])
def still():
    """Look again from a standstill: median position over a few frames, or None."""
    time.sleep(0.25); P = []
    for _ in range(4):
        f = frame(1); qn = arm.q(); fnd, cands = blue(f, qn)
        if fnd: P.append(min(fnd, key=lambda cp: np.hypot(*(cp[0].centre - (320, 200))))[1])
    if len(P) < 3: return None
    shot("1_found", f, cands, fnd[0][0], "found from the search view"); return np.median(P, 0)
p = still() if found else None
if p is None:
    # One search view (axis aimed 20 cm out, wrist 20 cm up) shows the table from 7 to 33 cm from the base over about
    # +-30 degrees: three of them, 50 degrees apart, cover everything the arm can inspect. Nearest view first.
    angs = sorted((0.0, 50.0, -50.0), key=lambda an: abs(an - th0))
    route = [(0.20, an, 11.6) for an in angs]
    # Second pass, looking farther out (15 to 43 cm from the base); each of these views is narrow (about 30 degrees).
    route += [(0.28, an, 22.0) for an in (-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0)]
    for r, an, tl in route:
        if abs(an) > 100: continue
        qq = look(r, an, tl)
        if qq is None: continue
        hits.clear(); done = arm.move(qq, args.search_speed, stop=watch); seed = arm.q()
        if not done or (hits and hits[-1]):
            p = still()
            if p is not None: break
if p is None: sys.exit("blue brick not found")
log["t"]["search"] = time.time() - t0; log["found_at_mm"] = np.round(p * 1000, 1).tolist()
print(f"1. found the blue brick at x {p[0]*1000:.0f} y {p[1]*1000:.0f} mm  ({log['t']['search']:.1f} s)")

# ---- 2. go above it, axis vertical, wrist already turned to where the sweep starts ---------------------------------
STAGE[0] = '2. placing the wrist axis vertically above the brick'
t0 = time.time(); bias = json.load(open(SAG)) if SAG.exists() else {j: 0.0 for j in JOINTS}
def goal_for(p, seed):
    for tilt in (args.tilt, 3, 6, 9, 12):            # vertical if the arm can, else as close to it as it can
        qq, e, t = ik_axis(np.r_[p[:2], 0.012], args.dist, tilt, [seed, REF], roll=roll_from)
        if e < 2.5 and abs(t - tilt) < 1.5:
            if lens_closest(qq) < LENS_MIN - 0.008:      # planned pose; the measured one is checked before the turn
                sys.exit(f"TOO CLOSE TO THE BASE: turning here would bring the camera {lens_closest(qq)*1000:.0f} mm from the base axis (limit {LENS_MIN*1000:.0f}). Brick is {np.hypot(*p[:2])*1000:.0f} mm from the base.")
            return qq, t
    sys.exit("the brick is out of reach for the inspection pose")
qn = arm.q(); roll_from, roll_to = (roll_a, roll_b) if args.wind == 'minus' or (args.wind == 'near' and abs(qn['wrist_roll'] - roll_a) + 0.3 < abs(qn['wrist_roll'] - roll_b)) else (roll_b, roll_a)   # ties go to the +95 end: at -93 the camera cable tends to hang in front of the lens
q_goal, tilt_goal = goal_for(p, qn)
low = path_low_point(qn, q_goal)
if low < 0.028:                                         # would dip: go over a point above the goal first
    q_via, _, _ = ik_axis(np.r_[p[:2], 0.012], args.dist + 0.05, tilt_goal, [qn, REF], roll=roll_from); arm.move(q_via, args.speed)
arm.move({j: q_goal[j] + bias[j] for j in JOINTS}, args.speed, settle=1.0)
log["t"]["place"] = time.time() - t0
swapped = False
for it in range(5):                                     # look, correct what the camera and the joints say is off
    f = frame(2); qn = arm.q(); fnd, cands = blue(f, qn); o, a, tcp = geom(qn)
    if not fnd and not swapped:      # something in the way at this wrist angle (the camera cable): try from the other end of the turn
        shot(f"2_hidden_{it}", f, cands); swapped = True; roll_from, roll_to = roll_to, roll_from
        print("   brick hidden at this wrist angle; turning to the other end"); q_goal, tilt_goal = goal_for(p, qn)
        arm.move({j: q_goal[j] + bias[j] for j in JOINTS}, args.speed, settle=1.0); continue
    if not fnd: shot(f"2_lost_{it}", f, cands); sys.exit("lost the brick after placing")
    T = cam_pose(qn); exp = to_pixel(T, np.r_[p[:2], BRICK_Z]); c, p_new = min(fnd, key=lambda cp: np.hypot(*(cp[0].centre - exp)))
    hit = o + ((o[2] - 0.012) / -a[2]) * a; off = np.linalg.norm(hit[:2] - p_new[:2]) * 1000; dist = (o[2] - 0.012) / -a[2]; tl = tilt_of(qn)
    print(f"   look {it}: axis is {off:.1f} mm from the brick, wrist {dist*1000:.0f} mm above it, tilt {tl:.1f} deg, fingertips {tcp[2]*1000:.0f} mm")
    shot(f"2_placed_{it}", f, cands, c, f"off axis {off:.1f} mm  tilt {tl:.1f} deg")
    p = p_new; log['others_mm'] = [np.round(to_table(T, np.asarray(x.hull).reshape(-1, 2))[:, :2] * 1000).tolist() for x in cands if x is not c]
    if off < 3.0 and abs(dist - args.dist) < 0.006 and abs(tl - tilt_goal) < 2.5: break
    for j in JOINTS[1:4]: bias[j] = float(np.clip(bias[j] + (q_goal[j] - qn[j]), -0.15, 0.15))     # sag: push by what was missing
    q_goal, tilt_goal = goal_for(p, qn)
    arm.move({j: q_goal[j] + bias[j] for j in JOINTS}, 30.0, settle=1.0)
log["t"]["refine"] = time.time() - t0 - log["t"]["place"]; log["looks"] = it + 1; json.dump(bias, open(SAG, "w")); log.update(off_axis_mm=off, tilt_deg=tl, wrist_above_mm=dist * 1000, brick_mm=np.round(p * 1000, 1).tolist())
print(f"2. above the brick ({log['t']['place']:.1f} s to get there + {log['t']['refine']:.1f} s of corrections)")

# ---- 3. the turn ---------------------------------------------------------------------------------------------------
if not args.no_sweep:
    STAGE[0] = '3. turning around the brick'
    qn = arm.q(); near = lens_closest(qn); log['lens_closest_mm'] = near * 1000
    if near < LENS_MIN:
        log['refused'] = 'too close to the base'; json.dump(log, open(out / 'log.json', 'w'), indent=1)
    if near < LENS_MIN: sys.exit(f"TOO CLOSE TO THE BASE: not turning, the camera would come {near*1000:.0f} mm from the base axis (limit {LENS_MIN*1000:.0f}).")
    t0 = time.time(); hold = {j: q_goal[j] + bias[j] for j in JOINTS}
    # One 1080p recording; the 1280x720 and the 640x480 (what the pipeline uses) are made from the same frames, so the
    # three videos and sweep_states.npy line up frame by frame. Written by a thread so the arm loop is not slowed.
    import queue, threading
    Q = queue.Queue(maxsize=150); rows = []
    def writer():
        mk = lambda n, sz: cv2.VideoWriter(str(out / n), cv2.VideoWriter_fourcc(*"mp4v"), 30, sz)
        w1, w2, w3 = mk("sweep_1080.mp4", (1920, 1080)), mk("sweep_720.mp4", (1280, 720)), mk("sweep_wrist.mp4", (640, 480))
        while (full := Q.get()) is not None:
            w1.write(full); w2.write(cv2.resize(full, (1280, 720), interpolation=cv2.INTER_AREA)); w3.write(small(full))
        w1.release(); w2.release(); w3.release()
    wt = threading.Thread(target=writer); wt.start()
    def rec(now):
        ok, f = cap.read()
        if ok:
            Q.put(cap.full); rows.append([time.time()] + [ticks_to_units(j, now[j]) for j in JOINTS] + [(now["gripper"] - 2047) / 14.92])
            publish(f, STAGE[0])        # live view: the raw frame only, so the recording keeps its 30 frames a second
    arm.move({**hold, "wrist_roll": roll_to}, args.sweep_speed, each=rec)
    Q.put(None); wt.join(); np.save(out / "sweep_states.npy", np.array(rows)); log["t"]["sweep"] = time.time() - t0; log["sweep_frames"] = len(rows)
    print(f"3. turned around the brick: {len(rows)} frames ({log['t']['sweep']:.1f} s)")
log["t"]["total"] = time.time() - clock; json.dump(log, open(out / "log.json", "w"), indent=1)
print(f"total {log['t']['total']:.1f} s")
if args.then:
    import builtins, runpy
    builtins._scan_arm, builtins._scan_cap = arm, cap; sys.argv = ["run_method.py", args.then[0], args.then[1], "--from", str(out), "--go", "--park"]
    runpy.run_path(str(Path(__file__).parent / "traj" / "run_method.py"), run_name="__main__"); sys.exit(0)
cap.release()
publish(cv2.imread(str(out / f"2_placed_{it}.jpg")), "done: " + ", ".join(f"{k} {v:.1f}s" for k, v in log["t"].items()), 0)
