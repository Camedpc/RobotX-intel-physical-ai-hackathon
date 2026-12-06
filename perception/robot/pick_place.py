"""Deterministic pick and place: take one brick from the purple plate and put it on the drop point.

    python pick_place.py OUT                 go to the view above the plate, say which brick would be taken, stop there
    python pick_place.py OUT --go            do it once
    python pick_place.py OUT --go --n 3 --step -45 0     three bricks, one after the other, each put 45 mm nearer the robot
    python pick_place.py OUT --go --n 4 --calib-drop     the same with the green cross on the table: says how far from the cross each brick
                                             landed and corrects the drop point; waits for the brick to be taken away before the next one
    python pick_place.py OUT --put           no pick: put what the jaws hold now on the drop point
    python pick_place.py OUT --teach-drop    the green cross is in view from the rest position: go above it, measure it,
                                             store it as the drop point (pick_place.json). The cross is not needed afterwards.

No learning. The steps:
  1. VIEW: two fixed poses above the plate (the plate is taped to the table: PLATE). The brick finder gives the bricks.
  2. For every brick a box (32 x 32 x 19 mm, flat on the plate) is fitted to its outline: centre and turn on the table.
     For each of the 4 ways of closing the jaws on it, the room around the two jaws is measured (other bricks, the rim).
     The brick and the way with the most room are taken.
  3. HOVER (joints corrected for the arm's sag): wrist axis vertical, jaws open and turned along the brick, 5 cm above the plate. The camera looks again and
     the arm corrects until the brick is between the jaws within 4 mm and 9 degrees (closing the jaws squares it up) (this removes the arm's sag and
     most of the kinematic error: both the brick and the jaws are measured with the same camera and the same joints).
  4. Straight down, slowly, until the fingertips touch the plate (they stop going down while the command goes on; the
     height the joints give is not trusted, it is off by 5 to 10 mm from one side of the plate to the other). The jaws are
     kept above the same point with the joint readings (without that the sag drifts them 10 mm sideways on the way).
     Touching after too short a way down = landed on a brick: up, and another brick or another way of closing is tried.
  5. Close. The jaws stopping apart = a brick is held. Up, over to the drop point, down until the brick touches, open.
  6. Back to the rest position.
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from wrist_finder import WristFinder, draw
from park import REST, REF, trunk, way, park

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--go", action="store_true"); ap.add_argument("--n", type=int, default=1)
ap.add_argument("--teach-drop", action="store_true"); ap.add_argument("--speed", type=float, default=45.0)
ap.add_argument("--drop", type=float, nargs=2, metavar=("X", "Y"), help="drop point in mm (robot frame) instead of the stored one")
ap.add_argument("--step", type=float, nargs=2, default=[0.0, 0.0], metavar=("DX", "DY"), help="with --n: each brick is put this many mm further than the one before")
ap.add_argument("--calib-drop", action="store_true", help="the green cross is on the table: before each pick look at it, after each drop measure where the brick landed and correct the stored drop point")
ap.add_argument("--put", action="store_true", help="no pick: put what the jaws hold now on the drop point")
ap.add_argument("--stop-at", choices=("view", "hover", "down", "lift"), help="test: stop after this step (the arm goes back to rest, a held brick is put back)")
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
CFG = Path(__file__).parent / "pick_place.json"; cfg = json.load(open(CFG)) if CFG.exists() else {}

PLATE = np.array([0.135, -0.181]); PLATE_R = 0.095; FLOOR_R = 0.090     # plate centre (robot frame, m), outer radius, flat part
GY = -0.007                      # ... and 7 mm off it the other way (gripper y, away from the camera): measured on the first grasps
GX, TIP = 0.013, 0.092            # gripper frame: the middle between the open jaws is 13 mm off the roll axis; fingertips 92 mm down it
AIM_Z = 0.012                     # the height the poses are counted from (as in inspect_brick.py)
VIEWS = (PLATE + (0.015, 0.0), PLATE + (-0.025, -0.037))      # table points the two views aim at
VIEW_D, HOVER_D, CARRY_D = 0.20, 0.135, 0.17      # wrist to the table point under it, along the axis
G_OPEN, G_CLOSE, G_HELD = 2500, 2090, 2230       # gripper ticks: 50 mm between the jaws; closed; above this after closing = something is held
W, H = 0.0318, 0.0192
JAW_HALF = 0.012; JAW_FIX = (-W / 2 - 0.016, -W / 2); JAW_MOV = (W / 2, W / 2 + 0.022)      # where the jaws come down, in the brick's frame (m)
DROP_Z = 0.006                    # fingertip height (joint readings) at which the brick is let go at the drop point: it touches the table at about 2 mm
ROLL_MAX = np.radians(160)
TILTS = (0.0, 8.0, 16.0, 24.0)    # lean of the wrist axis (deg): vertical if the arm reaches, else the smallest lean that does (far side of the plate)
fd = WristFinder(); log = {"picks": []}
def say(*a): print(*a, flush=True)


# ---- poses ------------------------------------------------------------------------------------------------------------
def Tg(q): return kin.chain.fk(q)
def grasp_pt(q): return (Tg(q) @ np.r_[GX, 0, -TIP, 1])[:3]            # middle between the fingertips
def jaw_dir(q): x = Tg(q)[:2, 0]; return float(np.arctan2(x[1], x[0]))   # direction the jaws close along, on the table
def pose(xy, dist, roll, seed, extra=4, tilt=0.0):
    """Joints with the wrist axis vertical (or leaning `tilt` deg), the middle of the jaws above the table point xy, the wrist `dist` from the table along the axis."""
    aim = np.r_[xy, AIM_Z]; q = None
    for _ in range(4):
        q, e, t = ik_axis(aim, dist, tilt, [seed, REF] if q is None else [q], roll=roll, extra=extra if q is None else 0)
        aim = np.r_[xy - (grasp_pt(q)[:2] - (geom(q)[0] + dist * geom(q)[1])[:2]), AIM_Z]
    return q, max(e, 1000 * float(np.hypot(*(grasp_pt(q)[:2] - xy))), 2 * abs(t - tilt)), t
def roll_for(xy, dist, ang, seed, tilt=0.0):
    """Wrist roll that puts the jaws' closing direction along `ang` (rad, table) above xy. None if out of the roll's travel."""
    q0, _, _ = pose(xy, dist, 0.0, seed, tilt=tilt); q1 = {**q0, "wrist_roll": 0.3}; sgn = np.sign(np.angle(np.exp(1j * (jaw_dir(q1) - jaw_dir(q0)))))
    r = sgn * np.angle(np.exp(1j * (ang - jaw_dir(q0)))); return float(r) if abs(r) <= ROLL_MAX else None
def safe_move(arm, q1, speed, settle=0.0, min_tip=0.045):
    q0 = arm.q(); d, z = way(q0, q1)
    if d < 0.085 or z < min(min_tip, geom(q0)[2][2] - 0.003, geom(q1)[2][2] - 0.001):
        sys.exit(f"STOP: planned move not safe in the model (camera {d*1000:.0f} mm from the trunk, fingertips {z*1000:.0f} mm up). Holding.")
    arm.move(q1, speed, settle=settle, lag=230)


bias = {j: 0.0 for j in JOINTS}      # how far the joints hang under their command (gravity): added to the commands
def with_bias(q): return {j: q[j] + bias[j] for j in JOINTS}
def settle_to(arm, q, speed, looks=4):
    """Go to q and make the joints really be there: what is missing after the move is added to the command."""
    safe_move(arm, with_bias(q), speed, settle=1.0)
    for _ in range(looks):
        time.sleep(0.25); now = arm.q(); miss = {j: q[j] - now[j] for j in JOINTS[1:4]}
        if max(abs(v) for v in miss.values()) < 0.012: break
        for j in miss: bias[j] = float(np.clip(bias[j] + miss[j], -0.2, 0.2))
        arm.move(with_bias(q), 20.0, settle=1.0, lag=230)


# ---- seeing -----------------------------------------------------------------------------------------------------------
def frame(cap, n=3):
    for _ in range(n): ok, f = cap.read()
    return f
def box_px(T, x, y, yaw, z0, dims=(W, W, H)):
    c, s = np.cos(yaw), np.sin(yaw); P = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (0, 1): P.append([x + c * sx * dims[0] / 2 - s * sy * dims[1] / 2, y + s * sx * dims[0] / 2 + c * sy * dims[1] / 2, z0 + sz * dims[2], 1.0])
    pc = (np.linalg.inv(T) @ np.array(P).T).T[:, :3]
    if (pc[:, 2] < 0.02).any(): return None
    return cv2.convexHull(cam.project(pc).astype(np.float32)).reshape(-1, 2)
def fit_box(T, hull, z_guess, free_z=True):
    """Flat brick (x, y, turn 0-90 deg, height of its underside) whose outline matches the hull best. Returns (x, y, yaw, z0, iou)."""
    from scipy.optimize import minimize
    hull = np.asarray(hull, np.float32); x0, y0 = np.floor(hull.min(0)) - 25; w, h = (np.ceil(hull.max(0)) - (x0, y0) + 25).astype(int)
    A = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(A, np.round(hull - (x0, y0)).astype(np.int32), 1); nA = cv2.countNonZero(A); cen = hull.mean(0) if len(hull) < 3 else np.array([cv2.moments(A, True)[k] for k in ("m10", "m01")]) / nA + (x0, y0)
    def iou(v):
        m = box_px(T, *v)
        if m is None: return 0.0
        B = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(B, np.round((m - (x0, y0)) * 8).astype(np.int32), 1, shift=3); both = cv2.countNonZero(A & B)
        return both / max(nA + cv2.countNonZero(B) - both, 1)
    best = None
    for z0 in z_guess + (np.array([-0.012, -0.006, 0.0, 0.006, 0.012]) if free_z else np.zeros(1)):
        p = to_table(T, cen, z0 + H / 2)[0]
        for yaw in np.radians(np.arange(0, 90, 7.5)):
            s = iou((p[0], p[1], yaw, z0))
            if best is None or s > best[0]: best = (s, np.array([p[0], p[1], yaw, z0]))
    sc = np.array([0.001, 0.001, 0.02, 0.002 if free_z else 0.0]); r = minimize(lambda u: 1 - iou(best[1] + u * sc), np.zeros(4), method="Nelder-Mead", options=dict(xatol=0.05, fatol=1e-4, maxiter=400))
    v = best[1] + r.x * sc; return v[0], v[1], float(v[2] % (np.pi / 2)), v[3], 1 - r.fun
def dense(P, step=0.003):
    out = []
    for a, b in zip(P, np.roll(P, -1, 0)): n = max(int(np.linalg.norm(b - a) / step), 1); out += [a + (b - a) * k / n for k in range(n)]
    return np.array(out)
def room(c, ang, others):
    """Smallest distance (m) from the two places where the jaws come down, closing along `ang` on the brick at c, to
    the other bricks; negative when a jaw would come down outside the flat part of the plate."""
    u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-u[1], u[0]]); best = 0.05
    for lo, hi in (JAW_FIX, JAW_MOV):
        corners = [c + a * u + b * v for a in (lo, hi) for b in (-JAW_HALF, JAW_HALF)]
        best = min(best, FLOOR_R - max(np.hypot(*(p - PLATE)) for p in corners))
        if len(others):
            a = (others - c) @ u; b = (others - c) @ v; d = np.hypot(np.maximum(np.maximum(lo - a, a - hi), 0), np.maximum(np.abs(b) - JAW_HALF, 0)); best = min(best, float(d.min()))
    return best
def see_plate(f, q):
    """Bricks in the plate: [dict(c=candidate, xy, yaw, z0, iou, hull_xy)], and all the finder's candidates."""
    T = cam_pose(q); d = cam_depth(T); cands = fd.find(f.copy(), d); z = 0.008; B = []
    for c in cands:
        if c.kind != "cube" or not 0.4 <= c.rel_size <= 2.4: continue
        p = to_table(T, c.centre, z + H / 2)[0][:2]
        if np.hypot(*(p - PLATE)) > PLATE_R: continue
        x, y, yaw, z0, s = fit_box(T, c.hull, z); B.append(dict(c=c, xy=np.array([x, y]), yaw=yaw, z0=z0, iou=s, cut=c.cut, hull_xy=dense(to_table(T, c.hull, z + H)[:, :2])))
    return B, cands
DONE = [0]       # bricks put down so far
TRIED = []      # (xy, closing direction) of the tries that failed
def choose(B):
    """(brick, closing direction, room): the whole, well fitted brick and the way of taking it with the most room."""
    best = None
    for i, b in enumerate(B):
        if b["cut"] or b["iou"] < 0.80: continue
        b["tilt"] = None
        for tl in TILTS:          # reachable, 20 mm to spare
            _, e, t = ik_axis(np.r_[b["xy"] * (1 + 0.02 / np.hypot(*b["xy"])), AIM_Z], HOVER_D, tl, [REF], extra=2)
            if e < 1.5 and abs(t - tl) < 1.5: b["tilt"] = tl; break
        if b["tilt"] is None: b["room"] = -0.5; continue
        obs = [o["hull_xy"] for k, o in enumerate(B) if k != i and not (o["iou"] < 0.8 and 115 <= o["c"].hue <= 155) and not (o["cut"] and np.hypot(*(o["xy"] - b["xy"])) < 0.03)]; others = np.vstack(obs) if obs else np.zeros((0, 2))
        for k in range(4):
            ang = b["yaw"] + k * np.pi / 2; r = room(b["xy"], ang, others)
            if b["tilt"] > 4 and abs(np.sin(ang - np.arctan2(b["xy"][1], b["xy"][0]))) < 0.69: continue      # leaning: the jaws close across the lean, so both fingertips stay at the same height
            if any(np.hypot(*(b["xy"] - t)) < 0.012 and abs(np.angle(np.exp(1j * (ang - a)))) < 0.5 for t, a in TRIED): r -= 0.05
            b["room"] = max(b.get("room", -1), r)
            if best is None or r > best[2] + 1e-6: best = (b, ang, r)
    return best
def picture(f, q, B, cands, pick=None, text=""):
    img = draw(f, cands); T = cam_pose(q)
    for b in B:
        m = box_px(T, b["xy"][0], b["xy"][1], b["yaw"], b["z0"])
        if m is not None: cv2.polylines(img, [m.astype(np.int32)], True, (0, 255, 255), 1); cv2.putText(img, f"{b['iou']:.2f}", tuple(m.mean(0).astype(int)), 0, 0.45, (0, 255, 255), 1)
    if pick:
        b, ang, r = pick; u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-u[1], u[0]])
        for (lo, hi), col in ((JAW_FIX, (0, 0, 255)), (JAW_MOV, (255, 0, 0))):
            P = [np.r_[b["xy"] + a * u + s * v, b["z0"] + H] for a, s in ((lo, -JAW_HALF), (lo, JAW_HALF), (hi, JAW_HALF), (hi, -JAW_HALF))]
            px = [to_pixel(T, p) for p in P]
            if all(p is not None for p in px): cv2.polylines(img, [np.array(px).astype(np.int32)], True, col, 2)
    if text: cv2.putText(img, text, (8, 20), 0, 0.55, (0, 255, 255), 2)
    return img


TRACE = []      # the last descent: commanded and read fingertip height (mm), then command minus reading of three joints (ticks)
# ---- touching ---------------------------------------------------------------------------------------------------------
def go_down(arm, xy, roll, d_from, floor=None, limit_z=-0.016, step=0.0015, dt=0.11, each=None, above=0.007, tilt=0.0, warm=14, moved=0.008, max_travel=None, adj=None):
    """Straight down from wrist height d_from. Stops when the fingertips (from the joint readings) are `above` over `floor`
    if it is known, or when they stop going down while the command goes on (touch), or at limit_z. Returns (why, fingertip z read, wrist height reached)."""
    q = arm.q(); base = []; lags = []; d = d_from; TRACE.clear(); ref = grasp_pt(q)[:2]; adj = np.zeros(2) if adj is None else adj      # adj: pass the same array again to go on from a first descent
    #     # ref: where the jaws are now; kept there on the way down (the sag changes)
    while True:
        d -= step; qc, e, _ = pose(xy + adj, d, roll, q, extra=0, tilt=tilt)
        if e > 3.0: arm.write(arm.read()); return "reach", grasp_pt(arm.q())[2], d
        arm.write({j: kin.rad_to_ticks(j, qc[j] + bias[j]) for j in JOINTS}); time.sleep(dt); q = qc; qr = arm.q(); zr, zc = (grasp_pt(qr)[2] + grasp_pt(arm.q())[2]) / 2, grasp_pt(qc)[2]      # two readings: less noise
        if len(base) < 3 or base[-3] - zr > 0.0012:      # only while the fingertips really go down: pushed against the plate, this correction would slide them along it
            adj[:] = np.clip(adj + 0.3 * np.clip(ref - grasp_pt(qr)[:2], -0.003, 0.003), -0.014, 0.014)
        if STOPF.exists(): arm.write(arm.read()); sys.exit("EMERGENCY STOP pressed. Holding.")
        now = arm.read(); lag = [kin.rad_to_ticks(j, qc[j] + bias[j]) - now[j] for j in JOINTS[1:4]]; lags.append(lag); TRACE.append([round(zc * 1000, 1), round(zr * 1000, 1)] + (adj * 1000).round(1).tolist() + lag)
        if floor is not None and zr <= floor + above: return "height", zr, d
        base.append(zr)      # touch = the fingertips pause: under 0.8 mm in 2 steps or 1.5 mm in 3 (free: 1.1 and 2.5 or more). Measured: they pause 2-3
        # steps at the plate, then something gives way (the plate, the robot's base) and they sink on with little force: a longer wait misses it.
        # ... or the wrist is pushed away from where it follows its command in free motion: on the way down their
        # lag stays within 2-3 ticks of its usual value, a touch moves the wrist's by 8 or more. (The shoulder's and the elbow's lags are no use: they drift with the sag.)
        armed = len(base) >= warm and base[0] - base[-min(6, warm)] > moved
        push = armed and len(lags) >= 10 and all(abs(l[2] - np.median(np.array(lags[6:-2]), 0)[2]) >= 7 for l in lags[-2:])
        # ... or (soft touch, near side of the plate: no pause) the shoulder falls behind by 9 ticks in 4 steps while the fingertips go down under 3.2 mm (free: 8 and 4.8)
        soft = armed and len(base) >= 5 and lags[-1][0] - lags[-5][0] >= 9 and base[-5] - zr < 0.0032
        if push or soft or (armed and len(base) >= 4 and (base[-3] - zr < 0.0008 or base[-4] - zr < 0.0015)):
            back, _, _ = pose(xy + adj, d + 3 * step, roll, q, extra=0, tilt=tilt); arm.write({j: kin.rad_to_ticks(j, back[j] + bias[j]) for j in JOINTS}); time.sleep(0.35); return "touch", zr, d + 3 * step
        if zr <= limit_z or (max_travel is not None and d_from - d >= max_travel): arm.write(arm.read()); return "limit", zr, d


# ---- the drop point, taught from the green cross ----------------------------------------------------------------------
def find_cross(f, q, near=None):
    """The small green cross on the table: centre on the table (m), or None."""
    from wrist_finder import neutral_table
    hsv = cv2.cvtColor(neutral_table(f.copy()), cv2.COLOR_BGR2HSV); m = cv2.inRange(hsv, (55, 45, 60), (100, 255, 255)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m[fd.gripper_zone(f.shape)] = 0; n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8); T = cam_pose(q); d = cam_depth(T) or 0.2; one = (553 * 0.015 / d) ** 2; best = None
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]; x, y, w, h = st[i, :4]
        if not 0.02 * one <= a <= 1.5 * one or x <= 2 or y <= 2 or x + w >= 638 or y + h >= 478: continue
        p = to_table(T, np.array([x + w / 2, y + h / 2]), 0.0)[0][:2]; s = a if near is None else -np.hypot(*(p - near))
        if best is None or s > best[0]: best = (s, p, (x, y, w, h))
    return (best[1], best[2]) if best else (None, None)
def teach_drop(arm, cap):
    safe_move(arm, REST, args.speed, settle=0.5); p = None
    for it, (dist, tilt) in enumerate(((0.20, 11.6), (0.16, 0.0), (0.16, 0.0))):
        f = frame(cap, 6); q = arm.q(); p, box = find_cross(f, q, p)
        if p is None: cv2.imwrite(str(out / f"cross_lost_{it}.jpg"), f); sys.exit("the green cross is not in view")
        x, y, w, h = box; cv2.rectangle(f, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 0, 255), 2); cv2.imwrite(str(out / f"cross_{it}.jpg"), f); say(f"cross seen at x {p[0]*1000:.0f} y {p[1]*1000:.0f} mm")
        if it == 2: break
        qq, e, _ = pose(p, 0.16, 0.0, q)
        if e > 3: sys.exit("cannot go above the cross")
        safe_move(arm, qq, args.speed, settle=1.0)
    cfg["drop"] = [float(p[0]), float(p[1])]; json.dump(cfg, open(CFG, "w"), indent=1); say(f"drop point stored: x {p[0]*1000:.0f} y {p[1]*1000:.0f} mm"); park(arm, args.speed, say)


# ---- one pick and place -----------------------------------------------------------------------------------------------
def one(arm, cap, k):
    L = {"t0": time.time()}; log["picks"].append(L); name = lambda s: str(out / f"{k}_{s}.jpg")
    # 1. view
    if args.go and pose(drop_xy(), CARRY_D, 0.0, REST)[1] > 3: say(f"drop point {np.round(drop_xy() * 1000)} mm is out of reach: nothing taken"); return False
    arm.gripper(G_OPEN); q = arm.q()
    if geom(q)[2][2] < 0.07: park(arm, args.speed, lambda *a: None)
    B = []; shots = []
    for aim in VIEWS:        # the fingers hide a part of the plate in each view: a brick is taken from the view that shows it whole
        qv, e, _ = ik_axis(np.r_[aim, AIM_Z], VIEW_D, 11.6, [REST, REF]); safe_move(arm, qv, args.speed, settle=0.6)
        f = frame(cap, 6); q = arm.q(); Bv, cands = see_plate(f, q); shots.append((f, q, Bv, cands))
        for b in Bv:
            old = [o for o in B if np.hypot(*(o["xy"] - b["xy"])) < 0.025]
            if not old: B.append(b)
            elif (old[0]["cut"], -old[0]["iou"]) > (b["cut"], -b["iou"]): B[[o is old[0] for o in B].index(True)] = b
    pick = choose(B)
    for v, (f, q, Bv, cands) in enumerate(shots): img = picture(f, q, Bv, cands, pick, f"{len(B)} brick(s) in the plate"); cv2.imwrite(name(f"1_view{v}"), img); publish(img, "pick: looking at the plate", 0)
    say(f"1. {len(B)} brick(s) in the plate: " + ", ".join(f"hue {b['c'].hue:.0f} at ({b['xy'][0]*1000:.0f}, {b['xy'][1]*1000:.0f}) fit {b['iou']:.2f} room {b.get('room', -1)*1000:.0f}" for b in B))
    if pick is None: say("   no brick to take"); return False
    b, ang, r = pick; hue = b["c"].hue; xy = b["xy"].copy(); L.update(hue=float(hue), seen_mm=(xy * 1000).round(1).tolist(), room_mm=r * 1000)
    say(f"   taking the brick of hue {hue:.0f} at ({xy[0]*1000:.0f}, {xy[1]*1000:.0f}) mm, jaws closing along {np.degrees(ang) % 360:.0f} deg, room {r*1000:.0f} mm")
    if r < 0.002: say("   WARNING: no way of taking a brick leaves 2 mm of room for the jaws; trying the best one")
    if not args.go or args.stop_at == "view": return False
    TRIED.append((xy.copy(), ang))
    # 2. hover and correct
    tilt = b["tilt"]; roll = roll_for(xy, HOVER_D, ang, q, tilt)
    if roll is None:                      # that side is out of the roll's travel: the opposite way of closing
        ang += np.pi; roll = roll_for(xy, HOVER_D, ang, q, tilt)
    cmd = xy.copy(); qh, e, _ = pose(cmd, HOVER_D, roll, q, tilt=tilt)
    if tilt: say(f"   far brick: the wrist leans {tilt:.0f} deg")
    if e > 3: say(f"   out of reach ({e:.0f} mm)"); return False
    safe_move(arm, {**qv, "wrist_roll": roll}, args.speed); settle_to(arm, qh, args.speed); fd.release(); ok = False; zs = []; zref = b["z0"]
    for it in range(6):
        f = frame(cap, 4); q = arm.q(); T = cam_pose(q); cands = fd.find(f.copy(), cam_depth(T)); gp = grasp_pt(q)
        same = [c for c in cands if c.kind == "cube" and abs((c.hue - hue + 90) % 180 - 90) <= 12]
        if not same: cv2.imwrite(name(f"2_lost_{it}"), draw(f, cands)); say("   brick lost from the hover"); break
        c = min(same, key=lambda c: np.hypot(*(to_table(T, c.centre, b["z0"] + H / 2)[0][:2] - gp[:2])))
        x, y, yaw, z0, s = fit_box(T, c.hull, zref); zs.append(z0); ztop = float(np.median(zs)) + H
        # Compared in the picture, not on the table: the fitted box sits on the brick in the picture whatever its fitted height, and the
        # camera is fixed to the jaws, so where the middle of the jaws shows (at the height of the brick's top) does not depend on the arm.
        px_m = to_pixel(T, np.r_[x, y, z0 + H]); px_d = to_pixel(T, np.r_[(Tg(q) @ np.r_[GX, GY, -TIP, 1])[:2], min(ztop, gp[2] - 0.01)])      # straight under the jaws, as they go down
        off = to_table(T, px_m, ztop)[0][:2] - to_table(T, px_d, ztop)[0][:2]; dyaw = float((yaw - jaw_dir(q) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        bb = dict(c=c, xy=np.array([x, y]), yaw=yaw, z0=z0, iou=s); img = picture(f, q, [bb], cands, (bb, jaw_dir(q), 0), f"off {np.hypot(*off)*1000:.1f} mm, turn {np.degrees(dyaw):.1f} deg"); cv2.imwrite(name(f"2_hover_{it}"), img); publish(img, "pick: above the brick", 0)
        say(f"   look {it}: brick {np.hypot(*off)*1000:.1f} mm from the middle of the jaws, {np.degrees(dyaw):.1f} deg turned, fit {s:.2f}, top {((z0 + H) - gp[2])*-1000:.0f} mm under the fingertips, tilt {tilt_of(q):.1f} deg, wrist {geom(q)[0][2]*1000:.0f} mm up, brick at pixel {np.round(px_m)}, wanted at {np.round(px_d)}")
        L.update(off_mm=float(np.hypot(*off) * 1000), turn_deg=float(np.degrees(dyaw)), fit=float(s), brick_top=float(z0 + H))
        if np.hypot(*off) < 0.004 and abs(dyaw) < np.radians(9) and s > 0.70: ok = True; break
        sgn = np.sign(np.angle(np.exp(1j * (jaw_dir({**q, "wrist_roll": q["wrist_roll"] + 0.2}) - jaw_dir(q)))))
        cmd = cmd + 0.85 * np.clip(off, -0.03, 0.03); roll = float(np.clip(roll + (0.6 * sgn * dyaw if abs(dyaw) > np.radians(6) else 0.0), -ROLL_MAX, ROLL_MAX)); qh, e, _ = pose(cmd, HOVER_D, roll, q, extra=0, tilt=tilt)
        if e > 3: say("   out of reach"); break
        settle_to(arm, qh, 30.0); time.sleep(0.3)
    if not ok or args.stop_at == "hover": back(arm); return False
    # 3. down until the plate, 4. close; jaws closed on nothing = stopped too high (a false touch): open, further down, again
    z_hover = grasp_pt(arm.q())[2]; d = HOVER_D; held = False; adj = np.zeros(2)
    for t in range(3):
        why, z, d = go_down(arm, cmd, roll, d, tilt=tilt, warm=14 if t == 0 else 5, moved=0.008 if t == 0 else 0.003, max_travel=None if t == 0 else 0.02, adj=adj)
        f = frame(cap, 3); cv2.imwrite(name(f"3_down{t}"), f); publish(f, "pick: down on the brick", 0)
        say(f"3. down: stopped by {why}, {(z_hover - z)*1000:.0f} mm under the hover"); L.update(down=why, travel_mm=float((z_hover - z) * 1000)); L.setdefault("traces", []).append(list(TRACE))
        if why != "touch" or args.stop_at == "down": break
        arm.gripper(G_CLOSE); time.sleep(0.9); g = arm.read()["gripper"]; L["grip"] = int(g); cv2.imwrite(name(f"4_closed{t}"), frame(cap, 3))
        if g >= G_HELD: held = True; break
        say(f"4. the jaws closed on nothing (gripper at {g}): open, lower"); arm.gripper(G_OPEN); time.sleep(0.5)
    if not held: arm.gripper(G_OPEN); back(arm); return False
    arm.gripper(g - 90); say(f"4. brick held (jaws stopped at {g})")
    for dl in (CARRY_D, 0.15, HOVER_D):
        ql, e, _ = pose(cmd, dl, roll, arm.q(), tilt=tilt)
        if e < 3: break
    arm.move(with_bias(ql), 35.0, lag=230); g = arm.read()["gripper"]; f = frame(cap, 3); cv2.imwrite(name("4_lifted"), f); publish(f, "pick: lifted", 0)
    if g < G_HELD - 40: say("   the brick fell while lifting"); arm.gripper(G_OPEN); back(arm); return False
    if args.stop_at == "lift":
        go_down(arm, cmd, roll, dl, tilt=tilt); arm.gripper(G_OPEN); time.sleep(0.5); back(arm); return False
    if not place(arm, cap, L, name): return False
    L["seconds"] = time.time() - L.pop("t0"); L["ok"] = True; DONE[0] += 1; return True
def drop_xy(): return (np.array(args.drop) / 1000 if args.drop else np.array(cfg["drop"])) + DONE[0] * np.array(args.step) / 1000
def place(arm, cap, L, name):
    """5. Carry what the jaws hold above the drop point, go down until it touches the table or is 4 mm above it, open."""
    drop = drop_xy(); qd, e, _ = pose(drop, CARRY_D, 0.0, REST)      # seeded from the rest position: from a far pose the solver can stop short
    if e > 3: say("   drop point out of reach; holding the brick"); return False
    safe_move(arm, qd, args.speed, settle=0.3)
    d0 = TIP + 0.055 - AIM_Z; qlow, _, _ = pose(drop, d0, 0.0, qd); settle_to(arm, qlow, 35.0)
    why, z, _ = go_down(arm, drop, 0.0, d0, floor=DROP_Z, above=0.0)
    arm.gripper(G_OPEN); time.sleep(0.6); say(f"5. put down at ({drop[0]*1000:.0f}, {drop[1]*1000:.0f}) mm (stopped by {why})"); L.update(drop=why, drop_mm=(drop * 1000).round(1).tolist(), drop_trace=list(TRACE))
    settle_to(arm, qd, 35.0); f = frame(cap, 5); q = arm.q(); T = cam_pose(q)
    if CROSS[0] is not None:        # where the brick landed against where the cross was seen from this same pose (both read at table height)
        cubes = [c for c in fd.find(f.copy(), cam_depth(T)) if c.kind == "cube" and not c.cut and np.hypot(*(to_table(T, c.centre, H / 2)[0][:2] - CROSS[0])) < 0.05]
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV); skin = int(cv2.countNonZero(cv2.inRange(hsv, (0, 45, 80), (22, 200, 255))[:, :] & ~fd.gripper_zone(f.shape).astype(np.uint8) * 255))
        if skin > 2500 and not any(c.hue < 30 or c.hue > 165 for c in cubes): say("   a hand is in view: where the brick landed is not measured"); cubes = []; L["hand"] = True
        if cubes:
            c = min(cubes, key=lambda c: np.hypot(*(to_table(T, c.centre, H / 2)[0][:2] - CROSS[0]))); x, y, yaw, z0, sc = fit_box(T, c.hull, 0.0, free_z=False); err = np.array([x, y]) - CROSS[0]
            m = box_px(T, x, y, yaw, z0); cv2.polylines(f, [m.astype(np.int32)], True, (0, 255, 255), 1); px = to_pixel(T, np.r_[CROSS[0], 0.0]); cv2.drawMarker(f, tuple(int(v) for v in px), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            L["place_err_mm"] = (err * 1000).round(1).tolist(); say(f"   the brick's centre is {np.hypot(*err)*1000:.1f} mm from the cross ({err[0]*1000:+.1f}, {err[1]*1000:+.1f})")
            if args.calib_drop and not args.drop and np.hypot(*err) < 0.04:
                cfg["drop"] = (np.array(cfg["drop"]) - 0.8 * err).tolist(); json.dump(cfg, open(CFG, "w"), indent=1); say(f"   drop point corrected to ({cfg['drop'][0]*1000:.1f}, {cfg['drop'][1]*1000:.1f}) mm")
        elif not L.get("hand"): say("   the brick is not seen near the cross after the drop")
        arm.gripper(G_CLOSE + 150); time.sleep(0.5); arm.gripper(G_OPEN); time.sleep(0.4)      # the sign that the brick can be taken away
    cv2.imwrite(name("5_dropped"), f); publish(f, "pick: brick put down", 0); return True
CROSS = [None]      # --calib-drop: the cross on the table (m), seen from above the drop point before the pick
def see_cross(arm, cap, name, wait=120.0):
    """Go above the drop point and find the cross; waits for it to be in view (the last brick taken away)."""
    qd, e, _ = pose(drop_xy(), CARRY_D, 0.0, REST); safe_move(arm, qd, args.speed) if geom(arm.q())[2][2] > 0.07 else park(arm, args.speed, lambda *a: None); settle_to(arm, qd, args.speed); t0 = time.time(); told = False
    while True:
        f = frame(cap, 5); q = arm.q(); T = cam_pose(q); p, box = find_cross(f, q, drop_xy())
        clear = not any(c.kind == "cube" and np.hypot(*(to_table(T, c.centre, H / 2)[0][:2] - drop_xy())) < 0.06 for c in fd.find(f.copy(), cam_depth(T)))
        if p is not None and clear and np.hypot(*(p - drop_xy())) < 0.04:
            x, y, w, h = box; cv2.rectangle(f, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 0, 255), 2); cv2.imwrite(name("0_cross"), f); CROSS[0] = p; say(f"0. cross seen at ({p[0]*1000:.1f}, {p[1]*1000:.1f}) mm"); return True
        if not told: say("   waiting for the cross to be in view (take the brick away)..."); told = True
        publish(f, "waiting for the cross to be free", 0)
        if time.time() - t0 > wait: cv2.imwrite(name("0_no_cross"), f); say("   cross not seen"); return False
        time.sleep(1.0)
def back(arm):
    """Straight up from wherever the jaws are, jaws as they are."""
    q = arm.q(); o, a, _ = geom(q); hit = o + ((o[2] - AIM_Z) / -a[2]) * a; 
    for dl in (CARRY_D, 0.15, HOVER_D):
        qq, e, _ = ik_axis(np.r_[hit[:2], AIM_Z], dl, min(tilt_of(q), 25.0), [q], roll=q["wrist_roll"], extra=0)
        if e < 4: arm.move(qq, 30.0, lag=230); return


arm = Arm(); cap = open_camera()
try:
    if args.teach_drop: teach_drop(arm, cap); sys.exit(0)
    if args.put:
        L = {}; log["picks"].append(L); place(arm, cap, L, lambda s: str(out / f"put_{s}.jpg")); park(arm, args.speed, say); sys.exit(0)
    if args.go and "drop" not in cfg and not args.drop: sys.exit("no drop point yet: run with --teach-drop while the green cross is on the table")
    done = 0
    for k in range(args.n):
        if args.calib_drop and not see_cross(arm, cap, lambda s: str(out / f"{k}_{s}.jpg")): break
        for t in range(3):          # up to three tries for each brick asked
            good = one(arm, cap, f"{k}{'abc'[t]}")
            if good or not args.go or args.stop_at: break
        done += good
        if not good: break
    if args.go: park(arm, args.speed, say); say(f"{done} brick(s) moved out of {args.n} asked")
finally:
    for p in log["picks"]: p.pop("t0", None)
    json.dump(log, open(out / "log.json", "w"), indent=1); cap.release()
