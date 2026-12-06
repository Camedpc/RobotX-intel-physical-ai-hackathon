"""Deterministic pick and place: take one brick from the purple plate and put it on the drop point.

    python pick_place.py OUT                 go to the view above the plate, say which brick would be taken, stop there
    python pick_place.py OUT --go            do it once
    python pick_place.py OUT --go --n 3      three bricks, one after the other
    python pick_place.py OUT --teach-drop    the green cross is in view from the rest position: go above it, measure it,
                                             store it as the drop point (pick_place.json). The cross is not needed afterwards.

No learning. The steps:
  1. VIEW: a fixed pose above the plate (the plate is taped to the table: PLATE). The brick finder gives the bricks.
  2. For every brick a box (32 x 32 x 19 mm, flat on the plate) is fitted to its outline: centre and turn on the table.
     For each of the 4 ways of closing the jaws on it, the room around the two jaws is measured (other bricks, the rim).
     The brick and the way with the most room are taken.
  3. HOVER (joints corrected for the arm's sag): wrist axis vertical, jaws open and turned along the brick, 5 cm above the plate. The camera looks again and
     the arm corrects until the brick is between the jaws within 3 mm and 9 degrees (closing the jaws squares it up) (this removes the arm's sag and
     most of the kinematic error: both the brick and the jaws are measured with the same camera and the same joints).
  4. Straight down, slowly, until the fingertips touch the plate (the joints stop following the command), or until the
     height learned at the previous touch. Touching much higher than the plate = landed on a brick: up, and start again.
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
ap.add_argument("--stop-at", choices=("view", "hover", "down", "lift"), help="test: stop after this step (the arm goes back to rest, a held brick is put back)")
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
CFG = Path(__file__).parent / "pick_place.json"; cfg = json.load(open(CFG)) if CFG.exists() else {}

PLATE = np.array([0.135, -0.181]); PLATE_R = 0.095; FLOOR_R = 0.090     # plate centre (robot frame, m), outer radius, flat part
GX, TIP = 0.013, 0.092            # gripper frame: the middle between the open jaws is 13 mm off the roll axis; fingertips 92 mm down it
AIM_Z = 0.012                     # the height the poses are counted from (as in inspect_brick.py)
VIEW_D, HOVER_D, CARRY_D = 0.20, 0.135, 0.20      # wrist to the table point under it, along the axis
G_OPEN, G_CLOSE, G_HELD = 2500, 2090, 2230       # gripper ticks: 50 mm between the jaws; closed; above this after closing = something is held
W, H = 0.0318, 0.0192
JAW_HALF = 0.012; JAW_FIX = (-W / 2 - 0.016, -W / 2); JAW_MOV = (W / 2, W / 2 + 0.022)      # where the jaws come down, in the brick's frame (m)
ROLL_MAX = np.radians(160)
fd = WristFinder(); log = {"picks": []}
def say(*a): print(*a, flush=True)


# ---- poses ------------------------------------------------------------------------------------------------------------
def Tg(q): return kin.chain.fk(q)
def grasp_pt(q): return (Tg(q) @ np.r_[GX, 0, -TIP, 1])[:3]            # middle between the fingertips
def jaw_dir(q): x = Tg(q)[:2, 0]; return float(np.arctan2(x[1], x[0]))   # direction the jaws close along, on the table
def pose(xy, dist, roll, seed, extra=4):
    """Joints with the wrist axis vertical, the middle of the jaws above the table point xy, the wrist `dist` up."""
    aim = np.r_[xy, AIM_Z]; q = None
    for _ in range(4):
        q, e, t = ik_axis(aim, dist, 0.0, [seed, REF] if q is None else [q], roll=roll, extra=extra if q is None else 0)
        aim = np.r_[xy - (grasp_pt(q)[:2] - (geom(q)[0] + dist * geom(q)[1])[:2]), AIM_Z]
    return q, max(e, 1000 * float(np.hypot(*(grasp_pt(q)[:2] - xy)))), t
def roll_for(xy, dist, ang, seed):
    """Wrist roll that puts the jaws' closing direction along `ang` (rad, table) above xy. None if out of the roll's travel."""
    q0, _, _ = pose(xy, dist, 0.0, seed); q1 = {**q0, "wrist_roll": 0.3}; sgn = np.sign(np.angle(np.exp(1j * (jaw_dir(q1) - jaw_dir(q0)))))
    r = sgn * np.angle(np.exp(1j * (ang - jaw_dir(q0)))); return float(r) if abs(r) <= ROLL_MAX else None
def safe_move(arm, q1, speed, settle=0.0, min_tip=0.045):
    q0 = arm.q(); d, z = way(q0, q1)
    if d < 0.085 or z < min(min_tip, geom(q0)[2][2] - 0.003, geom(q1)[2][2] - 0.001):
        sys.exit(f"STOP: planned move not safe in the model (camera {d*1000:.0f} mm from the trunk, fingertips {z*1000:.0f} mm up). Holding.")
    arm.move(q1, speed, settle=settle, lag=230)


bias = {j: 0.0 for j in JOINTS}      # how far the joints hang under their command (gravity): added to the commands
def with_bias(q): return {j: q[j] + bias[j] for j in JOINTS}
def settle_to(arm, q, speed, looks=2):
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
    T = cam_pose(q); d = cam_depth(T); cands = fd.find(f.copy(), d); z = cfg.get("plate_floor", 0.004); B = []
    for c in cands:
        if c.kind != "cube" or not 0.4 <= c.rel_size <= 2.4: continue
        p = to_table(T, c.centre, z + H / 2)[0][:2]
        if np.hypot(*(p - PLATE)) > PLATE_R: continue
        x, y, yaw, z0, s = fit_box(T, c.hull, z); B.append(dict(c=c, xy=np.array([x, y]), yaw=yaw, z0=z0, iou=s, cut=c.cut, hull_xy=dense(to_table(T, c.hull, z + H)[:, :2])))
    return B, cands
TRIED = []      # (xy, closing direction) of the tries that failed
def choose(B):
    """(brick, closing direction, room): the whole, well fitted brick and the way of taking it with the most room."""
    best = None
    for i, b in enumerate(B):
        if b["cut"] or b["iou"] < 0.80: continue
        obs = [o["hull_xy"] for k, o in enumerate(B) if k != i and not (o["iou"] < 0.8 and 115 <= o["c"].hue <= 155)]; others = np.vstack(obs) if obs else np.zeros((0, 2))
        for k in range(4):
            ang = b["yaw"] + k * np.pi / 2; r = room(b["xy"], ang, others)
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


# ---- touching ---------------------------------------------------------------------------------------------------------
def go_down(arm, xy, roll, d_from, floor=None, limit_z=-0.012, step=0.0015, dt=0.11, each=None, above=0.007):
    """Straight down from wrist height d_from. Stops when the fingertips (from the joint readings) are `above` over `floor`
    if it is known, or when they stop following the command (touch), or at limit_z. Returns (why, fingertip z read)."""
    q = arm.q(); base = []; over = 0; d = d_from
    while True:
        d -= step; qc, e, _ = pose(xy, d, roll, q, extra=0)
        if e > 3.0: arm.write(arm.read()); return "reach", grasp_pt(arm.q())[2]
        arm.write({j: kin.rad_to_ticks(j, qc[j] + bias[j]) for j in JOINTS}); time.sleep(dt); q = qc; qr = arm.q(); zr, zc = grasp_pt(qr)[2], grasp_pt(qc)[2]
        if STOPF.exists(): arm.write(arm.read()); sys.exit("EMERGENCY STOP pressed. Holding.")
        if each: each()
        if floor is not None and zr <= floor + above: return "height", zr
        if len(base) < 6: base.append(zr - zc); continue
        over = over + 1 if (zr - zc) - np.median(base) > 0.0025 else 0
        if over >= 2:
            back, _, _ = pose(xy, d + 0.004, roll, q, extra=0); arm.write({j: kin.rad_to_ticks(j, back[j] + bias[j]) for j in JOINTS}); time.sleep(0.25); return "touch", zr
        if zc <= limit_z: arm.write(arm.read()); return "limit", zr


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
    arm.gripper(G_OPEN); q = arm.q()
    if geom(q)[2][2] < 0.07: park(arm, args.speed, lambda *a: None)
    qv, e, _ = ik_axis(np.r_[PLATE + (0.015, 0.0), AIM_Z], VIEW_D, 11.6, [REST, REF]); safe_move(arm, qv, args.speed, settle=0.6)
    f = frame(cap, 6); q = arm.q(); B, cands = see_plate(f, q); pick = choose(B); img = picture(f, q, B, cands, pick, f"{len(B)} brick(s) in the plate"); cv2.imwrite(name("1_view"), img); publish(img, "pick: looking at the plate", 0)
    say(f"1. {len(B)} brick(s) in the plate: " + ", ".join(f"hue {b['c'].hue:.0f} at ({b['xy'][0]*1000:.0f}, {b['xy'][1]*1000:.0f}) fit {b['iou']:.2f} room {b.get('room', -1)*1000:.0f}" for b in B))
    if pick is None: say("   no brick to take"); return False
    b, ang, r = pick; hue = b["c"].hue; xy = b["xy"].copy(); L.update(hue=float(hue), seen_mm=(xy * 1000).round(1).tolist(), room_mm=r * 1000)
    say(f"   taking the brick of hue {hue:.0f} at ({xy[0]*1000:.0f}, {xy[1]*1000:.0f}) mm, jaws closing along {np.degrees(ang) % 360:.0f} deg, room {r*1000:.0f} mm")
    if r < 0.002: say("   WARNING: no way of taking a brick leaves 2 mm of room for the jaws; trying the best one")
    if not args.go or args.stop_at == "view": return False
    TRIED.append((xy.copy(), ang))
    # 2. hover and correct
    roll = roll_for(xy, HOVER_D, ang, q)
    if roll is None:                      # that side is out of the roll's travel: the opposite way of closing
        ang += np.pi; roll = roll_for(xy, HOVER_D, ang, q)
    cmd = xy.copy(); qh, e, _ = pose(cmd, HOVER_D, roll, q)
    if e > 3: say(f"   out of reach ({e:.0f} mm)"); return False
    safe_move(arm, {**qv, "wrist_roll": roll}, args.speed); settle_to(arm, qh, args.speed); fd.release(); ok = False; zs = []; zref = cfg["plate_floor"] - 0.002 if "plate_floor" in cfg else b["z0"]
    for it in range(6):
        f = frame(cap, 4); q = arm.q(); T = cam_pose(q); cands = fd.find(f.copy(), cam_depth(T)); gp = grasp_pt(q)
        same = [c for c in cands if c.kind == "cube" and abs((c.hue - hue + 90) % 180 - 90) <= 12]
        if not same: cv2.imwrite(name(f"2_lost_{it}"), draw(f, cands)); say("   brick lost from the hover"); break
        c = min(same, key=lambda c: np.hypot(*(to_table(T, c.centre, b["z0"] + H / 2)[0][:2] - gp[:2])))
        x, y, yaw, z0, s = fit_box(T, c.hull, zref); zs.append(z0); ztop = (cfg["plate_floor"] if "plate_floor" in cfg else float(np.median(zs))) + H
        # Compared in the picture, not on the table: the fitted box sits on the brick in the picture whatever its fitted height, and the
        # camera is fixed to the jaws, so where the middle of the jaws shows (at the height of the brick's top) does not depend on the arm.
        px_m = to_pixel(T, np.r_[x, y, z0 + H]); px_d = to_pixel(T, (Tg(q) @ np.r_[GX, 0, -(TIP + max(gp[2] - ztop, 0.01)), 1])[:3])
        off = to_table(T, px_m, ztop)[0][:2] - to_table(T, px_d, ztop)[0][:2]; dyaw = float((yaw - jaw_dir(q) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        bb = dict(c=c, xy=np.array([x, y]), yaw=yaw, z0=z0, iou=s); img = picture(f, q, [bb], cands, (bb, jaw_dir(q), 0), f"off {np.hypot(*off)*1000:.1f} mm, turn {np.degrees(dyaw):.1f} deg"); cv2.imwrite(name(f"2_hover_{it}"), img); publish(img, "pick: above the brick", 0)
        say(f"   look {it}: brick {np.hypot(*off)*1000:.1f} mm from the middle of the jaws, {np.degrees(dyaw):.1f} deg turned, fit {s:.2f}, top {((z0 + H) - gp[2])*-1000:.0f} mm under the fingertips, tilt {tilt_of(q):.1f} deg, wrist {geom(q)[0][2]*1000:.0f} mm up")
        L.update(off_mm=float(np.hypot(*off) * 1000), turn_deg=float(np.degrees(dyaw)), fit=float(s), brick_top=float(z0 + H))
        if np.hypot(*off) < 0.003 and abs(dyaw) < np.radians(9) and s > 0.70: ok = True; break
        sgn = np.sign(np.angle(np.exp(1j * (jaw_dir({**q, "wrist_roll": q["wrist_roll"] + 0.2}) - jaw_dir(q)))))
        cmd = cmd + 0.85 * np.clip(off, -0.03, 0.03); roll = float(np.clip(roll + (0.6 * sgn * dyaw if abs(dyaw) > np.radians(6) else 0.0), -ROLL_MAX, ROLL_MAX)); qh, e, _ = pose(cmd, HOVER_D, roll, q, extra=0)
        if e > 3: say("   out of reach"); break
        settle_to(arm, qh, 30.0); time.sleep(0.3)
    if not ok or args.stop_at == "hover": back(arm); return False
    # 3. down
    floor = cfg.get("plate_floor"); why, z = go_down(arm, cmd, roll, HOVER_D, floor); f = frame(cap, 3); cv2.imwrite(name("3_down"), f); publish(f, "pick: down on the brick", 0)
    say(f"3. down: stopped by {why}, fingertips at {z*1000:.0f} mm (plate floor known: {'no' if floor is None else f'{floor*1000:.0f} mm'}; brick top fitted at {L['brick_top']*1000:.0f} mm)"); L.update(down=why, tip_z=float(z))
    high = z > (floor + 0.010 if floor is not None else L["brick_top"] - 0.006)
    if why in ("reach", "limit") or (why == "touch" and high):
        say("   touched too high (on a brick?) or could not go down: giving up this try"); back(arm); return False
    if why == "touch" and floor is None: cfg["plate_floor"] = float(z); json.dump(cfg, open(CFG, "w"), indent=1); say(f"   plate floor learned: {z*1000:.0f} mm")
    if args.stop_at == "down": back(arm); return False
    # 4. close, lift
    arm.gripper(G_CLOSE); time.sleep(0.9); g = arm.read()["gripper"]; L["grip"] = int(g)
    if g < G_HELD: say(f"4. the jaws closed on nothing (gripper at {g})"); arm.gripper(G_OPEN); back(arm); return False
    arm.gripper(g - 90); say(f"4. brick held (jaws stopped at {g})")
    ql, _, _ = pose(cmd, CARRY_D, roll, arm.q()); arm.move(with_bias(ql), 35.0, lag=230); g = arm.read()["gripper"]; f = frame(cap, 3); cv2.imwrite(name("4_lifted"), f); publish(f, "pick: lifted", 0)
    if g < G_HELD - 40: say("   the brick fell while lifting"); arm.gripper(G_OPEN); back(arm); return False
    if args.stop_at == "lift":
        go_down(arm, cmd, roll, CARRY_D, cfg.get("plate_floor")); arm.gripper(G_OPEN); time.sleep(0.5); back(arm); return False
    # 5. to the drop point
    drop = np.array(cfg["drop"]); q = arm.q(); qd, e, _ = pose(drop, CARRY_D, 0.0, q)
    if e > 3: sys.exit("drop point out of reach; holding the brick")
    safe_move(arm, qd, args.speed, settle=0.3)
    qlow, _, _ = pose(drop, TIP + 0.035 - AIM_Z + 0.0, 0.0, qd); settle_to(arm, qlow, 35.0)
    why, z = go_down(arm, drop, 0.0, TIP + 0.035 - AIM_Z, cfg.get("drop_floor"), limit_z=-0.015, above=0.002)
    if why == "touch" and "drop_floor" not in cfg: cfg["drop_floor"] = float(z); json.dump(cfg, open(CFG, "w"), indent=1)
    arm.gripper(G_OPEN); time.sleep(0.6); say(f"5. put down at the drop point (stopped by {why}, fingertips at {z*1000:.0f} mm)"); L.update(drop=why, drop_z=float(z))
    arm.move(qd, 35.0, lag=230); f = frame(cap, 4); cv2.imwrite(name("5_dropped"), f); publish(f, "pick: brick put down", 0)
    L["seconds"] = time.time() - L.pop("t0"); L["ok"] = True; return True
def back(arm):
    """Straight up from wherever the jaws are, jaws as they are."""
    q = arm.q(); o, a, _ = geom(q); hit = o + ((o[2] - AIM_Z) / -a[2]) * a; qq, e, _ = ik_axis(np.r_[hit[:2], AIM_Z], CARRY_D, 0.0, [q], roll=q["wrist_roll"])
    if e < 5: arm.move(qq, 30.0, lag=230)


arm = Arm(); cap = open_camera()
try:
    if args.teach_drop: teach_drop(arm, cap); sys.exit(0)
    if args.go and "drop" not in cfg: sys.exit("no drop point yet: run with --teach-drop while the green cross is on the table")
    done = 0
    for k in range(args.n):
        for t in range(3):          # up to three tries for each brick asked
            good = one(arm, cap, f"{k}{'abc'[t]}")
            if good or not args.go or args.stop_at: break
        done += good
        if not good: break
    if args.go: park(arm, args.speed, say); say(f"{done} brick(s) moved out of {args.n} asked")
finally:
    for p in log["picks"]: p.pop("t0", None)
    json.dump(log, open(out / "log.json", "w"), indent=1); cap.release()
