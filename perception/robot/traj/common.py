r"""Shared ground for comparing ways of turning the wrist camera round a brick. Kinematic model only: nothing here
talks to the arm or the camera.

A method is a file methods/NAME.py with one function:

    plan(xy) -> list of frames [{"t": seconds, "q": {joint: radians for the 5 JOINTS}}, ...] sampled at 30 per second,
                or None when it has no path for a brick at xy (metres, robot base frame)

    python common.py NAME        runs methods/NAME.py over GRID, prints a table, writes outputs/traj/NAME/bench.json
                                 and outputs/traj/NAME/plan_<i>.json (one per brick place, with what a viewer needs)

Every method is judged by evaluate() below, the same for all.
"""
import importlib, json, sys, time
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from armlib import JOINTS, LENS_MIN, cam, cam_pose, geom, kin, to_pixel, units_to_ticks
from perception.inspect360.segment import GRIPPER_POLY

OUT = HERE.parents[2] / "outputs" / "traj"
REF = {j: kin.ticks_to_rad(j, units_to_ticks(j, u)) for j, u in zip(JOINTS, (0, 6.6, 9.4, 81.8, 0))}      # a pose above the table, a good seed
R0, R1 = (kin.ticks_to_rad("wrist_roll", units_to_ticks("wrist_roll", u)) for u in (-93.3, 95.4))          # usable wrist roll, -168 to +172 deg
N4 = JOINTS[:4]; LO = np.array([kin.lo[j] + 0.03 for j in N4]); HI = np.array([kin.hi[j] - 0.03 for j in N4])
GP = GRIPPER_POLY.astype(np.float32)
TIP_Z, CAM_Z, TIP_BRICK, WRIST_Z = 0.035, 0.045, 0.033, 0.05      # m: fingertips and camera above the table, fingertips to the brick, wrist above the table
CLEAR_PX, EDGE_PX = 62.0, 100.0                                   # px: brick centre to the fingers in the image, and to the image border
MIN_WALL = 15.0                                                   # deg: a side wall counts as seen from this angle up
GRID = [(r * np.cos(np.radians(b)), r * np.sin(np.radians(b))) for r in (0.16, 0.19, 0.22, 0.25) for b in (-25, 0, 25)]   # brick places to test


def brick(xy): return np.array([xy[0], xy[1], 0.012])


def look(q, p):
    """One pose seen from the brick at p: where the camera is round it, where the brick falls in the image, the clearances."""
    T = cam_pose(q); c = T[:3, 3]; d = c - p; n = np.linalg.norm(d); v = d / n; o, a, tcp = geom(q); px = to_pixel(T, p)
    rad = p[:2] / np.linalg.norm(p[:2]); tan = np.array([-rad[1], rad[0]])
    if px is None: px = np.array([-999.0, -999.0])
    return dict(az=float(np.degrees(np.arctan2(v[:2] @ tan, v[:2] @ rad))), el=float(np.degrees(np.arcsin(v[2]))), dist=float(n), px=px,
                grip=float(-cv2.pointPolygonTest(GP, (float(px[0]), float(px[1])), True)), edge=float(min(px[0], 640 - px[0], px[1], 480 - px[1])),
                tip_z=float(tcp[2]), cam_z=float(c[2]), tip_brick=float(np.linalg.norm(tcp - p)), lens=float(np.hypot(c[0], c[1])), wrist_z=float(o[2]), T=T)


def good(L):
    """(safe, seen): nothing touches anything and the camera stays off the base; the whole brick is in the picture clear of the fingers."""
    safe = L["tip_z"] >= TIP_Z and L["cam_z"] >= CAM_Z and L["tip_brick"] >= TIP_BRICK and L["lens"] >= LENS_MIN and L["wrist_z"] >= WRIST_Z
    return bool(safe), bool(L["grip"] >= CLEAR_PX and L["edge"] >= EDGE_PX and 0.11 <= L["dist"] <= 0.21)


def in_limits(q): return all(kin.lo[j] <= q[j] <= kin.hi[j] for j in JOINTS)


def arm_points(q):
    T = np.eye(4); pts = [[0, 0, 0]]
    for j in kin.chain.chain:
        T = T @ j["origin"]
        if j["type"] in ("revolute", "continuous"):
            pts.append(T[:3, 3].tolist()); T = T @ np.r_[np.c_[cv2.Rodrigues(j["axis"] / np.linalg.norm(j["axis"]) * q[j["name"]])[0], [0, 0, 0]], [[0, 0, 0, 1]]]
    return pts + [(T @ kin.T_gt)[:3, 3].tolist()]


def evaluate(frames, xy, detail=False):
    """The marks of one path. wall_*: for a side wall facing each direction (every 5 deg, so any brick orientation), the
    best angle at which a frame that is safe and shows the whole brick sees it (90 = square on, 0 = edge on)."""
    p = brick(xy); Ls = [look(f["q"], p) for f in frames]; g = [good(L) for L in Ls]; use = [L for L, (s, v) in zip(Ls, g) if s and v]
    az, el = np.radians([L["az"] for L in use]), np.radians([L["el"] for L in use]); dirs = np.radians(np.arange(0, 360, 5))
    ang = [np.degrees(np.arcsin(np.clip(np.cos(el) * np.cos(az - a), -1, 1))) if use else np.array([0.0]) for a in dirs]
    wall = [max(float(a.max()), 0.0) for a in ang]; n15 = [int((a >= MIN_WALL).sum()) for a in ang]
    qs = np.array([[f["q"][j] for j in JOINTS] for f in frames]); ts = np.array([f["t"] for f in frames]); sp = np.degrees(np.abs(np.diff(qs, axis=0)) / np.maximum(np.diff(ts), 1e-6)[:, None]) if len(frames) > 1 else np.zeros((1, 5))
    m = dict(frames=len(frames), time_s=round(float(ts[-1]), 2), unsafe=sum(not s for s, _ in g), unseen=sum(not v for _, v in g), out_of_limits=sum(not in_limits(f["q"]) for f in frames),
             wall_worst=round(min(wall), 1), wall_median=round(float(np.median(wall)), 1), wall_best=round(max(wall), 1), frames15_min=min(n15),
             el_min=round(min(L["el"] for L in Ls), 1), el_median=round(float(np.median([L["el"] for L in Ls])), 1), lens_min_mm=round(1000 * min(L["lens"] for L in Ls)),
             grip_min_px=round(min(L["grip"] for L in Ls)), max_joint_speed=round(float(sp[:, :4].max()), 1), max_roll_speed=round(float(sp[:, 4].max()), 1))
    m["ok"] = bool(m["unsafe"] == 0 and m["out_of_limits"] == 0 and m["wall_worst"] >= MIN_WALL)
    if detail:
        m["wall"] = [round(w, 1) for w in wall]
        m["per_frame"] = [dict(t=round(float(f["t"]), 3), q=[round(float(f["q"][j]), 5) for j in JOINTS], az=round(L["az"], 1), el=round(L["el"], 1), px=[round(float(v)) for v in L["px"]], safe=s, seen=v,
                               tip_z=round(L["tip_z"] * 1000), tip_brick=round(L["tip_brick"] * 1000), lens=round(L["lens"] * 1000), arm=np.round(np.array(arm_points(f["q"])) * 1000, 1).tolist(),
                               cam=np.round(L["T"][:3, 3] * 1000, 1).tolist(), R=np.round(L["T"][:3, :3], 4).tolist()) for f, L, (s, v) in zip(frames, Ls, g)]
    return m


def bench(name):
    mod = importlib.import_module("methods." + name); out = OUT / name; out.mkdir(parents=True, exist_ok=True); rows = []
    for i, xy in enumerate(GRID):
        t0 = time.time(); fr = mod.plan(xy); dt = time.time() - t0
        if fr is None: rows.append(dict(i=i, brick_mm=[round(1000 * v) for v in xy], plan_s=round(dt, 2), ok=False, none=True)); print(f"{i:2d} brick {1000*xy[0]:4.0f} {1000*xy[1]:4.0f} | no path ({dt:.1f} s)"); continue
        m = evaluate(fr, xy, detail=True); m.update(i=i, brick_mm=[round(1000 * v) for v in xy], plan_s=round(dt, 2))
        json.dump(dict(m, method=name, brick_mm=(brick(xy) * 1000).round(1).tolist(), camera=dict(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy), gripper_poly=GRIPPER_POLY.tolist(), min_wall=MIN_WALL), open(out / f"plan_{i}.json", "w"), separators=(",", ":"))
        rows.append({k: v for k, v in m.items() if k not in ("wall", "per_frame")})
        print(f"{i:2d} brick {1000*xy[0]:4.0f} {1000*xy[1]:4.0f} | {'OK  ' if m['ok'] else 'FAIL'} | wall worst {m['wall_worst']:4.1f} median {m['wall_median']:4.1f} | unsafe {m['unsafe']:3d} unseen {m['unseen']:3d} | camera {m['lens_min_mm']} mm from base | {m['time_s']:.1f} s run, {dt:.1f} s to plan")
    okr = [r for r in rows if r["ok"]]
    s = dict(method=name, places=len(rows), ok=len(okr), wall_worst_min=min((r["wall_worst"] for r in okr), default=None), wall_median_mean=round(float(np.mean([r["wall_median"] for r in okr])), 1) if okr else None,
             unseen_mean=round(float(np.mean([r["unseen"] for r in okr])), 1) if okr else None, time_s_max=max((r["time_s"] for r in okr), default=None), plan_s_max=max(r["plan_s"] for r in rows))
    json.dump(dict(summary=s, rows=rows), open(out / "bench.json", "w"), indent=1); print(json.dumps(s))


if __name__ == "__main__": bench(sys.argv[1])
