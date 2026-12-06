"""Move the wrist camera over the table and record what it sees with the joint readings, to test the brick finder.

  python scan_record.py OUT            plan only
  python scan_record.py OUT --go       raise above where the arm is, look around (left/right, near/far, high/low), come back

Writes OUT/scan_wrist.mp4 (raw frames) and OUT/scan_ticks.npy (time + 6 raw joint readings per frame).
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
import scservo_sdk as scs
here = Path(__file__).parent
sys.path.insert(0, str(here / "kin/src/visual_servo")); sys.path.insert(0, str(here.parents[0] / "src"))
from so101_kin import SO101Kinematics, JOINTS
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--go", action="store_true")
ap.add_argument("--broad", action="store_true", help="wide sweep: left to right at two distances, looking far out")
ap.add_argument("--port", default="COM3"); ap.add_argument("--camera", type=int, default=5); ap.add_argument("--speed", type=float, default=25.0)
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
T_gc = np.array(json.load(open(here / "handeye.json"))["T_gripper_camera"]["matrix"]); kin = SO101Kinematics(T_gripper_camera=T_gc)
ALL = JOINTS + ["gripper"]; TPS = 4095 / 360.0
ph = scs.PortHandler(args.port); pk = scs.PacketHandler(0); assert ph.openPort() and ph.setBaudRate(1_000_000)
def read():
    o = {}
    for i, j in enumerate(ALL, 1):
        for _ in range(5):
            try: v, r, _e = pk.read2ByteTxRx(ph, i, 56)
            except IndexError: r = -1
            if r == 0: break
            ph.clearPort()
        assert r == 0, f"no answer from {j}"; o[j] = v
    return o
def write(goal):
    for i, j in enumerate(JOINTS, 1):
        c = kin.calib[j]; pk.write2ByteTxRx(ph, i, 42, int(round(min(max(goal[j], c["range_min"]), c["range_max"]))))
def geom(q):
    T = kin.chain.fk(q); return T[:3, 3], -T[:3, 2], (T @ kin.T_gt)[:3, 3]
def ik(aim, dist, tilt, seed):
    """Roll axis through the table point `aim`, wrist `dist` from it, axis `tilt` degrees from vertical."""
    names = JOINTS[:4]; x0 = np.array([np.clip(seed[j], kin.lo[j] + 0.03, kin.hi[j] - 0.03) for j in names])
    def res(x):
        o, a, _ = geom(dict(zip(names, x), wrist_roll=0.0))
        return np.concatenate([o + dist * a - aim, [0.1 * np.radians(np.degrees(np.arccos(-a[2])) - tilt)], 1e-4 * (x - x0)])
    sol = least_squares(res, x0, bounds=([kin.lo[j] + 0.02 for j in names], [kin.hi[j] - 0.02 for j in names]))
    q = dict(zip(names, sol.x), wrist_roll=0.0)
    return q, 1000 * float(np.linalg.norm(res(sol.x)[:3]))
def move(q1, speed, rec=None):
    start = read(); goal = {j: kin.rad_to_ticks(j, q1[j]) for j in JOINTS}
    T = max(max(abs(goal[j] - start[j]) for j in JOINTS) / (speed * TPS), 0.3); t0 = time.time()
    while True:
        s = min((time.time() - t0) / T, 1.0); s2 = 3 * s * s - 2 * s ** 3
        cmd = {j: start[j] + s2 * (goal[j] - start[j]) for j in JOINTS}; write(cmd); now = read()
        if max(abs(now[j] - cmd[j]) for j in JOINTS) > 250:
            write(now); sys.exit("STOP: a joint is far from its command (blocked?). Holding.")
        if rec: rec(now)
        else: time.sleep(0.01)
        if s >= 1.0: break

q0 = kin.q_from_ticks(read()); o, a, tcp = geom(q0)
tilt0 = float(np.degrees(np.arccos(-a[2]))); d0 = (o[2] - 0.012) / -a[2]; c0 = o + d0 * a
print(f"now: fingertips {tcp[2]*1000:.0f} mm, axis meets the table at x {c0[0]*1000:.0f} y {c0[1]*1000:.0f} mm, wrist {d0*1000:.0f} mm from it, tilt {tilt0:.1f} deg")
def polar(dr, dang):   # table point: c0 moved dr metres outward and dang degrees around the base
    r, th = np.hypot(c0[0], c0[1]) + dr, np.arctan2(c0[1], c0[0]) + np.radians(dang)
    return np.array([r * np.cos(th), r * np.sin(th), 0.012])
HI = 0.20
plan = [("up", polar(0, 0), d0 + 0.03, tilt0), ("up", polar(0, 0), d0 + 0.06, 11.6), ("up", polar(0, 0), HI, 11.6),
        ("left", polar(0, 22), HI, 11.6), ("left far", polar(0.04, 22), HI, 11.6), ("centre", polar(0, 0), HI, 11.6),
        ("right", polar(0, -22), HI, 11.6), ("right far", polar(0.04, -22), HI, 11.6), ("centre", polar(0, 0), HI, 11.6),
        ("near", polar(-0.04, 0), HI, 11.6), ("far", polar(0.05, 0), HI, 11.6), ("centre", polar(0, 0), HI, 11.6),
        ("lower", polar(0, 0), 0.16, 11.6), ("low left", polar(0, 10), 0.16, 11.6), ("low right", polar(0, -10), 0.16, 11.6),
        ("lower", polar(0, 0), 0.14, 11.6), ("up again", polar(0, 0), HI, 11.6)]
if args.broad:
    r0, th0 = np.hypot(c0[0], c0[1]), np.degrees(np.arctan2(c0[1], c0[0]))
    def at(r, ang): return np.array([r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang)), 0.012])
    plan = [("up", polar(0, 0), d0 + 0.03, tilt0), ("up", polar(0, 0), max(d0 + 0.06, 0.17), 11.6), ("up", polar(0, 0), HI, 11.6)]
    angs = [th0 + a for a in (-60, -40, -20, 0, 20, 40, 60)]
    plan += [(f"near {a:.0f}", at(0.20, a), HI, 11.6) for a in angs]
    plan += [(f"mid {a:.0f}", at(0.27, a), HI, 20.0) for a in reversed(angs)]
    plan += [(f"far {a:.0f}", at(0.34, a), HI, 35.0) for a in angs]
    plan += [("back", polar(0.03, 0), HI, 11.6)]
way, seed, prev_q = [], q0, q0; good = []; rng = np.random.default_rng(0)
for name, aim, dist, tilt in plan:
    cands = [ik(aim, dist, tilt, sd) for sd in [seed] + good + [{j: seed[j] + rng.normal(0, 0.35) * (j != "wrist_roll") for j in JOINTS} for _ in range(6)]]
    q, e = min(cands, key=lambda c: c[1] + 20 * max(abs(c[0][j] - seed[j]) for j in JOINTS))   # reachable, and close to where we are
    zs = [geom({j: prev_q[j] + s * (q[j] - prev_q[j]) for j in JOINTS})[2][2] for s in np.linspace(0, 1, 30)]
    ok = e < 6 and min(zs) >= min(tcp[2] - 0.003, 0.08 if args.broad else 0.03)
    print(f"  {name:10s} aim x {aim[0]*1000:4.0f} y {aim[1]*1000:4.0f} wrist {dist*1000:.0f} mm: IK error {e:.1f} mm, lowest fingertip {min(zs)*1000:.0f} mm -> {'ok' if ok else 'skipped'}")
    if ok: way.append((name, q)); seed = prev_q = q; good = (good + [q])[-3:]
if not args.go: sys.exit("plan only (add --go)")
for attempt in range(4):      # the camera sometimes opens without delivering frames: check before any motion
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW); cap.set(3, 640); cap.set(4, 480)
    if sum(cap.read()[0] for _ in range(15)) >= 10: break
    cap.release(); time.sleep(1.0)
else:
    sys.exit("the wrist camera gives no frames; not moving")
vw = cv2.VideoWriter(str(out / "scan_wrist.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480)); rows = []
def rec(now):
    ok, f = cap.read()
    if ok: vw.write(f); rows.append([time.time()] + [now[j] for j in ALL])
try:
    for name, q in way: move(q, args.speed, rec)
finally:
    vw.release(); cap.release(); np.save(out / "scan_ticks.npy", np.array(rows)); print(len(rows), "frames ->", out)
