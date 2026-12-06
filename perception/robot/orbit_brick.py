"""Place the wrist above the brick as in the "360 inspecting" dataset, then turn the wrist roll around it.

  python orbit_brick.py            plan only: measure the brick, print the moves, nothing is sent to the motors
  python orbit_brick.py --go       move above the brick (re-measuring until it sits on the roll axis)
  python orbit_brick.py --go --sweep   ... then sweep the roll and record video + joints

Reference pose: the wrist-roll axis goes through the brick centre, TILT degrees from vertical, with the wrist
(gripper_link origin) DIST metres from the brick along that axis.
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
import scservo_sdk as scs

ap = argparse.ArgumentParser()
ap.add_argument("--worktree", default="C:/Users/camille/code/RobotX-cube-edges-faces")
ap.add_argument("--repo", required=True, help="folder with src/visual_servo/so101_kin.py, the URDF and the arm calibration")
ap.add_argument("--handeye", required=True)
ap.add_argument("--port", default="COM3"); ap.add_argument("--camera", type=int, default=5)
ap.add_argument("--out", required=True)
ap.add_argument("--go", action="store_true"); ap.add_argument("--sweep", action="store_true")
ap.add_argument("--tilt", type=float, default=11.6); ap.add_argument("--dist", type=float, default=0.125)
ap.add_argument("--speed", type=float, default=20.0, help="deg/s of the fastest joint while placing")
ap.add_argument("--sweep-speed", type=float, default=40.0)
ap.add_argument("--colour", type=float, nargs=2, help="brick colour (Lab a, b relative to the table); finds it next to coloured plates")
ap.add_argument("--tol", type=float, default=4.0, help="mm off the roll axis accepted")
args = ap.parse_args()
sys.path.insert(0, str(Path(args.repo) / "src/visual_servo")); sys.path.insert(0, str(Path(args.worktree) / "perception/src"))
from so101_kin import SO101Kinematics, JOINTS
from perception.inspect360 import Camera
from perception.inspect360.model import BRICK
from perception.inspect360.orbit import Outline, single_frame_poses, wrist_orbit, _poly_centre
from perception.inspect360.segment import brick_mask
sys.path.insert(0, str(Path(__file__).parent))
from findbrick import find_brick

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
T_gc = np.array(json.load(open(args.handeye))["T_gripper_camera"]["matrix"])
kin = SO101Kinematics(T_gripper_camera=T_gc); cam = Camera.wrist_640x480(); orb = wrist_orbit()
ALL = JOINTS + ["gripper"]; IDS = {j: i + 1 for i, j in enumerate(ALL)}
REF_UNITS = dict(shoulder_pan=9.2, shoulder_lift=6.6, elbow_flex=9.4, wrist_flex=81.8, wrist_roll=0.0)   # dataset median
MIN_TCP_Z, CLEAR = 0.025, 0.045          # fingertips never lower than this once raised / this far from the brick
TPS = 4095 / 360.0                       # ticks per degree

def units_to_ticks(j, u): c = kin.calib[j]; return c["range_min"] + (u + 100) / 200 * (c["range_max"] - c["range_min"])
def ticks_to_units(j, t): c = kin.calib[j]; return (t - c["range_min"]) / (c["range_max"] - c["range_min"]) * 200 - 100

class Arm:
    def __init__(self, port):
        self.ph = scs.PortHandler(port); self.pk = scs.PacketHandler(0)
        assert self.ph.openPort() and self.ph.setBaudRate(1_000_000), f"cannot open {port}"
    def read(self):
        o = {}
        for j in ALL:
            for _ in range(5):
                try:
                    v, r, _e = self.pk.read2ByteTxRx(self.ph, IDS[j], 56)
                except IndexError:
                    r = -1
                if r == 0: break
                self.ph.clearPort()
            assert r == 0, f"no answer from {j}"
            o[j] = v
        return o
    def write(self, goal):
        for j, v in goal.items():
            c = kin.calib[j]; v = int(round(min(max(v, c["range_min"]), c["range_max"])))
            self.pk.write2ByteTxRx(self.ph, IDS[j], 42, v)
    def hold(self): self.write({j: v for j, v in self.read().items() if j in JOINTS})

def grab(cap, n=6):
    for _ in range(n): ok, f = cap.read()
    assert ok, "no camera frame"
    return f

def measure(frame, tag):
    """Brick centre in the camera frame (m), and how far it is from the roll axis (mm)."""
    blob = find_brick(frame, args.colour) if args.colour else brick_mask(frame)
    if blob is None: return None
    area = cv2.contourArea(blob.hull.astype(np.float32))
    depth = cam.fx * np.sqrt(BRICK.width * (BRICK.width + BRICK.height) / 1.3 / area)
    c = cam.normalise(_poly_centre(blob.hull)[None])[0]
    o = Outline(0.0, blob, frame.shape[:2])
    rms, x = single_frame_poses(cam, o, np.array([c[0] * depth, c[1] * depth, depth]), n_starts=12)[0]
    t = x[3:]; d = t - orb.point; off = d - (d @ orb.axis) * orb.axis
    img = frame.copy(); cv2.polylines(img, [blob.hull.astype(np.int32)], True, (0, 255, 255), 1)
    tp = cam.project((orb.point + orb.axis * (137 - orb.point[2]) / orb.axis[2])[None])[0]
    cv2.drawMarker(img, tuple(tp.astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(img, f"off axis {np.linalg.norm(off):.1f} mm  depth {t[2]:.0f} mm  fit {rms:.1f} px", (8, 22), 0, 0.6, (0, 255, 255), 2)
    cv2.imwrite(str(out / f"{tag}.jpg"), img)
    return t / 1000, float(np.linalg.norm(off)), float(t[2]), rms, bool(blob.cut or o.ok.mean() < 0.8)

def geom(q):
    T = kin.chain.fk(q); return T[:3, 3], -T[:3, 2], (T @ kin.T_gt)[:3, 3]      # wrist, axis (to the fingertips), TCP

def ik(brick, dist, seed, pan_fixed=None, tilt=None):
    tilt = args.tilt if tilt is None else tilt
    names = JOINTS[:4]
    def res(x):
        q = dict(zip(names, x), wrist_roll=seed["wrist_roll"])
        if pan_fixed is not None: q["shoulder_pan"] = pan_fixed
        o, a, _ = geom(q)
        e = o + dist * a - brick
        if pan_fixed is not None: e = np.array([np.hypot(o[0] + dist * a[0], o[1] + dist * a[1]) - np.hypot(*brick[:2]), e[2]])
        return np.concatenate([e, [0.1 * (np.degrees(np.arccos(-a[2])) - tilt) / 57.3], 1e-4 * (x - x0)])
    x0 = np.array([seed[j] for j in names])
    sol = least_squares(res, x0, bounds=([kin.lo[j] + 0.02 for j in names], [kin.hi[j] - 0.02 for j in names]))
    q = dict(zip(names, sol.x), wrist_roll=seed["wrist_roll"])
    if pan_fixed is not None: q["shoulder_pan"] = pan_fixed
    o, a, tcp = geom(q)
    return q, 1000 * np.linalg.norm(res(sol.x)[:-5 if pan_fixed is None else -5]), np.degrees(np.arccos(-a[2])), tcp

def path_ok(q0, q1, brick, raised, clear=CLEAR):
    worst_z, worst_d = 9, 9; z0 = geom(q0)[2][2]
    for s in np.linspace(0, 1, 40):
        _, _, tcp = geom({j: q0[j] + s * (q1[j] - q0[j]) for j in JOINTS})
        worst_z = min(worst_z, tcp[2]); worst_d = min(worst_d, np.linalg.norm(tcp - brick))
    ok = (worst_z >= (MIN_TCP_Z if raised else z0 - 0.003)) and worst_d >= clear
    return ok, worst_z, worst_d

def move(arm, q1, speed, on_step=None):
    start = arm.read(); goal = {j: kin.rad_to_ticks(j, q1[j]) for j in JOINTS}
    span = max(abs(goal[j] - start[j]) for j in JOINTS); T = max(span / (speed * TPS), 0.3); t0 = time.time()
    while True:
        s = min((time.time() - t0) / T, 1.0); s2 = 3 * s * s - 2 * s ** 3
        cmd = {j: start[j] + s2 * (goal[j] - start[j]) for j in JOINTS}
        arm.write(cmd); now = arm.read()
        err = max(abs(now[j] - cmd[j]) for j in JOINTS)
        if err > 250:
            arm.hold(); sys.exit(f"STOP: a joint is {err / TPS:.0f} deg from its command (blocked?). Holding.")
        if on_step: on_step(now)
        if s >= 1.0: break
        time.sleep(0.01)
    time.sleep(0.6)

def show(name, q):
    o, a, tcp = geom(q)
    print(f"  {name}: units {np.round([ticks_to_units(j, kin.rad_to_ticks(j, q[j])) for j in JOINTS], 1)}  tilt {np.degrees(np.arccos(-a[2])):.1f} deg  TCP z {tcp[2]*1000:.0f} mm")

arm = Arm(args.port); cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480); grab(cap, 15)
bias = {j: 0.0 for j in JOINTS}; last_goal = None
seed = {j: kin.ticks_to_rad(j, units_to_ticks(j, REF_UNITS[j])) for j in JOINTS}
try:
    for it in range(5):
        ticks = arm.read(); q = kin.q_from_ticks(ticks); m = measure(grab(cap), f"measure_{it}")
        if m is None: sys.exit("no brick in the wrist image")
        t, off, depth, rms, doubtful = m
        brick = (kin.chain.fk(q) @ T_gc @ np.r_[t, 1])[:3]; brick[2] = min(max(brick[2], 0.008), 0.018)
        o, a, tcp = geom(q); along = (brick - o) @ a
        print(f"[{it}] fingertips at {tcp[2]*1000:.0f} mm | brick at base x {brick[0]*1000:.0f} y {brick[1]*1000:.0f} mm | off the roll axis {off:.1f} mm, wrist-brick {along*1000:.0f} mm, camera depth {depth:.0f} mm, fit {rms:.1f} px{' (partly hidden)' if doubtful else ''}")
        if off < args.tol and abs(along - args.dist) < 0.008: print("on the reference pose"); break
        q_goal, e, tilt, _ = ik(brick, args.dist, {**seed, "wrist_roll": 0.0})
        if it:      # the arm hangs a little below its command: push the command by what was missing
            for j in JOINTS[1:4]: bias[j] = float(np.clip(bias[j] + (last_goal[j] - q[j]), -0.12, 0.12))
        last_goal = dict(q_goal); q_cmd = {j: q_goal[j] + bias[j] for j in JOINTS}
        if e > 3: sys.exit(f"brick out of reach for the reference pose (IK error {e:.0f} mm)")
        if it == 0:   # first: straight up above where we are, roll to 0; then across at height; then down
            hit = o + ((o[2] - 0.012) / -a[2]) * a; d0 = (o[2] - 0.012) / -a[2]; tilt0 = np.degrees(np.arccos(-a[2]))
            ups, prev = [], q                      # straight up along the present axis, in small steps
            for s_ in np.linspace(0, 1, 7)[1:]:
                qn, _, _, _ = ik(np.r_[hit[:2], 0.012], d0 + s_ * (args.dist + 0.03 - d0), {**prev}, pan_fixed=q["shoulder_pan"], tilt=tilt0 + s_ * (args.tilt - tilt0))
                ups.append(("raise", prev, qn, False)); prev = qn
            q_up = {**prev, "wrist_roll": 0.0}
            q_over, e2, _, _ = ik(brick, args.dist + 0.03, {**seed, "wrist_roll": 0.0})
            legs = ups + [("raise", prev, q_up, False), ("across", q_up, q_over, True), ("down", q_over, q_goal, True)]
        else:
            legs = [("adjust", q, q_goal, True)]; print("     sag compensation deg:", np.round(np.degrees([bias[j] for j in JOINTS[1:4]]), 1))
        for name, qa, qb, raised in legs:
            ok, wz, wd = path_ok(qa, qb, brick, raised, 0.018 if name in ('down', 'adjust') else CLEAR); show(name, qb)
            print(f"     lowest fingertip {wz*1000:.0f} mm, closest to the brick {wd*1000:.0f} mm -> {'ok' if ok else 'REFUSED'}")
            if not ok: sys.exit("path refused")
        if not args.go: print("plan only (add --go to move)"); sys.exit(0)
        for name, qa, qb, raised in legs:
            move(arm, q_cmd if name in ('down', 'adjust') else qb, args.speed)
            if qb is q_up: arm.pk.write2ByteTxRx(arm.ph, IDS['gripper'], 42, 2077); time.sleep(1.0)   # jaws closed, as in the dataset
    else:
        sys.exit("did not converge on the reference pose; holding")
    if args.sweep:
        q = kin.q_from_ticks(arm.read())
        lo, hi = (kin.ticks_to_rad("wrist_roll", units_to_ticks("wrist_roll", u)) for u in (-93.3, 95.4))
        move(arm, {**q, "wrist_roll": lo}, args.sweep_speed)
        vw = cv2.VideoWriter(str(out / "sweep_wrist.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480)); rows = []
        def rec(now):
            ok, f = cap.read()
            if ok: vw.write(f); rows.append([time.time()] + [ticks_to_units(j, now[j]) for j in JOINTS] + [(now["gripper"] - 2047) / 14.92])
        grab(cap, 5)
        for target in (hi, lo): move(arm, {**q, "wrist_roll": target}, args.sweep_speed, rec)
        vw.release(); np.save(out / "sweep_states.npy", np.array(rows)); print(len(rows), "frames recorded in", out)
        move(arm, q, args.sweep_speed)
finally:
    cap.release()
