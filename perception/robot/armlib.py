"""Shared pieces for the wrist-camera scripts: the arm's kinematics with the measured camera mount, poses defined by
the wrist-roll axis, pixel <-> table conversions, and a careful motor driver."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
here = Path(__file__).parent
sys.path.insert(0, str(here / "kin/src/visual_servo")); sys.path.insert(0, str(here.parent / "src")); sys.path.insert(0, str(here))
from so101_kin import SO101Kinematics, JOINTS  # noqa: E402
from perception.inspect360 import Camera  # noqa: E402

T_GC = np.array(json.load(open(here / "handeye.json"))["T_gripper_camera"]["matrix"])
kin = SO101Kinematics(T_gripper_camera=T_GC)
cam = Camera.wrist_640x480()
ALL = JOINTS + ["gripper"]; TPS = 4095 / 360.0; BRICK_Z = 0.010
_rng = np.random.default_rng(0)

# ---- live view: whoever holds the camera publishes its annotated frames here; live_view.py serves them to a browser --
LIVE = here.parents[1] / "outputs" / "live"; LIVE.mkdir(parents=True, exist_ok=True)
STOPF = LIVE / "STOP"          # written by the live view's emergency button: any move in progress stops and holds
BUSY = LIVE / "busy"            # exists while a script is using the arm and the camera: the viewer then lets go of both
_last_pub = [0.0]
def publish(img, text="", min_dt=0.06):
    """Show this frame (with a line of text) in the live view. Cheap; drops frames that come too fast."""
    import cv2, os
    if time.time() - _last_pub[0] < min_dt: return
    _last_pub[0] = time.time(); img = img.copy()
    if text:
        cv2.rectangle(img, (0, 458), (640, 480), (40, 40, 40), -1); cv2.putText(img, text, (8, 474), 0, 0.5, (255, 255, 255), 1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
        tmp = LIVE / f"tmp_{os.getpid()}.jpg"; tmp.write_bytes(buf.tobytes())
        try: os.replace(tmp, LIVE / "latest.jpg")
        except OSError: pass
def publish_note(text):
    import cv2
    img = cv2.imread(str(LIVE / 'latest.jpg'))
    if img is not None: cv2.putText(img, text, (60, 240), 0, 1.0, (0, 0, 255), 3); publish(img, text, 0)
def claim():
    """Tell the live viewer to release the arm and the camera, until this process ends."""
    import atexit, os
    if BUSY.exists(): return        # the script that started this one already holds them
    BUSY.write_text(str(os.getpid())); atexit.register(lambda: BUSY.unlink(missing_ok=True)); time.sleep(0.5)

def units_to_ticks(j, u): c = kin.calib[j]; return c["range_min"] + (u + 100) / 200 * (c["range_max"] - c["range_min"])
def ticks_to_units(j, t): c = kin.calib[j]; return (t - c["range_min"]) / (c["range_max"] - c["range_min"]) * 200 - 100

def geom(q):
    """Wrist (gripper_link origin), roll axis pointing to the fingertips, fingertip point; metres, robot frame."""
    T = kin.chain.fk(q); return T[:3, 3], -T[:3, 2], (T @ kin.T_gt)[:3, 3]
def tilt_of(q): return float(np.degrees(np.arccos(np.clip(-geom(q)[1][2], -1, 1))))
def cam_pose(q): return kin.chain.fk(q) @ T_GC
def cam_depth(T): return float(np.clip((T[2, 3] - BRICK_Z) / -T[2, 2], 0.05, 0.6)) if T[2, 2] < -0.2 else None
def to_table(T, px, z=BRICK_Z):
    px = np.atleast_2d(px); r = np.c_[cam.normalise(px), np.ones(len(px))] @ T[:3, :3].T
    return T[:3, 3] + r * ((z - T[2, 3]) / r[:, 2])[:, None]
def to_pixel(T, p):
    c = np.linalg.inv(T) @ np.r_[p, 1]
    return cam.project(c[None, :3])[0] if c[2] > 0.02 else None

def ik_axis(aim, dist, tilt, seeds, roll=0.0, extra=6):
    """Joints that put the roll axis through the table point `aim`, the wrist `dist` m from it along the axis, the axis
    `tilt` degrees from vertical. Tries every seed plus a few shaken ones; returns (q, position error mm, tilt reached)."""
    names = JOINTS[:4]; lo = np.array([kin.lo[j] + 0.02 for j in names]); hi = np.array([kin.hi[j] - 0.02 for j in names])
    best = None
    seeds = list(seeds) + [{j: seeds[0][j] + _rng.normal(0, 0.35) for j in JOINTS} for _ in range(extra)]
    for sd in seeds:
        x0 = np.clip([sd[j] for j in names], lo + 0.01, hi - 0.01)
        def res(x):
            o, a, _ = geom(dict(zip(names, x), wrist_roll=roll))
            return np.concatenate([o + dist * a - aim, [0.1 * np.radians(np.degrees(np.arccos(np.clip(-a[2], -1, 1))) - tilt)], 1e-4 * (x - x0)])
        sol = least_squares(res, x0, bounds=(lo, hi))
        q = dict(zip(names, sol.x), wrist_roll=roll); e = 1000 * float(np.linalg.norm(res(sol.x)[:3])); t = tilt_of(q)
        cost = e + 2 * abs(t - tilt) + 20 * max(abs(q[j] - seeds[0][j]) for j in names)
        if best is None or cost < best[0]: best = (cost, q, e, t)
    return best[1], best[2], best[3]

class Arm:
    def __init__(self, port="COM3", claim_devices=True):
        import scservo_sdk as scs
        if claim_devices: claim(); STOPF.unlink(missing_ok=True)
        self.ph = scs.PortHandler(port); self.pk = scs.PacketHandler(0)
        for _ in range(8):
            try:
                if self.ph.openPort() and self.ph.setBaudRate(1_000_000): break
            except Exception: pass
            time.sleep(0.4)
        else: sys.exit(f"cannot open {port}")
    def read(self):
        o = {}
        for i, j in enumerate(ALL, 1):
            for _ in range(5):
                try: v, r, _e = self.pk.read2ByteTxRx(self.ph, i, 56)
                except IndexError: r = -1
                if r == 0: break
                self.ph.clearPort()
            assert r == 0, f"no answer from {j}"; o[j] = v
        return o
    def q(self): return kin.q_from_ticks(self.read())
    def write(self, goal):
        for i, j in enumerate(JOINTS, 1):
            if j in goal:
                c = kin.calib[j]; self.pk.write2ByteTxRx(self.ph, i, 42, int(round(min(max(goal[j], c["range_min"]), c["range_max"]))))
    def gripper(self, ticks): self.pk.write2ByteTxRx(self.ph, 6, 42, int(ticks))
    def move(self, q1, speed=25.0, each=None, settle=0.0, stop=None, lag=300):
        """Joint-space move, smooth start and stop, `speed` deg/s for the joint that travels most. `each(ticks)` is
        called every step; `stop(ticks)` returning True ends the move there. Stops and holds if a joint lags badly."""
        start = self.read(); goal = {j: kin.rad_to_ticks(j, q1[j]) for j in JOINTS}
        T = max(max(abs(goal[j] - start[j]) for j in JOINTS) / (speed * TPS) * 1.5, 0.25); t0 = time.time()
        while True:
            s = min((time.time() - t0) / T, 1.0); s2 = 3 * s * s - 2 * s ** 3
            cmd = {j: start[j] + s2 * (goal[j] - start[j]) for j in JOINTS}; self.write(cmd); now = self.read()
            if STOPF.exists():
                self.write(now); publish_note('EMERGENCY STOP - arm holding'); sys.exit('EMERGENCY STOP pressed. Holding.')
            if max(abs(now[j] - cmd[j]) for j in JOINTS) > lag:
                self.write(now); sys.exit("STOP: a joint is far from its command (blocked?). Holding.")
            if each: each(now)
            if stop and stop(now): self.write(now); return False
            if s >= 1.0: break
            if not each: time.sleep(0.008)
        if settle:        # wait until the joints have really stopped (at most `settle` seconds)
            t1 = time.time(); prev = self.read()
            while time.time() - t1 < settle:
                time.sleep(0.06); now = self.read()
                if max(abs(now[j] - prev[j]) for j in JOINTS) <= 2: break
                prev = now
        return True

# The camera sits about 7 cm off the wrist-roll axis, so during a turn it swings towards the robot's own body.
# Tested by hand on 2026-12-05: a full turn with the lens 94 mm from the base axis clears; at 58 mm it hit. Limit =
# 94 mm + 10 mm margin.
LENS_MIN = 0.104
def lens_closest(q, roll_lo=-93.3, roll_hi=95.4):
    """Closest the camera lens gets to the base axis (m) while the wrist turns through its range at pose q."""
    return min(float(np.hypot(*cam_pose({**q, "wrist_roll": kin.ticks_to_rad("wrist_roll", units_to_ticks("wrist_roll", u))})[:2, 3])) for u in np.arange(roll_lo, roll_hi + 1, 2.0))

def path_low_point(q0, q1, n=30):
    return min(geom({j: q0[j] + s * (q1[j] - q0[j]) for j in JOINTS})[2][2] for s in np.linspace(0, 1, n))

def small(full):
    """The 640x480 image the pipeline works on, from a 1920x1080 frame: its centre 1440x1080, scaled by 1/2.25.
    Measured against the camera's own 640x480 mode: same geometry (within 1 px), colours and sharpness."""
    import cv2
    return cv2.resize(full[:, 240:1680], (640, 480), interpolation=cv2.INTER_LINEAR)

class WristCam:
    """The wrist camera at 1920x1080, 30 frames/s (Media Foundation, MJPG). read() gives the 640x480 image and keeps
    the full frame in .full. A thread keeps only the newest frame, so read() never returns a stale one."""
    def __init__(self, index=5):
        import cv2, threading
        self.cap = cv2.VideoCapture(index, cv2.CAP_MSMF); self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(3, 1920); self.cap.set(4, 1080); self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cv = threading.Condition(); self.n = 0; self.seen = 0; self.latest = None; self.full = None; self.alive = True
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()
    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok or f is None or f.shape[:2] != (1080, 1920): time.sleep(0.01); continue
            with self.cv: self.latest = f; self.n += 1; self.cv.notify_all()
    def read(self, timeout=1.0):
        with self.cv:
            if not self.cv.wait_for(lambda: self.n > self.seen, timeout): return False, None
            self.seen = self.n; self.full = self.latest
        return True, small(self.full)
    def release(self):
        self.alive = False; self.th.join(1.0); self.cap.release()

def open_camera(index=5):
    for _ in range(4):
        cap = WristCam(index)
        if sum(cap.read()[0] for _ in range(15)) >= 10: return cap
        cap.release(); time.sleep(1.0)
    sys.exit("the wrist camera gives no frames; not moving")
