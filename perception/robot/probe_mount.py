"""Measure how the camera sits around the wrist-roll axis: look at the still brick from a few nearby arm poses
and find the mount (angle about the axis, offset along it) for which the brick does not move in the base frame."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
S, W = sys.argv[1], sys.argv[2]
sys.path.insert(0, S + "/repo/src/visual_servo"); sys.path.insert(0, W + "/perception/src"); sys.path.insert(0, S)
import scservo_sdk as scs
from so101_kin import SO101Kinematics, JOINTS
from perception.inspect360 import Camera
from perception.inspect360.model import BRICK
from perception.inspect360.orbit import Outline, single_frame_poses, wrist_orbit
from findbrick import find_brick
kin = SO101Kinematics(); cam = Camera.wrist_640x480(); orb = wrist_orbit(); COLOUR = (-1, -33)
T0 = np.array(json.load(open(S + "/handeye_dataset.json"))["T_gripper_camera"]["matrix"])
ph = scs.PortHandler("COM3"); pk = scs.PacketHandler(0); assert ph.openPort() and ph.setBaudRate(1_000_000)
def read():
    o = {}
    for i, j in enumerate(JOINTS, 1):
        for _ in range(5):
            try: v, r, _e = pk.read2ByteTxRx(ph, i, 56)
            except IndexError: r = -1
            if r == 0: break
            ph.clearPort()
        assert r == 0; o[j] = v
    return o
def goto(goal, speed=120.0):   # ticks/s
    start = read(); T = max(max(abs(goal[j] - start[j]) for j in JOINTS) / speed, 0.3); t0 = time.time()
    while True:
        s = min((time.time() - t0) / T, 1.0)
        for i, j in enumerate(JOINTS, 1):
            c = kin.calib[j]; v = start[j] + s * (goal[j] - start[j])
            pk.write2ByteTxRx(ph, i, 42, int(round(min(max(v, c["range_min"]), c["range_max"]))))
        if s >= 1: break
        time.sleep(0.02)
    time.sleep(0.8)
cap = cv2.VideoCapture(5, cv2.CAP_DSHOW); cap.set(3, 640); cap.set(4, 480)
home = read(); obs = []
def upt(j): c = kin.calib[j]; return (c["range_max"] - c["range_min"]) / 200     # ticks per unit
offsets = [dict(), dict(shoulder_pan=-4), dict(shoulder_pan=-8), dict(shoulder_pan=3), dict(shoulder_lift=-3, elbow_flex=3),
           dict(shoulder_lift=3, elbow_flex=-3), dict(wrist_flex=-3), dict(wrist_roll=-15), dict(wrist_roll=15),
           dict(shoulder_pan=-6, wrist_roll=-20), dict(shoulder_pan=-6, wrist_roll=20), dict(shoulder_pan=-5, wrist_flex=-3)]
try:
    for n, off in enumerate(offsets):
        goto({j: home[j] + off.get(j, 0) * upt(j) for j in JOINTS})
        for _ in range(8): ok, f = cap.read()
        t = read(); bl = find_brick(f, COLOUR); cv2.imwrite(f"{S}/probe_{n}.jpg", f)
        if bl is None or bl.cut: print(n, off, "brick not fully in view"); continue
        depth = cam.fx * np.sqrt(BRICK.width * (BRICK.width + BRICK.height) / 1.3 / bl.area); c = cam.normalise(bl.centre[None])[0]
        rms, x = single_frame_poses(cam, Outline(0.0, bl), np.array([c[0] * depth, c[1] * depth, depth]), n_starts=12)[0]
        obs.append((t, x[3:] / 1000)); print(n, off, "brick in camera mm", np.round(x[3:], 1), f"fit {rms:.1f} px")
finally:
    goto(home); cap.release()
axis_g = np.array([0, 0, 1.0])
def mount(p):
    T = T0.copy(); Rz = Rotation.from_rotvec(axis_g * p[0]).as_matrix()
    T[:3, :3] = Rz @ T0[:3, :3]; T[:3, 3] = Rz @ T0[:3, 3]; T[2, 3] += p[1]; return T
def pts(p): return np.array([(kin.chain.fk(kin.q_from_ticks(t)) @ mount(p) @ np.r_[c, 1])[:3] for t, c in obs])
best = min((least_squares(lambda p: (pts(p) - pts(p).mean(0)).ravel(), [a, 0.0]) for a in np.radians([0, 90, 180, 270])), key=lambda s: s.cost)
P = pts(best.x) * 1000
print(f"{len(obs)} views. camera turned {np.degrees(best.x[0]) % 360:.1f} deg about the roll axis and shifted {best.x[1]*1000:.1f} mm along it, relative to the dataset estimate")
print("brick in base mm:", np.round(P.mean(0), 1), "spread (std)", np.round(P.std(0), 1), " | before correction spread", np.round((pts([0, 0]) * 1000).std(0), 1))
json.dump({"T_gripper_camera": {"matrix": mount(best.x).tolist()}, "method": "dataset roll axis + live probe on the arm"}, open(S + "/handeye_probe.json", "w"), indent=1)
json.dump([[t, c.tolist()] for t, c in obs], open(S + "/probe_obs.json", "w"))
