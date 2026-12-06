r"""Play a simulated method (traj/methods/NAME.py) on the real arm and record it, or only check it for this brick.

    python run_method.py NAME OUT --from PLACE_DIR        check only: plan for the brick found by inspect_brick, print its marks
    python run_method.py NAME OUT --from PLACE_DIR --go   run it and record OUT/sweep_wrist.mp4, sweep_1080.mp4, sweep_states.npy, plan.json

Refuses to move if the plan has one frame that is not safe in the model, or if the straight way from the arm's present
pose to the start is not clear. While moving it stops and holds on: the STOP file (emergency button), the camera closer
than LENS_MIN - 4 mm to the base axis (from the joint readings), a joint more than 300 ticks from its command.
"""
import argparse, builtins, json, queue, sys, threading, time
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import importlib
from common import JOINTS, LENS_MIN, brick, evaluate, good, look
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("out"); ap.add_argument("--from", dest="src"); ap.add_argument("--brick", type=float, nargs=2); ap.add_argument("--go", action="store_true"); ap.add_argument("--park", action="store_true", help="after the turn, bring the arm back to its rest position (park.py)")
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
xy = np.array(a.brick if a.brick else json.load(open(Path(a.src) / "log.json"))["brick_mm"][:2]) / 1000; p = brick(xy)
t0 = time.time(); fr = importlib.import_module("methods." + a.name).plan((float(xy[0]), float(xy[1]))); dt = time.time() - t0
if fr is None: sys.exit(f"{a.name}: no path for a brick at x {xy[0]*1000:.0f} y {xy[1]*1000:.0f} mm")
m = evaluate(fr, xy, detail=True); total = fr[-1]["t"]
json.dump(dict(m, method=a.name, brick_mm=(p * 1000).round(1).tolist(), plan_s=round(dt, 2), total_s=total), open(out / "plan.json", "w"), separators=(",", ":"))
print(f"{a.name} for a brick at x {xy[0]*1000:.0f} y {xy[1]*1000:.0f} mm: {total:.1f} s, planned in {dt:.2f} s | frames not safe {m['unsafe']}, brick hidden {m['unseen']} of {m['frames']} | "
      f"walls {m['wall_worst']:.0f} deg at worst, {m['wall_median']:.0f} median | camera {m['lens_min_mm']} mm from the base axis at the closest (limit {LENS_MIN*1000:.0f}) | fastest joint {m['max_joint_speed']:.0f} deg/s")
if m["unsafe"] or m["out_of_limits"]: sys.exit("the plan has frames that are not safe in the model; not moving")
if not a.go: sys.exit("check only (add --go to run it)")

from armlib import Arm, STOPF, cam_pose, kin, open_camera, publish, ticks_to_units
SAG = HERE.parent / "sag.json"; bias = json.load(open(SAG)) if SAG.exists() else {j: 0.0 for j in JOINTS}
T = np.array([f["t"] for f in fr]); Qs = np.array([[f["q"][j] for j in JOINTS] for f in fr])
at = lambda t: {j: float(np.interp(t, T, Qs[:, k])) for k, j in enumerate(JOINTS)}
arm = getattr(builtins, "_scan_arm", None) or Arm(); cap = getattr(builtins, "_scan_cap", None) or open_camera(); q0 = arm.q()   # an arm and a camera already open (inspect_brick.py --then) are used as they are
# The turn is played from whichever end the wrist is nearer to: the same poses, backwards. No empty turn of the wrist first.
rev = abs(q0["wrist_roll"] - Qs[-1, 4]) < abs(q0["wrist_roll"] - Qs[0, 4]); fwd = at; at = (lambda t: fwd(total - t)) if rev else fwd; start = at(0.0)
print(f"wrist at {np.degrees(q0['wrist_roll']):.0f} deg: the turn is played {'backwards' if rev else 'forwards'}")
for s in np.linspace(0, 1, 40):
    if not good(look({j: q0[j] + s * (start[j] - q0[j]) for j in JOINTS}, p))[0]: sys.exit("the way from here to the start is not clear in the model. Place the wrist above the brick first (inspect_brick.py OUT --go --no-sweep).")
arm.move({j: start[j] + bias.get(j, 0.0) for j in JOINTS}, 60.0, settle=0.3)
Q = queue.Queue(maxsize=300); rows = []
def writer():
    mk = lambda n, sz: cv2.VideoWriter(str(out / n), cv2.VideoWriter_fourcc(*"mp4v"), 30, sz)
    w1, w3 = mk("sweep_1080.mp4", (1920, 1080)), mk("sweep_wrist.mp4", (640, 480))
    while (item := Q.get()) is not None: w1.write(item[0]); w3.write(item[1])
    w1.release(); w3.release()
wt = threading.Thread(target=writer); wt.start(); closest = [9.0]; lag = [0]; t0 = time.time(); why = ""
try:
    while True:
        t = min(time.time() - t0, total); q = at(t); cmd = {j: kin.rad_to_ticks(j, q[j] + bias.get(j, 0.0)) for j in JOINTS}; arm.write(cmd); now = arm.read()
        if STOPF.exists(): arm.write(now); why = "EMERGENCY STOP pressed. Holding."; break
        c = cam_pose(kin.q_from_ticks(now))[:3, 3]; d = float(np.hypot(c[0], c[1])); closest[0] = min(closest[0], d); lag[0] = max(lag[0], max(abs(now[j] - cmd[j]) for j in JOINTS))
        if d < LENS_MIN - 0.004: arm.write(now); why = f"STOP: camera {d*1000:.0f} mm from the base axis (limit {LENS_MIN*1000:.0f}). Holding."; break
        if lag[0] > 300: arm.write(now); why = "STOP: a joint is far from its command (blocked?). Holding."; break
        ok, f = cap.read()
        if ok: Q.put((cap.full, f)); rows.append([time.time(), total - t if rev else t] + [ticks_to_units(j, now[j]) for j in JOINTS] + [(now["gripper"] - 2047) / 14.92] + [float(kin.q_from_ticks(now)[j]) for j in JOINTS]); publish(f, f"{a.name}: {t:.1f} / {total:.1f} s")
        if t >= total: break
finally:
    Q.put(None); wt.join(); cap.release(); np.save(out / "sweep_states.npy", np.array(rows))
print(f"{len(rows)} frames recorded in {out} ({time.time() - t0:.1f} s); camera came {closest[0]*1000:.0f} mm from the base axis at the closest, from the joint readings (limit {LENS_MIN*1000:.0f}); largest gap between a joint and its command {lag[0] / 4096 * 360:.0f} deg")
if why: sys.exit(why)
if a.park:
    from park import park; park(arm)
