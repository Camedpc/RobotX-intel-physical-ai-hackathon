"""Exploration: optionally aim the search view at a table point (mm), then save what the wrist camera sees."""
import sys, cv2, numpy as np, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from wrist_finder import WristFinder, draw, neutral_table
from park import REST, REF, trunk
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
arm = Arm(); q = arm.q()
if len(sys.argv) > 2 and sys.argv[2] == "px":      # aim at what is at this pixel now
    p = to_table(cam_pose(q), np.array([float(sys.argv[3]), float(sys.argv[4])]), 0.0)[0]; print("pixel is table mm", np.round(p * 1000)); aim = p[:2]
elif len(sys.argv) > 2: aim = np.array([float(sys.argv[2]), float(sys.argv[3])]) / 1000
else: aim = None
if aim is not None:
    dist = float(sys.argv[5]) if len(sys.argv) > 5 else 0.20; tilt = float(sys.argv[6]) if len(sys.argv) > 6 else 11.6
    qq, e, t = ik_axis(np.r_[aim, 0.012], dist, tilt, [q, REST, REF]); print(f"ik err {e:.1f} mm tilt {t:.1f}, camera-trunk {trunk(qq)*1000:.0f} mm, low point {path_low_point(q, qq)*1000:.0f}")
    if e > 5 or trunk(qq) < 0.09 or path_low_point(q, qq) < 0.06: sys.exit("not moving")
    arm.move(qq, 35.0, settle=1.0, lag=230)
t = arm.read(); q = arm.q(); o, a, tcp = geom(q)
print("units", {j: round(ticks_to_units(j, t[j]), 1) for j in JOINTS}, "grip", t["gripper"]); print(f"fingertips {np.round(tcp*1000)} mm, tilt {tilt_of(q):.1f}")
cap = open_camera()
for _ in range(8): ok, f = cap.read()
cv2.imwrite(str(out / "raw.jpg"), f); json.dump(q, open(out / "q.json", "w"))
T = cam_pose(q); d = cam_depth(T); fd = WristFinder(); c = fd.find(f.copy(), d)
print("depth", d)
for x in c: print(x.kind, "hue", round(x.hue), "rel", round(x.rel_size, 2), "cut", x.cut, "px", np.round(x.centre), "table mm", np.round(to_table(T, x.centre)[0][:2]*1000))
cv2.imwrite(str(out / "det.jpg"), draw(f, c)); cap.release()
