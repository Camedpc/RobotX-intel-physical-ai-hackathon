"""Run the brick finder on a recorded scan and write an annotated video.

Every brick seen is placed on the table in the robot's frame (joint readings + camera mount + pixel). The target is
the brick nearest to the "centre": where the blue 2x2 brick lies, found from the scan itself.
"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
here = Path(__file__).parent; run = Path(sys.argv[1])
sys.path.insert(0, str(here / "kin/src/visual_servo")); sys.path.insert(0, str(here.parents[0] / "src")); sys.path.insert(0, str(here))
from so101_kin import SO101Kinematics, JOINTS
from perception.inspect360 import Camera
from perception.tracking.colour import hue_distance
from wrist_finder import WristFinder
T_gc = np.array(json.load(open(here / "handeye.json"))["T_gripper_camera"]["matrix"]); kin = SO101Kinematics(T_gripper_camera=T_gc)
cam = Camera.wrist_640x480(); BRICK_Z, BLUE, LAG, GATE = 0.010, 104.0, 1.5, 35.0   # GATE: mm from the centre within which a brick is the centre brick
rows = np.load(run / "scan_ticks.npy"); n = len(rows); fps = (n - 1) / (rows[-1, 0] - rows[0, 0])
idx = np.arange(n); ticks = np.stack([np.interp(idx - LAG, idx, rows[:, 1 + k]) for k in range(5)], 1)   # the image is ~1.5 frames late
def cam_pose(i): return kin.chain.fk(kin.q_from_ticks(dict(zip(JOINTS, ticks[i])))) @ T_gc
def to_table(T, px):
    """Pixels -> points on the plane at brick-centre height, robot frame (m)."""
    r = np.c_[cam.normalise(np.atleast_2d(px)), np.ones(len(np.atleast_2d(px)))] @ T[:3, :3].T
    return T[:3, 3] + r * ((BRICK_Z - T[2, 3]) / r[:, 2])[:, None]
def to_pixel(T, p):
    c = np.linalg.inv(T) @ np.r_[p, 1]
    return cam.project(c[None, :3])[0] if c[2] > 0.02 else None
cap = cv2.VideoCapture(str(run / "scan_wrist.mp4")); fd = WristFinder(); frames = []
for i in range(n):
    ok, f = cap.read()
    if not ok: break
    T = cam_pose(i); depth = float(np.clip((T[2, 3] - BRICK_Z) / -T[2, 2], 0.05, 0.6))
    t0 = time.perf_counter(); cands = fd.find(f, depth); ms = 1000 * (time.perf_counter() - t0)
    pos = to_table(T, np.array([c.centre for c in cands])) if cands else np.zeros((0, 3))
    right = [to_table(T, c.hull)[:, 1].min() for c in cands]      # each thing's right-hand edge (robot frame: right = -y)
    frames.append((f, T, depth, cands, pos, ms, right))
# the centre: the blue brick that the arm was above when the scan started
start = np.array([float(sys.argv[2]), float(sys.argv[3]), BRICK_Z]) / [1000, 1000, 1] if len(sys.argv) > 3 else to_table(frames[0][1], np.array([[361.0, 242.0]]))[0]   # rough place of the centre brick (mm), refined below
blue = np.array([np.r_[p, r] for _, _, _, cs, ps, _, rs in frames for c, p, r in zip(cs, ps, rs)
                 if c.kind == "cube" and not c.cut and hue_distance(c.hue, BLUE) < 12 and 0.5 < c.rel_size < 2.0 and np.linalg.norm(p[:2] - start[:2]) < 0.05])
centre = np.median(blue[:, :3], 0); edge = float(np.median(blue[:, 3]))     # edge: the centre brick's right-hand side
print(f"bricks to the right of y = {edge*1000:.0f} mm (the centre brick's right edge) are ignored")
print(f"centre (blue brick): x {centre[0]*1000:.0f} y {centre[1]*1000:.0f} mm from {len(blue)} sightings, spread {np.round(blue.std(0)[:2]*1000, 1)} mm")
vw = cv2.VideoWriter(str(run / "scan_detect.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
stats = dict(frames=0, target=0, blue=0, none=0, other=0, ncubes=[], dist=[], ms=[])
stats["ignored"] = 0
for i, (f, T, depth, cands, pos, ms, _) in enumerate(frames):
    img = f.copy(); allc = [(c, p) for c, p in zip(cands, pos) if c.kind == "cube"]
    cubes = [(c, p) for c, p in allc if p[1] >= edge]; out_ids = {id(c) for c, p in allc if p[1] < edge}; stats["ignored"] += len(out_ids)
    ends = [to_pixel(T, np.array([x, edge, BRICK_Z])) for x in (0.05, 0.45)]
    if all(e is not None for e in ends) and np.abs(np.array(ends)).max() < 5000:
        cv2.line(img, tuple(np.round(ends[0]).astype(int).tolist()), tuple(np.round(ends[1]).astype(int).tolist()), (0, 0, 255), 1)
    tgt = min(cubes, key=lambda cp: np.linalg.norm(cp[1][:2] - centre[:2]), default=None)
    for c, p in zip(cands, pos):
        plate = c.kind == "plate"
        if id(c) in out_ids:
            cv2.polylines(img, [c.hull.astype(np.int32)], True, (150, 150, 150), 2); cv2.putText(img, "ignored (right)", tuple((c.centre + (-45, 0)).astype(int)), 0, 0.45, (60, 60, 60), 1); continue
        cv2.polylines(img, [c.hull.astype(np.int32)], True, (255, 0, 255) if plate else (0, 200, 0), 1 if plate else 2)
        if not plate:
            cv2.putText(img, f"{np.linalg.norm(p[:2] - centre[:2])*1000:.0f} mm", tuple((c.centre + (-22, -8)).astype(int)), 0, 0.5, (0, 255, 0), 1)
        else:
            cv2.putText(img, "plate", tuple(c.centre.astype(int)), 0, 0.5, (255, 0, 255), 1)
    cp = to_pixel(T, centre)
    if cp is not None: cv2.circle(img, tuple(cp.astype(int)), 6, (0, 0, 255), -1)
    stats["frames"] += 1; stats["ncubes"].append(len(cubes)); stats["ms"].append(ms)
    if tgt is None: stats["none"] += 1; label = "no brick in view"
    else:
        c, p = tgt; d = np.linalg.norm(p[:2] - centre[:2]) * 1000; stats["target"] += 1; stats["dist"].append(d)
        is_it = d < GATE; stats["blue" if is_it else "other"] += 1
        if is_it:
            cv2.polylines(img, [c.hull.astype(np.int32)], True, (0, 255, 255), 4)
            cv2.drawMarker(img, tuple(c.centre.astype(int)), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
            label = f"TARGET x {p[0]*1000:.0f} y {p[1]*1000:.0f} mm ({d:.0f} mm from centre)"
        else:
            label = f"centre brick not seen (nearest thing is {d:.0f} mm away: ignored)"
    for k, txt in enumerate([f"frame {i}  camera {depth*1000:.0f} mm from table  {len(cubes)} brick(s)  {ms:.0f} ms", label]):
        cv2.rectangle(img, (0, 20 * k), (640, 20 * k + 22), (40, 40, 40), -1); cv2.putText(img, txt, (8, 16 + 20 * k), 0, 0.5, (255, 255, 255), 1)
    vw.write(img)
    if i % max(1, len(frames) // 16) == 0: cv2.imwrite(str(run / f"shot_{i:03d}.jpg"), img)
vw.release()
d = np.array(stats["dist"]); nc = np.array(stats["ncubes"])
print(f"{stats['frames']} frames at {fps:.1f} fps | target is the centre brick in {stats['blue']}, not seen (other things ignored) in {stats['other']}, nothing in {stats['none']}")
print(f"brick sightings ignored because right of the line: {stats['ignored']}")
print(f"bricks in view per frame: max {nc.max()}, frames with 2 or more: {(nc >= 2).sum()} | centre brick position error: median {np.median(d[d < GATE]):.1f} mm, worst {d[d < GATE].max():.1f} mm | finder {np.median(stats['ms']):.0f} ms per frame")
