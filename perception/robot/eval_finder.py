"""Check the wrist brick finder on the "360 inspecting" episodes (16-26): every 5th frame of the whole episode,
approach and retreat included. During the rotation the tracker's fitted brick is the reference."""
import glob, json, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd
W = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
here = Path(__file__).parent
sys.path.insert(0, str(W / "perception/src")); sys.path.insert(0, str(here)); sys.path.insert(0, str(here / "kin/src/visual_servo"))
from so101_kin import SO101Kinematics, JOINTS
from wrist_finder import WristFinder, draw
T_gc = np.array(json.load(open(here / "handeye.json"))["T_gripper_camera"]["matrix"]); kin = SO101Kinematics(T_gripper_camera=T_gc)
def cam_depth(u):
    tk = {j: kin.calib[j]["range_min"] + (u[i] + 100) / 200 * (kin.calib[j]["range_max"] - kin.calib[j]["range_min"]) for i, j in enumerate(JOINTS)}
    T = kin.chain.fk(kin.q_from_ticks(tk)) @ T_gc
    return float(np.clip((T[2, 3] - 0.01) / -T[2, 2], 0.05, 0.6)) if T[2, 2] < -0.3 else None
df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(W / "datasets/inspect_360/lerobot_dataset/data/*/*.parquet")))])
times, tot = [], {}
for v in sorted(glob.glob(str(W / "datasets/inspect_360/videos_per_episode/episode_*/episode_*_wrist.mp4"))):
    ep = int(Path(v).stem.split("_")[1])
    s = np.stack(df[df.episode_index == ep].sort_values("frame_index")["observation.state"].values)
    ref = {l["frame"]: np.mean(l["corners"], 0) for l in map(json.loads, open(W / f"outputs/inspect360/run3/episode_{ep:03d}.jsonl")) if l["seen"]}
    cap = cv2.VideoCapture(v); fd = WristFinder(); n = hit = wrong = miss = app = app_found = 0; tiles = []; i = -1
    while True:
        ok, f = cap.read(); i += 1
        if not ok: break
        if i % 5 or i >= len(s): continue
        d = cam_depth(s[i]); t0 = time.perf_counter(); c = fd.find(f, d); times.append(time.perf_counter() - t0)
        fd.release(); tg = fd.pick(c)
        if i in ref:
            n += 1
            if tg is None: miss += 1
            elif np.hypot(*(tg.centre - ref[i])) < 20: hit += 1
            else: wrong += 1
        elif d is not None:
            app += 1; app_found += tg is not None
        if i % 40 == 0: tiles.append(cv2.resize(cv2.putText(draw(f, c, tg), f"ep{ep} f{i} d={0 if d is None else d*1000:.0f}mm", (5, 470), 0, 0.6, (0, 255, 255), 2), None, fx=0.5, fy=0.5))
    hues = sorted({round(x.hue) for x in c})
    print(f"ep{ep}: rotation frames {n}: right {hit} wrong {wrong} none {miss} | other frames looking at the table {app}: a cube found in {app_found}")
    tot[ep] = (n, hit, wrong, miss)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
    cv2.imwrite(str(out / f"finder_ep{ep}.jpg"), np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))
a = np.array(list(tot.values())).sum(0)
print(f"ALL rotation frames {a[0]}: right {a[1]} ({100*a[1]/a[0]:.1f}%) wrong {a[2]} none {a[3]} | detector time median {1000*np.median(times):.1f} ms, p95 {1000*np.percentile(times, 95):.1f} ms")
