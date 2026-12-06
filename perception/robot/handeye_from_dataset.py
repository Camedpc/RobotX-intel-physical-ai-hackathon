"""Camera mount on the gripper (T_gripper_camera) from the 360 dataset: joint readings + fitted brick poses.
Uses: the roll axis seen by the camera (wrist_orbit), the table's up direction seen through the brick, and the
brick's height above the table."""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
w = Path(sys.argv[1]); repo = Path(sys.argv[2]); run = sys.argv[3]; out = sys.argv[4]
sys.path.insert(0, str(repo / "src/visual_servo")); sys.path.insert(0, str(w / "perception/src"))
from so101_kin import SO101Kinematics, JOINTS
from perception.inspect360.model import FACE_NORMALS, BRICK
from perception.inspect360.orbit import wrist_orbit
kin = SO101Kinematics(); orb = wrist_orbit()
def q_of(u):
    return kin.q_from_ticks({j: kin.calib[j]["range_min"] + (u[i] + 100) / 200 * (kin.calib[j]["range_max"] - kin.calib[j]["range_min"]) for i, j in enumerate(JOINTS)})
df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(w / "datasets/inspect_360/lerobot_dataset/data/*/*.parquet")))])
obs = []   # (ep, T_bg, up_cam, t_cam[m], h[m])
for f in sorted(glob.glob(str(w / f"outputs/inspect360/{run}/episode_*.jsonl"))):
    ep = int(Path(f).stem.split("_")[1])
    s = np.stack(df[df.episode_index == ep].sort_values("frame_index")["observation.state"].values)
    for l in map(json.loads, open(f)):
        if not l["seen"] or (l["overlap"] or 0) < 0.9: continue
        top = [x["name"] for x in l["faces"] if x["role"] == "dessus"][0]
        n = np.array(FACE_NORMALS[top], float)
        h = (BRICK.height if top in ("studs", "hollow") else BRICK.width) / 2 / 1000
        u = s[l["frame"]].copy(); u[4] = l["roll"]
        obs.append((ep, kin.chain.fk(q_of(u)), np.array(l["R"]) @ n, np.array(l["centre_mm"]) / 1000, h))
print(len(obs), "frames")
# rotation: axis_cam -> -z_gripper, up_cam -> up_gripper (Kabsch)
A = [orb.axis] * len(obs) + [o[2] for o in obs]
B = [np.array([0, 0, -1.0])] * len(obs) + [o[1][:3, :3].T @ np.array([0, 0, 1.0]) for o in obs]
H = np.array(A).T @ np.array(B)
U, _, Vt = np.linalg.svd(H); D = np.diag([1, 1, np.linalg.det(Vt.T @ U.T)])
R = Vt.T @ D @ U.T
ang = [np.degrees(np.arccos(np.clip((R @ a) @ b, -1, 1))) for a, b in zip(A[len(obs):], B[len(obs):])]
print("up-direction residual deg: median %.1f p90 %.1f ; axis residual %.2f" % (np.median(ang), np.percentile(ang, 90), np.degrees(np.arccos((R @ orb.axis) @ B[0]))))
# translation: axis point on the gripper z axis, then height of the brick above the table
t = -(R @ (orb.point / 1000)); t[2] = 0
tz = [(o[4] - (o[1][:3, :3] @ (R @ o[3] + t) + o[1][:3, 3])[2]) / o[1][2, 2] for o in obs]
t[2] = np.median(tz)
print("t_z spread mm: p10 %.1f median %.1f p90 %.1f" % tuple(np.percentile(tz, [10, 50, 90]) * 1000))
T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
np.set_printoptions(precision=4, suppress=True); print(T)
print("sim mount for comparison:\n", np.array([[-1,0,0,0],[0,.8419,.53963,-.055],[0,.53963,-.8419,-.045],[0,0,0,1]]))
# validation: the brick must not move in the base frame during a sweep
for ep in sorted({o[0] for o in obs}):
    P = np.array([(o[1] @ T @ np.r_[o[3], 1])[:3] for o in obs if o[0] == ep]) * 1000
    print(f"ep{ep} brick in base mm: median {np.round(np.median(P, 0), 1)} std {np.round(P.std(0), 1)}")
json.dump({"T_gripper_camera": {"matrix": T.tolist()}, "method": "360 dataset (roll axis + table normal + brick height)"}, open(out, "w"), indent=1)
