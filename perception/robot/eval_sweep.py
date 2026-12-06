"""Run the faces/edges tracker of the 360 dataset on a recorded sweep and write a contact sheet."""
import sys
from pathlib import Path
import cv2, numpy as np
W, run = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, W + "/perception/src")
from perception.inspect360 import Camera, track_episode
from perception.inspect360.render import draw
rows = np.load(run / "sweep_states.npy"); states = rows[:, 1:7].astype(np.float32)
dt = np.diff(rows[:, 0]); print(f"{len(rows)} frames, {1/np.median(dt):.1f} Hz (worst gap {dt.max()*1000:.0f} ms), roll {states[:,4].min():.1f}..{states[:,4].max():.1f}, other joints drift {np.ptp(states[:, :4], 0).round(1)}")
results, fit = track_episode(str(run / "sweep_wrist.mp4"), states, Camera.wrist_640x480(), verbose=True)
if not results: sys.exit("tracker: no rotation phase or no brick")
iou = np.array([r.iou for r in results if r.seen])
print(f"frames {len(results)} seen {len(iou)} | outline error {fit.cost:.2f} px | overlap median {np.median(iou):.3f} worst tenth {np.percentile(iou, 10):.3f} | lag {fit.lag} | depth {fit.t0[2]:.0f} mm | axis {np.round(fit.axis, 3)} k {np.degrees(fit.k):.2f} deg/unit")
print("roles", {k: v for k, v in results[0].roles.items() if v != "cote"})
cap = cv2.VideoCapture(str(run / "sweep_wrist.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, results[0].frame)
pick = set(np.linspace(0, len(results) - 1, 12).astype(int).tolist()); tiles = []
for n, r in enumerate(results):
    ok, f = cap.read()
    if ok and n in pick: tiles.append(draw(f, r))
cv2.imwrite(str(run / "sheet.jpg"), cv2.resize(np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4, 8)]), None, fx=0.5, fy=0.5))
