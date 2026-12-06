"""Run the edges / corners / faces tracker of the 360 dataset on a recorded inspection turn and write an overlay video.

    python faces_video.py RUN_DIR        (needs RUN_DIR/sweep_wrist.mp4 and sweep_states.npy; writes faces.mp4, faces_sheet.jpg)
"""
import sys, time
from pathlib import Path
import cv2, numpy as np
run = Path(sys.argv[1]); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from perception.inspect360 import Camera, track_episode
from perception.inspect360.render import draw
rows = np.load(run / "sweep_states.npy"); states = rows[:, 1:7].astype(np.float32); fps = (len(rows) - 1) / (rows[-1, 0] - rows[0, 0])
t0 = time.time(); results, fit = track_episode(str(run / "sweep_wrist.mp4"), states, Camera.wrist_640x480())
if not results: sys.exit("tracker: no rotation phase or no brick")
iou = np.array([r.iou for r in results if r.seen])
print(f"{len(results)} frames tracked in {time.time() - t0:.0f} s | outline error {fit.cost:.2f} px | overlap median {np.median(iou):.3f}, worst tenth {np.percentile(iou, 10):.3f} | "
      f"brick {fit.t0[2]:.0f} mm from the camera | lag {fit.lag} frames")
print("faces:", {k: v for k, v in results[0].roles.items() if v != "cote"})
seen = {}
for r in results:
    for f in r.visible_faces: seen[f] = seen.get(f, 0) + 1
print("frames in which each face is turned to the camera:", dict(sorted(seen.items())))
cap = cv2.VideoCapture(str(run / "sweep_wrist.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, results[0].frame)
vw = cv2.VideoWriter(str(run / "faces.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480)); tiles = []
pick = set(np.linspace(0, len(results) - 1, 12).astype(int).tolist())
for n, r in enumerate(results):
    ok, f = cap.read()
    if not ok: break
    img = draw(f, r); vw.write(img)
    if n in pick: tiles.append(cv2.resize(img, None, fx=0.6, fy=0.6))
vw.release(); cv2.imwrite(str(run / "faces_sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4, 8)]))
