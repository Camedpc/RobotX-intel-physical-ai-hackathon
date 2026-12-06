"""Contact sheet of a try_paths.py recording: N frames spread over the recorded frames, with the move each belongs to.
    python path_sheet.py RUN_DIR [N=16]   -> RUN_DIR/sheet.jpg"""
import json, sys
from pathlib import Path
import cv2, numpy as np
run = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
rows = np.load(run / "sweep_states.npy"); legs = json.load(open(run / "plan.json"))["legs"]; pick = set(np.linspace(0, len(rows) - 1, n).astype(int).tolist())
cap = cv2.VideoCapture(str(run / "sweep_wrist.mp4")); tiles = []
for i in range(len(rows)):
    ok, f = cap.read()
    if not ok: break
    if i in pick:
        f = cv2.resize(f, (320, 240)); cv2.rectangle(f, (0, 0), (320, 18), (30, 30, 30), -1)
        cv2.putText(f, f"{i}: {legs[int(rows[i, -1])][0].strip()}", (4, 13), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(f)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(run / "sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])); print(run / "sheet.jpg", len(rows), "frames")
