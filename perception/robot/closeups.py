"""Full-resolution close-ups of the brick, 12 frames spread over a scan's turn:  python closeups.py SCAN_DIR"""
import cv2, numpy as np, sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from wrist_finder import WristFinder
d = sys.argv[1] + "/"
if not os.path.exists(d + "sweep_1080.mp4"): sys.exit(0)
cap = cv2.VideoCapture(d + "sweep_1080.mp4"); n = int(cap.get(7)); fd = WristFinder(); tiles = []
for i in np.linspace(0, n - 2, 12).astype(int):
    cap.set(1, int(i)); f = cap.read()[1]; s = cv2.resize(f[:, 240:1680], (640, 480)); t = fd.pick(fd.find(s, 0.15))
    cx, cy = (240 + int(t.centre[0] * 2.25), int(t.centre[1] * 2.25)) if t is not None else (1043, 506); cx = min(max(cx, 200), 1720); cy = min(max(cy, 200), 880)
    tiles.append(cv2.putText(f[cy - 200:cy + 200, cx - 200:cx + 200].copy(), f"{i}", (6, 22), 0, 0.6, (0, 255, 255), 2))
cv2.imwrite(d + "closeup_1080.jpg", np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:])]))
