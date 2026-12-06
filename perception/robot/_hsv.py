import sys, cv2, numpy as np, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from wrist_finder import neutral_table
d = Path(sys.argv[1]); f = cv2.imread(str(d / "raw.jpg")); q = json.load(open(d / "q.json")); T = cam_pose(q)
n = neutral_table(f.copy()); hsv = cv2.cvtColor(n, cv2.COLOR_BGR2HSV)
for name, (x, y) in dict(plate1=(300, 300), plate2=(480, 60), plate_rim=(200, 250), table=(60, 100), white_rim=(100, 400), jaw=(250, 400)).items(): print(name, hsv[y-4:y+5, x-4:x+5].reshape(-1, 3).mean(0).round())
m = cv2.inRange(hsv, (118, 25, 90), (150, 140, 255)); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); c = max(cs, key=cv2.contourArea); hull = cv2.convexHull(c).reshape(-1, 2).astype(float)
P = to_table(T, hull, 0.005)[:, :2] * 1000; print("hull pts", len(P), "x", P[:, 0].min().round(), P[:, 0].max().round(), "y", P[:, 1].min().round(), P[:, 1].max().round())
A = np.c_[2 * P, np.ones(len(P))]; s = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]; print("circle centre", s[:2].round(1), "radius", np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2).round(1))
o = f.copy(); cv2.polylines(o, [hull.astype(np.int32)], True, (0, 255, 0), 2); cv2.imwrite(str(d / "plate.jpg"), o); cv2.imwrite(str(d / "plate_mask.png"), m)
