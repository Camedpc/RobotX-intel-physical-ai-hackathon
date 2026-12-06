"""Brick outline when its colour is known: pixels far along the brick's colour direction (Lab a, b)."""
import cv2, numpy as np
from perception.inspect360.segment import Blob, _centroid

def find_brick(frame, colour, near=None, thr=14.0):
    h, w = frame.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    a -= np.median(a); b -= np.median(b)
    c = np.asarray(colour, float); c = c / np.linalg.norm(c)
    along, across = a * c[0] + b * c[1], a * c[1] - b * c[0]
    m = ((along > thr) & (np.abs(across) < 0.8 * along)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    best, score = None, -1e9
    for i in range(1, n):
        area = stats[i][4]
        if area < 300 or area > 60000: continue
        s = float(area) - (0 if near is None else 60.0 * float(np.hypot(*(cent[i] - near))))
        if s > score: best, score = i, s
    if best is None: return None
    ys, xs = np.nonzero(lbl == best)
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.float32)).reshape(-1, 2).astype(float)
    cut = bool(hull[:, 0].min() <= 1 or hull[:, 1].min() <= 1 or hull[:, 0].max() >= w - 2 or hull[:, 1].max() >= h - 2)
    return Blob(hull, _centroid(hull), float(cv2.contourArea(hull.astype(np.float32))), cut, np.asarray(colour, float))
