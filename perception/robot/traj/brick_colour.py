"""The brick's colour is never declared: it is read from the pictures.

hue_of(scan_dir)   the hue (OpenCV 0-180) the brick finder measured when it found the brick (place/log.json, "hue");
                   if there is none, the hue of the most coloured blob where the brick is expected, in the video itself.
mask(img, hue)     the pixels of that colour. Blue keeps the exact thresholds the Anomalib models were trained with.
name(hue)          blue / red / beige / green / yellow, for display only.
"""
import json
from pathlib import Path
import cv2, numpy as np
NAMES = (("blue", 104), ("green", 79), ("red", 176), ("yellow", 27), ("beige", 22))
hd = lambda a, b: min(abs(a - b), 180 - abs(a - b))
def name(hue): return min(NAMES, key=lambda n: hd(hue, n[1]))[0]


def mask(img, hue):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if 96 <= hue <= 118: return cv2.inRange(hsv, (96, 90, 40), (118, 255, 255))
    lo, hi = (hue - 11) % 180, (hue + 11) % 180; s, v = 55, 60
    if lo <= hi: return cv2.inRange(hsv, (lo, s, v), (hi, 255, 255))
    return cv2.inRange(hsv, (lo, s, v), (180, 255, 255)) | cv2.inRange(hsv, (0, s, v), (hi, 255, 255))      # red: the hue scale wraps


def hue_of(scan, near=None):
    f = Path(scan) / "place" / "log.json"
    if f.exists():
        h = json.load(open(f)).get("hue")
        if h is not None: return float(h)
    cap = cv2.VideoCapture(str(Path(scan) / "sweep_wrist.mp4")); votes = []
    for k in range(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 10):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, img = cap.read()
        if not ok: break
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); c = np.array(near[k] if near is not None and near[k] is not None else (360, 215)); y, x = np.mgrid[0:480, 0:640]
        sel = (np.hypot(x - c[0], y - c[1]) < 45) & (hsv[..., 1] >= 55) & (hsv[..., 2] >= 60)
        if sel.sum() > 400: a = np.radians(hsv[..., 0][sel] * 2.0); votes.append((np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360) / 2)
    if not votes: return 104.0
    a = np.radians(np.array(votes) * 2); return float((np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360) / 2)
