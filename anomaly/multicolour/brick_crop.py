"""Find the brick (any colour: its hue is given, as read from the pictures by the brick finder) in a wrist-camera frame and cut a tight square crop of it.

Works at any of the three recorded resolutions: every size is expressed relative to the 1080p frame through
`scale` (1.0 for 1920x1080, 1/1.5 for 1280x720, 1/2.25 for the 640x480 centre crop).

Crop modes
  keep     tight square around the brick, background left as it is
  mask     same crop, everything outside the (dilated) brick outline painted grey
  maskrot  mask + the crop is turned so that the brick's bounding rectangle is axis-aligned (angle known mod 90 deg)
"""
import cv2
import numpy as np

HUE_LO, HUE_HI, SAT_MIN, VAL_MIN = 96, 118, 90, 40  # blue Duplo: hue ~104-107 on OpenCV's 0-180 scale
HUE_TOL, SAT_ANY, VAL_ANY = 11, 55, 60   # other colours: hue +- 11 around the measured hue (same as perception/robot/traj/brick_colour.py)
PAD = 1.15            # crop side = PAD x the larger side of the brick's box
MIN_AREA_1080 = 20000  # px^2 at 1080p; the brick covers 60-95 k px^2
GREY = (114, 114, 114)

SOURCES = {  # name -> (file, scale relative to 1080p, expected brick centre as a fraction of width/height)
    "480": ("sweep_wrist.mp4", 1 / 2.25, (0.58, 0.45)),
    "720": ("sweep_720.mp4", 1 / 1.5, (0.56, 0.46)),
    "1080": ("sweep_1080.mp4", 1.0, (0.56, 0.46)),
}


def colour_mask(hsv, hue):
    """Pixels of the brick's colour. hue None or blue: the thresholds the first (blue-only) models were trained with."""
    if hue is None or HUE_LO <= hue <= HUE_HI:
        return cv2.inRange(hsv, (HUE_LO, SAT_MIN, VAL_MIN), (HUE_HI, 255, 255))
    lo, hi = (hue - HUE_TOL) % 180, (hue + HUE_TOL) % 180
    if lo <= hi:
        return cv2.inRange(hsv, (lo, SAT_ANY, VAL_ANY), (hi, 255, 255))
    return cv2.inRange(hsv, (lo, SAT_ANY, VAL_ANY), (180, 255, 255)) | cv2.inRange(hsv, (0, SAT_ANY, VAL_ANY), (hi, 255, 255))  # red wraps


def find_brick(frame, scale, centre_frac, hue=None):
    """Return (hull points Nx2 float32, (cx, cy), side, angle_deg) or None if no brick is found."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = colour_mask(hsv, hue)
    k = max(3, int(round(9 * scale)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    ex, ey = centre_frac[0] * w, centre_frac[1] * h
    best, best_d = None, 0.30 * h  # the brick stays near the image centre; plates and other bricks are at the borders
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < MIN_AREA_1080 * scale * scale:
            continue
        d = float(np.hypot(cen[i, 0] - ex, cen[i, 1] - ey))
        if d < best_d:
            best, best_d = i, d
    if best is None:
        return None
    ys, xs = np.nonzero(lab == best)
    pts = np.stack([xs, ys], 1).astype(np.int32)
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float32)
    x, y, bw, bh = cv2.boundingRect(hull)
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(hull)
    return hull, (x + bw / 2.0, y + bh / 2.0), PAD * max(bw, bh), (rcx, rcy), PAD * max(rw, rh), float(ang) % 90.0


def cut(frame, found, mode, size, scale):
    """Return (crop BGR uint8 size x size, brick mask uint8 size x size, geometry dict)."""
    hull, c_box, side_box, c_rect, side_rect, ang = found
    if mode == "maskrot":
        (cx, cy), side, angle = c_rect, side_rect * 1.0, ang
        # an axis-aligned square of side PAD*max(rw,rh) around the rotated rectangle always contains it
    else:
        (cx, cy), side, angle = c_box, side_box, 0.0
    n = max(8, int(round(side)))
    # source -> native-scale crop: rotate by `angle` about the brick centre, then move the centre to the crop centre
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    M[0, 2] += n / 2.0 - cx
    M[1, 2] += n / 2.0 - cy
    crop = cv2.warpAffine(frame, M, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=GREY)
    hp = cv2.transform(hull[None], M)[0]
    mask = np.zeros((n, n), np.uint8)
    cv2.fillConvexPoly(mask, np.round(hp).astype(np.int32), 255)
    d = max(3, int(round(0.10 * n)) | 1)  # widen the outline: dark tape on the silhouette is not "blue"
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    if mode in ("mask", "maskrot"):
        crop[mask == 0] = GREY
    interp = cv2.INTER_AREA if n > size else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (size, size), interpolation=interp)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    geom = dict(cx=float(cx), cy=float(cy), side=float(n), angle=float(angle))
    return crop, mask, geom


def read_crops(video, source, mode, size, step, offset=0, hue=None):
    """Decode `video`, keep frames with index % step == offset, return (indices, crops, masks, geoms, n_missing)."""
    _, scale, cfrac = SOURCES[source]
    cap = cv2.VideoCapture(video)
    idx, crops, masks, geoms, missing = [], [], [], [], 0
    k = 0
    while True:
        if not cap.grab():
            break
        if k % step == offset:
            ok, frame = cap.retrieve()
            if not ok:
                break
            found = find_brick(frame, scale, cfrac, hue)
            if found is None:
                missing += 1
            else:
                c, m, g = cut(frame, found, mode, size, scale)
                idx.append(k); crops.append(c); masks.append(m); geoms.append(g)
        k += 1
    cap.release()
    return idx, crops, masks, geoms, missing
