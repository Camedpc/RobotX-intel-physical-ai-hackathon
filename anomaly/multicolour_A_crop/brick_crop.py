"""Find the brick (any colour: its hue is given, as read from the pictures by the brick finder) in the frames of a
wrist-camera turn and cut a tight square crop of it. Self-contained: cv2 + numpy only.

Two localisers (module variable LOC, or read_crops(..., loc=)):
  "v2" (default)  whole capture at once, on the 640x480 picture (for the 1080 video: its centre 1440x1080 scaled by 1/2.25):
                  1. seeds: blobs of the given hue (the old rule) that do not touch the image border, in every 2nd frame;
                  2. the brick's own colour distribution is learnt from the pixels inside the seeds' outlines against all
                     the other pixels of the same frames (Lab histogram, posterior = brick / (brick + rest)), twice;
                  3. the brick is followed from the best seed forwards and backwards: in every frame only the pixels of
                     brick colour in a window round the previous outline are kept, so a plate or another object far from
                     the track can never be taken, and a brick cut in two by a dark tape is put back together;
                  4. a frame whose outline changes size too fast is given up (counted as missing), not guessed.
                  Each frame also gets `cut` = the outline touches the image border (drop them with DROP_CUT = True).
  "v1"            the first version: frame by frame, hue +- 11 (blue: fixed range), blob nearest the expected centre.

Crop modes
  keep     tight square around the brick, background left as it is
  mask     same crop, everything outside the (dilated) brick outline painted grey
  maskrot  mask + the crop is turned so that the brick's bounding rectangle is axis-aligned (angle known mod 90 deg)
Module settings read by cut(): PAD (crop side / brick box side), DILATE (outline widened by this fraction of the crop
side: tape on the silhouette is not brick-coloured), GREY.
"""
import cv2
import numpy as np

HUE_LO, HUE_HI, SAT_MIN, VAL_MIN = 96, 118, 90, 40  # blue Duplo: hue ~104-107 on OpenCV's 0-180 scale
HUE_TOL, SAT_ANY, VAL_ANY = 11, 55, 60   # other colours: hue +- 11 around the measured hue (same as perception/robot/traj/brick_colour.py)
PAD = 1.15            # crop side = PAD x the larger side of the brick's box
DILATE = 0.10         # outline widened by this fraction of the crop side
MIN_AREA_1080 = 20000  # px^2 at 1080p; the brick covers 60-95 k px^2
GREY = (114, 114, 114)
LOC = "v2"
DROP_CUT = False      # True: frames whose outline touches the image border are not returned (counted in `missing`)
P_MIN = 0.5           # v2: posterior above which a pixel is "brick colour"
WIN = 0.80            # v2: half-side of the search window, in units of the previous outline's larger box side
GROW = (0.55, 1.7)    # v2: accepted ratio of the outline area to the running area
FAR = 0.7             # v2: "far from the brick" = further than this many outline sides from the outline (the seed may be a part of the brick only)
SH = 2; NB = 256 >> SH   # v2: Lab histogram, 16 bins of L x NB x NB bins of a, b (4 units wide: the shaded beige wall is 6 units of b from the gripper)
NOVEL = 2e-6          # v2: a colour is "seen nowhere else" when it makes up less than this share of the pixels far from the brick

SOURCES = {  # name -> (file, scale relative to 1080p, expected brick centre as a fraction of width/height)
    "480": ("sweep_wrist.mp4", 1 / 2.25, (0.58, 0.45)),
    "720": ("sweep_720.mp4", 1 / 1.5, (0.56, 0.46)),
    "1080": ("sweep_1080.mp4", 1.0, (0.56, 0.46)),
}
S480, C480 = 1 / 2.25, (0.58, 0.45)


def colour_mask(hsv, hue):
    """Pixels of the brick's colour. hue None or blue: the thresholds the first (blue-only) models were trained with."""
    if hue is None or HUE_LO <= hue <= HUE_HI:
        return cv2.inRange(hsv, (HUE_LO, SAT_MIN, VAL_MIN), (HUE_HI, 255, 255))
    lo, hi = (hue - HUE_TOL) % 180, (hue + HUE_TOL) % 180
    if lo <= hi:
        return cv2.inRange(hsv, (lo, SAT_ANY, VAL_ANY), (hi, 255, 255))
    return cv2.inRange(hsv, (lo, SAT_ANY, VAL_ANY), (180, 255, 255)) | cv2.inRange(hsv, (0, SAT_ANY, VAL_ANY), (hi, 255, 255))  # red wraps


def _pack(hull):
    x, y, bw, bh = cv2.boundingRect(hull)
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(hull)
    return hull, (x + bw / 2.0, y + bh / 2.0), PAD * max(bw, bh), (rcx, rcy), PAD * max(rw, rh), float(ang) % 90.0


def find_brick(frame, scale, centre_frac, hue=None, border_ok=True):
    """v1. Return (hull points Nx2 float32, box centre, box side, rect centre, rect side, angle_deg) or None."""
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
        if not border_ok and (st[i, 0] <= 1 or st[i, 1] <= 1 or st[i, 0] + st[i, 2] >= w - 1 or st[i, 1] + st[i, 3] >= h - 1):
            continue
        d = float(np.hypot(cen[i, 0] - ex, cen[i, 1] - ey))
        if d < best_d:
            best, best_d = i, d
    if best is None:
        return None
    ys, xs = np.nonzero(lab == best)
    pts = np.stack([xs, ys], 1).astype(np.int32)
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float32)
    return _pack(hull)


# ---------------------------------------------------------------------------------------------------------- v2
def small(full):
    """The 640x480 picture of any recorded frame (the 4:3 centre of a 16:9 frame, as the pipeline does)."""
    h, w = full.shape[:2]
    if (w, h) == (640, 480): return full
    w43 = int(round(h * 4 / 3.0)); x0 = max(0, (w - w43) // 2)
    return cv2.resize(full[:, x0:x0 + w43], (640, 480), interpolation=cv2.INTER_AREA)


def _bins(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return (lab[..., 0].astype(np.int32) >> 4) * (NB * NB) + (lab[..., 1].astype(np.int32) >> SH) * NB + (lab[..., 2].astype(np.int32) >> SH)


def _blur3(h):
    h = h.reshape(16, NB, NB).astype(np.float64)
    for ax in range(3):
        a = np.moveaxis(h, ax, 0); p = np.concatenate([a[:1], a, a[-1:]]); h = np.moveaxis(0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:], 0, ax)
    return h.reshape(-1)


def _learn(bins, hulls, shape):
    """Table colour bin -> brick colour or not, from frames with an outline; a wide band round the outline is left out."""
    hf = np.zeros(16 * NB * NB); hb = np.zeros(16 * NB * NB)
    for b, hull in zip(bins, hulls):
        if hull is None: continue
        inside = np.zeros(shape, np.uint8); cv2.fillConvexPoly(inside, np.round(hull).astype(np.int32), 255)
        s = max(cv2.boundingRect(hull)[2:]); k = int(2 * FAR * s) | 1
        far = cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))) == 0
        k2 = max(3, int(0.04 * s) | 1); core = cv2.erode(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))) > 0
        hf += np.bincount(b[core], minlength=len(hf)); hb += np.bincount(b[far], minlength=len(hb))
    hf, hb = _blur3(hf), _blur3(hb); hfar = hb
    # brick colour: more often inside the outlines than outside; or (shaded faces a partial outline left out) a colour
    # that the table, the plates and the gripper never show
    return ((hf / (hf + hb + 1.0) > P_MIN) | (hfar / max(1.0, hfar.sum()) < NOVEL)).astype(np.uint8) * 255


def _blobs(mask, min_area):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return lab, [(i, st[i], cen[i]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]


def _hull_of(lab, ids, off=(0, 0)):
    ys, xs = np.nonzero(np.isin(lab, ids))
    return cv2.convexHull(np.stack([xs + off[0], ys + off[1]], 1).astype(np.int32)).reshape(-1, 2).astype(np.float32)


def _step(pm, prev, grow=None):
    """Outline in one frame given the previous one: brick-coloured pixels in a window round `prev`, biggest blob plus
    the blobs whose centre lies in the (widened) previous outline. Returns hull or None."""
    h, w = pm.shape
    x, y, bw, bh = cv2.boundingRect(prev); s = max(bw, bh); cx, cy = x + bw / 2.0, y + bh / 2.0; r = WIN * s
    x0, y0, x1, y1 = int(max(0, cx - r)), int(max(0, cy - r)), int(min(w, cx + r)), int(min(h, cy + r))
    if x1 - x0 < 8 or y1 - y0 < 8: return None
    m = np.ascontiguousarray(pm[y0:y1, x0:x1])
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    lab, bl = _blobs(m, 0.01 * s * s)
    if not bl: return None
    a0 = cv2.contourArea(prev)
    # blobs that belong to the brick: centre inside the previous outline widened by 12 % of its size
    keep = [i for i, st, c in bl if cv2.pointPolygonTest(prev, (float(c[0] + x0), float(c[1] + y0)), True) > -0.12 * s]
    if not keep:
        i, st, c = max(bl, key=lambda t: t[1][cv2.CC_STAT_AREA])
        if np.hypot(c[0] + x0 - cx, c[1] + y0 - cy) > 0.5 * s: return None
        keep = [i]
    hull = _hull_of(lab, keep, (x0, y0)); a = cv2.contourArea(hull)
    g = grow or GROW
    if len(hull) < 3 or not (g[0] * a0 <= a <= g[1] * a0): return None
    return hull


def localise(frames, hue=None, info=None):
    """v2. frames: list of 640x480 BGR pictures of one capture, in time order. Returns a list, one per frame, of None or
    dict(hull Nx2 float32 in 640x480 coordinates, cut bool)."""
    n = len(frames); out = [None] * n
    if not n: return out
    h, w = frames[0].shape[:2]; ex, ey = C480[0] * w, C480[1] * h
    bins = [_bins(f) for f in frames]
    # 1. seeds
    seeds = {}
    for k in range(0, n, 2):
        fb = find_brick(frames[k], S480, C480, hue, border_ok=False)
        if fb is not None: seeds[k] = fb[0]
    if not seeds:
        for k in range(0, n, 2):
            fb = find_brick(frames[k], S480, C480, hue)
            if fb is not None: seeds[k] = fb[0]
    if info is not None: info["seeds"] = len(seeds)
    if not seeds: return out
    ks = sorted(seeds)
    # 2. colour model, refined once on its own outlines
    table = _learn([bins[k] for k in ks], [seeds[k] for k in ks], (h, w))
    hulls2 = {}
    for k in ks:
        hull = _step(table[bins[k]], seeds[k], (0.7, 3.0))   # a seed is often a part of the brick only (one face, glare)
        hulls2[k] = hull if hull is not None else seeds[k]
    table = _learn([bins[k] for k in ks], [hulls2[k] for k in ks], (h, w))
    # 3. track from the seed nearest the expected place, both ways
    area = {k: cv2.contourArea(hulls2[k]) for k in ks}; med = float(np.median(list(area.values())))
    typical = [k for k in ks if 0.8 * med <= area[k] <= 1.25 * med] or ks      # start from an outline of the usual size, not from a part
    k0 = min(typical, key=lambda k: np.hypot(*(hulls2[k].mean(0) - (ex, ey))))
    first = _step(table[bins[k0]], hulls2[k0], (0.7, 3.0)); first = first if first is not None else hulls2[k0]
    for rng in (range(k0, n), range(k0 - 1, -1, -1)):
        prev, lost = first, 0
        for k in rng:
            hull = _step(table[bins[k]], prev)
            if hull is None:
                lost += 1
                if lost > 12 and k in hulls2:   # lost for long: take the track up again at a seed, if one is here
                    hull = hulls2[k]
                else:
                    continue
            lost = 0; prev = hull
            cut = bool((hull[:, 0] <= 1).any() or (hull[:, 1] <= 1).any() or (hull[:, 0] >= w - 2).any() or (hull[:, 1] >= h - 2).any())
            out[k] = dict(hull=hull, cut=cut)
    return out


# --------------------------------------------------------------------------------------------------------- crop
def cut(frame, found, mode, size, scale=None):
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
    if DILATE > 0:
        d = max(3, int(round(DILATE * n)) | 1)  # widen the outline: dark tape on the silhouette is not brick-coloured
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    if mode in ("mask", "maskrot"):
        crop[mask == 0] = GREY
    interp = cv2.INTER_AREA if n > size else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (size, size), interpolation=interp)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    geom = dict(cx=float(cx), cy=float(cy), side=float(n), angle=float(angle))
    return crop, mask, geom


def to_source(hull, shape):
    """An outline in 640x480 coordinates -> coordinates of a frame of `shape` (h, w, ...)."""
    h, w = shape[:2]
    if (w, h) == (640, 480): return hull
    w43 = int(round(h * 4 / 3.0)); x0 = max(0, (w - w43) // 2); f = h / 480.0
    return (hull * f + np.array([x0, 0], np.float32)).astype(np.float32)


def read_crops(video, source, mode, size, step, offset=0, hue=None, loc=None, stats=None):
    """Decode `video`, keep frames with index % step == offset, return (indices, crops, masks, geoms, n_missing).
    geoms carry `cut` (outline touches the border of the 640x480 picture). stats (a dict), if given, receives per-frame
    lists for all frames of the capture: found, cut, area (px^2 at 640x480), cx, cy."""
    loc = loc or LOC
    _, scale, cfrac = SOURCES[source]
    cap = cv2.VideoCapture(video)
    idx, crops, masks, geoms, missing = [], [], [], [], 0
    if loc == "v1":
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
                    g["cut"] = False; idx.append(k); crops.append(c); masks.append(m); geoms.append(g)
            k += 1
        cap.release()
        return idx, crops, masks, geoms, missing
    smalls, kept = [], {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k = len(smalls); smalls.append(small(frame))
        if k % step == offset:
            kept[k] = frame
    cap.release()
    info = {}
    L = localise(smalls, hue, info)
    if stats is not None:
        stats.update(found=[l is not None for l in L], cut=[bool(l and l["cut"]) for l in L], seeds=info.get("seeds", 0),
                     area=[float(cv2.contourArea(l["hull"])) if l else 0.0 for l in L],
                     cx=[float(l["hull"][:, 0].mean()) if l else -1.0 for l in L], cy=[float(l["hull"][:, 1].mean()) if l else -1.0 for l in L])
    for k in sorted(kept):
        l = L[k]
        if l is None or (DROP_CUT and l["cut"]):
            missing += 1; continue
        c, m, g = cut(kept[k], _pack(to_source(l["hull"], kept[k].shape)), mode, size)
        g["cut"] = l["cut"]; idx.append(k); crops.append(c); masks.append(m); geoms.append(g)
    return idx, crops, masks, geoms, missing
