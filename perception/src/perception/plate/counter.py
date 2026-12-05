"""How many cubes are left in the initial (lavender / purple) plate.

The overhead camera sees the plate the cubes are picked from. The question this module answers is "is there still something
to pick up, and roughly how much?", so the policy can decide whether to go on sorting from this plate or stop.

    from perception.plate import PlateCounter

    counter = PlateCounter()
    for frame in source:                           # colour BGR (+ optional depth in metres)
        res = counter.update(frame.color, frame.depth)
        if res.is_empty:                           # plate found, nothing in it, the count has settled
            break
        print(res.count, "cubes left")             # stable: does not flicker when the arm passes over the plate

For one still image with no memory between calls use `count_cubes_in_plate(color)`.

How it works (all on a downscaled copy, a few ms):
  1. The plate is the biggest pale lavender blob (hue ~120, saturation ~70 against a grey table); its convex hull is the plate
     even where cubes lie on it. It is found once and kept (the plate does not move); `relocate()` finds it again, and a
     manual polygon (`PlateConfig.plate_roi`) replaces the search.
  2. Inside the plate (shrunk a little, to leave out the sloping rim), a pixel is a cube when it is far more saturated than the
     plate - every cube colour is - or clearly of another hue. Pixels that are neither plate nor cube (the white arm, a hand)
     count as `obstructed`.
  3. Cube pixels are split by colour, then into connected pieces, so touching cubes of different colours are separate. A concave
     piece (two cubes of the same colour side by side form an L or a T) is cut at its inner corners.
  4. `update()` reports the count that the last few unobstructed frames agree on, so an arm over the plate, a cube in the
     gripper or a single bad frame never makes the number jump.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PlateConfig:
    # --- finding the plate (OpenCV hue 0..180) ---
    plate_hue: tuple[float, float] = (105.0, 145.0)  # lavender / purple; measured ~111-129 under the lab lights
    plate_sat: tuple[int, int] = (30, 140)  # pale: the table is below ~30, every cube is above ~150
    plate_min_value: int = 70
    plate_roi: tuple[tuple[float, float], ...] | None = None  # normalised (x/w, y/h) polygon: skip the search, use this
    min_plate_area_frac: float = 0.008  # of the image; smaller blobs are not the plate
    max_plate_area_frac: float = 0.45
    # --- what is a cube inside the plate ---
    inner_margin_frac: float = 0.05  # shrink the plate by this share of its width: the rim and the shadow under it
    sat_strong: int = 170  # at least this saturated: a cube whatever its hue (the plate itself reaches ~120 on its rim)
    sat_weak: int = 100  # between this and sat_strong it is a cube only if its hue differs from the plate's
    hue_differs: float = 14.0
    min_value: int = 28  # darker than this is not trustworthy colour
    obstruction_sat: int = 40  # plate pixels below this saturation that are not plate-coloured: the white arm, paper...
    # --- pieces ---
    min_piece_frac: float = 0.012  # of the plate area: smaller colour specks are noise
    colour_merge_gap: float = 9.0  # hue peaks closer than this are one colour
    split_solidity: float = 0.84  # a piece less convex than this is cut at its inner corners
    split_min_depth_frac: float = 0.10  # an inner corner counts when it is this deep, as a share of the piece's size
    # --- time ---
    window: int = 15  # reliable frames the stable count is the mode of
    settle_frac: float = 0.7  # the mode must hold this share of the window for `settled`
    max_obstructed: float = 0.06  # share of the plate an arm / hand may cover before the frame stops counting (rim glints stay < 3 %)
    lost_after: int = 45  # frames of "the plate is not where it was" before it is searched for again
    work_width: int = 480  # processing width: every limit above is relative, so this only trades speed for detail
    # --- depth (metres), used only when a depth frame is passed ---
    max_height: float = 0.06  # something this much above the plate floor is the arm or a carried cube, not a cube on the plate


@dataclass
class PlateCube:
    centroid: tuple[float, float]  # (x, y) in the pixels of the image that was passed in
    area_frac: float  # share of the plate area
    hue: float  # OpenCV scale
    bbox: tuple[int, int, int, int]  # x, y, w, h


@dataclass
class PlateCount:
    count: int  # THE number to use: the stable count (0 until the first reliable frames)
    raw_count: int  # this frame alone
    plate_found: bool
    obstructed: float  # share of the plate covered by something that is neither plate nor cube (arm, hand)
    reliable: bool  # this frame was clear enough to count; when False `count` is the last reliable one
    settled: bool  # the recent reliable frames agree with `count`
    cubes: list[PlateCube] = field(default_factory=list)  # this frame's pieces
    outline: np.ndarray | None = None  # plate polygon, Nx2 int, in the pixels of the input image

    @property
    def has_cubes(self) -> bool:
        """At least one cube is in the plate (the question that decides whether to keep picking from it)."""
        return self.plate_found and self.count > 0

    @property
    def is_empty(self) -> bool:
        """The plate was seen, nothing is in it, and that has been so for a few clear frames."""
        return self.plate_found and self.settled and self.count == 0

    @property
    def text(self) -> str:
        if not self.plate_found:
            return "plate not found"
        return f"{self.count} cube{'s' if self.count != 1 else ''} left in the plate" + ("" if self.reliable else " (arm in the way)")


# --------------------------------------------------------------------------------------------------------------------


def _ellipse(k: int) -> np.ndarray:
    k = max(3, int(k) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _hue_gap(hue: np.ndarray, centre: float) -> np.ndarray:
    d = np.abs(hue.astype(np.float32) - centre)
    return np.minimum(d, 180.0 - d)


def _roi_mask(roi, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [(np.array(roi, np.float32) * [w, h]).astype(np.int32)], 255)
    return m > 0


def _largest(mask: np.ndarray) -> np.ndarray | None:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _hue_peaks(hues: np.ndarray, weights: np.ndarray, merge_gap: float) -> list[float]:
    """Dominant colours of a set of pixels: peaks of a smoothed circular hue histogram, close ones merged."""
    hist = np.bincount(hues.astype(np.intp) % 180, weights=weights, minlength=180).astype(np.float32)
    k = 5
    ext = np.concatenate([hist[-k:], hist, hist[:k]])
    ext = cv2.GaussianBlur(ext.reshape(1, -1), (0, 0), 2.0).ravel()[k:-k]
    top = float(ext.max())
    if top <= 0:
        return []
    # A colour that is a small share of the cube pixels still counts (a cream cube beside a big blue one); specks are
    # dropped later by the minimum piece size.
    peaks = [i for i in range(180) if ext[i] > 0.06 * top and ext[i] >= ext[(i - 1) % 180] and ext[i] > ext[(i + 1) % 180]]
    peaks.sort(key=lambda i: -ext[i])
    kept: list[int] = []
    for p in peaks:  # strongest first; a peak next to a stronger one is the same colour
        if all(min(abs(p - q), 180 - abs(p - q)) >= merge_gap for q in kept):
            kept.append(p)
    return [float(p) for p in kept]


def _cut_concave(piece: np.ndarray, cfg: PlateConfig) -> list[np.ndarray]:
    """Split a non-convex piece (an L or T of same-coloured cubes) along lines from its deepest inner corners.

    Returns the parts, or [piece] when it is convex enough or no cut is convincing."""
    cnts, _ = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return [piece]
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    if area <= 0 or hull_area <= 0 or area / hull_area >= cfg.split_solidity:
        return [piece]
    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    try:
        defects = cv2.convexityDefects(cnt, hull_idx)
    except cv2.error:
        return [piece]
    if defects is None:
        return [piece]
    size = float(np.sqrt(area))
    deep = sorted(((d[3] / 256.0, (int(cnt[d[2]][0][0]), int(cnt[d[2]][0][1]))) for d in defects.reshape(-1, 4)
                   if d[3] / 256.0 >= cfg.split_min_depth_frac * size), reverse=True)
    if not deep:
        return [piece]
    # From the deepest inner corner cut straight through the piece in the direction of the hull's gap, until the other side.
    cut = piece.astype(np.uint8).copy()
    for depth, (px, py) in deep[:2]:
        cx, cy = np.array(cnt[:, 0, :], np.float32).mean(0)
        vx, vy = cx - px, cy - py  # from the corner towards the middle of the piece
        n = float(np.hypot(vx, vy)) or 1.0
        vx, vy = vx / n, vy / n
        end = (int(round(px + vx * size * 2)), int(round(py + vy * size * 2)))
        cv2.line(cut, (int(px), int(py)), end, 0, 1)  # 1 px gap is enough for 4-connected labelling below
    n_lab, lab = cv2.connectedComponents(cut, connectivity=4)
    parts = []
    for i in range(1, n_lab):
        part = lab == i
        if part.sum() >= cfg.min_piece_frac * 0.5 * piece.size:  # not a hairline remnant
            parts.append(part)
    return parts if len(parts) > 1 else [piece]


# --------------------------------------------------------------------------------------------------------------------


class PlateCounter:
    """Counts the cubes in the initial plate, frame after frame. Not thread-safe: use one per thread."""

    def __init__(self, config: PlateConfig | None = None):
        self.cfg = config or PlateConfig()
        self.reset()

    def reset(self) -> None:
        """Forget the plate position and the history (the next frame searches for the plate again)."""
        self._plate: np.ndarray | None = None  # bool mask at work resolution
        self._plate_hue: float = 120.0
        self._plate_sat: float = 70.0
        self._shape: tuple[int, int] | None = None  # work (h, w) the mask belongs to
        self._hist: deque[int] = deque(maxlen=self.cfg.window)
        self._stable = 0
        self._lost = 0
        self.last: PlateCount | None = None

    relocate = reset

    # ---- public --------------------------------------------------------------------------------------------------

    def update(self, color: np.ndarray, depth: np.ndarray | None = None) -> PlateCount:
        """Process the next camera frame and return the (stabilised) count. `depth` is metres, aligned to `color`."""
        raw = self._analyse(color, depth)
        res = self._stabilise(raw)
        self.last = res
        return res

    def count(self, color: np.ndarray, depth: np.ndarray | None = None) -> PlateCount:
        """One image, no memory: the plate is searched for from scratch and the count is this frame's own."""
        c = PlateCounter(self.cfg)
        raw = c._analyse(color, depth)
        n = raw.raw_count
        return PlateCount(n, n, raw.plate_found, raw.obstructed, raw.reliable, raw.plate_found and raw.reliable, raw.cubes, raw.outline)

    # ---- one frame ---------------------------------------------------------------------------------------------------

    def _analyse(self, color: np.ndarray, depth: np.ndarray | None) -> PlateCount:
        cfg = self.cfg
        H, W = color.shape[:2]
        s = min(1.0, cfg.work_width / W)
        size = (max(8, int(round(W * s))), max(8, int(round(H * s))))
        small = cv2.resize(color, size, interpolation=cv2.INTER_AREA) if s < 1.0 else color
        h, w = small.shape[:2]
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        small_depth = None if depth is None else cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)

        if self._plate is None or self._shape != (h, w):
            self._find_plate(hue, sat, val, h, w)
        if self._plate is None:
            return PlateCount(0, 0, False, 0.0, False, False)

        plate_px = self._plate
        plate_area = float(plate_px.sum())
        # --- classify the pixels inside the plate
        inner = cv2.erode(plate_px.astype(np.uint8), _ellipse(cfg.inner_margin_frac * np.sqrt(plate_area) * 1.6)) > 0
        if inner.sum() < 0.3 * plate_area:
            inner = plate_px
        gap = _hue_gap(hue, self._plate_hue)
        lit = val >= cfg.min_value
        cube = lit & ((sat >= cfg.sat_strong) | ((sat >= cfg.sat_weak) & (gap >= cfg.hue_differs)))
        platelike = (gap < 25) & (sat >= cfg.plate_sat[0]) & ~cube
        other = ~cube & ~platelike & (sat < cfg.obstruction_sat) & (val >= cfg.plate_min_value)  # white / grey: arm, paper
        cube &= inner
        # The arm or a hand is a blob; the white sliver of a rim highlight is not.
        other = cv2.morphologyEx(other.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(0.04 * np.sqrt(plate_area))) > 0

        if small_depth is not None:
            floor = small_depth[platelike & inner & (small_depth > 0)]
            if floor.size > 50:
                above = (small_depth > 0) & (small_depth < float(np.median(floor)) - cfg.max_height)
                other |= above & inner & ~platelike
                cube &= ~above
        obstructed = float((other & inner).sum()) / max(1.0, float(inner.sum()))

        # --- the plate must still be where we think it is
        plate_seen = float((platelike & plate_px).sum()) / plate_area
        cube_seen = float(cube.sum()) / plate_area
        # Neither plate nor cube where the plate was: it was moved (or the camera was). An arm that hides the plate for a
        # long while looks the same, so the old plate is only replaced when a plate is actually found somewhere.
        self._lost = self._lost + 1 if (plate_seen < 0.08 and cube_seen < 0.08) else 0
        if self._lost >= cfg.lost_after and cfg.plate_roi is None:
            self._lost = 0
            if self._find_plate(hue, sat, val, h, w):
                self._hist.clear()
                self._stable = 0
                return self._analyse(color, depth)

        # --- pieces
        pieces = self._pieces(cube, hue, sat, plate_area)
        scale = 1.0 / s
        cubes = []
        for m, hu in pieces:
            ys, xs = np.nonzero(m)
            x0, y0 = int(xs.min()), int(ys.min())
            cubes.append(PlateCube(
                centroid=(float(xs.mean() * scale), float(ys.mean() * scale)), area_frac=float(m.sum()) / plate_area, hue=hu,
                bbox=(int(x0 * scale), int(y0 * scale), int((xs.max() - x0 + 1) * scale), int((ys.max() - y0 + 1) * scale))))
        cnts, _ = cv2.findContours(plate_px.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = None
        if cnts:
            outline = np.round(cv2.convexHull(max(cnts, key=cv2.contourArea))[:, 0, :] * scale).astype(np.int32)
        reliable = obstructed <= cfg.max_obstructed
        return PlateCount(len(cubes), len(cubes), True, obstructed, reliable, False, cubes, outline)

    def _find_plate(self, hue, sat, val, h: int, w: int) -> bool:
        """Locate the plate and keep it. False (and the previous plate, if any, untouched) when there is none."""
        cfg = self.cfg
        if cfg.plate_roi:
            self._plate = _roi_mask(cfg.plate_roi, h, w)
        else:
            lo, hi = cfg.plate_hue
            m = (hue >= lo) & (hue <= hi) & (sat >= cfg.plate_sat[0]) & (sat <= cfg.plate_sat[1]) & (val >= cfg.plate_min_value)
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(w * 0.006))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(w * 0.012))
            blob = _largest(m)
            if blob is None or not (cfg.min_plate_area_frac * h * w <= blob.sum() <= cfg.max_plate_area_frac * h * w):
                return False
            cnts, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
            filled = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(filled, hull, 1)
            self._plate = filled > 0
        self._shape = (h, w)
        pm = self._plate & (sat >= cfg.plate_sat[0]) & (sat <= cfg.plate_sat[1]) & (val >= cfg.plate_min_value) & (hue >= cfg.plate_hue[0]) & (hue <= cfg.plate_hue[1])
        if pm.sum() > 30:
            self._plate_hue = float(np.median(hue[pm]))
            self._plate_sat = float(np.median(sat[pm]))
        return True

    def _pieces(self, cube: np.ndarray, hue: np.ndarray, sat: np.ndarray, plate_area: float) -> list[tuple[np.ndarray, float]]:
        """Cube pixels -> [(mask of one cube-ish piece, its hue)]."""
        cfg = self.cfg
        if not cube.any():
            return []
        k = _ellipse(max(3.0, 0.012 * np.sqrt(plate_area)))
        cube = cv2.morphologyEx(cube.astype(np.uint8), cv2.MORPH_OPEN, k)
        cube = cv2.morphologyEx(cube, cv2.MORPH_CLOSE, k) > 0  # glare holes and the gap of a stud outline
        if not cube.any():
            return []
        # Hue 0 and 179 are the same red: look at the hue relative to the strongest peak so a hue split never cuts a colour in two.
        peaks = _hue_peaks(hue[cube], sat[cube].astype(np.float32), cfg.colour_merge_gap)
        if not peaks:
            return []
        gap = np.stack([_hue_gap(hue, p) for p in peaks])
        label = np.argmin(gap, axis=0)
        out: list[tuple[np.ndarray, float]] = []
        min_area = cfg.min_piece_frac * plate_area
        for ci, p in enumerate(peaks):
            m = (cube & (label == ci)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < min_area:
                    continue
                piece = lab == i
                for part in _cut_concave(piece, cfg):
                    if part.sum() >= min_area * 0.6:
                        out.append((part, p))
        return out

    # ---- time ---------------------------------------------------------------------------------------------------------

    def _stabilise(self, raw: PlateCount) -> PlateCount:
        cfg = self.cfg
        if not raw.plate_found:
            self._hist.clear()
            self._stable = 0
            return PlateCount(0, 0, False, 0.0, False, False)
        if raw.reliable:
            self._hist.append(raw.raw_count)
        elif not self._hist:  # nothing clear seen yet: the best guess is this frame, but it is not settled
            self._stable = raw.raw_count
        mode, hits = Counter(self._hist).most_common(1)[0] if self._hist else (0, 0)
        if self._hist and (hits >= cfg.settle_frac * len(self._hist) or len(self._hist) < 3):
            self._stable = mode
        settled = bool(self._hist) and len(self._hist) >= min(cfg.window, 5) and Counter(self._hist)[self._stable] >= cfg.settle_frac * len(self._hist)
        return PlateCount(self._stable, raw.raw_count, True, raw.obstructed, raw.reliable, settled, raw.cubes, raw.outline)


def count_cubes_in_plate(color: np.ndarray, depth: np.ndarray | None = None, config: PlateConfig | None = None) -> PlateCount:
    """Count the cubes in the lavender plate in ONE image (no memory between calls). For a stream use `PlateCounter.update`."""
    return PlateCounter(config).count(color, depth)


def draw_plate(frame: np.ndarray, res: PlateCount, label: bool = True) -> np.ndarray:
    """Draw the plate outline, a marker on every cube found and the count onto a copy of `frame` (BGR)."""
    out = frame.copy()
    if res.outline is not None:
        cv2.polylines(out, [res.outline], True, (255, 160, 60), 2, cv2.LINE_AA)
    for i, c in enumerate(res.cubes, 1):
        x, y, w, h = c.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(out, str(i), (x + 3, y + 16), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    if label:
        cv2.putText(out, res.text, (10, 24), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, res.text, (10, 24), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return out
