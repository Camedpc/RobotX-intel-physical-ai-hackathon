"""How many cubes are in the work area (the middle of the table where the robot operates)?

One cube there is normal: it is the one being inspected and sorted. Several cubes there means something went wrong, and the
manipulator should stop.

    from perception.workarea import WorkAreaCounter

    area = WorkAreaCounter()                      # or WorkAreaConfig(area=load_roi("work_area.json"))
    for frame in source:
        res = area.update(frame.color)
        if res.too_many:                          # more than `max_cubes` (default 1) cubes in the area: STOP
            robot.stop()

`res.count` is the stable number of cubes, `res.cubes` their positions. For one image with no memory use
`count_cubes_in_work_area(img)`.

The area is a polygon in normalised image coordinates (x / width, y / height): the DEFAULT is only a guess for a camera
looking at the table from the front. Set your own with `scripts/pick_roi.py <source> --out work_area.json` (click around the
area) and load it with `perception.tracking.load_roi`. A cube counts when its centre is inside the polygon.

How it works (a few ms on a downscaled copy):
  1. Cube pixels are the vividly coloured ones (the table, the white arm and the plate rims are grey / pale); warm hues
     (red, skin) need a higher saturation than the rest; dark pixels count only when cool and very saturated.
  2. They are split by colour and into connected pieces (`perception.pieces`), over the WHOLE frame. Pieces much bigger than a
     cube (the orange and cyan plates) and thin ones (the arm's cables) are dropped, then the pieces whose centre is in the
     area are counted. Touching cubes of different colours are separate; touching cubes of the same colour count as one, and
     so does a cube lying on a plate of almost the same hue (a red cube on the orange plate is not seen).
  3. The stop signal has hysteresis: it needs `trigger_frames` frames in a row above the limit, and `release_frames` below it to
     clear, so one noisy frame neither stops the robot nor releases it.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from perception.pieces import hue_gap, roi_mask, split_pieces

# Middle of the table in front of the robot, for a camera that sees the table from the front (a guess: set your own).
DEFAULT_AREA = ((0.36, 0.50), (0.64, 0.50), (0.64, 0.68), (0.36, 0.68))


@dataclass
class WorkAreaConfig:
    area: tuple[tuple[float, float], ...] = DEFAULT_AREA  # normalised (x/w, y/h) polygon
    max_cubes: int = 1  # more than this many cubes in the area -> `too_many`
    # --- what is a cube pixel (OpenCV hue 0..180) ---
    min_value: int = 45
    sat_warm: int = 140  # red / skin hues: a hand and the arm's red cables are only moderately saturated
    sat_cool: int = 90  # every other hue, including yellow / cream (a pale cream cube reads S ~120)
    warm_range: float = 14.0  # hue distance from red that counts as "red / skin"
    # A dark green or blue cube in shadow reads V 20-50. Dark pixels count only when they are cool and very saturated: the
    # arm's black servos are dark too, but not vividly coloured.
    dark_value: int = 22
    dark_sat: int = 170
    dark_cool_from: float = 40.0  # hue distance from red above which a hue is "cool" (green, cyan, blue)
    # --- pieces (shares of the image) ---
    min_piece_frac: float = 0.0008  # smaller specks are noise (a 2x2 brick at 640x480 is ~0.0023)
    max_piece_frac: float = 0.012  # bigger is a plate, not a cube (a long 2x6 brick is ~0.005)
    min_side_frac: float = 0.02  # the short side of a cube's bounding rectangle, as a share of the width: cables are thinner
    colour_merge_gap: float = 9.0
    # --- time ---
    window: int = 7  # frames the count is the mode of
    trigger_frames: int = 3  # frames in a row above the limit before `too_many`
    release_frames: int = 8  # frames in a row at or below the limit before it clears
    work_width: int = 480  # processing width; every limit above is relative


@dataclass
class AreaCube:
    centroid: tuple[float, float]  # (x, y) in the pixels of the image that was passed in
    bbox: tuple[int, int, int, int]  # x, y, w, h
    hue: float  # OpenCV scale
    area_frac: float  # share of the image


@dataclass
class WorkAreaCount:
    count: int  # the stable number of cubes in the area
    raw_count: int  # this frame alone
    too_many: bool  # more than `max_cubes` cubes: the manipulator should stop
    max_cubes: int = 1
    cubes: list[AreaCube] = field(default_factory=list)  # this frame's cubes
    outline: np.ndarray | None = None  # the area polygon, Nx2 int, in the pixels of the input image

    @property
    def is_clear(self) -> bool:
        return self.count == 0

    @property
    def text(self) -> str:
        s = "s" if self.count != 1 else ""
        return f"STOP: {self.count} cube{s} in the work area" if self.too_many else f"Work area: {self.count} cube{s}"


class WorkAreaCounter:
    """Counts the cubes in the work area, frame after frame. Not thread-safe: use one per thread."""

    def __init__(self, config: WorkAreaConfig | None = None):
        self.cfg = config or WorkAreaConfig()
        self.reset()

    def reset(self) -> None:
        self._hist: deque[int] = deque(maxlen=self.cfg.window)
        self._over = 0  # consecutive frames above the limit
        self._under = 0  # consecutive frames at or below it
        self._stop = False
        self.last: WorkAreaCount | None = None

    def update(self, color: np.ndarray) -> WorkAreaCount:
        """Process the next camera frame and return the stabilised count and the stop flag."""
        cfg = self.cfg
        cubes, outline = self._detect(color)
        n = len(cubes)
        self._hist.append(n)
        if n > cfg.max_cubes:
            self._over, self._under = self._over + 1, 0
        else:
            self._over, self._under = 0, self._under + 1
        if self._over >= cfg.trigger_frames:
            self._stop = True
        elif self._under >= cfg.release_frames:
            self._stop = False
        count = Counter(self._hist).most_common(1)[0][0]
        self.last = WorkAreaCount(count, n, self._stop, cfg.max_cubes, cubes, outline)
        return self.last

    def count(self, color: np.ndarray) -> WorkAreaCount:
        """One image, no memory: this frame's own count; `too_many` is simply count > max_cubes."""
        cubes, outline = self._detect(color)
        return WorkAreaCount(len(cubes), len(cubes), len(cubes) > self.cfg.max_cubes, self.cfg.max_cubes, cubes, outline)

    def _detect(self, color: np.ndarray) -> tuple[list[AreaCube], np.ndarray]:
        cfg = self.cfg
        H, W = color.shape[:2]
        s = min(1.0, cfg.work_width / W)
        small = cv2.resize(color, (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else color
        h, w = small.shape[:2]
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        warm = hue_gap(hue, 0.0) <= cfg.warm_range
        vivid = (val >= cfg.min_value) & (sat >= np.where(warm, cfg.sat_warm, cfg.sat_cool))
        vivid |= (val >= cfg.dark_value) & (sat >= cfg.dark_sat) & (hue_gap(hue, 0.0) >= cfg.dark_cool_from)
        img_area = float(h * w)
        pieces = split_pieces(vivid, hue, sat, cfg.min_piece_frac * img_area, max(3.0, 0.012 * w), cfg.colour_merge_gap, cut=None)
        inside = roi_mask(cfg.area, h, w)
        cubes = []
        inv = 1.0 / s
        for mask, hu in pieces:
            area = float(mask.sum())
            if area > cfg.max_piece_frac * img_area:
                continue  # a plate
            ys, xs = np.nonzero(mask)
            cx, cy = float(xs.mean()), float(ys.mean())
            if not inside[int(round(cy)), int(round(cx))]:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
            if min(rw, rh) < cfg.min_side_frac * w:
                continue  # a cable
            x0, y0 = int(xs.min()), int(ys.min())
            cubes.append(AreaCube((cx * inv, cy * inv), (int(x0 * inv), int(y0 * inv), int((xs.max() - x0 + 1) * inv), int((ys.max() - y0 + 1) * inv)),
                                  hu, area / img_area))
        outline = np.round(np.array(cfg.area, np.float32) * [W, H]).astype(np.int32)
        return cubes, outline


def count_cubes_in_work_area(color: np.ndarray, config: WorkAreaConfig | None = None) -> WorkAreaCount:
    """Count the cubes in the work area in ONE image (no memory between calls). For a stream use `WorkAreaCounter.update`."""
    return WorkAreaCounter(config).count(color)


def draw_work_area(frame: np.ndarray, res: WorkAreaCount, label: bool = True) -> np.ndarray:
    """Draw the work area, a box on every cube in it and the count onto a copy of `frame` (BGR)."""
    out = frame.copy()
    colour = (0, 0, 255) if res.too_many else (0, 220, 0)
    if res.outline is not None:
        cv2.polylines(out, [res.outline], True, colour, 2, cv2.LINE_AA)
    for c in res.cubes:
        x, y, w, h = c.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
    if label:
        cv2.putText(out, res.text, (10, 24), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, res.text, (10, 24), cv2.FONT_HERSHEY_DUPLEX, 0.7, colour if res.too_many else (255, 255, 255), 1, cv2.LINE_AA)
    return out
