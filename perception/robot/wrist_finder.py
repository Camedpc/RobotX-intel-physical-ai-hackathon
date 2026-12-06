"""Find the Duplo bricks in a wrist-camera frame with Pavel's ColorBlobDetector, and keep hold of one of them.

The detector's size limits are fractions of the image, made for a camera that sees the whole table. From the wrist
the brick's size in pixels depends on how high the camera is, which the arm knows: `find(frame, depth_m)` sets the
limits from the distance between the camera and the table, so a brick is a brick and a plate is a plate at any height.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from perception.tracking.colour import hue_distance
from perception.tracking.detector import ColorBlobConfig, ColorBlobDetector
from perception.tracking.types import ObjectClass
from perception.inspect360.segment import GRIPPER_POLY

BRICK_SIDE = 0.0318      # m
SEARCH_DEPTH = 0.165     # m; camera farther than this from the table = searching
AIM_PX = (361.0, 242.0)  # where the wrist-roll axis meets the table in the 640x480 image at the reference pose


@dataclass
class Cand:
    centre: np.ndarray     # pixel
    hull: np.ndarray       # (N, 2) convex outline
    area: float            # pixels
    hue: float             # OpenCV 0..180
    cut: bool              # touches the image border: only part of it is in view
    kind: str              # "cube" or "plate"
    rel_size: float        # area / area a brick's top face would have at this camera height (nan if height unknown)


def neutral_table(bgr: np.ndarray) -> np.ndarray:
    """Scale the colour channels so that the table (the pale pixels, most of a wrist image) is grey. The camera's
    white balance drifts with what is in view (a red plate turns a white table bluish), and the detector's saturation
    gates are absolute."""
    small = bgr[::4, ::4].reshape(-1, 3).astype(np.float32)
    pale = small[(small.max(1) - small.min(1)) < 0.25 * small.max(1) + 1]
    if len(pale) < 200:
        return bgr
    m = np.median(pale, 0)
    gain = m.mean() / np.maximum(m, 1)
    lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain[None], 0, 255).astype(np.uint8)
    return cv2.LUT(bgr, lut.reshape(256, 1, 3))


class WristFinder:
    def __init__(self, fx: float = 553.0, **overrides):
        # any vivid colour; the wrist image is already small, so no downscaling
        # Wrist view: no skin, wood or cables to keep out, and the table reads saturation <= 22, so the gates can go
        # down to where a cream brick (saturation 40-85) passes.
        self.cfg = ColorBlobConfig(cube_hues=None, detect_width=None, min_saturation_warm=35, min_saturation_cool=35,
                                   cube_min_saturation=35, dark_sat_any=60)
        for k, v in overrides.items():
            setattr(self.cfg, k, v)
        self.det = ColorBlobDetector(self.cfg)
        self.fx = fx
        self._zone = None
        self._plate_votes = np.zeros(180, int)   # how often each hue was seen on something far too big to be a brick
        self.lock: tuple[np.ndarray, float, float] | None = None     # centre, hue, area of the brick being followed

    def gripper_zone(self, shape) -> np.ndarray:
        """Pixels where the (closed) fingers are, with a margin. Nothing is looked for there: the fingers are
        translucent and cut whatever lies behind them into brick-sized pieces."""
        if self._zone is None or self._zone.shape != shape[:2]:
            m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [GRIPPER_POLY], 255)
            self._zone = cv2.dilate(m, np.ones((31, 31), np.uint8)) > 0
            self._zone_edge = cv2.dilate(self._zone.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        return self._zone

    def find(self, bgr: np.ndarray, depth_m: float | None = None) -> list[Cand]:
        h, w = bgr.shape[:2]
        zone = self.gripper_zone(bgr.shape)
        bgr = neutral_table(bgr)
        # Searching from high up only: close to a brick it sits right above the fingertips and the margin would bite into it.
        masked = depth_m is None or depth_m >= SEARCH_DEPTH
        if masked:
            bgr[zone] = np.median(bgr[::8, ::8].reshape(-1, 3), 0).astype(np.uint8)      # painted the table's colour
        top = (self.fx * BRICK_SIDE / depth_m) ** 2 if depth_m else float("nan")   # a brick's top face, in pixels
        if depth_m:
            self.cfg.min_cube_area_frac = 0.2 * top / (h * w)       # partly out of view / behind a finger
            self.cfg.basket_min_area_frac = 4.0 * top / (h * w)     # two faces of a brick lying on its side are < 3x
        else:
            self.cfg.min_cube_area_frac, self.cfg.basket_min_area_frac = 0.002, 0.15
        out = []
        side = self.fx * BRICK_SIDE / depth_m if depth_m else None
        for d in self.det.detect(bgr).detections:
            pts = cv2.findNonZero(d.mask.astype(np.uint8))
            hull = cv2.convexHull(pts).reshape(-1, 2).astype(float)
            x, y, bw, bh = d.bbox
            cut = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1 or (masked and bool((d.mask & self._zone_edge).any()))   # partly behind the fingers counts as partly out of view
            kind = "cube" if d.cls == ObjectClass.CUBE else "plate"
            if kind == "cube" and cut and side:
                # At the border only part of the thing is in view, so "small" proves little: the rim of a plate is
                # also small. Keep it as a brick only if what shows is no longer and no bigger than a brick can be.
                (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
                if d.area > 2.2 * top or max(rw, rh) > 2.1 * side:
                    kind = "plate"
            if kind == "plate" and side and d.area > 6 * top:
                self._plate_votes[int(round(d.hue)) % 180] += 1
            if kind == "cube" and cut and any(self._plate_votes[int(round(d.hue + k)) % 180] >= 8 for k in (-2, -1, 0, 1, 2)):
                kind = "plate"      # a piece at the border with exactly a plate's colour is that plate's rim
            if kind == "cube" and side and d.area < (0.2 if cut else 0.35) * top:
                continue                                        # a crumb: a reflection, a bit of plate rim
            out.append(Cand(np.array(d.centroid), hull, d.area, d.hue, cut, kind, d.area / top))
        return out

    def pick(self, cands: list[Cand], aim=AIM_PX) -> Cand | None:
        """The brick to go to. With a lock: the same brick (same colour, near where it was, similar size).
        Without: the whole brick nearest the aim point, else a brick partly in view."""
        cubes = [c for c in cands if c.kind == "cube"]
        if self.lock is not None:
            p, hue, area = self.lock
            gate = 2.5 * np.sqrt(area) + 40
            same = [c for c in cubes if hue_distance(c.hue, hue) <= 12 and np.hypot(*(c.centre - p)) < gate]
            best = min(same, key=lambda c: np.hypot(*(c.centre - p)), default=None)
        else:
            whole = [c for c in cubes if not c.cut]
            if whole:
                best = min(whole, key=lambda c: np.hypot(*(c.centre - np.array(aim))))
            else:   # only bricks partly in view: the one showing most
                best = max(cubes, key=lambda c: c.area, default=None)
        if best is not None:
            self.lock = (best.centre, best.hue, best.area)
        return best

    def release(self) -> None:
        self.lock = None


def draw(bgr: np.ndarray, cands: list[Cand], target: Cand | None = None) -> np.ndarray:
    img = bgr.copy()
    for c in cands:
        col = (0, 255, 0) if c.kind == "cube" else (255, 0, 255)
        cv2.polylines(img, [c.hull.astype(np.int32)], True, col, 3 if c is target else 1)
        cv2.putText(img, f"{c.kind} h{c.hue:.0f} x{c.rel_size:.1f}{' cut' if c.cut else ''}", tuple((c.centre + (-40, 0)).astype(int)), 0, 0.45, col, 1)
    if target is not None:
        cv2.drawMarker(img, tuple(target.centre.astype(int)), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
    return img
