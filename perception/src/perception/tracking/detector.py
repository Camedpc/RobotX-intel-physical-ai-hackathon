"""Detectors: turn a BGR frame (and optionally a height-above-table map) into cube / basket detections.

`ColorBlobDetector` is the baseline. It relies on cubes and baskets being saturated colours on a
low-saturation table and separates them by size, shape, colour and (when available) height.
Replace it with a learned instance-segmentation model (OpenVINO) by implementing the same
`detect(bgr, height=None) -> DetectionResult` interface.

What it filters, and why (all measured on the first real D415 footage):
  * skin / wood / cables are warm but only moderately saturated -> warm hues need a high saturation,
    cool hues (lavender, cyan, blue) can be pale;
  * clutter of the wrong colour (yellow bottle) -> optional `cube_hues` whitelist;
  * clutter outside the workspace (the arm's base, the far edge) -> optional `roi` polygon;
  * hands, arms and tall objects -> optional `height` (metres above the table plane);
  * thin slivers (specular rim of a bowl) -> minimum width / compactness / saturation;
  * a brick touching or lying in a bowl of similar colour -> finer hue split, or a depth bump.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .colour import circular_mean_hue, hue_distance
from .types import Detection, DetectionResult, ObjectClass


class Detector(Protocol):
    def detect(self, bgr: np.ndarray, height: np.ndarray | None = None) -> DetectionResult: ...


@dataclass
class ColorBlobConfig:
    min_value: int = 70
    # Per-pixel saturation gate depends on hue: skin, wood and cables are warm (hue near red/orange)
    # and only moderately saturated; the bowls and bricks we care about are vivid when warm, but the
    # lavender bowl is pale (S~70) while the table is ~S 5-30, so cool hues get a low gate.
    min_saturation_warm: int = 150
    min_saturation_cool: int = 50
    warm_range: float = 25.0  # hue distance from red (0/180) that counts as warm
    dark_value: int = 60  # pixels darker than this are reported as (colour-only) occluders
    # Area thresholds as fractions of the image area, so they survive resolution changes.
    min_cube_area_frac: float = 0.0005
    basket_min_area_frac: float = 0.012  # pieces at least this big are baskets...
    # ...unless they are small for a bowl and brick-shaped: a brick close to a low camera looks as big as a bowl.
    # Measured on a side view (D415 at table height): bricks 1.0-2.4 % of the image with aspect 1.0-1.6; bowls there
    # are elongated ellipses (aspect 2-4.5) or bigger, and from above every bowl is 8 % or more. A piece touching the
    # image edge stays a bowl: a bowl cut off by the frame can look small and square. None = size alone decides.
    big_cube_max_area_frac: float | None = 0.03
    big_cube_max_aspect: float = 1.6
    # A bowl is one blob: parts of a bowl-coloured piece smaller than this share of its biggest part are bits of
    # something else of a similar hue (a blue brick against a cyan bowl) and must not stretch the bowl's outline.
    basket_min_part: float = 0.15
    # A bowl is one even colour (a cyan bowl measured hue 93-95, saturation 220-255), while the hue split above lets
    # in anything within `hue_split_gap`: a neighbouring pale bowl whose rim reads bluish (hue ~110, saturation ~110)
    # joined a cyan bowl and its outline spread over both. Before its outline is drawn, a bowl keeps only pixels near
    # its own hue and saturation. None = keep the whole piece.
    basket_hue_band: float | None = 10.0
    basket_sat_frac: float = 0.5  # of the piece's median saturation
    # A saturated blob is split into pieces of one colour each, so touching bricks of
    # different colours come out as separate objects.
    hue_split_gap: float = 15.0
    kernel_frac: float = 0.005  # morphology kernel as a fraction of image width
    # Warm pixels that are coloured but below the warm saturation gate (skin, wood) are reported as
    # occluders: a hand over a brick hides it even though colour-only detection cannot see "a hand".
    min_saturation_skin: int = 70
    # Cube shape: compact, not a sliver.
    # Looser than the first values (2.0 / 0.6 / 150): a brick half in the arm's shadow or partly covered is cut into an odd
    # shape. Measured on a live recording: 111 -> 61 undetected-but-visible bricks, no extra ids.
    max_cube_aspect: float = 3.5  # long side / short side of the min-area rectangle (a 2x4 brick standing on end reads ~2.7)
    min_cube_fill: float = 0.5  # blob area / min-area rectangle area
    min_cube_side_frac: float = 0.012  # short side, as a fraction of image width
    cube_min_saturation: int = 100  # median saturation of a cube piece (a green brick read ~130-150 under a locked white balance)
    cube_hues: tuple[tuple[float, float], ...] | None = None  # allowed (centre, tolerance) hue pairs
    # area / convex-hull area. A bowl with a hand over it has a bite taken out (measured 0.79-0.8), so
    # keep this well below that; hands and clutter are excluded by colour/height before this matters.
    min_basket_solidity: float = 0.65
    # A compact fragment of the same hue as a bowl, lying inside that bowl's mask, is a piece of the
    # bowl cut off by a hand, not a brick (bricks of a bowl-like colour need the depth bump instead).
    bowl_fragment_hue: float = 8.0
    # A brick in or against a bowl: hue differs by a few units only (red vs orange ~7).
    basket_fine_gap: float = 5.0  # seed: clearly different from the bowl
    basket_fine_gap_low: float = 3.0  # grow: the rest of the brick, whose hue sits near the threshold
    fine_min_cube_area_frac: float = 0.0015
    # Height above the table (metres), used only when a height map is supplied.
    # A cube that is picked up is, by definition, above the table: a gate of a few centimetres would drop exactly the
    # cube the VLA is manipulating. The colour list and the ROI already keep hands and clutter out, so this only
    # rejects things far taller than any lift (a person standing at the table).
    cube_max_height: float = 0.45
    basket_max_height: float = 0.10
    bump_height: float = 0.012  # a brick shows as this much above the bowl floor
    roi: tuple[tuple[float, float], ...] | None = None  # polygon, normalised (x/w, y/h)
    # Colour segmentation runs on a copy at most this wide and the detections are scaled back to the full frame
    # (1280 px: 57 ms full size, ~27 ms at 800, ~17 ms at 640). Every limit in this config is relative to the image,
    # so nothing else changes. None = always full resolution. The live follower refines outlines at full size.
    # 800, not 640: in a low-angle view objects are small and overlap, and at 640 a bowl was lost that 800 keeps;
    # on a high-angle recording the two are equally reliable.
    detect_width: int | None = 800
    # Shadows (the arm's, a lamp's) darken a brick without changing its hue, but the generic gates above
    # (brightness >= min_value) drop its dark faces: ragged outlines, bricks that vanish for a moment. On a
    # controlled field only listed cube colours can be dark and vivid, so pixels inside a `cube_hues` band are
    # also accepted when they are darker / paler than the generic gates allow. Needs a whitelist (cube_hues).
    # Cool colours only (green, blue, ...): warm ones (red, orange) stay on the strict gates because dark red is
    # also the arm's cables and shadowed skin, which merge into a red brick's blob and make it fail the shape
    # test (measured: with warm hues included, 39 of 571 detections vanished, almost all red bricks).
    dark_known: bool = True
    dark_sat_cool: int = 60
    dark_sat_any: int = 90  # with no colour list ("any vivid colour") every cool hue is a candidate: stricter
    dark_value_min: int = 35
    # Brightness gates are absolute numbers, but the image brightness is not: with a locked (or just lower) exposure
    # a green brick measured V ~65 against the gate of 70 and was cut away. After `learn_table_brightness()` (done
    # by Calibrate) the gates are relaxed to this share of the table's own brightness, never raised above the
    # absolute values above: a dim image gets a lower gate, a bright one keeps the normal gate.
    value_frac: float = 0.42  # of the table brightness, replaces min_value when that is lower
    dark_value_frac: float = 0.22  # same for dark_value_min
    # A specular highlight (lamp glare) punches a hole in a glossy brick or bowl, which breaks its shape tests.
    # Holes in the coloured mask that are fully enclosed and smaller than this share of the image are filled.
    fill_holes: bool = True
    max_hole_frac: float = 0.001

    @classmethod
    def hackathon(cls, **overrides) -> "ColorBlobConfig":
        """Preset for the known scene: 2 red + 2 blue + 1 green Duplo 2x2 bricks, orange / cyan /
        lavender bowls. Hues are OpenCV scale (0..180). Measured: red 175-179 and 0-2 (lighting
        dependent), blue 100-102, green 78-81; skin 4-9 and the yellow bottle 16 must stay out."""
        cfg = cls(cube_hues=((178.0, 5.0), (100.0, 12.0), (72.0, 18.0)))
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


def load_roi(path: str | Path) -> tuple[tuple[float, float], ...]:
    """Read a normalised polygon saved by scripts/pick_roi.py: {"roi": [[x, y], ...]}."""
    pts = json.loads(Path(path).read_text())["roi"]
    return tuple((float(x), float(y)) for x, y in pts)


def _odd(n: float) -> int:
    n = max(3, int(n))
    return n if n % 2 else n + 1


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


_HUES = np.arange(256, dtype=np.float32)


def _hue_gap(hue: np.ndarray, centre: float) -> np.ndarray:
    """Circular distance (float32) of every uint8 hue to `centre`. Hue has only 256 possible values, so this is one
    table lookup (cv2.LUT, IPP-accelerated) instead of float maths on every pixel; same numbers as the direct formula."""
    g = np.abs(_HUES - np.float32(centre))
    lut = np.minimum(g, np.float32(180.0) - g)
    if hue.dtype == np.uint8:
        return cv2.LUT(hue, lut.reshape(1, 256))
    return lut[hue.astype(np.intp) % 256]


class ColorBlobDetector:
    def __init__(self, config: ColorBlobConfig | None = None):
        self.cfg = config or ColorBlobConfig()
        self.rejected_tall = 0  # blobs the last detect() dropped for being taller than a brick / bowl (needs depth)
        self.table_value: float | None = None  # brightness (V, 0-255) of the empty table, learned by Calibrate
        self.unlisted: list[tuple[float, float]] = []  # (hue, area) of vivid cube-like blobs rejected only by the colour list

    def detect(self, bgr: np.ndarray, height: np.ndarray | None = None) -> DetectionResult:
        h, w = bgr.shape[:2]
        cw = self.cfg.detect_width
        if not cw or w <= cw:
            return self._detect(bgr, height)
        s = cw / w
        size = (cw, max(1, int(round(h * s))))
        small = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        small_h = None if height is None else cv2.resize(height, size, interpolation=cv2.INTER_NEAREST)
        return _upscale(self._detect(small, small_h), (h, w), s)

    def _detect(self, bgr: np.ndarray, height: np.ndarray | None = None) -> DetectionResult:
        cfg = self.cfg
        self.rejected_tall = 0
        self.unlisted = []
        h, w = bgr.shape[:2]
        img_area = h * w
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]

        k = _odd(w * cfg.kernel_frac)
        k_open, k_close = _ellipse(k), _ellipse(2 * k - 1)

        warm = _hue_gap(hue, 0.0) <= cfg.warm_range
        sat_gate = np.where(warm, cfg.min_saturation_warm, cfg.min_saturation_cool)
        min_value, dark_min = cfg.min_value, cfg.dark_value_min
        if self.table_value:  # relative to how bright this camera setting makes the table
            min_value = int(np.clip(cfg.value_frac * self.table_value, 30, cfg.min_value))
            dark_min = int(np.clip(cfg.dark_value_frac * self.table_value, 20, cfg.dark_value_min))
        coloured = (sat >= sat_gate) & (val >= min_value)
        if cfg.dark_known:
            if cfg.cube_hues:
                band = np.zeros(hue.shape, bool)
                for centre, tol in cfg.cube_hues:
                    band |= _hue_gap(hue, centre) <= tol
                coloured |= band & ~warm & (sat >= cfg.dark_sat_cool) & (val >= dark_min)
            elif cfg.cube_hues is None:  # any vivid colour: dark cool pixels too, with a stricter saturation
                coloured |= ~warm & (sat >= cfg.dark_sat_any) & (val >= dark_min)
        roi = self._roi_mask(h, w)
        if roi is not None:
            coloured &= roi
        coloured = coloured.astype(np.uint8) * 255
        coloured = cv2.morphologyEx(coloured, cv2.MORPH_OPEN, k_open)
        coloured = cv2.morphologyEx(coloured, cv2.MORPH_CLOSE, k_close)
        if cfg.fill_holes:
            coloured = _fill_small_holes(coloured, cfg.max_hole_frac * img_area)

        skin = warm & (sat >= cfg.min_saturation_skin) & (sat < cfg.min_saturation_warm) & (val >= min_value)
        dark = ((val < cfg.dark_value) | skin).astype(np.uint8) * 255
        occluders = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k_open) > 0

        min_cube = cfg.min_cube_area_frac * img_area
        basket_min = cfg.basket_min_area_frac * img_area
        ctx = _Ctx(hue, sat, height, w, img_area, k_open, min_cube, basket_min)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(coloured, connectivity=8)
        cubes: list[Detection] = []  # found inside bowls by hue gap / depth bump: kept as they are
        piece_cubes: list[Detection] = []  # found as their own blob: checked against the bowls below
        baskets: list[Detection] = []
        # Everything below works on one blob at a time, so it runs on a crop around that blob instead of the whole
        # frame (a brick is ~0.5% of the image). The margin is wider than any kernel used on the crop, so openings,
        # dilations and hulls give exactly the full-frame result; detections are lifted back to frame coordinates.
        pad = 2 * k + 2
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_cube:
                continue
            x, y, bw, bh = (int(v) for v in stats[i, :4])
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
            sl = (slice(y0, y1), slice(x0, x1))
            sub = ctx.crop(sl)
            lift = lambda d: _lift(d, sl, (h, w))  # noqa: E731
            for piece in self._split_by_hue(labels[sl] == i, sub):
                if np.count_nonzero(piece) >= basket_min and self._big_brick(piece, sub, (x0, y0), (h, w)):
                    c = self._try_cube(piece, sub)
                    if c is not None:
                        piece_cubes.append(lift(c))
                        continue
                if np.count_nonzero(piece) >= basket_min:
                    b = self._try_basket(piece, sub)
                    if b is not None:
                        inside = self._cubes_in_basket(piece, b, sub)
                        if inside:
                            # A brick lying against the rim must not stretch the bowl's mask over itself,
                            # or it would count as "in" the bowl. Rebuild the mask without the bricks.
                            bricks = np.logical_or.reduce([c.mask for c in inside]).astype(np.uint8)
                            bricks = cv2.dilate(bricks, ctx.k_open) > 0
                            b = self._try_basket(piece & ~bricks, sub) or b
                        baskets.append(lift(b))
                        self._add_new(cubes, [lift(c) for c in inside])
                else:
                    c = self._try_cube(piece, sub)
                    if c is not None:
                        piece_cubes.append(lift(c))
        piece_cubes = [c for c in piece_cubes if not self._is_bowl_fragment(c, baskets)]
        self._add_new(cubes, piece_cubes)
        return DetectionResult(baskets + cubes, occluders)

    def _is_bowl_fragment(self, c: Detection, baskets: list[Detection]) -> bool:
        x, y = int(round(c.centroid[0])), int(round(c.centroid[1]))
        return any(
            b.mask[y, x] and hue_distance(c.hue, b.hue) <= self.cfg.bowl_fragment_hue for b in baskets
        )

    # ---- pieces -----------------------------------------------------------

    def _split_by_hue(self, comp, ctx, max_colours: int = 6) -> list[np.ndarray]:
        """Peel one dominant colour at a time off a blob. A single-colour blob comes back whole."""
        remaining, out = comp.copy(), []
        for _ in range(max_colours):
            if np.count_nonzero(remaining) < ctx.min_cube:
                break
            peak = self._hue_peak(ctx.hue[remaining])
            member = remaining & (_hue_gap(ctx.hue, peak) <= self.cfg.hue_split_gap)
            remaining &= ~member
            m8 = cv2.morphologyEx(member.astype(np.uint8) * 255, cv2.MORPH_OPEN, ctx.k_open)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
            out += [lab == j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= ctx.min_cube]
        return out

    @staticmethod
    def _hue_peak(values: np.ndarray) -> float:
        """Most common hue (circular histogram, smoothed) - robust when two colours share a blob."""
        hist = np.bincount(values.astype(np.int64) % 180, minlength=180).astype(np.float64)
        padded = np.concatenate([hist[-4:], hist, hist[:4]])
        return float(np.argmax(np.convolve(padded, np.ones(9), mode="valid")))

    def _big_brick(self, piece: np.ndarray, ctx, origin: tuple[int, int], frame: tuple[int, int]) -> bool:
        """A bowl-sized piece that is a brick close to the camera: small for a bowl, square, inside the frame."""
        cfg = self.cfg
        if cfg.big_cube_max_area_frac is None or np.count_nonzero(piece) >= cfg.big_cube_max_area_frac * ctx.img_area:
            return False
        x, y, bw, bh = cv2.boundingRect(piece.astype(np.uint8))
        x, y = x + origin[0], y + origin[1]
        if x <= 0 or y <= 0 or x + bw >= frame[1] or y + bh >= frame[0]:
            return False
        (_, _), (rw, rh), _ = cv2.minAreaRect(cv2.findNonZero(piece.astype(np.uint8)))
        return min(rw, rh) > 0 and max(rw, rh) / min(rw, rh) <= cfg.big_cube_max_aspect

    def _basket_core(self, piece: np.ndarray, ctx) -> np.ndarray:
        """The pixels of a bowl-coloured piece that are the bowl's own colour (see `basket_hue_band`)."""
        cfg = self.cfg
        if cfg.basket_hue_band is None:
            return piece
        peak = self._hue_peak(ctx.hue[piece])
        core = piece & (_hue_gap(ctx.hue, peak) <= cfg.basket_hue_band)
        core &= ctx.sat >= cfg.basket_sat_frac * float(np.median(ctx.sat[piece]))
        core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, ctx.k_open) > 0
        return core if np.count_nonzero(core) >= ctx.min_cube else piece

    def _try_basket(self, piece: np.ndarray, ctx) -> Detection | None:
        piece = self._basket_core(piece, ctx)
        contours, _ = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas = [cv2.contourArea(c) for c in contours]
        contours = [c for c, a in zip(contours, areas) if a >= self.cfg.basket_min_part * max(areas)]
        hull = cv2.convexHull(np.vstack(contours))
        hull_area = cv2.contourArea(hull)
        # Solidity of the OUTER shape: holes inside do not count. A bowl whose floor has a different hue from its
        # rim (shading, or a low camera angle) has the floor peeled off as its own piece by the hue split, which
        # leaves the rim as a ring (solidity 0.37): still one bowl, and the hull below fills it in.
        outer = sum(cv2.contourArea(c) for c in contours)
        if hull_area <= 0 or outer / hull_area < self.cfg.min_basket_solidity:
            return None  # hand, cable, clutter: not a bowl
        if not self._height_ok(piece, ctx.height, self.cfg.basket_max_height):
            return None
        # Convex hull: keeps the mask solid across gloss highlights and any brick in the bowl.
        filled = np.zeros(piece.shape, np.uint8)
        cv2.fillConvexPoly(filled, hull, 255)
        return self._make(ObjectClass.BASKET, filled > 0, ctx.hue, hue_pixels=piece)

    def _try_cube(self, piece: np.ndarray, ctx) -> Detection | None:
        cfg = self.cfg
        if not self._cube_like(piece, ctx.width):
            return None
        if np.median(ctx.sat[piece]) < cfg.cube_min_saturation:
            return None
        det = self._make(ObjectClass.CUBE, piece, ctx.hue)
        if cfg.cube_hues is not None and not any(hue_distance(det.hue, c) <= tol for c, tol in cfg.cube_hues):
            self.unlisted.append((det.hue, det.area))  # vivid and cube-shaped, but its colour is not in the list
            return None
        if not self._height_ok(piece, ctx.height, cfg.cube_max_height):
            return None
        return det

    def _cubes_in_basket(self, piece: np.ndarray, basket: Detection, ctx) -> list[Detection]:
        """Bricks lying in / against a bowl whose colour is nearly the same: a few hue units apart
        (red vs orange), or only visible as a bump over the bowl floor (blue vs cyan; needs depth)."""
        cfg, found = self.cfg, []
        min_area = cfg.fine_min_cube_area_frac * ctx.img_area
        gap = _hue_gap(ctx.hue, basket.hue)
        strong = ctx.sat >= cfg.cube_min_saturation
        # (candidate mask, whether the blob must be clearly a different colour from the bowl)
        cands = [(piece & strong & (gap > cfg.basket_fine_gap_low), True)]
        if ctx.height is not None:
            vals = ctx.height[piece]
            vals = vals[np.isfinite(vals)]
            if vals.size >= 20:
                floor = float(np.median(vals))
                bump = piece & np.isfinite(ctx.height) & (ctx.height > floor + cfg.bump_height)
                cands.append((bump, None))
        for cand, needs_hue_gap in cands:
            m8 = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, ctx.k_open)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
            for j in range(1, n):
                if not (min_area <= stats[j, cv2.CC_STAT_AREA] < ctx.basket_min):
                    continue
                blob = lab == j
                if needs_hue_gap and np.median(gap[blob]) < cfg.basket_fine_gap:
                    continue  # a shadow or gradient on the bowl, not a differently-coloured object
                c = self._try_cube(blob, ctx)
                if c is not None:
                    found.append(c)
        return found

    @staticmethod
    def _add_new(existing: list[Detection], new: list[Detection]) -> None:
        """Append detections that do not mostly overlap one we already have."""
        for d in new:
            if not any(np.count_nonzero(d.mask & e.mask) > 0.3 * d.area for e in existing):
                existing.append(d)

    # ---- helpers ----------------------------------------------------------

    def learn_table_brightness(self, bgr: np.ndarray) -> float | None:
        """Measure how bright the (empty) table is under the current camera settings: median V of the unsaturated
        pixels inside the ROI. Returns it (also stored in `table_value`), or None if there is no such table."""
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
        ok = (hsv[..., 1] < 60) & (hsv[..., 2] > 40)
        roi = self.roi_mask(h, w)
        if roi is not None:
            ok &= roi
        if int(ok.sum()) < 0.02 * h * w:
            self.table_value = None
            return None
        self.table_value = float(np.median(hsv[..., 2][ok]))
        return self.table_value

    def roi_mask(self, h: int, w: int) -> np.ndarray | None:
        """The workspace polygon as a bool mask (None when no ROI is set)."""
        return self._roi_mask(h, w)

    def _roi_mask(self, h: int, w: int) -> np.ndarray | None:
        if not self.cfg.roi:
            return None
        pts = (np.array(self.cfg.roi, dtype=np.float64) * [w, h]).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 255)
        return m > 0

    def _height_ok(self, piece: np.ndarray, height: np.ndarray | None, max_h: float) -> bool:
        """False only when we *know* the object is taller than allowed. Missing depth never rejects.

        Rejections are counted in `rejected_tall` (per detect() call): if everything is rejected the table plane
        is almost certainly wrong, and the live app says so."""
        if height is None:
            return True
        vals = height[piece]
        vals = vals[np.isfinite(vals)]
        ok = vals.size < 20 or float(np.median(vals)) <= max_h
        if not ok:
            self.rejected_tall += 1
        return ok

    def _cube_like(self, mask: np.ndarray, width: int) -> bool:
        pts = cv2.findNonZero(mask.astype(np.uint8))
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        if min(rw, rh) < max(1.0, self.cfg.min_cube_side_frac * width):
            return False
        aspect = max(rw, rh) / min(rw, rh)
        fill = float(np.count_nonzero(mask)) / (rw * rh)
        return aspect <= self.cfg.max_cube_aspect and fill >= self.cfg.min_cube_fill

    @staticmethod
    def _make(cls: ObjectClass, mask: np.ndarray, hue: np.ndarray, hue_pixels: np.ndarray | None = None) -> Detection:
        m8 = mask.astype(np.uint8)
        mom = cv2.moments(m8, binaryImage=True)
        area = mom["m00"]
        centroid = (mom["m10"] / area, mom["m01"] / area)
        px = hue[hue_pixels if hue_pixels is not None else mask]
        return Detection(
            cls=cls,
            mask=mask,
            centroid=centroid,
            area=float(area),
            hue=circular_mean_hue(px),
            bbox=tuple(int(v) for v in cv2.boundingRect(m8)),
        )


def _fill_small_holes(mask: np.ndarray, max_area: float) -> np.ndarray:
    """Fill background regions of a 0/255 mask that are enclosed (do not touch the border) and small."""
    h, w = mask.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask == 0).astype(np.uint8), connectivity=4)
    if n <= 2:
        return mask
    x, y = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    right, bottom = x + stats[:, cv2.CC_STAT_WIDTH], y + stats[:, cv2.CC_STAT_HEIGHT]
    fill = (stats[:, cv2.CC_STAT_AREA] <= max_area) & (x > 0) & (y > 0) & (right < w) & (bottom < h)
    fill[0] = False
    if not fill.any():
        return mask
    out = mask.copy()
    out[fill[lab]] = 255
    return out


def _upscale(res: DetectionResult, shape: tuple[int, int], s: float) -> DetectionResult:
    """Detections found on a downscaled copy, expressed on the full frame (`s` = small width / full width)."""
    h, w = shape

    def up(mask: np.ndarray) -> np.ndarray:
        return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    dets = []
    for d in res.detections:
        x, y, bw, bh = d.bbox
        dets.append(Detection(d.cls, up(d.mask), (d.centroid[0] / s, d.centroid[1] / s), d.area / (s * s), d.hue,
                              (int(x / s), int(y / s), int(math.ceil(bw / s)), int(math.ceil(bh / s)))))
    return DetectionResult(dets, None if res.occluders is None else up(res.occluders))


@dataclass
class _Ctx:
    """Per-frame arrays and limits shared by the piece classifiers."""

    hue: np.ndarray
    sat: np.ndarray
    height: np.ndarray | None
    width: int
    img_area: int
    k_open: np.ndarray
    min_cube: float
    basket_min: float

    def crop(self, sl: tuple[slice, slice]) -> "_Ctx":
        """The same context restricted to a window. Limits (width, areas) stay those of the full frame."""
        return _Ctx(self.hue[sl], self.sat[sl], None if self.height is None else self.height[sl], self.width,
                    self.img_area, self.k_open, self.min_cube, self.basket_min)


def _lift(d: Detection, sl: tuple[slice, slice], shape: tuple[int, int]) -> Detection:
    """A detection found in the window `sl`, expressed on the full frame."""
    y0, x0 = sl[0].start, sl[1].start
    mask = np.zeros(shape, bool)
    mask[sl] = d.mask
    x, y, bw, bh = d.bbox
    return Detection(d.cls, mask, (d.centroid[0] + x0, d.centroid[1] + y0), d.area, d.hue, (x + x0, y + y0, bw, bh))
