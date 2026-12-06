"""Hand-in-the-workspace detector: a few hundred microseconds per frame, so it can run beside the heavy stages.

Idea. A hand is the one thing that must stop the arm, and it has a colour the scene does not otherwise have: skin.
So per frame we (1) shrink the image to ~160 px wide, (2) keep pixels whose chroma is skin-like (YCrCb Cr/Cb box,
lighting-tolerant because luma is ignored), (3) keep only those that CHANGED from an empty-scene reference taken at
calibration. Step 3 is what makes it work on this table: the orange bowl and some bricks are skin-like in colour
(about 3 % of the pixels, constantly, in every recorded episode) but they were already there at calibration, so they
cancel out. The white arm is not skin-coloured, so it never trips the guard however it moves; a hand that rests
still does trip it (nothing here is motion based). (4) A small opening removes wires / noise, (5) the largest blob
must be big enough, (6) a debounce asks for `trip_frames` positives in a row to stop and `clear_s` seconds of nothing
to release (stop fast, resume slowly).

Fail-safe: before calibration the guard reports STOP (`require_calibration`), and `GuardRunner` also reports STOP when
frames stop arriving or the detector raises. Known blind spots: gloves / sleeves (not skin-coloured), a skin-toned
object that is moved into the zone after calibration (it trips - safe side), and very dim or strongly tinted light.
A second-stage verifier (palm detector) can later be run only while this stage is positive; see docs/SAFETY.md.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class HandGuardConfig:
    proc_width: int = 160  # frames are shrunk to this width (aspect kept) before any work
    zone: tuple[tuple[float, float], ...] | None = None  # normalised polygon of the danger zone; None = whole frame
    # Skin box in YCrCb (OpenCV order Y, Cr, Cb). Covers light to dark skin; widen if a hand under your lamp is missed.
    skin_lo: tuple[int, int, int] = (40, 133, 77)
    # Cr max 175 (was 185): a real hand measured Cr 136-159 (5th-95th pct), while the shaded rim of the orange bowl reaches
    # Cr ~179 and was reported as a hand once the bowl had been moved after calibration (rec_20261205_043242, f1700).
    skin_hi: tuple[int, int, int] = (255, 175, 135)
    chroma_delta: float = 10.0  # a pixel counts as changed when |dCr| or |dCb| from the reference exceeds this (+ its own spread)
    min_area_frac: float = 0.0025  # smallest blob, share of the processed image (0.0025 ~ a 15 px fingertip in 640x480)
    open_px: int = 3  # opening kernel: removes wires and speckle
    trip_frames: int = 2  # consecutive positive frames needed to stop
    clear_s: float = 0.75  # seconds of continuous "no hand" needed to release the stop
    require_calibration: bool = True  # uncalibrated -> stop
    # Frames >= 6x wider than proc_width (e.g. 1280x720 -> 160) are first decimated to 2x proc_width (nearest, ~20 us)
    # and then area-averaged. cv2's INTER_AREA on a big frame is 70-90 % of the whole guard (0.6 ms at 720p, 2.6 ms at
    # 1440p on a laptop); this keeps most of the noise averaging for ~5 % of the cost. False = always plain INTER_AREA.
    fast_downscale: bool = True

    @classmethod
    def with_zone_file(cls, path: str, **kw) -> "HandGuardConfig":
        from perception.tracking import load_roi  # same {"roi": [[x, y], ...]} file pick_roi.py writes

        return cls(zone=load_roi(path), **kw)


@dataclass
class GuardState:
    stop: bool  # the answer: True = the arm must not move
    reason: str  # "" when clear; "hand", "hand (hold-off)", "not calibrated"
    hand: bool = False  # this frame alone had a hand-sized skin blob
    area_frac: float = 0.0  # its share of the processed image
    bbox: tuple[int, int, int, int] | None = None  # x, y, w, h in ORIGINAL frame pixels
    ms: float = 0.0  # time spent on this frame
    t: float = 0.0
    calibrated: bool = False
    score: float = 0.0  # detector confidence of the best hand (YOLO); 0 for the colour check
    boxes: tuple = ()  # every hand box this frame as (x, y, w, h, score) in original pixels (YOLO)


class HandGuard:
    def __init__(self, cfg: HandGuardConfig | None = None):
        self.cfg = cfg or HandGuardConfig()
        self._ref: np.ndarray | None = None  # (h, w, 3) uint8 YCrCb of the empty scene (only Cr, Cb are compared)
        self._tol: np.ndarray | None = None  # (h, w) uint8 per-pixel change threshold
        self._zone: np.ndarray | None = None  # (h, w) uint8, 255 inside the danger zone
        self._shape: tuple[int, int] | None = None  # processed (h, w) the reference was made at
        self._lo, self._hi = np.array(self.cfg.skin_lo, np.uint8), np.array(self.cfg.skin_hi, np.uint8)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.cfg.open_px, self.cfg.open_px))
        self._pos_run = 0
        self._last_pos_t: float | None = None
        self._stopped = False

    # -- setup -----------------------------------------------------------------------------------------------------
    @property
    def calibrated(self) -> bool:
        return self._ref is not None

    def calibrate(self, frames: list[np.ndarray]) -> None:
        """Learn the empty scene from >= 3 BGR frames taken with NO hand in view (the arm may be anywhere)."""
        if len(frames) < 3:
            raise ValueError("calibrate needs at least 3 frames")
        ycc = [self._ycrcb(f) for f in frames]
        shapes = {y.shape for y in ycc}
        if len(shapes) != 1:
            raise ValueError("calibration frames differ in size")
        stack = np.stack(ycc)  # N, h, w, 3
        self._ref = np.ascontiguousarray(np.median(stack, axis=0).astype(np.uint8))
        spread = (stack[..., 1:].max(axis=0).astype(np.int16) - stack[..., 1:].min(axis=0)).max(axis=-1)  # flicker / compression noise
        # diff is an integer, so `diff > delta + spread` is `diff > floor(delta + spread)`; kept as uint8 for cv2.compare
        self._tol = np.ascontiguousarray(np.minimum(np.floor(self.cfg.chroma_delta + spread), 255).astype(np.uint8))
        self._shape = ycc[0].shape[:2]
        self._zone = None
        self.reset()

    def reset(self) -> None:
        """Forget the debounce state (not the reference)."""
        self._pos_run, self._last_pos_t, self._stopped = 0, None, False

    # -- per frame -------------------------------------------------------------------------------------------------
    def update(self, color: np.ndarray, t: float | None = None) -> GuardState:
        t0 = time.perf_counter()
        t = t0 if t is None else t
        cfg = self.cfg
        if self._ref is None and cfg.require_calibration:
            return GuardState(True, "not calibrated", t=t, ms=(time.perf_counter() - t0) * 1e3)
        ycc = self._ycrcb(color)
        h, w = ycc.shape[:2]
        if self._ref is not None and (h, w) != self._shape:
            raise ValueError(f"frame size changed since calibration ({(h, w)} vs {self._shape}); calibrate again")
        # cv2-only from here on: every step is one SIMD/IPP-vectorised call on a ~19 kB image (no numpy temporaries)
        skin = cv2.inRange(ycc, self._lo, self._hi)  # 255 where skin-like
        if self._ref is not None:
            d = cv2.absdiff(ycc, self._ref)
            dm = cv2.max(cv2.extractChannel(d, 1), cv2.extractChannel(d, 2))  # largest of |dCr|, |dCb|
            cv2.bitwise_and(skin, cv2.compare(dm, self._tol, cv2.CMP_GT), dst=skin)
        zone = self._zone_mask(h, w)
        if zone is not None:
            cv2.bitwise_and(skin, zone, dst=skin)
        mask = cv2.morphologyEx(skin, cv2.MORPH_OPEN, self._kernel)
        area, bbox = self._largest_blob(mask)
        frac = area / float(h * w)
        hand = frac >= cfg.min_area_frac
        if not hand:
            bbox = None
        else:
            sx, sy = color.shape[1] / w, color.shape[0] / h
            bbox = (int(bbox[0] * sx), int(bbox[1] * sy), int(bbox[2] * sx), int(bbox[3] * sy))

        # debounce: stop after `trip_frames` positives in a row, release after `clear_s` of continuous negatives
        if hand:
            self._pos_run += 1
            self._last_pos_t = t
            if self._pos_run >= cfg.trip_frames:
                self._stopped = True
        else:
            self._pos_run = 0
            if self._stopped and (self._last_pos_t is None or t - self._last_pos_t >= cfg.clear_s):
                self._stopped = False
        reason = "" if not self._stopped else ("hand" if hand else "hand (hold-off)")
        return GuardState(self._stopped, reason, hand, frac, bbox, (time.perf_counter() - t0) * 1e3, t, self.calibrated)

    # -- internals -------------------------------------------------------------------------------------------------
    def _ycrcb(self, color: np.ndarray) -> np.ndarray:
        h, w = color.shape[:2]
        pw = min(self.cfg.proc_width, w)
        ph = max(1, round(h * pw / w))
        if self.cfg.fast_downscale and w >= 6 * pw:
            color = cv2.resize(color, (2 * pw, 2 * ph), interpolation=cv2.INTER_NEAREST)
        small = cv2.resize(color, (pw, ph), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)

    def _zone_mask(self, h: int, w: int) -> np.ndarray | None:
        if not self.cfg.zone:
            return None
        if self._zone is None or self._zone.shape != (h, w):
            m = np.zeros((h, w), np.uint8)
            pts = (np.array(self.cfg.zone, np.float64) * [w, h]).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
            self._zone = m * 255
        return self._zone

    @staticmethod
    def _largest_blob(mask: np.ndarray) -> tuple[int, tuple[int, int, int, int]]:
        if not cv2.countNonZero(mask):
            return 0, (0, 0, 0, 0)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh, a = stats[i]
        return int(a), (int(x), int(y), int(bw), int(bh))
