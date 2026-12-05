"""Fast outline follower: re-finds every visible brick on EVERY camera frame, so the outline sticks to it.

The full tracker (detection + identity) takes tens of milliseconds, so it updates at 10-25 Hz and what it
reports is already a few frames old when it is drawn: on a fast arm the outline trails the brick and moves in
steps. This follower closes that gap. It does not decide identity (the tracker does); it takes the tracker's
visible cubes and, on each new camera frame, re-segments the brick's own colour in a small window around
where it is going to be (last position + last motion). A window of ~200 px costs about a millisecond.

  tracker (10-25 Hz)  ->  who is where, new objects, hidden / moved / forgotten
  follower (every frame) ->  exact outline + centroid of each visible cube on the frame being shown

Nothing is smoothed: the position is whatever the colour says on this frame. It only trusts the tracker when
it loses a brick (a few frames without finding it) or when the tracker's own detection is far from where it
follows (it has jumped to another object).

Re-acquisition (a cube that is lifted, grasped or half hidden must NOT drop out of the feed the VLA sees): a cube
the tracker has lost (hidden, in a basket, "moved") is searched for on every frame, for a few seconds, near where
it was last seen, by its own tight colour band and with a much lower size limit than the detector has - the few
red pixels of a cube sticking out of a gripper are enough. Blobs that belong to another tracked cube, and blobs of
a neighbouring bowl's colour, are not accepted. While found, the cube is reported as seen and visible, so it
stays in the masked feed; when the tracker finds it again it takes over.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .types import ObjectClass, Track, TrackState


@dataclass
class FollowConfig:
    # The follower only looks inside a small window around a brick it already knows, so it can accept darker,
    # paler and more hue-shifted pixels than the detector: a dark green brick (median brightness ~80 of 255, its
    # shaded faces ~45-70, hue drifting 64-82 in shadow) lost ~14 % of its area to the detector's gates, which
    # made the outline ragged and the colour "bad". Measured on the live recording: 92 % -> 99 % of the brick.
    hue_tol: float = 14.0  # +- around the track's hue
    min_sat: int = 60  # motion blur and shadow wash colour out
    min_sat_warm: int = 150  # red / orange: keep skin out of the window
    warm_range: float = 25.0
    min_val: int = 40
    window_mult: float = 1.6  # half window = window_mult * sqrt(area) + pad_px (around the predicted centre)
    pad_px: int = 24
    min_area_ratio: float = 0.3  # a blob smaller than this x the brick's last size is not the brick
    max_area_ratio: float = 1.8  # ... nor bigger than this x it (size changes gradually; two touching bricks are 2x)
    max_misses: int = 4  # frames the brick may be lost before the tracker's view is used again
    reset_dist_mult: float = 3.0  # tracker and follower further apart than this x sqrt(area): trust the tracker
    reset_min_px: float = 150.0
    # Re-acquiring a cube the tracker has lost (lifted, grasped, half hidden):
    reacquire_s: float = 3.0  # keep looking this long after it was lost
    reacq_min_area_ratio: float = 0.08  # a sliver of the brick is enough (the detector needs ~25 %)
    reacq_radius_mult: float = 4.0  # search radius = this x sqrt(usual area) ...
    reacq_min_radius: float = 150.0  # ... but at least this many px
    warm_tol: float = 6.0  # red / orange: a tighter hue band, so a neighbouring orange bowl is not "the red brick"


@dataclass
class _Follow:
    pos: tuple[float, float]
    vel: tuple[float, float]  # px per frame
    area: float
    mask: np.ndarray
    snap_frame: int  # the tracker frame this follows from (Track.last_seen)
    misses: int = 0


class FastLocator:
    def __init__(self, config: FollowConfig | None = None):
        self.cfg = config or FollowConfig()
        self._state: dict[str, _Follow] = {}
        self._lost: dict[str, float] = {}  # key -> when the tracker first reported it lost (for the search time limit)
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # fills studs / shading, does not bridge bricks

    def reset(self) -> None:
        self._state.clear()
        self._lost.clear()

    def refine(self, bgr: np.ndarray, tracks: list[Track], now: float | None = None) -> list[Track]:
        """The tracker's tracks with every cube's outline and centroid re-found on `bgr`.

        Cubes the tracker reports as seen and VISIBLE are followed (see above). Cubes it has LOST (hidden, moved,
        in a basket, undetected for a moment) are searched for near where they were for `reacquire_s` seconds and,
        if found, reported as seen and visible. Everything else (bowls, cubes nowhere to be found) is returned as
        it is. Tracks are copies: the tracker's own are not modified. `now` (seconds) defaults to the wall clock."""
        h, w = bgr.shape[:2]
        now = time.perf_counter() if now is None else now
        out, alive = [], set()
        seen_cubes = [t for t in tracks if t.cls is ObjectClass.CUBE and t.seen and t.state is TrackState.VISIBLE]
        for t in tracks:
            if t.cls is ObjectClass.CUBE and not (t.seen and t.state is TrackState.VISIBLE):
                found = self._reacquire(bgr, t, seen_cubes, now, h, w)
                if found is not None:
                    alive.add(t.key)
                out.append(found if found is not None else t)
                continue
            if t.cls is not ObjectClass.CUBE:
                out.append(t)
                continue
            self._lost.pop(t.key, None)
            alive.add(t.key)
            st = self._state.get(t.key)
            if st is None:
                st = self._state[t.key] = _Follow(t.centroid, (0.0, 0.0), t.area, t.mask, t.last_seen)
            elif t.last_seen != st.snap_frame:  # the tracker has a new detection: is it where we follow?
                st.snap_frame = t.last_seen
                if math.hypot(t.centroid[0] - st.pos[0], t.centroid[1] - st.pos[1]) > max(
                    self.cfg.reset_min_px, self.cfg.reset_dist_mult * math.sqrt(max(t.area, 1.0))
                ):
                    st.pos, st.vel, st.area, st.mask, st.misses = t.centroid, (0.0, 0.0), t.area, t.mask, 0
            found = self._locate(bgr, t, st, h, w)
            if found is None:
                st.misses += 1
                if st.misses > self.cfg.max_misses:  # lost: back to what the tracker says
                    del self._state[t.key]
                    out.append(t)
                else:  # a few frames: keep the last outline where it was last found
                    out.append(dataclasses.replace(t, mask=st.mask, centroid=st.pos, area=st.area))
                continue
            out.append(dataclasses.replace(t, mask=st.mask, centroid=st.pos, area=st.area))
        for key in [k for k in self._state if k not in alive]:
            del self._state[key]
        for key in [k for k in self._lost if k not in {t.key for t in tracks}]:
            del self._lost[key]
        return out

    # ---- a cube the tracker lost -----------------------------------------------------

    def _reacquire(self, bgr: np.ndarray, t: Track, seen_cubes: list[Track], now: float, h: int, w: int) -> Track | None:
        """Look for a lost cube near where it was last seen. Returns a seen+visible copy of the track, or None."""
        cfg = self.cfg
        since = self._lost.setdefault(t.key, now)
        if now - since > cfg.reacquire_s:
            self._state.pop(t.key, None)
            return None
        st = self._state.get(t.key)
        ref = max(t.ref_area, 1.0)
        pos = st.pos if st is not None else t.centroid
        half = int(max(cfg.reacq_min_radius, cfg.reacq_radius_mult * math.sqrt(ref)))
        x0, x1 = max(0, int(pos[0]) - half), min(w, int(pos[0]) + half + 1)
        y0, y1 = max(0, int(pos[1]) - half), min(h, int(pos[1]) + half + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        warm = min(t.hue, 180.0 - t.hue) <= cfg.warm_range
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr[y0:y1, x0:x1], (3, 3), 0), cv2.COLOR_BGR2HSV)
        m = self._hue_mask(hsv, t.hue, cfg.warm_tol if warm else cfg.hue_tol, cfg.min_sat_warm if warm else cfg.min_sat, cfg.min_val)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kernel_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._kernel_close)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        best, best_d = None, 1e18
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if not (cfg.reacq_min_area_ratio * ref <= a <= 2.0 * ref):
                continue
            cx, cy = cents[i][0] + x0, cents[i][1] + y0
            if any(min(abs(o.hue - t.hue), 180 - abs(o.hue - t.hue)) <= 15
                   and math.hypot(cx - o.centroid[0], cy - o.centroid[1]) < 0.7 * math.sqrt(max(o.area, 1.0)) + 0.5 * math.sqrt(a)
                   for o in seen_cubes):
                continue  # that is another brick of this colour, already tracked
            d = math.hypot(cx - pos[0], cy - pos[1])
            if d < best_d:
                best, best_d = i, d
        if best is None:
            if st is not None and st.misses < cfg.max_misses:  # a few frames: keep the outline where it was last found
                st.misses += 1
                return dataclasses.replace(t, mask=st.mask, centroid=st.pos, area=st.area, seen=True,
                                           state=TrackState.VISIBLE, following=True, container=None)
            self._state.pop(t.key, None)
            return None
        full = np.zeros((h, w), bool)
        full[y0:y1, x0:x1] = lab == best
        new = (cents[best][0] + x0, cents[best][1] + y0)
        vel = (new[0] - pos[0], new[1] - pos[1]) if st is not None else (0.0, 0.0)
        self._state[t.key] = _Follow(new, vel, float(stats[best, cv2.CC_STAT_AREA]), full, t.last_seen)
        return dataclasses.replace(t, mask=full, centroid=new, area=float(stats[best, cv2.CC_STAT_AREA]), seen=True,
                                   state=TrackState.VISIBLE, following=True, container=None)  # it is out of the bowl now

    # ---- one brick, one frame -------------------------------------------------------

    def _locate(self, bgr: np.ndarray, t: Track, st: _Follow, h: int, w: int, grow: float = 1.0) -> bool | None:
        cfg = self.cfg
        px, py = st.pos[0] + st.vel[0], st.pos[1] + st.vel[1]  # where it should be now
        half = int(grow * (cfg.window_mult * math.sqrt(max(st.area, 1.0)) + cfg.pad_px + math.hypot(*st.vel)))
        x0, x1 = max(0, int(px) - half), min(w, int(px) + half + 1)
        y0, y1 = max(0, int(py) - half), min(h, int(py) + half + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr[y0:y1, x0:x1], (3, 3), 0), cv2.COLOR_BGR2HSV)
        warm = min(t.hue, 180.0 - t.hue) <= cfg.warm_range
        lo_s = cfg.min_sat_warm if warm else cfg.min_sat
        m = self._hue_mask(hsv, t.hue, cfg.hue_tol, lo_s, cfg.min_val)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kernel_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._kernel_close)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        best, best_d = None, 1e18
        cx_pred, cy_pred = px - x0, py - y0
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if not (cfg.min_area_ratio * st.area <= a <= cfg.max_area_ratio * st.area):
                continue
            d = math.hypot(cents[i][0] - cx_pred, cents[i][1] - cy_pred)
            if d < best_d:
                best, best_d = i, d
        inner = lambda i: (  # noqa: E731  does the blob touch a window edge that is not the frame's edge?
            (stats[i, cv2.CC_STAT_LEFT] == 0 and x0 > 0) or (stats[i, cv2.CC_STAT_TOP] == 0 and y0 > 0)
            or (stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] == x1 - x0 and x1 < w)
            or (stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] == y1 - y0 and y1 < h)
        )
        if grow == 1.0 and (best is None or inner(best)):  # it moved further than the window, or is cut by it
            return self._locate(bgr, t, st, h, w, grow=2.0)
        if best is None:
            return None
        full = np.zeros((h, w), bool)
        full[y0:y1, x0:x1] = lab == best
        new = (cents[best][0] + x0, cents[best][1] + y0)
        st.vel = (new[0] - st.pos[0], new[1] - st.pos[1])
        st.pos, st.area, st.mask, st.misses = new, float(stats[best, cv2.CC_STAT_AREA]), full, 0
        return True

    @staticmethod
    def _hue_mask(hsv: np.ndarray, hue: float, tol: float, min_sat: int, min_val: int) -> np.ndarray:
        """Pixels within +-tol of `hue` (circular: red wraps around 0 / 180) that are vivid and bright enough."""
        lo, hi = hue - tol, hue + tol
        if lo < 0:
            return cv2.bitwise_or(cv2.inRange(hsv, (0, min_sat, min_val), (int(hi), 255, 255)),
                                  cv2.inRange(hsv, (int(lo + 180), min_sat, min_val), (180, 255, 255)))
        if hi > 180:
            return cv2.bitwise_or(cv2.inRange(hsv, (int(lo), min_sat, min_val), (180, 255, 255)),
                                  cv2.inRange(hsv, (0, min_sat, min_val), (int(hi - 180), 255, 255)))
        return cv2.inRange(hsv, (int(lo), min_sat, min_val), (int(hi), 255, 255))
