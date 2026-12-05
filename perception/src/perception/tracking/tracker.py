"""Scene tracker: persistent ids for cubes and baskets, robust to occlusion.

Design: a scene memory, not a motion tracker. Objects mostly sit still, so a
track whose object is not detected is *kept*, and we decide why it is missing:

  covered      -> OCCLUDED      keep id + position; only a detection near that
                                position can be it (a same-colour cube appearing
                                elsewhere is a NEW cube)
  visible+empty-> MOVED_UNSEEN  it left (human, robot); any new same-colour
                                detection may reclaim the id (colour = identity)
  near gripper -> HELD          carried by the arm (needs gripper_xy input)
  over basket  -> IN_BASKET     in a basket; reclaimable the same way

New detections go through a tentative stage (confirm_frames) so noise never
burns ids. A track undetected for more than `forget_after_s` (5 s) is forgotten and its number freed;
new objects take the lowest free number per class.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .colour import blend_hue, hue_distance
from .detector import Detector
from .occlusion import coverage_fraction, depth_covered, dilate_mask, mask_depth
from .table import TablePlane
from .types import Detection, ObjectClass, Track, TrackState

_ACTIVE = (TrackState.VISIBLE, TrackState.OCCLUDED)
_CLAIMABLE = (TrackState.MOVED_UNSEEN, TrackState.HELD, TrackState.IN_BASKET)


@dataclass
class ClassConfig:
    # Max centroid jump for a match = max(gate_frac * image width, gate_size_mult * sqrt(object area)).
    # The size term keeps the gate proportional to how big the object looks, so it stays tight for
    # small far-away bricks (perspective) and does not reach a neighbouring same-colour brick.
    gate_frac: float
    gate_size_mult: float = 0.0
    confirm_frames: int = 3  # detections needed before a new id is issued
    tentative_max_misses: int = 1
    vanish_frames: int = 5  # uncovered, undetected frames before a track is declared gone


@dataclass
class TrackerConfig:
    hue_threshold: float = 15.0  # max hue distance (OpenCV units) to be "the same colour"
    cover_fraction: float = 0.25  # share of the object's area that must be covered
    cover_dilate_frac: float = 0.01  # grow coverers a little (edges, shadows)
    depth_drop: float = 0.02  # closer-than-reference depth that counts as covered (depth units)
    grab_radius_frac: float = 0.08  # how near the gripper must be to count as holding
    release_frames: int = 10  # frames a held cube stays over a basket before IN_BASKET
    hue_ema: float = 0.1  # colour update rate (only from nearly-complete views)
    # Duplicate bricks: among lost tracks whose colour matches within this many hue units of the
    # best match, colour says nothing, so the nearest one (position memory) wins.
    colour_tie_tolerance: float = 4.0
    ambiguity_ttl: int = 120  # frames after a re-acquisition during which `ambiguous_with` is kept
    # With depth: anything this much closer to the camera than the table plane (metres) can hide
    # a brick (hand, arm, held object). Bricks themselves are ~3 cm, so stay above that.
    occluder_height: float = 0.05
    # A detection much bigger than the brick it would match is a hand/arm (or a brick lifted
    # toward the camera), not that brick: it must not take over the track, nor spawn a new one.
    max_area_ratio: float = 2.5
    # A track that has not been detected for more than this many seconds is forgotten (deleted, and its
    # number is free for the next new object). Real time, not frames, so it does not depend on the
    # processing rate. None keeps hidden tracks forever.
    forget_after_s: float | None = 5.0
    cube: ClassConfig = field(default_factory=lambda: ClassConfig(gate_frac=0.02, gate_size_mult=1.8))
    basket: ClassConfig = field(default_factory=lambda: ClassConfig(gate_frac=0.04, gate_size_mult=0.6, vanish_frames=15))


@dataclass
class _Tentative:
    det: Detection
    hits: int = 1
    misses: int = 0


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _greedy(pairs: list[tuple[float, int, int]]) -> list[tuple[int, int]]:
    """Global lowest-cost-first matching. Fine for the handful of objects on a table."""
    used_a: set[int] = set()
    used_b: set[int] = set()
    out = []
    for _, a, b in sorted(pairs):
        if a in used_a or b in used_b:
            continue
        used_a.add(a)
        used_b.add(b)
        out.append((a, b))
    return out


class SceneTracker:
    def __init__(
        self,
        detector: Detector,
        config: TrackerConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.detector = detector
        self.cfg = config or TrackerConfig()
        self.clock = clock  # seconds; pass `t=` to update() instead when replaying a recording
        self.frame_idx = -1
        self._now = 0.0
        self.forgotten: list[str] = []  # keys forgotten by the most recent update()
        self._tracks: dict[tuple[ObjectClass, int], Track] = {}
        self._tentatives: dict[ObjectClass, list[_Tentative]] = {c: [] for c in ObjectClass}
        self._blob_trail: dict[ObjectClass, list[tuple[tuple[float, float], int]]] = {c: [] for c in ObjectClass}
        self.table: TablePlane | None = None  # set by calibrate() when depth is available
        self._static_dark: np.ndarray | None = None  # permanent dark clutter (colour-only occluder fallback)
        self._static_tall: np.ndarray | None = None  # permanent tall clutter (depth occluders)

    # ---- public API -------------------------------------------------------

    def calibrate(self, bgr: np.ndarray, depth: np.ndarray | None = None, table_mask: np.ndarray | None = None) -> None:
        """Learn what is permanent. Call once on a representative frame: arm parked, no hands.

        * With depth: fits the table plane (so detections get a height above the table, hands/arms/tall
          clutter can be told from bricks, and bricks in bowls show as bumps), and remembers tall things
          that are always there so they never count as occluders.
        * Without depth: remembers always-dark things (cases, headphones, cables) so they never count as
          occluders. A white arm over a white table is invisible to colour; only depth sees it.
        `table_mask` (bool, HxW) restricts the plane fit to the table if walls/floor fill much of the view.
        """
        k = int(self.cfg.cover_dilate_frac * bgr.shape[1])
        res = self.detector.detect(bgr)
        self._static_dark = dilate_mask(res.occluders, k) if res.occluders is not None else None
        if depth is not None:
            self.table = TablePlane.fit(depth, table_mask)
            tall = np.nan_to_num(self.table.height(depth), nan=0.0) > self.cfg.occluder_height
            self._static_tall = dilate_mask(tall, k)

    def _occluders(self, res, height: np.ndarray | None, k: int) -> np.ndarray | None:
        """Pixels that can hide a brick right now, minus the permanent clutter learned in calibrate()."""
        if height is not None:  # depth is the reliable cue (sees white arms, ignores dark clutter)
            occ = np.nan_to_num(height, nan=0.0) > self.cfg.occluder_height
            static = self._static_tall
        else:
            occ, static = res.occluders, self._static_dark
        if occ is None:
            return None
        if static is not None:
            occ = occ & ~static
        return dilate_mask(occ, k) if height is not None else occ

    @property
    def tracks(self) -> list[Track]:
        return sorted(self._tracks.values(), key=lambda t: (t.cls.value, t.id))

    def get(self, key: str) -> Track | None:
        cls, _, i = key.partition(":")
        return self._tracks.get((ObjectClass(cls), int(i)))

    def update(
        self,
        bgr: np.ndarray,
        depth: np.ndarray | None = None,
        occluders: np.ndarray | None = None,
        gripper_xy: tuple[float, float] | None = None,
        t: float | None = None,
    ) -> list[Track]:
        """Process one frame.

        t:          time of this frame in seconds. Defaults to the tracker's clock (wall time); pass the
                    video timestamp when replaying a recording so "hidden for 5 s" means 5 s of video.
        depth:      optional, aligned to `bgr`, metres. Used for occlusion checks, and for heights
                    above the table once calibrate() has fitted the table plane.
        occluders:  optional bool mask of things that hide objects (e.g. arm from
                    forward kinematics). Defaults to depth height, else dark pixels, minus
                    whatever calibrate() learned is permanent clutter.
        gripper_xy: optional gripper position in pixels; enables HELD / IN_BASKET.
        Returns the live Track objects (all states); filter on `.state` / `.seen`.
        """
        self.frame_idx += 1
        self._now = self.clock() if t is None else t
        for tr in self._tracks.values():
            tr.seen = False
            if tr.ambiguous_with and self.frame_idx - tr.reclaimed_at >= self.cfg.ambiguity_ttl:
                tr.ambiguous_with = ()
        w = bgr.shape[1]
        height = self.table.height(depth) if (self.table is not None and depth is not None) else None
        res = self.detector.detect(bgr, height) if height is not None else self.detector.detect(bgr)
        occ = occluders if occluders is not None else self._occluders(res, height, int(self.cfg.cover_dilate_frac * w))
        for cls in (ObjectClass.BASKET, ObjectClass.CUBE):  # baskets first: cubes need them
            dets = [d for d in res.detections if d.cls is cls]
            self._update_class(cls, dets, w, occ, depth, gripper_xy)
        self._update_held(gripper_xy)
        self._forget()
        self._update_containers()
        return self.tracks

    def _forget(self) -> None:
        """Delete tracks that have been undetected for longer than `forget_after_s`, whatever their state."""
        self.forgotten = []
        limit = self.cfg.forget_after_s
        if limit is None:
            return
        gone = [k for k, tr in self._tracks.items() if not tr.seen and self._now - tr.last_seen_t > limit]
        for k in gone:
            self.forgotten.append(self._tracks.pop(k).key)
        if not gone:
            return
        gone_baskets = {i for c, i in gone if c is ObjectClass.BASKET}
        for tr in self._tracks.values():
            if tr.container in gone_baskets:
                tr.container = None
            if tr.ambiguous_with:
                tr.ambiguous_with = tuple(k for k in tr.ambiguous_with if k not in self.forgotten)

    def swap_ids(self, a: str, b: str) -> None:
        """Manual fix for a wrong guess between two same-class tracks, e.g. swap_ids("cube:1", "cube:2")."""
        ta, tb = self.get(a), self.get(b)
        if ta is None or tb is None or ta.cls is not tb.cls:
            raise KeyError(f"swap_ids needs two existing tracks of the same class: {a!r}, {b!r}")
        old_a, old_b = ta.id, tb.id
        ta.id, tb.id = old_b, old_a
        self._tracks[(ta.cls, ta.id)], self._tracks[(tb.cls, tb.id)] = ta, tb
        ta.ambiguous_with = tb.ambiguous_with = ()
        if ta.cls is ObjectClass.BASKET:  # cubes refer to baskets by id
            remap = {old_a: old_b, old_b: old_a}
            for t in self._tracks.values():
                if t.container in remap:
                    t.container = remap[t.container]

    # ---- per class --------------------------------------------------------

    def _class_cfg(self, cls: ObjectClass) -> ClassConfig:
        return self.cfg.cube if cls is ObjectClass.CUBE else self.cfg.basket

    def _update_class(self, cls, dets, w, occ, depth, gripper_xy) -> None:
        cc = self._class_cfg(cls)
        hue_thr = self.cfg.hue_threshold

        # 1. Match detections to tracks that are still "in place" (visible or hidden in place).
        active = [t for t in self._tracks.values() if t.cls is cls and t.state in _ACTIVE]
        pairs = []
        for ti, t in enumerate(active):
            gate = self._gate(cc, w, t.ref_area)
            for di, d in enumerate(dets):
                dist, hd = _dist(t.centroid, d.centroid), hue_distance(t.hue, d.hue)
                if dist <= gate and hd <= hue_thr and d.area <= self.cfg.max_area_ratio * t.ref_area:
                    pairs.append((dist / gate + hd / hue_thr, ti, di))
        matched = _greedy(pairs)
        matched_t = {ti for ti, _ in matched}
        matched_d = {di for _, di in matched}
        for ti, di in matched:
            self._observe(active[ti], dets[di], depth)

        # 2. Unmatched detections -> tentative tracks -> (reclaimed | new) id after confirmation.
        #    Oversized blobs next to an existing brick are hands/arms: they only act as coverers (step 3).
        #    Once ignored, such a blob keeps being ignored as it travels (a hand carrying a brick away),
        #    so it does not turn into a brand-new brick the moment it leaves the neighbourhood.
        trail = self._blob_trail[cls]
        free, ignored = [], []
        for i, d in enumerate(dets):
            if i in matched_d:
                continue
            on_trail = any(_dist(p, d.centroid) <= self._gate(cc, w, d.area) for p, _ in trail)
            if on_trail or self._oversized_near_track(d, active, cc, w):
                ignored.append((d.centroid, self.frame_idx))
            else:
                free.append(d)
        self._blob_trail[cls] = ignored + [(p, f) for p, f in trail if self.frame_idx - f < 2 and (p, f) not in ignored]
        self._update_tentatives(cls, cc, w, free, depth)

        # 3. Tracks with no detection: hidden in place, or gone?
        coverers = self._coverers(dets, occ, w)
        for ti, t in enumerate(active):
            if ti in matched_t:
                continue
            covered = coverage_fraction(t.ref_mask, coverers) >= self.cfg.cover_fraction or depth_covered(
                depth, t.ref_mask, t.ref_depth, self.cfg.depth_drop
            )
            if covered:
                t.uncovered_misses = 0
                if self._gripper_near(t, gripper_xy, w):
                    self._set_lost(t, TrackState.HELD)
                else:
                    t.state = TrackState.OCCLUDED
            else:
                t.uncovered_misses += 1
                if t.uncovered_misses >= cc.vanish_frames:
                    self._vanish(t, gripper_xy, w)

    def _oversized_near_track(self, d: Detection, active: list[Track], cc: ClassConfig, w: int) -> bool:
        return any(
            d.area > self.cfg.max_area_ratio * t.ref_area and _dist(t.centroid, d.centroid) <= 2 * self._gate(cc, w, t.ref_area)
            for t in active
        )

    @staticmethod
    def _gate(cc: ClassConfig, w: int, area: float) -> float:
        return max(cc.gate_frac * w, cc.gate_size_mult * math.sqrt(max(area, 0.0)))

    def _coverers(self, dets, occ, w) -> np.ndarray | None:
        """Pixels that can hide an object: arm/hand mask and other same-class objects."""
        masks = [d.mask for d in dets]
        if occ is not None:
            masks.append(occ)
        if not masks:
            return None
        union = np.logical_or.reduce(masks)
        return dilate_mask(union, int(self.cfg.cover_dilate_frac * w))

    # ---- tentative tracks -------------------------------------------------

    def _update_tentatives(self, cls, cc, w, free_dets, depth) -> None:
        tents = self._tentatives[cls]
        pairs = []
        for ti, t in enumerate(tents):
            gate = 0.5 * self._gate(cc, w, t.det.area)
            for di, d in enumerate(free_dets):
                dist, hd = _dist(t.det.centroid, d.centroid), hue_distance(t.det.hue, d.hue)
                if dist <= gate and hd <= self.cfg.hue_threshold:
                    pairs.append((dist, ti, di))
        matched = _greedy(pairs)
        matched_t = {ti for ti, _ in matched}
        matched_d = {di for _, di in matched}
        for ti, di in matched:
            tents[ti].det = free_dets[di]
            tents[ti].hits += 1
            tents[ti].misses = 0
        for ti, t in enumerate(tents):
            if ti not in matched_t:
                # A miss also costs a hit, so on/off flicker never accumulates to a confirmation.
                t.misses += 1
                t.hits -= 1
        new = [_Tentative(d) for di, d in enumerate(free_dets) if di not in matched_d]
        tents = [t for t in tents if t.misses <= cc.tentative_max_misses and t.hits > 0] + new

        confirmed = sorted((t for t in tents if t.hits >= cc.confirm_frames), key=lambda t: t.det.centroid)
        keep = [t for t in tents if t.hits < cc.confirm_frames]
        for t in confirmed:
            if not self._confirm(cls, t.det, depth):
                t.hits = cc.confirm_frames  # hold: stay tentative until the same-colour track resolves
                keep.append(t)
        self._tentatives[cls] = keep

    def _confirm(self, cls, det, depth) -> bool:
        """Colour is identity: reuse the id of a lost same-colour track, else issue a new id.

        Returns False (and does nothing) to ask the caller to hold the detection: a same-colour track
        is currently missing from a spot that is visible and empty but has not been declared gone
        yet (vanish_frames). That brick may be this very detection (moved while we were looking
        away), so issuing a new id now would split one brick into two."""
        lost = [t for t in self._tracks.values() if t.cls is cls and t.state in _CLAIMABLE]
        cands = [(hue_distance(t.hue, det.hue), t) for t in lost]
        cands = [(hd, t) for hd, t in cands if hd <= self.cfg.hue_threshold]
        if cands:
            best_hd = min(hd for hd, _ in cands)
            # Same colour (within tolerance) tells us nothing about *which* one: use position
            # memory, then recency. Hue noise must not outvote distance.
            pool = [t for hd, t in cands if hd <= best_hd + self.cfg.colour_tie_tolerance]
            pool.sort(key=lambda t: (_dist(t.centroid, det.centroid), -(t.lost_at or 0)))
            best = pool[0]
            self._observe(best, det, depth)
            best.ambiguous_with = tuple(t.key for t in pool[1:])
            best.reclaimed_at = self.frame_idx
            return True
        in_limbo = [
            t for t in self._tracks.values()
            if t.cls is cls and t.state in _ACTIVE and not t.seen and t.uncovered_misses > 0
            and hue_distance(t.hue, det.hue) <= self.cfg.hue_threshold
        ]
        if in_limbo:
            return False
        tid = 1  # lowest free number: forgotten tracks give theirs back, so cube numbers stay small
        while (cls, tid) in self._tracks:
            tid += 1
        t = Track(
            id=tid, cls=cls, hue=det.hue, centroid=det.centroid, mask=det.mask, ref_mask=det.mask,
            area=det.area, max_area=det.area, state=TrackState.VISIBLE,
            first_frame=self.frame_idx, last_seen=self.frame_idx,
        )
        self._tracks[(cls, tid)] = t
        self._observe(t, det, depth)
        return True

    # ---- state transitions ------------------------------------------------

    def _observe(self, t: Track, d: Detection, depth) -> None:
        t.centroid, t.mask, t.area = d.centroid, d.mask, d.area
        t.area_hist.append(d.area)
        t.state, t.seen, t.last_seen = TrackState.VISIBLE, True, self.frame_idx
        t.last_seen_t = self._now
        t.uncovered_misses, t.lost_at, t.held_in_basket_frames = 0, None, 0
        t.max_area = max(t.max_area, d.area)
        if d.area >= 0.8 * t.max_area:  # nearly complete view: refresh reference + colour
            t.ref_mask = d.mask
            t.hue = d.hue if t.first_frame == self.frame_idx else blend_hue(t.hue, d.hue, self.cfg.hue_ema)
            if depth is not None:
                t.ref_depth = mask_depth(depth, d.mask)

    def _set_lost(self, t: Track, state: TrackState) -> None:
        t.state = state
        t.lost_at = self.frame_idx

    def _gripper_near(self, t: Track, gripper_xy, w) -> bool:
        return (
            t.cls is ObjectClass.CUBE
            and gripper_xy is not None
            and _dist(t.centroid, gripper_xy) <= self.cfg.grab_radius_frac * w
        )

    def _vanish(self, t: Track, gripper_xy, w) -> None:
        if self._gripper_near(t, gripper_xy, w):
            self._set_lost(t, TrackState.HELD)
            return
        basket = self._basket_at(t.centroid) if t.cls is ObjectClass.CUBE else None
        if basket is not None:
            t.container = basket.id
            self._set_lost(t, TrackState.IN_BASKET)
        else:
            self._set_lost(t, TrackState.MOVED_UNSEEN)

    def _update_held(self, gripper_xy) -> None:
        if gripper_xy is None:
            return
        for t in self._tracks.values():
            if t.state is not TrackState.HELD:
                continue
            t.centroid = gripper_xy
            basket = self._basket_at(gripper_xy)
            t.held_in_basket_frames = t.held_in_basket_frames + 1 if basket else 0
            if basket and t.held_in_basket_frames >= self.cfg.release_frames:
                t.container = basket.id
                t.state = TrackState.IN_BASKET

    def _update_containers(self) -> None:
        for t in self._tracks.values():
            if t.cls is ObjectClass.CUBE and t.state is TrackState.VISIBLE:
                b = self._basket_at(t.centroid)
                t.container = b.id if b else None

    def _basket_at(self, pt: tuple[float, float]) -> Track | None:
        x, y = int(round(pt[0])), int(round(pt[1]))
        for b in self._tracks.values():
            if b.cls is not ObjectClass.BASKET or b.state not in _ACTIVE:
                continue
            h, w = b.ref_mask.shape
            if 0 <= y < h and 0 <= x < w and b.ref_mask[y, x]:
                return b
        return None
