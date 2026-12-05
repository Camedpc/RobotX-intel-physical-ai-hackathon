"""Scene tracker: persistent ids for cubes and baskets, robust to occlusion.

Design: a scene memory, not a motion tracker. Objects mostly sit still, so a
track whose object is not detected is *kept*, and we decide why it is missing:

  covered      -> OCCLUDED      keep id + position; only a detection near that
                                position can be it (a same-colour cube appearing
                                elsewhere is a NEW cube) - unless it touches the
                                very arm / hand that covers the spot: carried off
  visible+empty-> MOVED_UNSEEN  it left (human, robot); any new same-colour
                                detection may reclaim the id (colour = identity)
  near gripper -> HELD          carried by the arm (needs gripper_xy input)
  over basket  -> IN_BASKET     in a basket; reclaimable the same way

New detections go through a tentative stage (confirm_frames) so noise never
burns ids. A track undetected for more than `forget_after_s` (5 s) is forgotten and its number freed;
new objects take the lowest free number per class. Bowls are fixtures: they are matched by overlap with
their remembered footprint, pieces cut off by the arm are merged back, and they are never forgotten.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .colour import blend_hue, hue_distance
from .detector import Detector
from .fixtures import merge_detections, overlap_frac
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
    # Covered, undetected updates in a row before a visible track is declared OCCLUDED. A brick that is only
    # partly hidden (arm shadow, gripper edge) flickers in and out of detection; without this the state
    # flips on every dropout. A detection brings it back to VISIBLE at once.
    occlude_frames: int = 3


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
    # Bowls do not walk away: by default they are never forgotten, only cubes are (see forget_after_s).
    forget_baskets: bool = False
    # A VISIBLE track undetected for at most this long (seconds) is still painted from its last mask in the
    # masked view (a confirmed OCCLUDED one is not: it would paint whatever hides it), so a brick that drops out for a moment does not blink to grey in the VLA's image.
    hold_s: float = 0.5
    min_plane_inliers: float = 0.4  # a table plane must fit at least this share of the table area (ROI)
    # Fail-safe for the depth height gate: if blobs are being dropped as "too tall" and NOTHING is accepted for this
    # many updates in a row, the table plane is wrong (any camera pose can break it): heights are switched off
    # (colour + depth-cover only) until the next calibration, instead of detecting nothing at all.
    height_gate_patience: int = 8
    hold_max_speed: float = 80.0  # px/s: only a (nearly) still brick is held; a moving one would leave a trail
    # A bowl cut into pieces by the arm: same-hue pieces lying (>= fragment_overlap) inside a known bowl's
    # footprint are put back together while the bowl's own detection is smaller than
    # fragment_deficit x its usual area. A bowl-shaped blob inside a *complete* bowl stays a cube.
    fragment_hue: float = 8.0
    fragment_overlap: float = 0.6
    fragment_deficit: float = 0.8
    footprint_refresh: float = 0.95  # bowls: refresh the remembered footprint only from views this complete
    basket_overlap: float = 0.5  # a bowl detection with this share inside a bowl's footprint is that bowl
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
        # Why the tracker did what it did in the most recent update(): dicts {"kind", "key", "info"}.
        # Kinds: NEW (id issued), RECLAIM (a lost id taken back by colour), STATE (state change), FORGOT,
        # ABSORB (bowl pieces merged back), IGNORED (a detection that was deliberately not turned into an
        # object), SWAP. The recorder writes them to the events log; scripts print them.
        self.events: list[dict] = []
        self._z_cache: dict[int, float | None] = {}
        self._height_gate = True  # False: the table plane proved unusable, heights are not applied
        self._all_rejected = 0
        self._absorbing: dict[str, int] = {}  # bowls currently put back together from pieces -> updates so far
        self._tracks: dict[tuple[ObjectClass, int], Track] = {}
        self._tentatives: dict[ObjectClass, list[_Tentative]] = {c: [] for c in ObjectClass}
        self._blob_trail: dict[ObjectClass, list[tuple[tuple[float, float], int]]] = {c: [] for c in ObjectClass}
        self.table: TablePlane | None = None  # set by calibrate() when depth is available
        self._static_dark: np.ndarray | None = None  # permanent dark clutter (colour-only occluder fallback)
        self._static_tall: np.ndarray | None = None  # permanent tall clutter (depth occluders)
        self._occ: np.ndarray | None = None  # occluders of the current frame (arm / hand mask)
        self._occ_labels: np.ndarray | None = None  # connected components of _occ, made on demand

    # ---- public API -------------------------------------------------------

    def calibrate(self, bgr: np.ndarray, depth: np.ndarray | None = None, table_mask: np.ndarray | None = None) -> None:
        """Learn what is permanent. Call once on a representative frame: arm parked, no hands.

        * With depth: fits the table plane (so detections get a height above the table, hands/arms/tall
          clutter can be told from bricks, and bricks in bowls show as bumps), and remembers tall things
          that are always there so they never count as occluders. The fit is done INSIDE the detector's ROI
          (the table you drew) when there is one: a wall or shelf bigger than the table would otherwise win
          the RANSAC, every object would look a metre "too tall" and be dropped. A plane that fits less than
          `min_plane_inliers` of the table area is rejected (ValueError: colour-only calibration).
        * Without depth: remembers always-dark things (cases, headphones, cables) so they never count as
          occluders. A white arm over a white table is invisible to colour; only depth sees it.
        `table_mask` (bool, HxW) restricts the plane fit to the table if walls/floor fill much of the view.
        """
        learn = getattr(self.detector, "learn_table_brightness", None)
        if learn is not None:
            learn(bgr)  # how bright the table is with these camera settings: the brightness gates follow it
        self.table, self._static_tall = None, None  # a failed depth calibration must not leave an old plane behind
        self._height_gate, self._all_rejected = True, 0
        k = int(self.cfg.cover_dilate_frac * bgr.shape[1])
        res = self.detector.detect(bgr)
        self._static_dark = dilate_mask(res.occluders, k) if res.occluders is not None else None
        if depth is not None:
            if table_mask is None and hasattr(self.detector, "roi_mask"):
                table_mask = self.detector.roi_mask(*depth.shape[:2])
            plane = TablePlane.fit(depth, table_mask)
            share = plane.inlier_fraction(depth, table_mask)
            if share < self.cfg.min_plane_inliers:
                raise ValueError(f"the fitted table plane matches only {share:.0%} of the table area "
                                 "(wall or clutter in view?): draw the ROI on the table and calibrate again")
            self.table = plane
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

    def _emit(self, kind: str, key: str, info: str = "") -> None:
        self.events.append({"kind": kind, "key": key, "info": info})

    def reset(self) -> None:
        """Forget every track, tentative object and learned trail: a fresh scene (ids start again at 1).

        What `calibrate()` learned (table plane, permanent clutter) is kept. The live app does this on Calibrate,
        which is pressed with a clear table: whatever was tracked before (e.g. before the camera was moved) is stale."""
        self._tracks.clear()
        self._tentatives = {c: [] for c in ObjectClass}
        self._blob_trail = {c: [] for c in ObjectClass}
        self._absorbing.clear()
        self._height_gate, self._all_rejected = True, 0
        self.forgotten, self.events = [], []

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
        self.events = []
        self._z_cache: dict[int, float | None] = {}  # depth under each detection, computed on demand
        states_before = {k: tr.state for k, tr in self._tracks.items()}
        for tr in self._tracks.values():
            tr.seen = False
            if tr.ambiguous_with and self.frame_idx - tr.reclaimed_at >= self.cfg.ambiguity_ttl:
                tr.ambiguous_with = ()
        w = bgr.shape[1]
        height = self.table.height(depth) if (self.table is not None and depth is not None and self._height_gate) else None
        res = self.detector.detect(bgr, height) if height is not None else self.detector.detect(bgr)
        if height is not None:
            if getattr(self.detector, "rejected_tall", 0) > 0 and not res.detections:
                self._all_rejected += 1
                if self._all_rejected >= self.cfg.height_gate_patience:
                    self._height_gate, height = False, None
                    self._emit("DEPTH-OFF", "-", f"{self.detector.rejected_tall} blob(s) dropped as too tall and nothing accepted for "
                               f"{self._all_rejected} updates: the table plane is wrong, heights are off until the next calibration")
                    res = self.detector.detect(bgr)
            else:
                self._all_rejected = 0
        occ = occluders if occluders is not None else self._occluders(res, height, int(self.cfg.cover_dilate_frac * w))
        self._occ, self._occ_labels = occ, None
        detections = self._absorb_basket_fragments(res.detections)
        for cls in (ObjectClass.BASKET, ObjectClass.CUBE):  # baskets first: cubes need them
            dets = [d for d in detections if d.cls is cls]
            self._update_class(cls, dets, w, occ, depth, gripper_xy)
        self._update_held(gripper_xy)
        self._forget()
        self._drop_duplicate_baskets()
        self._update_containers()
        for k, tr in self._tracks.items():
            old = states_before.get(k)
            if old is not None and old is not tr.state:
                where = f" (in basket {tr.container})" if tr.container else ""
                self._emit("STATE", tr.key, f"{old.value} -> {tr.state.value}{where}")
        hold = self.cfg.hold_s
        for tr in self._tracks.values():
            tr.show_last = (bool(hold) and not tr.seen and tr.state is TrackState.VISIBLE
                            and self._now - tr.last_seen_t <= hold and tr.speed <= self.cfg.hold_max_speed)
        return self.tracks

    def _forget(self) -> None:
        """Delete tracks that have been undetected for longer than `forget_after_s`, whatever their state."""
        self.forgotten = []
        limit = self.cfg.forget_after_s
        if limit is None:
            return
        gone = [
            k for k, tr in self._tracks.items()
            if not tr.seen and self._now - tr.last_seen_t > limit and (tr.cls is ObjectClass.CUBE or self.cfg.forget_baskets)
        ]
        for k in gone:
            tr = self._tracks.pop(k)
            self.forgotten.append(tr.key)
            self._emit("FORGOT", tr.key, f"{tr.state.value} for {self._now - tr.last_seen_t:.1f}s, number {tr.id} is free")
        if not gone:
            return
        gone_baskets = {i for c, i in gone if c is ObjectClass.BASKET}
        for tr in self._tracks.values():
            if tr.container in gone_baskets:
                tr.container = None
            if tr.ambiguous_with:
                tr.ambiguous_with = tuple(k for k in tr.ambiguous_with if k not in self.forgotten)

    def _drop_duplicate_baskets(self) -> None:
        """A bowl that "moved" while a same-colour bowl is tracked elsewhere is a leftover, not a second bowl.

        Bowls are never forgotten (they do not walk away), so after the view changed - or the arm hid a bowl
        while an identical one was found elsewhere and got its own id - the old track would stay as a ghost forever.
        The field has one bowl per colour, so the old track is dropped as soon as its colour is seen elsewhere."""
        baskets = [t for t in self._tracks.values() if t.cls is ObjectClass.BASKET]
        for old in [t for t in baskets if t.state is TrackState.MOVED_UNSEEN and not t.seen]:
            twin = next((o for o in baskets if o is not old and o.seen and hue_distance(o.hue, old.hue) <= self.cfg.hue_threshold), None)
            if twin is None:
                continue
            self._tracks.pop((old.cls, old.id))
            self.forgotten.append(old.key)
            self._emit("FORGOT", old.key, f"moved away, and a {twin.key} of the same colour is tracked elsewhere: it was a leftover")
            for t in self._tracks.values():
                if t.container == old.id:
                    t.container = None

    def swap_ids(self, a: str, b: str) -> None:
        """Manual fix for a wrong guess between two same-class tracks, e.g. swap_ids("cube:1", "cube:2")."""
        ta, tb = self.get(a), self.get(b)
        if ta is None or tb is None or ta.cls is not tb.cls:
            raise KeyError(f"swap_ids needs two existing tracks of the same class: {a!r}, {b!r}")
        old_a, old_b = ta.id, tb.id
        ta.id, tb.id = old_b, old_a
        self._tracks[(ta.cls, ta.id)], self._tracks[(tb.cls, tb.id)] = ta, tb
        ta.ambiguous_with = tb.ambiguous_with = ()
        self._emit("SWAP", a, f"ids of {a} and {b} swapped by hand")
        if ta.cls is ObjectClass.BASKET:  # cubes refer to baskets by id
            remap = {old_a: old_b, old_b: old_a}
            for t in self._tracks.values():
                if t.container in remap:
                    t.container = remap[t.container]

    # ---- bowls are fixtures -------------------------------------------------

    def _absorb_basket_fragments(self, dets: list[Detection]) -> list[Detection]:
        """Put a bowl that the arm cut into pieces back together.

        The detector reports the biggest piece as the bowl and may report the others as stray cubes or
        as further bowls. For every bowl track that is still in place, the pieces that lie inside its
        remembered footprint (`ref_mask`, from when it was fully visible) are merged into ONE bowl
        detection, so the bowl keeps its id and no phantom cube / second bowl is created. Stray
        same-hue "cubes" are only absorbed while the bowl is incomplete (see `fragment_deficit`)."""
        cfg = self.cfg
        out = list(dets)
        active_now: set[str] = set()
        for t in sorted((t for t in self._tracks.values() if t.cls is ObjectClass.BASKET and t.state in _ACTIVE), key=lambda t: t.id):
            foot = t.ref_mask
            bparts = [
                d for d in out
                if d.cls is ObjectClass.BASKET and hue_distance(d.hue, t.hue) <= cfg.hue_threshold
                and overlap_frac(d.mask, foot) >= cfg.basket_overlap
            ]
            members = list(bparts)
            if sum(d.area for d in bparts) < cfg.fragment_deficit * float(np.count_nonzero(foot)):
                members += [
                    d for d in out
                    if d.cls is ObjectClass.CUBE and hue_distance(d.hue, t.hue) <= cfg.fragment_hue
                    and overlap_frac(d.mask, foot) >= cfg.fragment_overlap
                ]
            if not members or (len(members) == 1 and members[0].cls is ObjectClass.BASKET):
                continue  # nothing to put together
            merged = merge_detections(members, ObjectClass.BASKET, hue=max(bparts, key=lambda d: d.area).hue if bparts else None)
            active_now.add(t.key)
            if t.key not in self._absorbing:  # log the episode once, not every update
                self._emit("ABSORB", t.key, f"{len(members)} piece(s) merged back into the bowl: "
                           + ", ".join(f"{d.cls.value} area {int(d.area)}" for d in members))
            self._absorbing[t.key] = self._absorbing.get(t.key, 0) + 1
            ids = {id(d) for d in members}
            out = [d for d in out if id(d) not in ids] + [merged]
        for key in [k for k in self._absorbing if k not in active_now]:
            self._emit("ABSORBED", key, f"bowl in one piece again after {self._absorbing.pop(key)} update(s) in pieces")
        return out

    @staticmethod
    def _hidden_in_place(t: Track) -> bool:
        """Not detected and covered: OCCLUDED, or still VISIBLE but already covered (inside the debounce)."""
        return not t.seen and t.uncovered_misses == 0 and (
            t.state is TrackState.OCCLUDED or (t.state is TrackState.VISIBLE and t.covered_misses > 0)
        )

    def _occluder_labels(self) -> np.ndarray | None:
        if self._occ_labels is None and self._occ is not None:
            self._occ_labels = cv2.connectedComponents(self._occ.astype(np.uint8), connectivity=8)[1]
        return self._occ_labels

    def _attached_to_cover(self, t: Track, det: Detection, w: int) -> bool:
        """Is `det` touching the same arm / hand that currently covers the hidden track `t`?

        A brick picked up by the arm is hidden under it, then reappears in its gripper: it touches the
        occluder that was over its old spot. A same-colour brick that shows up in the open is something else."""
        labels = self._occluder_labels()
        if labels is None:
            return False
        under = np.bincount(labels[t.ref_mask])[1:] if labels[t.ref_mask].any() else np.zeros(0, int)
        need = self.cfg.cover_fraction * float(np.count_nonzero(t.ref_mask))
        cover = {i + 1 for i, n in enumerate(under) if n >= need}
        if not cover:
            return False
        near = np.unique(labels[dilate_mask(det.mask, max(2, int(self.cfg.cover_dilate_frac * w)))])
        return any(int(i) in cover for i in near if i > 0)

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
                near, closeness = dist <= gate, dist / gate
                if cls is ObjectClass.BASKET:  # a bowl is where it was: overlap beats centroid distance
                    ov = overlap_frac(d.mask, t.ref_mask)
                    near, closeness = near or ov >= self.cfg.basket_overlap, min(closeness, 1.0 - ov)
                if near and hd <= hue_thr and self._area_ratio(d, t, depth) <= self.cfg.max_area_ratio:
                    pairs.append((closeness + hd / hue_thr, ti, di))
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
            in_known_bowl = cls is ObjectClass.BASKET and any(
                overlap_frac(d.mask, t.ref_mask) >= self.cfg.basket_overlap for t in active
            )
            big = self._oversized_near_track(d, active, cc, w, depth)
            oversized = big is not None
            if oversized and cls is ObjectClass.CUBE and not in_known_bowl:
                ti = next(i for i, a in enumerate(active) if a is big)
                if ti not in matched_t:  # a brick carried toward the camera: follow it, do not ignore it
                    self._follow(big, d)
                    matched_t.add(ti)
                    continue
            if on_trail or in_known_bowl or oversized:
                reason = "inside a known bowl" if in_known_bowl else "oversized blob next to a brick (hand / arm)" if oversized else "follows an ignored blob"
                self._emit("IGNORED", cls.value, f"{reason}: at ({int(d.centroid[0])},{int(d.centroid[1])}) area {int(d.area)}")
                ignored.append((d.centroid, self.frame_idx))
            else:
                free.append(d)
        self._blob_trail[cls] = ignored + [(p, f) for p, f in trail if self.frame_idx - f < 2 and (p, f) not in ignored]
        self._update_tentatives(cls, cc, w, free, depth)

        # 3. Tracks with no detection: hidden in place, or gone?
        for ti, t in enumerate(active):
            if ti in matched_t:
                continue
            coverers = self._coverers(dets, occ, w, t.hue)
            covered = coverage_fraction(t.ref_mask, coverers) >= self.cfg.cover_fraction or depth_covered(
                depth, t.ref_mask, t.ref_depth, self.cfg.depth_drop
            )
            if covered:
                t.uncovered_misses = 0
                t.covered_misses += 1
                if self._gripper_near(t, gripper_xy, w):
                    self._set_lost(t, TrackState.HELD)
                elif t.state is TrackState.OCCLUDED or t.covered_misses >= cc.occlude_frames:
                    t.state = TrackState.OCCLUDED
                # else: a short dropout under a partly hidden object stays VISIBLE (not seen), see occlude_frames
            else:
                t.covered_misses = 0
                t.uncovered_misses += 1
                if t.uncovered_misses >= cc.vanish_frames:
                    self._vanish(t, gripper_xy, w)

    def _oversized_near_track(self, d: Detection, active: list[Track], cc: ClassConfig, w: int, depth=None) -> Track | None:
        """The track this blob is an oversized view of, if any.

        A much bigger blob next to a track is that object seen bigger (lifted toward the camera, a hand around
        it) - but only if it is the same colour; a big blob of ANOTHER colour is a new object. "Bigger" is
        measured in real size when depth is known (see `_area_ratio`): near the camera a brick looks 3x
        bigger than a far one, so pixel size alone would call every brick carried toward the camera a hand."""
        best = None
        for t in active:
            if (self._area_ratio(d, t, depth) > self.cfg.max_area_ratio
                    and _dist(t.centroid, d.centroid) <= 2 * self._gate(cc, w, t.ref_area)
                    and hue_distance(t.hue, d.hue) <= self.cfg.hue_threshold):
                if best is None or _dist(t.centroid, d.centroid) < _dist(best.centroid, d.centroid):
                    best = t
        return best

    def _z(self, d: Detection, depth) -> float | None:
        """Median depth (metres) under a detection, cached for this update."""
        if depth is None:
            return None
        key = id(d)
        if key not in self._z_cache:
            self._z_cache[key] = mask_depth(depth, d.mask)
        return self._z_cache[key]

    def _area_ratio(self, d: Detection, t: Track, depth) -> float:
        """Detection size relative to the track's usual size. With depth on both, perspective is divided out
        (real area ~ pixel area x depth^2), so a brick moved nearer to the camera is not "oversized"."""
        zd, ref = self._z(d, depth), t.ref_metric
        if zd and zd > 0 and ref:
            return d.area * zd * zd / ref
        return d.area / max(t.ref_area, 1.0)

    def _follow(self, t: Track, d: Detection) -> None:
        """Follow `t` through a view that is too big to be its usual one (lifted toward the camera, carried):
        position and outline track the blob, but the track's reference size / colour / mask are left alone."""
        if not t.following:
            self._emit("FOLLOW", t.key, f"same-colour blob {d.area / max(t.ref_area, 1.0):.1f}x its usual size at "
                       f"({int(d.centroid[0])},{int(d.centroid[1])}): followed while it is carried")
        t.following = True
        t.centroid, t.mask, t.area = d.centroid, d.mask, d.area
        t.state, t.seen = TrackState.VISIBLE, True
        t.last_seen, t.last_seen_t = self.frame_idx, self._now
        t.uncovered_misses = t.covered_misses = 0
        t.lost_at = None

    @staticmethod
    def _gate(cc: ClassConfig, w: int, area: float) -> float:
        return max(cc.gate_frac * w, cc.gate_size_mult * math.sqrt(max(area, 0.0)))

    def _coverers(self, dets, occ, w, hue: float) -> np.ndarray | None:
        """Pixels that can hide an object: the arm / hand mask and same-class objects of the SAME colour.

        A brick of another colour standing on the spot proves the hidden one is not there (it was moved,
        e.g. by a hand: the two even swap places), so it must not keep that ghost "hidden" in place."""
        masks = [d.mask for d in dets if hue_distance(d.hue, hue) <= self.cfg.hue_threshold]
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
        # Hidden in place, but under the same arm / hand that this detection touches: it was carried off.
        attached = [
            t for t in self._tracks.values()
            if t.cls is cls and self._hidden_in_place(t)
            and hue_distance(t.hue, det.hue) <= self.cfg.hue_threshold
            and self._attached_to_cover(t, det, det.mask.shape[1])
        ]
        lost += attached
        cands = [(hue_distance(t.hue, det.hue), t) for t in lost]
        cands = [(hd, t) for hd, t in cands if hd <= self.cfg.hue_threshold]
        if cands:
            best_hd = min(hd for hd, _ in cands)
            # Same colour (within tolerance) tells us nothing about *which* one: use position
            # memory, then recency. Hue noise must not outvote distance.
            pool = [t for hd, t in cands if hd <= best_hd + self.cfg.colour_tie_tolerance]
            pool.sort(key=lambda t: (_dist(t.centroid, det.centroid), -(t.lost_at or 0)))
            best = pool[0]
            was, jump = best.state, _dist(best.centroid, det.centroid)
            via = "touching the arm/hand that hid it" if any(best is a for a in attached) else "same colour"
            self._observe(best, det, depth)
            self._emit("RECLAIM", best.key, f"{was.value} -> visible, {via}, reappeared {jump:.0f}px from where it was last seen"
                       + (f", {len(pool) - 1} other candidate(s)" if len(pool) > 1 else ""))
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
        self._emit("NEW", t.key, f"at ({int(det.centroid[0])},{int(det.centroid[1])}) area {int(det.area)} hue {det.hue:.0f}")
        return True

    # ---- state transitions ------------------------------------------------

    def _observe(self, t: Track, d: Detection, depth) -> None:
        dt = self._now - t.last_seen_t
        t.speed = _dist(t.centroid, d.centroid) / dt if (t.first_frame != self.frame_idx and 0 < dt <= 1.0) else 0.0
        t.following = False
        t.centroid, t.mask, t.area = d.centroid, d.mask, d.area
        t.area_hist.append(d.area)
        if (z := self._z(d, depth)) and z > 0:
            t.metric_hist.append(d.area * z * z)
        t.state, t.seen, t.last_seen = TrackState.VISIBLE, True, self.frame_idx
        t.last_seen_t = self._now
        t.uncovered_misses, t.lost_at, t.held_in_basket_frames = 0, None, 0
        t.covered_misses = 0
        t.max_area = max(t.max_area, d.area)
        # Nearly complete view: refresh reference + colour. A bowl never moves, so its footprint is only
        # refreshed from (almost) the largest view ever seen: a bowl half hidden by the arm must not
        # shrink the footprint that is later used to put its pieces back together.
        full = self.cfg.footprint_refresh if t.cls is ObjectClass.BASKET else 0.8
        if d.area >= full * t.max_area:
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
