"""Data types shared by the detector, tracker and renderer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class ObjectClass(str, Enum):
    CUBE = "cube"
    BASKET = "basket"


class TrackState(str, Enum):
    VISIBLE = "visible"  # seen recently at its position
    OCCLUDED = "occluded"  # hidden in place: something covers its last position
    MOVED_UNSEEN = "moved_unseen"  # its last position is visible and empty: it left
    HELD = "held"  # carried by the gripper (needs gripper_xy input)
    IN_BASKET = "in_basket"  # vanished over / released into a basket


@dataclass
class Detection:
    """One object found in a single frame. Pixel coordinates, full-frame mask."""

    cls: ObjectClass
    mask: np.ndarray  # bool, HxW
    centroid: tuple[float, float]  # (x, y)
    area: float
    hue: float  # OpenCV scale, 0..180, circular
    bbox: tuple[int, int, int, int]  # x, y, w, h


@dataclass
class DetectionResult:
    detections: list[Detection]
    # Pixels that can hide objects but are not tracked objects (arm, hand, cables...).
    occluders: np.ndarray | None = None  # bool, HxW


@dataclass
class Track:
    """A persistent object. `id` is unique per class and never reused."""

    id: int
    cls: ObjectClass
    hue: float
    centroid: tuple[float, float]
    mask: np.ndarray  # last seen mask
    ref_mask: np.ndarray  # mask from when the object was (nearly) fully visible
    area: float
    max_area: float
    state: TrackState
    first_frame: int
    last_seen: int
    seen: bool = False  # detected in the current frame
    last_seen_t: float = 0.0  # time (seconds) of the last detection; drives forgetting
    lost_at: int | None = None
    container: int | None = None  # basket id, for cubes
    ref_depth: float | None = None
    uncovered_misses: int = 0
    covered_misses: int = 0  # consecutive undetected updates with the spot covered (debounces OCCLUDED)
    following: bool = False  # currently followed through an oversized view (carried toward the camera)
    speed: float = 0.0  # px/s between its last two detections (0 for a new track)
    show_last: bool = False  # VISIBLE but undetected for a moment: the masked view still paints its last mask
    held_in_basket_frames: int = 0
    # Set when this id was re-acquired by colour and other lost tracks of the same colour
    # could equally have been it (duplicate bricks). Informational; expires after a while.
    ambiguous_with: tuple[str, ...] = ()
    reclaimed_at: int = -1
    area_hist: deque = field(default_factory=lambda: deque(maxlen=30))  # areas when detected
    metric_hist: deque = field(default_factory=lambda: deque(maxlen=30))  # area x depth^2 when detected (real size)

    @property
    def ref_area(self) -> float:
        """Typical apparent size: the median over recent sightings. Unlike `max_area` it is not
        inflated by one merged or oversized blob, and not deflated by partial occlusion."""
        return float(np.median(self.area_hist)) if self.area_hist else self.area

    @property
    def ref_metric(self) -> float | None:
        """Typical real size (pixel area x depth^2, which is perspective-free), or None without depth."""
        return float(np.median(self.metric_hist)) if self.metric_hist else None

    @property
    def key(self) -> str:
        return f"{self.cls.value}:{self.id}"
