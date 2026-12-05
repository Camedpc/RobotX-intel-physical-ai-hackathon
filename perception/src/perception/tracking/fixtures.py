"""Bowls are fixtures: helpers that tie detections to a bowl's remembered footprint.

When the arm passes over a bowl it cuts it into pieces. The colour detector then reports the biggest
piece as the bowl and the rest as stray "cubes" or extra bowls. Because the bowl does not move, the
tracker keeps the footprint it had when it was fully visible (`Track.ref_mask`) and uses it to put the
pieces back together (`merge_detections`) instead of issuing new ids for them.
"""

from __future__ import annotations

import cv2
import numpy as np

from .types import Detection, ObjectClass


def overlap_frac(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of mask `a` that lies inside mask `b`."""
    n = np.count_nonzero(a)  # count_nonzero: same count as .sum() on a bool mask, several times faster
    return float(np.count_nonzero(a & b)) / n if n else 0.0


def merge_detections(parts: list[Detection], cls: ObjectClass, hue: float | None = None) -> Detection:
    """One detection that is the union of `parts` (pieces of the same object)."""
    mask = np.logical_or.reduce([p.mask for p in parts])
    m8 = mask.astype(np.uint8)
    mom = cv2.moments(m8, binaryImage=True)
    area = float(mom["m00"])
    if hue is None:  # hue of the biggest piece: small fragments carry the most noise
        hue = max(parts, key=lambda p: p.area).hue
    return Detection(
        cls=cls,
        mask=mask,
        centroid=(mom["m10"] / area, mom["m01"] / area),
        area=area,
        hue=float(hue),
        bbox=tuple(int(v) for v in cv2.boundingRect(m8)),
    )

