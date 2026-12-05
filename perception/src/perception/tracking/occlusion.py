"""Is a track's last known location currently hidden by something?

This is what separates "the cube is hidden, keep its id and position" from
"the cube is gone from a clearly visible spot".
"""

from __future__ import annotations

import cv2
import numpy as np


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def coverage_fraction(region: np.ndarray, coverers: np.ndarray | None) -> float:
    """Fraction of `region` (bool mask) lying under `coverers` (bool mask)."""
    if coverers is None:
        return 0.0
    n = np.count_nonzero(region)
    return float(np.count_nonzero(region & coverers)) / n if n else 0.0


def mask_depth(depth: np.ndarray, mask: np.ndarray) -> float | None:
    vals = depth[mask]
    vals = vals[vals > 0]
    return float(np.median(vals)) if vals.size else None


def depth_covered(depth: np.ndarray | None, region: np.ndarray, ref_depth: float | None, drop: float) -> bool:
    """True if something is now closer to the camera than the object's reference depth.

    `drop` is in the same unit as `depth` (the default config assumes metres).
    """
    if depth is None or ref_depth is None:
        return False
    cur = mask_depth(depth, region)
    return cur is not None and (ref_depth - cur) > drop
