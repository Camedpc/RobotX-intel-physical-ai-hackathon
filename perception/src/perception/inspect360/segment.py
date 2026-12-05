"""Find the brick in a wrist frame: it is the coloured (or black-taped) blob on the grey cloth."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# The gripper fingers, fixed in the wrist image because the camera is mounted on the gripper.
GRIPPER_POLY = np.array([[95, 480], [240, 335], [296, 300], [352, 312], [430, 365], [545, 480]], np.int32)


def gripper_mask(shape=(480, 640)) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [GRIPPER_POLY], 1)
    return m


@dataclass
class Blob:
    hull: np.ndarray        # convex outline, (N, 2) float pixels
    centre: np.ndarray
    area: float             # of the hull
    cut: bool               # touches the image border
    colour: np.ndarray      # median Lab (a, b) of the blob, relative to the cloth


def brick_mask(frame: np.ndarray, near: np.ndarray | None = None, colour: np.ndarray | None = None,
               thr: float = 9.0) -> Blob | None:
    """The brick's convex outline, or None. `near` (pixel) and `colour` (from earlier frames) pick among blobs."""
    h, w = frame.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    a -= np.median(a)
    b -= np.median(b)
    coloured = np.hypot(a, b) > thr
    if colour is not None:  # keep only pixels on the brick's side of the colour wheel
        n = np.hypot(*colour) + 1e-6
        coloured &= (a * colour[0] + b * colour[1]) / n > 0.5 * thr
    m = cv2.morphologyEx(coloured.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    best, best_score = None, -1e9
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 300 or area > 40000:
            continue
        cut = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        if cut and (area > 6000 or bw > 3 * bh or bh > 3 * bw):   # a plate at the image border
            continue
        score = float(area) - (4000 if cut else 0)
        if near is not None:
            score -= 60.0 * float(np.hypot(*(cent[i] - near)))
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    blob = lbl == best
    # Black tape and deep shadow inside the brick have no colour: take dark pixels that touch the blob.
    dark = (lab[..., 0] < 60).astype(np.uint8)
    grown = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8))
    nd, ld = cv2.connectedComponents(dark, connectivity=8)
    touching = np.unique(ld[(grown > 0) & (dark > 0)])
    for j in touching:
        if j and (ld == j).sum() < 2.0 * blob.sum():
            blob |= ld == j
    ys, xs = np.nonzero(blob)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(float)
    x0, y0, x1, y1 = hull[:, 0].min(), hull[:, 1].min(), hull[:, 0].max(), hull[:, 1].max()
    sel = lbl == best
    return Blob(hull, hull.mean(0) if len(hull) < 3 else _centroid(hull), float(cv2.contourArea(hull.astype(np.float32))),
                bool(x0 <= 1 or y0 <= 1 or x1 >= w - 2 or y1 >= h - 2), np.array([np.median(a[sel]), np.median(b[sel])]))


def _centroid(poly: np.ndarray) -> np.ndarray:
    m = cv2.moments(poly.astype(np.float32))
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]) if m["m00"] else poly.mean(0)
