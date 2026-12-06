"""Shared by the plate counter and the work-area counter: turn a mask of "cube-coloured" pixels into one piece per cube.

Cubes are split by colour first (so touching cubes of different colours are separate), then by connected piece. A piece that is
clearly not convex (two same-coloured cubes side by side make an L or a T) can be cut at its inner corners. Cubes of the same
colour in a straight row or a block cannot be told apart from one big brick by shape alone: they count as one.
"""

from __future__ import annotations

import cv2
import numpy as np


def ellipse(k: float) -> np.ndarray:
    k = max(3, int(k) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def hue_gap(hue: np.ndarray, centre: float) -> np.ndarray:
    """Circular distance (OpenCV hue, 0..180) of every pixel to `centre`."""
    d = np.abs(hue.astype(np.float32) - centre)
    return np.minimum(d, 180.0 - d)


def roi_mask(roi, h: int, w: int) -> np.ndarray:
    """Bool mask of a polygon given as normalised (x/w, y/h) points."""
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [(np.array(roi, np.float32) * [w, h]).astype(np.int32)], 255)
    return m > 0


def largest(mask: np.ndarray) -> np.ndarray | None:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def hue_peaks(hues: np.ndarray, weights: np.ndarray, merge_gap: float) -> list[float]:
    """Dominant colours of a set of pixels: peaks of a smoothed circular hue histogram, close ones merged."""
    hist = np.bincount(hues.astype(np.intp) % 180, weights=weights, minlength=180).astype(np.float32)
    k = 5
    ext = np.concatenate([hist[-k:], hist, hist[:k]])
    ext = cv2.GaussianBlur(ext.reshape(1, -1), (0, 0), 2.0).ravel()[k:-k]
    top = float(ext.max())
    if top <= 0:
        return []
    # A colour that is a small share of the cube pixels still counts (a cream cube beside a big blue one); specks are
    # dropped later by the minimum piece size.
    peaks = [i for i in range(180) if ext[i] > 0.06 * top and ext[i] >= ext[(i - 1) % 180] and ext[i] > ext[(i + 1) % 180]]
    peaks.sort(key=lambda i: -ext[i])
    kept: list[int] = []
    for p in peaks:  # strongest first; a peak next to a stronger one is the same colour
        if all(min(abs(p - q), 180 - abs(p - q)) >= merge_gap for q in kept):
            kept.append(p)
    return [float(p) for p in kept]


def cut_concave(piece: np.ndarray, solidity: float, min_depth_frac: float, min_part: float) -> list[np.ndarray]:
    """Split a non-convex piece along lines from its deepest inner corners (at most two cuts).

    `solidity`: only pieces with area / convex-hull area below this are considered. `min_depth_frac`: an inner corner counts when
    it is this deep as a share of sqrt(area). `min_part`: parts smaller than this many pixels are not real. Returns the parts, or
    [piece] when it is convex enough or no cut is convincing."""
    cnts, _ = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return [piece]
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    if area <= 0 or hull_area <= 0 or area / hull_area >= solidity:
        return [piece]
    try:
        defects = cv2.convexityDefects(cnt, cv2.convexHull(cnt, returnPoints=False))
    except cv2.error:
        return [piece]
    if defects is None:
        return [piece]
    size = float(np.sqrt(area))
    deep = sorted(((d[3] / 256.0, (int(cnt[d[2]][0][0]), int(cnt[d[2]][0][1]))) for d in defects.reshape(-1, 4)
                   if d[3] / 256.0 >= min_depth_frac * size), reverse=True)
    if not deep:
        return [piece]
    cut = piece.astype(np.uint8).copy()
    cx, cy = np.array(cnt[:, 0, :], np.float32).mean(0)
    for _, (px, py) in deep[:2]:  # from an inner corner straight through the piece towards its middle, out the other side
        vx, vy = cx - px, cy - py
        n = float(np.hypot(vx, vy)) or 1.0
        cv2.line(cut, (px, py), (int(round(px + vx / n * size * 2)), int(round(py + vy / n * size * 2))), 0, 1)
    n_lab, lab = cv2.connectedComponents(cut, connectivity=4)  # a 1 px gap separates the parts for 4-connected labelling
    parts = [lab == i for i in range(1, n_lab) if (lab == i).sum() >= min_part]
    return parts if len(parts) > 1 else [piece]


def split_pieces(cube: np.ndarray, hue: np.ndarray, sat: np.ndarray, min_area: float, kernel: float,
                 merge_gap: float = 9.0, cut: tuple[float, float] | None = (0.84, 0.10)) -> list[tuple[np.ndarray, float]]:
    """Cube-coloured pixels -> [(bool mask of one cube-ish piece, its hue)].

    `min_area`: pieces smaller than this many pixels are noise. `kernel`: size of the opening / closing that removes specks and
    fills glare holes. `cut`: (solidity, min_depth_frac) for `cut_concave`, or None to never cut."""
    if not cube.any():
        return []
    k = ellipse(kernel)
    cube = cv2.morphologyEx(cube.astype(np.uint8), cv2.MORPH_OPEN, k)
    cube = cv2.morphologyEx(cube, cv2.MORPH_CLOSE, k) > 0  # glare holes and the gap of a stud outline
    if not cube.any():
        return []
    peaks = hue_peaks(hue[cube], sat[cube].astype(np.float32), merge_gap)
    if not peaks:
        return []
    label = np.argmin(np.stack([hue_gap(hue, p) for p in peaks]), axis=0)
    out: list[tuple[np.ndarray, float]] = []
    for ci, p in enumerate(peaks):
        m = cv2.morphologyEx((cube & (label == ci)).astype(np.uint8), cv2.MORPH_OPEN, k)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            piece = lab == i
            parts = cut_concave(piece, cut[0], cut[1], 0.6 * min_area) if cut else [piece]
            out.extend((part, p) for part in parts)
    return out
