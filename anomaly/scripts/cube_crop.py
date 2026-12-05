"""Cube-only crops: everything that is not the brick is painted one constant grey.

Why: the loose crop of `make_dataset.crop_square` is about half background (table, bowls, other bricks, the white
gripper, a hand). Anomalib models score every patch, so a white gripper next to the brick looks like glare and a
hand looks like a defect. Here the brick is segmented by its colour, the crop is tight around it, and every pixel
outside the brick becomes `FILL`, so the model never sees the surroundings.

Details that matter
    * Holes INSIDE the brick mask are filled (`fill_holes`): a glare spot or a white / dark mark on the brick is not
      the brick colour, so a plain colour mask would cut it out and hide the very defect we look for. Anything touching
      the outside of the mask (the white gripper at the brick edge) is not enclosed, so it stays removed.
    * `FILL` is written AFTER resizing, so it is an exact value and `mask_from_crop` can recover the brick mask from a
      saved PNG at scoring time.
    * `zone_from_mask` is the "centre of the side" area: the part of the brick away from its silhouette. Anomaly maps
      are noisy at the silhouette edge (mask boundary, specular rim, perspective), and marks are made near the
      centre of a side, so decisions use only this zone (`zone_score`).
    * Not done on purpose (needs real footage to decide): rotating crops to a canonical orientation, and sizing by
      physical scale from depth. The tight crop is normalised by the brick's own bounding box.

Import this at inference time too, so training and inference crops are made the same way.
"""
from __future__ import annotations

import cv2
import numpy as np

FILL = 127  # grey written outside the brick (all three channels)


def circ_dist(h: np.ndarray, hue: float) -> np.ndarray:
    d = np.abs(h.astype(np.int16) - int(round(hue)))
    return np.minimum(d, 180 - d)


def estimate_hue(frame: np.ndarray, cx: float, cy: float, area: float, min_sat: int = 90, min_val: int = 50) -> float | None:
    """Dominant saturated hue (circular median) in a small window around (cx, cy); None if nothing colourful there.
    Used when a tracker gives the position but not the colour."""
    half = max(int(float(area) ** 0.5 / 4), 4)
    H, W = frame.shape[:2]
    patch = frame[max(int(cy) - half, 0):min(int(cy) + half, H), max(int(cx) - half, 0):min(int(cx) + half, W)]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sel = hsv[(hsv[:, 1] >= min_sat) & (hsv[:, 2] >= min_val), 0]
    if len(sel) < 10:
        return None
    ang = sel.astype(np.float64) * (2 * np.pi / 180)  # circular mean of the hue angle
    return float((np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * 180 / (2 * np.pi)) % 180)


def fill_holes(mask: np.ndarray, max_hole: float = 0.35) -> np.ndarray:
    """Fill holes of a 0/255 mask that are fully enclosed, each at most `max_hole` of the object's area.

    Big holes stay: a ring-shaped blob is more likely a bowl or a hand around something than a glare spot.
    """
    out = mask.copy()
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return out
    for i, h in enumerate(hier[0]):
        if h[3] < 0:  # an outer contour; its children are holes
            continue
        outer_area = cv2.contourArea(cnts[h[3]])
        if cv2.contourArea(cnts[i]) <= max_hole * max(outer_area, 1.0):
            cv2.drawContours(out, cnts, i, 255, -1)
    return out


def cube_mask(frame: np.ndarray, cx: float, cy: float, area: float, hue: float, tol: float,
              min_sat: int = 90, min_val: int = 50, window: float = 3.0, max_hole: float = 0.35,
              dark_val: int = 16, dark_sat: int = 100, dark_reach: float = 0.25) -> np.ndarray | None:
    """Mask (bool, full frame) of the brick of colour `hue` nearest to (cx, cy), or None if nothing is there.

    Works on a window of `window` x sqrt(area) around the given point (so other same-coloured things in the frame
    are not considered), closes small gaps, keeps one component and fills its enclosed holes.

    Shaded faces (the hollow underside, a side in shadow) are dark (V below `min_val`), so a plain threshold leaves
    ragged holes. Pixels of the right hue with V >= `dark_val` and S >= `dark_sat` are added, but only within
    `dark_reach` x sqrt(area) of the bright part, so a black glove or a shadow next to the brick is not absorbed.
    """
    H, W = frame.shape[:2]
    half = max(int(window * float(area) ** 0.5 / 2), 32)
    x0, y0 = max(int(cx) - half, 0), max(int(cy) - half, 0)
    x1, y1 = min(int(cx) + half, W), min(int(cy) + half, H)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hue_ok = circ_dist(hsv[..., 0], hue) <= tol
    strong = hue_ok & (hsv[..., 1] >= min_sat) & (hsv[..., 2] >= min_val)
    if dark_val < min_val:
        weak = hue_ok & (hsv[..., 1] >= dark_sat) & (hsv[..., 2] >= dark_val) & ~strong
        reach = max(int(float(area) ** 0.5 * dark_reach) | 1, 3)
        near = cv2.dilate(strong.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
        strong = strong | (weak & near)
    m = strong.astype(np.uint8) * 255
    k = max(3, int(float(area) ** 0.5 * 0.05) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    # component containing / nearest to the expected centre, among the non-tiny ones
    px, py = cx - x0, cy - y0
    best, best_d = -1, 1e18
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.15 * area:
            continue
        ys, xs = np.nonzero(lab == i)
        d = float(np.min((xs - px) ** 2 + (ys - py) ** 2))
        if d < best_d:
            best, best_d = i, d
    if best < 0:
        return None
    comp = fill_holes(((lab == best) * 255).astype(np.uint8), max_hole)
    full = np.zeros((H, W), bool)
    full[y0:y1, x0:x1] = comp > 0
    return full


def solidity(mask: np.ndarray) -> float:
    """Mask area / convex hull area (1.0 = convex). Ragged masks (brick half dissolved into a dark glove, deep
    shadow) score low; a brick seen from any side is nearly convex."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    return float(cv2.contourArea(c) / hull) if hull > 0 else 0.0


def hull_fill(mask: np.ndarray, open_frac: float = 0.06, frame: np.ndarray | None = None) -> np.ndarray:
    """Infer the whole brick: the convex hull of the (cleaned-up) mask.

    A brick is nearly convex, so whatever lies inside its outline is brick: the dark hollow underside, a shaded
    face, a spot the colour threshold missed. Thin spikes (a glove finger, a shadow tongue) are removed first by an
    opening of `open_frac` x brick size, so they do not stretch the hull. Studs poke out of the hull by a pixel or
    two at most. Anything NOT inside the outline, such as a gripper beside the brick, stays out.

    With `frame`, hull pixels that were not in the mask and look like table or a white arm (pale and unsaturated)
    are not added: concave corners of the hull must not pull in the background. Dark pixels are always added.
    """
    m = mask.astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return mask.copy()
    size = max(xs.max() - xs.min(), ys.max() - ys.min())
    k = max(3, int(size * open_frac) | 1)
    opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if opened.sum() < 0.5 * m.sum():  # opening ate most of it (thin brick view): keep the original
        opened = m
    cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.fillPoly(out, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
    hull = out.astype(bool)
    if frame is not None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        pale = (hsv[..., 1] < 70) & (hsv[..., 2] > 80)
        hull &= mask.astype(bool) | ~pale
    return hull


def _line_hit(p1, d1, p2, d2):
    """Intersection of the lines p1 + t*d1 and p2 + u*d2, or None if (nearly) parallel."""
    det = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(det) < 1e-9:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / det
    return np.array([p1[0] + t * d1[0], p1[1] + t * d1[1]])


def enclosing_quad(hull_pts: np.ndarray) -> np.ndarray:
    """Smallest-growth enclosing quadrilateral of a convex polygon (n x 2, counter-clockwise).

    Repeatedly removes the edge whose removal adds the least area, by extending its two neighbouring edges until they
    meet. A cut-off corner or a short ragged edge is thereby "un-cut": the corner comes back where the neighbouring
    edges say it should be. Stops at 4 vertices.
    """
    pts = [np.asarray(p, float) for p in hull_pts]
    while len(pts) > 4:
        n = len(pts)
        best, best_i, best_x = None, -1, None
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]                      # the edge a->b to remove
            pa, pb = pts[(i - 1) % n], pts[(i + 2) % n]
            x = _line_hit(pa, a - pa, b, pb - b)                  # extend edge pa->a and edge b->pb
            if x is None:
                continue
            # the extensions must meet beyond a and before b (outside the polygon), else removing this edge shrinks it
            if np.dot(x - a, a - pa) <= 0 or np.dot(x - b, pb - b) >= 0:
                continue
            cost = abs((a[0] - x[0]) * (b[1] - x[1]) - (a[1] - x[1]) * (b[0] - x[0])) / 2  # added triangle area
            if best is None or cost < best:
                best, best_i, best_x = cost, i, x
        if best_i < 0:
            break
        i = best_i
        pts[i] = best_x
        del pts[(i + 1) % len(pts)]
    return np.array(pts)


def quad_fill(mask: np.ndarray, max_growth: float = 1.15, open_frac: float = 0.06) -> tuple[np.ndarray, bool]:
    """Shape prior: the brick's outline is about a parallelogram. Returns (mask, used_quad).

    The convex hull of the cleaned mask is reduced to an enclosing quadrilateral (`enclosing_quad`), which restores
    corners and edges the colour threshold missed (pale / low-contrast bricks). If the quad would be much bigger than the
    hull (more than `max_growth` x - e.g. a tilted view with three faces visible has a hexagonal outline), the plain hull
    is returned instead.
    """
    hull = hull_fill(mask, open_frac)
    if not hull.any():
        return hull, False
    cnts, _ = cv2.findContours(hull.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    poly = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True).reshape(-1, 2).astype(float)
    if len(poly) < 4:
        return hull, False
    if cv2.contourArea(poly.astype(np.float32)) > 0 and _signed_area(poly) < 0:
        poly = poly[::-1]
    quad = enclosing_quad(poly)
    if len(quad) != 4:
        return hull, False
    out = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(out, [np.round(quad).astype(np.int32)], 1)
    out = out.astype(bool)
    if out.sum() > max_growth * hull.sum():
        return hull, False
    return out | hull, True


def _signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def tight_crop(frame: np.ndarray, mask: np.ndarray, size: int = 224, margin: float = 0.06,
               fill: int = FILL) -> tuple[np.ndarray, np.ndarray]:
    """Square crop around the mask's bounding box (+ `margin` on each side), background painted `fill`.

    Returns (crop BGR size x size, brick mask bool size x size). The aspect ratio is kept (square window, brick
    centred), so a long brick does not get stretched.
    """
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(round(max(x1 - x0, y1 - y0) * (1 + 2 * margin)))
    side = max(side, 24)
    half = side // 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    pad = half + 2
    padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    mpad = cv2.copyMakeBorder(mask.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    sl = (slice(cy + pad - half, cy + pad - half + side), slice(cx + pad - half, cx + pad - half + side))
    crop = cv2.resize(padded[sl], (size, size), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mpad[sl].astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR) >= 0.5
    crop[~m] = fill
    return crop, m


def mask_from_crop(crop: np.ndarray, fill: int = FILL) -> np.ndarray | None:
    """Recover the brick mask from a saved crop (pixels that are not exactly `fill`). None if the crop has no fill,
    i.e. it is an old-style loose crop."""
    bg = np.all(crop == fill, axis=2)
    if bg.mean() < 0.02:  # (a masked square brick still has corner background; a loose crop has ~none)
        return None
    m = (~bg).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return fill_holes(m, 0.6) > 0


def zone_from_mask(mask: np.ndarray, frac: float = 0.3) -> np.ndarray:
    """Centre zone of the brick: pixels whose distance to the silhouette edge is at least `frac` of the largest one."""
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    if dt.max() <= 0:
        return mask.copy()
    return dt >= frac * dt.max()


def zone_for_crop(crop: np.ndarray, frac: float = 0.3) -> np.ndarray | None:
    """Centre zone for a saved masked crop, or None for old-style crops (then use the whole image)."""
    m = mask_from_crop(crop)
    return None if m is None else zone_from_mask(m, frac)


def zone_score(amap: np.ndarray, zone: np.ndarray | None) -> float:
    """Highest anomaly-map value inside the zone. `amap` may have a different resolution than `zone`."""
    if zone is None:
        return float(np.max(amap))
    z = cv2.resize(zone.astype(np.uint8), (amap.shape[1], amap.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return float(amap[z].max()) if z.any() else float(np.max(amap))
