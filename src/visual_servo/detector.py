"""Find a Duplo brick in the wrist-camera image with edge + corner detection.

Pipeline (works on the real camera and in sim):
1. Canny edges on the blurred grey image, closed and filled -> candidate regions (outlines).
2. Keep regions that are coloured (the table is grey, the robot and jaws white), brick-sized,
   compact and not touching the image border (plates are large and get cut by the border).
3. Footprint = ``minAreaRect`` of the outline: centre, size and yaw of the brick's base.
   Corners = polygon fit of the convex hull (outline corners) + Shi-Tomasi corners inside the region.
Edges also cut the colour mask, so a brick touching a plate in the image is still its own region.
If that finds nothing, filled edge outlines are used as a fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    canny_low: int = 40
    canny_high: int = 120
    min_saturation: int = 70  # mean HSV saturation of a region to count as a coloured brick
    min_area_frac: float = 0.002  # of the image area
    max_area_frac: float = 0.35
    min_solidity: float = 0.70  # area / convex hull area (studs and shadows cut notches)
    track_min_solidity: float = 0.55  # relaxed, only for a region near the tracked position
    track_radius: float = 60.0  # px
    max_aspect: float = 3.5  # a 2x2 brick lying on a side is ~2:1
    border_margin: int = 3  # px; regions touching the border are rejected (plates, cut-off bricks)


@dataclass
class Detection:
    center: tuple[float, float]  # footprint centre (px)
    size: tuple[float, float]  # footprint side lengths (px)
    angle_deg: float  # footprint yaw in the image, [-45, 45)
    outline: np.ndarray  # contour (N, 1, 2)
    polygon: np.ndarray  # hull polygon corners (M, 2)
    corners: np.ndarray  # Shi-Tomasi corners inside the brick (K, 2)
    area: float
    source: str  # "edges" or "colour"
    box: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))  # footprint rectangle corners


def _candidates(mask: np.ndarray, hsv: np.ndarray, cfg: DetectorConfig, source: str, min_solidity: float | None = None) -> list[Detection]:
    h, w = mask.shape
    img_area = h * w
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if not cfg.min_area_frac * img_area <= area <= cfg.max_area_frac * img_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        m = cfg.border_margin
        if x <= m or y <= m or x + bw >= w - m or y + bh >= h - m:
            continue
        hull = cv2.convexHull(c)
        solidity = area / max(cv2.contourArea(hull), 1e-6)
        if solidity < (cfg.min_solidity if min_solidity is None else min_solidity):
            continue
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        if max(rw, rh) / max(min(rw, rh), 1e-6) > cfg.max_aspect:
            continue
        region = np.zeros_like(mask)
        cv2.drawContours(region, [c], -1, 255, -1)
        if cv2.mean(hsv[:, :, 1], mask=region)[0] < cfg.min_saturation:
            continue
        peri = cv2.arcLength(hull, True)
        poly = cv2.approxPolyDP(hull, 0.04 * peri, True).reshape(-1, 2)
        if ang >= 45:  # normalise minAreaRect's angle to [-45, 45)
            ang -= 90
            rw, rh = rh, rw
        box = cv2.boxPoints(((cx, cy), (rw, rh), ang))
        out.append(
            Detection(
                center=(cx, cy),
                size=(rw, rh),
                angle_deg=float(ang),
                outline=c,
                polygon=poly,
                corners=np.zeros((0, 2)),
                area=float(area),
                source=source,
                box=box,
            )
        )
    return out


def detect_brick(bgr: np.ndarray, cfg: DetectorConfig | None = None, prev: tuple[float, float] | None = None) -> Detection | None:
    """Return the brick detection, preferring the one closest to ``prev`` (tracking) or the biggest."""
    cfg = cfg or DetectorConfig()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blur = cv2.GaussianBlur(bgr, (5, 5), 0)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)

    # Edges on every colour channel: a green brick on a blue plate has little grey-level contrast.
    edges = np.max([cv2.Canny(blur[:, :, c], cfg.canny_low, cfg.canny_high) for c in range(3)], axis=0)
    coloured = cv2.inRange(hsv, (0, cfg.min_saturation, 40), (180, 255, 255))

    # 1) edges cut the coloured mask into separate objects (brick touching a plate -> two regions),
    #    then each region is grown back over the edge band it lost.
    cut = cv2.bitwise_and(coloured, cv2.bitwise_not(cv2.dilate(edges, np.ones((3, 3), np.uint8))))
    n, labels = cv2.connectedComponents(cut)
    regions = np.zeros_like(cut)
    cands = []
    for k in range(1, n):
        comp = (labels == k).astype(np.uint8) * 255
        if cv2.countNonZero(comp) < cfg.min_area_frac * comp.size * 0.5:
            continue
        comp = cv2.bitwise_and(cv2.dilate(comp, np.ones((3, 3), np.uint8), iterations=2), coloured)
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        found = _candidates(comp, hsv, cfg, "edges")
        if not found and prev is not None:  # tracking: accept a notched region close to the last position
            found = [
                c
                for c in _candidates(comp, hsv, cfg, "edges", cfg.track_min_solidity)
                if np.hypot(c.center[0] - prev[0], c.center[1] - prev[1]) < cfg.track_radius
            ]
        cands += found
        regions |= comp

    # 2) fallback: closed edge outlines filled in (objects on the grey table without colour split)
    if not cands:
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        filled = np.zeros_like(closed)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, contours, -1, 255, -1)
        cands = _candidates(filled, hsv, cfg, "outline")
    if not cands:
        return None

    if prev is not None:
        best = min(cands, key=lambda d: (d.center[0] - prev[0]) ** 2 + (d.center[1] - prev[1]) ** 2)
    else:
        best = max(cands, key=lambda d: d.area)

    region = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(region, [best.outline], -1, 255, -1)
    region = cv2.dilate(region, np.ones((7, 7), np.uint8))
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=24, qualityLevel=0.05, minDistance=6, mask=region)
    best.corners = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2))
    return best


def draw(bgr: np.ndarray, det: Detection | None, target: tuple[float, float]) -> np.ndarray:
    """Overlay outline, footprint, corners, centre and error vector."""
    out = bgr.copy()
    tx, ty = int(target[0]), int(target[1])
    cv2.drawMarker(out, (tx, ty), (255, 255, 255), cv2.MARKER_CROSS, 30, 2)
    if det is None:
        return out
    cv2.drawContours(out, [det.outline], -1, (0, 255, 0), 2)
    cv2.polylines(out, [det.box.astype(np.int32)], True, (255, 200, 0), 1)
    for x, y in det.polygon:
        cv2.circle(out, (int(x), int(y)), 6, (0, 0, 255), 2)
    for x, y in det.corners:
        cv2.circle(out, (int(x), int(y)), 2, (0, 255, 255), -1)
    cx, cy = int(det.center[0]), int(det.center[1])
    cv2.circle(out, (cx, cy), 5, (255, 0, 255), -1)
    cv2.arrowedLine(out, (tx, ty), (cx, cy), (255, 0, 255), 2, tipLength=0.15)
    return out
