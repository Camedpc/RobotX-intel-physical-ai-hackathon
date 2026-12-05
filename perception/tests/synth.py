"""Synthetic scenes: white table, saturated cubes (squares) and baskets (discs), black occluders."""

from __future__ import annotations

import cv2
import numpy as np

W, H = 640, 480
RED, BLUE, GREEN, ORANGE = (0, 0, 255), (255, 0, 0), (0, 200, 0), (0, 128, 255)


def scene(cubes=(), baskets=(), occluders=(), whites=()):
    """cubes: [((cx, cy), bgr)], baskets: [((cx, cy), bgr)], occluders/whites: [(x0, y0, x1, y1)]."""
    img = np.full((H, W, 3), 255, np.uint8)
    for (cx, cy), col in baskets:
        cv2.circle(img, (cx, cy), 70, col, -1)
    for (cx, cy), col in cubes:
        cv2.rectangle(img, (cx - 15, cy - 15), (cx + 15, cy + 15), col, -1)
    for x0, y0, x1, y1 in occluders:
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), -1)
    for x0, y0, x1, y1 in whites:  # a bright, unsaturated object: hides things but is not "dark"
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), -1)
    return img


def run(tracker, img, frames, **kw):
    for _ in range(frames):
        out = tracker.update(img, **kw)
    return out
