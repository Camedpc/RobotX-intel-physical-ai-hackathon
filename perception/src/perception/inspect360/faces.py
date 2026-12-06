"""Studs or hollow: which 32x32 face is in view.

A brick lying flat has almost the same outline either way up, so the outline cannot tell. The inside of the face
can: the stud side carries four stud rims, the hollow side one tube rim in the middle. Both are looked for as edges
at the places the fitted pose predicts, over many frames.
"""
from __future__ import annotations

import cv2
import numpy as np

from .camera import Camera
from .model import BRICK, Brick

# Inner radius of the tube inside a 2x2 brick, mm. The outer rim (6.6) touches where the studs would be, and so
# picks up stud edges on a stud face; the inner rim lies on flat plastic there.
TUBE_RADIUS = 5.2


def _circle(radius: float, centre, n: int = 32) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1) * radius + np.asarray(centre, float)


def edge_strength(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (0, 0), 1.2).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _sample(img: np.ndarray, px: np.ndarray) -> np.ndarray:
    return cv2.remap(img, px[:, 0].astype(np.float32).reshape(1, -1), px[:, 1].astype(np.float32).reshape(1, -1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def stud_and_tube_edges(gray: np.ndarray, cam: Camera, R: np.ndarray, t: np.ndarray, side: int,
                        brick: Brick = BRICK) -> tuple[float, float] | None:
    """Mean edge strength on the four stud rims and on the tube rim of the 32x32 face on the brick's +z (side=+1)
    or -z (side=-1). None when that face is seen too much from the side."""
    n = R[:, 2] * side
    centre = t + n * brick.height / 2
    if -(n @ centre) / np.linalg.norm(centre) < 0.5:
        return None
    edges = edge_strength(gray)
    z = side * brick.height / 2
    p = brick.stud_pitch / 2
    studs = np.vstack([_circle(brick.stud_radius, (sx * p, sy * p, z + side * brick.stud_height))
                       for sx in (-1, 1) for sy in (-1, 1)])
    tube = _circle(TUBE_RADIUS, (0, 0, z), 48)
    s = _sample(edges, cam.project(studs @ R.T + t))
    u = _sample(edges, cam.project(tube @ R.T + t))
    return float(s.mean()), float(u.mean())


def studs_share(samples: list[tuple[float, float]]) -> float:
    """Share of the frames in which the stud rims show more edge than the tube rim."""
    if not samples:
        return 0.5
    return float(np.mean([s > u for s, u in samples]))
