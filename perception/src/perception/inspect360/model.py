"""Geometry of the Duplo 2x2 brick, in millimetres, in the brick's own frame.

Origin at the centre of the box, +z through the stud face. The faces keep these names whatever way the brick lies:
"studs" (+z), "hollow" (-z), and the four walls "A" (+x), "B" (+y), "C" (-x), "D" (-y), counter-clockwise seen from
the stud side.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FACES = ("studs", "hollow", "A", "B", "C", "D")
# Corner i has sign bits (x, y, z) = (i & 1, i & 2, i & 4); 0-3 are on the hollow face, 4-7 on the stud face.
EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))
FACE_CORNERS = {"studs": (4, 5, 7, 6), "hollow": (0, 2, 3, 1), "A": (1, 3, 7, 5), "B": (2, 6, 7, 3),
                "C": (0, 4, 6, 2), "D": (0, 1, 5, 4)}
FACE_NORMALS = {"studs": (0, 0, 1), "hollow": (0, 0, -1), "A": (1, 0, 0), "B": (0, 1, 0), "C": (-1, 0, 0),
                "D": (0, -1, 0)}


@dataclass(frozen=True)
class Brick:
    width: float = 31.8
    height: float = 19.2
    stud_height: float = 4.5
    stud_radius: float = 4.7
    stud_pitch: float = 16.0

    @property
    def corners(self) -> np.ndarray:
        w, h = self.width / 2, self.height / 2
        return np.array([[w if i & 1 else -w, w if i & 2 else -w, h if i & 4 else -h] for i in range(8)], float)

    def stud_rims(self, n: int = 12) -> np.ndarray:
        """Points on the top rim of the four studs, shape (4, n, 3)."""
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1) * self.stud_radius
        z = self.height / 2 + self.stud_height
        p = self.stud_pitch / 2
        return np.stack([ring + (sx * p, sy * p, z) for sx in (-1, 1) for sy in (-1, 1)])

    @property
    def outline_points(self) -> np.ndarray:
        """Every point whose projection can lie on the brick's outline."""
        return np.vstack([self.corners, self.stud_rims().reshape(-1, 3)])


BRICK = Brick()
