"""Pinhole camera with lens distortion."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Wrist camera lens, calibrated at 1280x720 (src/camera_calib/wrist/camera_intrinsics.json).
_WRIST_720P = dict(fx=829.60, fy=829.41, cx=699.86, cy=357.99,
                   dist=(-0.42399, 0.21646, -0.00017, -0.00099, -0.06761))


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = field(default=(0.0, 0.0, 0.0, 0.0, 0.0))
    size: tuple = (640, 480)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], float)

    @classmethod
    def wrist_640x480(cls, path: str | Path | None = None, focal_scale: float = 1.0) -> "Camera":
        """The 640x480 stream taken as the centre 960x720 of the calibrated 1280x720 image, scaled by 2/3."""
        c = dict(_WRIST_720P)
        if path and Path(path).exists():
            d = json.loads(Path(path).read_text())
            k = d["camera_matrix"]
            c = dict(fx=k[0][0], fy=k[1][1], cx=k[0][2], cy=k[1][2], dist=tuple(d["distortion_coefficients"]))
        s = 2 / 3
        return cls(c["fx"] * s * focal_scale, c["fy"] * s * focal_scale, (c["cx"] - 160) * s, c["cy"] * s,
                   tuple(c["dist"]))

    def project(self, pts_cam: np.ndarray) -> np.ndarray:
        """Points in the camera frame (N, 3) -> pixels (N, 2)."""
        p, _ = cv2.projectPoints(np.asarray(pts_cam, float).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K,
                                 np.array(self.dist, float))
        return p.reshape(-1, 2)

    def normalise(self, px: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) -> undistorted normalised image coordinates (N, 2)."""
        p = cv2.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), self.K, np.array(self.dist, float))
        return p.reshape(-1, 2)
