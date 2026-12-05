"""Circular hue helpers (OpenCV hue scale: 0..180, wraps around, red sits at 0/180)."""

from __future__ import annotations

import numpy as np

_TO_RAD = 2.0 * np.pi / 180.0


def hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def circular_mean_hue(hues: np.ndarray) -> float:
    ang = np.asarray(hues, dtype=np.float64) * _TO_RAD
    mean = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) % (2 * np.pi)
    return float(mean / _TO_RAD)


def blend_hue(old: float, new: float, alpha: float) -> float:
    a, b = old * _TO_RAD, new * _TO_RAD
    x = (1 - alpha) * np.cos(a) + alpha * np.cos(b)
    y = (1 - alpha) * np.sin(a) + alpha * np.sin(b)
    return float((np.arctan2(y, x) % (2 * np.pi)) / _TO_RAD)
