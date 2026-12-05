"""Antiglare fusion of two cameras - BASELINE, not validated on real data.

Idea: glare (specular highlights) depends on the viewpoint, so a spot that is
blown out in camera A is usually clean in camera B. After registering B onto A,
blend per pixel, favouring whichever image is less glared.

Pipeline:  warp_to_reference(B) -> glare_score(A), glare_score(B) -> fuse

Registration is the hard part and is NOT solved here: the two cameras (D415 and
the 2K webcam) see the table from different angles, so a table-plane homography
only aligns things lying on the table (cubes' bases, bowl rims, the table
itself) and not anything with height. Calibrate H once (e.g. with ArUco markers
on the table, or cv2.findHomography on 4+ table points).

Tune the thresholds on real footage; the white table sits close to clipping so
`clip_value` must stay near the sensor maximum.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class GlareConfig:
    clip_value: int = 245  # V at/above this counts as clipped (specular)
    max_saturation: int = 90  # highlights are desaturated
    blur_px: float = 7.0  # spread the glare score so blends are smooth
    min_weight: float = 1e-3


def warp_to_reference(img: np.ndarray, H: np.ndarray, ref_shape: tuple[int, int]) -> np.ndarray:
    """Warp `img` into the reference camera's pixel grid. `H` maps img -> reference pixels."""
    h, w = ref_shape[:2]
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def glare_score(bgr: np.ndarray, cfg: GlareConfig | None = None) -> np.ndarray:
    """Per-pixel glare likelihood in [0, 1] (float32)."""
    cfg = cfg or GlareConfig()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hot = ((hsv[..., 2] >= cfg.clip_value) & (hsv[..., 1] <= cfg.max_saturation)).astype(np.float32)
    # Distance-style soft edge so the halo around a highlight is also down-weighted.
    return np.clip(cv2.GaussianBlur(hot, (0, 0), cfg.blur_px) * 2.0, 0.0, 1.0)


def fuse(a: np.ndarray, b_aligned: np.ndarray, cfg: GlareConfig | None = None) -> np.ndarray:
    """Blend two registered BGR images, per pixel favouring the less glared one."""
    cfg = cfg or GlareConfig()
    if a.shape != b_aligned.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b_aligned.shape} (register b onto a first)")
    wa = np.maximum(1.0 - glare_score(a, cfg), cfg.min_weight)
    wb = np.maximum(1.0 - glare_score(b_aligned, cfg), cfg.min_weight)
    w = (wa / (wa + wb))[..., None]
    return (w * a + (1.0 - w) * b_aligned).astype(a.dtype)
