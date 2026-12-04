"""Depth map -> 3-channel image, identical for the simulated and the real RealSense.

A policy only sees depth as one more camera image, so both sides must map metres to colours the
same way: a fixed range (never per-frame normalisation), Turbo colormap, black where depth is
missing or out of range. The real-camera bridge should import ``colorize`` from here.
"""

import cv2
import numpy as np


def colorize(depth_m: np.ndarray, near: float, far: float) -> np.ndarray:
    """Map a depth image in metres to an RGB uint8 image. 0 / NaN / out of [near, far] -> black."""
    valid = np.isfinite(depth_m) & (depth_m >= near) & (depth_m <= far)
    # Near = red end of Turbo, far = blue end, like the RealSense viewer.
    scaled = np.clip((far - np.nan_to_num(depth_m)) / (far - near), 0.0, 1.0)
    bgr = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~valid] = 0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def realsense_like(depth_m: np.ndarray, rng: np.random.Generator, noise_std: float, edge_jump: float) -> np.ndarray:
    """Make a perfect simulated depth image look like a D415's: noise growing with distance, holes at edges.

    Args:
        depth_m: Rendered depth in metres.
        rng: Random generator.
        noise_std: Noise standard deviation in metres at 1 m; it grows with distance squared.
        edge_jump: Depth step in metres between neighbouring pixels that counts as an edge;
            stereo matching fails there, so those pixels become 0 (missing).
    """
    noisy = depth_m + rng.normal(0.0, 1.0, depth_m.shape) * noise_std * depth_m**2
    gx = np.abs(np.diff(depth_m, axis=1, prepend=depth_m[:, :1]))
    gy = np.abs(np.diff(depth_m, axis=0, prepend=depth_m[:1, :]))
    edges = cv2.dilate(((gx > edge_jump) | (gy > edge_jump)).astype(np.uint8), np.ones((3, 3), np.uint8))
    noisy[edges.astype(bool)] = 0.0
    return noisy.astype(np.float32)
