"""Table plane from a depth image, and per-pixel height above it.

A planar surface seen by a pinhole camera has *disparity* (1/z) that is linear in pixel
coordinates, so the table can be fitted without camera intrinsics:  1/z = a*u + b*v + c.
`height()` then says how much closer to the camera than the table each pixel is (metres).
That is what separates bricks (a few cm) from hands, arms and tall clutter, and what shows a
brick sitting in a bowl as a bump over the bowl floor.

Depth is assumed to be in metres. Depth == 0 means "no measurement" and is never trusted: such
pixels get NaN height.
"""

from __future__ import annotations

import numpy as np


def _noise_scale(z: np.ndarray) -> np.ndarray:
    """Tolerance multiplier for a depth measurement at distance z: 1 up to 0.7 m, growing with z^2 (stereo depth
    noise), capped at 4. A grazing / far view has several centimetres of noise where a top-down one has millimetres."""
    return np.clip((np.asarray(z, dtype=np.float64) / 0.7) ** 2, 1.0, 4.0)


class TablePlane:
    def __init__(self, abc: np.ndarray):
        self.abc = np.asarray(abc, dtype=np.float64)  # in normalised pixel coordinates (u/w, v/h)

    @classmethod
    def fit(
        cls,
        depth: np.ndarray,
        mask: np.ndarray | None = None,
        iters: int = 300,
        inlier_tol: float = 0.01,
        max_samples: int = 6000,
        seed: int = 0,
    ) -> "TablePlane":
        """RANSAC plane fit. Assumes the table is the largest planar surface inside `mask`
        (pass a table-region mask if walls or floor take up much of the view)."""
        h, w = depth.shape
        valid = depth > 0
        if mask is not None:
            valid &= mask
        ys, xs = np.nonzero(valid)
        if xs.size < 100:
            raise ValueError("not enough valid depth pixels to fit the table plane")
        rng = np.random.default_rng(seed)
        if xs.size > max_samples:
            keep = rng.choice(xs.size, max_samples, replace=False)
            ys, xs = ys[keep], xs[keep]
        z = depth[ys, xs].astype(np.float64)
        tol = inlier_tol * _noise_scale(z)  # stereo depth noise grows with distance squared
        disp = 1.0 / z
        A = np.column_stack([xs / w, ys / h, np.ones(xs.size)])

        best = None
        for _ in range(iters):
            s = rng.choice(xs.size, 3, replace=False)
            try:
                abc = np.linalg.solve(A[s], disp[s])
            except np.linalg.LinAlgError:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                zp = 1.0 / (A @ abc)
            inl = np.abs(zp - z) < tol  # NaN / inf compare False
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 3:
            raise ValueError("table plane fit failed")
        abc, *_ = np.linalg.lstsq(A[best], disp[best], rcond=None)
        return cls(abc)

    def inlier_fraction(self, depth: np.ndarray, mask: np.ndarray | None = None, tol: float = 0.02) -> float:
        """Share of the valid depth pixels (inside `mask`) within `tol` metres of this plane."""
        h = self.height(depth)
        ok = np.isfinite(h)
        if mask is not None:
            ok &= mask
        if not ok.any():
            return 0.0
        return float((np.abs(h[ok]) < tol * _noise_scale(depth[ok])).mean())

    def table_depth(self, shape: tuple[int, int]) -> np.ndarray:
        h, w = shape
        u = (np.arange(w) / w)[None, :]
        v = (np.arange(h) / h)[:, None]
        disp = self.abc[0] * u + self.abc[1] * v + self.abc[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            zt = 1.0 / disp
        zt[disp <= 1e-6] = np.nan
        return zt

    def height(self, depth: np.ndarray) -> np.ndarray:
        """Metres above the table (positive = closer to the camera than the table). NaN where
        depth is missing."""
        out = (self.table_depth(depth.shape) - depth).astype(np.float32)
        out[depth <= 0] = np.nan
        return out
