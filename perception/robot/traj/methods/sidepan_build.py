"""Offline builder for methods/sidepan.py (run by hand, never by the harness; model only, nothing sent to the arm).

  python sidepan_build.py seed R_MM [MAP.npy]     for a brick R_MM straight ahead of the base: map of the good poses
                                                  (sidepan_map.build, about a minute; kept in MAP.npy if given) -> best
                                                  chain of map poses, one per 10 deg of roll (dynamic programming)
                                                  -> polish -> stored in sidepan_table.npz under that distance
The table used by sidepan.py was built with R_MM = 150 160 170 180 190 205 220 235 250.
"""
import sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import sidepan_lib as sl
import sidepan_map as sm



def dp(M, az0=-60, az1=205, lam=8.0, wmax=45.0, vmax=60.0, dmax=34.0):
    """Cheapest chain of map poses, one per roll step, the camera going round the brick always the same way (from the
    left front, by the front and the right, to the left rear). Cost: camera height, time, joint travel, jumps in the image."""
    M = M.copy(); M[:, 5] = sl.unwrap(M[:, 5]); rolls = np.unique(np.round(np.degrees(M[:, 4]), 3)); SL = [M[np.abs(np.degrees(M[:, 4]) - r) < 1e-2] for r in rolls]
    step = rolls[1] - rolls[0]; best = None; C = []; P = []
    for i, N in enumerate(SL):
        node = (N[:, 6] - 60.0) * np.where((N[:, 5] > 115) & (N[:, 5] < 245), REAR, 1.0);      # rear views are scarce: they count three times
        start = np.where(N[:, 5] <= az0, node, np.inf)
        if i == 0: c = start; p = np.full(len(N), -1)
        else:
            A = SL[i - 1]; d = np.degrees(np.abs(N[:, None, :4] - A[None, :, :4])).max(axis=2); daz = N[:, None, 5] - A[None, :, 5]; dpx = np.abs(N[:, None, 7:9] - A[None, :, 7:9]).max(axis=2)
            tot = np.where((d <= dmax) & (daz >= -6) & (daz <= 50), C[-1][None, :] + lam * np.maximum(step / wmax, d / vmax) + 0.05 * d + 0.02 * dpx, np.inf)
            p = tot.argmin(axis=1); c = tot[np.arange(len(N)), p] + node; p = np.where(start < c, -1, p); c = np.minimum(c, start)
        C.append(c); P.append(p); e = np.where(N[:, 5] >= az1, c, np.inf); j = e.argmin()
        if np.isfinite(e[j]) and (best is None or e[j] < best[0]): best = (e[j], i, j)
    if best is None: return None
    _, i, j = best; path = []
    while j >= 0: path.append(SL[i][j]); j = P[i][j]; i -= 1
    return np.array(path[::-1])


def report(X, rolls, xy, tag=""):
    bad, unseen, w = sl.check(X, rolls, xy); t, Q = sl.frames(X, rolls); sp = np.degrees(np.abs(np.diff(Q, axis=0)) * 30)
    print(f"{tag} checked poses unsafe {bad} unseen {unseen} | walls worst {w.min():.1f} median {np.median(w):.1f} | {t[-1]:.1f} s | joint speed max {sp[:, :4].max():.0f} roll {sp[:, 4].min():.0f}-{sp[:, 4].max():.0f} deg/s", flush=True)
    return bad, unseen, w


def place(r, bd): return (r * np.cos(np.radians(bd)), r * np.sin(np.radians(bd)))


import os; REAR = float(os.environ.get("SIDEPAN_REAR", 3.0))          # weight of rear views in the search
TABLE = HERE / "sidepan_table.npz"


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "seed":           # seed R_MM [MAP_FILE]: one more path in the table, for a brick R_MM straight ahead
        r = float(sys.argv[2]) / 1000; xy = (r, 0.0); mf = Path(sys.argv[3]) if len(sys.argv) > 3 else None
        if mf and mf.exists(): M = np.load(mf)
        else:
            M = sm.build(xy, 8.0, m_px=10, m_mm=0.006)
            if mf: np.save(mf, M)
        print(f"map: {len(M)} good poses ({time.time() - t0:.0f} s)"); pa = dp(M)
        if pa is None: sys.exit("no path through the map")
        rolls = pa[:, 4]; X = pa[:, :4]; da = np.abs(np.diff(sl.unwrap(pa[:, 5]))); free = (pa[:, 6] > 55.0) & (np.r_[0, da] > 30) & (np.r_[da, 0] > 30); report(X, rolls, xy, "map path :")
        X, free = sl.settle(X, rolls, xy, free); X, free = sl.settle(X, rolls, xy, free); report(X, rolls, xy, f"polished ({int(free.sum())} free knots):")
        T = dict(np.load(TABLE)) if TABLE.exists() else {}; k = f"{round(r * 1000):03d}"; T.update({"X" + k: X, "rolls" + k: rolls, "free" + k: free}); np.savez(TABLE, **T); print(f"{time.time() - t0:.0f} s; table: {sorted(x[1:] for x in T if x[0] == 'X')}")
