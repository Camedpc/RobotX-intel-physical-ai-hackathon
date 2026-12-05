"""One brick pose for a whole inspection.

During the inspection only the wrist-roll joint moves, so the camera turns about one fixed axis and, seen from the
camera, the brick turns about that same axis by an angle proportional to the joint reading. The brick's pose in every
frame is then given by: its pose in a reference frame, the axis, and the angle per joint unit. These few numbers are
fitted to the brick's outline in many frames at once.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .camera import Camera
from .model import BRICK, Brick
from .segment import Blob, gripper_mask

ROLL = 4          # index of wrist_roll in the joint vector
N_SAMPLES = 40    # outline samples per frame and direction


def rotation_phase(states: np.ndarray, tol: float = 1.0, min_sweep: float = 20.0) -> tuple[int, int]:
    """First and last frame (inclusive) of the stretch where only the wrist roll moves; (0, -1) if there is none."""
    s = np.asarray(states, float)
    i = int(np.argmax(s[:, ROLL]))
    still = np.all(np.abs(s[:, :4] - s[i, :4]) < tol, axis=1)
    a = b = i
    while a > 0 and still[a - 1]:
        a -= 1
    while b < len(s) - 1 and still[b + 1]:
        b += 1
    if np.ptp(s[a:b + 1, ROLL]) < min_sweep:
        return 0, -1
    return a, b


def resample(poly: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    """n points equally spaced along a closed polygon."""
    p = np.vstack([poly, poly[:1]])
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0], np.cumsum(d)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def signed_distance(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance from points to a convex polygon's outline, negative inside."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab).sum(-1) / ((ab * ab).sum(-1) + 1e-12), 0, 1)
    d = np.hypot(*np.moveaxis(ap - t[..., None] * ab, -1, 0)).min(1)
    cross = ab[None, :, 0] * ap[..., 1] - ab[None, :, 1] * ap[..., 0]
    inside = np.all(cross >= 0, 1) | np.all(cross <= 0, 1)
    return np.where(inside, -d, d)


@dataclass
class OrbitFit:
    rvec0: np.ndarray      # brick orientation in the camera frame at joint reading `roll0`
    t0: np.ndarray         # brick centre there, mm
    axis: np.ndarray       # unit direction of the roll axis in the camera frame
    point: np.ndarray      # a point of the axis, mm
    k: float               # radians of brick rotation (in the camera frame) per joint unit
    roll0: float
    cost: float = 0.0      # RMS outline error of the fit, pixels
    lag: float = 0.0       # frames by which the image is behind the joint reading

    def pose(self, roll: float) -> tuple[np.ndarray, np.ndarray]:
        """Brick rotation matrix and centre (mm) in the camera frame at a joint reading."""
        Rp = _axis_rotations(self.axis, np.array([self.k * (roll - self.roll0)]))[0]
        return Rp @ cv2.Rodrigues(self.rvec0)[0], Rp @ (self.t0 - self.point) + self.point

    def centres(self, rolls: np.ndarray) -> np.ndarray:
        """Brick centres (N, 3) at many joint readings."""
        Rp = _axis_rotations(self.axis, self.k * (np.asarray(rolls, float) - self.roll0))
        return Rp @ (self.t0 - self.point) + self.point

    # -- packing for the optimiser
    def pack(self) -> np.ndarray:
        return np.concatenate([self.rvec0, self.t0, self.axis[:2] / self.axis[2], self.point[:2], [self.k]])

    @classmethod
    def unpack(cls, x: np.ndarray, roll0: float) -> "OrbitFit":
        u = np.array([x[6], x[7], 1.0])
        return cls(x[0:3].copy(), x[3:6].copy(), u / np.linalg.norm(u), np.array([x[8], x[9], 0.0]), float(x[10]), roll0)


def _axis_rotations(u: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) about unit axis u by angles (N,)."""
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(ang)[:, None, None] * K + (1 - np.cos(ang))[:, None, None] * (K @ K)


X_SCALE = np.array([0.1, 0.1, 0.1, 5, 5, 5, 0.1, 0.1, 5, 5, 0.002])
# How far the axis, its point and the angle scale may sit from a prior before it costs as much as half a pixel.
PRIOR_SCALE = np.array([0.05, 0.05, 8.0, 8.0, 0.0012])


def wrist_orbit() -> OrbitFit:
    """The wrist-roll axis as the wrist camera of this SO-101 sees it: medians of ten self-calibrated episodes of
    the "360 inspecting" dataset (2026-12-05). It belongs to the camera mount, not to the scene."""
    axis = np.array([0.022, -0.497, 0.867])
    return OrbitFit(np.zeros(3), np.zeros(3), axis / np.linalg.norm(axis), np.array([-3.2, 79.3, 0.0]),
                    float(np.radians(1.79)), 0.0)


_OUTLINE_POINTS: dict = {}


def model_hull(cam: Camera, R: np.ndarray, t: np.ndarray, brick: Brick = BRICK) -> np.ndarray:
    pts = _OUTLINE_POINTS.get(brick)
    if pts is None:
        pts = _OUTLINE_POINTS[brick] = brick.outline_points
    px = cam.project(pts @ R.T + t)
    # Indices only from OpenCV (single precision); the points stay in double precision so that the small steps an
    # optimiser takes to measure a slope are not rounded away.
    return px[cv2.convexHull(px.astype(np.float32), returnPoints=False).ravel()]


class Outline:
    """What one frame contributes to a fit: the blob's outline samples, and which of them can be trusted."""

    def __init__(self, roll: float, blob: Blob, shape=(480, 640)):
        self.roll = roll
        self.hull = blob.hull
        self.samples = resample(blob.hull)
        self.cut = blob.cut
        self.shape = shape
        self._grip = gripper_mask(shape)
        self.ok = self.trusted(self.samples)

    def trusted(self, pts: np.ndarray) -> np.ndarray:
        h, w = self.shape
        x = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        inside = (pts[:, 0] > 4) & (pts[:, 1] > 4) & (pts[:, 0] < w - 5) & (pts[:, 1] < h - 5)
        return inside & (self._grip[y, x] == 0)

    def residuals(self, cam: Camera, R: np.ndarray, t: np.ndarray, brick: Brick = BRICK) -> np.ndarray:
        if t[2] < 20:
            return np.full(2 * N_SAMPLES, 50.0)
        mh = model_hull(cam, R, t, brick)
        if len(mh) < 3:
            return np.full(2 * N_SAMPLES, 50.0)
        ms = resample(mh)
        r1 = signed_distance(ms, self.hull) * self.trusted(ms)
        r2 = signed_distance(self.samples, mh) * self.ok
        return np.concatenate([r1, r2])


def _circle_fit(p: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.c_[2 * p, np.ones(len(p))]
    sol = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    c = sol[:2]
    return c, float(np.sqrt(max(sol[2] + c @ c, 1e-12)))


def _start_rotations(n: int = 2500) -> np.ndarray:
    """Rotation vectors spread over all orientations (the same set every call)."""
    return Rotation.random(n, random_state=0).as_rotvec()


def _fit_path(cam: Camera, use: list["Outline"], depth: float, roll0: float) -> list[tuple[float, np.ndarray]]:
    """Axis, angle scale and brick centre from the path of the blob's centre alone (orientation not needed).

    Returns candidate parameter vectors (rvec0 left at zero), best first.
    """
    cen = np.array([_poly_centre(o.hull) for o in use])
    cn = cam.normalise(cen)
    rolls = np.array([o.roll for o in use])
    area = np.array([cv2.contourArea(o.hull.astype(np.float32)) for o in use])
    c, _ = _circle_fit(cn)
    order = np.argsort(rolls)
    ang = np.unwrap(np.arctan2(cn[order, 1] - c[1], cn[order, 0] - c[0]))
    k0 = float(np.polyfit(rolls[order], ang, 1)[0])
    iref = int(np.argmin(np.abs(rolls - roll0)))

    def res(x, wz=60.0):
        f = OrbitFit.unpack(np.concatenate([np.zeros(3), x]), roll0)
        P = f.centres(rolls)
        if np.any(P[:, 2] < 20):
            return np.full(3 * len(rolls) + 1, 100.0)
        px = cam.project(P)
        z = P[:, 2] / P[iref, 2] - np.sqrt(area[iref] / area)       # farther = smaller
        return np.concatenate([(px - cen).ravel(), wz * z, [200.0 * (x[2] - depth) / depth]])

    out = []
    for k in (k0, -k0, 0.0316, -0.0316, 0.0175, -0.0175):
        for tilt in ((0, 0), (0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4)):
            x0 = np.concatenate([[cn[iref, 0] * depth, cn[iref, 1] * depth, depth], tilt, c * depth, [k]])
            sol = least_squares(res, x0, x_scale=X_SCALE[3:], diff_step=1e-4, loss="soft_l1", f_scale=3.0, max_nfev=200)
            out.append((float(np.sqrt(np.mean(sol.fun ** 2))), sol.x))
    out.sort(key=lambda s: s[0])
    keep: list[tuple[float, np.ndarray]] = []
    for c0, x in out:
        if all(np.linalg.norm((x - y) / X_SCALE[3:]) > 3 for _, y in keep):
            keep.append((c0, x))
    # A path seen from one camera fits almost as well with the axis leaning the other way; the outlines decide.
    x = keep[0][1].copy()
    x[5:7] += 2 * x[3:5] * x[2]
    x[3:5] *= -1
    sol = least_squares(res, x, args=(0.0,), x_scale=X_SCALE[3:], diff_step=1e-4, loss="soft_l1", f_scale=3.0, max_nfev=200)
    return [keep[0], (float(np.sqrt(np.mean(sol.fun ** 2))), sol.x)]


def _select(outlines: list[Outline], max_frames: int = 36) -> list[Outline]:
    good = [o for o in outlines if not o.cut and o.ok.mean() > 0.9] or outlines
    order = np.argsort([o.roll for o in good])
    return [good[i] for i in order[np.linspace(0, len(order) - 1, min(max_frames, len(order))).astype(int)]]


def _residual_fn(cam: Camera, roll0: float, brick: Brick, prior: OrbitFit | None):
    xp = None if prior is None else prior.pack()[6:]

    def res(x, frames):
        f = OrbitFit.unpack(x, roll0)
        r = np.concatenate([o.residuals(cam, *f.pose(o.roll), brick) for o in frames])
        if xp is None:
            return r
        return np.concatenate([r, 0.5 * np.sqrt(len(r)) * (x[6:] - xp) / PRIOR_SCALE])

    return res


def _rms(r: np.ndarray) -> float:
    return float(np.sqrt(np.mean(r ** 2)))


def polish(cam: Camera, outlines: list[Outline], start: OrbitFit, brick: Brick = BRICK,
           prior: OrbitFit | None = None, max_nfev: int = 80) -> OrbitFit:
    """Local refinement of an orbit on the trustworthy outlines."""
    use = _select(outlines)
    res = _residual_fn(cam, start.roll0, brick, prior)
    sol = least_squares(res, start.pack(), args=(use,), x_scale=X_SCALE, diff_step=1e-4, loss="soft_l1", f_scale=2.0,
                        max_nfev=max_nfev)
    fit = OrbitFit.unpack(sol.x, start.roll0)
    fit.cost = _rms(_residual_fn(cam, start.roll0, brick, None)(sol.x, use))
    return fit


def flipped(fit: OrbitFit, brick: Brick = BRICK) -> OrbitFit:
    """The same box with the stud face and the hollow face exchanged (and the height of the studs made up for)."""
    R0 = cv2.Rodrigues(fit.rvec0)[0]
    towards_camera = R0[:, 2] if R0[:, 2] @ fit.t0 < 0 else -R0[:, 2]
    studs_were_up = R0[:, 2] @ fit.t0 < 0
    t0 = fit.t0 + towards_camera * brick.stud_height * (1 if studs_were_up else -1)
    return OrbitFit(cv2.Rodrigues(R0 @ np.diag([1.0, -1.0, -1.0]))[0].ravel(), t0, fit.axis, fit.point, fit.k,
                    fit.roll0, fit.cost)


def fit_orbit(cam: Camera, outlines: list[Outline], brick: Brick = BRICK, prior: OrbitFit | None = None,
              max_frames: int = 36, verbose: bool = False, n_ref: int = 3, n_per: int = 6, n_try: int = 8
              ) -> OrbitFit:
    """Fit the orbit to the outlines. `prior` is the axis and angle scale known beforehand (see `wrist_orbit`);
    without it they are found from the brick's path in the image."""
    good = [o for o in outlines if not o.cut and o.ok.mean() > 0.9] or outlines
    use = _select(outlines, max_frames)
    ref = min(use, key=lambda o: abs(o.roll - np.median([q.roll for q in use])))
    roll0 = ref.roll
    area = cv2.contourArea(ref.hull.astype(np.float32))
    depth = cam.fx * np.sqrt(brick.width * (brick.width + brick.height) / 1.3 / max(area, 1.0))

    if prior is None:
        paths = _fit_path(cam, good[:: max(1, len(good) // 80)], depth, roll0)
    else:
        cref = cam.normalise(_poly_centre(ref.hull)[None])[0]
        paths = [(0.0, np.concatenate([[cref[0] * depth, cref[1] * depth, depth], prior.pack()[6:]]))]
    if verbose:
        for c0, x in paths:
            print(f"  path: rms {c0:.2f} px, k {np.degrees(x[7]):.3f} deg/unit, axis {np.round(x[3:5], 3)}, "
                  f"point {np.round(x[5:7], 1)}, centre {np.round(x[:3], 1)}")
    res = _residual_fn(cam, roll0, brick, prior)

    coarse = use[:: max(1, len(use) // 9)]
    rms = _rms

    # Candidate poses for the reference frame: fit a free box to single frames (several poses explain one outline),
    # carry each back to the reference reading along the path, and let all frames choose.
    cands: list[tuple[float, np.ndarray]] = []
    for _, xp in paths[:2]:
        orbit = OrbitFit.unpack(np.concatenate([np.zeros(3), xp]), roll0)
        centres = orbit.centres(np.array([o.roll for o in use]))
        for n in np.linspace(0, len(use) - 1, n_ref + 2).astype(int)[1:-1]:
            o = use[n]
            Rp = _axis_rotations(orbit.axis, np.array([orbit.k * (o.roll - roll0)]))[0]
            for r, x6 in single_frame_poses(cam, o, centres[n], brick)[:n_per]:
                R0 = Rp.T @ cv2.Rodrigues(x6[:3])[0]
                t0 = Rp.T @ (x6[3:] - orbit.point) + orbit.point
                x = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), t0, xp[3:]])
                cands.append((rms(res(x, coarse)), x))
    cands.sort(key=lambda c: c[0])
    best = None
    tried: list[np.ndarray] = []
    for c0, x in cands:
        if len(tried) >= n_try:
            break
        if any(_same_pose(x, y) for y in tried):
            continue
        tried.append(x)
        sol = least_squares(res, x, args=(coarse,), x_scale=X_SCALE, diff_step=1e-4, loss="soft_l1", f_scale=2.0,
                            max_nfev=40)
        if verbose:
            print(f"    candidate {c0:.2f} -> {rms(sol.fun):.2f} px")
        if best is None or rms(sol.fun) < best[0]:
            best = (rms(sol.fun), sol.x)
    fit = polish(cam, outlines, OrbitFit.unpack(best[1], roll0), brick, prior)
    if verbose:
        print(f"  full fit: {best[0]:.2f} -> {fit.cost:.2f} px")
    return fit


def single_frame_poses(cam: Camera, o: "Outline", centre: np.ndarray, brick: Brick = BRICK, n_starts: int = 40
                       ) -> list[tuple[float, np.ndarray]]:
    """Distinct box poses (rvec, t) that explain one frame's outline, best first, with their RMS error in pixels."""
    def res(x):
        return o.residuals(cam, cv2.Rodrigues(x[:3])[0], x[3:], brick)

    rots = _start_rotations()
    scored = sorted(((float(np.minimum(np.abs(res(np.concatenate([rv, centre]))), 15).mean()), k)
                     for k, rv in enumerate(rots)))
    sols = []
    for _, k in scored[:n_starts]:
        sol = least_squares(res, np.concatenate([rots[k], centre]), x_scale=X_SCALE[:6], diff_step=1e-4,
                            loss="soft_l1", f_scale=2.0, max_nfev=40)
        sols.append((float(np.sqrt(np.mean(sol.fun ** 2))), sol.x))
    sols.sort(key=lambda s: s[0])
    out: list[tuple[float, np.ndarray]] = []
    for r, x in sols:
        if not any(_same_pose(x, y) for _, y in out):
            out.append((r, x))
    return out


_QUARTER_TURNS = [Rotation.from_euler("z", q, degrees=True) for q in (0, 90, 180, 270)]


def _same_pose(x: np.ndarray, y: np.ndarray) -> bool:
    """Same brick pose, counting the four ways a 2x2 brick can be turned about its stud axis as one."""
    d = Rotation.from_rotvec(x[:3]).inv() * Rotation.from_rotvec(y[:3])
    return min((d * q).magnitude() for q in _QUARTER_TURNS) < 0.15 and np.linalg.norm(x[3:6] - y[3:6]) < 5


def _poly_centre(poly: np.ndarray) -> np.ndarray:
    m = cv2.moments(poly.astype(np.float32))
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]) if m["m00"] else poly.mean(0)
