"""Run one episode: segment, fit the orbit, refine each frame, and name what is visible."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .camera import Camera
from .model import BRICK, EDGES, FACE_CORNERS, FACE_NORMALS, FACES, Brick
from .faces import stud_and_tube_edges, studs_share
from .orbit import ROLL, OrbitFit, Outline, fit_orbit, flipped, model_hull, polish, rotation_phase, wrist_orbit
from .segment import brick_mask


@dataclass
class FrameResult:
    frame: int
    roll: float
    R: np.ndarray                     # brick axes in the camera frame
    t: np.ndarray                     # brick centre in the camera frame, mm
    corners: np.ndarray               # (8, 2) pixels, model.py order; hidden corners included
    visible_faces: list[str]          # names from model.FACES, the same physical face all episode long
    visible_edges: list[int]          # indices into model.EDGES
    visible_corners: list[int]
    iou: float                        # overlap of the model outline with the segmented brick; nan if not segmented
    seen: bool                        # the brick was segmented in this frame
    roles: dict = field(default_factory=dict)   # face name -> "dessus" / "dessous" / "cote"


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a32, b32)
    union = cv2.contourArea(a32) + cv2.contourArea(b32) - inter
    return float(inter / union) if union > 0 else 0.0


def visibility(R: np.ndarray, t: np.ndarray, brick: Brick = BRICK) -> tuple[list[str], list[int], list[int]]:
    faces = []
    c = brick.corners
    for name in FACES:
        centre = c[list(FACE_CORNERS[name])].mean(0) @ R.T + t
        if (R @ np.array(FACE_NORMALS[name], float)) @ centre < 0:
            faces.append(name)
    corner_ids = sorted({i for f in faces for i in FACE_CORNERS[f]})
    edges = [e for e, (i, j) in enumerate(EDGES)
             if any(i in FACE_CORNERS[f] and j in FACE_CORNERS[f] for f in faces)]
    return faces, edges, corner_ids


def face_roles(poses: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Which face is up ("dessus"), which is on the table ("dessous"): the camera looks down at the brick all along."""
    score = {}
    for name in FACES:
        n = np.array(FACE_NORMALS[name], float)
        score[name] = float(np.mean([-(R @ n) @ (t / np.linalg.norm(t)) for R, t in poses]))
    up = max(score, key=score.get)
    down = min(score, key=score.get)
    return {f: "dessus" if f == up else "dessous" if f == down else "cote" for f in FACES}


def _fit_frames(states: np.ndarray, a: int, b: int, have: set[int]) -> list[int]:
    """Frames of the phase where the other joints sit closest to their usual place (the orbit model holds there)."""
    ref = np.median(states[a:b + 1, :4], axis=0)
    dev = np.abs(states[:, :4] - ref).max(1)
    pick: list[int] = []
    for thr in (1.0, 1.5, 2.0, 3.0, 1e9):
        pick = [i for i in range(a, b + 1) if i in have and dev[i] < thr]
        if len(pick) >= 60 and np.ptp(states[pick, ROLL]) > 120:
            break
    return pick


def track_episode(video: str, states: np.ndarray, cam: Camera, brick: Brick = BRICK,
                  prior: OrbitFit | None | str = "wrist", refine: bool = True, verbose: bool = False
                  ) -> tuple[list[FrameResult], OrbitFit | None]:
    """Edges, corners and faces for every frame of the episode's rotation.

    `prior` is the wrist-roll axis as the camera sees it: "wrist" for the stored one, None to find it from this
    episode alone, or an OrbitFit.
    """
    if isinstance(prior, str):
        prior = wrist_orbit()
    a, b = rotation_phase(states, tol=4.0)
    if b < a:
        return [], None
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    outlines: dict[int, Outline] = {}
    grays: dict[int, np.ndarray] = {}
    near = colour = None
    colours = []
    for i in range(a, b + 1):
        ok, frame = cap.read()
        if not ok:
            break
        blob = brick_mask(frame, near=near, colour=colour)
        if blob is None:
            continue
        near = blob.centre
        colours.append(blob.colour)
        if len(colours) == 15:
            colour = np.median(colours, 0)
        outlines[i] = Outline(float(states[i, ROLL]), blob, frame.shape[:2])
        if i % 3 == 0:
            grays[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if len(outlines) < 10:
        return [], None
    fit_on = _fit_frames(states, a, b, set(outlines))
    fit_outlines = [outlines[i] for i in fit_on]

    # The image lags the joint reading by a frame or two; at 3.6 degrees per frame that matters, and it shows as
    # the forward and the return sweep disagreeing. Fit with a typical lag, then keep the lag that fits best.
    idx = np.arange(len(states))

    def set_lag(lag: float) -> dict[int, float]:
        rolls = {i: float(np.interp(i - lag, idx, states[:, ROLL])) for i in range(a, b + 1)}
        for i, o in outlines.items():
            o.roll = rolls[i]
        return rolls

    lag = 1.5
    roll_of = set_lag(lag)
    fit = fit_orbit(cam, fit_outlines, brick, prior=prior, verbose=verbose)
    for trial in (0.0, 0.75, 2.25, 3.0):
        set_lag(trial)
        other = polish(cam, fit_outlines, fit, brick, prior)
        if verbose:
            print(f"  lag {trial} frames: {other.cost:.2f} px (lag {lag}: {fit.cost:.2f})")
        if other.cost < fit.cost - 0.05:
            fit, lag = other, trial
    roll_of = set_lag(lag)

    frames = list(range(a, b + 1))

    def follow(fit: OrbitFit) -> np.ndarray:
        """Per-frame corrections (rotation vector, mm) on top of the orbit, for what the orbit does not explain:
        other joints drifting, backlash."""
        deltas = np.zeros((len(frames), 6))
        if not refine:
            return deltas
        # Each frame's correction starts from its neighbour's and is held close to it (rotation in px per rad,
        # translation in px per mm), and never far from the whole-episode solution, which carries the identities.
        w = np.array([180.0, 180.0, 180.0, 4.5, 4.5, 3.0])
        w0 = np.array([150.0, 150.0, 150.0, 0.3, 0.3, 0.2])

        def correct(n: int, start: np.ndarray) -> np.ndarray:
            o = outlines.get(frames[n])
            if o is None or o.ok.mean() < 0.5:
                return start
            R, t = fit.pose(roll_of[frames[n]])

            def res(d):
                Rd = Rotation.from_rotvec(d[:3]).as_matrix() @ R
                return np.concatenate([o.residuals(cam, Rd, t + d[3:], brick), (d - start) * w, d * w0])

            return least_squares(res, start, x_scale=[0.05] * 3 + [2] * 3, diff_step=1e-4, loss="soft_l1",
                                 f_scale=2.0, max_nfev=20).x

        def err(n: int) -> float:
            o = outlines.get(frames[n])
            if o is None or frames[n] not in fit_on:
                return 1e9
            return float(np.abs(o.residuals(cam, *fit.pose(o.roll), brick)).mean())

        anchor = min(range(len(frames)), key=err)
        d = np.zeros(6)
        for n in range(anchor, len(frames)):
            d = deltas[n] = correct(n, d)
        d = deltas[anchor]
        for n in range(anchor - 1, -1, -1):
            d = deltas[n] = correct(n, d)
        return median_filter(deltas, size=(5, 1), mode="nearest")

    def pose(fit: OrbitFit, deltas: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        R, t = fit.pose(roll_of[frames[n]])
        return Rotation.from_rotvec(deltas[n, :3]).as_matrix() @ R, t + deltas[n, 3:]

    deltas = follow(fit)

    # A brick lying flat has the same outline either way up: look inside its top face for studs or the tube, at
    # the corrected poses (the rims are a few pixels wide).
    top = [f for f, r in face_roles([pose(fit, deltas, n) for n in range(len(frames))]).items() if r == "dessus"][0]
    if top in ("studs", "hollow"):
        side = 1 if top == "studs" else -1
        samples = [v for n, i in enumerate(frames) if i in grays
                   and (v := stud_and_tube_edges(grays[i], cam, *pose(fit, deltas, n), side, brick)) is not None]
        share = studs_share(samples)
        if verbose:
            print(f"  top face fitted as {top}; stud rims beat the tube rim in {share:.0%} of {len(samples)} frames")
        if len(samples) >= 5 and (share < 0.5) == (top == "studs"):
            other = polish(cam, fit_outlines, flipped(fit, brick), brick, prior)
            if verbose:
                print(f"  turned over: outline error {fit.cost:.2f} -> {other.cost:.2f} px")
            if other.cost < 1.5 * fit.cost + 1.0:
                fit = other
                deltas = follow(fit)

    out = []
    poses = []
    for n, i in enumerate(frames):
        R, t = pose(fit, deltas, n)
        poses.append((R, t))
        faces, edges, cids = visibility(R, t, brick)
        o = outlines.get(i)
        iou = _iou(model_hull(cam, R, t, brick), o.hull) if o is not None else float("nan")
        out.append(FrameResult(i, roll_of[i], R, t, cam.project(brick.corners @ R.T + t), faces, edges,
                               cids, iou, o is not None))
    roles = face_roles(poses)
    for r in out:
        r.roles = roles
    fit.lag = lag
    return out, fit
