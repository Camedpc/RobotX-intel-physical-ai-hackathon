"""Score the frames of one scan with the team's PatchCore model, on OpenVINO.

Same recipe as anomaly/docs/make_dataset.md section 6, so the model sees what it was trained on:
    find the brick by colour -> brick-only 224 px crop on grey -> PatchCore anomaly map
    -> frame score = highest value in the CENTRE of the brick (the edges light up on any brick)
    -> scan score  = mean (or median) of the frame scores

Runs with plain `openvino` (no Anomalib install). Scores come out between 0 and 1 (about 0.5-0.6 on the
bricks tried so far); Anomalib's own good/defective label is not usable on new footage (anomaly/README.md),
so the threshold must be set from good bricks scanned at the station.
"""

from __future__ import annotations

import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "anomaly" / "scripts"))

from cube_crop import cube_mask, hull_fill, quad_fill, solidity, tight_crop, zone_for_crop, zone_score  # noqa: E402
from make_dataset import Detector  # noqa: E402

# (hue, tolerance, min saturation, silhouette fill) - anomaly/docs/MODELS.md for the first three
PRESETS: dict[str, tuple[float, float, int, str]] = {
    "green": (79, 14, 110, "hull"),
    "red": (174, 5, 150, "hull"),
    "cream": (24, 8, 40, "quad"),
    "blue": (108, 14, 110, "hull"),
    "yellow": (28, 10, 110, "hull"),
    "orange": (14, 8, 110, "hull"),
}


@dataclass
class FrameResult:
    name: str
    score: float | None  # None: no usable brick in this frame
    colour: str | None = None
    why: str = ""
    ms: float = 0.0
    overlay: np.ndarray | None = field(default=None, repr=False)


class AnomalyChecker:
    def __init__(self, models: dict[str, str], device: str = "GPU", default_model: str | None = None, colours: list[str] | None = None,
                 aggregate: str = "mean", zone_frac: float = 0.3, min_solidity: float = 0.75, heat_max: float | None = None,
                 brick_area: tuple[float, float] = (0.003, 0.12)) -> None:
        import openvino as ov

        self.core = ov.Core()
        self.device, self.aggregate, self.zone_frac, self.min_solidity, self.heat_max = device, aggregate, zone_frac, min_solidity, heat_max
        self.brick_area = tuple(brick_area)  # blob area as a fraction of the frame
        self.colours = colours or list(PRESETS)
        self.paths = {c: Path(p).expanduser() for c, p in models.items()}
        self.default_model = default_model or next(iter(models))
        self._compiled: dict[str, object] = {}
        for colour, path in self.paths.items():
            if not path.exists():
                raise FileNotFoundError(f"anomaly model for {colour}: {path}")

    def describe(self) -> dict:
        return {"detector": "PatchCore (resnet18), OpenVINO", "detector_device": self.device, "detector_models": sorted(self.paths),
                "aggregation": self.aggregate}

    def _model(self, colour: str):
        key = colour if colour in self.paths else self.default_model
        if key not in self._compiled:
            try:
                self._compiled[key] = self.core.compile_model(str(self.paths[key]), self.device)
            except Exception:  # e.g. the iGPU is full with a Pi0.5 policy
                self._compiled[key] = self.core.compile_model(str(self.paths[key]), "CPU")
                self.device = "CPU"
        return self._compiled[key], key

    def find_brick(self, frame: np.ndarray, only: str | None = None):
        """The brick-sized coloured blob closest to the image centre -> (colour, hit, detector).

        The scan centres the brick, and the plates around it are coloured too: size and position tell them apart.
        """
        h, w = frame.shape[:2]
        best = None
        for colour in ([only] if only else self.colours):
            hue, tol, sat, _ = PRESETS[colour]
            det = Detector(hue, tol, sat)
            hit = det.find(frame)
            if not hit or hit[3] or not self.brick_area[0] <= hit[2] / (h * w) <= self.brick_area[1]:
                continue
            off = float(np.hypot(hit[0] - w / 2, hit[1] - h / 2))
            if best is None or off < best[0]:
                best = (off, colour, hit, det)
        return best[1:] if best else None

    def score_frame(self, frame: np.ndarray, name: str = "", colour: str | None = None) -> FrameResult:
        t0 = time.perf_counter()
        found = self.find_brick(frame, colour)
        if not found:
            return FrameResult(name, None, why="no brick found (or cut by the image border)")
        colour, (cx, cy, area, _), det = found
        mask = cube_mask(frame, cx, cy, area, det.hue, det.tol, det.min_sat)
        if mask is None or solidity(mask) < self.min_solidity:
            return FrameResult(name, None, colour, "brick outline too ragged")
        if PRESETS[colour][3] == "quad":
            mask, _ = quad_fill(mask)
        else:
            mask = hull_fill(mask, frame=frame)
        crop, _ = tight_crop(frame, mask, size=224, margin=0.06)
        model, used = self._model(colour)
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = model(x)
        amap = np.squeeze(out["anomaly_map"])
        zone = zone_for_crop(crop, self.zone_frac)
        score = zone_score(amap, zone)
        why = "" if used == colour else f"no {colour} model: scored with the {used} one, not reliable"
        return FrameResult(name, float(score), colour, why, (time.perf_counter() - t0) * 1000, self._overlay(crop, amap, zone, score))

    def _overlay(self, crop: np.ndarray, amap: np.ndarray, zone: np.ndarray | None, score: float) -> np.ndarray:
        """The crop with the anomaly map on top; the scale is fixed (heat_max) so frames can be compared by eye."""
        amap = cv2.resize(amap, (crop.shape[1], crop.shape[0]))
        top = self.heat_max or max(float(amap.max()), 1e-6)
        norm = np.clip(amap / top, 0, 1)
        heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        alpha = (0.15 + 0.6 * norm)[..., None]
        if zone is not None:
            alpha = alpha * np.where(zone, 1.0, 0.35)[..., None]  # outside the centre zone does not count: dim it
        over = (crop * (1 - alpha) + heat * alpha).astype(np.uint8)
        if zone is not None:
            cnts, _ = cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(over, cnts, -1, (255, 255, 255), 1, cv2.LINE_AA)
        return over

    def score_scan(self, frames: list[Path], out_dir: Path, on_frame=None) -> tuple[list[FrameResult], float | None, dict]:
        """Score every frame; write overlays to out_dir. Returns (per frame, scan score or None, info)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        results: list[FrameResult] = []
        colour = None
        for i, path in enumerate(frames):
            img = cv2.imread(str(path))
            r = self.score_frame(img, path.name, colour) if img is not None else FrameResult(path.name, None, why="unreadable image")
            if r.score is not None:
                colour = colour or r.colour  # one brick per scan: keep the colour of the first frame that found it
                cv2.imwrite(str(out_dir / f"{path.stem}.jpg"), r.overlay)
            results.append(r)
            if on_frame:
                on_frame(i, r)
        scores = [r.score for r in results if r.score is not None]
        total = None
        if scores:
            total = float(statistics.median(scores) if self.aggregate == "median" else statistics.fmean(scores))
        warnings = sorted({r.why for r in results if r.score is not None and r.why})
        info = {"colour": colour, "frames_used": len(scores), "frames_total": len(frames), "aggregation": self.aggregate,
                "device": self.device, "ms_per_frame": round(statistics.fmean([r.ms for r in results if r.score is not None]), 1) if scores else None,
                "warning": "; ".join(warnings) or None}
        return results, total, info
