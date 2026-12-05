"""The cube colour palette: which colours the detector accepts as bricks, and how to manage them.

The detector only turns a blob into a cube when its hue is on a whitelist (`ColorBlobConfig.cube_hues`,
pairs of (hue, tolerance) on the OpenCV scale 0..180, red wraps around 0/180). That is what keeps clutter such
as a yellow bottle out. `Palette` is the editable form of that list: add a colour by sampling an object in the
image, widen / narrow / remove any entry (the built-in ones too), switch the whitelist off ("any vivid
colour"), reset to the preset, save and load as JSON. The live app shows it as the Colours panel.

Adding a colour is checked, because some colours do not work well (see `check_new_colour`): too pale to be
detected, too close to an existing colour (ids can swap, the tracker treats hues within `hue_threshold` as the
same colour), too close to a bowl, or warm enough to be confused with skin and wood.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .colour import circular_mean_hue, hue_distance
from .detector import ColorBlobConfig, ColorBlobDetector

TOL_MIN, TOL_MAX, TOL_STEP = 3.0, 20.0, 2.0


def hue_name(h: float) -> str:
    """Rough colour name for an OpenCV hue (for labels only)."""
    h = h % 180.0
    for limit, name in ((6, "red"), (14, "orange"), (32, "yellow"), (85, "green"), (98, "cyan"), (130, "blue"),
                        (150, "purple"), (170, "pink")):
        if h < limit:
            return name
    return "red"


def hue_bgr(h: float) -> tuple[int, int, int]:
    """A vivid BGR swatch colour for a hue."""
    px = np.uint8([[[int(round(h)) % 180, 230, 235]]])
    b, g, r = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


@dataclass
class ColourEntry:
    hue: float
    tol: float

    @property
    def name(self) -> str:
        return hue_name(self.hue)


@dataclass
class Palette:
    entries: list[ColourEntry] = field(default_factory=list)
    any_colour: bool = False  # True: no whitelist, every vivid colour can be a cube
    default_entries: list[ColourEntry] = field(default_factory=list)
    default_any: bool = False

    @classmethod
    def from_cube_hues(cls, cube_hues) -> "Palette":
        """cube_hues: the detector's whitelist, or None for "no whitelist"."""
        entries = [] if cube_hues is None else [ColourEntry(float(h), float(t)) for h, t in cube_hues]
        return cls(list(entries), cube_hues is None, [ColourEntry(e.hue, e.tol) for e in entries], cube_hues is None)

    def cube_hues(self) -> tuple[tuple[float, float], ...] | None:
        """What to put in `ColorBlobConfig.cube_hues` (a fresh immutable tuple: safe to swap while detecting)."""
        return None if self.any_colour else tuple((e.hue, e.tol) for e in self.entries)

    # ---- editing ------------------------------------------------------------

    def match(self, hue: float) -> int | None:
        """Index of the entry this hue belongs to (closest centre within its tolerance), else None."""
        best = None
        for i, e in enumerate(self.entries):
            d = hue_distance(hue, e.hue)
            if d <= e.tol and (best is None or d < best[0]):
                best = (d, i)
        return None if best is None else best[1]

    def add(self, hue: float, tol: float) -> int:
        self.entries.append(ColourEntry(round(float(hue) % 180.0, 1), float(np.clip(tol, TOL_MIN, TOL_MAX))))
        self.any_colour = False
        return len(self.entries) - 1

    def remove(self, i: int) -> ColourEntry:
        return self.entries.pop(i)

    def adjust(self, i: int, delta: float) -> float:
        e = self.entries[i]
        e.tol = float(np.clip(e.tol + delta, TOL_MIN, TOL_MAX))
        return e.tol

    def reset(self) -> None:
        self.entries = [ColourEntry(e.hue, e.tol) for e in self.default_entries]
        self.any_colour = self.default_any

    def nearest(self, hue: float) -> int | None:
        """Index of the entry whose centre is closest to this hue (regardless of its tolerance)."""
        if not self.entries:
            return None
        return min(range(len(self.entries)), key=lambda i: hue_distance(hue, self.entries[i].hue))

    def recentre(self, blobs: list[tuple[float, float]], reach: float = 25.0, margin: float = 3.0
                 ) -> list[tuple[int, float, float, float, float]]:
        """Widen each colour's band to include the brick actually seen, e.g. after the lighting or the camera's white
        balance shifted every hue (a green brick read 79 in one recording and 62 under a locked white balance).

        `blobs` are (hue, area) of vivid cube-shaped things seen, whatever their colour. An entry takes the largest
        blob that is within `reach` hue units of it AND closer to it than to any other entry. If that brick's hue is
        not safely inside the band (within tol - 2), the band is stretched to cover the brick (plus `margin`) while
        still covering what it covered before, so hues that were right in other lighting keep working; the width is
        capped at TOL_MAX (then the centre moves toward the brick). Each blob is used once.
        Returns [(index, old hue, old tol, new hue, new tol)]."""
        changes, used = [], set()
        for i, e in enumerate(self.entries):
            cand = [(a, k, h) for k, (h, a) in enumerate(blobs)
                    if k not in used and hue_distance(h, e.hue) <= reach and self.nearest(h) == i]
            if not cand:
                continue
            _, k, h = max(cand)
            used.add(k)
            d = (h - e.hue + 90.0) % 180.0 - 90.0  # signed hue offset of the brick from the centre, -90..90
            if abs(d) <= e.tol - 2.0:
                continue  # already well inside the band
            lo, hi = min(-e.tol, d - margin), max(e.tol, d + margin)
            tol = (hi - lo) / 2.0
            centre = (lo + hi) / 2.0
            if tol > TOL_MAX:  # cannot stretch further: keep the brick inside, give up the far edge
                tol = TOL_MAX
                centre = d - TOL_MAX + margin if d < 0 else d + TOL_MAX - margin
                centre = float(np.clip(centre, -TOL_MAX, TOL_MAX)) if abs(centre) > abs(d) else centre
            old = (e.hue, e.tol)
            e.hue, e.tol = round((e.hue + centre) % 180.0, 1), round(tol, 1)
            changes.append((i, old[0], old[1], e.hue, e.tol))
        return changes

    def names(self) -> list[str]:
        """Unique labels: red, blue, blue 2 ..."""
        seen: dict[str, int] = {}
        out = []
        for e in self.entries:
            seen[e.name] = seen.get(e.name, 0) + 1
            out.append(e.name if seen[e.name] == 1 else f"{e.name} {seen[e.name]}")
        return out

    # ---- persistence --------------------------------------------------------

    def to_dict(self) -> dict:
        return {"any_colour": self.any_colour, "colours": [{"hue": e.hue, "tol": e.tol} for e in self.entries]}

    def load_dict(self, data: dict) -> None:
        self.entries = [ColourEntry(float(c["hue"]), float(np.clip(c["tol"], TOL_MIN, TOL_MAX))) for c in data.get("colours", [])]
        self.any_colour = bool(data.get("any_colour", False))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1))
        tmp.replace(p)

    def load(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        self.load_dict(json.loads(p.read_text()))
        return True


# ---- learning a colour from the image --------------------------------------------


@dataclass
class ColourSample:
    hue: float
    sat: float
    val: float
    tol: float  # suggested tolerance
    coverage: float  # share of the sampled window that was coloured


def sample_colour(bgr: np.ndarray, x: float, y: float, radius: int | None = None) -> ColourSample | None:
    """Colour of the object under (x, y): the dominant vivid hue in a small window around the click.

    None when the window is mostly table / background (click nearer the middle of the object)."""
    h, w = bgr.shape[:2]
    r = radius or max(6, int(0.012 * w))
    x0, x1, y0, y1 = max(0, int(x) - r), min(w, int(x) + r + 1), max(0, int(y) - r), min(h, int(y) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = cv2.GaussianBlur(bgr, (5, 5), 0)[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    coloured = (hsv[:, 1] >= 50) & (hsv[:, 2] >= 70)
    coverage = float(coloured.mean())
    if coverage < 0.3:
        return None
    px = hsv[coloured]
    peak = ColorBlobDetector._hue_peak(px[:, 0])
    near = np.array([hue_distance(float(v), peak) <= 10 for v in px[:, 0]])
    px = px[near]
    if px.shape[0] < 10:
        return None
    hue = circular_mean_hue(px[:, 0])
    dev = np.array([hue_distance(float(v), hue) for v in px[:, 0]])
    tol = float(np.clip(np.percentile(dev, 95) + 5.0, 8.0, 14.0))
    return ColourSample(hue, float(np.median(px[:, 1])), float(np.median(px[:, 2])), tol, coverage)


@dataclass
class ColourCheck:
    ok: bool
    refusal: str | None = None  # why it cannot be added
    warnings: list[str] = field(default_factory=list)  # added, but be careful

    def message(self) -> str:
        return self.refusal or "; ".join(self.warnings)


def check_new_colour(
    sample: ColourSample,
    palette: Palette,
    cfg: ColorBlobConfig,
    hue_threshold: float = 15.0,
    bowl_hues: list[float] | None = None,
) -> ColourCheck:
    """Can this colour be added, and what should the user watch out for?"""
    if sample.sat < cfg.cube_min_saturation:
        return ColourCheck(False, f"too pale (saturation {sample.sat:.0f}, cubes need {cfg.cube_min_saturation}): "
                                  "it would not be detected")
    i = palette.match(sample.hue)
    if i is not None and not palette.any_colour:
        e = palette.entries[i]
        return ColourCheck(False, f"already tracked as {palette.names()[i]} (hue {e.hue:.0f} +-{e.tol:.0f})")
    warn: list[str] = []
    names = palette.names()
    for j, e in enumerate(palette.entries):
        if hue_distance(sample.hue, e.hue) <= hue_threshold:
            warn.append(f"within {hue_threshold:.0f} hue units of {names[j]} (hue {e.hue:.0f}): the tracker treats them "
                        "as the same colour, ids can swap")
            break
    for b in bowl_hues or []:
        if hue_distance(sample.hue, b) <= 10:
            warn.append(f"close to a {hue_name(b)} bowl (hue {b:.0f}): may be confused with it")
            break
    if 6 <= sample.hue <= 30:
        warn.append("orange / yellow overlaps skin, wood and cables: keep the ROI tight")
    if sample.sat < cfg.cube_min_saturation + 40:
        warn.append(f"borderline saturation ({sample.sat:.0f}): may drop out in shadow")
    return ColourCheck(True, None, warn)
