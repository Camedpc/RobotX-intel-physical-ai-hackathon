"""Safety check on the overhead camera: too many bricks off the plates, or a brick out of the arm's reach.

The tracker segments the plates (baskets) and the bricks (cubes) in every frame. Two alarms are raised:

* ``loose``: more than ``max_loose`` bricks (2 by default) are not on a plate, for ``hold_s`` seconds;
* ``out_of_reach``: a brick has lain still outside the arm's working space for ``hold_s`` seconds (a brick
  carried by the gripper, or a red part of the arm itself, keeps moving).

A brick is on a plate when its centre or at least half of it lies on a plate's mask, or when what surrounds it
is coloured (a plate the tracker missed: on the table, or in the gripper, a brick is surrounded by grey and
white). A pale bowl full of bricks is often not reported by the tracker, so big saturated regions of the
table also count as plates. Detections off the table (arm parts in the air, the wall) and specks are ignored.

The working space and the table are polygons in normalised image coordinates, ``{"roi": [[x, y], ...]}``,
the format ``scripts/pick_roi.py`` saves, so they can be clicked on the live camera. Without them the
Robot'X overhead camera's table and the area the arm reached in the "final sorting" recordings are used.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from ..tracking import ColorBlobConfig, ColorBlobDetector, FastLocator, ObjectClass, Palette, SceneTracker, keep_mask

Polygon = tuple[tuple[float, float], ...]

# The Robot'X overhead camera (640x480) looks at the arm across the table.
# The table: everything a brick can lie on.
DEFAULT_TABLE: Polygon = ((0.0, 0.44), (0.69, 0.39), (1.0, 0.43), (1.0, 1.0), (0.0, 1.0))
# The arm's working space: the table from the arm's base out to the near edge of the image, left of the tripod.
DEFAULT_WORKSPACE: Polygon = (
    (0.0, 0.52),
    (0.19, 0.46),
    (0.69, 0.42),
    (0.84, 0.47),
    (0.94, 0.69),
    (1.0, 0.88),
    (1.0, 1.0),
    (0.0, 1.0),
)
# The live app's colour list, so the check tracks the same bricks as the live app.
LIVE_APP_COLOURS = Path(__file__).resolve().parents[3] / "colours.json"

_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_RING = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))  # 8 px around a brick
_MIN_VALUE = 60  # darker pixels (cables, shadows) have no reliable saturation
_GREEN, _ORANGE, _RED, _PLATE, _WHITE = (60, 200, 60), (0, 150, 255), (0, 0, 255), (255, 160, 0), (255, 255, 255)
_GREY = (170, 170, 170)


@dataclass
class SafetyConfig:
    workspace: Polygon = DEFAULT_WORKSPACE
    """The arm's working space on the table, normalised to 0..1."""
    table: Polygon = DEFAULT_TABLE
    """Where bricks can lie; detections outside it are not bricks on the table and are ignored."""
    max_loose: int = 2
    """Alarm when more than this many bricks are not on a plate."""
    hold_s: float = 1.0
    """How long a condition must last before its alarm goes on (and a brick out of reach lie still)."""
    still_frac: float = 0.02
    """A brick lies still while its centre stays within this part of the image width."""
    on_plate_frac: float = 0.5
    """The part of a brick that must lie on a plate (or its centre) to count as on the plate."""
    min_brick_frac: float = 0.0008
    """Smaller detections (specks) are not bricks: 250 pixels at 640x480."""
    plate_min_frac: float = 0.008
    """Colour fallback for plates the tracker misses: a saturated region of at least this part of the image,
    on the table, once the tracked bricks are taken out."""
    plate_min_saturation: int = 35
    """The table, the arm and the tripod are grey or white (saturation under 15); plates are coloured."""
    ring_colour_frac: float = 0.6
    """A brick also counts as on a plate when this part of the 8 px around it is coloured."""
    plate_memory_s: float = 3.0
    """A plate found by colour stays a plate this long when the arm hides it."""

    @staticmethod
    def load_polygon(path: str | Path) -> Polygon:
        """A polygon saved by ``scripts/pick_roi.py``: ``{"roi": [[x, y], ...]}``."""
        return tuple((float(x), float(y)) for x, y in json.loads(Path(path).read_text())["roi"])


@dataclass
class Tracked:
    """One tracked object in one frame."""

    key: str
    role: str  # "cube" or "basket"
    mask: np.ndarray  # bool, HxW
    centroid: tuple[float, float]


@dataclass
class Brick:
    key: str
    centroid: tuple[float, float]
    on_plate: bool
    in_workspace: bool
    still_s: float = 0.0
    """How long it has lain where it is."""


@dataclass
class SafetyStatus:
    t: float
    bricks: list[Brick] = field(default_factory=list)
    plates: list[str] = field(default_factory=list)
    alarms: dict[str, str] = field(default_factory=dict)
    """Alarm name (``loose``, ``out_of_reach``) to its message, for the alarms that are on."""

    @property
    def loose(self) -> list[Brick]:
        return [brick for brick in self.bricks if not brick.on_plate]

    @property
    def out_of_reach(self) -> list[Brick]:
        return [brick for brick in self.bricks if not brick.in_workspace]

    @property
    def ok(self) -> bool:
        return not self.alarms


class ObjectTracker:
    """The tracker the live app runs, giving each frame's cubes and baskets with their masks.

    It calibrates on the first frame it is given.
    """

    def __init__(self, colours: str | Path | None = None) -> None:
        config = ColorBlobConfig.hackathon()
        if colours is not None:
            palette = Palette.from_cube_hues(config.cube_hues)
            palette.load(colours)
            config.cube_hues = palette.cube_hues()
        self.tracker = SceneTracker(ColorBlobDetector(config))
        self.follower = FastLocator()
        self.calibrated = False

    def step(self, bgr: np.ndarray, t: float) -> list[Tracked]:
        if not self.calibrated:
            self.tracker.calibrate(bgr)
            self.calibrated = True
        objects = []
        for track in self.follower.refine(bgr, self.tracker.update(bgr, t=t), now=t):
            mask = keep_mask([track], [track.key], dilate_px=0)
            if mask is None or not mask.any():
                continue
            role = "cube" if track.cls is ObjectClass.CUBE else "basket"
            mask = _solid(mask > 0) if role == "cube" else mask > 0
            objects.append(Tracked(track.key, role, mask, (float(track.centroid[0]), float(track.centroid[1]))))
        return objects


def _solid(mask: np.ndarray) -> np.ndarray:
    """A brick's mask filled out to its convex outline (on a dark brick only the lit edges are found)."""
    points = cv2.findNonZero(mask.view(np.uint8))
    if points is None or len(points) < 3:
        return mask
    solid = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(solid, cv2.convexHull(points), 1)
    return solid.astype(bool) | mask


def _pixels(polygon: Polygon, width: int, height: int) -> np.ndarray:
    return np.array([(x * width, y * height) for x, y in polygon], np.float32)


def _inside(polygon: np.ndarray, x: float, y: float) -> bool:
    return cv2.pointPolygonTest(polygon, (x, y), measureDist=False) >= 0


def _distinct_bricks(items: Iterable[Tracked]) -> dict[str, np.ndarray]:
    """Brick masks by key, without the tracker's occasional second track on a brick already reported."""
    kept: dict[str, np.ndarray] = {}
    for item in sorted(items, key=lambda item: -int(item.mask.sum())):
        if all((item.mask & other).sum() < 0.5 * item.mask.sum() for other in kept.values()):
            kept[item.key] = item.mask
    return kept


class SafetyMonitor:
    """Feed it the overhead camera's BGR frames in order; :meth:`step` says which alarms are on."""

    def __init__(self, config: SafetyConfig | None = None, colours: str | Path | None = None) -> None:
        self.config = config or SafetyConfig()
        self.tracker = ObjectTracker(colours)
        self._since: dict[str, float] = {}
        self._rest: dict[str, tuple[float, tuple[float, float]]] = {}  # brick: since when, and where, it lies still
        self._plate_seen: np.ndarray | None = None  # per pixel, when a colour-found plate last covered it
        self._saturated: np.ndarray = np.zeros((0, 0), bool)
        self.objects: list[Tracked] = []
        """The tracked plates and the bricks on the table, of the last frame."""
        self.ignored: list[Tracked] = []
        """Detections of the last frame that are not bricks on the table."""
        self.extra_plates = np.zeros((0, 0), bool)
        """Plates found by colour in the last frame."""

    def workspace_pixels(self, width: int, height: int) -> np.ndarray:
        return _pixels(self.config.workspace, width, height)

    def table_pixels(self, width: int, height: int) -> np.ndarray:
        return _pixels(self.config.table, width, height)

    def step(self, bgr: np.ndarray, t: float) -> SafetyStatus:
        height, width = bgr.shape[:2]
        workspace, table = self.workspace_pixels(width, height), self.table_pixels(width, height)
        min_brick = self.config.min_brick_frac * width * height
        self.objects, self.ignored = [], []
        for item in self.tracker.step(bgr, t):
            brick_like = item.mask.sum() >= min_brick and _inside(table, *item.centroid)
            (self.objects if item.role == "basket" or brick_like else self.ignored).append(item)
        plates = [item for item in self.objects if item.role == "basket"]
        bricks = _distinct_bricks(item for item in self.objects if item.role == "cube")
        self.objects = plates + [item for item in self.objects if item.key in bricks]

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        self._saturated = (hsv[..., 1] >= self.config.plate_min_saturation) & (hsv[..., 2] >= _MIN_VALUE)
        all_bricks = np.zeros((height, width), bool)
        for mask in bricks.values():
            all_bricks |= mask
        plate_area = np.zeros((height, width), bool)
        for plate in plates:
            plate_area |= plate.mask
        self.extra_plates = self._untracked_plates(t, plate_area, all_bricks, table)
        plate_area |= self.extra_plates

        status = SafetyStatus(t, plates=[plate.key for plate in plates])
        rest: dict[str, tuple[float, tuple[float, float]]] = {}
        for item in self.objects:
            if item.role != "cube":
                continue
            mask = bricks[item.key]
            x, y = item.centroid
            since, where = self._rest.get(item.key, (t, (x, y)))
            if np.hypot(x - where[0], y - where[1]) > self.config.still_frac * width:
                since, where = t, (x, y)
            rest[item.key] = (since, where)
            centre = plate_area[min(int(y), height - 1), min(int(x), width - 1)]
            share = (mask & plate_area).sum() / max(int(mask.sum()), 1)
            on_plate = bool(centre or share >= self.config.on_plate_frac or self._on_colour(mask, all_bricks))
            status.bricks.append(Brick(item.key, (x, y), on_plate, _inside(workspace, x, y), t - since))
        self._rest = rest

        loose = status.loose
        if len(loose) > self.config.max_loose:
            since = self._since.setdefault("loose", t)
            if t - since >= self.config.hold_s:
                status.alarms["loose"] = f"{len(loose)} bricks outside the plates ({', '.join(b.key for b in loose)})"
        else:
            self._since.pop("loose", None)
        if away := [brick for brick in status.out_of_reach if brick.still_s >= self.config.hold_s]:
            names = ", ".join(brick.key for brick in away)
            plural = "s" if len(away) > 1 else ""
            status.alarms["out_of_reach"] = f"brick{plural} outside the arm's working space ({names})"
        return status

    def _on_colour(self, brick: np.ndarray, bricks: np.ndarray) -> bool:
        """Whether what is around ``brick`` (other bricks left out) is coloured: a plate the tracker missed."""
        ring = cv2.dilate(brick.view(np.uint8), _RING).astype(bool) & ~bricks
        around = int(ring.sum())
        return around > 0 and (ring & self._saturated).sum() >= self.config.ring_colour_frac * around

    def _untracked_plates(self, t: float, tracked: np.ndarray, bricks: np.ndarray, table: np.ndarray) -> np.ndarray:
        """Big saturated regions of the table, filled to their outline, remembered while the arm hides them."""
        height, width = tracked.shape
        inside = np.zeros((height, width), np.uint8)
        cv2.fillPoly(inside, [table.astype(np.int32)], 1)
        taken = cv2.dilate((tracked | bricks).view(np.uint8), _KERNEL).astype(bool)
        candidate = (self._saturated & inside.astype(bool) & ~taken).view(np.uint8)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, _KERNEL)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
        found = np.zeros((height, width), np.uint8)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] >= self.config.plate_min_frac * width * height:
                points = cv2.findNonZero((labels == label).view(np.uint8))
                cv2.fillConvexPoly(found, cv2.convexHull(points), 1)
        if self._plate_seen is None or self._plate_seen.shape != (height, width):
            self._plate_seen = np.full((height, width), -np.inf)
        self._plate_seen[found.astype(bool)] = t
        return (t - self._plate_seen <= self.config.plate_memory_s) & ~tracked


def draw(bgr: np.ndarray, status: SafetyStatus, monitor: SafetyMonitor) -> np.ndarray:
    """``bgr`` with the table, the working space, the plates, the bricks and the alarms drawn on it."""
    view = bgr.copy()
    height, width = view.shape[:2]
    cv2.polylines(view, [monitor.table_pixels(width, height).astype(np.int32)], isClosed=True, color=_GREY, thickness=1)
    cv2.polylines(view, [monitor.workspace_pixels(width, height).astype(np.int32)], isClosed=True, color=_WHITE, thickness=2)
    extra, _ = cv2.findContours(monitor.extra_plates.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view, extra, -1, _PLATE, 2)
    bricks = {brick.key: brick for brick in status.bricks}
    for item in monitor.objects:
        contours, _ = cv2.findContours(item.mask.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if item.role == "basket":
            cv2.drawContours(view, contours, -1, _PLATE, 2)
            continue
        brick = bricks[item.key]
        colour = _RED if not brick.in_workspace else _GREEN if brick.on_plate else _ORANGE
        cv2.drawContours(view, contours, -1, colour, 2)
        cv2.putText(view, item.key, (int(brick.centroid[0]) + 6, int(brick.centroid[1])), 0, 0.45, colour, 1)
    lines = [f"ALERT: {message}" for message in status.alarms.values()] or [
        f"OK  {len(status.loose)} off plate, {len(status.out_of_reach)} out of reach"
    ]
    cv2.rectangle(view, (0, 0), (width, 8 + 22 * len(lines)), _RED if status.alarms else (40, 140, 40), -1)
    for row, line in enumerate(lines):
        cv2.putText(view, line, (8, 22 + 22 * row), 0, 0.55, _WHITE, 1, cv2.LINE_AA)
    cv2.putText(view, f"t={status.t:5.1f}s", (width - 90, height - 10), 0, 0.5, _WHITE, 1, cv2.LINE_AA)
    return view


_PAGE = b"""<!doctype html><title>Safety check (overhead)</title>
<style>body{margin:0;background:#111;color:#eee;font:16px sans-serif;text-align:center}
img{max-width:100%;max-height:92vh}#s{padding:6px}</style>
<div id=s>connecting...</div><img src=/stream>
<script>setInterval(async()=>{try{const r=await (await fetch('/status')).json();
const s=document.getElementById('s');s.textContent=r.alarms.length?'ALERT: '+r.alarms.join(' | '):
'OK - '+r.loose+' off plate, '+r.out_of_reach+' out of reach';s.style.background=r.alarms.length?'#c00':'#262'}
catch(e){}},300)</script>"""


class ViewServer:
    """The latest annotated frame as an MJPEG stream (``/stream``), the status as JSON (``/status``), and a page."""

    def __init__(self, port: int, host: str = "127.0.0.1") -> None:
        self.jpeg = b""
        self.status: dict[str, object] = {"alarms": [], "loose": 0, "out_of_reach": 0}
        self.fresh = threading.Condition()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with server.fresh:
                                server.fresh.wait(timeout=2)
                                jpeg = server.jpeg
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                if self.path == "/status":
                    body, kind = json.dumps(server.status).encode(), "application/json"
                else:
                    body, kind = _PAGE, "text/html"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.http = ThreadingHTTPServer((host, port), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def publish(self, view: np.ndarray, status: SafetyStatus) -> None:
        self.status = {
            "alarms": list(status.alarms.values()),
            "loose": len(status.loose),
            "out_of_reach": len(status.out_of_reach),
        }
        ok, encoded = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.fresh:
                self.jpeg = encoded.tobytes()
                self.fresh.notify_all()

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()
