"""The live preview window: toolbar, numbered cubes, click-to-select, ROI drawing, recording.

Everything is drawn with OpenCV (no GUI toolkit needed). The window has a toolbar on top, the camera
view in the middle and a status bar below:

  [Record] [Draw ROI] [Clear ROI] [Calibrate] [View: ...] [Mask: ...] [Paint: ...] [Select none] [Quit]

  * click a cube / bowl (or a cube's number badge, or press 1-9) to cycle it: focus -> hidden -> normal.
    Focused objects are the only ones in colour in the masked view; a hidden object is greyed out
    but still tracked. Any number of objects can be focused or hidden. The choice is written to
    selection.json for the VLA side to read
  * Draw ROI: click the corners of the table area, then Enter / right-click / the button again to finish
  * Colours [K]: the colour panel lists every colour the detector accepts as a cube (red / blue / green and
    whatever you add): [-] [+] narrow / widen its tolerance, [x] removes it, "Add colour" [A] learns a new one
    from an object you click, "Any vivid colour" switches the whitelist off, "Reset" restores the defaults.
    The list is saved to colours.json and loaded on the next start
  * Camera [L]: locks the RealSense's exposure, gain and white balance at what the auto modes chose (press again
    for auto): with a controlled scene, auto exposure only makes colours drift when the white arm moves in
  * Paint [P]: shows the objects in the masked view in their own colours, or repainted in the standard colours
    (every cube green, every bowl blue, shape and shading kept) so the VLA sees one colour per kind of object
  * Record: saves raw, tracked and masked videos to the output folder
  * the top-right corner of the tracking view shows how many cubes are left in the initial (lavender) plate and outlines
    that plate (perception.plate.PlateCounter; Calibrate [C] makes it look for the plate again)
  * below it, the number of cubes in the work area (the middle of the table) with the area outlined; more than one turns it
    red: "STOP" (perception.workarea.WorkAreaCounter, polygon from --work-area)

`compose()` renders one window frame without touching any GUI, and `on_mouse` / `on_key` / `press`
carry all the behaviour, so everything except `run()` can be driven from tests.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from perception.plate import PlateCount, PlateCounter
from perception.workarea import WorkAreaCount, WorkAreaCounter
from perception.tracking import (
    ColorBlobDetector, FastLocator, ObjectClass, Palette, SceneTracker, Selection, check_new_colour, draw_debug, hit_test,
    hue_name, load_roi, render, sample_colour,
)
from perception.tracking.palette import TOL_STEP, hue_bgr
from perception.tracking.render import SELECT_COLOUR, STANDARD_COLOURS

from .recorder import Recorder
from .worker import Worker, calibrate

WINDOW = "RobotX perception"
ROW_H, BTN_H = 46, 38  # toolbar row pitch / button height
TB, SB = 8 + 2 * ROW_H, 32  # toolbar (two rows) / status bar height
ROWS = [  # toolbar rows of (id, width)
    [("record", 165), ("roi", 160), ("clear_roi", 125), ("calibrate", 150), ("view", 215), ("mask", 140)],
    [("colours", 170), ("add_colour", 190), ("camera", 215), ("paint", 195), ("clear_sel", 130), ("quit", 100)],
]
TOOLBAR_W = 8 + max(sum(w + 8 for _, w in row) for row in ROWS)  # narrowest canvas that shows every button
PANEL_W, PANEL_ROW = 440, 36  # colour panel
VIEWS = ("tracking", "masked", "split")
PAINTS = ("own", "standard")
"""How the masked view shows the kept objects: their own colours, or STANDARD_COLOURS (cubes green, bowls blue)."""
FONT = cv2.FONT_HERSHEY_DUPLEX
BG, BTN, BTN_HOVER = (30, 30, 30), (75, 75, 75), (105, 105, 105)
RED, ORANGE, WHITE = (40, 40, 220), (0, 150, 255), (255, 255, 255)


def _names(keys) -> str:
    """{"cube:3", "basket:1"} -> "3, B1" (cubes first)."""
    def order(k):
        cls, _, i = k.partition(":")
        return (cls != "cube", int(i))
    return ", ".join(k.replace("cube:", "").replace("basket:", "B") for k in sorted(keys, key=order))


def _text(img, s, org, scale=0.55, colour=WHITE, thick=1):
    cv2.putText(img, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


def _banner(img, s, org, colour=WHITE, bg=(0, 0, 0), scale=0.62):
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 8, y - th - 9), (x + tw + 8, y + 9), bg, -1)
    _text(img, s, (x, y), scale, colour)


class LiveApp:
    def __init__(
        self,
        tracker: SceneTracker,
        detector: ColorBlobDetector,
        worker: Worker | None = None,
        roi_path: str | Path | None = None,
        out_dir: str | Path = "recordings",
        fps: float = 30.0,
        max_width: int = 1600,
        mask_mode: str = "grey",
        paint: str = "own",
        selection_path: str | Path | None = None,
        colours_path: str | Path | None = None,
        follow: bool = True,
        plate_counter: PlateCounter | None = None,
        work_area_counter: WorkAreaCounter | None = None,
    ):
        self.tracker, self.detector, self.worker = tracker, detector, worker
        self.roi_path = Path(roi_path) if roi_path else None
        self.recorder = Recorder(out_dir, fps)
        self.max_width = max_width
        self.view_mode = "tracking"
        self.mask_mode = mask_mode
        if paint not in PAINTS:
            raise ValueError(f"paint must be one of {PAINTS}, not {paint!r}")
        self.paint = paint
        self.sel = Selection()  # focus / hidden objects: what the VLA gets to see
        self.selection_path = Path(selection_path) if selection_path else None
        self.latest_masked = None  # the newest masked frame (what the VLA would be fed), when it was rendered
        self.roi_drawing, self.roi_pts = False, []
        self.colours_path = Path(colours_path) if colours_path else None
        self.camera = None  # the frame source, if it can lock exposure / white balance (RealSense)
        self.follower = FastLocator() if follow else None  # re-finds each visible cube's outline on every frame
        self.follow_ms = 0.0
        self.plate_counter = plate_counter  # counts the cubes left in the initial plate; None = feature off
        self.plate: PlateCount | None = None  # its newest result
        self.plate_every = 3  # count on every 3rd camera frame (~10 ms each): the number changes slowly
        self._plate_n = 0
        self.work_area_counter = work_area_counter  # counts the cubes in the middle of the table; None = feature off
        self.work_area: WorkAreaCount | None = None  # its newest result: `.too_many` is the stop signal
        self._work_n = 0
        self.work_area_every = 2  # every 2nd camera frame (~8 ms each); its stop flag needs 3 such updates in a row
        self._unlisted_frames = 0
        self.panel_open = False  # the Colours panel
        self.colour_picking = False  # waiting for a click on an object to learn its colour
        self.quit_requested = False
        self.disp_fps = 0.0
        self.hover: tuple[float, float] | None = None
        self.scale = 1.0
        self._toast = ("", 0.0)
        self._latest = None  # (color, depth) of the newest camera frame
        self._calib = None  # (color, depth) the tracker was last calibrated on: saved with recordings
        if self.worker is not None and self.worker.on_update is None:
            self.worker.on_update = self.log_update
        self._tracks: list = []
        self._frame_shape = (0, 0)
        self._view_h = 0
        self._rects = self._button_rects()
        self._roi_cache = (None, None)
        if self.roi_path and self.roi_path.exists():
            roi = load_roi(self.roi_path)
            self.detector.cfg.roi = roi or None  # an empty list means "cleared"
        self.palette = Palette.from_cube_hues(self.detector.cfg.cube_hues)  # the preset is what "Reset" returns to
        if self.colours_path and self.colours_path.exists():
            try:
                self.palette.load(self.colours_path)
            except (OSError, ValueError, KeyError, TypeError):
                self.toast(f"cannot read {self.colours_path.name}: using the default colours", 6)
        self.detector.cfg.cube_hues = self.palette.cube_hues()

    # ---- state changes (buttons and keys) -----------------------------------

    def toast(self, msg: str, seconds: float = 4.0) -> None:
        self._toast = (msg, time.time() + seconds)

    def press(self, button: str) -> None:
        if button == "record":
            self.toggle_record()
        elif button == "roi":
            self.roi_finish() if self.roi_drawing else self.roi_start()
        elif button == "clear_roi":
            self.roi_clear()
        elif button == "calibrate":
            self.do_calibrate()
        elif button == "view":
            self.view_mode = VIEWS[(VIEWS.index(self.view_mode) + 1) % len(VIEWS)]
        elif button == "mask":
            self.mask_mode = "black" if self.mask_mode == "grey" else "grey"
        elif button == "paint":
            self.paint = PAINTS[(PAINTS.index(self.paint) + 1) % len(PAINTS)]
            self.recorder.log_event("PAINT", "-", self.paint)
            self.write_selection()
            self.toast("Masked view: cubes green, bowls blue (shape kept)" if self.paint == "standard"
                       else "Masked view: objects in their own colours", 3)
        elif button == "clear_sel":
            self.clear_selection()
        elif button == "colours":
            self.panel_open = not self.panel_open
            self.colour_picking = self.colour_picking and self.panel_open
        elif button == "add_colour":
            self.cancel_colour_pick() if self.colour_picking else self.start_colour_pick()
        elif button == "camera":
            self.toggle_camera_lock()
        elif button == "quit":
            self.quit_requested = True

    @property
    def selected(self) -> set[str]:
        """Focused keys (the objects the VLA should look at)."""
        return self.sel.focus

    @property
    def hidden(self) -> set[str]:
        """Hidden keys: tracked, but never shown in colour."""
        return self.sel.hidden

    def toggle_select(self, key: str) -> None:
        """One click on an object: normal -> focus -> hidden -> normal."""
        old = self.sel.state(key)
        new = self.sel.cycle(key)
        self._selection_changed(f"{key}: {old} -> {new}", key, new)

    def clear_selection(self) -> None:
        if self.sel.focus or self.sel.hidden:
            self.sel.clear()
            self._selection_changed("selection cleared", "-", "normal")

    def _selection_changed(self, what: str, key: str, state: str) -> None:
        self.recorder.log_event("SELECT", key, what)
        self.write_selection()
        self.toast(f"{what}   [focus: {_names(self.sel.focus) or 'none'} | hidden: {_names(self.sel.hidden) or 'none'}]", 3)

    def write_selection(self) -> None:
        """Atomically write selection.json: {"mode", "focus", "hidden", "paint", "colours", "updated"} for the VLA side.

        `paint` is "own" or "standard"; with "standard", `colours` gives the BGR colour of each class."""
        if self.selection_path is None:
            return
        data = {**self.sel.to_dict(), "paint": self.paint, "updated": time.time()}
        if self.paint == "standard":
            data["colours"] = {cls.value: list(bgr) for cls, bgr in STANDARD_COLOURS.items()}
        tmp = self.selection_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(data, indent=1))
            os.replace(tmp, self.selection_path)
        except OSError as e:  # a read-only folder must not take the app down
            self.toast(f"cannot write {self.selection_path.name}: {e}", 5)
            self.selection_path = None

    def toggle_record(self) -> None:
        if self.recorder.active:
            self.recorder.stats["follow_ms"] = round(self.follow_ms, 2)
            saved = self.recorder.stop()
            self.toast(f"Saved {len(saved)} videos (+ depth and track log) to {self.recorder.out_dir}" if saved
                       else "Recording stopped (no frames)", 6)
        else:
            self.recorder.start(meta=self._recording_meta(), calibration=self._calib)
            self.toast("Recording: raw + tracked + masked videos, depth and track log", 3)

    def do_calibrate(self) -> None:
        if self._latest is None:
            self.toast("No camera frame yet")
            return
        color, depth = self._latest
        lock = self.worker.lock if self.worker else contextlib.nullcontext()
        with lock:
            msg = calibrate(self.tracker, color, depth)
            self.tracker.reset()  # calibration is done with a clear table: whatever was tracked before is stale
        if self.follower is not None:
            self.follower.reset()
        if self.plate_counter is not None:
            self.plate_counter.relocate()  # the plate may have been moved with the camera: find it again
        msg += "; tracking restarted"
        shifted = self.adapt_colours(color)
        if shifted:
            msg += "; colour bands widened for this lighting: " + shifted
        self._calib = (color.copy(), None if depth is None else depth.copy())
        if self.recorder.active:
            self.recorder.save_calibration(*self._calib)
        self.toast(msg, 4)

    def _refit_table(self) -> None:
        """The ROI is the table: when it changes, fit the depth table plane to it again (from the calibration frame)."""
        if self._calib is None:
            return
        color, depth = self._calib
        lock = self.worker.lock if self.worker else contextlib.nullcontext()
        with lock:
            msg = calibrate(self.tracker, color, depth)
        self.toast(msg + " (the ROI changed: table plane fitted again)", 6)

    def _recording_meta(self) -> dict:
        """Settings stored next to a recording so a replay can rebuild the same tracker."""
        return {
            "roi": self.detector.cfg.roi,
            "detector": dataclasses.asdict(self.detector.cfg),
            "tracker": dataclasses.asdict(self.tracker.cfg),
            "has_depth": bool(self._latest is not None and self._latest[1] is not None),
            "camera": self.camera.color_settings() if self.camera_state() != "fixed" else None,
        }

    def log_update(self, t, depth, tracks, forgotten=(), captured_at=None, events=(), ms=None, lat_ms=None) -> None:
        """Called after every tracker update (from the worker thread, or from run() without one)."""
        if self.recorder.active:
            self.recorder.log_update(t, depth, tracks, forgotten, captured_at, events=events, ms=ms,
                                     selection=self.sel.to_dict(), lat_ms=lat_ms)

    def follow_tracks(self, color: np.ndarray, tracks) -> list:
        """The tracker's tracks with every visible cube's outline re-found on THIS frame (see tracking.follow)."""
        if self.follower is None:
            return list(tracks)
        t0 = time.perf_counter()
        out = self.follower.refine(color, list(tracks))
        self.follow_ms = 0.9 * self.follow_ms + 0.1 * (time.perf_counter() - t0) * 1000 if self.follow_ms else (time.perf_counter() - t0) * 1000
        return out

    def update_plate(self, color: np.ndarray, depth: np.ndarray | None = None, force: bool = False) -> None:
        """Refresh the cubes-in-plate count (every `plate_every`-th call, or when forced)."""
        if self.plate_counter is None:
            return
        self._plate_n += 1
        if force or self.plate is None or self._plate_n % self.plate_every == 0:
            self.plate = self.plate_counter.update(color, depth)

    def update_work_area(self, color: np.ndarray, force: bool = False) -> None:
        """Refresh the cubes-in-work-area count (every `work_area_every`-th call, or when forced)."""
        if self.work_area_counter is None:
            return
        self._work_n += 1
        if force or self.work_area is None or self._work_n % self.work_area_every == 0:
            self.work_area = self.work_area_counter.update(color)

    def _draw_work_area(self, view: np.ndarray) -> None:
        """Outline the work area and write its cube count under the plate counter; red STOP when there are too many."""
        res = self.work_area
        if self.work_area_counter is None or res is None:
            return
        colour = (60, 60, 255) if res.too_many else (0, 220, 0)
        if res.outline is not None:
            cv2.polylines(view, [res.outline], True, colour, 2, cv2.LINE_AA)
        for c in res.cubes:
            x, y, w, h = c.bbox
            cv2.rectangle(view, (x, y), (x + w, y + h), colour, 2)
        scale = 0.9
        (tw, _), _ = cv2.getTextSize(res.text, FONT, scale, 1)
        _banner(view, res.text, (max(14, view.shape[1] - tw - 20), 76), WHITE if res.too_many else colour,
                RED if res.too_many else (0, 0, 0), scale)

    def _draw_plate(self, view: np.ndarray) -> None:
        """Outline the plate and write how many cubes are left in it in the top-right corner."""
        res = self.plate
        if self.plate_counter is None or res is None:
            return
        if res.outline is not None:
            cv2.polylines(view, [res.outline], True, (255, 160, 60), 2, cv2.LINE_AA)
        if not res.plate_found:
            s, colour = "Plate: not found", (160, 160, 160)
        else:
            s = f"Cubes in plate: {res.count}" if res.count else "Plate is EMPTY"
            colour = (0, 255, 120) if res.count else ORANGE
            if not res.reliable:
                s += " (arm in the way)"
                colour = (200, 200, 200)
        scale = 0.9
        (tw, _), _ = cv2.getTextSize(s, FONT, scale, 1)
        _banner(view, s, (max(14, view.shape[1] - tw - 20), 34), colour, scale=scale)

    # Camera ------------------------------------------------------------------

    def adapt_colours(self, color: np.ndarray) -> str:
        """Re-centre the listed colours on the bricks seen now (lighting / white balance move every hue). Returns a
        description of what moved ("" if nothing). Done on Calibrate, with the bricks on the table."""
        if self.palette.any_colour or not self.palette.entries:
            return ""
        cfg, listed = self.detector.cfg, self.detector.cfg.cube_hues
        cfg.cube_hues = None  # look at every vivid cube-shaped blob, not only the listed colours
        try:
            lock = self.worker.lock if self.worker else contextlib.nullcontext()
            with lock:
                blobs = [(d.hue, d.area) for d in self.detector.detect(color).detections if d.cls is ObjectClass.CUBE]
        finally:
            cfg.cube_hues = listed
        names = self.palette.names()
        changes = self.palette.recentre(blobs)
        if not changes:
            return ""
        text = ", ".join(f"{names[i]} {oh:.0f}+-{ot:.0f} -> {nh:.0f}+-{nt:.0f}" for i, oh, ot, nh, nt in changes)
        self._palette_changed(f"Colour bands widened for the current lighting: {text}")
        return text

    def camera_state(self) -> str:
        """"auto" / "locked" / "fixed" (a video file or webcam: nothing to lock)."""
        cam = self.camera
        if cam is None or not getattr(cam, "can_lock_color", False):
            return "fixed"
        return "locked" if cam.color_locked else "auto"

    def toggle_camera_lock(self) -> None:
        """Freeze exposure / gain / white balance at what the auto modes use now, or give them back."""
        state = self.camera_state()
        if state == "fixed":
            self.toast("No adjustable camera: only the RealSense's exposure and white balance can be locked", 5)
            return
        try:
            s = self.camera.unlock_color() if state == "locked" else self.camera.lock_color()
        except (RuntimeError, ValueError) as e:
            self.toast(f"Camera: {e}", 6)
            return
        if state == "locked":
            msg = "Camera: auto exposure and auto white balance are ON again"
        else:
            msg = (f"Camera LOCKED: exposure {s['exposure_us']:.0f} (sensor units), gain {s['gain']:.0f}, white balance "
                   f"{s['white_balance_k']:.0f} K. Colours will not drift when the arm moves in. Press again for auto"
                   if None not in (s.get("exposure_us"), s.get("gain"), s.get("white_balance_k")) else "Camera LOCKED")
        self.recorder.log_event("CAMERA", "-", msg)
        self.recorder.log_config_change({"camera": s})
        self.toast(msg, 7)

    # Colours -----------------------------------------------------------------

    def _palette_changed(self, what: str) -> None:
        """Apply the palette to the detector, save it, log it, tell the user."""
        hues = self.palette.cube_hues()
        self.detector.cfg.cube_hues = hues  # a fresh immutable tuple: safe to swap while the worker detects
        if self.colours_path is not None:
            try:
                self.palette.save(self.colours_path)
            except OSError as e:  # a read-only folder must not take the app down
                self.toast(f"cannot write {self.colours_path.name}: {e}", 5)
                self.colours_path = None
        self.recorder.log_event("COLOUR", "-", what)
        self.recorder.log_config_change({"cube_hues": None if hues is None else [list(h) for h in hues]})
        self.toast(what, 6)

    def colour_action(self, action: str, i: int | None = None) -> None:
        """What the panel buttons do: tol_down / tol_up / remove (entry i), add, any, reset, close."""
        p = self.palette
        names = p.names()
        if action in ("tol_down", "tol_up", "remove") and (i is None or not 0 <= i < len(p.entries)):
            return
        if action == "tol_up" or action == "tol_down":
            tol = p.adjust(i, TOL_STEP if action == "tol_up" else -TOL_STEP)
            self._palette_changed(f"{names[i]}: tolerance +-{tol:.0f} hue units")
        elif action == "remove":
            e = p.remove(i)
            self._palette_changed(f"Removed {names[i]} (hue {e.hue:.0f}): cubes of this colour are no longer detected"
                                  + ("" if p.entries or p.any_colour else " - no colours left, nothing is detected"))
        elif action == "add":
            self.start_colour_pick()
        elif action == "any":
            p.any_colour = not p.any_colour
            self.colour_picking = self.colour_picking and not p.any_colour
            self._palette_changed("Any vivid colour is now detected as a cube (clutter may show up: keep the ROI tight)"
                                  if p.any_colour else "Only the colours in the list are detected")
        elif action == "reset":
            p.reset()
            self._palette_changed("Colours reset to the defaults")
        elif action == "close":
            self.panel_open = self.colour_picking = False

    def start_colour_pick(self) -> None:
        if self._latest is None:
            self.toast("No camera frame yet")
            return
        if self.palette.any_colour:
            self.toast("Any vivid colour is already detected: switch that off in the Colours panel to manage a list", 6)
            self.panel_open = True
            return
        self.roi_drawing, self.roi_pts = False, []
        self.panel_open = self.colour_picking = True  # the banner tells the user what to click

    def cancel_colour_pick(self) -> None:
        self.colour_picking = False
        self.toast("Add colour cancelled")

    def add_colour_at(self, x: float, y: float) -> None:
        """Learn the colour of the object under (x, y) of the newest camera frame and add it to the palette."""
        self.colour_picking = False
        s = sample_colour(self._latest[0], x, y)
        if s is None:
            self.toast("Click nearer the middle of a vivid object: that spot is mostly table / background", 6)
            return
        bowls = [t.hue for t in self._tracks if t.cls is ObjectClass.BASKET]
        check = check_new_colour(s, self.palette, self.detector.cfg, self.tracker.cfg.hue_threshold, bowls)
        if not check.ok:
            self.toast(f"Not added: {check.refusal}", 7)
            return
        i = self.palette.add(s.hue, s.tol)
        msg = f"Added {self.palette.names()[i]} (hue {s.hue:.0f} +-{s.tol:.0f}, saturation {s.sat:.0f})"
        self._palette_changed(msg + (f". Careful: {check.message()}" if check.warnings else ""))

    def _panel_layout(self) -> dict:
        """Where everything in the colour panel is, in frame coordinates (drawing and clicking share it)."""
        n, fw = len(self.palette.entries), self._frame_shape[1]
        x0, y0 = max(8, fw - PANEL_W - 10), 10
        x1 = x0 + PANEL_W
        rows = []
        for i in range(n):
            ry = y0 + PANEL_ROW * (i + 1) + 6
            btn = lambda k: (x1 - 8 - 34 * (3 - k), ry + 4, x1 - 8 - 34 * (3 - k) + 30, ry + PANEL_ROW - 4)  # noqa: E731
            rows.append({"i": i, "y": ry, "minus": btn(0), "plus": btn(1), "remove": btn(2)})
        fy = y0 + PANEL_ROW * (n + 1) + 10
        wide = lambda k: (x0 + 8, fy + PANEL_ROW * k + 3, x1 - 8, fy + PANEL_ROW * (k + 1) - 3)  # noqa: E731
        return {"rect": (x0, y0, x1, fy + PANEL_ROW * 3 + 6), "close": (x1 - 36, y0 + 4, x1 - 6, y0 + PANEL_ROW - 4),
                "rows": rows, "add": wide(0), "any": wide(1), "reset": wide(2)}

    def _panel_click(self, fx: float, fy: float) -> bool:
        """Handle a click on the colour panel. False = not consumed: it was outside the panel, or (while
        picking a colour) on the panel's background, so objects under the panel can still be picked."""
        lay = self._panel_layout()
        inside = lambda r: r[0] <= fx <= r[2] and r[1] <= fy <= r[3]  # noqa: E731
        if not inside(lay["rect"]):
            return False
        if inside(lay["close"]):
            self.colour_action("close")
        elif inside(lay["add"]):
            self.cancel_colour_pick() if self.colour_picking else self.colour_action("add")
        elif inside(lay["any"]):
            self.colour_action("any")
        elif inside(lay["reset"]):
            self.colour_action("reset")
        else:
            for row in lay["rows"]:
                for key, action in (("minus", "tol_down"), ("plus", "tol_up"), ("remove", "remove")):
                    if inside(row[key]):
                        self.colour_action(action, row["i"])
                        return True
            return not self.colour_picking  # background: swallowed, unless an object under it is being picked
        return True

    def _draw_colour_panel(self, view: np.ndarray) -> None:
        lay = self._panel_layout()
        x0, y0, x1, y1 = lay["rect"]
        shade = view[y0:y1, x0:x1].copy()
        view[y0:y1, x0:x1] = (shade * 0.25 + np.array((28, 28, 28)) * 0.75).astype(np.uint8)
        cv2.rectangle(view, (x0, y0), (x1, y1), (150, 150, 150), 1)
        p, names = self.palette, self.palette.names()
        _text(view, "Colours the detector accepts as cubes", (x0 + 10, y0 + 24), 0.5, WHITE)
        self._button(view, lay["close"], "x", (80, 80, 80))
        counts = [0] * len(p.entries)
        for t in self._tracks:
            if t.cls is ObjectClass.CUBE and (j := p.match(t.hue)) is not None:
                counts[j] += 1
        dim = p.any_colour
        for row in lay["rows"]:
            e, ry = p.entries[row["i"]], row["y"]
            cv2.circle(view, (x0 + 22, ry + PANEL_ROW // 2), 10, hue_bgr(e.hue), -1, cv2.LINE_AA)
            cv2.circle(view, (x0 + 22, ry + PANEL_ROW // 2), 10, (230, 230, 230), 1, cv2.LINE_AA)
            n = counts[row["i"]]
            _text(view, f"{names[row['i']]}  hue {e.hue:.0f} +-{e.tol:.0f}   {n} cube{'s' if n != 1 else ''}",
                  (x0 + 42, ry + 24), 0.5, (150, 150, 150) if dim else WHITE)
            self._button(view, row["minus"], "-")
            self._button(view, row["plus"], "+")
            self._button(view, row["remove"], "x", (60, 60, 150))
        if not lay["rows"]:
            _text(view, "no colours: nothing is detected as a cube", (x0 + 12, y0 + PANEL_ROW + 26), 0.5, (150, 150, 255))
        self._button(view, lay["add"], "Click an object to learn its colour (Esc = cancel)" if self.colour_picking
                     else "+ Add colour: then click an object [A]", ORANGE if self.colour_picking else (90, 90, 90))
        self._button(view, lay["any"], ("[x]" if p.any_colour else "[ ]") + " Accept any vivid colour (no whitelist)",
                     (60, 100, 150) if p.any_colour else (75, 75, 75))
        self._button(view, lay["reset"], "Reset to the default colours", (75, 75, 75))

    @staticmethod
    def _button(img, rect, label, fill=(75, 75, 75)) -> None:
        x0, y0, x1, y1 = (int(v) for v in rect)
        cv2.rectangle(img, (x0, y0), (x1, y1), fill, -1)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        _text(img, label, (x0 + max(6, (x1 - x0 - tw) // 2), (y0 + y1) // 2 + th // 2), 0.5, WHITE)

    # ROI ---------------------------------------------------------------------

    def roi_start(self) -> None:
        self.roi_drawing, self.roi_pts = True, []  # the on-screen banner explains the controls

    def roi_cancel(self) -> None:
        self.roi_drawing, self.roi_pts = False, []
        self.toast("ROI drawing cancelled")

    def roi_finish(self) -> None:
        if len(self.roi_pts) < 3:
            self.toast("Need at least 3 points for an ROI")
            return
        h, w = self._frame_shape
        self.detector.cfg.roi = tuple((x / w, y / h) for x, y in self.roi_pts)
        self.roi_drawing, self.roi_pts = False, []
        self._save_roi()
        self.recorder.log_config_change({"roi": [list(pt) for pt in self.detector.cfg.roi]})
        self.toast("ROI set: only this area is tracked" + (f" (saved to {self.roi_path.name})" if self.roi_path else ""))
        self._refit_table()  # (its toast, if there is a calibration, replaces the one above)

    def roi_clear(self) -> None:
        if not self.detector.cfg.roi:
            return
        self.detector.cfg.roi = None
        self._save_roi()
        self.recorder.log_config_change({"roi": None})
        self.toast("ROI cleared: tracking the whole view")
        self._refit_table()

    def _save_roi(self) -> None:
        if self.roi_path is None:
            return
        roi = self.detector.cfg.roi or ()
        self.roi_path.write_text(json.dumps({"roi": [[round(x, 5), round(y, 5)] for x, y in roi]}, indent=1))

    # ---- input --------------------------------------------------------------

    def on_key(self, k: int) -> None:
        if self.roi_drawing:
            if k in (13, 10):
                return self.roi_finish()
            if k == 27:
                return self.roi_cancel()
            if k in (8, 127) or k == ord("u"):
                if self.roi_pts:
                    self.roi_pts.pop()
                return
        if k == 27 and (self.colour_picking or self.panel_open):
            return self.cancel_colour_pick() if self.colour_picking else self.colour_action("close")
        c = chr(k).lower() if 0 <= k < 128 else ""
        keymap = {"r": "record", "o": "roi", "c": "calibrate", "v": "view", "m": "mask", "x": "clear_sel", "q": "quit",
                  "k": "colours", "a": "add_colour", "l": "camera", "p": "paint"}
        if c in keymap:
            self.press(keymap[c])
        elif c in "123456789" and c:
            self.toggle_select(f"cube:{c}")

    def on_mouse(self, event, x, y, flags=0, param=None) -> None:
        X, Y = x / self.scale, y / self.scale
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover = (X, Y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            if Y < TB:
                for bid, (x0, y0, x1, y1) in self._rects.items():
                    if x0 <= X <= x1 and y0 <= Y <= y1:
                        self.press(bid)
                        return
                return
            h, w = self._frame_shape
            fx, fy = X, Y - TB
            if not (0 <= fx < w and 0 <= fy < h):
                return  # status bar, or the masked panel in split view
            if self.panel_open and self._panel_click(fx, fy):
                return
            if self.colour_picking and self._latest is not None:
                self.add_colour_at(fx, fy)
            elif self.roi_drawing:
                self.roi_pts.append((int(fx), int(fy)))
            else:
                key = hit_test(self._tracks, fx, fy, self._frame_shape)
                if key:
                    self.toggle_select(key)
        elif event == cv2.EVENT_RBUTTONDOWN and self.roi_drawing:
            self.roi_finish()

    # ---- drawing ------------------------------------------------------------

    def _button_rects(self) -> dict[str, tuple[int, int, int, int]]:
        rects = {}
        for r, row in enumerate(ROWS):
            x, y = 8, 6 + r * ROW_H
            for bid, w in row:
                rects[bid] = (x, y, x + w, y + BTN_H)
                x += w + 8
        return rects

    def _label(self, bid: str) -> str:
        return {
            "record": "Stop [R]" if self.recorder.active else "Record [R]",
            "roi": "Finish ROI [O]" if self.roi_drawing else "Draw ROI [O]",
            "clear_roi": "Clear ROI",
            "calibrate": "Calibrate [C]",
            "view": f"View: {self.view_mode.capitalize()} [V]",
            "mask": f"Mask: {self.mask_mode.capitalize()} [M]",
            "paint": "Paint: standard [P]" if self.paint == "standard" else "Paint: own [P]",
            "clear_sel": "Reset [X]",
            "colours": f"Colours: {len(self.palette.entries)} [K]" if not self.palette.any_colour else "Colours: any [K]",
            "add_colour": "Click an object..." if self.colour_picking else "Add colour [A]",
            "camera": {"auto": "Camera: AUTO [L]", "locked": "Camera: LOCKED [L]", "fixed": "Camera: fixed"}[self.camera_state()],
            "quit": "Quit [Q]",
        }[bid]

    def _draw_toolbar(self, bar: np.ndarray) -> None:
        bar[:] = BG
        for bid, (x0, y0, x1, y1) in self._rects.items():
            hover = self.hover is not None and x0 <= self.hover[0] <= x1 and y0 <= self.hover[1] <= y1
            enabled = not ((bid == "clear_roi" and not self.detector.cfg.roi) or (bid == "clear_sel" and not (self.sel.focus or self.sel.hidden)))
            if bid == "add_colour" and self.palette.any_colour:
                enabled = False
            if bid == "camera" and self.camera_state() == "fixed":
                enabled = False
            fill = BTN_HOVER if hover and enabled else BTN
            if bid == "record" and self.recorder.active:
                fill = RED
            elif (bid == "roi" and self.roi_drawing) or (bid == "add_colour" and self.colour_picking):
                fill = ORANGE
            elif bid == "colours" and self.panel_open:
                fill = (140, 100, 40)
            elif bid == "camera" and enabled and self.camera_state() == "locked":
                fill = (60, 130, 60)
            if not enabled:
                fill = (50, 50, 50)
            cv2.rectangle(bar, (x0, y0), (x1, y1), fill, -1)
            tx = x0 + 12
            if bid == "record":  # red record dot
                cv2.circle(bar, (x0 + 18, (y0 + y1) // 2), 7, WHITE if self.recorder.active else RED, -1, cv2.LINE_AA)
                tx = x0 + 34
            _text(bar, self._label(bid), (tx, (y0 + y1) // 2 + 6), 0.52, WHITE if enabled else (130, 130, 130))

    def _draw_roi(self, view: np.ndarray) -> np.ndarray:
        roi = self.detector.cfg.roi
        if not roi:
            return view
        h, w = view.shape[:2]
        key = (h, w, tuple(roi))
        if self._roi_cache[0] != key:
            poly = (np.array(roi) * [w, h]).astype(np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly], 255)
            self._roi_cache = (key, ((m > 0)[..., None], poly))
        inside, poly = self._roi_cache[1]
        out = np.where(inside, view, (view * 0.45).astype(np.uint8))
        cv2.polylines(out, [poly], True, (255, 255, 0), 2, cv2.LINE_AA)
        return out

    def _draw_roi_editor(self, view: np.ndarray) -> None:
        pts = self.roi_pts
        if len(pts) >= 2:
            cv2.polylines(view, [np.array(pts, np.int32)], False, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.polylines(view, [np.array(pts, np.int32)], False, ORANGE, 2, cv2.LINE_AA)
        if len(pts) >= 3:
            cv2.line(view, pts[-1], pts[0], ORANGE, 1, cv2.LINE_AA)
        for i, p in enumerate(pts, 1):
            cv2.circle(view, p, 9, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(view, p, 7, ORANGE, -1, cv2.LINE_AA)
            _text(view, str(i), (p[0] + 12, p[1] - 8), 0.6, ORANGE, 2)
        _banner(view, "ROI: click the corners of the table area  |  Enter / right-click = finish  |  Backspace = undo  |  Esc = cancel",
                (14, 30), ORANGE)

    def _status(self, bar: np.ndarray, now: float) -> None:
        bar[:] = BG
        ms = self.worker.update_ms if self.worker else 0.0
        left = (f"display {self.disp_fps:4.1f} fps" + (f"  |  tracker {ms:3.0f} ms ({1000 / max(ms, 1):4.1f} Hz)" if self.worker else "")
                + (f"  |  follow {self.follow_ms:3.1f} ms" if self.follower else ""))
        _text(bar, left, (10, 22), 0.5, (200, 200, 200))
        if self.sel.focus or self.sel.hidden:
            sel = f"Focus: {_names(self.sel.focus) or '-'}   Hidden: {_names(self.sel.hidden) or '-'}"
        else:
            sel = "Click an object: focus, click again: hide, again: reset"
        sel_x = max(430, 10 + cv2.getTextSize(left, FONT, 0.5, 1)[0][0] + 24)  # never on top of the fps text
        _text(bar, sel, (sel_x, 22), 0.5, SELECT_COLOUR if self.sel.focus else RED if self.sel.hidden else (160, 160, 160))
        if self.recorder.active:
            t = int(self.recorder.elapsed())
            if int(now * 2) % 2 == 0:
                cv2.circle(bar, (bar.shape[1] - 120, 16), 8, RED, -1, cv2.LINE_AA)
            _text(bar, f"REC {t // 60:02d}:{t % 60:02d}", (bar.shape[1] - 100, 22), 0.6, (80, 80, 255), 1)

    def compose(self, color: np.ndarray, tracks, now: float | None = None):
        """One window frame. Returns (canvas, (raw, tracked, masked)); the three images are what the recorder saves."""
        now = time.time() if now is None else now
        self._tracks = list(tracks)
        h, w = color.shape[:2]
        self._frame_shape = (h, w)
        for key in self.sel.prune(t.key for t in self._tracks):  # a forgotten cube's number may go to another cube
            self.recorder.log_event("SELECT", key, f"{key} no longer exists: selection dropped")
            self.write_selection()
        keep = self.sel.keep_keys()

        tracked = self._draw_roi(draw_debug(color, self._tracks, self.selected, self.hidden))
        # The masked image costs ~10 ms: only make it when it is shown or recorded.
        need_masked = self.view_mode != "tracking" or self.recorder.active
        colours = STANDARD_COLOURS if self.paint == "standard" else None
        masked = render(color, self._tracks, keep, self.mask_mode, hide=self.hidden, colours=colours) if need_masked else color
        if need_masked:
            self.latest_masked = masked

        view_t = tracked.copy()
        if self.roi_drawing:
            self._draw_roi_editor(view_t)
        unlisted = getattr(self.detector, "unlisted", [])
        self._unlisted_frames = self._unlisted_frames + 1 if (unlisted and not self.palette.any_colour) else 0
        if self._unlisted_frames >= 12:  # ~0.4 s of the same thing: not a flicker
            hue, _ = max(unlisted, key=lambda u: u[1])
            _banner(view_t, f"A vivid object is not in the colour list (hue {hue:.0f}, {hue_name(hue)}): press Add colour [A] "
                            "and click it - lighting or the camera lock can shift colours", (14, 102), ORANGE)
        rejected = getattr(self.detector, "rejected_tall", 0)
        if rejected and (rejected >= 2 or not self._tracks) and self.tracker.table is not None:
            _banner(view_t, f"Depth: {rejected} object(s) dropped as 'too tall' - the table plane is probably wrong. "
                            "Draw the ROI on the table, then Calibrate [C]", (14, 66), RED)
        self._draw_plate(view_t)
        self._draw_work_area(view_t)
        if self.colour_picking:
            _banner(view_t, "Add colour: click the middle of an object of the new colour  |  Esc = cancel", (14, 30), ORANGE)
        if need_masked:
            view_m = masked.copy()
            if self.sel.focus:
                banner, bcol = "Only in colour: " + _names(self.sel.focus) + (f"   (hidden: {_names(self.sel.hidden)})" if self.sel.hidden else ""), SELECT_COLOUR
            elif self.sel.hidden:
                banner, bcol = "Everything in colour except: " + _names(self.sel.hidden), RED
            else:
                banner, bcol = "Nothing selected: click an object to focus it, again to hide it", (200, 200, 200)
            _banner(view_m, banner, (14, 30), bcol)
        else:
            view_m = None
        if self.panel_open:  # on the first image of whatever view is shown; never in the recorded videos
            self._draw_colour_panel(view_m if self.view_mode == "masked" and view_m is not None else view_t)
        view = {"tracking": view_t, "masked": view_m, "split": None if view_m is None else np.hstack([view_t, view_m])}[self.view_mode]

        self._view_h = h
        # A small camera frame (e.g. 640x480) is narrower than the toolbar: widen the canvas so every button and the
        # status text fit, and keep the view at the left so clicks map to frame pixels unchanged.
        canvas = np.empty((TB + h + SB, max(view.shape[1], TOOLBAR_W), 3), np.uint8)
        self._draw_toolbar(canvas[:TB])
        canvas[TB:TB + h] = BG
        canvas[TB:TB + h, :view.shape[1]] = view
        self._status(canvas[TB + h:], now)
        msg, until = self._toast
        if msg and now < until:
            _banner(canvas, msg, (14, TB + h - 16), WHITE, (60, 60, 60), 0.6)
        self.scale = min(1.0, self.max_width / canvas.shape[1])
        if self.scale < 1.0:
            canvas = cv2.resize(canvas, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return canvas, (color, tracked, masked)

    # ---- main loop ----------------------------------------------------------

    @staticmethod
    def _window_open() -> bool:
        # Qt builds raise once the window was closed with the title-bar button instead of returning 0.
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def run(self, source) -> None:
        """Show frames from `source` (anything iterable yielding Frame) until the user quits."""
        self.camera = source if hasattr(source, "lock_color") else None
        # Resizable window that keeps the aspect ratio; clicks still arrive in canvas pixels.
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        sized = False
        self.toast("Tip: clear the table of hands, then press Calibrate [C]. Click objects: focus, again: hide.", 8)
        last = time.perf_counter()
        try:
            for frame in source:
                t_frame = time.perf_counter()
                self._latest = (frame.color, frame.depth)
                self.update_plate(frame.color, frame.depth)
                self.update_work_area(frame.color)
                if self.worker:
                    self.worker.submit(frame.color, frame.depth, frame.timestamp)
                    tracks = self.follow_tracks(frame.color, self.worker.snapshot)
                else:
                    tracks = list(self.tracker.update(frame.color, frame.depth, t=frame.timestamp))
                    t_update = (time.perf_counter() - t_frame) * 1000
                    self.log_update(frame.timestamp, frame.depth, tracks, self.tracker.forgotten, time.perf_counter(),
                                    events=self.tracker.events, ms=t_update, lat_ms=t_update)
                    tracks = self.follow_tracks(frame.color, tracks)
                canvas, parts = self.compose(frame.color, tracks)
                if self.recorder.active:
                    self.recorder.write(*parts)
                cv2.imshow(WINDOW, canvas)
                if not sized:  # start at a size that fits on screen; drag the corner to resize
                    fit = min(1.0, 1500 / canvas.shape[1], 850 / canvas.shape[0])
                    cv2.resizeWindow(WINDOW, int(canvas.shape[1] * fit), int(canvas.shape[0] * fit))
                    sized = True
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    self.on_key(key)
                now = time.perf_counter()
                self.disp_fps = 0.9 * self.disp_fps + 0.1 / max(now - last, 1e-6)
                last = now
                if self.quit_requested or not self._window_open():
                    break
        finally:
            if self.recorder.active:
                saved = self.recorder.stop()
                print("saved:", *saved, sep="\n  ")
            cv2.destroyAllWindows()
