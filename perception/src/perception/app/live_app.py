"""The live preview window: toolbar, numbered cubes, click-to-select, ROI drawing, recording.

Everything is drawn with OpenCV (no GUI toolkit needed). The window has a toolbar on top, the camera
view in the middle and a status bar below:

  [Record] [Draw ROI] [Clear ROI] [Calibrate] [View: ...] [Mask: ...] [Select none] [Quit]

  * click a cube (or its number badge) / press 1-9 to select it; the masked view then shows only the
    selected objects in colour and everything else grey or black
  * Draw ROI: click the corners of the table area, then Enter / right-click / the button again to finish
  * Record: saves raw, tracked and masked videos to the output folder

`compose()` renders one window frame without touching any GUI, and `on_mouse` / `on_key` / `press`
carry all the behaviour, so everything except `run()` can be driven from tests.
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from perception.tracking import ColorBlobDetector, SceneTracker, draw_debug, hit_test, load_roi, render
from perception.tracking.render import SELECT_COLOUR

from .recorder import Recorder
from .worker import Worker, calibrate

WINDOW = "RobotX perception"
TB, SB = 54, 32  # toolbar / status bar height
BUTTONS = [  # (id, width)
    ("record", 165), ("roi", 160), ("clear_roi", 125), ("calibrate", 150),
    ("view", 215), ("mask", 140), ("clear_sel", 165), ("quit", 100),
]
VIEWS = ("tracking", "masked", "split")
FONT = cv2.FONT_HERSHEY_DUPLEX
BG, BTN, BTN_HOVER = (30, 30, 30), (75, 75, 75), (105, 105, 105)
RED, ORANGE, WHITE = (40, 40, 220), (0, 150, 255), (255, 255, 255)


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
    ):
        self.tracker, self.detector, self.worker = tracker, detector, worker
        self.roi_path = Path(roi_path) if roi_path else None
        self.recorder = Recorder(out_dir, fps)
        self.max_width = max_width
        self.view_mode = "tracking"
        self.mask_mode = mask_mode
        self.selected: set[str] = set()
        self.roi_drawing, self.roi_pts = False, []
        self.quit_requested = False
        self.disp_fps = 0.0
        self.hover: tuple[float, float] | None = None
        self.scale = 1.0
        self._toast = ("", 0.0)
        self._latest = None  # (color, depth) of the newest camera frame
        self._tracks: list = []
        self._frame_shape = (0, 0)
        self._view_h = 0
        self._rects = self._button_rects()
        self._roi_cache = (None, None)
        if self.roi_path and self.roi_path.exists():
            roi = load_roi(self.roi_path)
            self.detector.cfg.roi = roi or None  # an empty list means "cleared"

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
        elif button == "clear_sel":
            self.selected.clear()
        elif button == "quit":
            self.quit_requested = True

    def toggle_select(self, key: str) -> None:
        self.selected.symmetric_difference_update({key})

    def toggle_record(self) -> None:
        if self.recorder.active:
            saved = self.recorder.stop()
            self.toast(f"Saved {len(saved)} videos to {self.recorder.out_dir}" if saved else "Recording stopped (no frames)", 6)
        else:
            self.recorder.start()
            self.toast("Recording: raw + tracked + masked videos", 3)

    def do_calibrate(self) -> None:
        if self._latest is None:
            self.toast("No camera frame yet")
            return
        color, depth = self._latest
        lock = self.worker.lock if self.worker else contextlib.nullcontext()
        with lock:
            msg = calibrate(self.tracker, color, depth)
        self.toast(msg, 4)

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
        self.toast("ROI set: only this area is tracked" + (f" (saved to {self.roi_path.name})" if self.roi_path else ""))

    def roi_clear(self) -> None:
        if not self.detector.cfg.roi:
            return
        self.detector.cfg.roi = None
        self._save_roi()
        self.toast("ROI cleared: tracking the whole view")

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
        c = chr(k).lower() if 0 <= k < 128 else ""
        keymap = {"r": "record", "o": "roi", "c": "calibrate", "v": "view", "m": "mask", "x": "clear_sel", "q": "quit"}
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
            if self.roi_drawing:
                self.roi_pts.append((int(fx), int(fy)))
            else:
                key = hit_test(self._tracks, fx, fy, self._frame_shape)
                if key:
                    self.toggle_select(key)
        elif event == cv2.EVENT_RBUTTONDOWN and self.roi_drawing:
            self.roi_finish()

    # ---- drawing ------------------------------------------------------------

    def _button_rects(self) -> dict[str, tuple[int, int, int, int]]:
        rects, x = {}, 8
        for bid, w in BUTTONS:
            rects[bid] = (x, 8, x + w, TB - 8)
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
            "clear_sel": "Select none [X]",
            "quit": "Quit [Q]",
        }[bid]

    def _draw_toolbar(self, bar: np.ndarray) -> None:
        bar[:] = BG
        for bid, (x0, y0, x1, y1) in self._rects.items():
            hover = self.hover is not None and x0 <= self.hover[0] <= x1 and y0 <= self.hover[1] <= y1
            enabled = not ((bid == "clear_roi" and not self.detector.cfg.roi) or (bid == "clear_sel" and not self.selected))
            fill = BTN_HOVER if hover and enabled else BTN
            if bid == "record" and self.recorder.active:
                fill = RED
            elif bid == "roi" and self.roi_drawing:
                fill = ORANGE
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
        left = f"display {self.disp_fps:4.1f} fps" + (f"  |  tracker {ms:3.0f} ms ({1000 / max(ms, 1):4.1f} Hz)" if self.worker else "")
        _text(bar, left, (10, 22), 0.5, (200, 200, 200))
        sel = "Selected: " + ", ".join(sorted(k.replace("cube:", "").replace("basket:", "B") for k in self.selected)) if self.selected else "Selected: none (click cubes or press 1-9)"
        _text(bar, sel, (430, 22), 0.5, SELECT_COLOUR if self.selected else (160, 160, 160))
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
        keep = sorted(self.selected) or None

        tracked = self._draw_roi(draw_debug(color, self._tracks, self.selected))
        # The masked image costs ~10 ms: only make it when it is shown or recorded.
        need_masked = self.view_mode != "tracking" or self.recorder.active
        masked = render(color, self._tracks, keep, self.mask_mode) if need_masked else color

        view_t = tracked.copy()
        if self.roi_drawing:
            self._draw_roi_editor(view_t)
        if need_masked:
            view_m = masked.copy()
            _banner(view_m, ("Only selected objects in colour: " + ", ".join(sorted(self.selected))) if self.selected
                    else "Nothing selected: click cubes or press 1-9 to keep them in colour", (14, 30),
                    SELECT_COLOUR if self.selected else (200, 200, 200))
        else:
            view_m = None
        view = {"tracking": view_t, "masked": view_m, "split": None if view_m is None else np.hstack([view_t, view_m])}[self.view_mode]

        self._view_h = h
        canvas = np.empty((TB + h + SB, view.shape[1], 3), np.uint8)
        self._draw_toolbar(canvas[:TB])
        canvas[TB:TB + h] = view
        self._status(canvas[TB + h:], now)
        msg, until = self._toast
        if msg and now < until:
            _banner(canvas, msg, (14, TB + h - 16), WHITE, (60, 60, 60), 0.6)
        self.scale = min(1.0, self.max_width / canvas.shape[1])
        if self.scale < 1.0:
            canvas = cv2.resize(canvas, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return canvas, (color, tracked, masked)

    # ---- main loop ----------------------------------------------------------

    def run(self, source) -> None:
        """Show frames from `source` (anything iterable yielding Frame) until the user quits."""
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self.toast("Tip: clear the table of hands, then press Calibrate [C]. Press 1-9 to select cubes.", 8)
        last = time.perf_counter()
        try:
            for frame in source:
                self._latest = (frame.color, frame.depth)
                if self.worker:
                    self.worker.submit(frame.color, frame.depth, frame.timestamp)
                    tracks = self.worker.snapshot
                else:
                    tracks = list(self.tracker.update(frame.color, frame.depth, t=frame.timestamp))
                canvas, parts = self.compose(frame.color, tracks)
                if self.recorder.active:
                    self.recorder.write(*parts)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    self.on_key(key)
                now = time.perf_counter()
                self.disp_fps = 0.9 * self.disp_fps + 0.1 / max(now - last, 1e-6)
                last = now
                if self.quit_requested or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            if self.recorder.active:
                saved = self.recorder.stop()
                print("saved:", *saved, sep="\n  ")
            cv2.destroyAllWindows()
