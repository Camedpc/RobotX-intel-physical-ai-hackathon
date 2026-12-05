"""The live app's behaviour, driven without a window: compose() renders, on_mouse/on_key/press act."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from perception.app import LiveApp, Recorder
from perception.app.live_app import SB, TB, TOOLBAR_W
from perception.tracking import ColorBlobDetector, SceneTracker, badge_layout, draw_debug, hit_test

from synth import BLUE, GREEN, H, RED, W, run, scene

CLICK = cv2.EVENT_LBUTTONDOWN


class BadgeTest(unittest.TestCase):
    def setUp(self):
        self.tr = SceneTracker(ColorBlobDetector())
        # two bricks 40 px apart: their badges would collide if both sat directly above
        self.img = scene(cubes=[((100, 200), RED), ((140, 200), GREEN), ((400, 300), BLUE)])
        run(self.tr, self.img, 5)

    def test_badges_are_large_and_do_not_overlap(self):
        layout = badge_layout(self.tr.tracks, self.img.shape[:2])
        self.assertEqual(sorted(layout), ["cube:1", "cube:2", "cube:3"])
        items = list(layout.values())
        self.assertTrue(all(r >= 16 for _, _, r in items))
        for i, (x1, y1, r1) in enumerate(items):
            for x2, y2, r2 in items[i + 1:]:
                self.assertGreaterEqual(math.hypot(x1 - x2, y1 - y2), r1 + r2)
            self.assertTrue(r1 <= x1 <= W - r1 and r1 <= y1 <= H - r1)  # inside the frame

    def test_number_is_drawn_on_the_badge(self):
        out = draw_debug(self.img, self.tr.tracks)
        cx, cy, r = badge_layout(self.tr.tracks, self.img.shape[:2])["cube:3"]
        patch = out[cy - r:cy + r, cx - r:cx + r]
        white = int((patch.min(axis=2) > 235).sum())
        self.assertGreater(white, 40)  # the digit's white strokes and ring, on a coloured disc

    def test_hit_test_finds_badge_and_cube_body(self):
        layout = badge_layout(self.tr.tracks, self.img.shape[:2])
        cx, cy, _ = layout["cube:2"]
        self.assertEqual(hit_test(self.tr.tracks, cx, cy, self.img.shape[:2]), "cube:2")
        self.assertEqual(hit_test(self.tr.tracks, 400, 300, self.img.shape[:2]), "cube:3")
        self.assertIsNone(hit_test(self.tr.tracks, 20, 20, self.img.shape[:2]))


class RecorderTest(unittest.TestCase):
    def frames(self, path):
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n

    def test_three_videos_at_constant_rate(self):
        with tempfile.TemporaryDirectory() as d:
            rec = Recorder(d, fps=10)
            rec.start(now=0.0)
            img = np.full((48, 64, 3), 128, np.uint8)
            for t in (0.0, 0.05, 0.1, 0.45):  # 0.05 is too early (skipped); 0.45 repeats the frame to catch up
                rec.write(img, img, img, now=t)
            saved = rec.stop()
            self.assertEqual([p.name.split("_")[-1] for p in saved], ["raw.mp4", "tracked.mp4", "masked.mp4"])
            self.assertEqual([self.frames(p) for p in saved], [5, 5, 5])  # 0.45 s at 10 fps -> 5 frames
            self.assertFalse(rec.active)

    def test_stop_without_frames_saves_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            rec = Recorder(d)
            rec.start()
            self.assertEqual(rec.stop(), [])


class LiveAppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.det = ColorBlobDetector()
        self.tr = SceneTracker(self.det)
        self.img = scene(cubes=[((100, 100), RED), ((300, 100), GREEN), ((300, 300), BLUE)])
        run(self.tr, self.img, 5)
        self.app = LiveApp(self.tr, self.det, None, roi_path=self.dir / "roi.json", out_dir=self.dir / "rec")
        self.canvas, self.parts = self.app.compose(self.img, self.tr.tracks)

    def click(self, x, y):  # window coords == canvas coords at scale 1
        self.app.on_mouse(CLICK, x, y)

    def click_view(self, fx, fy):
        self.click(fx, TB + fy)

    def press_button(self, bid):
        x0, y0, x1, y1 = self.app._rects[bid]
        self.click((x0 + x1) // 2, (y0 + y1) // 2)

    # layout
    def test_canvas_layout_and_recorded_images(self):
        self.assertEqual(self.canvas.shape, (TB + H + SB, max(W, TOOLBAR_W), 3))
        raw, tracked, masked = self.parts
        self.assertEqual({raw.shape, tracked.shape, masked.shape}, {(H, W, 3)})
        self.assertFalse(np.array_equal(raw, tracked))  # the tracked video has the overlay on it

    # selection
    def test_click_cycles_focus_hidden_normal_and_number_keys_work(self):
        c1 = self.tr.get("cube:1").centroid
        self.click_view(*c1)
        self.assertEqual((self.app.selected, self.app.hidden), ({"cube:1"}, set()))  # focus
        self.click_view(*c1)
        self.assertEqual((self.app.selected, self.app.hidden), (set(), {"cube:1"}))  # hidden
        self.click_view(*c1)
        self.assertEqual((self.app.selected, self.app.hidden), (set(), set()))  # normal again
        self.app.on_key(ord("2"))
        self.app.on_key(ord("3"))
        self.assertEqual(self.app.selected, {"cube:2", "cube:3"})
        self.press_button("clear_sel")
        self.assertEqual((self.app.selected, self.app.hidden), (set(), set()))

    def test_masked_view_keeps_only_selected_in_colour(self):
        self.app.on_key(ord("1"))
        self.app.press("view")  # masked view (the masked image is only rendered when shown or recorded)
        _, (raw, tracked, masked) = self.app.compose(self.img, self.tr.tracks)
        self.assertTrue(np.array_equal(masked[100, 100], self.img[100, 100]))  # cube 1 in colour
        g = masked[100, 300]
        self.assertTrue(g[0] == g[1] == g[2])  # cube 2 grey

    def test_buttons_cycle_view_and_mask_mode(self):
        self.assertEqual(self.app.view_mode, "tracking")
        self.press_button("view")
        self.assertEqual(self.app.view_mode, "masked")
        self.press_button("view")
        self.assertEqual(self.app.view_mode, "split")
        canvas, _ = self.app.compose(self.img, self.tr.tracks)
        self.assertEqual(canvas.shape[1], 2 * W if 2 * W <= self.app.max_width else int(2 * W * self.app.scale))
        self.press_button("view")
        self.assertEqual(self.app.view_mode, "tracking")
        self.press_button("mask")
        self.assertEqual(self.app.mask_mode, "black")

    # ROI
    def draw_roi(self, pts):
        self.app.on_key(ord("o"))
        self.assertTrue(self.app.roi_drawing)
        for x, y in pts:
            self.click_view(x, y)

    def test_roi_is_drawn_with_the_mouse_applied_saved_and_reloaded(self):
        self.draw_roi([(250, 50), (630, 50), (630, 470), (250, 470)])
        self.app.on_key(13)  # Enter
        self.assertFalse(self.app.roi_drawing)
        roi = self.det.cfg.roi
        self.assertEqual(len(roi), 4)
        self.assertAlmostEqual(roi[0][0], 250 / W, places=3)
        # applied: the brick at x=100 is outside the polygon and no longer detected
        xs = sorted(d.centroid[0] for d in self.det.detect(self.img).detections)
        self.assertEqual(len(xs), 2)
        self.assertGreater(xs[0], 250)
        # saved
        self.assertEqual(len(json.loads((self.dir / "roi.json").read_text())["roi"]), 4)
        # the app draws it (dimmed outside, so the left part of the view gets darker)
        canvas, (raw, tracked, masked) = self.app.compose(self.img, self.tr.tracks)
        self.assertLess(int(tracked[400, 20].sum()), int(self.img[400, 20].sum()))
        # a new app picks it up from disk
        det2 = ColorBlobDetector()
        LiveApp(SceneTracker(det2), det2, None, roi_path=self.dir / "roi.json", out_dir=self.dir / "rec")
        self.assertEqual(len(det2.cfg.roi), 4)

    def test_roi_right_click_finishes_backspace_undoes_escape_cancels(self):
        self.draw_roi([(250, 50), (630, 50), (630, 470), (100, 100)])
        self.app.on_key(8)  # undo the last point
        self.assertEqual(len(self.app.roi_pts), 3)
        self.app.on_mouse(cv2.EVENT_RBUTTONDOWN, 5, TB + 5)
        self.assertEqual(len(self.det.cfg.roi), 3)
        self.draw_roi([(10, 10)])
        self.app.on_key(27)  # Esc
        self.assertFalse(self.app.roi_drawing)
        self.assertEqual(len(self.det.cfg.roi), 3)  # unchanged by the cancelled drawing

    def test_roi_needs_three_points_and_clicks_while_drawing_do_not_select(self):
        self.draw_roi([(300, 100), (310, 110)])  # the first click is right on cube 2
        self.assertEqual(self.app.selected, set())
        self.app.on_key(13)
        self.assertTrue(self.app.roi_drawing)  # still drawing
        self.assertIsNone(self.det.cfg.roi)

    def test_clear_roi_button(self):
        self.draw_roi([(250, 50), (630, 50), (630, 470)])
        self.app.on_key(13)
        self.press_button("clear_roi")
        self.assertIsNone(self.det.cfg.roi)
        det2 = ColorBlobDetector()
        LiveApp(SceneTracker(det2), det2, None, roi_path=self.dir / "roi.json", out_dir=self.dir / "rec")
        self.assertIsNone(det2.cfg.roi)  # the cleared state is what is stored

    # record
    def test_record_button_writes_three_videos(self):
        self.press_button("record")
        self.assertTrue(self.app.recorder.active)
        t0 = self.app.recorder._t0
        for k in range(5):
            _, parts = self.app.compose(self.img, self.tr.tracks)
            self.app.recorder.write(*parts, now=t0 + k / 30)
        self.app.on_key(ord("r"))  # keyboard shortcut stops it
        self.assertFalse(self.app.recorder.active)
        files = sorted((self.dir / "rec").glob("rec_*.mp4"))
        self.assertEqual([f.name.split("_")[-1] for f in files], ["masked.mp4", "raw.mp4", "tracked.mp4"])
        self.assertTrue(all(f.stat().st_size > 0 for f in files))
        self.assertIn("Saved 3 videos", self.app._toast[0])

    # calibrate
    def test_calibrate_restarts_tracking_with_fresh_ids(self):
        self.assertEqual(len(self.tr.tracks), 3)
        self.app._latest = (self.img, None)
        self.press_button("calibrate")
        self.assertEqual(self.tr.tracks, [])  # stale tracks are gone ...
        self.assertIn("tracking restarted", self.app._toast[0])
        run(self.tr, self.img, 5)
        self.assertEqual(sorted(t.key for t in self.tr.tracks), ["cube:1", "cube:2", "cube:3"])  # ... and ids start again

    def test_calibrate_button_uses_the_latest_frame(self):
        self.press_button("calibrate")
        self.assertIn("No camera frame", self.app._toast[0])
        self.app._latest = (self.img, None)
        self.press_button("calibrate")
        self.assertIn("Calibrated", self.app._toast[0])
        self.assertIsNotNone(self.tr._static_dark)

    def test_quit(self):
        self.app.on_key(ord("q"))
        self.assertTrue(self.app.quit_requested)


if __name__ == "__main__":
    unittest.main()
