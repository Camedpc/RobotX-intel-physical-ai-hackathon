"""The Colours panel in the live app: add by clicking an object, edit / remove / reset, persistence, recording."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from unittest import mock

from perception.app import LiveApp
from perception.app import recorder as recorder_module
from perception.app.live_app import TB
from perception.app.replay import recording_stem, replay
from perception.tracking import ColorBlobConfig, ColorBlobDetector, SceneTracker

from synth import BLUE, H, RED, W, scene

CLICK = cv2.EVENT_LBUTTONDOWN
MAGENTA, PALE = (255, 0, 255), (200, 170, 255)  # BGR: hue 150 / washed-out pink


def make(tmp: Path, **kw):
    det = ColorBlobDetector(ColorBlobConfig(cube_hues=((0.0, 6.0),)))  # red only: magenta / blue are not cubes yet
    tr = SceneTracker(det)
    app = LiveApp(tr, det, None, roi_path=tmp / "roi.json", out_dir=tmp / "rec", colours_path=tmp / "colours.json", **kw)
    return det, tr, app


class ColourPanelTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.det, self.tr, self.app = make(self.dir)
        self.img = scene(cubes=[((100, 100), RED), ((300, 200), MAGENTA)])
        self.app._latest = (self.img, None)
        self.app.compose(self.img, self.tr.tracks)

    def cubes(self):
        return [d for d in self.det.detect(self.img).detections if d.cls.value == "cube"]

    def click_frame(self, x, y):
        self.app.on_mouse(CLICK, x, TB + y)

    def click_rect(self, rect):
        self.click_frame((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)

    def open_panel(self):
        self.app.on_key(ord("k"))
        self.assertTrue(self.app.panel_open)
        self.app.compose(self.img, self.tr.tracks)

    # add ---------------------------------------------------------------------
    def test_add_colour_by_clicking_an_object_makes_it_a_cube(self):
        self.assertEqual(len(self.cubes()), 1)  # only the red one
        self.app.on_key(ord("a"))
        self.assertTrue(self.app.colour_picking and self.app.panel_open)
        self.click_frame(300, 200)
        self.assertFalse(self.app.colour_picking)
        self.assertEqual(len(self.app.palette.entries), 2)
        self.assertAlmostEqual(self.app.palette.entries[1].hue, 150, delta=2)
        self.assertIn("Added pink", self.app._toast[0])
        self.assertEqual(len(self.cubes()), 2)  # the detector uses it immediately
        for _ in range(5):
            self.tr.update(self.img)
        self.assertEqual([t.key for t in self.tr.tracks], ["cube:1", "cube:2"])

    def test_the_new_colour_is_saved_and_loaded_on_the_next_start(self):
        self.app.start_colour_pick()
        self.click_frame(300, 200)
        data = json.loads((self.dir / "colours.json").read_text())
        self.assertEqual(len(data["colours"]), 2)
        det2, _, app2 = make(self.dir)
        self.assertEqual(len(app2.palette.entries), 2)
        self.assertEqual(det2.cfg.cube_hues, app2.palette.cube_hues())
        self.assertEqual(len(det2.detect(self.img).detections), 2)

    def test_a_pale_colour_is_refused_and_nothing_changes(self):
        img = scene(cubes=[((300, 200), PALE)])
        self.app._latest = (img, None)
        self.app.start_colour_pick()
        self.click_frame(300, 200)
        self.assertEqual(len(self.app.palette.entries), 1)
        self.assertIn("too pale", self.app._toast[0])

    def test_clicking_the_table_or_an_existing_colour_adds_nothing(self):
        self.app.start_colour_pick()
        self.click_frame(500, 400)  # table
        self.assertIn("nearer the middle", self.app._toast[0])
        self.assertFalse(self.app.colour_picking)
        self.app.start_colour_pick()
        self.click_frame(100, 100)  # the red cube: already tracked
        self.assertIn("already tracked as red", self.app._toast[0])
        self.assertEqual(len(self.app.palette.entries), 1)

    def test_escape_cancels_picking_then_closes_the_panel(self):
        self.app.start_colour_pick()
        self.app.on_key(27)
        self.assertFalse(self.app.colour_picking)
        self.assertTrue(self.app.panel_open)
        self.app.on_key(27)
        self.assertFalse(self.app.panel_open)

    def test_picking_does_not_select_objects_but_normal_clicks_outside_the_panel_do(self):
        self.tr.update(self.img)
        for _ in range(4):
            self.tr.update(self.img)
        self.app.compose(self.img, self.tr.tracks)
        self.app.start_colour_pick()
        self.click_frame(100, 100)  # picking: not a selection (it samples the red cube: already tracked)
        self.assertEqual(self.app.selected, set())
        self.assertTrue(self.app.panel_open)  # picking leaves the panel open
        self.app.compose(self.img, self.tr.tracks)
        x, y = self.tr.get("cube:1").centroid
        self.click_frame(x, y)  # panel open, click outside it: selects as usual
        self.assertEqual(self.app.selected, {"cube:1"})

    # manage ------------------------------------------------------------------
    def test_panel_buttons_tolerance_and_remove(self):
        self.open_panel()
        row = self.app._panel_layout()["rows"][0]
        self.click_rect(row["plus"])
        self.assertEqual(self.app.palette.entries[0].tol, 8.0)
        self.assertEqual(self.det.cfg.cube_hues, ((0.0, 8.0),))
        self.click_rect(self.app._panel_layout()["rows"][0]["minus"])
        self.click_rect(self.app._panel_layout()["rows"][0]["minus"])
        self.assertEqual(self.app.palette.entries[0].tol, 4.0)
        self.click_rect(self.app._panel_layout()["rows"][0]["remove"])
        self.assertEqual(self.app.palette.entries, [])
        self.assertEqual(self.det.cfg.cube_hues, ())
        self.assertEqual(len(self.cubes()), 0)  # nothing is a cube any more
        self.assertIn("no colours left", self.app._toast[0])

    def test_any_colour_switch_and_reset(self):
        self.open_panel()
        self.click_rect(self.app._panel_layout()["any"])
        self.assertIsNone(self.det.cfg.cube_hues)
        self.assertEqual(len(self.cubes()), 2)  # both vivid colours are cubes now
        self.app.press("add_colour")  # managing a list makes no sense in this mode
        self.assertFalse(self.app.colour_picking)
        self.assertIn("already detected", self.app._toast[0])
        self.click_rect(self.app._panel_layout()["any"])
        self.assertEqual(self.det.cfg.cube_hues, ((0.0, 6.0),))
        self.app.palette.add(150, 8)
        self.app._palette_changed("x")
        self.click_rect(self.app._panel_layout()["reset"])
        self.assertEqual(self.det.cfg.cube_hues, ((0.0, 6.0),))

    def test_panel_buttons_ignore_stale_rows_and_clicks_inside_the_panel_do_not_leak(self):
        self.open_panel()
        self.app.colour_action("remove", 7)  # no such row: nothing happens
        self.assertEqual(len(self.app.palette.entries), 1)
        x0, y0, x1, y1 = self.app._panel_layout()["rect"]
        self.click_frame(x0 + 200, y0 + 12)  # the panel's header
        self.assertEqual(self.app.selected, set())

    def test_close_button_and_toolbar_button(self):
        self.open_panel()
        self.click_rect(self.app._panel_layout()["close"])
        self.assertFalse(self.app.panel_open)
        self.app.press("colours")
        self.assertTrue(self.app.panel_open)

    def test_unreadable_colour_file_falls_back_to_the_defaults(self):
        (self.dir / "colours.json").write_text("{not json")
        det2, _, app2 = make(self.dir)
        self.assertEqual(det2.cfg.cube_hues, ((0.0, 6.0),))
        self.assertIn("cannot read", app2._toast[0])

    def test_unwritable_colour_file_does_not_crash(self):
        self.app.colours_path = self.dir / "no_such_dir" / "colours.json"
        self.app.palette.add(150, 8)
        self.app._palette_changed("x")
        self.assertIsNone(self.app.colours_path)
        self.assertEqual(len(self.det.cfg.cube_hues), 2)

    def test_panel_and_pick_banner_are_drawn_but_not_into_the_recorded_overlay(self):
        base, (raw, tracked_plain, _) = self.app.compose(self.img, self.tr.tracks)
        self.app.start_colour_pick()
        canvas, (raw2, tracked2, _) = self.app.compose(self.img, self.tr.tracks)
        self.assertFalse(np.array_equal(base, canvas))  # the window shows the panel and banner
        self.assertTrue(np.array_equal(tracked_plain, tracked2))  # the recorded overlay does not


class ColourRecordingTest(unittest.TestCase):
    """A colour added while recording is logged and the replay applies it at the same moment."""

    FPS = 10

    def test_colour_change_is_in_the_log_and_the_replay_reproduces_it(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            det, tr, app = make(tmp)
            img = scene(cubes=[((100, 100), RED), ((300, 200), MAGENTA)])
            app._latest = (img, None)
            app.compose(img, tr.tracks)
            clock = [1000.0]  # the recorder's clock, driven by hand so the change lands on the simulated timeline
            with mock.patch.object(recorder_module.time, "perf_counter", lambda: clock[0]):
                app.press("record")
                t0 = app.recorder._t0
                for k in range(30):
                    now, ts = t0 + (k + 0.5) / self.FPS, 100.0 + k / self.FPS
                    clock[0] = now
                    if k == 12:
                        app.start_colour_pick()
                        app.on_mouse(CLICK, 300, TB + 200)
                    tracks = list(tr.update(img, None, t=ts))
                    app.log_update(ts, None, tracks, tr.forgotten, captured_at=now, events=tr.events)
                    app.recorder.write(img, img, img, now=now)
                app.press("record")
            log = next((tmp / "rec").glob("*_events.log")).read_text()
            self.assertIn("COLOUR", log)
            self.assertIn("Added pink", log)
            meta = json.loads(next((tmp / "rec").glob("*_meta.json")).read_text())
            self.assertEqual(len(meta["changes"]), 1)
            self.assertEqual(len(meta["changes"][0]["set"]["cube_hues"]), 2)
            self.assertEqual(len(meta["detector"]["cube_hues"]), 1)  # the settings at the START of the recording

            res = replay(recording_stem(next((tmp / "rec").glob("*_raw.mp4"))))
            self.assertEqual(res.differences, [])
            self.assertIn("NEW      cube:2", "\n".join(res.events))  # the magenta cube appears after the change


if __name__ == "__main__":
    unittest.main()


class UnlistedColourHintTest(unittest.TestCase):
    def test_the_app_tells_you_when_a_vivid_object_is_not_in_the_colour_list(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            det, tr, app = make(tmp)  # red only
            img = scene(cubes=[((100, 100), RED), ((300, 200), MAGENTA)])
            app.compose(img, tr.tracks)
            for _ in range(15):
                tr.update(img)
            first, _ = app.compose(img, tr.tracks)
            for _ in range(15):
                last, _ = app.compose(img, tr.tracks)
            self.assertTrue(det.unlisted)
            self.assertFalse(np.array_equal(first, last))  # the hint banner appears after ~12 frames
            app.palette.any_colour = True  # nothing is "unlisted" in any-colour mode
            det.cfg.cube_hues = None
            tr.update(img)
            clean, _ = app.compose(img, tr.tracks)
            for _ in range(15):
                clean, _ = app.compose(img, tr.tracks)
            self.assertEqual(app._unlisted_frames, 0)


class AdaptColoursOnCalibrateTest(unittest.TestCase):
    """The camera lock / lighting shifts every hue: Calibrate re-centres the listed colours on the bricks it sees."""

    def test_a_shifted_green_is_recognised_again_after_calibrate(self):
        from synth import GREEN

        shifted = cv2.cvtColor(np.uint8([[[62, 200, 150]]]), cv2.COLOR_HSV2BGR)[0, 0]  # green as the lock renders it
        with tempfile.TemporaryDirectory() as d:
            det = ColorBlobDetector(ColorBlobConfig(cube_hues=((178.0, 5.0), (100.0, 12.0), (79.0, 14.0))))
            tr = SceneTracker(det)
            app = LiveApp(tr, det, None, roi_path=Path(d) / "r.json", out_dir=Path(d), colours_path=Path(d) / "c.json")
            img = scene(cubes=[((100, 100), RED), ((300, 200), tuple(int(c) for c in shifted))])
            app._latest = (img, None)
            self.assertEqual(len([x for x in det.detect(img).detections if x.cls.value == "cube"]), 1)  # only the red one
            app.press("calibrate")
            self.assertIn("colour bands widened", app._toast[0])
            self.assertIn("green 79+-14 -> 76+-17", app._toast[0])
            self.assertLessEqual(app.palette.entries[2].hue - app.palette.entries[2].tol, 60)
            self.assertEqual(len([x for x in det.detect(img).detections if x.cls.value == "cube"]), 2)
            self.assertEqual(det.cfg.cube_hues, app.palette.cube_hues())  # applied to the detector, and saved
            self.assertIn("76.0", (Path(d) / "c.json").read_text())

    def test_nothing_moves_when_the_colours_already_match_or_in_any_colour_mode(self):
        with tempfile.TemporaryDirectory() as d:
            det, tr, app = make(Path(d))
            img = scene(cubes=[((100, 100), RED)])
            app._latest = (img, None)
            app.press("calibrate")
            self.assertNotIn("widened", app._toast[0])
            app.palette.any_colour = True
            self.assertEqual(app.adapt_colours(img), "")
