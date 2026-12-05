"""Click an object to focus it, click again to hide it (still tracked), several at once; the VLA reads the result."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from perception.app import LiveApp
from perception.app.live_app import TB
from perception.tracking import ColorBlobDetector, SceneTracker, Selection, draw_debug, render

from synth import BLUE, GREEN, H, RED, W, run, scene

CLICK = cv2.EVENT_LBUTTONDOWN


class SelectionModelTest(unittest.TestCase):
    def test_click_cycle_is_normal_focus_hidden_normal(self):
        s = Selection()
        self.assertEqual([s.cycle("cube:1") for _ in range(4)], ["focus", "hidden", "normal", "focus"])

    def test_several_objects_can_be_focused_and_hidden_at_once(self):
        s = Selection()
        for k in ("cube:1", "cube:2", "basket:3"):
            s.cycle(k)
        s.cycle("cube:2")
        self.assertEqual(s.to_dict(), {"mode": "focus", "focus": ["cube:1", "basket:3"], "hidden": ["cube:2"]})

    def test_focus_means_only_these_in_colour_else_everything_but_hidden(self):
        live = ["cube:1", "cube:2", "cube:3", "basket:1"]
        s = Selection()
        self.assertEqual(s.shown(live), live)
        s.set("cube:2", "hidden")
        self.assertEqual((s.mode, s.shown(live), s.keep_keys()), ("all_but_hidden", ["cube:1", "cube:3", "basket:1"], None))
        s.set("cube:1", "focus")
        s.set("basket:1", "focus")
        self.assertEqual((s.mode, s.shown(live), s.keep_keys()), ("focus", ["cube:1", "basket:1"], ["cube:1", "basket:1"]))

    def test_prune_drops_keys_that_no_longer_exist(self):
        s = Selection()
        s.set("cube:1", "focus")
        s.set("cube:4", "hidden")
        self.assertEqual(s.prune(["cube:1", "cube:2"]), ["cube:4"])
        self.assertEqual(s.to_dict()["hidden"], [])

    def test_keys_sort_numerically(self):
        s = Selection(focus={"cube:10", "cube:2"})
        self.assertEqual(s.to_dict()["focus"], ["cube:2", "cube:10"])


class RenderHideTest(unittest.TestCase):
    def setUp(self):
        self.img = scene(cubes=[((100, 100), RED), ((250, 100), GREEN), ((400, 100), BLUE)])
        self.tr = SceneTracker(ColorBlobDetector())
        run(self.tr, self.img, 5)

    def test_hiding_greys_that_object_and_keeps_the_rest_in_colour(self):
        out = render(self.img, self.tr.tracks, None, "grey", feather_px=0, hide=["cube:2"])
        self.assertTrue((out[100, 100] == self.img[100, 100]).all())
        self.assertTrue((out[100, 400] == self.img[100, 400]).all())
        g = out[100, 250]
        self.assertTrue(g[0] == g[1] == g[2])

    def test_hidden_wins_over_focus_and_black_mode_blacks_it_out(self):
        out = render(self.img, self.tr.tracks, ["cube:1", "cube:2"], "black", feather_px=0, hide=["cube:2"])
        self.assertTrue((out[100, 100] == self.img[100, 100]).all())
        self.assertEqual(int(out[100, 250].max()), 0)
        self.assertEqual(int(out[100, 400].max()), 0)  # not focused

    def test_a_hidden_brick_inside_a_focused_bowl_is_cut_out_of_it(self):
        img = scene(baskets=[((300, 240), (0, 128, 255))], cubes=[((300, 240), BLUE), ((340, 240), GREEN)])
        tr = SceneTracker(ColorBlobDetector())
        run(tr, img, 5)
        bowl = next(t.key for t in tr.tracks if t.key.startswith("basket"))
        blue = next(t.key for t in tr.tracks if t.key.startswith("cube") and t.hue < 130 and abs(t.centroid[0] - 300) < 5)
        out = render(img, tr.tracks, [bowl], "black", feather_px=0, dilate_px=0, hide=[blue])
        self.assertEqual(int(out[240, 300].max()), 0)  # the hidden brick: black
        self.assertTrue((out[240, 340] == img[240, 340]).all())  # the other brick in the bowl: still in colour
        self.assertTrue((out[200, 250] == img[200, 250]).all())  # the bowl itself

    def test_overlay_marks_hidden_objects(self):
        plain = draw_debug(self.img, self.tr.tracks)
        marked = draw_debug(self.img, self.tr.tracks, hidden=["cube:2"])
        self.assertFalse(np.array_equal(plain, marked))
        c = self.tr.get("cube:2")
        x, y, w, h = cv2.boundingRect(c.mask.astype(np.uint8))
        self.assertTrue(np.array_equal(plain[:, :200], marked[:, :200]))  # the other cubes' areas are untouched


class LiveAppSelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.det = ColorBlobDetector()
        self.tr = SceneTracker(self.det)
        self.img = scene(cubes=[((100, 100), RED), ((300, 100), GREEN), ((300, 300), BLUE)])
        run(self.tr, self.img, 5)
        self.sel_path = self.dir / "selection.json"
        self.app = LiveApp(self.tr, self.det, None, roi_path=self.dir / "roi.json", out_dir=self.dir / "rec",
                           selection_path=self.sel_path)
        self.app.compose(self.img, self.tr.tracks)

    def click_cube(self, n):
        x, y = self.tr.get(f"cube:{n}").centroid
        self.app.on_mouse(CLICK, x, TB + y)

    def masked(self):
        self.app.press("view")
        self.app.view_mode = "masked"
        _, (_, _, masked) = self.app.compose(self.img, self.tr.tracks)
        return masked

    def is_colour(self, masked, n):
        x, y = (int(v) for v in self.tr.get(f"cube:{n}").centroid)
        return bool(np.array_equal(masked[y, x], self.img[y, x]))

    def test_focus_two_objects_then_only_those_are_in_colour(self):
        self.click_cube(1)
        self.click_cube(3)
        m = self.masked()
        self.assertEqual([self.is_colour(m, n) for n in (1, 2, 3)], [True, False, True])

    def test_second_click_hides_but_the_object_is_still_tracked_and_follows_it(self):
        self.click_cube(2)
        self.click_cube(2)  # hidden
        self.assertEqual(self.app.hidden, {"cube:2"})
        m = self.masked()
        self.assertEqual([self.is_colour(m, n) for n in (1, 2, 3)], [True, False, True])  # nothing focused: all but cube 2
        moved = scene(cubes=[((100, 100), RED), ((340, 140), GREEN), ((300, 300), BLUE)])
        run(self.tr, moved, 3)
        c2 = self.tr.get("cube:2")
        self.assertTrue(c2.seen)  # still tracked while hidden, same id
        self.assertAlmostEqual(c2.centroid[0], 340, delta=3)
        self.app.compose(moved, self.tr.tracks)
        self.assertEqual(self.app.hidden, {"cube:2"})

    def test_third_click_restores_it(self):
        for _ in range(3):
            self.click_cube(2)
        self.assertEqual((self.app.selected, self.app.hidden), (set(), set()))
        self.assertTrue(all(self.is_colour(self.masked(), n) for n in (1, 2, 3)))

    def test_hidden_and_focused_mix(self):
        self.click_cube(1)  # focus 1
        self.click_cube(3)
        self.click_cube(3)  # hide 3
        m = self.masked()
        self.assertEqual([self.is_colour(m, n) for n in (1, 2, 3)], [True, False, False])

    def test_selection_json_is_written_for_the_vla(self):
        self.click_cube(1)
        self.click_cube(2)
        self.click_cube(2)
        data = json.loads(self.sel_path.read_text())
        self.assertEqual((data["mode"], data["focus"], data["hidden"]), ("focus", ["cube:1"], ["cube:2"]))
        self.assertIn("updated", data)
        self.assertFalse(self.sel_path.with_suffix(".tmp").exists())
        self.app.on_key(ord("x"))
        data = json.loads(self.sel_path.read_text())
        self.assertEqual((data["mode"], data["focus"], data["hidden"]), ("all_but_hidden", [], []))

    def test_unwritable_selection_file_does_not_crash_the_app(self):
        self.app.selection_path = self.dir / "no_such_dir" / "selection.json"
        self.click_cube(1)
        self.assertEqual(self.app.selected, {"cube:1"})
        self.assertIsNone(self.app.selection_path)

    def test_selection_of_a_forgotten_cube_is_dropped(self):
        self.click_cube(3)
        self.tr._tracks.pop(next(k for k in self.tr._tracks if k[1] == 3 and k[0].value == "cube"))
        self.app.compose(self.img, self.tr.tracks)
        self.assertEqual(self.app.selected, set())

    def test_selection_changes_land_in_the_events_log_and_each_log_row(self):
        self.app.press("record")
        self.click_cube(1)
        self.click_cube(1)
        tracks = list(self.tr.tracks)
        self.app.log_update(5.0, None, tracks, [], captured_at=self.app.recorder._t0 + 0.5, events=[], ms=12.0)
        self.app.recorder.write(self.img, self.img, self.img)
        self.app.press("record")
        log = next((self.dir / "rec").glob("*_events.log")).read_text()
        self.assertIn("SELECT", log)
        self.assertIn("cube:1: normal -> focus", log)
        self.assertIn("cube:1: focus -> hidden", log)
        row = json.loads(next((self.dir / "rec").glob("*_tracks.jsonl")).read_text().splitlines()[0])
        self.assertEqual(row["selection"], {"mode": "all_but_hidden", "focus": [], "hidden": ["cube:1"]})
        self.assertEqual(row["ms"], 12.0)

    def test_status_and_banner_show_focus_and_hidden(self):
        self.click_cube(1)
        self.click_cube(2)
        self.click_cube(2)
        canvas = self.app.compose(self.img, self.tr.tracks)[0]
        self.assertEqual(canvas.shape[0], TB + H + 32)


if __name__ == "__main__":
    unittest.main()
