"""Cube colour palette: the model, learning a colour from the image, and the warnings."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.tracking import ColorBlobConfig, Palette, check_new_colour, hue_name, sample_colour

from synth import H, W, scene

PRESET = ((178.0, 5.0), (100.0, 12.0), (79.0, 14.0))
MAGENTA, PALE = (255, 0, 255), (200, 170, 255)  # BGR: hue 150 / a washed-out pink


class PaletteModelTest(unittest.TestCase):
    def test_from_the_detector_whitelist_and_back(self):
        p = Palette.from_cube_hues(PRESET)
        self.assertEqual(p.names(), ["red", "blue", "green"])
        self.assertEqual(p.cube_hues(), PRESET)
        self.assertIsNone(Palette.from_cube_hues(None).cube_hues())  # no whitelist = any vivid colour

    def test_match_uses_the_closest_entry_within_tolerance_and_wraps_around_red(self):
        p = Palette.from_cube_hues(PRESET)
        self.assertEqual((p.match(100), p.match(2), p.match(176), p.match(140)), (1, 0, 0, None))

    def test_add_remove_adjust_clamp(self):
        p = Palette.from_cube_hues(PRESET)
        i = p.add(150.04, 99)
        self.assertEqual((p.entries[i].hue, p.entries[i].tol), (150.0, 20.0))  # tolerance is clamped
        for _ in range(20):
            p.adjust(i, -2)
        self.assertEqual(p.entries[i].tol, 3.0)
        self.assertEqual(p.remove(0).hue, 178.0)
        self.assertEqual(p.names(), ["blue", "green", "pink"])

    def test_same_colour_names_are_numbered(self):
        p = Palette.from_cube_hues(((100.0, 8.0), (104.0, 8.0)))
        self.assertEqual(p.names(), ["blue", "blue 2"])

    def test_reset_restores_the_preset_and_the_whitelist_flag(self):
        p = Palette.from_cube_hues(PRESET)
        p.remove(1)
        p.add(150, 8)
        p.any_colour = True
        p.reset()
        self.assertEqual((p.cube_hues(), p.any_colour), (PRESET, False))
        q = Palette.from_cube_hues(None)
        q.any_colour = False
        q.reset()
        self.assertIsNone(q.cube_hues())

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "colours.json"
            p = Palette.from_cube_hues(PRESET)
            p.add(150, 9)
            p.save(path)
            q = Palette.from_cube_hues(PRESET)
            self.assertTrue(q.load(path))
            self.assertEqual(q.cube_hues(), p.cube_hues())
            self.assertFalse(Palette().load(Path(d) / "missing.json"))
            self.assertEqual(q.default_entries[0].hue, 178.0)  # the preset survives loading

    def test_hue_names(self):
        self.assertEqual([hue_name(h) for h in (0, 178, 10, 20, 60, 90, 120, 140, 160)],
                         ["red", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"])


class SampleColourTest(unittest.TestCase):
    def test_learns_hue_saturation_and_a_sane_tolerance(self):
        img = scene(cubes=[((300, 200), MAGENTA)])
        s = sample_colour(img, 300, 200)
        self.assertAlmostEqual(s.hue, 150, delta=2)
        self.assertGreater(s.sat, 240)
        self.assertTrue(8 <= s.tol <= 14)

    def test_the_table_is_not_a_colour(self):
        self.assertIsNone(sample_colour(scene(cubes=[((300, 200), MAGENTA)]), 100, 400))

    def test_click_on_the_edge_still_finds_the_dominant_colour(self):
        s = sample_colour(scene(cubes=[((300, 200), MAGENTA)]), 300 + 14, 200)  # right at the edge of the 30 px cube
        self.assertIsNotNone(s)
        self.assertAlmostEqual(s.hue, 150, delta=2)

    def test_out_of_frame_click(self):
        self.assertIsNone(sample_colour(np.zeros((H, W, 3), np.uint8), -50, -50))


class CheckNewColourTest(unittest.TestCase):
    def setUp(self):
        self.p = Palette.from_cube_hues(PRESET)
        self.cfg = ColorBlobConfig.hackathon()

    def sample(self, hue, sat=250.0):
        from perception.tracking.palette import ColourSample
        return ColourSample(hue, sat, 200.0, 10.0, 1.0)

    def test_a_clear_new_colour_is_fine(self):
        c = self.sample(150.0)
        r = check_new_colour(c, self.p, self.cfg, bowl_hues=[7.0, 97.0, 124.0])
        self.assertTrue(r.ok)
        self.assertEqual(r.warnings, [])

    def test_too_pale_is_refused_with_the_reason(self):
        r = check_new_colour(self.sample(150.0, sat=90.0), self.p, self.cfg)
        self.assertFalse(r.ok)
        self.assertIn("too pale", r.refusal)

    def test_a_colour_that_is_already_tracked_is_refused(self):
        r = check_new_colour(self.sample(101.0), self.p, self.cfg)
        self.assertFalse(r.ok)
        self.assertIn("already tracked as blue", r.refusal)

    def test_close_to_an_existing_colour_warns_about_swapping_ids(self):
        r = check_new_colour(self.sample(122.0), self.p, self.cfg)  # 22 from blue: not matched, but < 15 from nothing...
        self.assertTrue(r.ok)
        r2 = check_new_colour(self.sample(116.0), self.p, self.cfg)  # 16 from blue
        self.assertTrue(r2.ok)
        r3 = check_new_colour(self.sample(113.5), self.p, self.cfg)  # 13.5 from blue, outside its +-12
        self.assertTrue(r3.ok)
        self.assertTrue(any("ids can swap" in w for w in r3.warnings))

    def test_close_to_a_bowl_warns(self):
        r = check_new_colour(self.sample(130.0), self.p, self.cfg, bowl_hues=[124.0])
        self.assertTrue(any("lavender" in w or "blue bowl" in w or "bowl" in w for w in r.warnings))

    def test_orange_and_yellow_warn_about_skin_and_wood(self):
        for hue in (12.0, 25.0):
            r = check_new_colour(self.sample(hue), self.p, self.cfg)
            self.assertTrue(any("skin" in w for w in r.warnings), hue)

    def test_borderline_saturation_warns(self):
        r = check_new_colour(self.sample(150.0, sat=120.0), self.p, self.cfg)  # 100 + 40 is the borderline zone
        self.assertTrue(r.ok)
        self.assertTrue(any("borderline" in w for w in r.warnings))


if __name__ == "__main__":
    unittest.main()


class RecentreTest(unittest.TestCase):
    """Calibrate widens each colour's band to include the brick actually seen (lighting / white balance shift hues)."""

    PRESET = ((178.0, 5.0), (100.0, 12.0), (79.0, 14.0))

    def test_a_shifted_colour_gets_a_band_that_covers_both_the_old_and_the_new_hue(self):
        p = Palette.from_cube_hues(self.PRESET)
        changes = p.recentre([(62.0, 1800.0), (101.0, 2500.0), (0.5, 2000.0)])  # green shifted to 62 by the lighting
        self.assertEqual(changes, [(2, 79.0, 14.0, 76.0, 17.0)])
        green = p.entries[2]
        self.assertLessEqual(green.hue - green.tol, 62.0 - 2)  # the brick seen is inside, with margin
        self.assertGreaterEqual(green.hue + green.tol, 79.0 + 14.0 - 1)  # and everything it covered before still is
        self.assertEqual((p.entries[0].hue, p.entries[1].hue), (178.0, 100.0))  # the others are well inside: untouched

    def test_a_brick_well_inside_the_band_changes_nothing(self):
        p = Palette.from_cube_hues(self.PRESET)
        self.assertEqual(p.recentre([(77.0, 2000.0), (104.0, 2000.0)]), [])  # 2 and 4 units off, tolerances 14 / 12
        self.assertEqual(p.recentre([]), [])
        self.assertEqual(p.recentre([(140.0, 2000.0)]), [])  # purple: nothing listed near it

    def test_a_blob_belongs_to_the_nearest_colour_only_and_is_used_once(self):
        p = Palette.from_cube_hues(((100.0, 8.0), (79.0, 14.0)))
        # 90 is within reach of both, but closer to blue (10) than to green (11): green must not take it
        self.assertEqual(p.recentre([(90.0, 2000.0)]), [(0, 100.0, 8.0, 97.5, 10.5)])
        self.assertEqual((p.entries[1].hue, p.entries[1].tol), (79.0, 14.0))

    def test_the_largest_candidate_wins(self):
        p = Palette.from_cube_hues(self.PRESET)
        p.recentre([(66.0, 500.0), (62.0, 3000.0)])
        self.assertAlmostEqual(p.entries[2].hue - p.entries[2].tol, 59.0, delta=0.6)  # sized for the 62, not the 66

    def test_the_band_never_grows_past_the_limit_and_keeps_the_brick_inside(self):
        from perception.tracking.palette import TOL_MAX

        p = Palette.from_cube_hues(((79.0, 18.0),))
        p.recentre([(58.0, 2000.0)])
        e = p.entries[0]
        self.assertLessEqual(e.tol, TOL_MAX)
        self.assertLessEqual(abs(58.0 - e.hue), e.tol)

    def test_works_across_the_red_wrap_around(self):
        p = Palette.from_cube_hues(((178.0, 5.0),))
        p.recentre([(166.0, 2000.0)])  # red read 166 in this light
        e = p.entries[0]
        d = (166.0 - e.hue + 90.0) % 180.0 - 90.0
        self.assertLessEqual(abs(d), e.tol)
