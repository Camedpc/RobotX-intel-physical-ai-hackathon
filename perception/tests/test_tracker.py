import unittest

import numpy as np

from perception.tracking import ColorBlobDetector, SceneTracker, TrackerConfig, TrackState

from synth import BLUE, GREEN, H, RED, W, run, scene

CUBES = [((100, 100), RED), ((250, 100), GREEN)]


def new_tracker():
    return SceneTracker(ColorBlobDetector())


def keys(tracks):
    return sorted(t.key for t in tracks)


class TrackerTest(unittest.TestCase):
    def test_ids_are_stable_and_issued_only_after_confirmation(self):
        tr = new_tracker()
        img = scene(cubes=CUBES)
        self.assertEqual(run(tr, img, 2), [])  # still tentative
        self.assertEqual(keys(run(tr, img, 1)), ["cube:1", "cube:2"])
        self.assertEqual(keys(run(tr, img, 20)), ["cube:1", "cube:2"])
        self.assertEqual(tr.get("cube:1").state, TrackState.VISIBLE)

    def test_hidden_cube_keeps_id_and_position_then_returns(self):
        tr = new_tracker()
        run(tr, scene(cubes=CUBES), 5)
        pos = tr.get("cube:1").centroid
        run(tr, scene(cubes=CUBES[1:], occluders=[(60, 60, 140, 140)]), 30)  # arm over the red cube
        t = tr.get("cube:1")
        self.assertEqual(t.state, TrackState.OCCLUDED)
        self.assertEqual(t.centroid, pos)
        run(tr, scene(cubes=CUBES), 5)
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2"])
        self.assertEqual(tr.get("cube:1").state, TrackState.VISIBLE)

    def test_new_same_colour_cube_while_original_hidden_gets_new_id(self):
        tr = new_tracker()
        run(tr, scene(cubes=CUBES), 5)
        occ = [(60, 60, 140, 140)]
        run(tr, scene(cubes=CUBES[1:], occluders=occ), 10)
        # a second red cube appears far away while the first is still hidden
        run(tr, scene(cubes=[((500, 350), RED), CUBES[1]], occluders=occ), 5)
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2", "cube:3"])
        self.assertEqual(tr.get("cube:1").state, TrackState.OCCLUDED)
        self.assertEqual(tr.get("cube:3").centroid[0], 500)

    def test_moved_cube_reappearing_elsewhere_reuses_id_by_colour(self):
        tr = new_tracker()
        run(tr, scene(cubes=CUBES), 5)
        run(tr, scene(cubes=CUBES[1:]), 10)  # red cube removed from a visible, empty spot
        self.assertEqual(tr.get("cube:1").state, TrackState.MOVED_UNSEEN)
        run(tr, scene(cubes=[((450, 330), RED), CUBES[1]]), 5)
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2"])
        t = tr.get("cube:1")
        self.assertEqual(t.state, TrackState.VISIBLE)
        self.assertAlmostEqual(t.centroid[0], 450, delta=2)

    def test_new_colour_gets_new_id(self):
        tr = new_tracker()
        run(tr, scene(cubes=CUBES), 5)
        run(tr, scene(cubes=CUBES + [((450, 330), BLUE)]), 5)
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2", "cube:3"])

    def test_flicker_does_not_burn_ids(self):
        tr = new_tracker()
        run(tr, scene(cubes=CUBES), 5)
        for _ in range(10):
            tr.update(scene(cubes=CUBES + [((500, 350), BLUE)]))  # present 1 frame...
            tr.update(scene(cubes=CUBES))  # ...gone the next
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2"])

    def test_cube_in_basket_is_contained_then_vanishes_into_basket(self):
        tr = new_tracker()
        base = [((300, 240), BLUE)]
        run(tr, scene(baskets=base, cubes=[((300, 240), RED)]), 5)
        self.assertEqual(keys(tr.tracks), ["basket:1", "cube:1"])
        self.assertEqual(tr.get("cube:1").container, 1)
        run(tr, scene(baskets=base), 10)  # cube no longer visible, nothing covers it
        t = tr.get("cube:1")
        self.assertEqual(t.state, TrackState.IN_BASKET)
        self.assertEqual(t.container, 1)
        run(tr, scene(baskets=base, cubes=[((300, 240), RED)]), 5)  # taken out and put back
        self.assertEqual(keys(tr.tracks), ["basket:1", "cube:1"])

    def test_basket_ids_survive_arm_passing_over(self):
        tr = new_tracker()
        base = [((450, 300), BLUE)]
        run(tr, scene(baskets=base), 5)
        run(tr, scene(baskets=base, occluders=[(400, 250, 500, 350)]), 10)
        run(tr, scene(baskets=base), 5)
        self.assertEqual(keys(tr.tracks), ["basket:1"])

    def test_depth_alone_can_explain_a_hidden_cube(self):
        tr = new_tracker()
        depth = np.full((H, W), 1.0, np.float32)
        run(tr, scene(cubes=CUBES), 5, depth=depth)
        near = depth.copy()
        near[60:140, 60:140] = 0.8  # a white (non-dark) object hovers over the red cube
        run(tr, scene(cubes=CUBES[1:], whites=[(60, 60, 140, 140)]), 15, depth=near)
        self.assertEqual(tr.get("cube:1").state, TrackState.OCCLUDED)

    def test_gripper_marks_cube_held(self):
        tr = new_tracker()
        run(tr, scene(cubes=CUBES), 5)
        occ = [(60, 60, 140, 140)]
        run(tr, scene(cubes=CUBES[1:], occluders=occ), 3, gripper_xy=(100, 100))
        self.assertEqual(tr.get("cube:1").state, TrackState.HELD)
        # re-seen anywhere with the same colour -> same id
        run(tr, scene(cubes=[((400, 400), RED), CUBES[1]]), 5)
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2"])


class DuplicateBricksTest(unittest.TestCase):
    """Two same-colour bricks: identity must come from position memory, and guesses must be visible."""

    A, B = ((100, 100), RED), ((160, 100), RED)

    def setUp(self):
        self.tr = new_tracker()
        run(self.tr, scene(cubes=[self.A, self.B]), 5)
        self.assertEqual(keys(self.tr.tracks), ["cube:1", "cube:2"])  # left = 1, right = 2

    def test_static_duplicates_keep_their_own_ids(self):
        run(self.tr, scene(cubes=[self.A, self.B]), 30)
        self.assertAlmostEqual(self.tr.get("cube:1").centroid[0], 100, delta=2)
        self.assertAlmostEqual(self.tr.get("cube:2").centroid[0], 160, delta=2)

    def test_one_removed_then_reappears_gets_its_own_id_unambiguously(self):
        run(self.tr, scene(cubes=[self.B]), 10)  # left brick picked up
        self.assertEqual(self.tr.get("cube:1").state, TrackState.MOVED_UNSEEN)
        self.assertEqual(self.tr.get("cube:2").state, TrackState.VISIBLE)
        run(self.tr, scene(cubes=[self.B, ((450, 330), RED)]), 5)
        self.assertEqual(keys(self.tr.tracks), ["cube:1", "cube:2"])  # no new id
        t = self.tr.get("cube:1")
        self.assertAlmostEqual(t.centroid[0], 450, delta=2)
        self.assertEqual(t.ambiguous_with, ())  # only one lost brick could have been it

    def test_both_removed_then_back_near_old_spots_keep_ids_and_are_flagged(self):
        run(self.tr, scene(), 10)
        self.assertEqual({self.tr.get(k).state for k in ("cube:1", "cube:2")}, {TrackState.MOVED_UNSEEN})
        # They come back close to where each used to be, slightly shifted.
        run(self.tr, scene(cubes=[((110, 110), RED), ((170, 110), RED)]), 5)
        self.assertEqual(keys(self.tr.tracks), ["cube:1", "cube:2"])
        self.assertAlmostEqual(self.tr.get("cube:1").centroid[0], 110, delta=2)
        self.assertAlmostEqual(self.tr.get("cube:2").centroid[0], 170, delta=2)
        self.assertTrue(any(self.tr.get(k).ambiguous_with for k in ("cube:1", "cube:2")))

    def test_hue_noise_does_not_outvote_position(self):
        tr = new_tracker()
        shade_a, shade_b, shade_new = (0, 0, 255), (0, 20, 255), (0, 14, 255)  # hue 0 / 2.4 / 1.7
        a, b = ((100, 100), shade_a), ((160, 100), shade_b)
        run(tr, scene(cubes=[a, b]), 5)
        run(tr, scene(), 10)  # both lost
        # New brick sits next to A, but its hue happens to be nearer to B's.
        run(tr, scene(cubes=[((115, 100), shade_new)]), 5)
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2"])
        self.assertAlmostEqual(tr.get("cube:1").centroid[0], 115, delta=2)
        self.assertEqual(tr.get("cube:2").state, TrackState.MOVED_UNSEEN)

    def test_swap_ids_fixes_a_wrong_guess(self):
        self.tr.swap_ids("cube:1", "cube:2")
        self.assertAlmostEqual(self.tr.get("cube:1").centroid[0], 160, delta=2)
        self.assertAlmostEqual(self.tr.get("cube:2").centroid[0], 100, delta=2)
        run(self.tr, scene(cubes=[self.A, self.B]), 5)  # keeps tracking under the swapped ids
        self.assertAlmostEqual(self.tr.get("cube:1").centroid[0], 160, delta=2)
        with self.assertRaises(KeyError):
            self.tr.swap_ids("cube:1", "basket:1")


class ForgetTest(unittest.TestCase):
    """An object that has not been detected for more than 5 s is forgotten, and its number is freed."""

    OCC = [(60, 60, 140, 140)]  # arm over the red brick at (100, 100)

    @staticmethod
    def feed(tr, img, t0, t1, dt=0.5):
        """Update at t0, t0+dt, ... while t < t1 (video time). Returns every key forgotten on the way."""
        out, t = [], t0
        while t < t1 - 1e-9:
            tr.update(img, t=t)
            out += tr.forgotten
            t += dt
        return out

    def test_hidden_brick_is_forgotten_after_5_seconds_but_not_before(self):
        tr = new_tracker()
        self.feed(tr, scene(cubes=CUBES), 0, 2)  # last seen at t=1.5
        hidden = scene(cubes=CUBES[1:], occluders=self.OCC)
        self.assertEqual(self.feed(tr, hidden, 2, 6.5), [])  # 5.0 s after last seen: still remembered
        self.assertEqual(tr.get("cube:1").state, TrackState.OCCLUDED)
        self.assertEqual(self.feed(tr, hidden, 6.5, 8), ["cube:1"])  # more than 5 s: forgotten
        self.assertIsNone(tr.get("cube:1"))
        self.assertEqual(keys(tr.tracks), ["cube:2"])  # the visible one is untouched

    def test_the_timer_restarts_whenever_the_brick_is_seen(self):
        tr = new_tracker()
        hidden = scene(cubes=CUBES[1:], occluders=self.OCC)
        self.feed(tr, scene(cubes=CUBES), 0, 2)
        for start in (2, 6, 10):  # three hidden spells of 3 s with a glimpse in between
            self.assertEqual(self.feed(tr, hidden, start, start + 3), [])
            self.assertEqual(self.feed(tr, scene(cubes=CUBES), start + 3, start + 4), [])
        self.assertIsNotNone(tr.get("cube:1"))

    def test_a_brick_that_left_is_forgotten_and_a_later_same_colour_brick_is_a_new_one(self):
        tr = new_tracker()
        self.feed(tr, scene(cubes=CUBES), 0, 2)
        first_frame = tr.get("cube:1").first_frame
        gone = self.feed(tr, scene(cubes=CUBES[1:]), 2, 7.6)
        self.assertEqual(gone, ["cube:1"])
        self.feed(tr, scene(cubes=[((450, 330), RED), CUBES[1]]), 7.6, 10)
        t = tr.get("cube:1")  # the freed number is reused by the new brick
        self.assertGreater(t.first_frame, first_frame)  # a new track, not the old one reclaimed
        self.assertAlmostEqual(t.centroid[0], 450, delta=2)

    def test_a_freed_number_goes_to_the_next_new_object(self):
        orange = (0, 128, 255)
        three = [((100, 100), RED), ((250, 100), GREEN), ((400, 100), BLUE)]
        tr = new_tracker()
        self.feed(tr, scene(cubes=three), 0, 2)
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2", "cube:3"])
        self.feed(tr, scene(cubes=[three[0], three[2]]), 2, 7.6)  # the green brick (cube:2) is taken away
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:3"])
        self.feed(tr, scene(cubes=[three[0], three[2], ((250, 300), orange)]), 7.6, 10)
        self.assertEqual(keys(tr.tracks), ["cube:1", "cube:2", "cube:3"])  # 2 again, not 4
        self.assertAlmostEqual(tr.get("cube:2").centroid[1], 300, delta=2)

    def test_can_be_switched_off(self):
        tr = SceneTracker(ColorBlobDetector(), TrackerConfig(forget_after_s=None))
        self.feed(tr, scene(cubes=CUBES), 0, 2)
        self.feed(tr, scene(cubes=CUBES[1:], occluders=self.OCC), 2, 60)
        self.assertIsNotNone(tr.get("cube:1"))

    def test_uses_the_clock_when_no_time_is_given(self):
        now = [0.0]
        tr = SceneTracker(ColorBlobDetector(), clock=lambda: now[0])
        for _ in range(4):
            tr.update(scene(cubes=CUBES))
        hidden = scene(cubes=CUBES[1:], occluders=self.OCC)
        for sec in range(1, 8):
            now[0] = float(sec)
            tr.update(hidden)
        self.assertIsNone(tr.get("cube:1"))


if __name__ == "__main__":
    unittest.main()
